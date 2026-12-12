# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import importlib.metadata
import json
import subprocess
import sys

from jobs.agro_synth.sauron.runtime import IMAGE, VLLM_VERSION

# The official v0.34.0 Dockerfile explicitly overrides Torch's NCCL requirement
# for DeepEPv2. Do not downgrade the image's libraries to silence this metadata.
# https://github.com/vllm-project/vllm/blob/v0.34.0/docker/Dockerfile
OFFICIAL_NCCL_OVERRIDE = (
    "torch 2.14.0 has requirement nvidia-nccl-cu13==2.30.7; "
    'platform_system == "Linux", but you have nvidia-nccl-cu13 2.31.2.'
)
OFFICIAL_TELEMETRY_WARNINGS = (
    "vllm 0.34.0 has requirement opentelemetry-api>=1.45.1, but you have opentelemetry-api 1.40.0.",
    "vllm 0.34.0 has requirement opentelemetry-exporter-otlp>=1.45.1, but you have opentelemetry-exporter-otlp 1.40.0.",
    "vllm 0.34.0 has requirement opentelemetry-sdk>=1.45.1, but you have opentelemetry-sdk 1.40.0.",
    "opentelemetry-exporter-otlp-common 0.66b2 has requirement opentelemetry-sdk~=1.45.2, but you have opentelemetry-sdk 1.40.0.",
)


def validate_pip_check(returncode: int, output: str) -> list[str]:
    """Record known image NCCL/telemetry warnings; reject unexpected dependency failures."""
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    if returncode == 0 and lines == ["No broken requirements found."]:
        return []
    known = {OFFICIAL_NCCL_OVERRIDE, *OFFICIAL_TELEMETRY_WARNINGS}
    if returncode == 1 and lines and all(line in known for line in lines):
        return lines
    raise RuntimeError(f"Unexpected server image dependency conflict (exit {returncode}): {output}")


def verify_checkpoint_features() -> dict[str, bool]:
    """Require the loader features used by the pinned FP4-Local checkpoint."""
    from vllm.model_executor.layers.quantization.modelopt import ModelOptMixedPrecisionConfig
    from vllm.model_executor.layers.quantization.utils.nvfp4_utils import CSF_SCALE_ENCODINGS, csf_weights_transform
    from vllm.models.qwen4_exp.common.ngram_embedding import Qwen4ExpPLENvFp4EmbeddingMethod

    features = {
        "mixed_precision_modelopt_config": callable(ModelOptMixedPrecisionConfig.from_config),
        "csf_scale_stream_loader": "csf" in CSF_SCALE_ENCODINGS and callable(csf_weights_transform),
        "nvfp4_ple_embeddings": isinstance(Qwen4ExpPLENvFp4EmbeddingMethod, type),
    }
    if not all(features.values()):
        raise RuntimeError(f"Image lacks required FP4-Local checkpoint loader features: {features}")
    return features


def main() -> None:
    """Audit the untouched image separately from the isolated DD environment."""
    if importlib.metadata.version("vllm") != VLLM_VERSION:
        raise RuntimeError(f"Expected {IMAGE}")
    from jobs.agro_synth.embedding_worker import dependencies

    embedding_dependencies = dependencies()
    check = subprocess.run([sys.executable, "-m", "pip", "check"], capture_output=True, text=True)
    overrides = validate_pip_check(check.returncode, check.stdout)
    versions = {dist.metadata["Name"]: dist.version for dist in importlib.metadata.distributions()}
    print(
        json.dumps(
            {
                "python": sys.version,
                "image": IMAGE,
                "checkpoint_features": verify_checkpoint_features(),
                "embedding_dependencies": embedding_dependencies,
                "versions": versions,
                "pip_check": check.stdout.strip(),
                "official_image_overrides": overrides,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
