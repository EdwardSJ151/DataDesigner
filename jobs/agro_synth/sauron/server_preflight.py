# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import importlib.metadata
import json
import subprocess
import sys

# The official v0.30.0 Dockerfile explicitly overrides Torch's NCCL requirement
# for DeepEPv2. Do not downgrade the image's libraries to silence this metadata.
# https://github.com/vllm-project/vllm/blob/v0.30.0/docker/Dockerfile
OFFICIAL_NCCL_OVERRIDE = (
    "torch 2.13.0+cu130 has requirement nvidia-nccl-cu13==2.29.7; "
    'platform_system == "Linux", but you have nvidia-nccl-cu13 2.30.7.'
)


def validate_pip_check(returncode: int, output: str) -> list[str]:
    """Reject every image dependency conflict except the exact official NCCL override."""
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    if returncode == 0 and lines == ["No broken requirements found."]:
        return []
    if returncode == 1 and lines == [OFFICIAL_NCCL_OVERRIDE]:
        return lines
    raise RuntimeError(f"Unexpected server image dependency conflict (exit {returncode}): {output}")


def main() -> None:
    """Audit the untouched image separately from the isolated DD environment."""
    check = subprocess.run([sys.executable, "-m", "pip", "check"], capture_output=True, text=True)
    overrides = validate_pip_check(check.returncode, check.stdout)
    versions = {dist.metadata["Name"]: dist.version for dist in importlib.metadata.distributions()}
    print(
        json.dumps(
            {
                "python": sys.version,
                "versions": versions,
                "pip_check": check.stdout.strip(),
                "official_image_overrides": overrides,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
