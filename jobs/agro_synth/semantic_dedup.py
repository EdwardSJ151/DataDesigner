# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import asyncio
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

from jobs.agro_synth.policy import digest, read_json, save_json

MODEL = "Qwen/Qwen3-Embedding-0.6B"
REVISION = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
DEFAULTS = {
    "enabled": True,
    "model": MODEL,
    "revision": REVISION,
    "threshold": 0.96,
    "device": "auto",
    "cpu_threads": 4,
    "batch_tokens": 8192,
    "max_input_tokens": 32768,
    "text_projection": "user_requests_v1",
}


def settings(config: dict) -> dict:
    result = {**DEFAULTS, **config.get("semantic_dedup", {})}
    if "AGRO_SEMANTIC_DEDUP" in os.environ:
        value = os.environ["AGRO_SEMANTIC_DEDUP"].lower()
        if value not in {"0", "1", "false", "true"}:
            raise ValueError("AGRO_SEMANTIC_DEDUP must be 0/1 or false/true")
        result["enabled"] = value in {"1", "true"}
    if type(result["enabled"]) is not bool or not 0 < result["threshold"] <= 1:
        raise ValueError("Invalid semantic deduplication settings")
    for key in ("cpu_threads", "batch_tokens", "max_input_tokens"):
        if type(result[key]) is not int or result[key] <= 0:
            raise ValueError(f"Invalid semantic_dedup.{key}")
    if result["max_input_tokens"] > 32768:
        raise ValueError("Qwen embedding segments may not exceed 32768 tokens")
    return result


def conversation_text(sample: dict) -> str:
    """Embed user requests, excluding copied source attachments, answers and thinking."""
    questions = sample.get("user_questions")
    if not isinstance(questions, list) or len(questions) != sum(m["role"] == "user" for m in sample["messages"]):
        raise ValueError("Semantic dedup requires the saved user messages without source attachments")
    index = 0
    parts = []
    for message in sample["messages"]:
        if message["role"] == "user":
            parts.append("USER\n" + questions[index])
            index += 1
    return "\n\n".join(parts)


class LocalEmbeddingClient:
    """A local embedding adapter behind DataDesigner's native ModelFacade."""

    provider_name = "agro-local-embedding"

    def __init__(self, config: dict, directory: Path) -> None:
        self.config, self.directory = config, directory

    def supports_embeddings(self) -> bool:
        return True

    def supports_chat_completion(self) -> bool:
        return False

    def supports_image_generation(self) -> bool:
        return False

    def embeddings(self, request: Any) -> Any:
        from data_designer.engine.models.clients.types import EmbeddingResponse

        python = os.environ.get("AGRO_EMBEDDING_PYTHON", sys.executable)
        target = self.directory / "vectors.npy"
        if not target.exists():
            source = self.directory / "embedding_input.json"
            save_json(source, {"config": self.config, "texts": request.inputs})
            subprocess.run(
                [python, "-m", "jobs.agro_synth.embedding_worker", "--input", str(source), "--output", str(target)],
                check=True,
            )
        matrix = np.load(target, allow_pickle=False)
        if matrix.ndim != 2 or matrix.shape[0] != len(request.inputs) or not np.isfinite(matrix).all():
            raise ValueError("Invalid cached embedding matrix")
        return EmbeddingResponse(vectors=matrix.tolist())

    async def aembeddings(self, request: Any) -> Any:
        return await asyncio.to_thread(self.embeddings, request)

    def close(self) -> None:
        pass

    async def aclose(self) -> None:
        pass


async def native_embeddings(texts: list[str], config: dict, directory: Path) -> np.ndarray:
    from data_designer.config import EmbeddingColumnConfig, ModelConfig, ModelProvider
    from data_designer.config.run_config import RunConfig
    from data_designer.engine.column_generators.generators.embedding import EmbeddingCellGenerator
    from data_designer.engine.model_provider import ModelProviderRegistry
    from data_designer.engine.models.facade import ModelFacade
    from data_designer.engine.models.registry import ModelRegistry
    from data_designer.engine.resources.resource_provider import ResourceProvider
    from data_designer.engine.secret_resolver import EnvironmentResolver
    from data_designer.engine.storage.artifact_storage import ArtifactStorage

    provider = ModelProvider(name="local-embedding", endpoint="http://unused.invalid/v1", provider_type="openai")
    providers = ModelProviderRegistry(providers=[provider])
    model_config = ModelConfig(
        alias="embed",
        model=config["model"],
        provider=provider.name,
        inference_parameters={"generation_type": "embedding"},
    )
    facade = ModelFacade(model_config, providers, client=LocalEmbeddingClient(config, directory))
    registry = ModelRegistry(
        secret_resolver=EnvironmentResolver(),
        model_provider_registry=providers,
        model_configs=[model_config],
        model_facade_factory=lambda *args: facade,
    )
    resources = ResourceProvider(
        artifact_storage=ArtifactStorage(artifact_path=directory, dataset_name="semantic-dedup"),
        model_registry=registry,
        run_config=RunConfig(),
    )
    column = EmbeddingColumnConfig(name="vectors", target_column="exchange_text", model_alias="embed")
    try:
        output = await EmbeddingCellGenerator(column, resources).agenerate({"exchange_text": texts})
        return np.asarray(output["vectors"]["embeddings"], dtype=np.float32)
    finally:
        await facade.aclose()


def decisions(samples: list[dict], vectors: np.ndarray, threshold: float) -> dict:
    """Deterministic global greedy cosine deduplication; compare with retained samples."""
    if vectors.ndim != 2 or len(samples) != len(vectors) or not np.isfinite(vectors).all():
        raise ValueError("Embedding dimensions do not match samples")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("Zero embedding vector")
    matrix = vectors / norms
    retained: list[int] = []
    dropped = []
    nearest = []
    for start in range(0, len(samples), 128):
        similarities = matrix[start : start + 128] @ matrix.T
        for offset, scores in enumerate(similarities):
            index = start + offset
            if retained:
                best = retained[int(np.argmax(scores[retained]))]
                score = float(np.clip(scores[best], -1.0, 1.0))
                item = {
                    "sample_id": samples[index]["sample_id"],
                    "retained_sample_id": samples[best]["sample_id"],
                    "cosine_similarity": score,
                }
                nearest.append(item)
                if score > threshold:
                    dropped.append(item)
                    continue
            retained.append(index)
    return {
        "input_count": len(samples),
        "retained_count": len(retained),
        "dropped_count": len(dropped),
        "retained_sample_ids": [samples[i]["sample_id"] for i in retained],
        "dropped": dropped,
        "nearest_pairs": sorted(nearest, key=lambda item: item["cosine_similarity"], reverse=True)[:30],
    }


async def run(samples: list[dict], config: dict, root: Path) -> dict:
    policy = settings(config)
    samples = sorted(samples, key=lambda sample: sample["sample_id"])
    texts = [conversation_text(sample) for sample in samples] if policy["enabled"] else []
    if len({sample["sample_id"] for sample in samples}) != len(samples):
        raise ValueError("Duplicate sample identifiers in semantic deduplication")
    binding = {
        "policy": policy,
        "inputs": [
            {"sample_id": sample["sample_id"], "text_sha256": digest(texts[index]) if policy["enabled"] else None}
            for index, sample in enumerate(samples)
        ],
    }
    directory = root / digest(binding)[:24]
    path = directory / "report.json"
    if path.exists():
        saved = read_json(path)
        if saved["binding"] != binding:
            raise ValueError("Semantic deduplication binding changed")
        return saved
    directory.mkdir(parents=True, exist_ok=True)
    if not policy["enabled"] or len(samples) < 2:
        result = {
            "input_count": len(samples),
            "retained_count": len(samples),
            "dropped_count": 0,
            "retained_sample_ids": [s["sample_id"] for s in samples],
            "dropped": [],
            "nearest_pairs": [],
        }
    else:
        vectors = await native_embeddings(texts, policy, directory)
        result = decisions(samples, vectors, policy["threshold"])
    result.update(
        binding=binding, enabled=policy["enabled"], native_column="EmbeddingColumnConfig", report_path=str(path)
    )
    save_json(path, result)
    print(
        f"Semantic dedup: {result['input_count']} candidates, {result['dropped_count']} duplicates, {result['retained_count']} retained",
        flush=True,
    )
    return result
