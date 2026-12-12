# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import asyncio
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from jobs.agro_synth import semantic_dedup as dedup
from jobs.agro_synth.preparation.quotes import verified_fragments
from jobs.agro_synth.turns.run import TurnJob


def sample(key: str, question: str = "What does nitrogen do?") -> dict:
    return {
        "sample_id": key,
        "user_questions": [question],
        "messages": [
            {"role": "user", "content": "COPIED_SOURCE_SENTINEL\n" + question},
            {"role": "assistant", "content": "Nitrogen supports plant growth."},
        ],
        "assistant_reasoning": [{"message_index": 1, "reasoning_content": "PRIVATE_THINKING_SENTINEL"}],
        "private_user_plan": "PRIVATE_PLAN_SENTINEL",
    }


def test_embedding_projection_excludes_sources_plans_and_thinking() -> None:
    text = dedup.conversation_text(sample("a"))
    assert "What does nitrogen do?" in text and "Nitrogen supports" not in text
    assert all(
        secret not in text
        for secret in ["COPIED_SOURCE_SENTINEL", "PRIVATE_THINKING_SENTINEL", "PRIVATE_PLAN_SENTINEL"]
    )
    broken = sample("a")
    broken["user_questions"] = []
    with pytest.raises(ValueError, match="saved user messages"):
        dedup.conversation_text(broken)


def test_global_cosine_drops_only_strictly_above_threshold_and_retains_provenance() -> None:
    rows = [sample(key) for key in ["a", "b", "c", "d"]]
    vectors = np.array([[1, 0], [1, 0], [0, 1], [0.6, 0.8]], dtype=np.float32)
    result = dedup.decisions(rows, vectors, 0.96)
    assert result["retained_sample_ids"] == ["a", "c", "d"]
    assert result["dropped"] == [{"sample_id": "b", "retained_sample_id": "a", "cosine_similarity": 1.0}]
    assert dedup.decisions(rows[:2], vectors[:2], 1.0)["dropped_count"] == 0


def test_dedup_caches_bound_decisions_without_rewriting_original_samples(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AGRO_SEMANTIC_DEDUP", "1")
    calls = []

    async def embed(texts: list[str], config: dict, root: Path) -> np.ndarray:
        calls.append(texts)
        return np.ones((len(texts), 2), dtype=np.float32)

    monkeypatch.setattr(dedup, "native_embeddings", embed)
    rows = [sample("b"), sample("a")]
    before = deepcopy(rows)
    first = asyncio.run(dedup.run(rows, {}, tmp_path))
    second = asyncio.run(dedup.run(rows, {}, tmp_path))
    assert first == second and len(calls) == 1
    assert first["retained_sample_ids"] == ["a"] and rows == before
    job = SimpleNamespace(settings={}, output=tmp_path / "job", heuristic_survivors=lambda: iter(rows))
    asyncio.run(TurnJob.deduplicate(job))
    assert [s["sample_id"] for s in TurnJob.accepted(job)] == ["a"]
    assert len(rows) == 2


def test_disabled_dedup_retains_each_distinct_input_binding(tmp_path: Path) -> None:
    first = asyncio.run(dedup.run([sample("a")], {}, tmp_path))
    second = asyncio.run(dedup.run([sample("b")], {}, tmp_path))
    assert first["retained_sample_ids"] == ["a"]
    assert second["retained_sample_ids"] == ["b"]
    assert first["report_path"] != second["report_path"]


def test_native_embedding_column_uses_real_model_facade_with_local_adapter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from data_designer.engine.models.clients.types import EmbeddingResponse

    observed = []

    def encode(client: object, request: object) -> EmbeddingResponse:
        observed.extend(request.inputs)
        return EmbeddingResponse(vectors=[[1, 0], [0, 1]])

    monkeypatch.setattr(dedup.LocalEmbeddingClient, "embeddings", encode)
    vectors = asyncio.run(dedup.native_embeddings(["Question one", "Question two"], dedup.DEFAULTS, tmp_path))
    assert observed == ["Question one", "Question two"]
    np.testing.assert_array_equal(vectors, [[1, 0], [0, 1]])
    assert not list(tmp_path.rglob("*.parquet"))


def test_accepted_html_anchor_exports_original_source_including_units() -> None:
    source = "Leaves contained 21 to 24 g kg<sup>-1</sup> (reference)."
    quote = "Leaves contained 21 to 24 g kg-1 (reference)."
    assert verified_fragments(quote, source) == [source]
    assert verified_fragments("Leaves contained 25 to 24 g kg-1 (reference).", source) == []
    assert verified_fragments("First sentence. Second sentence.", "First sentence.\n\nSecond sentence.") == [
        "First sentence.\n\nSecond sentence."
    ]
