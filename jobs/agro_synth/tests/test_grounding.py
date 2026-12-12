# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from jobs.agro_synth.policy import CATEGORIES, canonical
from jobs.agro_synth.tests.test_clarification import Client, backend, system
from jobs.agro_synth.turns import native, pipeline


@pytest.mark.parametrize(
    "pool,category", [(pool, category) for pool, categories in CATEGORIES.items() for category in categories]
)
def test_every_ordinary_style_passes_source_background(tmp_path: Path, pool: str, category: str) -> None:
    from jobs.agro_synth.tests.test_separate_turns import SEED, request
    from jobs.agro_synth.tests.test_separate_turns import Client as TurnClient
    from jobs.agro_synth.tests.test_separate_turns import backend as turn_backend

    client = TurnClient(user_turns=1)
    value = request()
    value["group"]["content_type"] = pool
    value["category"] = category
    asyncio.run(pipeline.generate(turn_backend(tmp_path, client), value))
    supplied = system(client.requests[-1])
    assert SEED in supplied
    assert "PRIVATE_HISTORY_SENTINEL" not in supplied
    assert "PRIVATE_DRAFT_ANSWER" not in supplied


def test_reference_projection_preserves_complete_source_and_rejects_private_fields(tmp_path: Path) -> None:
    evidence = {
        "chunks": [
            {
                "chunk_id": "id",
                "role": "primary",
                "text": "COMPLETE SOURCE\nUnits: kg/ha",
                "private_plan": "SECRET_IN_CHUNK_METADATA",
            }
        ],
        "normative_context": [{"text": "REQUIRED LEGAL QUALIFICATION"}],
        "private_user_simulation_plan": {"secret": "UNKNOWN_USER_MEASUREMENT"},
        "assistant_reasoning": "PRIOR_THOUGHT",
        "source": {"document_title": "Original title"},
    }
    client = Client([("A grounded answer.", "RAW THINKING UNCHANGED", "stop")])
    b = backend(tmp_path, client)
    result = asyncio.run(
        native.run(
            b.models["generation"],
            "assistant",
            "What does this mean?",
            native.assistant_config(b.settings),
            b.identity,
            b.encoder,
            tmp_path / "passes",
            thinking=True,
            max_user_turns=4,
            conversation=[{"role": "user", "content": "What does this mean?", "private": "CHAT_METADATA_SECRET"}],
            reference=evidence,
        )
    )
    supplied = system(client.requests[0])
    assert "COMPLETE SOURCE\nUnits: kg/ha" in supplied
    assert "REQUIRED LEGAL QUALIFICATION" in supplied
    for forbidden in ["UNKNOWN_USER_MEASUREMENT", "PRIOR_THOUGHT", "CHAT_METADATA_SECRET", "SECRET_IN_CHUNK_METADATA"]:
        assert forbidden not in canonical(client.requests[0].messages)
    assert result["reasoning_content"] == "RAW THINKING UNCHANGED"
    assert result["content"] == "A grounded answer."


def test_changed_reference_cannot_reuse_an_old_answer(tmp_path: Path) -> None:
    client = Client(["First answer.", "Second answer."])
    b = backend(tmp_path, client)
    results = []
    for text in ["Reference A", "Reference B", "Reference A"]:
        results.append(
            asyncio.run(
                native.run(
                    b.models["generation"],
                    "assistant",
                    "Question",
                    native.assistant_config(b.settings),
                    b.identity,
                    b.encoder,
                    tmp_path / "passes",
                    thinking=True,
                    max_user_turns=4,
                    conversation=[{"role": "user", "content": "Question"}],
                    reference={"chunks": [{"text": text}]},
                )
            )
        )
    assert results[0] == results[2]
    assert results[0]["trace_id"] != results[1]["trace_id"]
    assert len(client.requests) == 2


def test_other_stages_cannot_receive_assistant_reference(tmp_path: Path) -> None:
    b = backend(tmp_path, Client([]))
    with pytest.raises(ValueError, match="Only assistant-answer"):
        asyncio.run(
            native.run(
                b.models["generation"],
                "user",
                "Task",
                b.settings["models"]["generation"],
                b.identity,
                b.encoder,
                tmp_path,
                thinking=False,
                max_user_turns=4,
                reference={"chunks": []},
            )
        )
