# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import asyncio
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from jobs.agro_synth.clarification import dialogue
from jobs.agro_synth.everyday import job, prompts
from jobs.agro_synth.policy import canonical, read_json, save_json
from jobs.agro_synth.revisions.validation import DuplicateIndex
from jobs.agro_synth.sauron.native_judge import judge_column
from jobs.agro_synth.tests.test_clarification import Client, backend, system, task
from jobs.agro_synth.turns import prompts as ordinary


def plan() -> dict:
    return {
        "goal": "Understand soil cover",
        "initial_information": "PRIVATE_USER_PLAN",
        "information": [],
        "user_behavior": "Respond to the actual reply and stop when satisfied",
        "completion_condition": "The user understands the purpose of soil cover",
    }


def test_native_columns_without_difficulty_or_forced_clarification() -> None:
    probe = prompts.probe_column({"chunks": []}, 5)
    assert probe.output_format["properties"]["topics"]["maxItems"] == 5
    assert "supported_difficulties" not in canonical(probe.output_format)
    assert "essential_uncertainty" not in canonical(prompts.column("everyday_blueprint").output_format)
    assert prompts.column("everyday_user").column_type == "llm-structured"
    assert "source_excerpts" not in prompts.column("everyday_user").output_format["properties"]
    user_prompt = prompts.user_task(plan(), [], "PT-BR", 10, {"chunks": [{"text": "PRIVATE_SOURCE"}]})
    assert "PRIVATE_SOURCE" not in user_prompt
    assert ordinary.column("assistant").extract_reasoning_content
    assert (
        "everyday" in judge_column("everyday_farming").prompt.lower()
        or "ordinary Brazilian farmer" in judge_column("everyday_farming").prompt
    )


def test_simple_user_does_not_change_assistant_or_leak_private_context(tmp_path: Path) -> None:
    client = Client(
        [
            canonical({"message": "Pra que serve deixar palha no chão?"}),
            ("A palha protege o solo e, ao se decompor, devolve nutrientes.", "PRIVATE_THOUGHT", "stop"),
            canonical({"done": True}),
        ]
    )
    model = backend(tmp_path, client)
    result = asyncio.run(dialogue.generate(model, plan(), {"chunks": []}, "PT-BR", 10, category="everyday_farming"))
    assert len(result["messages"]) == 2
    assert result["everyday_stop_reason"] == "user_done"
    assistant = client.requests[1]
    assert system(assistant).startswith(ordinary.ASSISTANT_SYSTEM)
    assert "PRIVATE_USER_PLAN" not in task(assistant)
    assert result["assistant_reasoning"][0]["reasoning_content"] == "PRIVATE_THOUGHT"
    assert all(
        r.extra_body["chat_template_kwargs"]["enable_thinking"] == (i == 1) for i, r in enumerate(client.requests)
    )
    assert (
        asyncio.run(dialogue.generate(model, plan(), {"chunks": []}, "PT-BR", 10, category="everyday_farming"))
        == result
    )
    assert len(client.requests) == 3


@pytest.mark.parametrize(
    "key,value", [("single_topics", 4), ("batch_topics", 6), ("max_exchanges", 11), ("single_topics", True)]
)
def test_bounded_settings(key: str, value: int) -> None:
    with pytest.raises(ValueError):
        job.settings({"everyday_farming": {key: value}})


def test_document_allowlist_full_chunk_coverage_and_budget() -> None:
    sid = read_json(job.SOURCES)["sources"][0]["source_id"]
    groups = [{"source_id": sid, "content_type": "prose", "mode": mode} for mode in ["single"] * 96 + ["bundle_3"] * 30]
    groups += [
        {"source_id": "unselected", "content_type": "prose", "mode": "single"},
        {"source_id": sid, "content_type": "structured", "mode": "single"},
    ]
    bound = job.budget(groups, {})
    assert bound["groups"] == 126 and bound["planned_conversations_maximum"] == 438
    assert bound["user_calls_maximum"] == bound["assistant_calls_maximum"] == 4380
    assert job.budget(groups, {"everyday_farming": {"enabled": False}})["groups"] == 0


def test_two_topics_resume_and_history_across_single_and_batch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sid = "source"
    sources = tmp_path / "sources.json"
    save_json(sources, {"sources": [{"source_id": sid}]})
    monkeypatch.setattr(job, "SOURCES", sources)
    single = {
        "group_id": "single",
        "source_id": sid,
        "content_type": "prose",
        "mode": "single",
        "chunk_ids": ["a"],
        "history_chunk_ids": ["a"],
    }
    batch = {**single, "group_id": "batch", "mode": "bundle_3", "chunk_ids": ["a", "b", "c"]}
    evidence = {"chunks": [{"chunk_id": "a", "role": "primary", "text": "Straw protects soil. Roots cycle nutrients."}]}
    first = {
        "topic_id": "one",
        "topic": "Protecting soil",
        "source_scope": "soil",
        "evidence_anchors": [{"chunk_id": "a", "quote": "Straw protects soil."}],
        "required_companion_evidence": [],
    }
    second = {
        **deepcopy(first),
        "topic_id": "two",
        "topic": "Nutrient cycling",
        "evidence_anchors": [{"chunk_id": "a", "quote": "Roots cycle nutrients."}],
    }
    client = Client(
        [
            canonical({"topics": [first, second]}),
            canonical(plan()),
            canonical({"message": "Pra que serve cobrir o solo?"}),
            "Ajuda a proteger o solo.",
            canonical({"done": True}),
            canonical({**plan(), "goal": "Nutrient cycling"}),
            canonical({"message": "E as raízes ajudam como?"}),
            "Participam da ciclagem dos nutrientes.",
            canonical({"done": True}),
            canonical({"topics": []}),
        ]
    )
    model = backend(tmp_path / "native", client)
    progress = SimpleNamespace(advance=lambda *args: None)
    parent = SimpleNamespace(
        output=tmp_path / "run",
        settings=model.settings,
        groups=[single, batch],
        corpus=SimpleNamespace(evidence=lambda g: evidence, manifest={}),
        caller=SimpleNamespace(backend=model),
        progress=progress,
        run_id="fixture",
        duplicates=DuplicateIndex(tmp_path / "duplicates.sqlite3"),
    )
    category = job.EverydayJob(parent)
    asyncio.run(category.run())
    assert len(category.accepted()) == 2
    assert "Pra que serve cobrir o solo?" in task(client.requests[-1])
    assert "E as raízes ajudam como?" in task(client.requests[-1])
    assert all(s["difficulty"] is None and s["category"] == "everyday_farming" for s in category.accepted())
    n = len(client.requests)
    asyncio.run(category.run())
    assert len(client.requests) == n
    parent.duplicates.close()


def test_turn_job_exports_and_reports_new_category(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from jobs.agro_synth.preparation.exports import training_row
    from jobs.agro_synth.tests.test_job import make_corpus
    from jobs.agro_synth.turns.run import TurnJob

    corpus = make_corpus(tmp_path / "corpus", {"prose": 1})
    group = corpus.groups()[0]
    sources = tmp_path / "sources.json"
    save_json(sources, {"sources": [{"source_id": group["source_id"]}]})
    monkeypatch.setattr(job, "SOURCES", sources)
    model = backend(tmp_path / "native", Client([]))
    parent = TurnJob(
        corpus, [group], model.settings, tmp_path / "run", model, model.identity, publish=False, quiet=True
    )
    sample = {
        "sample_id": "everyday-fixture",
        "category": "everyday_farming",
        "difficulty": None,
        "source_id": group["source_id"],
        "content_type": "prose",
        "group_id": group["group_id"],
        "messages": [
            {"role": "user", "content": "Pra que serve a palha?"},
            {"role": "assistant", "content": "Ela protege o solo."},
        ],
    }
    save_json(
        parent.everyday.root / "states" / f"{group['group_id']}.json",
        {
            "group": group,
            "complete": True,
            "topics": [{"topic": "soil cover"}],
            "conversations": [{"status": "accepted", "sample": sample}],
        },
    )
    assert list(parent.accepted()) == [sample]
    assert training_row(sample)["category"] == "everyday_farming"
    assert parent.coverage_report()["everyday_farming"]["accepted"] == 1
    parent.duplicates.close()
    parent.progress.close()
