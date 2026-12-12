# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import asyncio
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

from jobs.agro_synth import models
from jobs.agro_synth.policy import canonical
from jobs.agro_synth.progress import Progress
from jobs.agro_synth.revisions.heuristics_v2 import check_sample, normalize_sample, partition_topics
from jobs.agro_synth.revisions.validation import Caller, DuplicateIndex, parse_json_response


def sample() -> dict:
    return {"messages": [{"role": "user", "content": "What is the crop?"}, {"role": "assistant", "content": "Maize."}]}


def evidence() -> dict:
    return {"chunks": [{"chunk_id": "x", "text": "The crop is maize. Values: 2 and 3.", "role": "primary"}]}


@pytest.mark.parametrize(
    "anchors",
    [
        None,
        [],
        {},
        [None],
        [{"chunk_id": [], "quote": "maize"}],
        [{"chunk_id": "wrong", "quote": "maize"}],
        [{"chunk_id": "x", "quote": "rice"}],
    ],
)
def test_auxiliary_quote_defects_are_notes_not_content_rejections(anchors: Any) -> None:
    item = {**sample(), "evidence_anchors": anchors}
    assert check_sample(item, evidence(), "normal_qa", {}) == []
    assert "unverified_evidence_anchors_require_semantic_review" in item["heuristic_review_notes"]


@pytest.mark.parametrize(
    "calculation",
    [
        None,
        [],
        {"steps": []},
        {"steps": [None]},
        {"steps": [{"expression": "2+3", "result": "8"}]},
        {"steps": [{"expression": "2+3", "result": True}]},
        {"steps": [{"expression": "2+3", "result": "NaN"}]},
        {"steps": [{"expression": "2+3", "result": []}]},
    ],
)
def test_auxiliary_arithmetic_never_blocks_a_correct_answer(calculation: Any) -> None:
    item = sample()
    item["messages"] = [{"role": "user", "content": "What is 2+3?"}, {"role": "assistant", "content": "5."}]
    item["calculation"] = calculation
    assert check_sample(item, evidence(), "arithmetic", {}) == []


@pytest.mark.parametrize(
    ("expression", "result", "answer"),
    [
        ("5266.60 + 1", "5,267.60", "5,267.60"),
        ("5266.60 + 1", "5.267,60", "5.267,60"),
        ("1,000 + 2,000", "3000", "3,000"),
        ("1.000 + 2.000", "3000", "3.000"),
        ("19.606.391-3.799.600", "15.806.791", "15.806.791"),
        ("2+3", "5 kg", "5 kg"),
    ],
)
def test_localized_or_unit_bearing_metadata_does_not_discard_conversations(
    expression: str, result: str, answer: str
) -> None:
    item = sample()
    item["messages"][1]["content"] = answer
    item["calculation"] = {"steps": [{"expression": expression, "result": result}]}
    assert check_sample(item, evidence(), "arithmetic", {}) == []


def test_distinct_turn_metadata_is_retained_and_source_anchors_combined() -> None:
    item = sample()
    item["messages"] += deepcopy(item["messages"])
    for index, quote in ((1, "maize"), (3, "2 and 3")):
        item["messages"][index].update(
            evidence_anchors=[{"chunk_id": "x", "quote": quote}],
            answer_summary=str(index),
            calculation={"steps": [{"expression": str(index)}]},
        )
    texts = [m["content"] for m in item["messages"]]
    normalize_sample(item)
    assert len(item["nested_message_metadata"]) == 2
    assert [a["quote"] for a in item["evidence_anchors"]] == ["maize", "2 and 3"]
    assert [m["content"] for m in item["messages"]] == texts
    before = canonical(item)
    normalize_sample(item)
    assert canonical(item) == before


def test_malformed_repair_log_does_not_crash_lossless_recovery() -> None:
    item = {"format_repairs": "bad shape", "messages": [{"role": "user", "content": "Q", "assistant": "A"}]}
    assert check_sample(item, evidence(), "normal_qa", {}) == []
    assert item["original_format_repairs"] == "bad shape"


@pytest.mark.parametrize(
    "field", ["answer_summary", "evidence_anchors", "calculation", "format_repairs", "heuristic_review_notes"]
)
@pytest.mark.parametrize("value", [None, True, 0, "", [], {}, [None]])
def test_arbitrary_auxiliary_json_never_blocks_the_same_usable_conversation(field: str, value: Any) -> None:
    item = {**sample(), field: value}
    before = deepcopy(item["messages"])
    assert check_sample(item, evidence(), "arithmetic", {}) == []
    assert item["messages"] == before


@pytest.mark.parametrize(
    "messages",
    [
        None,
        [],
        [None],
        [{"role": "user", "content": "Q"}],
        [{"role": "assistant", "content": "A"}, {"role": "user", "content": "Q"}],
        [{"role": "user", "content": "Q"}, {"role": "assistant", "content": " "}],
        [{"role": "user", "content": "Q"}, {"role": "assistant", "content": 3}],
    ],
)
def test_only_unusable_message_structures_fail(messages: Any) -> None:
    assert check_sample({"messages": messages}, evidence(), "normal_qa", {})


def test_unsupported_flag_does_not_hide_an_explicit_complete_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Backend:
        async def complete(self, role: str, prompt: str) -> str:
            return canonical({**sample(), "unsupported": True})

    monkeypatch.setattr(models, "parse_json_response", parse_json_response)
    progress = Progress({}, quiet=True)
    try:
        caller = Caller(Backend(), tmp_path, {}, progress)
        item = asyncio.run(caller.call("generation", "prompt"))
        assert item["unsupported"] is False and item["original_unsupported"] is True
        assert check_sample(item, evidence(), "normal_qa", {}) == []
        assert check_sample({"unsupported": True, "reason": "No material"}, evidence(), "normal_qa", {}) == [
            "unsupported_category_or_difficulty"
        ]
    finally:
        progress.close()


@pytest.mark.parametrize(
    "text", ['\ufeff{"ok":true}', '```json\n{"ok":true}\n```', '```\n{"ok":true}\n```', '{"ok":true,"ok":true}']
)
def test_unambiguous_json_format_recovery(text: str) -> None:
    assert parse_json_response(text) == {"ok": True}


@pytest.mark.parametrize(
    "text",
    [
        '{"ok":true,"ok":false}',
        '{"ok":true} {"ok":false}',
        '```json\n{"ok":\n```',
        '{"ok":NaN}',
        '{"ok":1e309}',
        '{"ok":true,"ok":true,"x":NaN}',
        '{"ok":true,"ok":true,"x":1e309}',
    ],
)
def test_json_recovery_never_guesses_conflicting_or_incomplete_data(text: str) -> None:
    with pytest.raises(ValueError):
        parse_json_response(text)


def test_duplicate_gate_preserves_distinct_answers_units_and_followups(tmp_path: Path) -> None:
    index = DuplicateIndex(tmp_path / "duplicates.sqlite3")
    first = {**sample(), "sample_id": "first"}
    first["messages"][1]["content"] = "Use 1 mM."
    try:
        assert index.check_and_add(first, ["x"], 20) == []
        copy = {**deepcopy(first), "sample_id": "copy"}
        assert index.check_and_add(copy, ["another-source"], 20) == ["exact_duplicate"]
        assert index.check_and_add(first, ["x"], 20) == []
        for identity, content in (
            ("unit", "Use 1 mm."),
            ("answer", "Use 2 mM."),
            ("depth", "Use 1 mM, measured under the specified study conditions."),
        ):
            item = {**deepcopy(first), "sample_id": identity}
            item["messages"][1]["content"] = content
            assert index.check_and_add(item, ["x"], 20) == []
            assert "similar_question_requires_review" in item["heuristic_review_notes"]
        malformed_notes = {**deepcopy(first), "sample_id": "bad-notes", "heuristic_review_notes": True}
        malformed_notes["messages"][1]["content"] = "Maize, under the stated conditions."
        assert index.check_and_add(malformed_notes, ["x"], 20) == []
        assert malformed_notes["original_heuristic_review_notes"] is True
        for identity, observation in (("followup-a", "Yield is 2."), ("followup-b", "Yield is 3.")):
            item = {
                "sample_id": identity,
                "messages": [
                    {"role": "user", "content": "Give an observation."},
                    {"role": "assistant", "content": observation},
                    {"role": "user", "content": "Double it."},
                    {"role": "assistant", "content": "4" if identity.endswith("a") else "6"},
                ],
            }
            assert index.check_and_add(item, ["x"], 20) == []
    finally:
        index.close()
    resumed = DuplicateIndex(tmp_path / "duplicates.sqlite3")
    try:
        assert resumed.check_and_add({**deepcopy(first), "sample_id": "new-copy"}, [], 20) == ["exact_duplicate"]
    finally:
        resumed.close()


def test_probe_repairs_ids_and_ignores_difficulty_without_losing_supported_targets() -> None:
    base = {
        "topic_id": "same",
        "topic": "Crop identity",
        "source_scope": "x",
        "evidence_anchors": [{"chunk_id": "x", "quote": "maize"}],
    }
    other = {
        **base,
        "topic": "Numerical observations",
        "evidence_anchors": [{"chunk_id": "x", "quote": "2 and 3"}],
        "difficulty": "hard",
        "required_companion_evidence": ["x"],
    }
    accepted, rejected = partition_topics({"topics": [base, other, base]}, evidence())
    assert len(accepted) == 2 and len(rejected) == 1
    assert accepted[0]["topic_id"] != accepted[1]["topic_id"]
    assert "difficulty" not in accepted[1]
    recovered, rejected = partition_topics(
        {"topics": [{"topic": "Crop", "evidence_anchors": base["evidence_anchors"]}]}, evidence()
    )
    assert recovered[0]["topic_id"] and recovered[0]["source_scope"] == "x" and not rejected


@pytest.mark.parametrize(
    "item",
    [
        None,
        {"topic": ""},
        {"topic": "Crop", "evidence_anchors": [{"chunk_id": [], "quote": "maize"}]},
        {
            "topic": "Crop",
            "evidence_anchors": [{"chunk_id": "x", "quote": "maize"}],
            "required_companion_evidence": ["absent"],
        },
    ],
)
def test_unusable_or_unavailable_probe_targets_are_isolated(item: Any) -> None:
    accepted, rejected = partition_topics({"topics": [item]}, evidence())
    assert not accepted and len(rejected) == 1
