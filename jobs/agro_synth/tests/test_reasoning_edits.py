# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from data_designer.errors import DataDesignerError
from jobs.agro_synth.clarification import dialogue
from jobs.agro_synth.policy import canonical
from jobs.agro_synth.preparation import exports
from jobs.agro_synth.tests.test_clarification import Client, backend, blueprint, system, task
from jobs.agro_synth.tests.test_separate_turns import request
from jobs.agro_synth.turns import native, pipeline, reasoning

RAW = "Need use the supplied material. Wait, 100 - 50 = 50 ha. The study may not generalize."
EDIT = {"before": "Need use the supplied material.", "after": ""}
CLEAN = " Wait, 100 - 50 = 50 ha. The study may not generalize."


def test_instruction_sentence_selection_has_no_neighbors_and_preserves_offsets() -> None:
    trace = "Keep this. The system says be concise. Leave that!\nAs instruções pedem clareza. Normal text."
    selected = reasoning.instruction_sentences(trace)
    assert [s["text"] for s in selected] == ["The system says be concise.", "As instruções pedem clareza."]
    assert all(trace[s["start"] : s["end"]] == s["text"] for s in selected)


@pytest.mark.parametrize("word", ["prompt", "prompts", "system", "systems", "instruction", "instructions",
                                      "sistema", "sistemas", "instrução", "instruções", "INSTRUÇÕES",
                                      "background", "provided", "supplied", "fornecido", "fornecidas",
                                      "hidden", "internal", "interno", "interna", "internas", "oververbosity"])
def test_instruction_sentence_keywords(word: str) -> None:
    assert reasoning.instruction_sentences(f"The {word} is here.")


def test_keyword_selection_does_not_include_study_or_partial_word_matches() -> None:
    assert reasoning.instruction_sentences("A study of ecosystems. Systematic analysis. Source text. Internally.") == []


def test_expanded_keyword_selection_still_excludes_neighbor_sentences() -> None:
    trace = "Leave this. O estudo fornecido trata de milho. Preserve this too. Desired oververbosity 9. Last sentence."
    assert [s["text"] for s in reasoning.instruction_sentences(trace)] == [
        "O estudo fornecido trata de milho.", "Desired oververbosity 9."
    ]


@pytest.mark.parametrize("separator", [" ", "\n"])
def test_scientific_cultivar_abbreviation_does_not_truncate_a_selected_sentence(separator: str) -> None:
    sentence = f"Background study: Megathyrsus maximus cv.{separator}Mombaça was measured."
    trace = "Previous sentence. " + sentence + " Next sentence."
    selected = reasoning.instruction_sentences(trace)
    assert [s["text"] for s in selected] == [sentence]
    assert all(trace[s["start"] : s["end"]] == s["text"] for s in selected)


def test_scientific_genus_initials_stay_inside_their_selected_sentence() -> None:
    sentence = "Background gives rates for U. ruziziensis and C. spectabilis."
    assert [s["text"] for s in reasoning.instruction_sentences(sentence + " Unselected sentence.")] == [sentence]


def test_sentence_editor_cannot_change_an_unselected_sentence() -> None:
    trace = "The system says be concise. The study is limited."
    selected = reasoning.instruction_sentences(trace)
    assert reasoning.apply_sentence_edits(trace, [{"before": "The system says ", "after": ""}], selected)
    with pytest.raises(ValueError, match="outside the selected"):
        reasoning.apply_sentence_edits(trace, [{"before": "study", "after": "paper"}], selected)


def test_verbosity_setting_number_can_be_removed_without_touching_factual_numbers() -> None:
    raw = "Desired oververbosity 9. Yield is 9 kg. Wait, 100 - 50 = 50 ha."
    assert reasoning.apply_edits(raw, [{"before": "Desired oververbosity 9. ", "after": ""}]) == (
        "Yield is 9 kg. Wait, 100 - 50 = 50 ha."
    )


@pytest.mark.parametrize(
    ("original", "result"),
    [
        ("Desired oververbosity 9. Yield is 9 kg.", "Yield is 8 kg."),
        ("Desired oververbosity 9. Yield is 9 kg.", "Desired oververbosity 9."),
        ("Desired oververbosity 9. Yield is 9 kg.", "Desired oververbosity 8. Yield is 9 kg."),
        ("Yield is 9 kg.", "Desired oververbosity 9. Yield is 9 kg."),
        ("Desired oververbosity 9. Yield is 9 kg.", "Desired oververbosity 9. Oververbosity 9. Yield is 9 kg."),
        ("Desired oververbosity 9.0. Yield is 9 kg.", "Yield is 9 kg."),
    ],
)
def test_verbosity_exception_cannot_change_facts_or_add_or_change_setting_values(original: str, result: str) -> None:
    assert not reasoning.numeric_content_preserved(original, result)


def test_disjoint_edits_use_original_offsets_and_preserve_every_other_character() -> None:
    assert (
        reasoning.apply_edits("ABC def XYZ", [{"before": "XYZ", "after": "y"}, {"before": "ABC", "after": "x"}])
        == "x def y"
    )
    assert reasoning.apply_edits(RAW, [EDIT]) == CLEAN
    assert reasoning.apply_edits(RAW, []) == RAW


def test_word_limit_excludes_long_unchanged_matching_context() -> None:
    context = " ".join(f"context{n}" for n in range(80))
    before = context + " privately supplied material"
    after = context + " material"
    assert reasoning.changed_words(before, after) == (2, 0)
    assert reasoning.apply_edits(before, [{"before": before, "after": after}]) == after


@pytest.mark.parametrize("count", [10, 11])
def test_word_limit_boundary_for_deletions_and_insertions(count: int) -> None:
    words = " ".join(f"word{chr(97 + n)}" for n in range(count))
    for original, edit in [
        (words + " remaining", {"before": words + " ", "after": ""}),
        ("remaining", {"before": "remaining", "after": words + " remaining"}),
    ]:
        if count == 10:
            assert reasoning.apply_edits(original, [edit])
        else:
            with pytest.raises(ValueError, match="10-word"):
                reasoning.apply_edits(original, [edit])


def test_adjacent_small_edits_cannot_bypass_word_limit() -> None:
    left = "alpha beta gamma delta epsilon zeta"
    right = "eta theta iota kappa lambda mu"
    edits = [{"before": left, "after": ""}, {"before": right, "after": ""}]
    with pytest.raises(ValueError, match="Adjacent"):
        reasoning.apply_edits(left + " ; " + right + " remaining", edits)
    # Separate occurrences do not share a global ten-word quota.
    assert reasoning.apply_edits(left + " substantive reasoning separates mentions " + right, edits) == (
        " substantive reasoning separates mentions "
    )


@pytest.mark.parametrize(
    "text,edits",
    [
        (RAW, {}),
        (RAW, [{"before": "absent", "after": ""}]),
        ("same same", [{"before": "same", "after": ""}]),
        ("abcdef", [{"before": "abc", "after": ""}, {"before": "bcde", "after": ""}]),
        (RAW, [{"before": "100", "after": "200"}]),
        (RAW, [{"before": "", "after": "x"}]),
        (RAW, [{"before": "Need", "after": "Need", "reason": "extra"}]),
        ("all", [{"before": "all", "after": ""}]),
    ],
)
def test_invalid_edits_are_never_fuzzy_matched_or_partially_applied(text: str, edits: Any) -> None:
    with pytest.raises(ValueError):
        reasoning.apply_edits(text, edits)


@pytest.mark.parametrize("category", ["ordinary", "clarification", "everyday_farming"])
def test_native_editor_integrates_with_each_dialogue_and_resumes(tmp_path: Path, category: str) -> None:
    user = (
        canonical({"question": "Compare the two areas.", "user_turns": 1})
        if category == "ordinary"
        else canonical({"message": "Compare the two areas."})
    )
    replies = [user, ("The difference is 50 ha.", RAW, "stop")]
    if category != "ordinary":
        replies.append(canonical({"done": True}))
    replies.append(canonical([EDIT]))
    client = Client(replies)
    b = backend(tmp_path, client)
    b.reasoning_edits_enabled = True

    async def generate() -> dict:
        if category == "ordinary":
            return json.loads(await pipeline.generate(b, request()))
        return await dialogue.generate(b, blueprint(), request()["evidence"], "Portuguese", 2, category=category)

    result = asyncio.run(generate())
    assert result["messages"][-1]["content"] == "The difference is 50 ha."
    assert result["assistant_reasoning"] == [{"message_index": 1, "reasoning_content": CLEAN}]
    assert result["assistant_reasoning_raw"] == [{"message_index": 1, "reasoning_content": RAW}]
    assert result["assistant_reasoning_edits"][0]["edits"] == [EDIT]
    assert result["assistant_reasoning_edits"][0]["status"] == "edited"
    sent = client.requests[-1]
    assert system(sent) == reasoning.SYSTEM
    assert sent.extra_body["chat_template_kwargs"] == {"enable_thinking": True, "reasoning_effort": "low"}
    assert sent.max_tokens == 32768
    assert "Need use the supplied material." in task(sent)
    assert "Wait, 100 - 50" not in task(sent)
    assert task(sent).endswith(reasoning.FINAL_PROHIBITION)
    assert task(sent).rfind("</response_schema>") < task(sent).rfind(reasoning.FINAL_PROHIBITION)
    assert "PRIVATE_PLAN_SECRET" not in task(sent)
    assert "PRIVATE_SOURCE_SENTINEL" not in task(sent)
    assert "PRIVATE_HISTORY_SENTINEL" not in task(sent)
    count = len(client.requests)
    assert asyncio.run(generate()) == result
    assert len(client.requests) == count
    exported = exports.training_row(result)
    assert exported["assistant_reasoning_raw"] == result["assistant_reasoning_raw"]
    assert exported["assistant_reasoning_edits"] == result["assistant_reasoning_edits"]


def test_empty_array_preserves_clean_trace_and_numeric_edit_keeps_raw_only(tmp_path: Path) -> None:
    for name, edits, expected in [("empty", [], "unchanged"), ("bad", [{"before": "100", "after": "200"}], "invalid")]:
        client = Client([canonical(edits)])
        b = backend(tmp_path / name, client)
        b.reasoning_edits_enabled = True
        state = {
            "messages": [{"role": "user", "content": "Question"}, {"role": "assistant", "content": "Answer"}],
            "assistant_reasoning": [{"message_index": 1, "reasoning_content": RAW}],
            "pass_trace_ids": [],
        }
        asyncio.run(reasoning.finish(b, state, b.turn_root / "state.json"))
        assert state["assistant_reasoning_edits"][0]["status"] == expected
        assert state["assistant_reasoning_raw"][0]["reasoning_content"] == RAW
        assert state["messages"][-1]["content"] == "Answer"
        assert state["assistant_reasoning"] == ([] if expected == "invalid" else state["assistant_reasoning_raw"])


def test_no_keyword_trace_is_preserved_without_a_provider_call_and_audits(tmp_path: Path) -> None:
    from jobs.agro_synth.delivery_audit import validate_row
    from jobs.agro_synth.tests.test_delivery_audit import row

    client = Client([])
    b = backend(tmp_path, client)
    b.reasoning_edits_enabled = True
    value = row()
    value["assistant_reasoning"] = [{"message_index": 1, "reasoning_content": "100 - 50 = 50 ha."}]
    value["pass_trace_ids"] = []
    asyncio.run(reasoning.finish(b, value, tmp_path / "state.json"))
    assert client.requests == [] and value["pass_trace_ids"] == []
    assert value["assistant_reasoning"] == value["assistant_reasoning_raw"]
    assert value["assistant_reasoning_edits"][0]["trace_id"].startswith("no-keywords:")
    validate_row(exports.training_row(value))
    value["assistant_reasoning_edits"][0]["trace_id"] += "tampered"
    with pytest.raises(ValueError, match="local reasoning-selection"):
        validate_row(value)


def test_main_profiles_enable_reasoning_editing() -> None:
    for name in ("config.example.json", "config.qwen.example.json"):
        value = json.loads((Path(__file__).parents[1] / name).read_text())
        assert value["reasoning_editing"]["enabled"] is True
        assert native.assistant_config(value)["max_output_tokens"] == 32768
        assert value["models"]["generation"]["max_output_tokens"] == 5000


def test_editor_rejects_a_patch_to_unselected_reasoning(tmp_path: Path) -> None:
    client = Client([canonical([{"before": "The study may not generalize.", "after": "It generalizes."}])])
    b = backend(tmp_path, client)
    b.reasoning_edits_enabled = True
    value = {"messages": [{"role": "user", "content": "Question"}, {"role": "assistant", "content": "Answer"}],
             "assistant_reasoning": [{"message_index": 1, "reasoning_content": RAW}], "pass_trace_ids": []}
    asyncio.run(reasoning.finish(b, value, tmp_path / "state.json"))
    assert value["assistant_reasoning"] == []
    assert value["assistant_reasoning_edits"][0]["status"] == "invalid"
    assert "outside the selected" in value["assistant_reasoning_edits"][0]["error"]


def test_interrupted_editor_resumes_without_regenerating_conversation(tmp_path: Path) -> None:
    client = Client(
        [canonical({"question": "Compare", "user_turns": 1}), ("Answer", RAW, "stop"), ConnectionError("interrupted")]
    )
    b = backend(tmp_path, client)
    b.reasoning_edits_enabled = True
    with pytest.raises(DataDesignerError):
        asyncio.run(pipeline.generate(b, request()))
    client.replies.append(canonical([EDIT]))
    result = json.loads(asyncio.run(pipeline.generate(b, request())))
    assert len(client.requests) == 4
    assert result["messages"][-1]["content"] == "Answer"
    assert result["assistant_reasoning"][0]["reasoning_content"] == CLEAN


def test_final_prohibition_follows_schema_and_native_correction_feedback(tmp_path: Path) -> None:
    client = Client([canonical([{"before": "supplied material"}]), canonical([])])
    b = backend(tmp_path, client)
    b.reasoning_edits_enabled = True
    state = {
        "messages": [{"role": "user", "content": "Question"}, {"role": "assistant", "content": "Answer"}],
        "assistant_reasoning": [{"message_index": 1, "reasoning_content": RAW}],
        "pass_trace_ids": [],
    }
    asyncio.run(reasoning.finish(b, state, tmp_path / "state.json"))
    assert len(client.requests) == 2
    for sent in client.requests:
        last = sent.messages[-1]
        text = "".join(block["text"] for block in last["content"])
        assert last["role"] == "user"
        assert text.endswith(reasoning.FINAL_PROHIBITION)
        assert text.count(reasoning.FINAL_PROHIBITION) == 1


def test_pass_temperature_and_low_effort_reach_client_without_changing_base_model(tmp_path: Path) -> None:
    client = Client([canonical([])])
    b = backend(tmp_path, client)
    model = b.models["generation"]
    model._model_config.inference_parameters.temperature = 0.7
    model._model_config.inference_parameters.extra_body = {"chat_template_kwargs": {"enable_thinking": False}}
    config = {
        **b.settings["models"]["generation"],
        "temperature": 0.0,
        "extra_body": {"chat_template_kwargs": {"reasoning_effort": "low"}},
    }
    reply = asyncio.run(
        native.run(
            model,
            "reasoning_edit",
            "Review this trace.",
            config,
            b.identity,
            b.encoder,
            tmp_path / "passes",
            thinking=True,
            max_user_turns=4,
            column_config=reasoning.column(),
            final_instruction=reasoning.FINAL_PROHIBITION,
        )
    )
    assert reply["valid"]
    sent = client.requests[0]
    assert sent.temperature == 0.0
    assert sent.extra_body["chat_template_kwargs"] == {"enable_thinking": True, "reasoning_effort": "low"}
    assert model._model_config.inference_parameters.temperature == 0.7
    assert model._model_config.inference_parameters.extra_body == {"chat_template_kwargs": {"enable_thinking": False}}


def test_delivery_audit_reconstructs_edits_and_detects_tampering() -> None:
    from jobs.agro_synth.delivery_audit import validate_row
    from jobs.agro_synth.tests.test_delivery_audit import row

    value = row()
    value["assistant_reasoning_raw"] = [{"message_index": 1, "reasoning_content": RAW}]
    value["assistant_reasoning"] = [{"message_index": 1, "reasoning_content": CLEAN}]
    value["assistant_reasoning_edits"] = [
        {"message_index": 1, "edits": [EDIT], "trace_id": "pass", "status": "edited", "error": None}
    ]
    validate_row(value)
    value["assistant_reasoning"][0]["reasoning_content"] += " tampered"
    with pytest.raises(ValueError, match="disagrees"):
        validate_row(value)


def test_editing_is_opt_in_and_disabled_without_assistant_thinking(tmp_path: Path) -> None:
    from jobs.agro_synth.turns.run import call_budget

    b = backend(tmp_path, Client([]))
    assert reasoning.policy(b) == "disabled"
    b.reasoning_edits_enabled = True
    b.assistant_thinking = False
    assert reasoning.policy(b) == "disabled"
    state = {"assistant_reasoning": [{"message_index": 1, "reasoning_content": RAW}]}
    asyncio.run(reasoning.finish(b, state, tmp_path / "unused.json"))
    assert state == {"assistant_reasoning": [{"message_index": 1, "reasoning_content": RAW}]}
    assert call_budget([])["totals"]["reasoning_edit_calls_maximum"] == 0
