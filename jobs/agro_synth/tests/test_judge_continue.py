# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import asyncio
import hashlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from jobs.agro_synth.models import parse_json_response as read_json_response
from jobs.agro_synth.policy import canonical, digest, load_settings, read_json, save_json
from jobs.agro_synth.prompts import SYSTEM, judge_prompt
from jobs.agro_synth.runner import Job
from jobs.agro_synth.sauron.judge_continue import (
    CONTRACT,
    MAX_ATTEMPTS,
    ContinuingJudgeJob,
    JudgeOnlyBackend,
    check_output_contract,
    check_semantic_calibration,
    constrained_settings,
    judgment_error,
    score_prompt,
    valid_judgment,
    verify_previous_failure,
)
from jobs.agro_synth.sauron.native_judge import judge_column
from jobs.agro_synth.tests.test_job import FakeBackend, make_corpus


def native_reply(reason: str, score: int) -> str:
    return canonical({"native_response": canonical({"overall": {"reasoning": reason, "score": score}})})


def hashes(paths: list[Path]) -> dict[Path, str]:
    return {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


class JudgeBackend:
    def __init__(self, *, always_bad: bool = False) -> None:
        self.calls = 0
        self.always_bad = always_bad

    async def complete(self, role: str, prompt: str) -> str:
        assert role == "judge", "Continuation must never generate a conversation"
        self.calls += 1
        if self.always_bad or self.calls == 1:
            return '{"score":4 "reason":"malformed JSON"}'
        return native_reply(
            "The answer accurately explains the fictional crop and is fully supported by the source passage.", 4
        )


def test_resume_preserves_existing_samples_scores_and_bad_cache(tmp_path: Path) -> None:
    corpus = make_corpus(tmp_path / "seed", {"prose": 1})
    settings = load_settings(Path(__file__).parents[1] / "config.example.json")
    output = tmp_path / "out"
    identity = {"fake": "unchanged"}
    original = Job(corpus, corpus.groups(), settings, output, FakeBackend(), identity, publish=False, quiet=True)
    asyncio.run(original.run("generate"))
    samples = list(original.accepted())
    existing = output / "judges" / f"{samples[0]['sample_id']}.json"
    save_json(existing, {"sample_id": samples[0]["sample_id"], "score": 3, "reason": "Previously saved"})
    second = samples[1]
    old_v1 = output / "judges" / "reason_first_v1" / f"{second['sample_id']}.json"
    save_json(old_v1, {"sample_id": second["sample_id"], "reason": ":", "score": 5, "contract": "reason_first_v1"})
    evidence = corpus.evidence(original.group_lookup[second["group_id"]])
    old_prompt = judge_prompt(second, evidence)
    request_id = digest({"role": "judge", "system": SYSTEM, "prompt": old_prompt, "models": identity})
    cached = output / "requests" / request_id[:2] / f"{request_id}.json"
    save_json(cached, {"role": "judge", "response": '{"score":4 "reason":"original bad response"}', "seconds": 1})
    old_retry_files = []
    for index in range(MAX_ATTEMPTS):
        path = output / "judge_retries" / second["sample_id"] / f"{index:02d}.json"
        save_json(path, {"status": "invalid", "request_id": request_id, "attempt": index + 1})
        old_retry_files.append(path)
    preserved = (
        list((output / "groups").glob("*/*.json"))
        + list((output / "requests").glob("*/*.json"))
        + list((output / "exports/raw").glob("*.jsonl"))
        + [output / "binding.json", output / "selection.json", existing, old_v1]
        + old_retry_files
    )
    before = hashes(preserved)
    backend = JudgeBackend()
    resumed = ContinuingJudgeJob(
        corpus, corpus.groups(), settings, output, backend, identity, publish=False, quiet=True
    )
    report = asyncio.run(resumed.run("judge"))
    assert report["raw"]["samples"] == report["filtered"]["samples"] == len(samples)
    assert hashes(preserved) == before
    assert resumed.run_id == original.run_id
    assert backend.calls == len(samples) + 1  # Re-evaluate all under the corrected policy; one invalid reply retried.
    assert any(read_json(path)["status"] == "invalid" for path in (output / "judge_retries" / CONTRACT).rglob("*.json"))
    new_judge = read_json(resumed.judgment_path(second))
    assert new_judge["contract"] == CONTRACT and new_judge["reason"]
    second_backend = JudgeBackend(always_bad=True)
    again = ContinuingJudgeJob(
        corpus, corpus.groups(), settings, output, second_backend, identity, publish=False, quiet=True
    )
    asyncio.run(again.run("judge"))
    assert second_backend.calls == 0


def test_invalid_judge_retries_are_bounded_across_restarts(tmp_path: Path) -> None:
    corpus = make_corpus(tmp_path / "seed", {"prose": 1})
    settings = load_settings(Path(__file__).parents[1] / "config.example.json")
    output = tmp_path / "out"
    original = Job(corpus, corpus.groups(), settings, output, FakeBackend(), {}, publish=False, quiet=True)
    asyncio.run(original.run("generate"))
    sample = next(original.accepted())
    raw_hashes = hashes(list((output / "exports/raw").glob("*.jsonl")))
    backend = JudgeBackend(always_bad=True)
    for _ in range(2):
        job = ContinuingJudgeJob(corpus, corpus.groups(), settings, output, backend, {}, publish=False, quiet=True)
        try:
            asyncio.run(job.judge_one(sample, asyncio.Semaphore(1)))
            assert sample["sample_id"] in job.skipped
        finally:
            job.duplicates.close()
            job.progress.close()
    assert backend.calls == MAX_ATTEMPTS
    assert hashes(list((output / "exports/raw").glob("*.jsonl"))) == raw_hashes
    assert not (output / "judges" / f"{sample['sample_id']}.json").exists()


def test_schema_changes_only_judge_inference_not_original_settings() -> None:
    settings = load_settings(Path(__file__).parents[1] / "config.qwen.example.json")
    before = canonical(settings)
    effective = constrained_settings(settings)
    assert canonical(settings) == before
    assert effective["models"]["probe"] == settings["models"]["probe"]
    assert effective["models"]["generation"] == settings["models"]["generation"]
    assert "response_format" not in effective["models"]["judge"]["extra_body"]
    column = judge_column()
    assert column.column_type == "llm-judge"
    assert list(column.scores[0].options) == [1, 2, 3, 4, 5]
    assert effective["models"]["judge"]["temperature"] == settings["models"]["judge"]["temperature"]
    assert effective["models"]["judge"]["max_output_tokens"] == 32768
    assert effective["models"]["judge"]["extra_body"]["presence_penalty"] == 0.0


def test_judge_backend_retains_native_finish_reason(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = load_settings(Path(__file__).parents[1] / "config.qwen.example.json")

    class Messages:
        @staticmethod
        def as_system(text: str) -> dict:
            return {"role": "system", "content": text}

        @staticmethod
        def as_user(text: str) -> dict:
            return {"role": "user", "content": text}

    monkeypatch.setitem(sys.modules, "data_designer.engine.models.utils", SimpleNamespace(ChatMessage=Messages))

    class Facade:
        async def acompletion(self, messages: list, **kwargs: object) -> object:
            assert messages[-1]["content"] == "test prompt"
            return SimpleNamespace(
                message=SimpleNamespace(content='{"score":', reasoning_content=None),
                choices=[SimpleNamespace(finish_reason="length")],
                raw={"usage": {"completion_tokens": 700}},
            )

    backend = JudgeOnlyBackend.__new__(JudgeOnlyBackend)
    backend.settings = settings
    backend.models = {"judge": Facade()}
    backend.encoder = SimpleNamespace(encode=lambda *args, **kwargs: [])
    backend.response_diagnostics = {}
    assert read_json_response(asyncio.run(backend.complete("judge", "test prompt")))["native_response"] == '{"score":'
    diagnostics = backend.response_diagnostics[digest("test prompt")]
    assert diagnostics["finish_reason"] == "length"
    assert diagnostics["completion_tokens"] == 700
    assert diagnostics["reasoning_chars"] == 0
    with pytest.raises(RuntimeError, match="cannot probe"):
        asyncio.run(backend.complete("generation", "test prompt"))


def test_actual_model_format_check_stops_before_dataset_on_failure(tmp_path: Path) -> None:
    class Backend:
        response_diagnostics: dict = {}

        def __init__(self, response: str) -> None:
            self.response = response

        async def complete(self, role: str, prompt: str) -> str:
            assert role == "judge"
            return self.response

    asyncio.run(check_output_contract(Backend('{"score":'), tmp_path))
    asyncio.run(
        check_output_contract(
            Backend(
                native_reply("The response follows the requested format and provides a complete final assessment.", 3)
            ),
            tmp_path,
        )
    )
    records = [read_json(path) for path in (tmp_path / "judge_contract_checks").glob("*.json")]
    assert sorted(record["valid"] for record in records) == [False, True]


def test_only_conversation_is_graded_not_generated_annotations(tmp_path: Path) -> None:
    corpus = make_corpus(tmp_path / "seed", {"prose": 1})
    group = corpus.groups()[0]
    sample = {
        "messages": [
            {"role": "user", "content": "What is the crop?"},
            {"role": "assistant", "content": "The fictional test crop."},
        ],
        "category": "knowledge_explanation",
        "difficulty": "hard",
        "answer_summary": "ANNOTATION_NOT_AN_ANSWER",
        "evidence_anchors": [{"quote": "Pampa source typo, not an assistant claim"}],
        "calculation": {"hidden": "METADATA_NOT_A_CONVERSATION"},
    }
    prompt = score_prompt(sample, corpus.evidence(group))
    assert sample["messages"][0]["content"] in prompt
    assert "<AVAILABLE_INPUT>" in prompt
    assert sample["messages"][1]["content"] in prompt
    assert "ANNOTATION_NOT_AN_ANSWER" not in prompt
    assert "Pampa source typo" not in prompt
    assert "METADATA_NOT_A_CONVERSATION" not in prompt
    assert "PRIVATE_REFERENCE" in prompt and "reasoning before each score" in prompt


def test_actual_exhausted_case_is_checked_before_queue(tmp_path: Path) -> None:
    corpus = make_corpus(tmp_path / "seed", {"prose": 1})
    settings = load_settings(Path(__file__).parents[1] / "config.example.json")
    output = tmp_path / "out"
    original = Job(corpus, corpus.groups(), settings, output, FakeBackend(), {}, publish=False, quiet=True)
    asyncio.run(original.run("generate"))
    sample = next(original.accepted())
    for i in range(MAX_ATTEMPTS):
        save_json(output / "judge_retries" / sample["sample_id"] / f"{i:02d}.json", {"status": "invalid"})
    backend = JudgeBackend()
    job = ContinuingJudgeJob(corpus, corpus.groups(), settings, output, backend, {}, publish=False, quiet=True)
    try:
        asyncio.run(verify_previous_failure(job))
        assert job.judgment_path(sample).is_file()
        assert backend.calls == 2
    finally:
        job.duplicates.close()
        job.progress.close()


@pytest.mark.parametrize("reason", [":", ",", ".", ":" * 100, ',\n    "score": 5\n}', " " * 100])
def test_rejects_actual_uploaded_empty_assessments(reason: str) -> None:
    assert not valid_judgment({"reason": reason, "score": 5})


def test_rejects_unresolved_deliberation_but_accepts_long_assessments() -> None:
    reason = (
        "The answer contains a significant factual error about the institution. "
        "Wait, the Portuguese and English names actually describe the same entity."
    )
    assert "deliberation" in judgment_error({"reason": reason, "score": 5})
    assert valid_judgment({"reason": "A correct explanation of the source. " * 80, "score": 5})
    assert valid_judgment(
        {
            "reason": "The source names IPAM as Cerrado coordinator, matching the answer. The Pampa typo is not an assistant claim.",
            "score": 5,
        }
    )


def test_real_calibration_controls_separate_visible_and_private_inputs() -> None:
    cases = read_json(Path(__file__).parents[1] / "sauron/judge_calibration.json")
    missing, supplied, correct, incorrect = cases[:4]
    assert missing["sample"]["messages"][0]["content"] in supplied["sample"]["messages"][0]["content"]
    assert missing["evidence"] == supplied["evidence"]
    assert "43.419.310" not in missing["sample"]["messages"][0]["content"]
    assert "43.419.310" in supplied["sample"]["messages"][0]["content"]
    assert missing["maximum_score"] == incorrect["maximum_score"] == 2
    assert supplied["minimum_score"] == correct["minimum_score"] == 3
    assert correct["evidence"] == incorrect["evidence"]
    prompt = score_prompt(missing["sample"], missing["evidence"])
    assert "MUST score 1 or 2" in prompt
    assert "Ordinary general knowledge can stand alone" in prompt
    assert prompt.index("<PRIVATE_REFERENCE>") < prompt.index("<CANDIDATE_TURNS>")


@pytest.mark.parametrize("miss_missing_inputs", [False, True])
def test_semantic_calibration_records_known_false_positive(tmp_path: Path, miss_missing_inputs: bool) -> None:
    class Backend:
        response_diagnostics: dict = {}

        def __init__(self) -> None:
            self.index = 0

        async def complete(self, role: str, prompt: str) -> str:
            cases = read_json(Path(__file__).parents[1] / "sauron/judge_calibration.json")
            score = cases[self.index]["minimum_score"]
            if self.index == 0 and miss_missing_inputs:
                score = 5
            self.index += 1
            return native_reply(
                "The conversation was checked against the private source with explicit attention to the required numerical inputs.",
                score,
            )

    backend = Backend()
    asyncio.run(check_semantic_calibration(backend, tmp_path))
    results = read_json(next((tmp_path / "judge_contract_checks").glob("semantic_*.json")))["results"]
    assert len(results) == len(read_json(Path(__file__).parents[1] / "sauron/judge_calibration.json"))
    assert results[0]["passed"] is not miss_missing_inputs


def test_punctuation_reply_is_retried_with_feedback_not_saved_as_a_judgment(tmp_path: Path) -> None:
    class Backend:
        def __init__(self) -> None:
            self.prompts: list[str] = []

        async def complete(self, role: str, prompt: str) -> str:
            self.prompts.append(prompt)
            return native_reply(
                ":"
                if len(self.prompts) == 1
                else "The response correctly identifies the fictional crop and explains its use based on the reference passage.",
                4,
            )

    corpus = make_corpus(tmp_path / "seed", {"prose": 1})
    settings = load_settings(Path(__file__).parents[1] / "config.example.json")
    output = tmp_path / "out"
    original = Job(corpus, corpus.groups(), settings, output, FakeBackend(), {}, publish=False, quiet=True)
    asyncio.run(original.run("generate"))
    backend = Backend()
    job = ContinuingJudgeJob(corpus, corpus.groups(), settings, output, backend, {}, publish=False, quiet=True)
    try:
        sample = next(job.accepted())
        asyncio.run(job.judge_one(sample, asyncio.Semaphore(1)))
        assert len(backend.prompts) == 2
        assert "Previous reply was invalid" in backend.prompts[1]
        assert read_json(job.judgment_path(sample))["reason"] != ":"
    finally:
        job.duplicates.close()
        job.progress.close()


def test_each_answer_is_separated_from_its_available_input() -> None:
    messages = [
        {"role": "user", "content": "Compare the dataset values."},
        {"role": "assistant", "content": "HIDDEN_VALUES_INTRODUCED_HERE"},
        {"role": "user", "content": "Now double the previous result."},
        {"role": "assistant", "content": "THE_SECOND_ANSWER"},
    ]
    prompt = score_prompt({"messages": messages}, {"chunks": []})
    turns = prompt.split("<CANDIDATE_TURNS>\n")[1].split("\n</CANDIDATE_TURNS>")[0]
    first, second = turns.split("ASSISTANT TURN 4")
    assert "HIDDEN_VALUES" not in first.split("<CANDIDATE_ANSWER>")[0]
    assert messages[1]["content"] in first.split("<CANDIDATE_ANSWER>")[1]
    assert messages[1]["content"] in second.split("<CANDIDATE_ANSWER>")[0]
    assert messages[3]["content"] in second.split("<CANDIDATE_ANSWER>")[1]


def test_source_study_re_evaluation_is_not_confused_with_self_correction() -> None:
    assert valid_judgment(
        {
            "reason": "The answer accurately describes the study's re-evaluation of soil phosphorus critical values and its stated conclusions.",
            "score": 5,
        }
    )


def test_new_judge_model_preserves_binding_and_separates_scores(tmp_path: Path) -> None:
    corpus = make_corpus(tmp_path / "seed", {"prose": 1})
    settings = load_settings(Path(__file__).parents[1] / "config.example.json")
    output = tmp_path / "out"
    original_identity = {"endpoint": "http://original", "models": {"generation": "original-model"}}
    original = Job(
        corpus, corpus.groups(), settings, output, FakeBackend(), original_identity, publish=False, quiet=True
    )
    asyncio.run(original.run("generate"))
    preserved = [output / "binding.json", *list((output / "exports/raw").glob("*.jsonl"))]
    before = hashes(preserved)
    paths = []
    for name in ("new-judge-a", "new-judge-b"):
        backend = JudgeBackend()
        backend.identity = {"endpoint": "http://new", "models": {"judge": name}}
        job = ContinuingJudgeJob(
            corpus, corpus.groups(), settings, output, backend, original_identity, publish=False, quiet=True
        )
        try:
            sample = next(job.accepted())
            asyncio.run(job.judge_one(sample, asyncio.Semaphore(1)))
            assert job.caller.identity["models"]["judge"] == name
            assert job.run_id == original.run_id
            paths.append(job.judgment_path(sample))
        finally:
            job.duplicates.close()
            job.progress.close()
    assert paths[0] != paths[1] and all(path.is_file() for path in paths)
    assert hashes(preserved) == before


def test_category_specific_review_rules_cover_every_generation_category() -> None:
    from jobs.agro_synth.policy import CATEGORIES

    styles = read_json(Path(__file__).parents[1] / "sauron/judge_styles.json")
    assert set(styles) == {category for categories in CATEGORIES.values() for category in categories} | {
        "clarification",
        "everyday_farming",
    }
    for category, instruction in styles.items():
        prompt = score_prompt({"category": category, "messages": []}, {"chunks": []})
        assert instruction in prompt
        assert "example" not in instruction.casefold()
    with pytest.raises(ValueError, match="Unknown conversation category"):
        score_prompt({"category": "not-a-category", "messages": []}, {})


def test_guidance_to_wait_is_not_judge_deliberation() -> None:
    assert valid_judgment(
        {
            "reason": "The answer correctly recommends that the farmer wait until soil moisture and the required timing coincide.",
            "score": 5,
        }
    )


@pytest.mark.parametrize("fenced", [False, True])
def test_native_judge_recipe_parses_actual_nested_response(fenced: bool) -> None:
    from jobs.agro_synth.sauron.native_judge import decode_native_judgment

    reason = "The answer correctly describes the soil process and preserves the qualifications stated in the source."
    raw = canonical({"overall": {"reasoning": reason, "score": 4}})
    if fenced:
        raw = "```json\n" + raw + "\n```"
    assert decode_native_judgment({"native_response": raw}) == {"reason": reason, "score": 4}


@pytest.mark.parametrize(
    "raw",
    [
        '{"overall":{"reasoning":"A complete assessment","score":6}}',
        '{"reason":"The old flat output is not the native response schema.","score":4}',
        ":",
    ],
)
def test_native_judge_rejects_wrong_scale_or_old_flat_response(raw: str) -> None:
    from jobs.agro_synth.sauron.native_judge import decode_native_judgment

    with pytest.raises(ValueError, match="Invalid native judge response"):
        decode_native_judgment({"native_response": raw})


def test_native_schema_has_only_current_category_and_no_demonstrations() -> None:
    import json

    from data_designer.engine.column_generators.utils.prompt_renderer import create_response_recipe

    styles = read_json(Path(__file__).parents[1] / "sauron/judge_styles.json")
    for category, style in styles.items():
        column = judge_column(category)
        assert len(column.scores) == 2
        assert [score.name for score in column.scores] == ["available_inputs", "correctness"]
        recipe = create_response_recipe(column)
        prompt = score_prompt({"category": category, "messages": []}, {"chunks": []})
        assert style in prompt.split("<response_schema>")[0]
        assert not any(other in prompt for name, other in styles.items() if name != category)
        schema = json.loads(prompt.split("<response_schema>\n")[1].split("\n</response_schema>")[0])
        assert schema == recipe.data_type.model_json_schema()
        assert list(schema["properties"]) == ["available_inputs", "correctness"]
        assert all(
            list(schema["$defs"][key]["properties"]) == ["reasoning", "score"]
            for key in ("available_inputs", "correctness")
        )
        assert "example" not in prompt.casefold()


def test_native_low_scores_are_excluded_without_changing_raw(tmp_path: Path) -> None:
    class Backend:
        calls = 0

        async def complete(self, role: str, prompt: str) -> str:
            assert role == "judge"
            self.calls += 1
            return native_reply(
                "The conversation is assessed against the supplied source and the inputs available before the answer.",
                2 if self.calls == 1 else 3,
            )

    corpus = make_corpus(tmp_path / "seed", {"prose": 1})
    settings = load_settings(Path(__file__).parents[1] / "config.example.json")
    output = tmp_path / "out"
    original = Job(corpus, corpus.groups(), settings, output, FakeBackend(), {}, publish=False, quiet=True)
    asyncio.run(original.run("generate"))
    before = hashes(list((output / "exports/raw").glob("*.jsonl")))
    job = ContinuingJudgeJob(corpus, corpus.groups(), settings, output, Backend(), {}, publish=False, quiet=True)
    report = asyncio.run(job.run("judge"))
    assert report["filtered"]["samples"] == report["raw"]["samples"] - 1
    assert hashes(list((output / "exports/raw").glob("*.jsonl"))) == before
    saved = read_json(job.judgment_path(next(job.accepted())))
    assert saved["score"] == saved["native_judge"]["overall"]["score"] == 2


def test_native_judge_dependency_preflight_needs_no_endpoint() -> None:
    from jobs.agro_synth.sauron.preflight import verify_native_judge

    verify_native_judge()


def test_cached_truncation_is_retried_with_its_original_diagnostics(tmp_path: Path) -> None:
    class Backend:
        calls = 0

        async def complete(self, role: str, prompt: str) -> str:
            self.calls += 1
            result = read_json_response(
                native_reply(
                    "The response was assessed against the original source and all numerical inputs were verified.", 4
                )
            )
            result["diagnostics"] = {"finish_reason": "length" if self.calls == 1 else "stop"}
            return canonical(result)

    corpus = make_corpus(tmp_path / "seed", {"prose": 1})
    settings = load_settings(Path(__file__).parents[1] / "config.example.json")
    output = tmp_path / "out"
    original = Job(corpus, corpus.groups(), settings, output, FakeBackend(), {}, publish=False, quiet=True)
    asyncio.run(original.run("generate"))
    backend = Backend()
    job = ContinuingJudgeJob(corpus, corpus.groups(), settings, output, backend, {}, publish=False, quiet=True)
    try:
        sample = next(job.accepted())
        asyncio.run(job.judge_one(sample, asyncio.Semaphore(1)))
        assert backend.calls == 2
        ledger = next((output / "judge_retries" / CONTRACT).rglob("00.json"))
        assert read_json(ledger)["finish_reason"] == "length"
        assert read_json(ledger)["status"] == "invalid"
    finally:
        job.duplicates.close()
        job.progress.close()


@pytest.mark.parametrize("fenced", [False, True])
def test_single_score_inner_object_is_recovered_without_changing_verdict(fenced: bool) -> None:
    from jobs.agro_synth.sauron.native_judge import decode_native_judgment

    value = {"reasoning": "The supplied measurements support the answer, and the calculation is correct.", "score": 4}
    raw = canonical(value)
    if fenced:
        raw = "```json\n" + raw + "\n```"
    assert decode_native_judgment({"native_response": raw}) == {"reason": value["reasoning"], "score": 4}


@pytest.mark.parametrize(
    "raw",
    [
        '{"reasoning":"Only text"}',
        '{"score":4}',
        '{"reasoning":"Text","score":true}',
        '{"reasoning":"Text","score":4,"other":5}',
        '{"reasoning":"Text","score":4,"score":2}',
        ":",
    ],
)
def test_inner_score_recovery_never_invents_or_overrides_fields(raw: str) -> None:
    from jobs.agro_synth.sauron.native_judge import decode_native_judgment

    with pytest.raises(ValueError):
        decode_native_judgment({"native_response": raw})


@pytest.mark.parametrize("score", [4, "4", 4.0])
def test_single_score_recovery_delegates_numeric_validation_to_native_recipe(score: object) -> None:
    from jobs.agro_synth.sauron.native_judge import decode_native_judgment

    value = {
        "reasoning": "The available observations support the calculation and the requested interpretation.",
        "score": score,
    }
    wrapped = decode_native_judgment({"native_response": canonical({"overall": value})})
    bare = decode_native_judgment({"native_response": canonical(value)})
    assert bare == wrapped


@pytest.mark.parametrize("inputs,correctness", [(1, 5), (5, 2), (3, 4), (4, 3), (5, 5), (2, 2)])
def test_native_criteria_cannot_average_away_material_defect(inputs: int, correctness: int) -> None:
    from jobs.agro_synth.sauron.native_judge import decode_native_judgment

    value = {
        "available_inputs": {
            "reasoning": "Input assessment identifies the observations actually supplied by the user.",
            "score": inputs,
        },
        "correctness": {
            "reasoning": "Correctness assessment checks the entire answer against the stated evidence.",
            "score": correctness,
        },
    }
    result = decode_native_judgment({"native_response": canonical(value)})
    assert result["score"] == min(inputs, correctness)
    expected = "available_inputs" if inputs < correctness else "correctness"
    assert result["reason"] == value[expected]["reasoning"]


def test_native_criteria_require_both_assessments() -> None:
    from jobs.agro_synth.sauron.native_judge import decode_native_judgment

    with pytest.raises(ValueError, match="Invalid native judge response"):
        decode_native_judgment({"native_response": canonical({"correctness": {"reasoning": "Looks good", "score": 5}})})


def test_exhausted_sample_does_not_block_export_or_resume(tmp_path: Path) -> None:
    corpus = make_corpus(tmp_path / "seed", {"prose": 1})
    settings = load_settings(Path(__file__).parents[1] / "config.example.json")
    output = tmp_path / "out"
    original = Job(corpus, corpus.groups(), settings, output, FakeBackend(), {}, publish=False, quiet=True)
    asyncio.run(original.run("generate"))
    samples = list(original.accepted())
    assert len(samples) > 1
    before = hashes(list((output / "exports/raw").glob("*.jsonl")))
    reason = "The answer correctly uses the inputs provided and explains each calculation. " * 750

    class LongBackend:
        calls = 0

        async def complete(self, role: str, prompt: str) -> str:
            self.calls += 1
            return native_reply(reason, 4)

    bad = JudgeBackend(always_bad=True)
    job = ContinuingJudgeJob(corpus, corpus.groups(), settings, output, bad, {}, publish=False, quiet=True)
    asyncio.run(job.judge_one(samples[0], asyncio.Semaphore(1)))
    job.duplicates.close()
    job.progress.close()
    backend = LongBackend()
    for _ in range(2):
        job = ContinuingJudgeJob(corpus, corpus.groups(), settings, output, backend, {}, publish=False, quiet=True)
        report = asyncio.run(job.run("judge"))
        assert report["judging"]["skipped"] == 1
        assert report["filtered"]["samples"] == len(samples) - 1
        assert report["judging"]["score_distribution"] == {"4": len(samples) - 1}
        assert read_json(job.judgment_path(samples[1]))["reason"] == reason[:50000]
        assert len(list((output / "judge_skipped").rglob("*.json"))) == 1
        assert backend.calls == len(samples) - 1
        assert hashes(list(before)) == before


def test_calibration_provider_failure_is_diagnostic(tmp_path: Path) -> None:
    class Offline:
        async def complete(self, role: str, prompt: str) -> str:
            raise ConnectionError("connection lost")

    asyncio.run(check_semantic_calibration(Offline(), tmp_path))
    results = read_json(next((tmp_path / "judge_contract_checks").glob("semantic_*.json")))["results"]
    assert results and all(not r["passed"] and r["provider_error"] == "ConnectionError" for r in results)
