# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import asyncio
import hashlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from jobs.agro_synth.policy import canonical, digest, load_settings, read_json, save_json
from jobs.agro_synth.prompts import SYSTEM, judge_prompt
from jobs.agro_synth.runner import Job
from jobs.agro_synth.sauron.judge_continue import (
    CONTRACT,
    MAX_ATTEMPTS,
    OUTPUT_TOKENS,
    RESPONSE_FORMAT,
    SAMPLING,
    ContinuingJudgeJob,
    JudgeOnlyBackend,
    check_output_contract,
    constrained_settings,
    score_prompt,
    verify_previous_failure,
)
from jobs.agro_synth.tests.test_job import FakeBackend, make_corpus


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
        return canonical({"reason": "Supported by the fictional source", "score": 4})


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
        + [output / "binding.json", output / "selection.json", existing]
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
    assert any(
        read_json(path)["status"] == "invalid" for path in (output / "judge_retries" / CONTRACT).glob("*/*.json")
    )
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
            with pytest.raises(RuntimeError, match="exhausted 10"):
                asyncio.run(job.judge_one(sample, asyncio.Semaphore(1)))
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
    assert effective["models"]["judge"]["extra_body"]["response_format"] == RESPONSE_FORMAT
    schema = RESPONSE_FORMAT["json_schema"]["schema"]
    assert list(schema["properties"]) == ["reason", "score"]
    assert schema["properties"]["score"]["enum"] == [1, 2, 3, 4, 5]
    assert effective["models"]["judge"]["temperature"] == SAMPLING["temperature"]
    assert effective["models"]["judge"]["max_output_tokens"] == OUTPUT_TOKENS
    assert effective["models"]["judge"]["extra_body"]["presence_penalty"] == 1.5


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
    assert asyncio.run(backend.complete("judge", "test prompt")) == '{"score":'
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

    with pytest.raises(RuntimeError, match="No samples were graded"):
        asyncio.run(check_output_contract(Backend('{"score":'), tmp_path))
    asyncio.run(check_output_contract(Backend('{"reason":"Formatting check completed.","score":3}'), tmp_path))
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
    assert canonical(sample["messages"]) in prompt
    assert "ANNOTATION_NOT_AN_ANSWER" not in prompt
    assert "Pampa source typo" not in prompt
    assert "METADATA_NOT_A_CONVERSATION" not in prompt
    assert "source ambiguity" in prompt and "reason first and score last" in prompt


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
