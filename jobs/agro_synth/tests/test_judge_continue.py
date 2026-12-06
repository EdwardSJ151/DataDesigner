# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path

import pytest

from jobs.agro_synth.policy import canonical, digest, load_settings, read_json, save_json
from jobs.agro_synth.prompts import SYSTEM, judge_prompt
from jobs.agro_synth.runner import Job
from jobs.agro_synth.sauron.judge_continue import (
    MAX_ATTEMPTS,
    RESPONSE_FORMAT,
    ContinuingJudgeJob,
    constrained_settings,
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
        return canonical({"score": 4, "reason": "Supported by the fictional source"})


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
    preserved = (
        list((output / "groups").glob("*/*.json"))
        + list((output / "requests").glob("*/*.json"))
        + list((output / "exports/raw").glob("*.jsonl"))
        + [output / "binding.json", output / "selection.json", existing]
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
    assert backend.calls == len(samples)  # One saved score reused; one invalid new response retried.
    assert any(read_json(path)["status"] == "invalid" for path in (output / "judge_retries").glob("*/*.json"))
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
