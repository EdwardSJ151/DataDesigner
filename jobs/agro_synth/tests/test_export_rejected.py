# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import asyncio
import gzip
import json
import subprocess
import sys
from pathlib import Path

import pytest

from jobs.agro_synth.policy import load_settings, read_json, save_json
from jobs.agro_synth.runner import Job
from jobs.agro_synth.sauron.export_rejected import export
from jobs.agro_synth.tests.test_job import FakeBackend, make_corpus


def completed(tmp_path: Path, backend: FakeBackend) -> tuple:
    corpus = make_corpus(tmp_path / "seed", {"prose": 1})
    settings = load_settings(Path(__file__).parents[1] / "config.example.json")
    run = tmp_path / "run"
    job = Job(corpus, corpus.groups(), settings, run, backend, {}, publish=False, quiet=True)
    asyncio.run(job.run("generate"))
    return corpus, run


def test_exports_only_rejected_raw_replies_and_reasons_without_mutating_the_run(tmp_path: Path) -> None:
    corpus, run = completed(tmp_path, FakeBackend(reject_first=True))
    before = {p: p.read_bytes() for p in run.rglob("*") if p.is_file()}
    path = tmp_path / "rejected.jsonl.gz"
    counts = export(run, corpus, path, include_prompts=True)
    with gzip.open(path, "rt") as stream:
        rows = [json.loads(line) for line in stream]
    assert counts["rejected_attempts"] == counts["raw_replies_found"] == 1
    assert counts["attempts_missing_raw_reply"] == 0
    assert json.loads(rows[0]["raw_response"])["messages"][1]["content"] == "Short"
    assert "short_answer" in rows[0]["heuristic_errors"]
    assert "EVIDENCE:" in rows[0]["prompt"]
    assert all(p.read_bytes() == content for p, content in before.items())
    with pytest.raises(ValueError, match="already exists"):
        export(run, corpus, path)
    with pytest.raises(ValueError, match="outside"):
        export(run, corpus, run / "export.jsonl")


def test_malformed_unparsed_reply_is_exported_verbatim(tmp_path: Path) -> None:
    class Backend(FakeBackend):
        failed = False

        async def complete(self, role: str, prompt: str) -> str:
            if role == "generation" and not self.failed:
                self.failed = True
                return '{"messages": ['
            return await super().complete(role, prompt)

    corpus, run = completed(tmp_path, Backend())
    output = tmp_path / "rejected.jsonl"
    report = export(run, corpus, output)
    row = json.loads(output.read_text())
    assert report["raw_replies_found"] == 1
    assert row["raw_response"] == '{"messages": ['
    assert row["parsed_sample"] is None and row["heuristic_errors"] == ["invalid_completion"]
    assert "prompt" not in row


def test_missing_cache_is_explicit_instead_of_substituting_a_parsed_sample(tmp_path: Path) -> None:
    corpus, run = completed(tmp_path, FakeBackend(reject_first=True))
    for path in (run / "requests").glob("*/*.json"):
        record = read_json(path)
        if record["role"] == "generation" and "Short" in record["response"]:
            path.unlink()
    output = tmp_path / "rejected.jsonl"
    report = export(run, corpus, output)
    row = json.loads(output.read_text())
    assert report["attempts_missing_raw_reply"] == 1
    assert row["raw_reply_status"] == "missing" and "raw_response" not in row
    assert row["parsed_sample"] is not None


def test_no_accepted_rows_are_exported(tmp_path: Path) -> None:
    corpus, run = completed(tmp_path, FakeBackend())
    output = tmp_path / "rejected.jsonl"
    assert export(run, corpus, output)["rejected_attempts"] == 0
    assert output.read_text() == ""


def test_standalone_json_export_works_with_all_site_packages_disabled(tmp_path: Path) -> None:
    corpus, run = completed(tmp_path, FakeBackend(reject_first=True))
    output = tmp_path / "rejected.json"
    script = Path(__file__).parents[1] / "sauron/export_rejected.py"
    result = subprocess.run(
        [
            sys.executable,
            "-S",
            str(script),
            "--run-dir",
            str(run),
            "--chunks-root",
            str(corpus.root),
            "--output",
            str(output),
            "--include-prompts",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(result.stdout)["raw_replies_found"] == 1
    rows = json.loads(output.read_text())
    assert len(rows) == 1 and json.loads(rows[0]["raw_response"])["messages"][1]["content"] == "Short"


def test_separated_turn_rejections_export_both_stages_with_standard_library_only(tmp_path: Path) -> None:
    from jobs.agro_synth.tests.test_separate_turns import Client, backend
    from jobs.agro_synth.tests.test_separate_turns import request as turn_request
    from jobs.agro_synth.turns.pipeline import generate

    corpus = make_corpus(tmp_path / "seed", {"structured": 4})
    group = corpus.groups()[0]
    run = tmp_path / "run"
    source = turn_request()
    source["group"] = group
    engine = backend(run / "turn_generation", Client(user_turns=1))
    sample = json.loads(asyncio.run(generate(engine, source)))
    save_json(run / "binding.json", {"settings": engine.settings, "models": engine.identity})
    save_json(
        run / "groups/source/state.json",
        {
            "group": group,
            "slots": {
                "comparison:hard": {
                    "attempts": [
                        {
                            "sample_id": "rejected",
                            "status": "rejected",
                            "sample": sample,
                            "heuristic_errors": ["exact_duplicate"],
                        }
                    ]
                }
            },
        },
    )
    output = tmp_path / "rejected.json"
    script = Path(__file__).parents[1] / "sauron/export_rejected.py"
    result = subprocess.run(
        [
            sys.executable,
            "-S",
            str(script),
            "--run-dir",
            str(run),
            "--chunks-root",
            str(corpus.root),
            "--output",
            str(output),
            "--include-prompts",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(result.stdout)["raw_replies_found"] == 1
    passes = json.loads(output.read_text())[0]["raw_turn_passes"]
    assert [p["stage"] for p in passes] == ["user", "assistant"]
    assert "PRIVATE_SOURCE_SENTINEL" in passes[0]["prompt"]
    assert "PRIVATE_SOURCE_SENTINEL" not in passes[1]["prompt"]
