# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import asyncio
import hashlib
import json
import sys
import tarfile
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from jobs.agro_synth.heuristics import (
    DuplicateIndex,
    arithmetic_errors,
    check_sample,
    distance_at_most,
    evaluate_expression,
    partition_topics,
    validate_topics,
)
from jobs.agro_synth.inputs import Corpus, budget, pack_corpus, select_pilot
from jobs.agro_synth.models import Caller, DataDesignerBackend, parse_json_response
from jobs.agro_synth.policy import CATEGORIES, canonical, load_settings, read_json, save_json
from jobs.agro_synth.progress import Progress
from jobs.agro_synth.publishing import Publisher, dataset_card, write_shards
from jobs.agro_synth.runner import Job


def test_cli_single_source_budget_is_scoped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any) -> None:
    from jobs.agro_synth.__main__ import main

    make_corpus(tmp_path, {"prose": 4, "structured": 8})
    monkeypatch.setattr(sys, "argv", ["agro_synth", "budget", "--chunks-root", str(tmp_path), "--source-id", "prose:0"])
    main()
    report = json.loads(capsys.readouterr().out)
    assert report["eligible_chunks"] == {"prose": 4}
    assert report["structured_tail_chunks"] == 0
    assert report["totals"]["total_calls_maximum"] == 75


def make_corpus(root: Path, counts: dict[str, int], sources: int = 1) -> Corpus:
    """Build small fictional fixtures; these are never published as corpus evidence."""
    root.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    for kind, count in counts.items():
        for source in range(sources):
            for sequence in range(1, count + 1):
                chunk_id = f"{kind}_{source}_{sequence}"
                text = f"Fictional test source {kind} {source}, section {sequence}. Test crop mass is 12 kg and area is 3 m2."
                path = root / kind / str(source) / f"{sequence}.md"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text + "\n")
                rows.append(
                    {
                        "chunk_id": chunk_id,
                        "category": kind,
                        "source_id": f"{kind}:{source}",
                        "sequence": sequence,
                        "file": str(path.relative_to(root)),
                        "source_file": f"test/{kind}/{source}.md",
                        "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
                        "referenced_chunk_sequences": [],
                        "method_context_sequences": [],
                    }
                )
    (root / "index.jsonl").write_text("".join(canonical(row) + "\n" for row in rows))
    save_json(root / "manifest.json", {"source_release": "fictional-test-fixture", "categories": {}})
    return Corpus(root)


@pytest.fixture
def settings() -> dict:
    return load_settings(Path(__file__).parents[1] / "config.example.json")


@pytest.fixture
def evidence(tmp_path: Path) -> dict:
    corpus = make_corpus(tmp_path / "seed", {"prose": 3})
    return corpus.evidence(corpus.groups()[0])


def candidate(evidence: dict, suffix: str = "1") -> dict:
    return {
        "messages": [
            {
                "role": "user",
                "content": f"Explain the agronomic interpretation of fictional observation number {suffix}.",
            },
            {
                "role": "assistant",
                "content": f"The fictional test observation {suffix} supports this distinct source-grounded explanation of crop management.",
            },
        ],
        "answer_summary": f"Test explanation {suffix}",
        "evidence_anchors": [{"chunk_id": evidence["chunks"][0]["chunk_id"], "quote": evidence["chunks"][0]["text"]}],
        "calculation": None,
    }


class FakeBackend:
    """Return deterministic schema-valid objects and record every requested prompt."""

    def __init__(self, *, reject_first: bool = False, crash_after: int | None = None) -> None:
        self.calls: list[tuple[str, str]] = []
        self.reject_first = reject_first
        self.crash_after = crash_after
        self.generations = 0
        self.judges = 0

    async def complete(self, role: str, prompt: str) -> str:
        if self.crash_after is not None and len(self.calls) >= self.crash_after:
            raise ConnectionError("simulated interruption")
        self.calls.append((role, prompt))
        evidence, _ = json.JSONDecoder().raw_decode(prompt.split("EVIDENCE: ")[-1])
        if role == "probe":
            category = prompt.split("Category: ")[1].splitlines()[0]
            anchor = {"chunk_id": evidence["chunks"][0]["chunk_id"], "quote": evidence["chunks"][0]["text"]}
            return canonical(
                {
                    "topics": [
                        {
                            "topic_id": f"{category}_{index}",
                            "topic": f"Fictional relevant target {category} {index}",
                            "source_scope": "Fictional fixture",
                            "supported_difficulties": ["normal", "easy", "medium", "hard"],
                            "difficulty_basis": "Controlled fixture for native execution tests.",
                            "evidence_anchors": [anchor],
                            "required_companion_evidence": [],
                        }
                        for index in range(5)
                    ]
                }
            )
        if role == "generation":
            self.generations += 1
            sample = candidate(evidence, str(self.generations))
            if "Category: arithmetic." in prompt:
                sample["messages"] = [
                    {"role": "user", "content": f"No caso fictício {self.generations}, divida 12 kg entre 3 partes."},
                    {"role": "assistant", "content": "4 kg"},
                ]
                sample["calculation"] = {
                    "steps": [{"expression": "12/3", "result": "4", "unit": "kg"}],
                    "final_result": "4",
                    "final_unit": "kg",
                }
            if self.reject_first and self.generations == 1:
                sample["messages"][1]["content"] = "Short"
            return canonical(sample)
        self.judges += 1
        return canonical({"score": 2 if self.judges == 1 else 3, "reason": "Fictional judge result for pipeline test"})


def test_grouping_never_crosses_sources_and_reports_tails(tmp_path: Path) -> None:
    corpus = make_corpus(tmp_path, {"prose": 7, "mixed": 7, "structured": 7}, sources=2)
    groups = corpus.groups()
    counts = Counter((group["content_type"], group["mode"]) for group in groups)
    assert counts == {
        ("prose", "single"): 14,
        ("prose", "bundle_3"): 4,
        ("mixed", "single"): 14,
        ("mixed", "bundle_3"): 4,
        ("structured", "bundle_4"): 2,
    }
    for group in groups:
        assert {corpus.rows[key]["source_id"] for key in group["chunk_ids"]} == {group["source_id"]}
    assert [g["chunk_ids"] for g in groups if g["source_id"] == "structured:0"] == [
        [f"structured_0_{i}" for i in range(1, 5)]
    ]
    assert budget(groups)["totals"]["generation_calls"] == 266


def test_exclusions_checksum_and_path_escape(tmp_path: Path) -> None:
    corpus = make_corpus(tmp_path, {"prose": 4})
    rows = list(corpus.rows.values())
    rows[0]["held_for_source_review"] = True
    rows[1]["duplicate_of"] = rows[2]["chunk_id"]
    (tmp_path / "index.jsonl").write_text("".join(canonical(row) + "\n" for row in rows))
    corpus = Corpus(tmp_path)
    assert len(corpus.rows) == 2
    row = next(iter(corpus.rows.values()))
    (tmp_path / row["file"]).write_text("modified")
    with pytest.raises(ValueError, match="checksum"):
        corpus.text(row["chunk_id"])
    row["file"] = "../outside.md"
    with pytest.raises(ValueError, match="escapes"):
        corpus.text(row["chunk_id"])


def test_companion_loading_and_missing_companion_failure(tmp_path: Path) -> None:
    corpus = make_corpus(tmp_path, {"mixed": 4})
    corpus.rows["mixed_0_1"]["referenced_chunk_sequences"] = [4]
    evidence = corpus.evidence(corpus.groups()[0])
    assert [chunk["role"] for chunk in evidence["chunks"]] == ["primary", "companion"]
    corpus.rows["mixed_0_4"]["referenced_chunk_sequences"] = [3]
    assert len(corpus.evidence(corpus.groups()[0])["chunks"]) == 3
    corpus.rows["mixed_0_3"]["referenced_chunk_sequences"] = [4]  # Cycles terminate.
    assert len(corpus.evidence(corpus.groups()[0])["chunks"]) == 3
    corpus.rows["mixed_0_1"]["referenced_chunk_sequences"] = [5]
    with pytest.raises(ValueError, match="companions"):
        corpus.evidence(corpus.groups()[0])


def test_declared_text_overlap_shares_history_without_changing_group_size(tmp_path: Path) -> None:
    corpus = make_corpus(tmp_path, {"prose": 3})
    rows = list(corpus.rows.values())
    rows[1].update(previous_sequence=1, overlap_text_sha256="fixture-overlap-hash")
    (tmp_path / "index.jsonl").write_text("".join(canonical(row) + "\n" for row in rows))
    corpus = Corpus(tmp_path)
    singles = [group for group in corpus.groups() if group["mode"] == "single"]
    assert singles[0]["chunk_ids"] == ["prose_0_1"]
    assert singles[0]["history_chunk_ids"] == singles[1]["history_chunk_ids"] == ["prose_0_1", "prose_0_2"]
    assert singles[2]["history_chunk_ids"] == ["prose_0_3"]


def test_pack_and_pilot_are_portable_and_repeatable(tmp_path: Path) -> None:
    corpus = make_corpus(tmp_path / "seed", {"prose": 5, "mixed": 5, "structured": 8}, sources=2)
    pilot = select_pilot(corpus.groups(), 3)
    assert Counter(group["content_type"] for group in pilot) == {kind: 3 for kind in CATEGORIES}
    assert pilot == select_pilot(corpus.groups(), 3)
    archive = tmp_path / "seeds.tar.gz"
    pack_corpus(corpus, archive)
    with tarfile.open(archive) as stream:
        assert all(not item.issym() for item in stream.getmembers())
        stream.extractall(tmp_path / "unpacked", filter="data")
    restored = Corpus(tmp_path / "unpacked/chunks_v2")
    assert restored.fingerprint == corpus.fingerprint
    assert restored.evidence(restored.groups()[0]) == corpus.evidence(corpus.groups()[0])


@pytest.mark.parametrize(
    "left,right,limit,expected",
    [
        ("", "", 0, True),
        ("", "abc", 2, False),
        ("kitten", "sitting", 3, True),
        ("kitten", "sitting", 2, False),
        ("maize", "maize", 0, True),
        ("abc", "axc", 0, False),
    ],
)
def test_banded_levenshtein(left: str, right: str, limit: int, expected: bool) -> None:
    assert distance_at_most(left, right, limit) is expected


def test_topics_require_exact_anchors_and_no_difficulty(evidence: dict) -> None:
    topic = {
        "topic_id": "a",
        "topic": "source fact",
        "source_scope": "test",
        "evidence_anchors": candidate(evidence)["evidence_anchors"],
    }
    assert validate_topics({"topics": [topic]}, evidence) == [topic]
    with pytest.raises(ValueError, match="difficulty"):
        validate_topics({"topics": [{**topic, "difficulty": "hard"}]}, evidence)
    with pytest.raises(ValueError, match="anchors"):
        validate_topics(
            {
                "topics": [
                    {
                        **topic,
                        "evidence_anchors": [
                            {"chunk_id": evidence["chunks"][0]["chunk_id"], "quote": "made up source passage"}
                        ],
                    }
                ]
            },
            evidence,
        )


def test_heuristic_rejections_and_short_arithmetic_exception(evidence: dict, settings: dict) -> None:
    sample = candidate(evidence)
    assert check_sample(sample, evidence, "knowledge_explanation", settings["heuristics"]) == []
    sample["messages"][1]["content"] = "Short"
    assert "short_answer" in check_sample(sample, evidence, "normal_qa", settings["heuristics"])
    sample["messages"] = [
        {"role": "user", "content": "Quanto é 12 kg dividido em 3 partes?"},
        {"role": "assistant", "content": "4 kg"},
    ]
    sample["calculation"] = {
        "steps": [{"expression": "12/3", "result": "4", "unit": "kg"}],
        "final_result": "4",
        "final_unit": "kg",
    }
    assert check_sample(sample, evidence, "arithmetic", settings["heuristics"]) == []
    sample["calculation"]["steps"][0]["result"] = "5"
    assert "incorrect_calculation" in check_sample(sample, evidence, "arithmetic", settings["heuristics"])


def test_invalid_topic_does_not_discard_verified_topics(evidence: dict) -> None:
    valid = {
        "topic_id": "good",
        "topic": "Supported target",
        "source_scope": "fixture",
        "evidence_anchors": candidate(evidence)["evidence_anchors"],
    }
    invalid = {**valid, "topic_id": "bad", "evidence_anchors": [{"chunk_id": "missing", "quote": "invented passage"}]}
    accepted, rejected = partition_topics({"topics": [invalid, valid, valid]}, evidence)
    assert accepted == [valid]
    assert len(rejected) == 2
    assert "anchors" in rejected[0]["error"]
    assert "Repeated" in rejected[1]["error"]


@pytest.mark.parametrize("expression", ["__import__('os').system('false')", "2**99999999", "1/0", "float('inf')"])
def test_arithmetic_does_not_execute_code(expression: str) -> None:
    with pytest.raises((ValueError, ZeroDivisionError)):
        evaluate_expression(expression)


def test_arithmetic_rejects_hidden_operands() -> None:
    sample = {
        "calculation": {
            "steps": [{"expression": "12*6", "result": "72", "unit": "kg"}],
            "final_result": "72",
            "final_unit": "kg",
        }
    }
    assert arithmetic_errors(sample, "Use 12 kg", "72 kg") == ["hidden_calculation_input"]


def test_exact_and_near_duplicates_preserve_different_numbers_and_entities(tmp_path: Path, evidence: dict) -> None:
    index = DuplicateIndex(tmp_path / "index.sqlite3")
    first = {**candidate(evidence), "sample_id": "first"}
    assert index.check_and_add(first, ["chunk"], 20) == []
    assert index.check_and_add({**first, "sample_id": "copy"}, ["other"], 20) == ["exact_duplicate"]
    other_number = {**candidate(evidence, "2"), "sample_id": "other-number"}
    assert index.check_and_add(other_number, ["chunk"], 20) == []
    other_entity = {**candidate(evidence), "sample_id": "other-entity"}
    other_entity["messages"][0]["content"] = first["messages"][0]["content"].replace("agronomic", "economic")
    assert index.check_and_add(other_entity, ["chunk"], 20) == []
    assert index.check_and_add(first, ["chunk"], 20) == []  # Own durable candidate may resume.
    index.close()


def test_json_parser_rejects_truncation_nonfinite_and_duplicate_fields() -> None:
    for text in ('{"messages": [', '{"score": NaN}', '{"score":1e309}', '{"score":1,"score":5}'):
        with pytest.raises(ValueError):
            parse_json_response(text)


def test_response_cache_survives_process_restart(tmp_path: Path) -> None:
    class Model:
        calls = 0

        async def complete(self, role: str, prompt: str) -> str:
            self.calls += 1
            return '{"ok":true}'

    model = Model()
    progress = Progress({}, quiet=True)
    first = Caller(model, tmp_path, {"model": "fake"}, progress)
    second = Caller(model, tmp_path, {"model": "fake"}, progress)
    assert asyncio.run(first.call("probe", "same")) == {"ok": True}
    assert asyncio.run(second.call("probe", "same")) == {"ok": True}
    assert model.calls == 1


def test_datadesigner_adapter_uses_native_configs_async_facades_and_closes_clients(
    settings: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).parents[3] / "packages/data-designer-config/src"))
    captured: dict = {}

    class Facade:
        closed = False

        async def agenerate(self, **kwargs: Any) -> tuple[str, list]:
            captured["request"] = kwargs
            return '{"ok":true}', []

        async def aclose(self) -> None:
            self.closed = True

    facades = {role: Facade() for role in settings["models"]}

    class Designer:
        def __init__(self, **kwargs: Any) -> None:
            captured["constructor"] = kwargs

        def get_models(self, aliases: list[str], **kwargs: Any) -> dict:
            captured["models"] = kwargs
            assert set(aliases) == set(facades)
            return facades

    class Encoder:
        def encode(self, text: str, **kwargs: Any) -> list:
            return [0] * len(text)

    monkeypatch.setitem(sys.modules, "data_designer.interface", SimpleNamespace(DataDesigner=Designer))
    monkeypatch.setitem(sys.modules, "tiktoken", SimpleNamespace(get_encoding=lambda _: Encoder()))
    monkeypatch.setenv("AGRO_API_BASE", "http://localhost:8000/v1")
    monkeypatch.setenv("AGRO_API_KEY", "fictional-secret")
    for role in settings["models"]:
        monkeypatch.setenv(settings["models"][role]["model_env"], "fake-model")
    backend = DataDesignerBackend(settings)
    assert captured["models"]["client_concurrency_mode"] == "async"
    assert captured["constructor"]["model_providers"][0].api_key == "AGRO_API_KEY"
    assert (
        captured["models"]["model_configs"][0].inference_parameters.max_tokens
        == settings["models"]["probe"]["max_output_tokens"]
    )
    settings["models"]["probe"]["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
    backend = DataDesignerBackend(settings)
    assert captured["models"]["model_configs"][0].inference_parameters.extra_body == {
        "chat_template_kwargs": {"enable_thinking": False}
    }
    assert asyncio.run(backend.complete("probe", "short prompt")) == '{"ok":true}'
    assert captured["request"]["max_correction_steps"] == 0

    async def empty_response(**kwargs: Any) -> tuple[str, list]:
        return "", []

    monkeypatch.setattr(facades["probe"], "agenerate", empty_response)
    with pytest.raises(ValueError, match="empty answer content"):
        asyncio.run(backend.complete("probe", "short prompt"))
    with pytest.raises(ValueError, match="context budget"):
        asyncio.run(backend.complete("probe", "x" * 65536))
    asyncio.run(backend.close())
    assert all(facade.closed for facade in facades.values())


def test_pipeline_stage_order_distinct_topics_shared_history_and_resume(tmp_path: Path, settings: dict) -> None:
    corpus = make_corpus(tmp_path / "seed", {"prose": 3})
    model = FakeBackend(reject_first=True)
    job = Job(corpus, corpus.groups(), settings, tmp_path / "out", model, {"fake": "one"}, publish=False, quiet=True)
    stages: list[str] = []

    def publish(subset: str, report: dict) -> dict:
        stages.append(subset)
        if subset == "raw":
            assert model.judges == 0
        else:
            assert model.judges == report["raw"]["samples"]
        return {"status": "test-only"}

    job.publisher.publish = publish
    report = asyncio.run(job.run())
    assert stages == ["raw", "filtered"]
    assert report["raw"]["samples"] == 24
    assert report["filtered"]["samples"] == 23
    assert report["coverage"]["counts"]["rejection:short_answer"] == 1
    for group in corpus.groups():
        state = read_json(job.state_path(group))
        for category in CATEGORIES["prose"]:
            ids = [
                attempt["topic"]["topic_id"]
                for key, slot in state["slots"].items()
                if key.startswith(category + ":")
                for attempt in slot["attempts"]
            ]
            assert len(ids) == len(set(ids))
    generation_prompts = [prompt for role, prompt in model.calls if role == "generation"]
    assert [role for role, _ in model.calls[:3]] == ["probe", "probe", "probe"]
    assert '"status":"rejected"' in generation_prompts[1]
    assert '"answer_summary":""' in generation_prompts[1]
    bundle_state = job.state(corpus.groups()[-1])
    assert len(bundle_state["slots"]["knowledge_explanation:normal"]["attempts"][0]["history"]) >= 18
    before = len(model.calls)
    resumed = Job(
        corpus, corpus.groups(), settings, tmp_path / "out", model, {"fake": "one"}, publish=False, quiet=True
    )
    assert asyncio.run(resumed.run())["raw"]["samples"] == 24
    assert len(model.calls) == before


def test_interruption_resumes_reserved_topic_without_repeating_completed_calls(tmp_path: Path, settings: dict) -> None:
    corpus = make_corpus(tmp_path / "seed", {"prose": 1})
    model = FakeBackend(crash_after=2)
    output = tmp_path / "out"
    job = Job(corpus, corpus.groups(), settings, output, model, {"fake": "one"}, publish=False, quiet=True)
    with pytest.raises(RuntimeError, match="resume"):
        asyncio.run(job.run())
    assert len(model.calls) == 2
    first_response = next((output / "requests").glob("*/*.json"))
    assert first_response.exists()
    model.crash_after = None
    resumed = Job(corpus, corpus.groups(), settings, output, model, {"fake": "one"}, publish=False, quiet=True)
    report = asyncio.run(resumed.run())
    assert report["raw"]["samples"] == 6
    assert Counter(role for role, _ in model.calls) == {"probe": 3, "generation": 6, "judge": 6}


def test_insufficient_topics_record_coverage_without_filler(tmp_path: Path, settings: dict) -> None:
    class NoTopics:
        async def complete(self, role: str, prompt: str) -> str:
            assert role == "probe"
            return '{"topics":[]}'

    corpus = make_corpus(tmp_path / "seed", {"mixed": 1})
    job = Job(corpus, corpus.groups(), settings, tmp_path / "out", NoTopics(), {}, publish=False, quiet=True)
    report = asyncio.run(job.run())
    assert report["coverage"]["counts"] == {"planned_slots": 8, "unfilled_slots": 8}
    assert report["raw"]["samples"] == report["filtered"]["samples"] == 0


def test_structured_only_bundles_and_three_arithmetic_difficulties(tmp_path: Path, settings: dict) -> None:
    corpus = make_corpus(tmp_path / "seed", {"structured": 8})
    job = Job(corpus, corpus.groups(), settings, tmp_path / "out", FakeBackend(), {}, publish=False, quiet=True)
    report = asyncio.run(job.run())
    assert report["raw"]["samples"] == 14
    assert report["judging"]["score_distribution"] == {"2": 1, "3": 13}
    for group in corpus.groups():
        state = job.state(group)
        assert group["mode"] == "bundle_4"
        assert {key for key in state["slots"] if key.startswith("arithmetic:")} == {
            "arithmetic:easy",
            "arithmetic:medium",
            "arithmetic:hard",
        }
        topics = [
            state["slots"][f"arithmetic:{difficulty}"]["attempts"][0]["topic"]["topic_id"]
            for difficulty in ("easy", "medium", "hard")
        ]
        assert len(set(topics)) == 3


def test_mixed_application_has_own_probe_and_two_distinct_difficulty_topics(tmp_path: Path, settings: dict) -> None:
    corpus = make_corpus(tmp_path / "seed", {"mixed": 1})
    model = FakeBackend()
    job = Job(corpus, corpus.groups(), settings, tmp_path / "out", model, {}, publish=False, quiet=True)
    report = asyncio.run(job.run())
    assert report["raw"]["samples"] == 8
    assert Counter(role for role, _ in model.calls) == {"probe": 4, "generation": 8, "judge": 8}
    state = job.state(corpus.groups()[0])
    normal = state["slots"]["application:normal"]["attempts"][0]
    hard = state["slots"]["application:hard"]["attempts"][0]
    assert normal["topic"]["topic_id"] != hard["topic"]["topic_id"]
    assert len(normal["history"]) == 6
    assert len(hard["history"]) == 7
    assert all(item["sample_id"] != normal["sample_id"] for item in normal["history"])
    assert all(item["sample_id"] != hard["sample_id"] for item in hard["history"])
    assert report["budget"]["totals"]["total_calls_maximum"] == 20


def test_invalid_judge_never_publishes_filtered(tmp_path: Path, settings: dict) -> None:
    class InvalidJudge(FakeBackend):
        async def complete(self, role: str, prompt: str) -> str:
            if role == "judge":
                return '{"score":true,"reason":"A boolean is not a quality score"}'
            return await super().complete(role, prompt)

    corpus = make_corpus(tmp_path / "seed", {"mixed": 1})
    job = Job(corpus, corpus.groups(), settings, tmp_path / "out", InvalidJudge(), {}, publish=False, quiet=True)
    stages: list[str] = []

    def publish(subset: str, report: dict) -> dict:
        stages.append(subset)
        return {}

    job.publisher.publish = publish
    with pytest.raises(ValueError, match="Invalid judge score"):
        asyncio.run(job.run())
    assert stages == ["raw"]
    assert (tmp_path / "out/exports/raw/part-00000.jsonl").exists()


def test_resume_rejects_changed_policy_or_reduced_selection(tmp_path: Path, settings: dict) -> None:
    corpus = make_corpus(tmp_path / "seed", {"prose": 2})
    output = tmp_path / "out"
    job = Job(corpus, corpus.groups(), settings, output, FakeBackend(), {}, publish=False, quiet=True)
    job.duplicates.close()
    with pytest.raises(ValueError, match="remove"):
        Job(corpus, corpus.groups()[:1], settings, output, FakeBackend(), {}, publish=False, quiet=True)
    settings["generation"]["language"] = "changed"
    with pytest.raises(ValueError, match="binding"):
        Job(corpus, corpus.groups(), settings, output, FakeBackend(), {}, publish=False, quiet=True)


def test_jsonl_shards_remove_obsolete_files_and_card_has_subsets(tmp_path: Path) -> None:
    assert write_shards(iter([{"n": i} for i in range(5)]), tmp_path, 2)["samples"] == 5
    assert len(list(tmp_path.glob("*.jsonl"))) == 3
    write_shards(iter([{"n": 1}]), tmp_path, 2)
    assert len(list(tmp_path.glob("*.jsonl"))) == 1
    card = dataset_card("fixture", True)
    assert "config_name: raw" in card and "config_name: filtered" in card
    assert card.count("split: train") == 2
    assert "config_name: filtered" not in dataset_card("fixture", False)


def test_hub_commit_uploads_jsonl_and_stage_receipt_is_idempotent(
    tmp_path: Path, settings: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    import huggingface_hub

    commits: list[dict] = []

    class FakeApi:
        def __init__(self, **kwargs: Any) -> None:
            pass

        def create_repo(self, **kwargs: Any) -> None:
            assert kwargs["private"] is True

        def list_repo_files(self, *args: Any, **kwargs: Any) -> list[str]:
            return ["runs/fixture/raw/old.jsonl", "runs/earlier/raw/keep.jsonl"]

        def create_commit(self, **kwargs: Any) -> SimpleNamespace:
            commits.append(kwargs)
            return SimpleNamespace(oid="fake-commit")

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    monkeypatch.setenv("HF_TOKEN", "fictional-token")
    monkeypatch.setenv("AGRO_HF_REPO", "fictional/test")
    write_shards(iter([{"messages": []}]), tmp_path / "exports/raw", 2)
    publisher = Publisher(settings["publishing"], tmp_path, "fixture", True)
    assert publisher.publish("raw", {"count": 1})["commit"] == "fake-commit"
    publisher.publish("raw", {"count": 1})
    assert len(commits) == 1
    paths = [op.path_in_repo for op in commits[0]["operations"]]
    assert "runs/fixture/raw/part-00000.jsonl" in paths
    assert "runs/fixture/raw/old.jsonl" in paths
    assert not any(path.endswith(".parquet") for path in paths)
    assert "runs/earlier/raw/keep.jsonl" not in paths
