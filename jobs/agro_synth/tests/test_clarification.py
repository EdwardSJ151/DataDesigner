# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import asyncio
import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from data_designer.engine.models.clients.types import AssistantMessage, ChatCompletionResponse, Usage
from jobs.agro_synth.clarification import dialogue, prompts, selection, topics
from jobs.agro_synth.clarification.job import ClarificationJob, chunk_counts
from jobs.agro_synth.policy import CATEGORIES, canonical, load_settings, read_json, save_json
from jobs.agro_synth.progress import Progress
from jobs.agro_synth.revisions.validation import DuplicateIndex
from jobs.agro_synth.tests.native_fixtures import Encoder, facade
from jobs.agro_synth.tests.test_job import make_corpus
from jobs.agro_synth.turns import prompts as turn_prompts


def task(request: Any) -> str:
    return "\n".join(block["text"] for message in request.messages[1:] for block in message["content"])


def system(request: Any) -> str:
    return request.messages[0]["content"][0]["text"]


def field(text: str, marker: str) -> Any:
    return json.JSONDecoder().raw_decode(text.split(marker, 1)[1])[0]


def blueprint(pool: str = "prose") -> dict:
    return {
        "goal": f"Clarification goal {pool}",
        "initial_information": "An interpretation is requested.",
        "information": [
            {
                "id": "unknown",
                "content": "PRIVATE_PLAN_SECRET: no pH measurement is available",
                "basis": "unknown",
                "release_when": "When asked for pH",
            }
        ],
        "essential_uncertainty": "The answer depends on missing field conditions.",
        "user_behavior": "Respond to relevant questions; finish when further progress needs measurements.",
        "completion_condition": "The user knows the needed next step.",
    }


class Client:
    def __init__(self, replies: Any) -> None:
        self.replies = replies
        self.requests: list[Any] = []

    async def acompletion(self, request: Any) -> ChatCompletionResponse:
        self.requests.append(deepcopy(request))
        value = self.replies(request) if callable(self.replies) else self.replies.pop(0)
        if isinstance(value, BaseException):
            raise value
        reasoning, finish = None, "stop"
        if isinstance(value, tuple):
            value, reasoning, finish = value
        response = ChatCompletionResponse(
            message=AssistantMessage(content=value, reasoning_content=reasoning),
            usage=Usage(input_tokens=10, output_tokens=5, total_tokens=15),
        )
        response.choices[0].finish_reason = finish
        return response


def backend(root: Path, client: Client) -> Any:
    config = load_settings(Path(__file__).parents[1] / "config.qwen.example.json")
    return SimpleNamespace(
        settings=config,
        identity={"fixture": True},
        encoder=Encoder(),
        turn_root=root,
        turn_progress=None,
        assistant_thinking=True,
        max_user_turns=4,
        models={role: facade(client, role) for role in ("probe", "generation")},
    )


def test_pool_budgets_count_unique_chunks_and_have_no_clarification_difficulties() -> None:
    report = selection.budget({}, {"prose": 464, "mixed": 175, "structured": 9644})
    assert report["pool_targets"] == {"prose": 24, "mixed": 9, "structured": 97}
    assert report["planned_conversations"] == 130
    assert report["probe_calls_maximum"] == 260
    assert report["topic_overlap_calls_maximum"] == 130
    assert report["user_calls_maximum"] == report["assistant_calls_maximum"] == 1300
    assert report["total_calls_maximum"] == 3250
    groups = [{"content_type": "prose", "chunk_ids": [str(n)]} for n in range(100)]
    groups += [{"content_type": "prose", "chunk_ids": [str(n), str(n + 1), str(n + 2)]} for n in range(0, 96, 3)]
    assert chunk_counts(groups) == {"prose": 100, "mixed": 0, "structured": 0}
    assert selection.budget({"clarification": {"enabled": False}}, chunk_counts(groups))["total_calls_maximum"] == 0


@pytest.mark.parametrize("value", [0, 11, True, "10"])
def test_exchange_limit_is_strictly_bounded(value: Any) -> None:
    with pytest.raises(ValueError):
        selection.settings({"clarification": {"max_exchanges": value}}, {p: 1 for p in selection.POOLS})


def test_unused_probe_targets_and_split_entity_neighbors_are_reserved() -> None:
    first = {"group_id": "a", "history_chunk_ids": ["a", "b"]}
    second = {"group_id": "b", "history_chunk_ids": ["b", "a"]}
    topic = {
        "topic": "Interpretação do potássio",
        "source_scope": "soil",
        "evidence_anchors": [{"chunk_id": "a", "quote": "source"}],
    }
    ledger = topics.TopicLedger()
    ledger.add(first, "normal_qa", topic)
    reserved = ledger.relevant(second, {"chunks": [{"chunk_id": "b"}]})
    assert ledger.exact_conflict(" INTERPRETACAO do potassio! ", reserved)
    assert not ledger.exact_conflict("Interpretação do fósforo", reserved)


def test_variable_dialogue_separates_source_background_from_plan_and_prior_thinking(tmp_path: Path) -> None:
    client = Client(
        [
            canonical({"message": "Preciso interpretar uma amostra."}),
            ("Qual foi a profundidade da amostragem?", "THOUGHT_SECRET_1", "stop"),
            canonical({"message": "Foi coletada a 20 cm."}),
            ("Com essa informação, o próximo passo é identificar o método da análise.", "THOUGHT_SECRET_2", "stop"),
            canonical({"done": True}),
        ]
    )
    model = backend(tmp_path, client)
    evidence = {"chunks": [{"text": "PRIVATE_EVIDENCE_SECRET"}]}
    result = asyncio.run(dialogue.generate(model, blueprint(), evidence, "Portuguese", 10))
    assert len(result["messages"]) == 4 and result["clarification_stop_reason"] == "user_done"
    assert result["context_message_indices"] == [] and not result["com_contexto"]
    assert [r["message_index"] for r in result["assistant_reasoning"]] == [1, 3]
    assistant = [r for r in client.requests if system(r).startswith(turn_prompts.ASSISTANT_SYSTEM)]
    assert len(assistant) == 2
    for request in assistant:
        assert request.extra_body["chat_template_kwargs"]["enable_thinking"] is True
        assert "PRIVATE_EVIDENCE_SECRET" in system(request)
        assert all(marker not in task(request) for marker in ["PRIVATE_PLAN_SECRET", "THOUGHT_SECRET"])
    assert "20 cm" in task(assistant[-1])
    for request in client.requests:
        if not system(request).startswith(turn_prompts.ASSISTANT_SYSTEM):
            assert request.extra_body["chat_template_kwargs"]["enable_thinking"] is False
    assert "PRIVATE_PLAN_SECRET" not in canonical(result)
    assert asyncio.run(dialogue.generate(model, blueprint(), evidence, "Portuguese", 10)) == result
    assert len(client.requests) == 5


def test_ten_exchanges_are_a_ceiling_without_an_extra_stop_request(tmp_path: Path) -> None:
    replies = []
    for n in range(10):
        replies.extend([canonical({"message": f"User fact {n}"}), f"Assistant reply {n}"])
    client = Client(replies)
    result = asyncio.run(dialogue.generate(backend(tmp_path, client), blueprint(), {"chunks": []}, "Portuguese", 10))
    assert len(result["messages"]) == 20 and len(client.requests) == 20
    assert result["clarification_stop_reason"] == "exchange_limit"
    assert [m["role"] for m in result["messages"]] == ["user", "assistant"] * 10


def test_interrupted_dialogue_resumes_without_repeating_completed_answers(tmp_path: Path) -> None:
    first = Client(
        [canonical({"message": "A request."}), "An actual assistant question.", ConnectionError("interrupted fixture")]
    )
    evidence = {"chunks": []}
    with pytest.raises(Exception, match="interrupted fixture"):
        asyncio.run(dialogue.generate(backend(tmp_path, first), blueprint(), evidence, "Portuguese", 10))
    second = Client(
        [
            canonical({"message": "Newly supplied information."}),
            "The final assistant reply.",
            canonical({"done": True}),
        ]
    )
    result = asyncio.run(dialogue.generate(backend(tmp_path, second), blueprint(), evidence, "Portuguese", 10))
    assert len(result["messages"]) == 4 and len(second.requests) == 3
    assert "An actual assistant question." in task(second.requests[0])


def test_truncated_assistant_output_is_preserved_but_cannot_become_a_sample(tmp_path: Path) -> None:
    client = Client([canonical({"message": "A request."}), ("An unfinished answer.", "A reasoning trace.", "length")])
    result = asyncio.run(dialogue.generate(backend(tmp_path, client), blueprint(), {"chunks": []}, "Portuguese", 10))
    assert result["messages"] == [] and "truncated" in result["turn_generation_error"]
    replies = [read_json(p) for p in (tmp_path / "passes").glob("*/*/completion-00.json")]
    assert any(r["response"]["message"].get("reasoning_content") == "A reasoning trace." for r in replies)
    statuses = [read_json(p) for p in (tmp_path / "passes").glob("*/*/status.json")]
    assert any(s["role"] == "assistant" and s["status"] == "invalid" for s in statuses)


class Simulation:
    def __init__(self, overlap_pool: str | None = None, exact_pool: str | None = None) -> None:
        self.overlap_pool, self.exact_pool = overlap_pool, exact_pool

    def __call__(self, request: Any) -> Any:
        prompt = task(request)
        sys = system(request)
        if sys == turn_prompts.PROBE_SYSTEM:
            if prompt.startswith("TASK: PROBE"):
                return canonical({"topics": []})
            pool = next(p for p in selection.POOLS if f"this {p} evidence" in prompt)
            ev = field(prompt, "EVIDENCE: ")
            chunk = next(c for c in ev["chunks"] if c["role"] == "primary")
            return canonical(
                {
                    "topics": [
                        {
                            "topic_id": "t1",
                            "topic": f"New clarification {pool}",
                            "source_scope": pool,
                            "evidence_anchors": [{"chunk_id": chunk["chunk_id"], "quote": chunk["text"]}],
                            "required_companion_evidence": [],
                            "clarification_need": "Conditions needed to interpret the request.",
                        }
                    ]
                }
            )
        if sys == prompts.BLUEPRINT_SYSTEM:
            topic = field(prompt, "TOPIC: ")
            pool = topic["topic"].split()[-1]
            value = blueprint(pool)
            if pool == self.exact_pool:
                value["goal"] = f"Existing decision {pool}"
            return canonical(value)
        if sys.startswith("Check a proposed clarification plan"):
            pool = field(prompt, "PLAN: ")["goal"].split()[-1]
            return canonical(
                {
                    "distinct": pool != self.overlap_pool,
                    "supported": True,
                    "genuine_information_need": True,
                    "consistent_user_facts": True,
                    "reason": "The proposed goal is different."
                    if pool != self.overlap_pool
                    else "The same decision is already reserved.",
                }
            )
        if sys == prompts.USER_SYSTEM:
            plan = field(prompt, "PRIVATE USER PLAN: ")
            messages = field(prompt, "VISIBLE CONVERSATION: ")
            return canonical(
                {"done": True}
                if messages
                else {"message": f"Preciso interpretar este caso {plan['goal'].split()[-1]}."}
            )
        assert sys.startswith(turn_prompts.ASSISTANT_SYSTEM)
        return ("Qual foi a profundidade da amostragem?", "Consider only the actual user request.", "stop")


def fake_job(tmp_path: Path, simulation: Simulation | None = None) -> Any:
    corpus = make_corpus(tmp_path / "seed", {"prose": 1, "mixed": 1, "structured": 4})
    groups = corpus.groups()
    client = Client(simulation or Simulation())
    model = backend(tmp_path / "passes-root", client)
    model.settings["clarification"] = {"enabled": True, "counts": {p: 1 for p in selection.POOLS}}
    states = {}
    for g in groups:
        ev = corpus.evidence(g)
        chunk = ev["chunks"][0]
        pool = g["content_type"]
        t = {
            "topic_id": "unused",
            "topic": f"Existing decision {pool}",
            "source_scope": pool,
            "evidence_anchors": [{"chunk_id": chunk["chunk_id"], "quote": chunk["text"]}],
        }
        states[g["group_id"]] = {"probes": {category: {"topics": [t]} for category in CATEGORIES[pool]}}
    output = tmp_path / "run"
    output.mkdir()
    return SimpleNamespace(
        corpus=corpus,
        groups=groups,
        settings=model.settings,
        output=output,
        caller=SimpleNamespace(backend=model),
        run_id="fixture",
        progress=Progress({}, quiet=True),
        duplicates=DuplicateIndex(output / "duplicates.sqlite"),
        state=lambda group: states[group["group_id"]],
        ordinary=states,
        client=client,
    )


def test_all_pools_use_their_existing_groups_and_resume_without_provider_calls(tmp_path: Path) -> None:
    job = fake_job(tmp_path)
    engine = ClarificationJob(job)
    asyncio.run(engine.run())
    samples = engine.accepted()
    assert len(samples) == 3 and {s["content_type"] for s in samples} == set(selection.POOLS)
    assert all(s["category"] == "clarification" and s["difficulty"] is None for s in samples)
    structured = next(s for s in samples if s["content_type"] == "structured")
    assert structured["mode"] == "bundle_4" and len(structured["chunk_ids"]) == 4
    assert "PRIVATE_PLAN_SECRET" not in canonical(samples)
    assert engine.report()["probe_calls"] == engine.report()["blueprint_calls"] == engine.report()["overlap_calls"] == 3
    count = len(job.client.requests)
    asyncio.run(ClarificationJob(job).run())
    assert len(job.client.requests) == count
    assert engine.report()["unfilled"] == {p: 0 for p in selection.POOLS}
    job.duplicates.close()


@pytest.mark.parametrize("exact", [False, True])
def test_overlap_is_dropped_before_user_or_assistant_generation_without_replacement(
    tmp_path: Path, exact: bool
) -> None:
    job = fake_job(tmp_path, Simulation(exact_pool="mixed") if exact else Simulation(overlap_pool="mixed"))
    engine = ClarificationJob(job)
    asyncio.run(engine.run())
    assert {s["content_type"] for s in engine.accepted()} == {"prose", "structured"}
    assert engine.report()["unfilled"]["mixed"] == 1
    assert not any(
        system(r) == prompts.USER_SYSTEM and "Clarification goal mixed" in task(r) for r in job.client.requests
    )
    assert engine.report()["blueprint_calls"] == 3
    assert engine.report()["overlap_calls"] == (2 if exact else 3)
    job.duplicates.close()


def test_missing_ordinary_pool_probe_stops_before_any_model_request(tmp_path: Path) -> None:
    job = fake_job(tmp_path)
    state = next(iter(job.ordinary.values()))
    state["probes"].pop(next(iter(state["probes"])))
    with pytest.raises(ValueError, match="ordinary pool/category probing"):
        asyncio.run(ClarificationJob(job).run())
    assert job.client.requests == []
    job.duplicates.close()


def test_stdlib_rejection_export_includes_failed_clarification_turns(tmp_path: Path) -> None:
    from jobs.agro_synth.sauron.export_rejected import export

    class Truncated(Simulation):
        def __call__(self, request: Any) -> Any:
            if system(request).startswith(turn_prompts.ASSISTANT_SYSTEM) and "caso mixed" in task(request):
                return ("Incomplete answer.", "Saved native reasoning.", "length")
            return super().__call__(request)

    job = fake_job(tmp_path, Truncated())
    job.caller.backend.turn_root = job.output / "turn_generation"
    save_json(job.output / "binding.json", {"settings": job.settings, "models": {}})
    engine = ClarificationJob(job)
    asyncio.run(engine.run())
    result = export(job.output, job.corpus, tmp_path / "rejected.json")
    assert result["rejected_attempts"] == result["raw_replies_found"] == 1
    rows = read_json(tmp_path / "rejected.json")
    assert rows[0]["category"] == "clarification"
    assert [p["stage"] for p in rows[0]["raw_turn_passes"]] == ["clarification_user", "assistant"]
    assert "Saved native reasoning." in canonical(rows)
    assert "PRIVATE_PLAN_SECRET" not in canonical(rows)
    job.duplicates.close()


def test_native_job_includes_clarification_in_raw_and_filtered_and_never_regenerates_judge_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from jobs.agro_synth import models, publishing, runner
    from jobs.agro_synth.turns import run as turn_run

    for name in (
        "write_shards",
        "check_sample",
        "partition_topics",
        "probe_prompt",
        "generation_prompt",
        "Caller",
        "DuplicateIndex",
        "code_fingerprint",
        "budget",
        "Job",
    ):
        monkeypatch.setattr(runner, name, getattr(runner, name))
    for name in ("DataDesignerBackend", "parse_json_response"):
        monkeypatch.setattr(models, name, getattr(models, name))
    monkeypatch.setattr(publishing, "dataset_card", publishing.dataset_card)

    async def gate(*args: Any) -> None:
        return None

    monkeypatch.setattr(turn_run, "check_output_contract", gate)
    monkeypatch.setattr(turn_run, "check_semantic_calibration", gate)
    turn_run.install()

    judgments = []

    class Backend(turn_run.TurnBackend):
        async def complete(self, role: str, prompt: str) -> str:
            if role == "judge":
                assert "Initial underspecification is intentional." in prompt
                reference, visible = prompt.split("</PRIVATE_REFERENCE>", 1)
                assert "PRIVATE_PLAN_SECRET" not in visible and "PRIVATE_PLAN_SECRET" in reference
                score = 2 if "caso mixed" in prompt else 4
                judgments.append(score)
                return canonical(
                    {
                        "native_response": canonical(
                            {
                                "overall": {
                                    "reasoning": "This controlled fixture verifies that the recorded quality score determines inclusion in the filtered export without generating another conversation.",
                                    "score": score,
                                }
                            }
                        )
                    }
                )
            return await super().complete(role, prompt)

    client = Client(Simulation())
    model = backend(tmp_path / "unused", client)
    model.settings["clarification"] = {"enabled": True, "counts": {p: 1 for p in selection.POOLS}, "max_exchanges": 10}
    model.settings["publishing"]["balance_pools"] = False
    provider = Backend.__new__(Backend)
    provider.settings, provider.identity, provider.encoder = model.settings, model.identity, model.encoder
    provider.models = model.models
    provider.assistant_thinking = True
    provider.max_user_turns = 4
    provider.turn_root = None
    provider.turn_progress = None
    corpus = make_corpus(tmp_path / "seeds", {"prose": 1, "mixed": 1, "structured": 4})
    output = tmp_path / "run"
    job = runner.Job(
        corpus, corpus.groups(), model.settings, output, provider, provider.identity, publish=False, quiet=True
    )
    report = asyncio.run(job.run("all"))
    assert report["raw"]["samples"] == 3 and report["filtered"]["samples"] == 2
    assert sorted(judgments) == [2, 4, 4]
    raw = [json.loads(s) for p in (output / "exports/raw").glob("*.jsonl") for s in p.open()]
    filtered = [json.loads(s) for p in (output / "exports/filtered").glob("*.jsonl") for s in p.open()]
    assert {r["content_type"] for r in raw} == set(selection.POOLS)
    assert {r["content_type"] for r in filtered} == {"prose", "structured"}
    assert all(r["category"] == "clarification" and r["difficulty"] is None for r in raw)
    assert "PRIVATE_PLAN_SECRET" not in canonical(raw)
    assert all(r["nota_validador"] == 4 for r in filtered)
    assert all(r["assistant_reasoning"] for r in raw)
    assert report["coverage"]["counts"]["filled_slots"] == 3
    assert report["coverage"]["clarification"]["unfilled"] == {p: 0 for p in selection.POOLS}
    before = {p: p.read_bytes() for p in output.rglob("*.jsonl")}
    calls = len(client.requests)
    repeated = runner.Job(
        corpus, corpus.groups(), model.settings, output, provider, provider.identity, publish=False, quiet=True
    )
    asyncio.run(repeated.run("all"))
    assert len(client.requests) == calls and len(judgments) == 3
    assert all(p.read_bytes() == value for p, value in before.items())


def test_private_fact_identifiers_are_not_sent_to_user_simulator() -> None:
    plan = blueprint()
    plan["information"][0]["id"] = "PRIVATE_INTERNAL_FACT_ID"
    rendered = prompts.user_task(plan, [], "Portuguese", 10, {"chunks": []})
    assert "PRIVATE_INTERNAL_FACT_ID" not in rendered
    assert "PRIVATE_PLAN_SECRET" in rendered
    assert plan["information"][0]["id"] == "PRIVATE_INTERNAL_FACT_ID"


def test_clarification_user_has_no_free_context_or_question_only_contract() -> None:
    schema = prompts.column("clarification_user").output_format
    assert "message" in schema["properties"]
    assert "context" not in schema["properties"]
    assert "question" not in schema["properties"]
    assert schema["additionalProperties"] is False
