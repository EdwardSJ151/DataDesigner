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

from data_designer.engine.models.clients.types import AssistantMessage, ChatCompletionResponse
from jobs.agro_synth.policy import canonical, load_settings, read_json
from jobs.agro_synth.sauron.native_judge import render_judge_prompt
from jobs.agro_synth.tests.native_fixtures import Encoder, facade
from jobs.agro_synth.turns import pipeline, prompts

TABLE = "| Municipality | Area (ha), 2025 |\n|---|---:|\n| A | 100 |\n| B | 50 |"
SEED = TABLE + "\nPRIVATE_SOURCE_SENTINEL"


def request() -> dict:
    return {
        "protocol": "separate_turns_v1",
        "group": {"content_type": "structured"},
        "category": "comparison",
        "difficulty": "hard",
        "topic": {"topic": "Compare the municipal areas"},
        "language": "Brazilian Portuguese",
        "history": [{"questions": "PRIVATE_HISTORY_SENTINEL"}],
        "evidence": {"chunks": [{"chunk_id": "source", "role": "primary", "text": SEED}]},
    }


class Client:
    def __init__(
        self,
        user_turns: int = 2,
        *,
        fail_at: int | None = None,
        unsupported_followup: bool = False,
        context: str = TABLE,
    ) -> None:
        self.requests: list[Any] = []
        self.user_turns = user_turns
        self.fail_at = fail_at
        self.unsupported_followup = unsupported_followup
        self.context = context

    async def acompletion(self, request: Any) -> ChatCompletionResponse:
        self.requests.append(deepcopy(request))
        if self.fail_at == len(self.requests):
            raise ConnectionError("Scripted interruption")
        system = request.messages[0]["content"][0]["text"]
        task = request.messages[1]["content"][0]["text"]
        if system == prompts.USER_SYSTEM:
            assert request.extra_body["chat_template_kwargs"]["enable_thinking"] is False
            assert "PRIVATE_SOURCE_SENTINEL" in task
            assert "PRIVATE_HISTORY_SENTINEL" in task
            assert "REASONING_SENTINEL" not in task
            if "ACTUAL_FIRST_ANSWER" in task:
                if self.unsupported_followup:
                    value = {"unsupported": True, "reason": "No further supported request"}
                else:
                    value = {"question": "What is the difference between their areas?", "context": ""}
            else:
                value = {
                    "question": "Which municipality has the greater area?",
                    "context": self.context,
                    "user_turns": self.user_turns,
                    "draft_answer": "PRIVATE_DRAFT_ANSWER",
                }
            return ChatCompletionResponse(message=AssistantMessage(content=canonical(value)))
        assert system.startswith(prompts.ASSISTANT_SYSTEM)
        assert request.extra_body["chat_template_kwargs"]["enable_thinking"] is True
        for secret in (
            "PRIVATE_SOURCE_SENTINEL",
            "PRIVATE_HISTORY_SENTINEL",
            "PRIVATE_DRAFT_ANSWER",
            "REASONING_SENTINEL",
        ):
            assert secret not in task
        visible = [
            {"role": m["role"], "content": "".join(block["text"] for block in m["content"])}
            for m in request.messages[1:]
        ]
        assert all("reasoning_content" not in message for message in request.messages)
        if self.context:
            assert TABLE in visible[0]["content"]
        if visible[-1]["content"].startswith("What is the difference"):
            assert visible[-2]["content"] == "ACTUAL_FIRST_ANSWER: A has 100 ha and B has 50 ha."
            answer = "The difference is 50 ha."
        elif not self.context:
            answer = "Please supply the two areas and their units."
        else:
            answer = "ACTUAL_FIRST_ANSWER: A has 100 ha and B has 50 ha."
        return ChatCompletionResponse(
            message=AssistantMessage(
                content=answer, reasoning_content="REASONING_SENTINEL: compare the supplied observations"
            )
        )


def backend(root: Path, client: Any) -> Any:
    settings = load_settings(Path(__file__).parents[1] / "config.example.json")
    settings["models"]["generation"]["context_window"] = 131072
    return SimpleNamespace(
        turn_root=root,
        turn_progress=None,
        models={"generation": facade(client)},
        settings=settings,
        identity={"fixture": True},
        encoder=Encoder(),
        assistant_thinking=True,
        max_user_turns=4,
    )


def test_user_and_assistant_are_independent_calls_with_visible_table_and_per_answer_reasoning(tmp_path: Path) -> None:
    client = Client()
    result = json.loads(asyncio.run(pipeline.generate(backend(tmp_path, client), request())))
    assert [message["role"] for message in result["messages"]] == ["user", "assistant", "user", "assistant"]
    assert len(client.requests) == 4
    assert result["messages"][0]["content"] == TABLE + "\n\nWhich municipality has the greater area?"
    assert [r["message_index"] for r in result["assistant_reasoning"]] == [1, 3]
    assert "REASONING_SENTINEL" not in canonical(result["messages"])
    assert "REASONING_SENTINEL" not in render_judge_prompt({**result, "category": "comparison"}, request()["evidence"])
    count = len(client.requests)
    assert json.loads(asyncio.run(pipeline.generate(backend(tmp_path, client), request()))) == result
    assert len(client.requests) == count


def test_source_background_does_not_become_visible_user_measurements(tmp_path: Path) -> None:
    client = Client(user_turns=1, context="")
    result = json.loads(asyncio.run(pipeline.generate(backend(tmp_path, client), request())))
    assert result["messages"][1]["content"] == "Please supply the two areas and their units."
    assert SEED in client.requests[-1].messages[0]["content"][0]["text"]
    assert SEED not in canonical(client.requests[-1].messages[1:])


def test_followup_can_end_naturally_without_forcing_a_new_question(tmp_path: Path) -> None:
    client = Client(unsupported_followup=True)
    result = json.loads(asyncio.run(pipeline.generate(backend(tmp_path, client), request())))
    assert len(result["messages"]) == 2 and len(client.requests) == 3


def test_resume_after_answer_does_not_repeat_user_or_assistant_model_calls(tmp_path: Path) -> None:
    interrupted = Client(fail_at=3)
    with pytest.raises(Exception, match="Scripted interruption"):
        asyncio.run(pipeline.generate(backend(tmp_path, interrupted), request()))
    saved = next((tmp_path / "samples").glob("*/*/state.json"))
    assert len(read_json(saved)["messages"]) == 2
    continued = Client()
    result = json.loads(asyncio.run(pipeline.generate(backend(tmp_path, continued), request())))
    assert len(continued.requests) == 2 and len(result["messages"]) == 4


def test_malformed_planning_metadata_does_not_discard_a_usable_user_request(tmp_path: Path) -> None:
    client = Client(user_turns="invalid")
    result = json.loads(asyncio.run(pipeline.generate(backend(tmp_path, client), request())))
    assert len(result["messages"]) == 2 and len(client.requests) == 2


@pytest.mark.parametrize("invalid_replies", [1, 3])
def test_native_user_corrections_remain_bounded_and_replayable(tmp_path: Path, invalid_replies: int) -> None:
    class Broken(Client):
        async def acompletion(self, request: Any) -> ChatCompletionResponse:
            if len(self.requests) < invalid_replies:
                self.requests.append(deepcopy(request))
                return ChatCompletionResponse(message=AssistantMessage(content=":"))
            return await super().acompletion(request)

    client = Broken(user_turns=1)
    result = json.loads(asyncio.run(pipeline.generate(backend(tmp_path, client), request())))
    if invalid_replies == 1:
        assert len(result["messages"]) == 2 and len(client.requests) == 3
    else:
        assert not result["messages"] and "turn_generation_error" in result
        assert len(client.requests) == 3
    count = len(client.requests)
    assert json.loads(asyncio.run(pipeline.generate(backend(tmp_path, client), request()))) == result
    assert len(client.requests) == count


def test_empty_assistant_answer_stops_before_followup_generation(tmp_path: Path) -> None:
    class Empty(Client):
        async def acompletion(self, request: Any) -> ChatCompletionResponse:
            if request.messages[0]["content"][0]["text"].startswith(prompts.ASSISTANT_SYSTEM):
                self.requests.append(deepcopy(request))
                return ChatCompletionResponse(
                    message=AssistantMessage(content="", reasoning_content="Reasoning without an answer")
                )
            return await super().acompletion(request)

    client = Empty(user_turns=2)
    result = json.loads(asyncio.run(pipeline.generate(backend(tmp_path, client), request())))
    assert result["messages"] == [] and "no final answer" in result["turn_generation_error"]
    assert len(client.requests) == 2


def test_user_and_assistant_are_native_distinct_column_types() -> None:
    user = prompts.column("user")
    assistant = prompts.column("assistant")
    assert user.column_type == "llm-structured" and not user.extract_reasoning_content
    assert assistant.column_type == "llm-text" and assistant.extract_reasoning_content
    assert "<response_schema>" not in prompts.render(
        "assistant", prompts.assistant_task([{"role": "user", "content": "Q"}])
    )


def test_visible_user_context_preserves_table_formatting_verbatim() -> None:
    context = "  " + TABLE + "\n"
    assert (
        prompts.user_message({"question": "Compare the two areas.", "context": context})
        == context + "\n\nCompare the two areas."
    )


def test_actual_native_generators_own_reasoning_and_trace_outputs(tmp_path: Path) -> None:
    client = Client(user_turns=1)
    asyncio.run(pipeline.generate(backend(tmp_path, client), request()))
    results = [read_json(path) for path in (tmp_path / "passes").glob("*/*/column_result.json")]
    user = next(row for row in results if "user_turn" in row)
    answer = next(row for row in results if "assistant_answer" in row)
    assert "user_turn__trace" in user and "user_turn__reasoning_content" not in user
    assert answer["assistant_answer__reasoning_content"].startswith("REASONING_SENTINEL")
    assert "assistant_answer__trace" in answer
    assert not list(tmp_path.rglob("*.parquet"))


def test_only_assistant_profile_can_enable_thinking(monkeypatch: pytest.MonkeyPatch) -> None:
    from jobs.agro_synth.turns.run import JudgeOnlyBackend, TurnBackend

    def init(self: Any, settings: dict) -> None:
        self.settings = settings
        self.identity = {"fixture": True}

    monkeypatch.setattr(JudgeOnlyBackend, "__init__", init)
    monkeypatch.setenv("AGRO_ASSISTANT_THINKING", "1")
    settings = load_settings(Path(__file__).parents[1] / "config.example.json")
    for config in settings["models"].values():
        config["extra_body"] = {"chat_template_kwargs": {"enable_thinking": True}}
    original = deepcopy(settings)
    model = TurnBackend(settings)
    assert model.assistant_thinking is True
    assert all(
        config["extra_body"]["chat_template_kwargs"]["enable_thinking"] is False
        for config in model.settings["models"].values()
    )
    assert settings == original


def test_separate_turn_preflight_without_inference() -> None:
    from jobs.agro_synth.sauron.preflight import verify_separate_turns

    verify_separate_turns()


def test_real_call_budget_and_launcher_select_separate_output(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from jobs.agro_synth.sauron.supervise import client_command
    from jobs.agro_synth.tests.test_job import make_corpus
    from jobs.agro_synth.turns.run import call_budget, options

    monkeypatch.setenv("AGRO_GENERATION_REVISION", "v3")
    monkeypatch.setenv("AGRO_ASSISTANT_THINKING", "1")
    monkeypatch.setenv("AGRO_MAX_USER_TURNS", "4")
    command = client_command(0, False)
    assert command[2] == "jobs.agro_synth.turns.run" and command[-1] == "runs/agro-b200-turns-v3-r2"
    assert options() == (True, 4)
    counts = call_budget(
        make_corpus(tmp_path / "seed", {"prose": 1}).groups(), {"reasoning_editing": {"enabled": True}}
    )["totals"]
    assert counts["generation_samples"] == 6
    assert counts["generation_pass_calls_one_turn"] == 12
    assert counts["generation_pass_calls_maximum"] == 48
    assert counts["reasoning_edit_calls_one_turn"] == 6
    assert counts["reasoning_edit_calls_maximum"] == 24
    assert counts["total_calls_one_turn"] == 3 + 12 + 6 + 6


def test_full_turn_yaml_keeps_only_assistant_thinking_and_relative_launcher() -> None:
    import yaml

    path = Path(__file__).parents[1] / "sauron/full-turns-v3.yaml"
    config = yaml.safe_load(path.read_text())
    assert config["env"]["AGRO_GENERATION_REVISION"] == "v3"
    assert config["env"]["AGRO_ASSISTANT_THINKING"] == "1"
    assert (path.parent / config["script"]).is_file()
    assert config["max_time"] == "48h" and config["gpus"] == 1


def test_full_native_turn_job_exports_both_subsets_and_resumes_without_repeating_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from jobs.agro_synth import models, publishing, runner
    from jobs.agro_synth.tests.test_job import FakeBackend, make_corpus
    from jobs.agro_synth.turns import run as turn_run
    from jobs.agro_synth.turns.run import TurnBackend, install

    fake = FakeBackend()
    generated, calls = [], []

    class Scripted:
        def __init__(self, role: str) -> None:
            self.role = role

        async def acompletion(self, request: Any) -> ChatCompletionResponse:
            system = request.messages[0]["content"][0]["text"]
            task = request.messages[1]["content"][0]["text"]
            calls.append((self.role, system, task))
            if self.role == "probe":
                assert request.extra_body["chat_template_kwargs"]["enable_thinking"] is False
                return ChatCompletionResponse(message=AssistantMessage(content=await fake.complete("probe", task)))
            if system == prompts.USER_SYSTEM:
                assert request.extra_body["chat_template_kwargs"]["enable_thinking"] is False
                evidence, _ = json.JSONDecoder().raw_decode(task.split("EVIDENCE: ", 1)[1])
                generated.append(task)
                return ChatCompletionResponse(
                    message=AssistantMessage(
                        content=canonical(
                            {
                                "question": f"For supplied case {len(generated)}, what is the mass divided by area?",
                                "context": "\n".join(line["text"] for line in evidence["chunks"][0]["text"]),
                                "user_turns": 1,
                            }
                        )
                    )
                )
            assert system.startswith(prompts.ASSISTANT_SYSTEM)
            assert "HISTORY" not in task and "EVIDENCE:" not in task
            assert request.extra_body["chat_template_kwargs"]["enable_thinking"] is True
            return ChatCompletionResponse(
                message=AssistantMessage(
                    content="12 kg divided by 3 m2 is 4 kg/m2.",
                    reasoning_content="Use only the supplied mass and area.",
                )
            )

    controls = {
        render_judge_prompt(case["sample"], case["evidence"]): case["minimum_score"]
        for case in read_json(Path(__file__).parents[1] / "sauron/judge_calibration.json")
    }
    checks = []

    class Judge:
        async def acompletion(self, request: Any) -> ChatCompletionResponse:
            task = request.messages[1]["content"][0]["text"]
            assert request.extra_body["chat_template_kwargs"]["enable_thinking"] is False
            assert read_json(output / "raw_report.json")["raw"]["samples"] == 15
            assert next((output / "exports/raw").glob("*.jsonl")).is_file()
            if task in controls:
                checks.append(task)
                score = 5 if len(checks) == 1 else controls[task]
            else:
                assert len(checks) == 2 * len(controls)
                score = 4
            criterion = {
                "reasoning": "The controlled response checks the conversation against the supplied observations and required inputs.",
                "score": score,
            }
            return ChatCompletionResponse(
                message=AssistantMessage(content=canonical(dict(available_inputs=criterion, correctness=criterion)))
            )

    for name in (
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
    monkeypatch.setattr(models, "DataDesignerBackend", models.DataDesignerBackend)
    monkeypatch.setattr(models, "parse_json_response", models.parse_json_response)
    monkeypatch.setattr(publishing, "dataset_card", publishing.dataset_card)
    old_binding = turn_run.original_fingerprint()
    corpus = make_corpus(tmp_path / "seed", {"prose": 1, "mixed": 1, "structured": 4})
    legacy_settings = load_settings(Path(__file__).parents[1] / "config.example.json")
    legacy = runner.Job(
        corpus, corpus.groups(), legacy_settings, tmp_path / "legacy", FakeBackend(), {}, publish=False, quiet=True
    )
    legacy.progress.close()
    legacy.duplicates.close()
    legacy_path = tmp_path / "legacy/binding.json"
    saved_legacy_binding = legacy_path.read_bytes()
    install()
    assert turn_run.original_fingerprint() == old_binding
    with pytest.raises(ValueError, match="Resume binding changed"):
        runner.Job(
            corpus, corpus.groups(), legacy_settings, tmp_path / "legacy", FakeBackend(), {}, publish=False, quiet=True
        )
    assert legacy_path.read_bytes() == saved_legacy_binding
    backend = TurnBackend.__new__(TurnBackend)
    backend.response_diagnostics = {}
    backend.settings = load_settings(Path(__file__).parents[1] / "config.example.json")
    backend.settings["clarification"] = {"enabled": False}
    backend.identity = {
        "fixture": True,
        "conversation_protocol": "separate_turns_v1",
        "assistant_thinking": True,
        "max_user_turns": 4,
    }
    backend.models = {role: facade(Scripted(role), role) for role in ("probe", "generation")}
    backend.models["judge"] = facade(Judge(), "judge")
    for model in backend.models.values():
        model._model_config.inference_parameters.extra_body = {"chat_template_kwargs": {"enable_thinking": False}}
    backend.encoder = Encoder()
    backend.assistant_thinking, backend.max_user_turns = True, 4
    backend.turn_root, backend.turn_progress = None, None
    output = tmp_path / "run"
    job = runner.Job(
        corpus, corpus.groups(), backend.settings, output, backend, backend.identity, publish=False, quiet=True
    )
    with pytest.raises(RuntimeError, match="failed semantic calibration"):
        asyncio.run(job.run("all"))
    assert checks == list(controls)
    assert not list((output / "judges").rglob("*.json"))
    assert not (output / "exports/filtered").exists()
    generated_calls = len(calls)
    job = runner.Job(
        corpus, corpus.groups(), backend.settings, output, backend, backend.identity, publish=False, quiet=True
    )
    report = asyncio.run(job.run("all"))
    assert checks == list(controls) * 2
    assert len(calls) == generated_calls
    assert report["raw"]["samples"] == 15
    assert report["filtered"]["samples"] == 3
    assert report["coverage"]["separate_turn_generation"]["by_role"]["user"]["completed_model_replies"] == 15
    assert report["coverage"]["separate_turn_generation"]["by_role"]["assistant"]["completed_model_replies"] == 15
    assert report["budget"]["totals"]["generation_pass_calls_one_turn"] == 30
    row = json.loads(next((output / "exports/raw").glob("*.jsonl")).read_text().splitlines()[0])
    assert len(row["assistant_reasoning"]) == 1
    assert "Fictional test source" in row["messages"][0]["content"]
    assert "EVIDENCE:" not in row["messages"][1]["content"]
    old = {path: path.read_bytes() for path in output.rglob("*.jsonl")}
    count = len(calls)
    repeated = runner.Job(
        corpus, corpus.groups(), backend.settings, output, backend, backend.identity, publish=False, quiet=True
    )
    asyncio.run(repeated.run("all"))
    assert len(calls) == count and all(path.read_bytes() == value for path, value in old.items())
    judge_only = runner.Job(
        corpus, corpus.groups(), backend.settings, output, backend, backend.identity, publish=False, quiet=True
    )
    asyncio.run(judge_only.run("judge"))
    assert checks == list(controls) * 2
    assert len(calls) == count
    assert not list(output.rglob("*.parquet"))
    assert "assistant_reasoning" in (output / "exports/README.md").read_text()


def test_assistant_chat_trace_and_saved_input_match_visible_native_turns(tmp_path: Path) -> None:
    client = Client(user_turns=2)
    result = json.loads(asyncio.run(pipeline.generate(backend(tmp_path, client), request())))
    requests = [r for r in client.requests if r.messages[0]["content"][0]["text"].startswith(prompts.ASSISTANT_SYSTEM)]
    assert [[m["role"] for m in r.messages] for r in requests] == [
        ["system", "user"],
        ["system", "user", "assistant", "user"],
    ]
    actual = [
        {"role": m["role"], "content": "".join(b["text"] for b in m["content"])} for m in requests[-1].messages[1:]
    ]
    assert actual == result["messages"][:-1]
    assert "CONVERSATION:" not in canonical(requests[-1].messages)
    assert all("reasoning_content" not in m for m in requests[-1].messages)
    traces = [
        read_json(p)["assistant_answer__trace"]
        for p in (tmp_path / "passes").glob("*/*/column_result.json")
        if "assistant_answer__trace" in read_json(p)
    ]
    assert any([m["role"] for m in trace] == ["system", "user", "assistant", "user", "assistant"] for trace in traces)
    audits = [read_json(p) for p in (tmp_path / "passes").glob("*/*/input-00.json")]
    assert any(a["request_messages"] == requests[-1].messages for a in audits)


def test_source_values_remain_literal_in_actual_assistant_call(tmp_path: Path) -> None:
    data = request()
    formula = r"$^{{*}}$ {{ 2 + 2 }} {{ task }} {% invalid %} {# literal #} \frac{{Y}_{1}}{{Y}_{2}}"
    data["evidence"].update(
        source={"document_title": "{{ title }}"},
        normative_context=[{"text": "{% legal %}"}],
        verified_source_relationships=[{"statement": "{{ reference }}"}],
        complete_lookup_scopes=[{"key": "{{ crop }}"}],
    )
    data["evidence"]["chunks"].append({"chunk_id": "extra", "role": "companion", "text": formula})
    client = Client(user_turns=1)
    result = json.loads(asyncio.run(pipeline.generate(backend(tmp_path, client), data)))
    system = client.requests[-1].messages[0]["content"][0]["text"]
    for literal in (formula, "{{ title }}", "{% legal %}", "{{ reference }}", "{{ crop }}"):
        assert literal in system
    assert len(result["messages"]) == 2
    assert formula not in canonical(result["messages"])
    for path in tmp_path.rglob("column_result.json"):
        assert "agronomy" not in read_json(path)


@pytest.mark.parametrize("field", ["prompt", "system_prompt"])
def test_template_failure_only_rejects_the_affected_pass(tmp_path: Path, field: str) -> None:
    from jobs.agro_synth.turns import native

    client = Client(user_turns=1)
    provider = backend(tmp_path, client)

    async def run_pair() -> tuple[dict, str]:
        bad = native.run(
            provider.models["generation"],
            "user",
            "bad input",
            provider.settings["models"]["generation"],
            provider.identity,
            provider.encoder,
            tmp_path / "passes",
            thinking=False,
            max_user_turns=1,
            column_config=prompts.column("user").model_copy(update={field: "{{*}}"}),
        )
        return await asyncio.gather(bad, pipeline.generate(provider, request()))

    bad, good = asyncio.run(run_pair())
    assert not bad["valid"] and bad["error"]
    assert len(json.loads(good)["messages"]) == 2 and len(client.requests) == 2
    directory = tmp_path / "passes" / bad["trace_id"][:2] / bad["trace_id"]
    assert read_json(directory / "status.json")["status"] == "invalid"
    assert read_json(directory / "result.json") == bad


def test_only_matching_interrupted_generation_can_upgrade(tmp_path: Path) -> None:
    from jobs.agro_synth.policy import save_json
    from jobs.agro_synth.sauron.resume import AFTER, BEFORE, upgrade_template_binding

    binding = {"implementation": BEFORE, "settings": {}, "corpus": "original", "models": {"id": "model"}}
    path = tmp_path / "binding.json"
    save_json(path, binding)
    save_json(tmp_path / "selection.json", ["group"])
    groups = [{"group_id": "group"}]
    for impl, corpus, settings, identity, selected in (
        ("another-build", "original", {}, binding["models"], groups),
        (AFTER, "changed", {}, binding["models"], groups),
        (AFTER, "original", {"changed": True}, binding["models"], groups),
        (AFTER, "original", {}, {}, groups),
        (AFTER, "original", {}, binding["models"], []),
    ):
        upgrade_template_binding(tmp_path, impl, corpus, settings, identity, selected)
        assert read_json(path) == binding
    upgrade_template_binding(tmp_path, AFTER, "original", {}, binding["models"], groups)
    assert read_json(path) == {**binding, "implementation": AFTER}
    assert read_json(tmp_path / "binding.before-literal-evidence.json") == binding
