# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from data_designer.engine.models.clients.types import AssistantMessage, ChatCompletionResponse
from jobs.agro_synth.policy import canonical, load_settings, read_json
from jobs.agro_synth.tests.native_fixtures import Encoder, ScriptedClient, facade
from jobs.agro_synth.turns import native, prompts


def settings(api: str = "chat-completions") -> dict:
    config = load_settings(Path(__file__).parents[1] / "config.example.json")["models"]["generation"]
    return {**config, "api": api, "context_window": 131072}


def run(model: Any, root: Path, *, stage: str = "user", config: dict | None = None) -> dict:
    return asyncio.run(
        native.run(
            model,
            stage,
            "Task",
            config or settings(),
            {},
            Encoder(),
            root,
            thinking=stage == "assistant",
            conversation=[{"role": "user", "content": "Task"}] if stage == "assistant" else None,
            max_user_turns=4,
        )
    )


@pytest.mark.parametrize(
    "stage,valid", [("probe", {"topics": []}), ("user", {"question": "Compare the supplied areas."})]
)
@pytest.mark.parametrize("invalid", [":", "{", "{}"])
@pytest.mark.parametrize("api", ["chat-completions", "responses"])
def test_native_columns_correct_formats_and_replay_without_usage_or_provider_calls(
    tmp_path: Path,
    stage: str,
    valid: dict,
    invalid: str,
    api: str,
) -> None:
    client = ScriptedClient([invalid, canonical(valid)])
    model = facade(client, api=api)
    original = model.acompletion
    result = run(model, tmp_path, stage=stage, config=settings(api))
    assert result["valid"] and result["content"] == valid
    assert len(client.requests) == 2 and all(request.api == api for request in client.requests)
    assert len(client.requests[1].messages) == 4
    assert client.requests[1].messages[:2] == client.requests[0].messages
    assert model.acompletion == original
    directory = next(tmp_path.glob("*/*/request.json")).parent
    assert read_json(directory / "completion-00.json")["response"]["message"]["content"] == invalid
    assert read_json(directory / "completion-00.json")["validation"]["status"] == "invalid"
    assert read_json(directory / "completion-01.json")["validation"]["status"] == "valid"
    assert read_json(directory / "status.json")["native_generator"] == "LLMStructuredCellGenerator"
    assert model.usage_stats.request_usage.successful_requests == 2
    assert run(model, tmp_path, stage=stage, config=settings(api)) == result
    assert len(client.requests) == 2 and model.usage_stats.request_usage.successful_requests == 2


def test_interrupted_probe_replays_raw_reply_then_continues_native_correction(tmp_path: Path) -> None:
    first = ScriptedClient([":", ConnectionError("scripted interruption")])
    with pytest.raises(Exception, match="scripted interruption"):
        run(facade(first), tmp_path, stage="probe")
    raw = next(tmp_path.glob("*/*/completion-00.json"))
    saved = read_json(raw)["response"]
    second = ScriptedClient(['{"topics":[]}'])
    assert run(facade(second), tmp_path, stage="probe")["content"] == {"topics": []}
    assert len(second.requests) == 1 and len(second.requests[0].messages) == 4
    assert read_json(raw)["response"] == saved
    assert native.summary(tmp_path)["totals"]["completed_model_replies"] == 2


def test_context_limit_preserves_source_and_makes_no_oversized_request(tmp_path: Path) -> None:
    client = ScriptedClient([])
    result = run(facade(client), tmp_path, config={**settings(), "context_window": 20})
    assert not result["valid"] and "exceeds budget" in result["error"]
    assert not client.requests


def test_concurrent_native_corrections_share_client_without_mixing_histories(tmp_path: Path) -> None:
    class Client:
        async def acompletion(self, request: Any) -> ChatCompletionResponse:
            await asyncio.sleep(0)
            task = request.messages[1]["content"][0]["text"]
            reply = ":" if len(request.messages) == 2 else canonical({"question": task})
            return ChatCompletionResponse(message=AssistantMessage(content=reply))

    model = facade(Client())

    async def concurrent() -> list[dict]:
        return await asyncio.gather(
            *(
                native.run(model, "user", task, settings(), {}, Encoder(), tmp_path, thinking=False, max_user_turns=4)
                for task in ("Task A", "Task B")
            )
        )

    results = asyncio.run(concurrent())
    for task, result in zip(("Task A", "Task B"), results):
        assert result["valid"]
        assert result["content"]["question"] == prompts.render("user", task)
    assert native.summary(tmp_path)["totals"]["correction_replies"] == 2


def test_probe_uses_the_same_native_column_executor_as_conversation_turns(tmp_path: Path) -> None:
    from jobs.agro_synth.turns.run import TurnBackend

    client = ScriptedClient(['{"topics":[]}'])
    backend = TurnBackend.__new__(TurnBackend)
    backend.turn_root, backend.max_user_turns = tmp_path, 4
    backend.models = {"probe": facade(client, "probe")}
    backend.settings, backend.identity, backend.encoder = {"models": {"probe": settings()}}, {}, Encoder()
    assert asyncio.run(backend.complete("probe", "Topic task")) == '{"topics": []}'
    assert client.requests[0].extra_body["chat_template_kwargs"]["enable_thinking"] is False
    status = read_json(next((tmp_path / "passes").glob("*/*/status.json")))
    assert status["native_generator"] == "LLMStructuredCellGenerator"
