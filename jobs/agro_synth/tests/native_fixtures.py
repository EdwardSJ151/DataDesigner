# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from copy import deepcopy
from typing import Any

from data_designer.config import ModelConfig, ModelProvider
from data_designer.engine.model_provider import ModelProviderRegistry
from data_designer.engine.models.clients.types import AssistantMessage, ChatCompletionResponse, Usage
from data_designer.engine.models.facade import ModelFacade


class Encoder:
    def encode(self, text: str, **kwargs: Any) -> str:
        return text  # Deliberately conservative token counts, without a tokenizer download.


class ScriptedClient:
    def __init__(self, replies: list[str | BaseException]) -> None:
        self.replies = list(replies)
        self.requests: list[Any] = []

    async def acompletion(self, request: Any) -> ChatCompletionResponse:
        self.requests.append(deepcopy(request))
        reply = self.replies.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        response = ChatCompletionResponse(
            message=AssistantMessage(content=reply), usage=Usage(input_tokens=10, output_tokens=5, total_tokens=15)
        )
        response.choices[0].finish_reason = "stop"
        return response


def facade(client: Any, role: str = "generation", api: str = "chat-completions") -> ModelFacade:
    providers = ModelProviderRegistry(
        providers=[ModelProvider(name="offline", endpoint="http://unused.invalid/v1", provider_type="openai")]
    )
    return ModelFacade(
        ModelConfig(alias=role, model="offline-fixture", provider="offline", api=api), providers, client=client
    )
