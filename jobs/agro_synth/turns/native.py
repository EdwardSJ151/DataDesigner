# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import copy
import time
from collections import Counter
from copy import deepcopy
from pathlib import Path
from typing import Any

from pydantic import TypeAdapter

from data_designer.config import ModelConfig
from data_designer.config.run_config import RunConfig
from data_designer.config.utils.errors import UserJinjaTemplateSyntaxError
from data_designer.engine.column_generators.registry import create_default_column_generator_registry
from data_designer.engine.column_generators.utils.errors import PromptTemplateRenderError
from data_designer.engine.column_generators.utils.prompt_renderer import (
    PromptType,
    RecordBasedPromptRenderer,
    create_response_recipe,
)
from data_designer.engine.model_provider import ModelProviderRegistry
from data_designer.engine.models.clients.types import ChatCompletionResponse
from data_designer.engine.models.errors import ModelGenerationValidationFailureError
from data_designer.engine.models.parsers.errors import ParserException
from data_designer.engine.models.registry import ModelRegistry
from data_designer.engine.models.utils import ChatMessage
from data_designer.engine.processing.ginja.exceptions import RecordContentsError, UserTemplateError
from data_designer.engine.resources.resource_provider import ResourceProvider
from data_designer.engine.secret_resolver import EnvironmentResolver
from data_designer.engine.storage.artifact_storage import ArtifactStorage
from jobs.agro_synth.policy import canonical, digest, read_json, save_json
from jobs.agro_synth.turns import prompts

TEMPLATE_ERRORS = (UserJinjaTemplateSyntaxError, PromptTemplateRenderError, UserTemplateError, RecordContentsError)
MAX_CORRECTIONS = 2
EXECUTION_POLICY = "native_pass_inference_v2"
RESPONSE = TypeAdapter(ChatCompletionResponse)


async def run(
    model: Any,
    stage: str,
    task: str,
    config: dict,
    identity: dict,
    encoder: Any,
    root: Path,
    *,
    thinking: bool,
    max_user_turns: int,
    column_config: Any = None,
    conversation: list[dict] | None = None,
    reference: dict | None = None,
    final_instruction: str | None = None,
) -> dict:
    """Execute a native DD column generator, wrapping only durable model I/O."""
    if stage == "assistant":
        if not conversation or conversation[-1].get("role") != "user":
            raise ValueError("Assistant generation requires a visible conversation ending with a user turn")
        if any(
            message.get("role") != ("user" if index % 2 == 0 else "assistant")
            or not isinstance(message.get("content"), str)
            for index, message in enumerate(conversation)
        ):
            raise ValueError("Invalid visible user/assistant conversation")
        # Project only learner-visible fields; hidden traces and private plans never replay.
        conversation = [{"role": message["role"], "content": message["content"]} for message in conversation]
    elif conversation is not None:
        raise ValueError("Only assistant-answer columns accept a visible chat history")
    if reference is not None and stage != "assistant":
        raise ValueError("Only assistant-answer columns accept technical reference evidence")
    projected = prompts.assistant_reference(reference) if reference is not None else None
    column = column_config if column_config is not None else prompts.column(stage, max_user_turns)
    record = {"task": task}
    if projected is not None:
        if column_config is not None:
            raise ValueError("Grounded assistants use the shared native text column")
        column = prompts.grounded_assistant_column()
        record["agronomy"] = prompts.assistant_background(projected)
    render_error = None
    try:
        prompt = RecordBasedPromptRenderer(response_recipe=create_response_recipe(column)).render(
            prompt_template=column.prompt, record=record, prompt_type=PromptType.USER_PROMPT
        )
    except TEMPLATE_ERRORS as exc:
        # Keep the original input for the failed pass and use the usual rejection ledger below.
        render_error = exc
        prompt = task
    if final_instruction:
        prompt += "\n\n" + final_instruction
    request = {
        "execution_policy": EXECUTION_POLICY,
        "stage": stage,
        "prompt": prompt,
        "system": column.system_prompt,
        "model": identity,
        "config": config,
        "column": column.model_dump(mode="json"),
        "thinking": thinking,
        "corrections": MAX_CORRECTIONS,
    }
    if render_error is not None:
        request["render_error"] = type(render_error).__name__
    if conversation is not None:
        request["visible_conversation"] = conversation
    if final_instruction:
        request["final_instruction"] = final_instruction
    if projected is not None:
        request["technical_reference"] = projected
        request["reference_policy"] = prompts.REFERENCE_POLICY
    key = digest(request)
    directory = root / key[:2] / key
    manifest = directory / "request.json"
    if manifest.exists() and read_json(manifest) != request:
        raise ValueError("Turn request binding changed; saved replies were left unchanged")
    if not manifest.exists():
        save_json(manifest, request)
    if (directory / "result.json").exists():
        return read_json(directory / "result.json")
    status_path = directory / "status.json"
    status = (
        read_json(status_path)
        if status_path.exists()
        else {"role": stage, "completed_model_replies": 0, "facade_completion_attempts": 0, "correction_replies": 0}
    )
    status["status"] = "in_progress"
    save_json(status_path, status)
    facade = copy.copy(model)
    original = model.aresponses if config.get("api") == "responses" else model.acompletion
    index = 0
    current: Path | None = None
    last: Any = None

    async def completion(messages: list, **kwargs: Any) -> Any:
        nonlocal index, current, last
        if conversation is not None and index == 0:
            # Keep the native column generator, parser, trace extraction and model facade.
            # Its text-prompt API has no history argument, so adapt the first completion
            # in place. The native trace then records the actual roles sent on the wire.
            system_messages = [message for message in messages if message.role == "system"]
            messages[:] = system_messages + [ChatMessage(**message) for message in conversation]
        if final_instruction:
            # Append after the native recipe's schema (and after correction feedback).
            # Keep the native column, parser and actual-message trace unchanged otherwise.
            user_index = next(i for i in range(len(messages) - 1, -1, -1) if messages[i].role == "user")
            message = copy.copy(messages[user_index])
            if isinstance(message.content, str):
                if not message.content.endswith(final_instruction):
                    message.content += "\n\n" + final_instruction
            else:
                if not message.content or not message.content[-1].get("text", "").endswith(final_instruction):
                    message.content = [*message.content, {"type": "text", "text": "\n\n" + final_instruction}]
            messages[user_index] = message
        # The reused facade retains the base generation profile. Apply this pass's
        # overrides explicitly; registry metadata alone does not reconfigure it.
        extra = {**deepcopy(kwargs.get("extra_body") or {}), **deepcopy(config.get("extra_body") or {})}
        extra["chat_template_kwargs"] = {
            **((kwargs.get("extra_body") or {}).get("chat_template_kwargs") or {}),
            **((config.get("extra_body") or {}).get("chat_template_kwargs") or {}),
            "enable_thinking": thinking,
        }
        kwargs["extra_body"] = extra
        kwargs["max_tokens"] = config["max_output_tokens"]
        kwargs["temperature"] = config["temperature"]
        payload = [message.to_dict() for message in messages]
        estimate = (
            sum(
                len(
                    encoder.encode(
                        message.content if isinstance(message.content, str) else canonical(message.content),
                        disallowed_special=(),
                    )
                )
                for message in messages
            )
            + 512
        )
        if estimate + config["max_output_tokens"] > config["context_window"]:
            raise ModelGenerationValidationFailureError(
                "Turn/correction context exceeds budget; the conversation was not truncated"
            )
        fingerprint = digest({"messages": payload, "parameters": kwargs})
        current = directory / f"completion-{index:02d}.json"
        input_audit = directory / f"input-{index:02d}.json"
        if not input_audit.exists():
            save_json(
                input_audit,
                {
                    "request_sha256": fingerprint,
                    "request_messages": payload,
                    "effective_inference_parameters": {
                        key: value
                        for key, value in model.consolidate_kwargs(**kwargs).items()
                        if key
                        in {
                            "temperature",
                            "top_p",
                            "max_tokens",
                            "seed",
                            "frequency_penalty",
                            "presence_penalty",
                            "extra_body",
                        }
                    },
                },
            )
        if current.exists():
            saved = read_json(current)
            if saved["request_sha256"] != fingerprint:
                raise ValueError("Turn correction history changed; saved replies were left unchanged")
            response = RESPONSE.validate_python(saved["response"])
        else:
            status["facade_completion_attempts"] += 1
            save_json(status_path, status)
            started = time.monotonic()
            response = await original(messages, **kwargs)
            save_json(
                current,
                {
                    "request_sha256": fingerprint,
                    "messages_after_initial_prompt": payload[2:],
                    "response": RESPONSE.dump_python(response, mode="json"),
                    "seconds": time.monotonic() - started,
                },
            )
        index += 1
        last = response
        status["completed_model_replies"] = max(status["completed_model_replies"], index)
        status["correction_replies"] = max(0, status["completed_model_replies"] - 1)
        save_json(status_path, status)
        return response

    def audit_parser(parser: Any, text: str) -> Any:
        assert current is not None
        record = read_json(current)
        try:
            value = parser(text)
        except ParserException as exc:
            record["validation"] = {"status": "invalid", "feedback": str(exc)}
            save_json(current, record)
            print(
                f"{stage} pass {key[:12]}: invalid format {index}/{MAX_CORRECTIONS + 1}; {' '.join(str(exc).split())[:160]}; saved",
                flush=True,
            )
            raise
        record["validation"] = {"status": "valid"}
        save_json(current, record)
        return value

    facade.acompletion = completion
    facade.aresponses = completion
    native_generate = facade.agenerate

    async def generate_with_audit(*args: Any, **kwargs: Any) -> Any:
        parser = kwargs["parser"]
        kwargs["parser"] = lambda text: audit_parser(parser, text)
        return await native_generate(*args, **kwargs)

    facade.agenerate = generate_with_audit
    # The native registry/factory reuses the configured client and admission control.
    # No new provider connection or extra health-check inference is created per turn.
    registry = ModelRegistry(
        secret_resolver=EnvironmentResolver(),
        model_provider_registry=ModelProviderRegistry(providers=[model.model_provider]),
        model_configs=[
            ModelConfig(
                alias=column.model_alias,
                model=model.model_name,
                provider=model.model_provider_name,
                api=config.get("api", "chat-completions"),
                inference_parameters={
                    "max_tokens": config["max_output_tokens"],
                    "temperature": config["temperature"],
                    "timeout": config["timeout_seconds"],
                    "max_parallel_requests": config["max_parallel_requests"],
                    "extra_body": {
                        **(config.get("extra_body") or {}),
                        "chat_template_kwargs": {
                            **((config.get("extra_body") or {}).get("chat_template_kwargs") or {}),
                            "enable_thinking": thinking,
                        },
                    },
                },
            )
        ],
        model_facade_factory=lambda *args: facade,
    )
    resources = ResourceProvider(
        artifact_storage=ArtifactStorage(artifact_path=directory, dataset_name="native-column"),
        model_registry=registry,
        run_config=RunConfig(max_conversation_correction_steps=MAX_CORRECTIONS, max_conversation_restarts=0),
    )
    generator_type = create_default_column_generator_registry().get_for_config_type(type(column))
    status["native_generator"] = generator_type.__name__
    save_json(status_path, status)
    try:
        if render_error is not None:
            raise render_error
        generator = generator_type(column, resources)
        output = await generator.agenerate(record)
    except (ModelGenerationValidationFailureError, *TEMPLATE_ERRORS) as exc:
        print(f"{stage} pass {key[:12]} rejected: {type(exc).__name__}: {str(exc)[:160]}", flush=True)
        result = {
            "valid": False,
            "error": str(exc),
            "raw_response": last.message.content if last else None,
            "trace_id": key,
        }
        status.update(status="invalid", error=str(exc))
    except BaseException:
        status["status"] = "interrupted"
        save_json(status_path, status)
        raise
    else:
        result = {
            "valid": True,
            "content": output[column.name],
            "reasoning_content": output.get(column.name + "__reasoning_content"),
            "trace_id": key,
        }
        save_json(
            directory / "column_result.json",
            {field: value for field, value in output.items() if field not in {"task", "agronomy"}},
        )
        result["finish_reasons"] = [choice.finish_reason for choice in last.choices] if last else []
        if any(reason in {"length", "max_tokens"} for reason in result["finish_reasons"]):
            result.update(valid=False, error="Provider truncated the completion; raw reply and reasoning preserved")
        status["status"] = "complete" if result["valid"] else "invalid"
    save_json(directory / "result.json", result)
    save_json(status_path, status)
    return result


def summary(root: Path) -> dict:
    """Count durable probe/user/assistant replies without loading source text."""
    totals: Counter = Counter()
    by_role: dict[str, Counter] = {}
    for path in root.glob("*/*/status.json"):
        status = read_json(path)
        counts = by_role.setdefault(status["role"], Counter())
        for bucket in (totals, counts):
            bucket["logical_requests"] += 1
            bucket[status["status"]] += 1
            for key in ("completed_model_replies", "facade_completion_attempts", "correction_replies"):
                bucket[key] += status[key]
    return {"totals": dict(totals), "by_role": {role: dict(counts) for role, counts in by_role.items()}}


def assistant_config(settings: dict) -> dict:
    """Give thinking and final output an explicit combined completion budget."""
    config = dict(settings["models"]["generation"])
    limit = settings["generation"].get("assistant_max_output_tokens", config["max_output_tokens"])
    if type(limit) is not int or limit <= 0 or limit + 512 >= config["context_window"]:
        raise ValueError("Invalid assistant completion budget")
    return {**config, "max_output_tokens": limit}
