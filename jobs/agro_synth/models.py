# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import asyncio
import json
import math
import os
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from jobs.agro_synth.policy import canonical, digest, read_json, save_json
from jobs.agro_synth.prompts import SYSTEM


class Backend(Protocol):
    """Small injectable boundary around DataDesigner's model facades."""

    async def complete(self, role: str, prompt: str) -> str: ...


class DataDesignerBackend:
    """Use DD's native async models, admission control and usage accounting, without Parquet storage."""

    def __init__(self, settings: dict) -> None:
        import tiktoken

        from data_designer.config.models import ModelConfig, ModelProvider
        from data_designer.interface import DataDesigner

        self.settings = settings
        provider = settings["provider"]
        endpoint = os.environ.get(provider["endpoint_env"])
        if not endpoint:
            raise ValueError(f"Set {provider['endpoint_env']} to your model server's API base URL")
        configs: list[ModelConfig] = []
        self.resolved_models: dict[str, str] = {}
        for role, config in settings["models"].items():
            name = os.environ.get(config["model_env"])
            if not name:
                raise ValueError(f"Set {config['model_env']} to the {role} model ID")
            self.resolved_models[role] = name
            configs.append(
                ModelConfig(
                    alias=role,
                    model=name,
                    provider="agro",
                    api=config.get("api", "chat-completions"),
                    inference_parameters={
                        "max_tokens": config["max_output_tokens"],
                        "temperature": config["temperature"],
                        "timeout": config["timeout_seconds"],
                        "max_parallel_requests": config["max_parallel_requests"],
                        "extra_body": config.get("extra_body"),
                    },
                )
            )
        designer = DataDesigner(
            model_providers=[
                ModelProvider(
                    name="agro",
                    endpoint=endpoint,
                    provider_type=provider["provider_type"],
                    api_key=provider["api_key_env"] if os.environ.get(provider["api_key_env"]) else None,
                )
            ],
            auto_configure_logging=False,
        )
        self.models = designer.get_models(
            list(self.resolved_models), model_configs=configs, client_concurrency_mode="async"
        )
        self.identity = {"endpoint": endpoint, "models": self.resolved_models}
        self.encoder = tiktoken.get_encoding(settings["generation"]["token_encoding"])

    async def complete(self, role: str, prompt: str) -> str:
        """Make exactly one facade generation, without hidden parser correction calls."""
        config = self.settings["models"][role]
        estimate = len(self.encoder.encode(SYSTEM + prompt, disallowed_special=())) + 512
        if estimate + config["max_output_tokens"] > config["context_window"]:
            raise ValueError(f"{role} prompt exceeds configured context budget; evidence/history was not truncated")
        response, _ = await self.models[role].agenerate(
            prompt=prompt,
            system_prompt=SYSTEM,
            max_correction_steps=0,
            max_conversation_restarts=0,
            purpose=f"agro_{role}",
        )
        if not isinstance(response, str):
            raise ValueError("DataDesigner returned a non-text completion")
        if not response.strip():
            raise ValueError(f"{role} returned empty answer content; check reasoning settings and output-token budget")
        return response

    def usage(self) -> dict:
        """Return provider-reported DD usage for this process, including model request failures."""
        return {role: model.usage_stats.model_dump(mode="json") for role, model in self.models.items()}

    async def close(self) -> None:
        """Release all native DD model clients."""
        await asyncio.gather(*(model.aclose() for model in self.models.values()))


def parse_json_response(text: str) -> Any:
    """Parse complete JSON with finite numbers and no duplicate object keys."""

    def object_hook(pairs: list[tuple[str, Any]]) -> dict:
        result: dict = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON field: {key}")
            result[key] = value
        return result

    def invalid_constant(value: str) -> None:
        raise ValueError(f"Non-finite JSON number: {value}")

    def finite_float(value: str) -> float:
        result = float(value)
        if not math.isfinite(result):
            raise ValueError("Non-finite JSON number")
        return result

    return json.loads(text, object_pairs_hook=object_hook, parse_constant=invalid_constant, parse_float=finite_float)


class Caller:
    """Cache complete model responses so interrupted runs do not regenerate completed requests."""

    def __init__(self, backend: Backend, root: Path, identity: dict, progress: Any) -> None:
        self.backend = backend
        self.root = root
        self.identity = identity
        self.progress = progress
        self.counts: Counter = Counter()
        self.root.mkdir(parents=True, exist_ok=True)

    def event(self, request_id: str, role: str, status: str, **details: Any) -> None:
        """Keep cumulative call attempts across crashes without logging credentials or prompts."""
        with (self.root.parent / "call_events.jsonl").open("a") as stream:
            stream.write(
                canonical(
                    {
                        "request_id": request_id,
                        "role": role,
                        "status": status,
                        "utc": datetime.now(UTC).isoformat(),
                        **details,
                    }
                )
                + "\n"
            )
            stream.flush()
            os.fsync(stream.fileno())

    def summary(self) -> dict:
        """Count durable facade attempts across processes, separately from DD transport retries."""
        roles: dict[str, Counter] = {}
        events = self.root.parent / "call_events.jsonl"
        if events.exists():
            with events.open() as stream:
                for line in stream:
                    try:
                        event = json.loads(line)
                    except ValueError:
                        continue  # A crash may leave one incomplete final audit event; responses remain atomic.
                    counts = roles.setdefault(event["role"], Counter())
                    counts[event["status"]] += 1
                    if event["status"] == "completed":
                        counts["completed_seconds"] += event["seconds"]
        return {role: dict(counts) for role, counts in roles.items()}

    async def call(self, role: str, prompt: str) -> Any:
        """Record each attempted facade call and reuse durable responses on resume."""
        request_id = digest({"role": role, "system": SYSTEM, "prompt": prompt, "models": self.identity})
        path = self.root / request_id[:2] / f"{request_id}.json"
        if path.exists():
            record = read_json(path)
            self.counts[f"{role}_cached"] += 1
        else:
            self.counts[f"{role}_attempted"] += 1
            started = time.monotonic()
            self.event(request_id, role, "attempted")
            try:
                response = await self.backend.complete(role, prompt)
            except Exception as exc:
                self.counts[f"{role}_failed"] += 1
                self.event(request_id, role, "failed", error_type=type(exc).__name__)
                self.progress.advance(role, failed=True)
                raise RuntimeError(
                    f"{role} model call failed ({type(exc).__name__}); resume after resolving the cause"
                ) from exc
            record = {"role": role, "response": response, "seconds": time.monotonic() - started}
            save_json(path, record)
            self.event(request_id, role, "completed", seconds=record["seconds"])
        self.progress.advance(role)
        return parse_json_response(record["response"])
