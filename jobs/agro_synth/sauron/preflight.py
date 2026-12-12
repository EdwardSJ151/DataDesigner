# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import asyncio
import importlib
import importlib.metadata
import json
import os
import sqlite3
import sys
from pathlib import Path

from jobs.agro_synth.models import DataDesignerBackend
from jobs.agro_synth.policy import load_settings
from jobs.agro_synth.sauron.native_judge import decode_native_judgment, render_judge_prompt


def verify_native_judge() -> None:
    """Exercise the native column renderer and parser without making a model request."""
    prompt = render_judge_prompt({"category": "knowledge_explanation", "messages": []}, {"chunks": []})
    if "<response_schema>" not in prompt:
        raise RuntimeError("Native judge response schema was not rendered")
    response = decode_native_judgment(
        {"native_response": json.dumps({"overall": {"reasoning": "Parser dependency check.", "score": 3}})}
    )
    if response["score"] != 3:
        raise RuntimeError("Native judge response parser failed")


def verify_separate_turns() -> None:
    """Check both native column types without generating or contacting a server."""
    from data_designer.engine.column_generators.utils.prompt_renderer import create_response_recipe
    from data_designer.engine.models.clients.types import AssistantMessage, ChatCompletionResponse
    from jobs.agro_synth.turns import native, prompts

    probe = prompts.column("probe")
    if create_response_recipe(probe).parse('{"topics":[]}') != {"topics": []}:
        raise RuntimeError("Probe schema/parser failed")
    completion = ChatCompletionResponse(message=AssistantMessage(content="Dependency check"))
    if native.RESPONSE.validate_python(native.RESPONSE.dump_python(completion, mode="json")) != completion:
        raise RuntimeError("Completion-cache codec failed")
    user = prompts.column("user")
    assistant = prompts.column("assistant")
    if create_response_recipe(user).parse('{"question":"Q","context":"Visible data"}')["question"] != "Q":
        raise RuntimeError("User-turn schema/parser failed")
    if (
        create_response_recipe(assistant).parse("Final answer") != "Final answer"
        or not assistant.extract_reasoning_content
    ):
        raise RuntimeError("Assistant text/reasoning configuration failed")
    if "<response_schema>" in prompts.render("assistant", prompts.assistant_task([{"role": "user", "content": "Q"}])):
        raise RuntimeError("Assistant stage unexpectedly received a generator output schema")


def verify_versions(lock: Path) -> dict[str, str]:
    """Check every pinned distribution rather than relying on a previous installation."""
    versions = {}
    for line in lock.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        name, expected = line.split("==")
        actual = importlib.metadata.version(name)
        if actual != expected:
            raise RuntimeError(f"{name}: expected {expected}, found {actual}")
        versions[name] = actual
    for name in ("data-designer", "data-designer-config", "data-designer-engine"):
        actual = importlib.metadata.version(name)
        if actual != "0.0.0+agro.local":
            raise RuntimeError(f"{name}: did not install this fork with its explicit build version")
        versions[name] = actual
    return versions


def main() -> None:
    """Exercise real binary imports, SQLite and DD client construction without inference."""
    versions = verify_versions(Path(__file__).with_name("requirements-client.lock"))
    for module in (
        "ssl",
        "zlib",
        "bz2",
        "lzma",
        "ctypes",
        "fcntl",
        "numpy",
        "pandas",
        "pyarrow",
        "PIL.Image",
        "httpx",
        "huggingface_hub",
        "tiktoken",
        "lxml.etree",
        "duckdb",
        "jsonpath_rust_bindings",
        "sqlfluff",
        "scipy",
    ):
        importlib.import_module(module)
    with sqlite3.connect(":memory:") as db:
        assert db.execute(
            "SELECT json_extract(?, '$.record'), json_array('09022', 'Soja')", ('{"record":1}',)
        ).fetchone() == (1, '["09022","Soja"]')
        db.execute("CREATE TABLE dependency_check (value TEXT PRIMARY KEY)")
        db.execute("INSERT INTO dependency_check VALUES (?)", ("ok",))
    settings = load_settings(Path("jobs/agro_synth/config.qwen.example.json"))
    # Client creation validates the model facade/transport and primes tokenizer assets.
    # No completion or remote model request is made.
    os.environ.update(
        AGRO_API_BASE="http://127.0.0.1:1/v1",
        AGRO_API_KEY="local",
        AGRO_PROBE_MODEL="dependency-check",
        AGRO_GENERATION_MODEL="dependency-check",
        AGRO_JUDGE_MODEL="dependency-check",
    )
    backend = DataDesignerBackend(settings)
    asyncio.run(backend.close())
    verify_native_judge()
    if os.environ.get("AGRO_GENERATION_REVISION") == "v3":
        verify_separate_turns()
    print(
        json.dumps(
            {
                "python": sys.version,
                "versions": versions,
                "client_construction": "passed",
                "native_judge": "passed",
                "separate_turns": "passed" if os.environ.get("AGRO_GENERATION_REVISION") == "v3" else "not selected",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
