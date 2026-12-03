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
    print(json.dumps({"python": sys.version, "versions": versions, "client_construction": "passed"}, indent=2))


if __name__ == "__main__":
    main()
