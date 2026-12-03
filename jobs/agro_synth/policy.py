# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

CATEGORIES: dict[str, dict[str, tuple[str, ...]]] = {
    "prose": {
        "knowledge_explanation": ("normal", "hard"),
        "practical_guidance": ("normal", "hard"),
        "rules_conditions": ("normal", "hard"),
    },
    "mixed": {
        "study_method_explanation": ("normal", "hard"),
        "evidence_reasoning": ("normal", "hard"),
        "quantitative_application": ("normal", "hard"),
        "application": ("normal", "hard"),
    },
    "structured": {
        "normal_qa": ("normal", "hard"),
        "comparison": ("normal", "hard"),
        "arithmetic": ("easy", "medium", "hard"),
    },
}


def canonical(value: Any) -> str:
    """Serialize values consistently for fingerprints and JSONL."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))


def digest(value: Any) -> str:
    """Fingerprint JSON-compatible content."""
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def save_json(path: Path, value: Any) -> None:
    """Atomically replace a checkpoint; readers never see partial JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as stream:
        stream.write(canonical(value) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def read_json(path: Path) -> Any:
    """Read a JSON checkpoint."""
    return json.loads(path.read_text())


def load_settings(path: Path) -> dict[str, Any]:
    """Load declarative job settings without resolving credentials."""
    settings = read_json(path)
    for key in ("provider", "models", "generation", "heuristics", "publishing"):
        if key not in settings:
            raise ValueError(f"Missing configuration section: {key}")
    for role in ("probe", "generation", "judge"):
        model = settings["models"][role]
        if model["context_window"] <= model["max_output_tokens"] + 512:
            raise ValueError(f"Insufficient context window for {role}")
    generation = settings["generation"]
    if generation["source_workers"] < 1 or generation["max_slot_attempts"] < 1:
        raise ValueError("source_workers and max_slot_attempts must be positive")
    if settings["heuristics"]["min_answer_chars"] != 20:
        raise ValueError("The agreed non-arithmetic answer floor is 20 characters")
    if settings["publishing"]["minimum_judge_score"] != 3:
        raise ValueError("The agreed minimum judge score is 3")
    if settings["publishing"]["shard_size"] < 1:
        raise ValueError("shard_size must be positive")
    return settings
