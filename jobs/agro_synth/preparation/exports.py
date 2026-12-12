# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path

import yaml

from jobs.agro_synth.policy import canonical, read_json
from jobs.agro_synth.publishing import write_shards as original_write_shards

SCHEMA = Path(__file__).with_name("export_features.json")


@lru_cache(maxsize=1)
def schema() -> dict:
    return read_json(SCHEMA)


def training_row(sample: dict) -> dict:
    """Stable training columns; retain arbitrary generation annotations losslessly."""
    columns = schema()["columns"]
    row = {key: sample.get(key) for key in columns if key not in {"generation_metadata", "judge"}}
    for key in schema()["json_columns"]:
        if row[key] is not None:
            row[key] = canonical(row[key])
    for key in ("user_questions", "pass_trace_ids", "context_message_indices", "heuristic_review_notes", "citacao"):
        row[key] = sample.get(key, [])
    row["assistant_reasoning"] = sample.get("assistant_reasoning", [])
    row["assistant_reasoning_raw"] = sample.get("assistant_reasoning_raw", row["assistant_reasoning"])
    row["assistant_reasoning_edits"] = sample.get("assistant_reasoning_edits", [])
    row["evidence_quote"] = sample.get("evidence_quote", [])
    row["judge"] = sample.get("judge", {"reason": None, "score": None})
    row["nota_validador"] = sample.get("nota_validador", row["judge"].get("score"))
    row["generation_metadata"] = canonical({k: v for k, v in sample.items() if k not in columns})
    return row


def write_shards(rows: Iterator[dict], directory: Path, shard_size: int) -> dict:
    return original_write_shards((training_row(row) for row in rows), directory, shard_size)


def with_features(card: str, filtered: bool) -> str:
    """Declare nullable/list types for HF readers, without a runtime datasets dependency."""
    _, header, body = card.split("---", 2)
    metadata = yaml.safe_load(header)
    features = schema()["features"]
    metadata["dataset_info"] = [
        {"config_name": name, "features": features} for name in (("raw", "filtered") if filtered else ("raw",))
    ]
    return (
        "---\n"
        + yaml.safe_dump(metadata, sort_keys=False, allow_unicode=True)
        + "---"
        + body
        + "\n`topic` and `source_release` are lossless JSON text; `generation_metadata` preserves additional annotations.\n"
    )
