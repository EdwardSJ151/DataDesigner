# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
import math
import re
from typing import Any

from jobs.agro_synth.heuristics import DuplicateIndex as LegacyDuplicateIndex
from jobs.agro_synth.heuristics import distance_at_most, message_texts, normalize
from jobs.agro_synth.models import Caller as LegacyCaller
from jobs.agro_synth.models import parse_json_response as strict_json_response
from jobs.agro_synth.policy import canonical, digest
from jobs.agro_synth.revisions.heuristics_v2 import normalize_sample


def parse_json_response(text: str) -> Any:
    """Unwrap a whole JSON fence/BOM; never guess missing or conflicting JSON content."""
    text = text.removeprefix("\ufeff").strip()
    fence = re.fullmatch(r"```(?:json)?\s*\n(.*?)\n```", text, flags=re.DOTALL | re.IGNORECASE)
    content = fence.group(1) if fence else text
    try:
        return strict_json_response(content)
    except ValueError as exc:
        if not str(exc).startswith("Duplicate JSON field:"):
            raise

    def identical_keys(pairs: list[tuple[str, Any]]) -> dict:
        result: dict = {}
        for key, value in pairs:
            if key in result and canonical(result[key]) != canonical(value):
                raise ValueError(f"Conflicting JSON field: {key}")
            result[key] = value
        return result

    def invalid_constant(value: str) -> None:
        raise ValueError(f"Non-finite JSON number: {value}")

    def finite_float(value: str) -> float:
        result = float(value)
        if not math.isfinite(result):
            raise ValueError("Non-finite JSON number")
        return result

    return json.loads(
        content, object_pairs_hook=identical_keys, parse_constant=invalid_constant, parse_float=finite_float
    )


class Caller(LegacyCaller):
    """Recover explicit complete turns before the legacy unsupported-flag shortcut."""

    async def call(self, role: str, prompt: str) -> Any:
        result = await super().call(role, prompt)
        if role == "generation" and isinstance(result, dict):
            normalize_sample(result)
        return result


class DuplicateIndex(LegacyDuplicateIndex):
    """Reject only identical complete conversations, preserving case and scientific units."""

    def check_and_add(self, sample: dict, chunk_ids: list[str], limit: int) -> list[str]:
        question, _ = message_texts(sample)
        exact_hash = digest([{"role": item["role"], "content": item["content"]} for item in sample["messages"]])
        cursor = self.connection.cursor()
        if cursor.execute(
            "SELECT 1 FROM samples WHERE exact_hash=? AND id!=?", (exact_hash, sample["sample_id"])
        ).fetchone():
            return ["exact_duplicate"]
        if chunk_ids:
            placeholders = ",".join("?" for _ in chunk_ids)
            candidates = cursor.execute(
                f"SELECT DISTINCT s.question FROM samples s JOIN chunks c ON c.sample=s.id "
                f"WHERE c.chunk IN ({placeholders}) AND s.id!=?",
                [*chunk_ids, sample["sample_id"]],
            )
            if any(distance_at_most(previous, normalize(question), limit) for (previous,) in candidates):
                notes = sample.get("heuristic_review_notes")
                if not isinstance(notes, list) or not all(isinstance(note, str) for note in notes):
                    sample["original_heuristic_review_notes"] = notes
                    notes = sample["heuristic_review_notes"] = []
                if "similar_question_requires_review" not in notes:
                    notes.append("similar_question_requires_review")
        cursor.execute(
            "INSERT OR REPLACE INTO samples VALUES(?,?,?)", (sample["sample_id"], exact_hash, normalize(question))
        )
        cursor.executemany(
            "INSERT OR IGNORE INTO chunks VALUES(?,?)", [(chunk, sample["sample_id"]) for chunk in chunk_ids]
        )
        self.connection.commit()
        return []
