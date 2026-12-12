# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from typing import Any

from jobs.agro_synth.policy import CATEGORIES, digest


def normalized(text: str) -> str:
    text = "".join(c for c in unicodedata.normalize("NFKD", text.casefold()) if not unicodedata.combining(c))
    return " ".join(re.findall(r"\w+", text))


class TopicLedger:
    """Reserve all ordinary probe targets, including unused reserves and split-entity neighbors."""

    def __init__(self) -> None:
        self.entries: dict[str, dict] = {}
        self.by_chunk: dict[str, set[str]] = defaultdict(set)

    def add(self, group: dict, category: str, topic: dict, *, goal: str | None = None) -> None:
        entry = {
            "category": category,
            "topic": goal or topic["topic"],
            "source_scope": topic["source_scope"],
            "evidence_anchors": topic["evidence_anchors"],
        }
        key = digest({"group": group["group_id"], **entry})
        self.entries[key] = entry
        for chunk in set(group["history_chunk_ids"]) | {a["chunk_id"] for a in topic["evidence_anchors"]}:
            self.by_chunk[chunk].add(key)

    def relevant(self, group: dict, evidence: dict) -> list[dict]:
        ids = set(group["history_chunk_ids"]) | {c["chunk_id"] for c in evidence["chunks"]}
        matches = set().union(*(self.by_chunk[chunk] for chunk in ids))
        source_words = set(normalized(" ".join(c.get("text", "") for c in evidence["chunks"])).split())
        for key, entry in self.entries.items():
            words = {word for word in normalized(entry["topic"]).split() if len(word) > 3}
            if len(words) >= 3 and words <= source_words:
                matches.add(key)
        return [self.entries[key] for key in sorted(matches)]

    def exact_conflict(self, goal: str, relevant: list[dict]) -> bool:
        return normalized(goal) in {normalized(entry["topic"]) for entry in relevant}


def ordinary_probes(job: Any) -> TopicLedger:
    """A barrier: clarification cannot start while any applicable ordinary probe is missing."""
    ledger = TopicLedger()
    for group in job.groups:
        state = job.state(group)
        if state.get("blocked_evidence"):
            continue
        for category in CATEGORIES[group["content_type"]]:
            if category not in state["probes"]:
                raise ValueError("Complete ordinary pool/category probing before clarification")
            for topic in state["probes"][category]["topics"]:
                ledger.add(group, category, topic)
    return ledger
