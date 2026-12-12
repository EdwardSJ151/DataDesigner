# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import math
import re
import unicodedata
from collections import defaultdict, deque
from typing import Any

POOLS = ("prose", "mixed", "structured")


def settings(config: dict, corpus_counts: dict[str, int]) -> dict:
    given = config.get("clarification", {})
    fractions = given.get("fractions", {"prose": 0.05, "mixed": 0.05, "structured": 0.01})
    if set(fractions) != set(POOLS) or any(
        type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1 for v in fractions.values()
    ):
        raise ValueError("Clarification fractions must name all three pools with values between zero and one")
    targets = {pool: math.ceil(corpus_counts[pool] * fractions[pool]) for pool in POOLS}
    if "counts" in given:
        targets.update(given["counts"])
    if set(targets) != set(POOLS) or any(type(v) is not int or v < 0 for v in targets.values()):
        raise ValueError("Clarification counts must be nonnegative integers for the three pools")
    count = sum(targets.values())
    maximum = given.get("max_exchanges", 10)
    probes = given.get("max_probe_calls", 2 * count)
    if type(count) is not int or count < 0 or type(probes) is not int or probes < 0:
        raise ValueError("Clarification sample/probe budgets must be nonnegative integers")
    if type(maximum) is not int or not 1 <= maximum <= 10:
        raise ValueError("Clarification permits at most 10 user–assistant exchanges")
    enabled = given.get("enabled", True)
    if type(enabled) is not bool:
        raise ValueError("clarification.enabled must be a boolean")
    return {
        "enabled": enabled,
        "count": count,
        "fractions": fractions,
        "corpus_chunks": corpus_counts,
        "max_exchanges": maximum,
        "max_probe_calls": probes,
        "pool_targets": targets,
    }


def budget(config: dict, corpus_counts: dict[str, int]) -> dict:
    policy = settings(config, corpus_counts)
    count = policy["count"] if policy["enabled"] else 0
    return {
        **policy,
        "planned_conversations": count,
        "probe_calls_maximum": policy["max_probe_calls"] if count else 0,
        "blueprint_calls_maximum": count,
        "user_calls_maximum": count * policy["max_exchanges"],
        "topic_overlap_calls_maximum": count,
        "assistant_calls_maximum": count * policy["max_exchanges"],
        "judge_calls_maximum": count,
        "total_calls_maximum": (policy["max_probe_calls"] + count * (3 + 2 * policy["max_exchanges"])) if count else 0,
        "notes": [
            "Fractions apply to distinct eligible primary chunks in the selected inputs, separately per pool; each rounds upward.",
            "Probes run only within their explicit budget; unsupported topics and rejected conversations are not regenerated.",
            "Pool budgets are independent ceilings; shortfalls are reported without transfer to another pool.",
            "A user stop decision is a user-stage call without an exported message; both per-role ceilings remain valid.",
            "Native formatting corrections and transport retries are additional.",
        ],
    }


def relevance_features(text: str) -> dict[str, int]:
    """Ranking hints, never eligibility decisions or a claim that a task is supported."""
    plain = "".join(c for c in unicodedata.normalize("NFKD", text.casefold()) if not unicodedata.combining(c))
    patterns = {
        "conditions": r"\b(se|quando|depende|caso|unless|depending|provided|if)\b",
        "scope_dimensions": r"\b(cultura|safra|cultivar|genotipo|clone|periodo|ano|municipio|profundidade|unidade|unit|method|metodo)\b",
        "procedures": r"\b(amostr\w*|monitor\w*|diagnost\w*|manejo|procedimento|recomend\w*|medicao|interpret\w*)\b",
    }
    return {name: min(20, len(re.findall(pattern, plain))) for name, pattern in patterns.items()}


def ranked_candidates(corpus: Any, groups: list[dict]) -> dict[str, list[dict]]:
    """Review actual primary text, then round-robin ranked candidates across sources."""
    sources: dict[str, dict[str, list[dict]]] = {pool: defaultdict(list) for pool in POOLS}
    features = {}
    for group in groups:
        for chunk_id in group["chunk_ids"]:
            if chunk_id not in features:
                features[chunk_id] = relevance_features(corpus.text(chunk_id))
        profile = {
            name: max(features[c][name] for c in group["chunk_ids"])
            for name in ("conditions", "scope_dimensions", "procedures")
        }
        score = sum(profile.values())
        sources[group["content_type"]][group["source_id"]].append(
            {
                "group": group,
                "ranking_features": profile,
                "ranking_score": score,
                "ranking_basis": "Actual primary-text information dependencies; semantic suitability remains the probe's decision",
            }
        )
    result = {}
    for pool in POOLS:
        queues = {
            sid: deque(
                sorted(
                    items,
                    key=lambda item: (
                        -item["ranking_score"],
                        min(corpus.rows[c]["sequence"] for c in item["group"]["chunk_ids"]),
                        item["group"]["mode"],
                        item["group"]["group_id"],
                    ),
                )
            )
            for sid, items in sorted(
                sources[pool].items(),
                key=lambda pair: (
                    -max(i["ranking_score"] for i in pair[1]),
                    corpus.rows[pair[1][0]["group"]["chunk_ids"][0]]["source_file"],
                    pair[0],
                ),
            )
        }
        ordered = []
        while queues:
            for sid in list(queues):
                ordered.append(queues[sid].popleft())
                if not queues[sid]:
                    del queues[sid]
        result[pool] = ordered
    return result
