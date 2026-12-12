# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from collections import defaultdict

from jobs.agro_synth.policy import CATEGORIES, digest


def balanced(samples: list[dict]) -> tuple[list[dict], dict]:
    """Choose equal conversation counts with deterministic source/category rotation."""
    pools = {kind: defaultdict(list) for kind in CATEGORIES}
    for sample in samples:
        pools[sample["content_type"]][(sample["source_id"], sample["category"])].append(sample)
    counts = {kind: sum(map(len, queues.values())) for kind, queues in pools.items()}
    target = min(counts.values())
    selected = []
    for kind, queues in pools.items():
        for values in queues.values():
            values.sort(key=lambda sample: digest(sample["sample_id"]))
        remaining = target
        while remaining:
            for key in sorted(list(queues)):
                selected.append(queues[key].pop())
                remaining -= 1
                if not queues[key]:
                    del queues[key]
                if not remaining:
                    break
    return selected, {
        "available": counts,
        "per_pool": target,
        "samples": len(selected),
        "unit": "conversation",
        "includes_clarification": True,
    }


def structured_candidates(groups: list[dict]) -> set[str]:
    """Cap ordinary structured generation at the smaller prose/mixed slot capacity."""
    capacities = {
        kind: sum(group["content_type"] == kind for group in groups)
        * sum(len(levels) for levels in CATEGORIES[kind].values())
        for kind in ("prose", "mixed")
    }
    # Single-pool diagnostics retain their selected inputs.
    limit = min(capacities.values()) if all(capacities.values()) else len(groups)
    queues = defaultdict(list)
    source_queues = defaultdict(list)
    for group in groups:
        if group["content_type"] == "structured":
            source_queues[(group.get("source_family", group["source_id"]), group["source_id"])].append(group)
    for (family, source), values in sorted(source_queues.items()):
        values.sort(key=lambda group: digest(group["group_id"]))
        queues[family].append(values)

    selected = set()
    while queues and len(selected) < limit:
        for key in sorted(list(queues)):
            source = queues[key].pop(0)
            selected.add(source.pop()["group_id"])
            if source:
                queues[key].append(source)
            if not queues[key]:
                del queues[key]
            if len(selected) == limit:
                break
    return selected
