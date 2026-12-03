# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import hashlib
import json
import tarfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from jobs.agro_synth.policy import CATEGORIES, digest


class Corpus:
    """Read immutable text seeds with reviewed exclusions and source-local groups."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.manifest = json.loads((self.root / "manifest.json").read_text())
        self.index_hash = hashlib.sha256((self.root / "index.jsonl").read_bytes()).hexdigest()
        self.rows: dict[str, dict] = {}
        self.sources: dict[str, list[dict]] = defaultdict(list)
        with (self.root / "index.jsonl").open() as stream:
            for line in stream:
                row = json.loads(line)
                if row.get("held_for_source_review") or row.get("duplicate_of"):
                    continue
                if row["category"] not in CATEGORIES:
                    raise ValueError(f"Unknown seed category: {row['category']}")
                if row["chunk_id"] in self.rows:
                    raise ValueError(f"Duplicate chunk ID: {row['chunk_id']}")
                self.rows[row["chunk_id"]] = row
                self.sources[row["source_id"]].append(row)
        for rows in self.sources.values():
            rows.sort(key=lambda row: row["sequence"])
            if len({row["sequence"] for row in rows}) != len(rows):
                raise ValueError("Duplicate source sequence")
        self.history_neighbors: dict[str, set[str]] = {key: {key} for key in self.rows}
        for rows in self.sources.values():
            sequences = {row["sequence"]: row["chunk_id"] for row in rows}
            for row in rows:
                previous = sequences.get(row.get("previous_sequence"))
                if row.get("overlap_text_sha256") and previous:
                    self.history_neighbors[row["chunk_id"]].add(previous)
                    self.history_neighbors[previous].add(row["chunk_id"])
        self.fingerprint = digest({"manifest": self.manifest, "index_sha256": self.index_hash})

    def text(self, chunk_id: str) -> str:
        """Verify a seed's original digest each time it enters model context."""
        row = self.rows[chunk_id]
        path = (self.root / row["file"]).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError(f"Chunk path escapes corpus: {chunk_id}")
        text = path.read_text().removesuffix("\n")
        if hashlib.sha256(text.encode()).hexdigest() != row["text_sha256"]:
            raise ValueError(f"Seed checksum changed: {chunk_id}")
        return text

    def groups(self) -> list[dict]:
        """Build singles and full, non-overlapping windows separately per source."""
        groups: list[dict] = []
        for source, rows in self.sources.items():
            kind = rows[0]["category"]
            windows = [[row] for row in rows] if kind != "structured" else []
            size = 4 if kind == "structured" else 3
            windows.extend(rows[start : start + size] for start in range(0, len(rows) - size + 1, size))
            for window in windows:
                ids = [row["chunk_id"] for row in window]
                groups.append(
                    {
                        "group_id": digest({"chunks": ids})[:24],
                        "source_id": source,
                        "content_type": kind,
                        "mode": "single" if len(ids) == 1 else f"bundle_{len(ids)}",
                        "chunk_ids": ids,
                        "history_chunk_ids": sorted(set().union(*(self.history_neighbors[key] for key in ids))),
                    }
                )
        return groups

    def evidence(self, group: dict) -> dict:
        """Include explicit section/table companions without turning them into targets."""
        by_sequence = {row["sequence"]: row for row in self.sources[group["source_id"]]}
        main = group["chunk_ids"]
        companion_ids: set[str] = set()
        unavailable: list[int] = []
        pending = list(main)
        visited: set[str] = set()
        while pending:
            chunk_id = pending.pop()
            if chunk_id in visited:
                continue
            visited.add(chunk_id)
            row = self.rows[chunk_id]
            for sequence in row.get("referenced_chunk_sequences", []) + row.get("method_context_sequences", []):
                if sequence not in by_sequence:
                    unavailable.append(sequence)
                else:
                    linked = by_sequence[sequence]["chunk_id"]
                    if linked not in main:
                        companion_ids.add(linked)
                    if linked not in visited:
                        pending.append(linked)
        if unavailable:
            raise ValueError(f"Required companions excluded or missing: {sorted(set(unavailable))}")
        chunks = [
            {
                "chunk_id": chunk_id,
                "role": "primary" if chunk_id in main else "companion",
                "source_file": self.rows[chunk_id]["source_file"],
                "source_review_flags": self.rows[chunk_id].get("source_review_flags", []),
                "text": self.text(chunk_id),
            }
            for chunk_id in main + sorted(companion_ids)
        ]
        return {"source_id": group["source_id"], "chunks": chunks}


def select_pilot(groups: list[dict], per_type: int) -> list[dict]:
    """Round-robin source families and single/bundle modes for a repeatable pilot."""
    selected: set[str] = set()
    for kind in CATEGORIES:
        queues: dict[tuple[str, str], list[dict]] = defaultdict(list)
        for group in groups:
            if group["content_type"] == kind:
                queues[(group["source_id"], group["mode"])].append(group)
        count = 0
        while queues and count < per_type:
            for key in list(queues):
                selected.add(queues[key].pop(0)["group_id"])
                count += 1
                if not queues[key]:
                    del queues[key]
                if count >= per_type:
                    break
    return [group for group in groups if group["group_id"] in selected]


def budget(groups: list[dict]) -> dict[str, Any]:
    """Report first-pass upper bounds, before unsupported slots and heuristics."""
    counts = Counter((group["content_type"], group["mode"]) for group in groups)
    rows: list[dict] = []
    for (kind, mode), count in sorted(counts.items()):
        generations = count * sum(len(slots) for slots in CATEGORIES[kind].values())
        probes = count * len(CATEGORIES[kind])
        rows.append(
            {
                "content_type": kind,
                "mode": mode,
                "inputs": count,
                "probing_calls": probes,
                "generation_calls": generations,
                "judge_calls_maximum": generations,
                "total_calls_maximum": probes + generations * 2,
            }
        )
    columns = ("inputs", "probing_calls", "generation_calls", "judge_calls_maximum", "total_calls_maximum")
    return {
        "rows": rows,
        "totals": {column: sum(row[column] for row in rows) for column in columns},
        "notes": [
            "Judges run on heuristic survivors only; the judge budget is an upper bound.",
            "Retries, replacement attempts, and model transport retries are additional.",
            "Only full bundles are included; structured tails are reported separately.",
        ],
    }


def pack_corpus(corpus: Corpus, output: Path) -> None:
    """Package readable seed files for another machine, excluding external asset symlinks."""
    if output.resolve().is_relative_to(corpus.root):
        raise ValueError("Write the archive outside the seed directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    with tarfile.open(temporary, "w:gz") as archive:
        for name in ("manifest.json", "index.jsonl"):
            archive.add(corpus.root / name, arcname=f"chunks_v2/{name}", recursive=False)
        for chunk_id, row in corpus.rows.items():
            corpus.text(chunk_id)
            archive.add(corpus.root / row["file"], arcname=f"chunks_v2/{row['file']}", recursive=False)
    temporary.replace(output)
