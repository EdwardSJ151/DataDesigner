# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

from jobs.agro_synth.policy import read_json, save_json
from jobs.agro_synth.preparation.build import file_sha


def finalize(root: Path) -> dict:
    """Refresh derived statistics and give every contributing archive its readable links."""
    manifest = read_json(root / "manifest.json")
    if manifest.get("logical_manifest_version") == 1:
        return manifest
    assert manifest.get("structured_layout") == "logical_records_v1"
    before = file_sha(root / "manifest.json")
    rows = [json.loads(line) for line in (root / "index.jsonl").open()]
    catalog = {s["source_id"]: s for s in read_json(root / "source_catalog.json")["sources"]}
    contributed = defaultdict(list)
    by_id = {r["chunk_id"]: r for r in rows}
    for row in rows:
        if row["category"] == "structured":
            for sid in row["source_ids"]:
                contributed[sid].append(row)
    links = 0
    for source in manifest["sources"]:
        sid = source["source_id"]
        if source["category"] != "structured":
            continue
        folder = root / Path(by_id[contributed[sid][0]["chunk_id"]]["records_file"]).parent
        # Original source directories are retained even when several archive pages
        # contribute to the same logical chunk owned by a different page.
        for local in (root / "structured").glob("*/manifest.json"):
            if read_json(local)["source_id"] == sid:
                folder = local.parent
                break
        refs = []
        for n, row in enumerate(contributed[sid], 1):
            relative = os.path.relpath(root / row["file"], folder)
            refs.append({"chunk_id": row["chunk_id"], "file": relative, "source_ids": row["source_ids"]})
            if row["source_id"] != sid:
                alias = folder / f"shared_{n:06d}.md"
                alias.symlink_to(relative)
                links += 1
        save_json(folder / "contributed_chunks.json", refs)
        source["contributed_chunks"] = len(refs)
    for kind in ("prose", "mixed", "structured"):
        selected = [r for r in rows if r["category"] == kind]
        low, high = manifest["structured_token_budget"]["minimum"], manifest["structured_token_budget"]["soft"]
        if kind != "structured":
            low, high = 2000, 4000
        stats = manifest["categories"][kind]
        stats.update(
            below_target=sum(r["token_count"] < low for r in selected),
            in_target=sum(low <= r["token_count"] <= high for r in selected),
            above_target=sum(r["token_count"] > high for r in selected),
            default_loader_chunks=sum(not (r.get("held_for_source_review") or r.get("duplicate_of")) for r in selected),
            generation_eligible_chunks=sum(
                not (r.get("held_for_source_review") or r.get("duplicate_of"))
                and not any(
                    catalog[sid]["project_source_restriction"]["excluded_origin"]
                    for sid in r.get("source_ids", [r["source_id"]])
                )
                for r in selected
            ),
        )
    manifest.pop("target_tokens", None)
    manifest.update(
        logical_manifest_version=1,
        target_tokens_by_category={
            "prose": [2000, 4000],
            "mixed": [2000, 4000],
            "structured": [manifest["structured_token_budget"][k] for k in ("minimum", "soft")],
        },
    )
    save_json(root / "manifest.json", manifest)
    save_json(
        root / "logical_manifest_preparation.json",
        {
            "version": 1,
            "code_sha256": file_sha(Path(__file__)),
            "parent_manifest_sha256": before,
            "manifest_sha256": file_sha(root / "manifest.json"),
            "shared_markdown_links": links,
            "source_directories_with_data": len(contributed),
            "record_values_modified": False,
            "shared_links_are_additional_generation_inputs": False,
        },
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    finalize(parser.parse_args().root)


if __name__ == "__main__":
    main()
