# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import argparse
import json
import sqlite3
from collections import Counter
from pathlib import Path

import tiktoken

from jobs.agro_synth.policy import canonical, digest, read_json, save_json
from jobs.agro_synth.preparation.build import file_sha, sha
from jobs.agro_synth.preparation.rechunk import Packer, keys


def verify(parent: Path, root: Path) -> dict:
    """Independently compare every exported typed record/context and Markdown rendering."""
    original = sqlite3.connect(f"{(parent.resolve() / 'lookup.sqlite').as_uri()}?mode=ro", uri=True)
    output = sqlite3.connect(f"{(root.resolve() / 'lookup.sqlite').as_uri()}?mode=ro", uri=True)
    output.execute("CREATE TEMP TABLE seen(source_id TEXT,ordinal INTEGER,PRIMARY KEY(source_id,ordinal))")
    catalog = {s["source_id"]: s for s in read_json(root / "source_catalog.json")["sources"]}
    parent_rows = {r["chunk_id"]: r for r in map(json.loads, (parent / "index.jsonl").open())}
    rows = {r["chunk_id"]: r for r in map(json.loads, (root / "index.jsonl").open())}
    encoder = tiktoken.get_encoding("cl100k_base")
    hard = read_json(root / "manifest.json")["structured_token_budget"]["hard"]
    group_counts = {
        (f, c, a): n
        for f, c, a, n in output.execute(
            "SELECT family,cohort,atom,COUNT(*) FROM record_lineage GROUP BY family,cohort,atom"
        )
    }
    counts: Counter = Counter()
    sources: Counter = Counter()
    sizes = []
    cross_source = 0
    context_cache = {}
    complete, incomplete = set(), set()
    unchanged_files = 0
    for kind in ("prose", "mixed"):
        for before in (parent / kind).rglob("*"):
            after = root / before.relative_to(parent)
            if before.is_symlink():
                assert after.is_symlink() and after.readlink() == before.readlink()
            elif before.is_file():
                assert file_sha(before) == file_sha(after)
                unchanged_files += 1
    for row in rows.values():
        text = (root / row["file"]).read_text().removesuffix("\n")
        assert sha(text) == row["text_sha256"], row["chunk_id"]
        assert row["source_metadata"] == catalog[row["source_id"]]
        counts[row["category"]] += 1
        if row["category"] != "structured":
            assert row == parent_rows[row["chunk_id"]]
            assert (root / row["file"]).read_bytes() == (parent / row["file"]).read_bytes()
            if row.get("readable_file"):
                assert file_sha(root / row["readable_file"]) == file_sha(parent / row["readable_file"])
    files = sorted({r["records_file"] for r in rows.values() if r["category"] == "structured"})
    seen_chunks = set()
    for file in files:
        contexts = read_json(root / Path(file).parent / "contexts.json")
        for line in (root / file).open():
            packed = json.loads(line)
            row = rows[packed["chunk_id"]]
            assert {k: v for k, v in packed.items() if k not in {"text", "record_values"}} == row
            assert row["chunk_id"] not in seen_chunks
            seen_chunks.add(row["chunk_id"])
            items = []
            chunk_sources = set()
            parents = set()
            for value in packed["record_values"]:
                sid, ordinal, cid = value["source_id"], value["ordinal"], value["context_id"]
                before = original.execute(
                    "SELECT body,context_id,chunk_id FROM records WHERE source_id=? AND ordinal=?", (sid, ordinal)
                ).fetchone()
                assert before is not None and json.loads(before[0]) == value["values"] and before[1] == cid
                after = output.execute(
                    "SELECT body,context_id,chunk_id FROM records WHERE source_id=? AND ordinal=?", (sid, ordinal)
                ).fetchone()
                assert after[:2] == before[:2] and after[2] == row["chunk_id"]
                if cid not in context_cache:
                    context_cache[cid] = json.loads(
                        original.execute("SELECT body FROM contexts WHERE context_id=?", (cid,)).fetchone()[0]
                    )
                assert contexts[cid] == context_cache[cid]
                family, cohort, atom, branch = keys(value["values"], contexts[cid], sid)
                assert family == row["logical_family"] and json.loads(cohort) == row["cohort"]
                output.execute("INSERT INTO seen VALUES(?,?)", (sid, ordinal))
                items.append({"record": value["values"], "context": contexts[cid], "atom": atom, "branch": branch})
                chunk_sources.add(sid)
                parents.add(before[2])
                sources[sid] += 1
            assert sorted(chunk_sources) == row["source_ids"]
            assert sorted(parents) == row["parent_chunk_ids"]
            assert len(items) == row["records"]
            assert digest([i["record"] for i in items]) == row["payload_sha256"]
            assert digest([i["context"] for i in items]) == row["context_sha256"]
            text = Packer(catalog[row["source_id"]]["document_title"]).render(items)[0]
            assert packed["text"] == text == (root / row["file"]).read_text().removesuffix("\n")
            tokens = len(encoder.encode(text, disallowed_special=()))
            assert tokens == row["token_count"] <= hard
            sizes.append(tokens)
            cross_source += len(chunk_sources) > 1
            atom_counts = Counter(i["atom"] for i in items)
            for scope in row["logical_coverage"]:
                atom = canonical(scope["key"])
                actual = group_counts[row["logical_family"], canonical(row["cohort"]), atom]
                assert scope["records_in_chunk"] == atom_counts[atom]
                assert scope["records_in_group"] == actual
                assert scope["complete"] == (actual == atom_counts[atom])
                (complete if scope["complete"] else incomplete).add(
                    (row["logical_family"], canonical(row["cohort"]), atom)
                )
        print(f"Verified {len(seen_chunks)} structured chunks / {sum(sources.values())} records", flush=True)
    assert len(seen_chunks) == counts["structured"]
    assert (
        output.execute("SELECT COUNT(*) FROM seen").fetchone()[0]
        == original.execute("SELECT COUNT(*) FROM records").fetchone()[0]
    )
    assert (
        output.execute(
            "SELECT COUNT(*) FROM records r LEFT JOIN seen s USING(source_id,ordinal) WHERE s.ordinal IS NULL"
        ).fetchone()[0]
        == 0
    )
    assert dict(sources) == read_json(parent / "preparation.json")["records_by_source"]
    directory_count = 0
    for local in (root / "structured").glob("*/manifest.json"):
        metadata = read_json(local)
        refs = read_json(local.parent / "contributed_chunks.json")
        assert refs and list(local.parent.glob("*.md"))
        for ref in refs:
            row = rows[ref["chunk_id"]]
            assert metadata["source_id"] in row["source_ids"]
            assert (local.parent / ref["file"]).resolve() == (root / row["file"]).resolve()
        directory_count += 1
    assert directory_count == len(sources)
    original.close()
    output.close()
    return {
        "by_category": dict(counts),
        "records_compared": sum(sources.values()),
        "sources_compared": len(sources),
        "typed_records_and_contexts_identical": True,
        "markdown_rerender_identical": True,
        "all_prose_mixed_files_identical": True,
        "unchanged_prose_mixed_files": unchanged_files,
        "structured_source_directories_with_readable_chunks": directory_count,
        "missing_records": 0,
        "duplicate_record_identities": 0,
        "cross_source_chunks": cross_source,
        "complete_logical_groups": len(complete),
        "split_logical_groups": len(incomplete),
        "minimum_tokens": min(sizes),
        "maximum_tokens": max(sizes),
        "below_8192": sum(n < 8192 for n in sizes),
        "above_16384": sum(n > 16384 for n in sizes),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.parent, args.root)
    save_json(args.report, result)
    print(canonical(result), flush=True)


if __name__ == "__main__":
    main()
