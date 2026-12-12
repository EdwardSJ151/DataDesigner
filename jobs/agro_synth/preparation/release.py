# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from jobs.agro_synth.policy import canonical, read_json, save_json
from jobs.agro_synth.preparation.build import file_sha
from jobs.agro_synth.preparation.corpus import PreparedCorpus

PREFIX = "releases/v2-chunks-prepared"


def build_release(root: Path, output: Path) -> dict:
    """Freeze prepared inputs and HF JSONL views; never alter the original corpus."""
    if output.exists():
        raise FileExistsError(f"Release output exists: {output}")
    if output.resolve().is_relative_to(root.resolve()) or root.resolve().is_relative_to(output.resolve()):
        raise ValueError("Release output must be separate from its input")
    corpus = PreparedCorpus(root)
    output.mkdir(parents=True)
    snapshot = output / "chunks_v2"
    snapshot.mkdir()
    # Shared Markdown symlinks are browsing conveniences, not additional chunks.
    # contributed_chunks.json already points to their canonical regular files.
    for source in sorted(root.rglob("*")):
        if source.is_symlink():
            if not source.resolve().is_relative_to(root.resolve()):
                raise ValueError("External file link in prepared corpus")
            continue
        if not source.is_file():
            continue
        relative = source.relative_to(root)
        if any(part.startswith(".") for part in relative.parts):
            raise ValueError(f"Private/hidden file in prepared corpus: {relative}")
        destination = snapshot / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
    original_rows = [json.loads(line) for line in (root / "index.jsonl").open()]
    rows = {}
    for row in original_rows:
        row["source_metadata"] = corpus.catalog[row["source_id"]]
        actual = row.get("source_ids", [row["source_id"]])
        if row["source_id"] not in actual:
            row["source_file"] = corpus.catalog[min(actual)]["source_path"]
        rows[row["chunk_id"]] = row
    (snapshot / "index.jsonl").write_text("".join(canonical(r) + "\n" for r in rows.values()))
    record_files = sorted({r["records_file"] for r in rows.values()})
    packed_rows = 0
    for relative in record_files:
        source = root / relative
        if not source.exists():
            continue
        with source.open() as reader, (snapshot / relative).open("w") as writer:
            for line in reader:
                value = json.loads(line)
                if value.get("chunk_id") in rows:
                    value.update(rows[value["chunk_id"]])
                writer.write(canonical(value) + "\n")
                packed_rows += 1
    catalogue = read_json(root / "source_catalog.json")
    catalogue["sources"] = list(corpus.catalog.values())
    save_json(snapshot / "source_catalog.json", catalogue)
    with sqlite3.connect(snapshot / "lookup.sqlite") as db:
        for sid, metadata in corpus.catalog.items():
            db.execute("UPDATE sources SET metadata=? WHERE source_id=?", (canonical(metadata), sid))
        assert db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    preparation = read_json(snapshot / "preparation.json")
    preparation["binding"]["catalog"] = file_sha(snapshot / "source_catalog.json")
    preparation["prepared_index_sha256"] = file_sha(snapshot / "index.jsonl")
    preparation["lookup_sha256"] = file_sha(snapshot / "lookup.sqlite")
    preparation["license_status_counts"] = dict(Counter(s["license"]["status"] for s in corpus.catalog.values()))
    preparation["published_metadata_refresh"] = {"typed_record_values_changed": False, "packed_rows": packed_rows}
    save_json(snapshot / "preparation.json", preparation)
    if (snapshot / "logical_manifest_preparation.json").exists():
        aliases = read_json(snapshot / "logical_manifest_preparation.json")
        aliases["shared_markdown_links"] = 0
        aliases["shared_reference_format"] = "contributed_chunks.json points to canonical Markdown; symlink aliases omitted"
        save_json(snapshot / "logical_manifest_preparation.json", aliases)
    frozen = PreparedCorpus(snapshot)
    assert frozen.catalog == corpus.catalog
    assert frozen.manifest == corpus.manifest
    by_source = defaultdict(list)
    eligible = Counter()
    for key, row in frozen.rows.items():
        text = frozen.text(key)
        assert text == corpus.text(key)
        ids = row.get("source_ids", [row["source_id"]])
        if any(frozen.catalog[sid]["project_source_restriction"]["excluded_origin"] for sid in ids):
            continue
        primary = frozen.primary_source({"source_id": row["source_id"], "chunk_ids": [key]})
        folder = Path(row["records_file"]).parent
        item = {
            "chunk_id": key,
            "category": row["category"],
            "source_id": row["source_id"],
            "contributing_source_ids": sorted(ids),
            "file_name": primary["file_name"],
            "document_title": primary["document_title"],
            "source_url": primary["source_url"],
            "text": text,
            "token_count": row["token_count"],
            "metadata_json": canonical(row),
            "sources_json": canonical([frozen.catalog[sid] for sid in sorted(ids)]),
        }
        by_source[folder].append(item)
        eligible[row["category"]] += 1
    for folder, items in by_source.items():
        target = output / "hf" / folder / "chunks.jsonl"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("".join(canonical(v) + "\n" for v in items))
    data = output / "data"
    data.mkdir()
    archive = data / "chunks_v2.tar.gz"
    with tarfile.open(archive, "w:gz", compresslevel=3) as stream:
        for path in sorted(snapshot.rglob("*")):
            if path.is_file():
                stream.add(path, arcname="chunks_v2/" + path.relative_to(snapshot).as_posix(), recursive=False)
    critical = ["manifest.json", "index.jsonl", "preparation.json", "source_catalog.json", "lookup.sqlite", "definitions.json"]
    release = {
        "version": "v2-chunks-prepared",
        "format": "Prepared Markdown and typed JSON/JSONL, plus Hugging Face JSONL text configurations; no Parquet",
        "source_release": frozen.manifest["source_release"],
        "archive": {"path": PREFIX + "/data/chunks_v2.tar.gz", "bytes": archive.stat().st_size, "sha256": file_sha(archive)},
        "files": {name: file_sha(snapshot / name) for name in critical if (snapshot / name).exists()},
        "eligible_chunks": len(frozen.rows),
        "generation_eligible_chunks": sum(eligible.values()),
        "generation_eligible_chunks_by_category": dict(eligible),
        "index_entries": len(rows),
        "sources": len(frozen.catalog),
        "preparation_applied": ["insurance pseudonyms and coordinate withholding", "readable typed tables", "logical structured regrouping", "reviewed filenames and document titles", "correct contributing-file attribution", "researched licence metadata"],
        "private_key_included": False,
        "shared_chunks_duplicated": False,
    }
    save_json(output / "release.json", release)
    features = [{"name": k, "dtype": "int64" if k == "token_count" else "string"} for k in ["chunk_id", "category", "source_id", "file_name", "document_title", "source_url", "text", "token_count", "metadata_json", "sources_json"]]
    features.insert(3, {"name": "contributing_source_ids", "sequence": "string"})
    card = {
        "language": ["pt", "en"], "license": "other", "license_name": "mixed-per-source",
        "license_link": "https://huggingface.co/datasets/EdwardSJ151/agrodata/blob/main/" + PREFIX + "/chunks_v2/source_catalog.json",
        "configs": [{"config_name": "chunks-" + kind, "data_files": [{"split": "train", "path": "hf/" + kind + "/**/chunks.jsonl"}]} for kind in ["prose", "mixed", "structured"]],
        "dataset_info": [{"config_name": "chunks-" + kind, "features": features} for kind in ["prose", "mixed", "structured"]],
    }
    description = "# Prepared V2 generation chunks\n\nAnonymization, table preparation, structured regrouping and reviewed source/licence metadata are already applied. Download the verified archive to run DataDesigner without rebuilding these inputs.\n\n"
    description += " | ".join(f"{k}: **{n:,}**" for k, n in eligible.items()) + " generation inputs.\n\n"
    description += "`chunks_v2/` contains Markdown and the original typed record/context JSON files. `lookup.sqlite` is an auxiliary exact-key lookup, not the seed format. Shared chunks occur once; `contributed_chunks.json` links them to every contributing source. Structured source directories are retained.\n\n"
    description += "The HF configurations expose one row per eligible chunk. `text` is the prepared readable seed; `metadata_json` and `sources_json` retain scoped metadata and contributor licensing without imposing a shared tabular schema. Source-specific companion retrieval and generation grouping remain the job's responsibility.\n\n"
    description += f"The archive contains all {len(frozen.rows):,} non-held/non-duplicate indexed chunks. The HF configurations additionally omit {len(frozen.rows) - sum(eligible.values()):,} project-excluded source chunks, matching the generation job. Source reviews and licences are in `audit/`; the private pseudonym key is excluded. No synthetic conversations are included.\n"
    (output / "README.md").write_text("---\n" + yaml.safe_dump(card, sort_keys=False, allow_unicode=True) + "---\n\n" + description)
    return release


def main() -> None:
    parser = argparse.ArgumentParser(description="Freeze already prepared chunks for Hugging Face publication")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build_release(args.root, args.output), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
