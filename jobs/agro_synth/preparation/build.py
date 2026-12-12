# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

from jobs.agro_synth.policy import canonical, digest, read_json, save_json
from jobs.agro_synth.preparation import tables

CATALOG = Path(__file__).with_name("source_catalog.json")
VERSION = 1
SPANS = Path(__file__).with_name("record_spans.json")


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def file_sha(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def entity_keys(record: dict) -> list[tuple[str, str]]:
    """Explicit keys only; identifiers never coerced to numbers or fuzzy-matched."""
    keys = []
    if record.get("NR_REGISTRO") not in (None, ""):
        keys.append(("registration", canonical([record["NR_REGISTRO"]])))
        keys.append(("registration_crop", canonical([record["NR_REGISTRO"], record.get("CULTURA")])))
    if record.get("ID_PROPOSTA") not in (None, ""):
        keys.append(("proposal", canonical([record["ID_PROPOSTA"]])))
    if record.get("station_code") not in (None, ""):
        keys.append(("station", canonical([record["station_code"]])))
    locality = record.get("geography", record.get("locality"))
    if record.get("table_id") and locality:
        keys.append(
            (
                "ibge_series",
                canonical(
                    [
                        record["table_id"],
                        record.get("variable"),
                        record.get("unit"),
                        record.get("classifications"),
                        locality,
                    ]
                ),
            )
        )
    if record.get("CLASS_ID") is not None:
        keys.append(
            (
                "land_class_territory",
                canonical([record.get("CATEGORY_NAME"), record.get("GEOCODE"), record["CLASS_ID"]]),
            )
        )
    return keys


def schema(connection: sqlite3.Connection) -> None:
    connection.executescript("""
        PRAGMA journal_mode=OFF;
        CREATE TABLE sources(source_id TEXT PRIMARY KEY, metadata TEXT NOT NULL);
        CREATE TABLE contexts(context_id TEXT PRIMARY KEY, body TEXT NOT NULL);
        CREATE TABLE records(source_id TEXT, ordinal INTEGER, chunk_id TEXT, body TEXT NOT NULL, context_id TEXT NOT NULL,
            PRIMARY KEY(source_id,ordinal));
        CREATE TABLE entities(source_id TEXT, kind TEXT, entity_key TEXT, ordinal INTEGER,
            PRIMARY KEY(source_id,kind,entity_key,ordinal)) WITHOUT ROWID;
        CREATE TABLE definitions(concept_id TEXT PRIMARY KEY, body TEXT NOT NULL);
        CREATE TABLE definition_uses(concept_id TEXT,chunk_id TEXT,PRIMARY KEY(concept_id,chunk_id)) WITHOUT ROWID;
        CREATE INDEX records_chunk ON records(chunk_id);
        CREATE TABLE meta(key TEXT PRIMARY KEY,value TEXT NOT NULL);
    """)


def safe_path(root: Path, name: str) -> Path:
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Input path escapes corpus: {name}")
    return path


def binding(root: Path, catalog_path: Path) -> dict:
    return {
        "schema_version": VERSION,
        "manifest": sha((root / "manifest.json").read_text()),
        "index": sha((root / "index.jsonl").read_text()),
        "catalog": sha(catalog_path.read_text()),
        "row_locations": sha(SPANS.read_text()) if SPANS.exists() else None,
        "code": digest({p.name: p.read_text() for p in [Path(__file__), Path(tables.__file__)]}),
    }


def prepare(root: Path, output: Path, catalog_path: Path = CATALOG) -> dict:
    """Build a separate, losslessly verified corpus; never edit input seed files."""
    root, output = root.resolve(), output.resolve()
    if output == root or output.is_relative_to(root) or root.is_relative_to(output):
        raise ValueError("Prepared output must be separate from original chunks")
    identity = binding(root, catalog_path)
    if output.exists():
        if (output / "preparation.json").exists() and read_json(output / "preparation.json")["binding"] == identity:
            return read_json(output / "preparation.json")
        raise ValueError("Output exists with a different or incomplete preparation; it was left unchanged")
    staging = output.with_name(output.name + ".building")
    if staging.exists():
        raise ValueError(f"An incomplete build exists at {staging}; inspect it before removing/rebuilding")
    staging.mkdir(parents=True)
    manifest = read_json(root / "manifest.json")
    catalog = read_json(catalog_path)
    spans = read_json(SPANS) if SPANS.exists() else {}
    sources = {r["source_id"]: r for r in catalog["sources"]}
    if set(sources) != {r["source_id"] for r in manifest["sources"]}:
        raise ValueError("Manual catalogue does not exactly cover input sources")
    connection = sqlite3.connect(staging / "lookup.sqlite")
    schema(connection)
    counts: Counter = Counter()
    source_counts: Counter = Counter()
    context_cache: set[str] = set()
    definitions_seen: dict[str, dict] = {}
    duplicate_chunks: dict[str, list[str]] = defaultdict(list)
    duplicate_sources: dict[str, list[str]] = defaultdict(list)
    indexes = {r["chunk_id"]: r for line in (root / "index.jsonl").open() if (r := json.loads(line))}
    if len(indexes) != sum(s["chunks"] for s in manifest["sources"]):
        raise ValueError("Chunk index count mismatch or duplicate IDs")
    written_index = []
    for number, source in enumerate(manifest["sources"], 1):
        sid = source["source_id"]
        metadata = sources[sid]
        if (metadata["source_path"], metadata["source_sha256"]) != (source["source"], source["source_sha256"]):
            raise ValueError(f"Manual source correlation mismatch: {sid}")
        connection.execute("INSERT INTO sources VALUES (?,?)", (sid, canonical(metadata)))
        duplicate_sources[source["source_sha256"]].append(sid)
        rows = sorted([r for r in indexes.values() if r["source_id"] == sid], key=lambda r: r["sequence"])
        source_folder = Path(rows[0]["records_file"]).parent
        (staging / source_folder).mkdir(parents=True, exist_ok=True)
        original_record_path = safe_path(root, rows[0]["records_file"])
        original_records = (
            {r["chunk_id"]: r for line in original_record_path.open() if (r := json.loads(line))}
            if original_record_path.exists()
            else {}
        )
        with (staging / source_folder / "chunks.jsonl").open("w") as record_stream:
            for row in rows:
                input_path = safe_path(root, row["file"])
                if not input_path.exists() and (row.get("held_for_source_review") or row.get("duplicate_of")):
                    written_index.append({**row, "source_metadata": metadata})
                    counts["excluded_missing_files"] += 1
                    continue
                text = input_path.read_text().removesuffix("\n")
                original = original_records.get(row["chunk_id"], {**row, "text": text})
                if row["category"] == "structured" and "source_record_ordinals" not in original:
                    if row["chunk_id"] not in spans:
                        raise ValueError("Original source row locations are missing")
                    original["source_record_ordinals"] = [
                        n for start, end in spans[row["chunk_id"]] for n in range(start, end + 1)
                    ]
                if sha(text) != row["text_sha256"] or sha(original["text"]) != row["text_sha256"]:
                    raise ValueError(f"Chunk checksum mismatch: {row['chunk_id']}")
                # Copies, rather than symlinks/hardlinks, keep both corpora independently immutable.
                shutil.copyfile(safe_path(root, row["file"]), staging / row["file"])
                enriched = {**row, "source_metadata": metadata}
                if row["category"] == "structured":
                    panel = tables.parse_panel(text)
                    ordinals = original["source_record_ordinals"]
                    if len(panel["records"]) != row["records"] or len(ordinals) != row["records"]:
                        raise ValueError("Record count or ordinal mismatch")
                    # Original hashes cover insertion order before factoring; preserve them,
                    # and bind a new canonical semantic checksum to the decoded view.
                    enriched["decoded_payload_sha256"] = digest(panel["records"])
                    enriched["decoded_context_sha256"] = digest(panel["contexts"])
                    for ordinal, record, context in zip(ordinals, panel["records"], panel["contexts"]):
                        cid = digest(context)
                        if cid not in context_cache:
                            connection.execute("INSERT INTO contexts VALUES (?,?)", (cid, canonical(context)))
                            context_cache.add(cid)
                        connection.execute(
                            "INSERT INTO records VALUES (?,?,?,?,?)",
                            (sid, ordinal, row["chunk_id"], canonical(record), cid),
                        )
                        connection.executemany(
                            "INSERT INTO entities VALUES (?,?,?,?)",
                            [(sid, kind, key, ordinal) for kind, key in entity_keys(record)],
                        )
                    for definition in tables.definitions(panel, sid):
                        key = definition["concept_id"]
                        definitions_seen[key] = definition
                        connection.execute(
                            "INSERT OR IGNORE INTO definitions VALUES (?,?)", (key, canonical(definition))
                        )
                        connection.execute("INSERT OR IGNORE INTO definition_uses VALUES (?,?)", (key, row["chunk_id"]))
                    view = tables.render_panel(panel, metadata["document_title"])
                    view_name = "views/" + row["file"]
                    view_path = staging / view_name
                    view_path.parent.mkdir(parents=True, exist_ok=True)
                    view_path.write_text(view + "\n")
                    enriched.update(readable_file=view_name, readable_sha256=sha(view))
                    counts["structured_records"] += row["records"]
                    source_counts[sid] += row["records"]
                written_index.append(enriched)
                record_stream.write(canonical({**original, **enriched}) + "\n")
                duplicate_chunks[row["text_sha256"]].append(row["chunk_id"])
                counts[row["category"] + "_chunks"] += 1
        for file in ["manifest.json", "verification.json"]:
            if (root / source_folder / file).exists():
                local = read_json(root / source_folder / file)
                save_json(
                    staging / source_folder / file,
                    {**local, "source_metadata": metadata} if file == "manifest.json" else local,
                )
        if source.get("record_counts") and source_counts[sid] != source["record_counts"]["included_records"]:
            raise ValueError(f"Source coverage mismatch: {sid}")
        connection.commit()
        print(f"Prepared {number}/{len(sources)}: {metadata['file_name']}", flush=True)
    connection.execute("INSERT INTO meta VALUES (?,?)", ("binding", canonical(identity)))
    orphan_links = connection.execute(
        "SELECT COUNT(*) FROM entities e LEFT JOIN records r ON r.source_id=e.source_id AND r.ordinal=e.ordinal WHERE r.ordinal IS NULL"
    ).fetchone()[0]
    orphan_contexts = connection.execute(
        "SELECT COUNT(*) FROM records r LEFT JOIN contexts c ON c.context_id=r.context_id WHERE c.context_id IS NULL"
    ).fetchone()[0]
    wrong_registration_scopes = connection.execute("""SELECT COUNT(*) FROM entities e JOIN records r ON r.source_id=e.source_id AND r.ordinal=e.ordinal
        WHERE e.kind='registration_crop' AND e.entity_key != json_array(json_extract(r.body,'$.NR_REGISTRO'),json_extract(r.body,'$.CULTURA'))""").fetchone()[
        0
    ]
    unindexed_ibge = connection.execute("""SELECT COUNT(*) FROM (SELECT source_id,ordinal FROM records r
        WHERE json_extract(r.body,'$.table_id') IS NOT NULL
        AND COALESCE(json_extract(r.body,'$.geography'),json_extract(r.body,'$.locality')) IS NOT NULL
        EXCEPT SELECT source_id,ordinal FROM entities WHERE kind='ibge_series')""").fetchone()[0]
    if orphan_links or orphan_contexts or wrong_registration_scopes or unindexed_ibge:
        raise ValueError("Lookup has broken record/context links or mismatched registration/crop scopes")
    integrity = connection.execute("PRAGMA integrity_check").fetchone()[0]
    if (
        integrity != "ok"
        or connection.execute("SELECT COUNT(*) FROM records").fetchone()[0] != counts["structured_records"]
    ):
        raise ValueError("Lookup integrity/count mismatch")
    connection.commit()
    connection.close()
    with (staging / "index.jsonl").open("w") as stream:
        stream.writelines(canonical(r) + "\n" for r in written_index)
    save_json(
        staging / "manifest.json",
        {
            **manifest,
            "preparation_version": VERSION,
            "source_catalog": "source_catalog.json",
            "sources": [{**s, "source_metadata": sources[s["source_id"]]} for s in manifest["sources"]],
        },
    )
    shutil.copyfile(catalog_path, staging / "source_catalog.json")
    save_json(staging / "definitions.json", list(definitions_seen.values()))
    report = {
        "binding": identity,
        "sources": len(sources),
        "chunks": len(written_index),
        "counts": dict(counts),
        "records_by_source": dict(source_counts),
        "all_original_text_checksums_verified": True,
        "all_records_counted_and_semantic_checksums_bound": True,
        "sqlite_integrity": integrity,
        "orphan_entity_links": orphan_links,
        "orphan_context_links": orphan_contexts,
        "incorrect_registration_crop_keys": wrong_registration_scopes,
        "unindexed_ibge_records": unindexed_ibge,
        "prepared_index_sha256": file_sha(staging / "index.jsonl"),
        "lookup_sha256": file_sha(staging / "lookup.sqlite"),
        "project_excluded_source_ids": [
            s["source_id"] for s in sources.values() if s["project_source_restriction"]["excluded_origin"]
        ],
        "definitions": len(definitions_seen),
        "exact_duplicate_chunks": [ids for ids in duplicate_chunks.values() if len(ids) > 1],
        "same_source_content": [ids for ids in duplicate_sources.values() if len(ids) > 1],
        "license_status_counts": dict(Counter(s["license"]["status"] for s in sources.values())),
        "originals_modified": False,
        "anonymized": bool(manifest.get("privacy")),
        "privacy": manifest.get("privacy"),
    }
    save_json(staging / "preparation.json", report)
    os.rename(staging, output)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="CPU-only source metadata, readable views and exact-key lookup preparation"
    )
    parser.add_argument("--chunks-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = prepare(args.chunks_root, args.output)
    print(
        json.dumps(
            {
                k: v
                for k, v in report.items()
                if k not in {"records_by_source", "exact_duplicate_chunks", "same_source_content"}
            }
        )
    )


if __name__ == "__main__":
    main()
