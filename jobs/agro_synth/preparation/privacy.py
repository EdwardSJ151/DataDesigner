# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
import secrets
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

import tiktoken

from jobs.agro_synth.policy import canonical, read_json, save_json
from jobs.agro_synth.preparation.build import file_sha, safe_path, sha
from jobs.agro_synth.preparation.tables import parse_panel, render_typed_panel

VERSION = 1
IDENTITIES = {
    "NM_SEGURADO": "Segurado",
    "NR_DOCUMENTO_SEGURADO": "Documento",
    "NR_APOLICE": "Apólice",
    "ID_PROPOSTA": "Proposta",
    "NR_PROPOSTA": "Número de proposta",
}
COORDINATES = {
    "LATITUDE",
    "LONGITUDE",
    "NR_DECIMAL_LATITUDE",
    "NR_DECIMAL_LONGITUDE",
    "NR_GRAU_LAT",
    "NR_GRAU_LONG",
    "NR_MIN_LAT",
    "NR_MIN_LONG",
    "NR_SEG_LAT",
    "NR_SEG_LONG",
}


def private_key(root: Path) -> bytes:
    """Keep the random pseudonym key outside every exported chunk directory."""
    path = root.parent / ".agro-privacy-key"
    try:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        key = path.read_bytes()
    else:
        key = secrets.token_bytes(32)
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(key)
    if len(key) != 32:
        raise ValueError("The existing private pseudonym key is incomplete; it was left unchanged")
    return key


def redact_record(record: dict, key: bytes) -> dict:
    """Exact insurance fields only; never guess that an agricultural term is a person."""
    if "NM_SEGURADO" not in record:
        return dict(record)
    result = dict(record)
    for field, prefix in IDENTITIES.items():
        value = record.get(field)
        if value not in (None, ""):
            token = hmac.new(key, canonical([field, value]).encode(), hashlib.sha256).hexdigest()[:20]
            result[field] = prefix + " " + token
    # Withhold property location, never replace it with a fabricated coordinate.
    for field in COORDINATES & record.keys():
        if record[field] not in (None, ""):
            result[field] = None
    return result


def sanitize_chunks(root: Path, output: Path) -> dict:
    """Create independently usable Markdown/JSONL chunks without an inference call."""
    root, output = root.resolve(), output.resolve()
    manifest = read_json(root / "manifest.json")
    if manifest.get("privacy", {}).get("version") == VERSION:
        return manifest["privacy"]
    if root == output or root.is_relative_to(output) or output.is_relative_to(root):
        raise ValueError("Privacy output must be separate from original chunks")
    key = private_key(root)
    binding = {
        "version": VERSION,
        "parent_manifest_sha256": file_sha(root / "manifest.json"),
        "parent_index_sha256": file_sha(root / "index.jsonl"),
        "key_fingerprint": hashlib.sha256(key).hexdigest(),
        "code_sha256": file_sha(Path(__file__)),
        "renderer_sha256": file_sha(Path(__file__).with_name("tables.py")),
    }
    if output.exists():
        report = read_json(output / "privacy.json") if (output / "privacy.json").exists() else {}
        if report.get("binding") == binding:
            if report.get("index_sha256") != file_sha(output / "index.jsonl"):
                raise ValueError("Sanitized chunk index changed")
            return report
        raise ValueError("Privacy output already exists with different/incomplete inputs; left unchanged")
    staging = output.with_name(output.name + ".building")
    if staging.exists():
        raise ValueError(f"Inspect the incomplete privacy build before continuing: {staging}")
    shutil.copytree(root, staging, symlinks=True)
    encoder = tiktoken.get_encoding("cl100k_base")
    rows = [json.loads(line) for line in (root / "index.jsonl").open()]
    updates: dict[str, dict] = {}
    by_source: dict[str, list[dict]] = {}
    counts: Counter = Counter()
    for row in rows:
        if row["category"] == "structured":
            by_source.setdefault(row["source_id"], []).append(row)
    for source_id, source_rows in by_source.items():
        changed_source = False
        records_path = safe_path(root, source_rows[0]["records_file"])
        originals = {r["chunk_id"]: r for r in map(json.loads, records_path.open())} if records_path.exists() else {}
        changed_records: dict[str, dict] = {}
        for row in source_rows:
            text = safe_path(root, row["file"]).read_text().removesuffix("\n")
            if sha(text) != row["text_sha256"]:
                raise ValueError("Input chunk checksum mismatch")
            # Every structured chunk is screened, but only insurance rows are transformed.
            if "NM_SEGURADO" not in text:
                continue
            panel = parse_panel(text)
            transformed = [redact_record(record, key) for record in panel["records"]]
            for before, after in zip(panel["records"], transformed):
                if before == after:
                    continue
                allowed = set(IDENTITIES) | COORDINATES
                assert {k: v for k, v in before.items() if k not in allowed} == {
                    k: v for k, v in after.items() if k not in allowed
                }
                counts["records_pseudonymized"] += 1
                for field in allowed:
                    if before.get(field) != after.get(field):
                        counts[field] += 1
            if transformed == panel["records"]:
                continue
            rewritten = render_typed_panel({**panel, "records": transformed}, text.splitlines()[0].removeprefix("# "))
            decoded = parse_panel(rewritten)
            assert decoded["records"] == transformed and decoded["contexts"] == panel["contexts"]
            size = len(encoder.encode(rewritten, disallowed_special=()))
            if size > manifest.get("hard_maximum_tokens", 6000):
                raise ValueError(f"Pseudonymized chunk exceeds token limit: {row['chunk_id']}")
            updated = {
                **row,
                "text_sha256": sha(rewritten),
                "token_count": size,
                "payload_sha256": sha(canonical(transformed)),
                "context_sha256": sha(canonical(panel["contexts"])),
                "privacy": {"version": VERSION, "original_text_sha256": row["text_sha256"]},
            }
            safe_path(staging, row["file"]).write_text(rewritten + "\n")
            updates[row["chunk_id"]] = updated
            changed_records[row["chunk_id"]] = {**originals.get(row["chunk_id"], row), **updated, "text": rewritten}
            changed_source = True
            counts["chunks_pseudonymized"] += 1
            if counts["chunks_pseudonymized"] % 500 == 0:
                print(f"Pseudonymized {counts['chunks_pseudonymized']} chunks", flush=True)
        if changed_source:
            destination = safe_path(staging, source_rows[0]["records_file"])
            destination.parent.mkdir(parents=True, exist_ok=True)
            with destination.open("w") as stream:
                for row in source_rows:
                    record = changed_records.get(row["chunk_id"], originals.get(row["chunk_id"]))
                    if record is None:
                        record = {**row, "text": safe_path(root, row["file"]).read_text().removesuffix("\n")}
                    stream.write(canonical(record) + "\n")
            counts["sources_pseudonymized"] += 1
    rows = [updates.get(row["chunk_id"], row) for row in rows]
    with (staging / "index.jsonl").open("w") as stream:
        stream.writelines(canonical(row) + "\n" for row in rows)
    source_updates = {}
    for source_id, source_rows in by_source.items():
        if not any(r["chunk_id"] in updates for r in source_rows):
            continue
        directory = safe_path(staging, source_rows[0]["records_file"]).parent
        original_manifest = read_json(directory / "manifest.json")
        sizes = [updates.get(r["chunk_id"], r)["token_count"] for r in source_rows]
        updated = {
            **original_manifest,
            "tokens": sum(sizes),
            "minimum_tokens": min(sizes),
            "maximum_tokens": max(sizes),
            "below_target": sum(n < 2000 for n in sizes),
            "in_target": sum(2000 <= n <= 4000 for n in sizes),
            "above_target": sum(n > 4000 for n in sizes),
            "source_values": "Non-identity measurements and row relationships retained. Insurance identities pseudonymized; exact property coordinates withheld.",
            "privacy": binding,
        }
        save_json(directory / "manifest.json", updated)
        verification = directory / "verification.json"
        if verification.exists():
            save_json(
                verification,
                {
                    "parent_verification": read_json(verification),
                    "privacy": binding,
                    "checks": [
                        "Every non-identity field unchanged",
                        "All records and row contexts retained",
                        "Typed Markdown roundtrip",
                        "Exact token ceiling",
                        "Consistent keyed pseudonyms",
                    ],
                },
            )
        source_updates[source_id] = updated
    report: dict[str, Any] = {
        "version": VERSION,
        "binding": binding,
        "counts": dict(counts),
        "index_sha256": file_sha(staging / "index.jsonl"),
        "originals_modified": False,
        "llm_calls": 0,
        "method": "Keyed insurance-field pseudonyms; exact property coordinates withheld. No general name recognition or prose rewriting.",
    }
    for category, category_report in manifest.get("categories", {}).items():
        sizes = [r["token_count"] for r in rows if r["category"] == category]
        category_report.update(
            tokens=sum(sizes),
            minimum=min(sizes),
            maximum=max(sizes),
            below_target=sum(n < 2000 for n in sizes),
            in_target=sum(2000 <= n <= 4000 for n in sizes),
            above_target=sum(n > 4000 for n in sizes),
        )
    manifest.update(sources=[source_updates.get(s["source_id"], s) for s in manifest["sources"]], privacy=report)
    save_json(staging / "manifest.json", manifest)
    save_json(staging / "privacy.json", report)
    staging.rename(output)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pseudonymize insurance fields directly in existing chunks, without an LLM"
    )
    parser.add_argument("--chunks-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(sanitize_chunks(args.chunks_root, args.output), ensure_ascii=False))


if __name__ == "__main__":
    main()
