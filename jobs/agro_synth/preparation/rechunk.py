# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import argparse
import itertools
import json
import shutil
import sqlite3
from collections import Counter, OrderedDict, defaultdict
from functools import lru_cache
from pathlib import Path

import tiktoken

from jobs.agro_synth.policy import canonical, digest, read_json, save_json
from jobs.agro_synth.preparation.build import file_sha, safe_path, sha
from jobs.agro_synth.preparation.tables import render_panel

MINIMUM, SOFT, HARD = 8192, 16384, 24576
VERSION = 1
MONTHS = {
    name: n
    for n, name in enumerate(
        [
            "Janeiro",
            "Fevereiro",
            "Março",
            "Abril",
            "Maio",
            "Junho",
            "Julho",
            "Agosto",
            "Setembro",
            "Outubro",
            "Novembro",
            "Dezembro",
            "Ano",
        ],
        1,
    )
}


def keys(record: dict, context: dict, source_id: str) -> tuple[str, str, str, str]:
    """Exact source dimensions, with a smaller branch for exceptionally large entities."""
    if "table_id" in record and "geography" in record:
        family = canonical(["ibge", record["table_id"], record.get("survey")])
        cohort = [record.get("classifications"), record.get("period_kind")]
        atom = record["geography"]
        branch = [record.get("variable"), record.get("unit")]
    elif "Código IBGE" in record and "snapshot_at" in record:
        family = canonical(["sicar", context.get("table")])
        cohort = [record.get(k) for k in ["snapshot_at", "table_role", "AnoMes", "UF"]]
        atom = [record.get(k) for k in ["Código IBGE", "Município", "Município/UF"]]
        branch = [record.get(k) for k in ["Módulo Fiscal", "Tipo de Imóvel", "Status", "Condicão do CAR"]]
    elif "NR_REGISTRO" in record:
        family, cohort, atom, branch = source_id, record.get("CLASSE"), record["NR_REGISTRO"], record.get("CULTURA")
    elif "CLASS_ID" in record:
        family, cohort = source_id, record.get("CATEGORY_NAME")
        atom = [record.get("GEOCODE"), record.get("TERRITORY_NAME")]
        branch = record.get("CLASS_LEVEL_1")
    elif "station_code" in record:
        family = source_id
        cohort = [record.get(k) for k in ["reference_period", "variable_description", "unit_text"]]
        header = record.get("measurement_header")
        names = header if isinstance(header, list) else [header]
        month = next((MONTHS[name] for name in names if isinstance(name, str) and name in MONTHS), 99)
        atom, branch = record["station_code"], [f"{month:02d}", header]
    elif "NM_SEGURADO" in record:
        family = source_id
        cohort = [record.get(k) for k in ["NM_CULTURA_GLOBAL", "ANO_APOLICE", "NM_CLASSIF_PRODUTO"]]
        atom, branch = [record.get("SG_UF_PROPRIEDADE"), record["ID_PROPOSTA"]], None
    elif "id_produto" in record:
        family = source_id
        cohort = [
            record.get(k)
            for k in [
                "dsc_nivel_comercializacao",
                "dsc_unidade_comercializacao",
            ]
        ]
        atom = [
            record.get(k)
            for k in [
                "id_produto",
                "produto",
                "descricao_produto_preco_minimo",
                "classificao_produto",
                "uf",
                "cod_ibge",
                "nom_municipio",
                "regionalizacao",
            ]
        ]
        branch = record.get("ano", record.get("ano_inicio_vigencia"))
    else:
        raise ValueError(f"Unreviewed structured schema: {source_id}")
    return family, canonical(cohort), canonical(atom), canonical(branch)


def panel(items: list[dict]) -> dict:
    contexts = [item["context"] for item in items]
    first = contexts[0]
    shared = {key: value for key, value in first.items() if all(key in c and c[key] == value for c in contexts)}
    return {"shared": shared, "records": [item["record"] for item in items], "contexts": contexts}


class Packer:
    def __init__(self, title: str, minimum: int = MINIMUM, soft: int = SOFT, hard: int = HARD) -> None:
        if not 0 < minimum <= soft <= hard:
            raise ValueError("Invalid chunk token budgets")
        self.title, self.minimum, self.soft, self.hard = title, minimum, soft, hard
        self.encoder = tiktoken.get_encoding("cl100k_base")
        self.cache: OrderedDict = OrderedDict()

    def render(self, items: list[dict]) -> tuple[str, int]:
        key = tuple(id(item) for item in items)
        if key in self.cache:
            retained, text, size = self.cache.pop(key)
            self.cache[key] = (retained, text, size)
            return text, size
        if (
            all("NR_REGISTRO" in item["record"] for item in items)
            and len({item["record"]["NR_REGISTRO"] for item in items}) > 1
        ):
            sections = [
                render_panel(panel(list(values)), "Registro " + str(registration)).replace("# ", "## ", 1)
                for registration, values in itertools.groupby(items, key=lambda item: item["record"]["NR_REGISTRO"])
            ]
            text = "# " + self.title + "\n\n" + "\n\n".join(sections)
        else:
            text = render_panel(panel(items), self.title)
        size = len(self.encoder.encode(text, disallowed_special=()))
        if size <= self.hard:
            self.cache[key] = (list(items), text, size)
            if len(self.cache) > 1024:
                self.cache.popitem(last=False)
        return text, size

    def parts(self, atom: list[dict]) -> list[list[dict]]:
        if self.render(atom)[1] <= self.hard:
            return [atom]
        groups = [list(values) for _, values in itertools.groupby(atom, key=lambda item: item["branch"])]
        result = []
        for branch in groups:
            if self.render(branch)[1] <= self.hard:
                result.append(branch)
                continue
            # Split only when even a source-specific sub-group exceeds the ceiling.
            pending = []
            for item in branch:
                if pending and self.render(pending + [item])[1] > self.soft:
                    result.append(pending)
                    pending = []
                if self.render([item])[1] > self.hard:
                    raise ValueError("One source record exceeds the hard token ceiling")
                pending.append(item)
            if pending:
                result.append(pending)
        return result

    def pack(self, atoms: list[list[dict]]) -> list[list[dict]]:
        self.cache.clear()
        units = [part for atom in atoms for part in self.parts(atom)]
        chunks: list[list[list[dict]]] = []
        pending: list[list[dict]] = []
        check_at = 1

        def flatten(values: list[list[dict]]) -> list[dict]:
            return list(itertools.chain.from_iterable(values))

        def fit(values: list[list[dict]]) -> int:
            lo, hi, best = 1, len(values), 1
            while lo <= hi:
                middle = (lo + hi) // 2
                if self.render(flatten(values[:middle]))[1] <= self.soft:
                    best, lo = middle, middle + 1
                else:
                    hi = middle - 1
            return best

        for unit in units:
            # Each already-substantial entity can stand alone. Avoid repeatedly
            # rendering oversized pairs solely to rediscover that they do not fit.
            if pending and self.render(unit)[1] >= self.minimum and self.render(flatten(pending))[1] >= self.minimum:
                while pending and self.render(flatten(pending))[1] > self.soft:
                    end = fit(pending)
                    chunks.append(pending[:end])
                    pending = pending[end:]
                if pending:
                    chunks.append(pending)
                pending = []
                check_at = 1
            pending.append(unit)
            if len(pending) < check_at:
                continue
            size = self.render(flatten(pending))[1]
            if size <= self.soft:
                # Amortize token checks instead of re-rendering a growing table for every row.
                check_at = max(len(pending) + 1, min(len(pending) * 2, int(len(pending) * self.soft / max(size, 1))))
            else:
                while pending and self.render(flatten(pending))[1] > self.soft:
                    end = fit(pending)
                    chunks.append(pending[:end])
                    pending = pending[end:]
                check_at = max(1, len(pending) + 1)
        # A source can end before the next amortized check. Enforce the budget
        # on that remainder too; its final record may add previously shared fields.
        while pending and self.render(flatten(pending))[1] > self.soft:
            end = fit(pending)
            chunks.append(pending[:end])
            pending = pending[end:]
        if pending:
            chunks.append(pending)
        if len(chunks) > 1 and self.render(flatten(chunks[-1]))[1] < self.minimum:
            combined = chunks[-2] + chunks[-1]
            if self.render(flatten(combined))[1] <= self.hard:
                chunks[-2:] = [combined]
            elif len(combined) > 1:
                # Rebalance the final pair at intact logical-unit boundaries.
                candidates = sorted(range(1, len(combined)), key=lambda n: abs(n - len(combined) / 2))
                for boundary in candidates:
                    left, right = combined[:boundary], combined[boundary:]
                    sizes = [self.render(flatten(part))[1] for part in [left, right]]
                    if min(sizes) >= self.minimum and max(sizes) <= self.hard:
                        chunks[-2:] = [left, right]
                        break
        result = [flatten(values) for values in chunks]
        assert sum(map(len, result)) == sum(map(len, atoms))
        assert all(self.render(items)[1] <= self.hard for items in result)
        return result


def rechunk(root: Path, output: Path, *, minimum: int = MINIMUM, soft: int = SOFT, hard: int = HARD) -> dict:
    root, output = root.resolve(), output.resolve()
    if root == output or output.is_relative_to(root) or root.is_relative_to(output):
        raise ValueError("Rechunked output must be separate from the input")
    parent = read_json(root / "preparation.json")
    if not parent.get("anonymized"):
        raise ValueError("Rechunk only the already cleaned and source-enriched corpus")
    binding = {
        "version": VERSION,
        "parent_index": file_sha(root / "index.jsonl"),
        "parent_lookup": file_sha(root / "lookup.sqlite"),
        "catalog": file_sha(root / "source_catalog.json"),
        "code": digest({p.name: p.read_text() for p in [Path(__file__), Path(__file__).with_name("tables.py")]}),
        "minimum": minimum,
        "soft": soft,
        "hard": hard,
    }
    if output.exists():
        if (output / "rechunking.json").exists() and read_json(output / "rechunking.json")["binding"] == binding:
            return read_json(output / "rechunking.json")
        raise ValueError("Output already exists with different/incomplete inputs; left unchanged")
    staging = output.with_name(output.name + ".building")
    if staging.exists():
        raise ValueError(f"An incomplete rechunking build exists: {staging}")
    staging.mkdir(parents=True)
    manifest = read_json(root / "manifest.json")
    catalog = {s["source_id"]: s for s in read_json(root / "source_catalog.json")["sources"]}
    old_rows = [json.loads(line) for line in (root / "index.jsonl").open()]
    folders = {r["source_id"]: Path(r["records_file"]).parent for r in old_rows}
    for category in ["prose", "mixed"]:
        shutil.copytree(root / category, staging / category, symlinks=True)
    for sid, folder in folders.items():
        if catalog[sid]["category"] == "structured":
            (staging / folder).mkdir(parents=True)
    shutil.copyfile(root / "source_catalog.json", staging / "source_catalog.json")
    shutil.copyfile(root / "definitions.json", staging / "definitions.json")
    if (root / "audit").exists():
        shutil.copytree(root / "audit", staging / "audit", symlinks=True)
    source_db = sqlite3.connect(f"{(root / 'lookup.sqlite').as_uri()}?mode=ro", uri=True)
    db = sqlite3.connect(staging / "lookup.sqlite")
    source_db.backup(db)
    db.executescript("""PRAGMA journal_mode=OFF;
        CREATE TABLE record_lineage(source_id TEXT,ordinal INTEGER,parent_chunk_id TEXT,family TEXT,cohort TEXT,atom TEXT,branch TEXT,
            PRIMARY KEY(source_id,ordinal));
        DELETE FROM definition_uses;""")

    @lru_cache(maxsize=8192)
    def context(cid: str) -> dict:
        return json.loads(source_db.execute("SELECT body FROM contexts WHERE context_id=?", (cid,)).fetchone()[0])

    family_sources: dict[str, set[str]] = defaultdict(set)
    scanned = 0
    for sid, ordinal, previous, body, cid in source_db.execute(
        "SELECT source_id,ordinal,chunk_id,body,context_id FROM records ORDER BY source_id,ordinal"
    ):
        record = json.loads(body)
        family, cohort, atom, branch = keys(record, context(cid), sid)
        db.execute(
            "INSERT INTO record_lineage VALUES(?,?,?,?,?,?,?)", (sid, ordinal, previous, family, cohort, atom, branch)
        )
        family_sources[family].add(sid)
        scanned += 1
        if scanned % 100000 == 0:
            print(f"Classified {scanned} structured records", flush=True)
    db.execute("CREATE INDEX packing_order ON record_lineage(family,cohort,atom,branch,source_id,ordinal)")
    db.commit()
    rows = [r for r in old_rows if r["category"] != "structured"]
    sizes: dict[str, list[int]] = defaultdict(list)
    owned: dict[str, list[dict]] = defaultdict(list)
    contributed: dict[str, list[str]] = defaultdict(list)
    context_catalogs: dict[str, dict] = defaultdict(dict)
    definition_ids = {
        (d["authority"], d["field"], canonical(d["definition"])): d["concept_id"]
        for d in read_json(root / "definitions.json")
    }
    atom_totals: Counter = Counter()
    for family, cohort, atom, count in db.execute(
        "SELECT family,cohort,atom,COUNT(*) FROM record_lineage GROUP BY family,cohort,atom"
    ):
        atom_totals[family, cohort, atom] = count
    for family in sorted(family_sources):
        owner = min(family_sources[family], key=lambda sid: (catalog[sid]["source_path"], sid))
        title = catalog[owner]["document_title"]
        packer = Packer(title, minimum, soft, hard)
        query = db.execute(
            """SELECT l.cohort,l.atom,l.branch,r.source_id,r.ordinal,r.body,r.context_id,l.parent_chunk_id
            FROM record_lineage l JOIN records r ON r.source_id=l.source_id AND r.ordinal=l.ordinal
            WHERE l.family=? ORDER BY l.cohort,l.atom,l.branch,r.source_id,r.ordinal""",
            (family,),
        )
        records = (
            {
                "cohort": co,
                "atom": at,
                "branch": br,
                "source_id": sid,
                "ordinal": ordinal,
                "record": json.loads(body),
                "context_id": cid,
                "context": context(cid),
                "parent_chunk_id": previous,
            }
            for co, at, br, sid, ordinal, body, cid, previous in query
        )
        for cohort, cohort_records in itertools.groupby(records, key=lambda item: item["cohort"]):
            atoms = [list(values) for _, values in itertools.groupby(cohort_records, key=lambda item: item["atom"])]
            for items in packer.pack(atoms):
                sequence = len(owned[owner]) + 1
                chunk_id = "grouped_" + owner.replace(":", "_") + f"__{sequence:06d}"
                text, size = packer.render(items)
                source_ids = sorted({item["source_id"] for item in items})
                coverage = Counter(item["atom"] for item in items)
                scopes = [
                    {
                        "key": json.loads(atom),
                        "records_in_chunk": count,
                        "records_in_group": atom_totals[family, cohort, atom],
                        "complete": count == atom_totals[family, cohort, atom],
                    }
                    for atom, count in coverage.items()
                ]
                relative = folders[owner] / f"{sequence:06d}.md"
                row = {
                    "chunk_id": chunk_id,
                    "category": "structured",
                    "source_id": owner,
                    "source_ids": source_ids,
                    "source_metadata": catalog[owner],
                    "source_file": catalog[owner]["source_path"],
                    "source": catalog[owner]["source_path"],
                    "sequence": sequence,
                    "file": str(relative),
                    "records_file": str(folders[owner] / "chunks.jsonl"),
                    "token_count": size,
                    "text_sha256": sha(text),
                    "records": len(items),
                    "parent_chunk_ids": sorted({i["parent_chunk_id"] for i in items}),
                    "logical_family": family,
                    "cohort": json.loads(cohort),
                    "logical_coverage": scopes,
                    "payload_sha256": digest([item["record"] for item in items]),
                    "context_sha256": digest([item["context"] for item in items]),
                    "under_target_reason": "Complete source/cohort remainder" if size < minimum else None,
                    "over_soft_reason": "Preserve an intact logical group or avoid a small cohort tail"
                    if size > soft
                    else None,
                }
                safe_path(staging, str(relative)).write_text(text + "\n")
                typed = [
                    {
                        "source_id": item["source_id"],
                        "ordinal": item["ordinal"],
                        "context_id": item["context_id"],
                        "values": item["record"],
                    }
                    for item in items
                ]
                with (staging / row["records_file"]).open("a") as stream:
                    stream.write(canonical({**row, "text": text, "record_values": typed}) + "\n")
                for item in items:
                    context_catalogs[owner][item["context_id"]] = item["context"]
                db.executemany(
                    "UPDATE records SET chunk_id=? WHERE source_id=? AND ordinal=?",
                    [(chunk_id, i["source_id"], i["ordinal"]) for i in items],
                )
                for sid in source_ids:
                    contributed[sid].append(chunk_id)
                # Reattach every reviewed definition to the chunks using its original authority/context.
                unique_contexts = {(i["source_id"], i["context_id"]): i["context"] for i in items}
                for (sid, _), ctx in unique_contexts.items():
                    for field, definition in ctx.get("fields", {}).items():
                        definition_id = definition_ids.get((sid, field, canonical(definition)))
                        if definition_id:
                            db.execute("INSERT OR IGNORE INTO definition_uses VALUES(?,?)", (definition_id, chunk_id))
                rows.append(row)
                owned[owner].append(row)
                sizes[owner].append(size)
        db.commit()
        print(f"Rechunked {title}: {len(owned[owner])} chunks", flush=True)
    for sid, folder in folders.items():
        if catalog[sid]["category"] != "structured":
            continue
        (staging / folder / "chunks.jsonl").touch(exist_ok=True)
        save_json(staging / folder / "contexts.json", context_catalogs[sid])
        ns = sizes[sid]
        save_json(
            staging / folder / "manifest.json",
            {
                "source_id": sid,
                "source": catalog[sid]["source_path"],
                "source_file": catalog[sid]["source_path"],
                "source_sha256": catalog[sid]["source_sha256"],
                "category": "structured",
                "chunks": len(owned[sid]),
                "tokens": sum(ns),
                "minimum_tokens": min(ns, default=0),
                "maximum_tokens": max(ns, default=0),
                "contributed_chunk_ids": contributed[sid],
                "contributed_records": parent["records_by_source"][sid],
                "layout": "Readable Markdown; lossless record_values in chunks.jsonl; source-scoped contexts.json",
            },
        )
    source_db.close()
    db.commit()
    db.execute("ATTACH DATABASE ? AS parent", (str(root / "lookup.sqlite"),))
    changed = db.execute(
        "SELECT COUNT(*) FROM records r JOIN parent.records p ON p.source_id=r.source_id AND p.ordinal=r.ordinal WHERE r.body!=p.body OR r.context_id!=p.context_id"
    ).fetchone()[0]
    missing = db.execute(
        "SELECT COUNT(*) FROM parent.records p LEFT JOIN records r ON p.source_id=r.source_id AND p.ordinal=r.ordinal WHERE r.ordinal IS NULL"
    ).fetchone()[0]
    assert changed == missing == 0
    assert db.execute("SELECT COUNT(*) FROM records").fetchone()[0] == scanned
    db.execute("DETACH DATABASE parent")
    db.execute("DROP INDEX packing_order")
    integrity = db.execute("PRAGMA integrity_check").fetchone()[0]
    assert integrity == "ok"
    db.commit()
    db.close()
    with (staging / "index.jsonl").open("w") as stream:
        stream.writelines(canonical(row) + "\n" for row in rows)
    local_manifests = {sid: read_json(staging / folder / "manifest.json") for sid, folder in folders.items()}
    for category in ["prose", "mixed", "structured"]:
        ns = [row["token_count"] for row in rows if row["category"] == category]
        manifest.setdefault("categories", {}).setdefault(category, {}).update(
            chunks=len(ns),
            tokens=sum(ns),
            minimum=min(ns, default=0),
            maximum=max(ns, default=0),
            below_target=sum(n < minimum for n in ns) if category == "structured" else sum(n < 2000 for n in ns),
            above_soft=sum(n > soft for n in ns) if category == "structured" else sum(n > 4000 for n in ns),
        )
    manifest.update(
        sources=[
            {**s, **local_manifests[s["source_id"]]} if s["category"] == "structured" else s
            for s in manifest["sources"]
        ],
        structured_layout="logical_records_v1",
        structured_token_budget={"minimum": minimum, "soft": soft, "hard": hard},
        structured_group_mode="single",
        hard_maximum_tokens=max(hard, manifest.get("hard_maximum_tokens", 0)),
    )
    save_json(staging / "manifest.json", manifest)
    report = {
        "binding": binding,
        "records": scanned,
        "structured_chunks": sum(map(len, owned.values())),
        "original_structured_chunks": sum(r["category"] == "structured" for r in old_rows),
        "record_values_changed": changed,
        "records_missing": missing,
        "sqlite_integrity": integrity,
        "sources_contributing": len(contributed),
        "source_directories": len(sizes),
        "below_target": sum(n < minimum for ns in sizes.values() for n in ns),
        "above_soft": sum(n > soft for ns in sizes.values() for n in ns),
        "maximum_tokens": max(n for ns in sizes.values() for n in ns),
        "originals_modified": False,
        "cross_file_families": [sorted(sids) for sids in family_sources.values() if len(sids) > 1],
    }
    save_json(staging / "rechunking.json", report)
    duplicate_chunks = defaultdict(list)
    for row in rows:
        duplicate_chunks[row["text_sha256"]].append(row["chunk_id"])
    save_json(
        staging / "preparation.json",
        {
            **parent,
            "binding": {**binding, "catalog": binding["catalog"]},
            "chunks": len(rows),
            "counts": {**parent["counts"], "structured_chunks": report["structured_chunks"]},
            "prepared_index_sha256": file_sha(staging / "index.jsonl"),
            "lookup_sha256": file_sha(staging / "lookup.sqlite"),
            "rechunking": report,
            "exact_duplicate_chunks": [ids for ids in duplicate_chunks.values() if len(ids) > 1],
        },
    )
    staging.rename(output)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild structured chunks around exact data relationships")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(rechunk(args.input, args.output), ensure_ascii=False))


if __name__ == "__main__":
    main()
