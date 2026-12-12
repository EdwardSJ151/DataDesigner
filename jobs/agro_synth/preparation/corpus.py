# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
import sqlite3
from functools import lru_cache
from pathlib import Path

from jobs.agro_synth.inputs import Corpus
from jobs.agro_synth.policy import canonical, digest, read_json
from jobs.agro_synth.preparation.build import CATALOG, file_sha, prepare, safe_path, sha
from jobs.agro_synth.preparation.privacy import sanitize_chunks
from jobs.agro_synth.preparation.quotes import verified_fragments


class PreparedCorpus(Corpus):
    """Original seeds plus manually reviewed sources and deterministic record retrieval."""

    def __init__(self, root: Path) -> None:
        if not (root / "preparation.json").exists():
            if not read_json(root / "manifest.json").get("privacy"):
                sanitized = root.with_name(root.name + "_anonymized")
                sanitize_chunks(root, sanitized)
                root = sanitized
            output = root.with_name(root.name + "_prepared")
            prepare(root, output)
            root = output
        super().__init__(root)
        self.preparation = read_json(root / "preparation.json")
        if not self.manifest.get("privacy") and any(
            "sisser" in s.get("source", "").lower() for s in self.manifest["sources"]
        ):
            raise ValueError(
                "Insurance chunks require privacy preparation; pass the original chunks root to rebuild safely"
            )
        self.catalog = {s["source_id"]: s for s in read_json(root / "source_catalog.json")["sources"]}
        if sha((root / "source_catalog.json").read_text()) != self.preparation["binding"]["catalog"]:
            raise ValueError("Prepared source catalogue checksum changed")
        for row in self.rows.values():
            if row["source_metadata"] != self.catalog[row["source_id"]]:
                raise ValueError("Chunk source metadata disagrees with the reviewed catalogue")
            row["source_metadata"] = self.catalog[row["source_id"]]
        if (
            self.preparation.get("lookup_sha256")
            and file_sha(root / "lookup.sqlite") != self.preparation["lookup_sha256"]
        ):
            raise ValueError("Prepared lookup checksum changed")
        if (
            self.preparation.get("prepared_index_sha256")
            and self.index_hash != self.preparation["prepared_index_sha256"]
        ):
            raise ValueError("Prepared index checksum changed")

        self.fingerprint = digest({"base": self.fingerprint, "preparation": self.preparation["binding"]})
        # Validate the archived package first, then apply reviewed licensing metadata.
        # This also updates jobs loading previously downloaded chunks without changing
        # their source text, records, checksums or archived provenance.
        reviewed = {s["source_id"]: s for s in read_json(CATALOG)["sources"]}
        for sid, source in self.catalog.items():
            current = reviewed.get(sid)
            if current is None or current["license"] == source["license"]:
                continue
            if {k: v for k, v in current.items() if k != "license"} != {
                k: v for k, v in source.items() if k != "license"
            }:
                raise ValueError(f"Reviewed licence source identity differs from archived catalogue: {sid}")
            self.catalog[sid] = {**source, "license": current["license"]}
        for row in self.rows.values():
            row["source_metadata"] = self.catalog[row["source_id"]]
        self.fingerprint = digest({"prepared": self.fingerprint, "reviewed_catalog": self.catalog})

    def groups(self) -> list[dict]:
        return [
            g
            for g in super().groups()
            if not any(
                self.catalog[sid]["project_source_restriction"]["excluded_origin"]
                for key in g["chunk_ids"]
                for sid in self.rows[key].get("source_ids", [g["source_id"]])
            )
        ]

    def connection(self) -> sqlite3.Connection:
        return sqlite3.connect(f"{(self.root / 'lookup.sqlite').as_uri()}?mode=ro", uri=True)

    @lru_cache(maxsize=256)
    def text(self, chunk_id: str) -> str:
        original = super().text(chunk_id)
        row = self.rows[chunk_id]
        if not row.get("readable_file"):
            return original
        text = safe_path(self.root, row["readable_file"]).read_text().removesuffix("\n")
        if sha(text) != row["readable_sha256"]:
            raise ValueError("Readable view checksum changed")
        return text

    def lookup(self, source_id: str, kind: str, values: list) -> dict:
        """All matching selected-archive records with exact keys, including original row contexts."""
        if source_id not in self.catalog:
            raise ValueError("Unknown source identity")
        if kind not in {
            "registration",
            "registration_crop",
            "proposal",
            "station",
            "ibge_series",
            "land_class_territory",
        }:
            raise ValueError("Unsupported lookup kind")
        connection = self.connection()
        try:
            if (
                connection.execute(
                    "SELECT 1 FROM entities WHERE source_id=? AND kind=? LIMIT 1", (source_id, kind)
                ).fetchone()
                is None
            ):
                raise ValueError("This source has no index for the requested lookup kind")
            rows = connection.execute(
                """SELECT r.ordinal,r.chunk_id,r.body,c.body
                FROM entities e JOIN records r ON r.source_id=e.source_id AND r.ordinal=e.ordinal
                JOIN contexts c ON c.context_id=r.context_id
                WHERE e.source_id=? AND e.kind=? AND e.entity_key=? ORDER BY r.ordinal""",
                (source_id, kind, canonical(values)),
            ).fetchall()
            return {
                "source_id": source_id,
                "kind": kind,
                "key": values,
                "matched_records": len(rows),
                "coverage": "all matching records in this selected archived source; not the live database",
                "source_scope": self.catalog[source_id].get("dataset_scope", {}),
                "records": [
                    {"ordinal": n, "chunk_id": chunk, "record": json.loads(body), "context": json.loads(context)}
                    for n, chunk, body, context in rows
                ],
            }
        finally:
            connection.close()

    def complete_agrofit_targets(self, group: dict) -> list[dict]:
        if self.manifest.get("structured_layout") == "logical_records_v1":
            # The grouped Markdown already carries its complete records and explicit
            # coverage. Do not duplicate large target/crop lists inside model context.
            return []
        if group["content_type"] != "structured" or "agrofit" not in self.catalog[group["source_id"]]["source_path"]:
            return []
        return self._complete_agrofit_targets(group["source_id"], tuple(group["chunk_ids"]))

    @lru_cache(maxsize=64)
    def _complete_agrofit_targets(self, source_id: str, chunk_ids: tuple[str, ...]) -> list[dict]:
        group = {"source_id": source_id, "chunk_ids": chunk_ids}
        connection = self.connection()
        try:
            placeholders = ",".join("?" for _ in group["chunk_ids"])
            keys = connection.execute(
                f"""SELECT DISTINCT json_array(json_extract(body,'$.NR_REGISTRO'),json_extract(body,'$.CULTURA'))
                    FROM records WHERE chunk_id IN ({placeholders})
                    AND source_id=? AND json_extract(body,'$.NR_REGISTRO') IS NOT NULL""",
                (*group["chunk_ids"], group["source_id"]),
            ).fetchall()
            complete = []
            registration_crops: dict[str, list] = {}
            registration_chunks: dict[str, list[str]] = {}
            for (key,) in keys:
                records = connection.execute(
                    """SELECT r.body,r.chunk_id FROM entities e JOIN records r
                    ON r.source_id=e.source_id AND r.ordinal=e.ordinal
                    WHERE e.source_id=? AND e.kind='registration_crop' AND e.entity_key=? ORDER BY r.ordinal""",
                    (group["source_id"], key),
                ).fetchall()
                pests: dict[str, dict] = {}
                for body, _ in records:
                    record = json.loads(body)
                    target = {k: record[k] for k in ["PRAGA_NOME_CIENTIFICO", "PRAGA_NOME_COMUM"] if k in record}
                    pests[canonical(target)] = target
                registration, crop = json.loads(key)
                if registration not in registration_crops:
                    registration_rows = connection.execute(
                        """SELECT DISTINCT json_extract(r.body,'$.CULTURA'),r.chunk_id FROM entities e JOIN records r
                        ON r.source_id=e.source_id AND r.ordinal=e.ordinal
                        WHERE e.source_id=? AND e.kind='registration' AND e.entity_key=?
                        ORDER BY json_extract(r.body,'$.CULTURA'),r.chunk_id""",
                        (group["source_id"], canonical([registration])),
                    ).fetchall()
                    registration_crops[registration] = list(dict.fromkeys(row[0] for row in registration_rows))
                    registration_chunks[registration] = sorted({row[1] for row in registration_rows})
                complete.append(
                    {
                        "registration": registration,
                        "registration_crops": registration_crops[registration],
                        "registration_contributing_chunks": registration_chunks[registration],
                        "crop": crop,
                        "targets": list(pests.values()),
                        "source_records": len(records),
                        "contributing_chunks": sorted({chunk for _, chunk in records}),
                    }
                )
            return complete
        finally:
            connection.close()

    def add_normative_context(self, result: dict, source_id: str, spans: list[tuple[str, str, str]]) -> None:
        """Attach manually correlated statutory passages from verified archived text."""
        found = False
        for row in self.sources.get(source_id, []):
            text = self.text(row["chunk_id"])
            for start, end, locator in spans:
                if start in text and end in text[text.index(start) :]:
                    excerpt = text[text.index(start) : text.index(end, text.index(start))].strip()
                    result["chunks"].append(
                        {
                            "chunk_id": row["chunk_id"],
                            "role": "companion",
                            "source_file": row["source_file"],
                            "text": excerpt,
                            "source_locator": locator,
                        }
                    )
                    found = True
        if found:
            relationships = {
                "4693c713c6a63ab02489": {
                    "statement": "Área rural consolidada descreve ocupação antrópica anterior a 22/07/2008. Essa categoria e uma obrigação de regularização de Reserva Legal podem se referir à mesma área. A ocupação anterior à data de corte, por si só, não estabelece regularidade ambiental. As alternativas e condições de regularização dependem dos dispositivos aplicáveis.",
                    "source_locators": [
                        "Lei 12.651/2012, Art. 3 III–IV",
                        "Seção Das Áreas Consolidadas em Áreas de Reserva Legal, Art. 66 caput/I–III",
                    ],
                },
                "da473ed2198037db2077": {
                    "statement": "A Lei 14.785/2023 distingue classificação toxicológica/ambiental, instruções de utilização e precauções. A classificação, isoladamente, não especifica os EPIs ou as restrições de aplicação do produto, nem elimina a obrigação do empregador de fornecer equipamentos adequados à proteção da saúde.",
                    "source_locators": ["Art. 43 I h, II, III b e IV", "Art. 50 VI"],
                },
            }
            if source_id in relationships:
                result.setdefault("verified_source_relationships", []).append(
                    {"source_id": source_id, "method": "manual_source_correlation", **relationships[source_id]}
                )
            result.setdefault("related_document_sources", []).append(
                {
                    key: self.catalog[source_id][key]
                    for key in ("source_id", "file_name", "document_title", "source_url")
                }
            )

    def primary_source(self, group: dict) -> dict:
        """A logical family ID need not be a file contributing to this cohort."""
        ids = sorted(
            {sid for key in group["chunk_ids"] for sid in self.rows[key].get("source_ids", [group["source_id"]])}
        )
        if not ids:
            raise ValueError("Chunk group has no contributing source identity")
        return self.catalog[group["source_id"] if group["source_id"] in ids else ids[0]]

    def evidence(self, group: dict) -> dict:
        result = super().evidence(group)
        metadata = self.primary_source(group)
        result["source"] = {k: metadata[k] for k in ["file_name", "document_title", "source_url", "collected_at"]}
        ids = sorted(
            {sid for key in group["chunk_ids"] for sid in self.rows[key].get("source_ids", [group["source_id"]])}
        )
        result["sources"] = [self.catalog[sid] for sid in ids]
        primary_text = "\n".join(chunk["text"] for chunk in result["chunks"])
        if (
            group["content_type"] == "structured"
            and "sicar" in metadata["document_title"].casefold()
            and "a consolidada" in primary_text.casefold().replace("_", " ")
            and ("rlrecompor" in primary_text or "Reserva Legal a recompor" in primary_text)
        ):
            self.add_normative_context(
                result,
                "4693c713c6a63ab02489",
                [
                    ("III - Reserva Legal:", "V - pequena propriedade", "Art. 3 III–IV"),
                    ("Das Áreas Consolidadas em Áreas de Reserva Legal", "§ 1º", "Art. 66 caput/I–III"),
                ],
            )
        if group["content_type"] == "structured" and "agrofit" in metadata["document_title"].casefold():
            self.add_normative_context(
                result,
                "da473ed2198037db2077",
                [
                    ("Art. 43.", "§ 3º", "Art. 43 caput/I–IV, §§ 1–2"),
                    ("Art. 50.", "Art. 51.", "Art. 50 I–VI"),
                ],
            )
        for chunk in result["chunks"]:
            row = self.rows[chunk["chunk_id"]]
            if row.get("source_ids") and row["source_id"] not in row["source_ids"]:
                chunk["source_file"] = self.primary_source(
                    {"source_id": row["source_id"], "chunk_ids": [chunk["chunk_id"]]}
                )["source_path"]
            if row.get("logical_coverage"):
                chunk["logical_coverage"] = row["logical_coverage"]
                chunk["source_ids"] = row["source_ids"]
        if group["content_type"] == "structured" and self.manifest.get("structured_layout") == "logical_records_v1":
            result["complete_lookup_scopes"] = [
                {
                    "chunk_id": key,
                    "family": self.rows[key]["logical_family"],
                    "cohort": self.rows[key]["cohort"],
                    **scope,
                    "coverage_basis": "All matching records within the selected archived source family, not the live database",
                }
                for key in group["chunk_ids"]
                for scope in self.rows[key]["logical_coverage"]
                if scope["complete"]
            ]
        # These are data-completeness facts, not unseen source quotations or legal permissions.
        complete = self.complete_agrofit_targets(group)
        if complete:
            lines = [
                "\n## Alvos por registro e cultura — consulta ao arquivo completo selecionado",
                "As listas abaixo reúnem todas as linhas correspondentes no arquivo arquivado, por número de registro e cultura.",
            ]
            listed_registrations: set[str] = set()
            for entry in complete:
                if entry["registration"] not in listed_registrations:
                    crops = "; ".join(
                        str(v) if v not in (None, "") else "(campo vazio na fonte)" for v in entry["registration_crops"]
                    )
                    lines.append(
                        f"\nRegistro {entry['registration']} — todas as culturas presentes no arquivo: {crops}"
                    )
                    listed_registrations.add(entry["registration"])
                lines.append(
                    f"\n### Registro {entry['registration']} — Cultura: {entry['crop'] or 'campo vazio na fonte'}"
                )
                lines.append("| Nome científico | Nome comum |\n| --- | --- |")
                for pest in entry["targets"]:
                    values = [
                        str(pest.get(k, "∅")).replace("|", "&#124;").replace("\n", "<br>")
                        for k in ["PRAGA_NOME_CIENTIFICO", "PRAGA_NOME_COMUM"]
                    ]
                    lines.append("| " + " | ".join(values) + " |")
            result["chunks"][0]["text"] += "\n" + "\n".join(lines)
            result["complete_lookup_scopes"] = [
                {
                    k: v
                    for k, v in r.items()
                    if k not in {"targets", "contributing_chunks", "registration_contributing_chunks"}
                }
                for r in complete
            ]
            result["lookup_provenance"] = [
                {
                    "registration": r["registration"],
                    "crop": r["crop"],
                    "target_source_chunks": r["contributing_chunks"],
                    "crop_list_source_chunks": r["registration_contributing_chunks"],
                }
                for r in complete
            ]
        return result

    def export_metadata(self, sample: dict) -> dict:
        metadata = self.primary_source(sample)
        # Do not mislabel a whole input chunk as a supporting quotation. Only exact
        # anchors that can be verified against supplied evidence qualify as quotes.
        evidence = self.evidence(
            {"source_id": sample["source_id"], "content_type": sample["content_type"], "chunk_ids": sample["chunk_ids"]}
        )
        texts = {c["chunk_id"]: c["text"] for c in evidence["chunks"]}
        anchors = sample.get("topic", {}).get("evidence_anchors", [])
        quotes = []
        for anchor in anchors:
            if not isinstance(anchor, dict):
                continue
            quote = anchor.get("quote")
            for quote in (
                verified_fragments(quote, texts.get(anchor.get("chunk_id"), ""))
                if isinstance(quote, str) and quote
                else []
            ):
                evidence_id = anchor["chunk_id"]
                source_ids = {evidence_id}
                representation = "readable_view"
                if quote not in self.text(evidence_id):
                    source_ids = {
                        key
                        for ref in evidence.get("lookup_provenance", [])
                        for key in ref["target_source_chunks"] + ref["crop_list_source_chunks"]
                    }
                    matches = [key for key in sorted(source_ids) if quote in self.text(key)]
                    if matches:
                        source_ids = set(matches)
                    else:
                        representation = "complete_lookup_rendering"
                quotes.append(
                    {
                        "chunk_id": sorted(source_ids)[0] if source_ids else evidence_id,
                        "evidence_chunk_id": evidence_id,
                        "source_chunk_ids": sorted(source_ids),
                        "representation": representation,
                        "text": quote,
                    }
                )
        return {
            **sample,
            "fonte": {
                "arquivo": metadata["file_name"],
                "documento": metadata["document_title"],
                "url": metadata["source_url"],
                "source_id": metadata["source_id"],
            },
            "licenca": metadata["license"],
            "citacao": quotes,
            "evidence_quote": quotes,
            "frente": sample["content_type"],
            "subtipo": sample.get("category"),
            "source_metadata": metadata,
            "contributing_sources": [
                self.catalog[sid]
                for sid in sorted(
                    {item["source_id"] for item in evidence["sources"]}
                    | {item["source_id"] for item in evidence.get("related_document_sources", [])}
                )
            ],
        }


def generation_corpus(root: Path) -> PreparedCorpus:
    """The new generation entry point upgrades old inputs once, without modifying them."""
    corpus = PreparedCorpus(root)
    from jobs.agro_synth.preparation.rechunk_manifest import finalize

    if corpus.manifest.get("structured_layout") == "logical_records_v1":
        if corpus.manifest.get("logical_manifest_version") == 1:
            return corpus
        finalize(corpus.root)
        return PreparedCorpus(corpus.root)
    from jobs.agro_synth.preparation.rechunk import rechunk

    output = corpus.root.with_name(corpus.root.name + "_logical")
    rechunk(corpus.root, output)
    finalize(output)
    return PreparedCorpus(output)
