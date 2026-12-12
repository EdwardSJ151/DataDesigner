# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from jobs.agro_synth.policy import canonical, read_json, save_json
from jobs.agro_synth.preparation import build, tables
from jobs.agro_synth.preparation.corpus import PreparedCorpus


def fixture_corpus(tmp_path: Path, crops: list[str] | None = None) -> tuple[Path, Path]:
    root = tmp_path / "original"
    root.mkdir()
    metadata = {
        "source_id": "agrofit",
        "source_path": "agrofit/input.csv",
        "source_sha256": "source-hash",
        "file_name": "input.csv",
        "document_title": "Registro de produtos formulados — Agrofit",
        "source_url": "https://source.test/export",
        "collected_at": "2026-11-30",
        "license": {"id": None, "status": "not_specified_in_archive"},
        "project_source_restriction": {"excluded_origin": False},
    }
    records = []
    index = []
    for n, pest in enumerate(["Digitaria horizontalis", "Bidens pilosa"], 1):
        text = (
            "# input.csv\n\n## Contexto compartilhado\n"
            + canonical({"fields": {"CULTURA": {"description": "Cultura cadastrada"}}})
            + "\n\n## Campos constantes\n"
            + canonical({"NR_REGISTRO": "09022", "CULTURA": (crops or ["Soja", "Soja"])[n - 1]})
            + "\n\n## Observações\n| PRAGA_NOME_CIENTIFICO | value |\n| --- | --- |\n| "
            + json.dumps(pest)
            + ' | "1234.56789" |'
        )
        row = {
            "chunk_id": f"c{n}",
            "source_id": "agrofit",
            "source": "agrofit/input.csv",
            "source_file": "table.json",
            "sequence": n,
            "category": "structured",
            "file": f"structured/source/{n:06}.md",
            "records_file": "structured/source/chunks.jsonl",
            "text_sha256": build.sha(text),
            "records": 1,
            "payload_sha256": "original-order-hash",
            "context_sha256": "original-order-context",
        }
        path = root / row["file"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + "\n")
        records.append({**row, "text": text, "source_record_ordinals": [n * 10]})
        index.append(row)
    (root / "structured/source/chunks.jsonl").write_text("".join(canonical(r) + "\n" for r in records))
    save_json(
        root / "manifest.json",
        {
            "sources": [
                {
                    "source_id": "agrofit",
                    "source": "agrofit/input.csv",
                    "source_sha256": "source-hash",
                    "chunks": 2,
                    "record_counts": {"included_records": 2},
                }
            ]
        },
    )
    (root / "index.jsonl").write_text("".join(canonical(r) + "\n" for r in index))
    catalog = tmp_path / "catalog.json"
    save_json(catalog, {"sources": [metadata]})
    return root, catalog


def test_prepare_keeps_originals_and_indexes_all_split_entity_rows(tmp_path: Path) -> None:
    root, catalog = fixture_corpus(tmp_path)
    before = (root / "index.jsonl").read_bytes()
    output = tmp_path / "prepared"
    report = build.prepare(root, output, catalog)
    assert report["counts"]["structured_records"] == 2
    assert build.prepare(root, output, catalog) == report
    assert (root / "index.jsonl").read_bytes() == before
    corpus = PreparedCorpus(output)
    lookup = corpus.lookup("agrofit", "registration_crop", ["09022", "Soja"])
    assert [r["ordinal"] for r in lookup["records"]] == [10, 20]
    assert corpus.lookup("agrofit", "registration_crop", ["9022", "Soja"])["matched_records"] == 0
    assert corpus.lookup("agrofit", "registration_crop", ["09022", "soja"])["matched_records"] == 0
    group = {"source_id": "agrofit", "content_type": "structured", "chunk_ids": ["c2"]}
    evidence = corpus.evidence(group)
    assert "Digitaria horizontalis" in evidence["chunks"][0]["text"]
    assert "1.234,56789" in evidence["chunks"][0]["text"]
    assert '"CULTURA"' not in evidence["chunks"][0]["text"]
    sample = {
        **group,
        "topic": {
            "evidence_anchors": [{"chunk_id": "c2", "quote": "Bidens pilosa"}, {"chunk_id": "c2", "quote": "unseen"}]
        },
    }
    exported = corpus.export_metadata(sample)
    assert exported["fonte"]["arquivo"] == "input.csv"
    assert exported["fonte"]["documento"].startswith("Registro de produtos")
    assert len(exported["citacao"]) == 1
    assert exported["licenca"]["id"] is None
    assert all(r["source_metadata"]["file_name"] == "input.csv" for r in corpus.rows.values())
    with sqlite3.connect(output / "lookup.sqlite") as db:
        assert db.execute("SELECT COUNT(*) FROM definitions").fetchone()[0] == 1
        assert db.execute("SELECT COUNT(*) FROM definition_uses").fetchone()[0] == 2
    save_json(catalog, {"sources": []})
    with pytest.raises(ValueError, match="left unchanged"):
        build.prepare(root, output, catalog)


def test_portable_download_without_jsonl_recovers_original_row_ordinals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, catalog = fixture_corpus(tmp_path)
    (root / "structured/source/chunks.jsonl").unlink()
    spans = tmp_path / "spans.json"
    save_json(spans, {"c1": [[10, 10]], "c2": [[20, 20]]})
    monkeypatch.setattr(build, "SPANS", spans)
    output = tmp_path / "prepared"
    build.prepare(root, output, catalog)
    lookup = PreparedCorpus(output).lookup("agrofit", "registration", ["09022"])
    assert [r["ordinal"] for r in lookup["records"]] == [10, 20]


def test_regrouped_cohort_attributes_actual_file_instead_of_family_representative(tmp_path: Path) -> None:
    from copy import deepcopy

    from jobs.agro_synth.delivery_audit import validate_row

    root, catalog = fixture_corpus(tmp_path)
    output = tmp_path / "prepared"
    build.prepare(root, output, catalog)
    corpus = PreparedCorpus(output)
    actual = deepcopy(corpus.catalog["agrofit"])
    actual.update(source_id="actual-file", file_name="actual.csv", source_path="agrofit/actual.csv", document_title="Actual cohort document")
    actual["license"] = {"id": "CC-BY-4.0", "status": "document_statement"}
    corpus.catalog["actual-file"] = actual
    corpus.manifest["structured_layout"] = "logical_records_v1"
    corpus.rows["c2"].update(source_ids=["actual-file"], logical_coverage=[])
    sample = {
        "source_id": "agrofit", "content_type": "structured", "chunk_ids": ["c2"], "category": "normal_qa",
        "topic": {"evidence_anchors": [{"chunk_id": "c2", "quote": "Bidens pilosa"}]},
        "messages": [{"role": "user", "content": "Which pest?"}, {"role": "assistant", "content": "Bidens pilosa."}],
        "com_contexto": False, "context_message_indices": [], "judge": {"score": None, "reason": None},
    }
    evidence = corpus.evidence(sample)
    exported = corpus.export_metadata(sample)
    assert evidence["source"]["file_name"] == "actual.csv"
    assert evidence["chunks"][0]["source_file"] == "agrofit/actual.csv"
    assert exported["source_id"] == "agrofit"  # Stable logical grouping/checkpoint identity.
    assert exported["fonte"]["source_id"] == "actual-file"
    assert exported["fonte"]["documento"] == "Actual cohort document"
    assert exported["licenca"] == actual["license"]
    assert exported["contributing_sources"] == [actual]
    validate_row(exported, corpus.catalog)


def test_checksum_and_source_identity_fail_closed_without_overwriting(tmp_path: Path) -> None:
    root, catalog = fixture_corpus(tmp_path)
    (root / "structured/source/000001.md").write_text("corrupt")
    with pytest.raises(ValueError, match="checksum mismatch"):
        build.prepare(root, tmp_path / "prepared", catalog)
    with pytest.raises(ValueError, match="incomplete build"):
        build.prepare(root, tmp_path / "prepared", catalog)
    assert not (tmp_path / "prepared").exists()
    assert (tmp_path / "prepared.building").exists()


@pytest.mark.parametrize(
    "value,expected",
    [
        ("1234.567890", "1.234,567890"),
        ("-0.00000001", "-0,00000001"),
        ("1.7898342012934165E-05", "0,000017898342012934165"),
        ("1000", "1.000"),
    ],
)
def test_brazilian_numbers_preserve_every_digit(value: str, expected: str) -> None:
    assert tables.format_number(value) == expected


@pytest.mark.parametrize(
    "key,value",
    [
        ("NR_REGISTRO", "09022"),
        ("CD_GEOCMU", "4101150"),
        ("ID_PROPOSTA", "1984636"),
        ("ano", "2026"),
        ("station_code", "82989"),
        ("code", "09022"),
    ],
)
def test_identifiers_are_never_quantities(key: str, value: str) -> None:
    assert tables.cell_text(value, key) == value


def test_final_rounding_only_dates_and_dimension_labels() -> None:
    assert tables.format_number("1.005", 2) == "1,01"
    assert tables.cell_text("45632", "DT_APOLICE", dates1904=False) == "2024-12-06"
    assert tables.cell_text("45632", "DT_APOLICE") == "45632"  # Unknown epoch cannot become a guessed date.
    assert "categoria" in tables.cell_text({"id": "81", "nome": "Produto", "categoria": {"31693": "Total"}})
    assert tables.cell_text(None) == "null"
    assert tables.cell_text("0") == "0"
    with pytest.raises(ValueError):
        tables.format_number("NaN")


def test_full_manual_catalog_has_evidence_for_every_source() -> None:
    catalog = read_json(build.CATALOG)["sources"]
    assert len(catalog) == 175
    assert len({r["source_id"] for r in catalog}) == 175
    for source in catalog:
        assert source["file_name"] and source["document_title"] and source["source_url"]
        assert source["title_review"]["method"] == "manual_source_correlation"
        assert source["title_review"]["evidence_quote"]
        assert source["license"]["evidence_file"]
        if source["license"]["status"] == "not_specified_in_archive":
            assert source["license"]["id"] is None


def test_reviewed_licences_update_existing_chunks_without_modifying_archive(tmp_path: Path, monkeypatch: Any) -> None:
    from jobs.agro_synth.preparation import corpus as corpus_module

    root, catalog = fixture_corpus(tmp_path)
    output = tmp_path / "prepared"
    build.prepare(root, output, catalog)
    original = PreparedCorpus(output)
    archived = (output / "source_catalog.json").read_bytes()
    data = read_json(catalog)
    licence = {"id": None, "label": "No licence found", "status": "no_license_found"}
    data["sources"][0]["license"] = licence
    save_json(catalog, data)
    monkeypatch.setattr(corpus_module, "CATALOG", catalog)
    updated = PreparedCorpus(output)
    assert updated.fingerprint != original.fingerprint
    assert (output / "source_catalog.json").read_bytes() == archived
    assert updated.catalog["agrofit"]["license"] == licence
    assert all(row["source_metadata"]["license"] == licence for row in updated.rows.values())
    group = {"source_id": "agrofit", "content_type": "structured", "chunk_ids": ["c2"]}
    assert updated.export_metadata(group)["licenca"] == licence
    assert updated.evidence(group)["sources"][0]["license"] == licence
    assert updated.text("c2") == original.text("c2")
    data["sources"][0]["source_sha256"] = "different-file"
    save_json(catalog, data)
    with pytest.raises(ValueError, match="source identity differs"):
        PreparedCorpus(output)


def test_researched_licence_decisions_cover_every_previously_unresolved_source() -> None:
    review = read_json(build.CATALOG.parent.parent / "validation/license_source_review.json")
    catalog = {s["source_id"]: s for s in read_json(build.CATALOG)["sources"]}
    assert len(review["sources"]) == 62
    assert review["outcomes"] == {"verified_reuse_policy": 24, "verified_source_terms": 3, "no_license_found": 35}
    for sid, decision in review["sources"].items():
        licence = catalog[sid]["license"]
        assert licence == decision["resolved_license"]
        assert decision["checks"] and decision["decision"]
        assert licence["label"] and licence["url"] and licence["evidence_quote"]
        if decision["outcome"] == "no_license_found":
            assert licence["id"] is None and licence["label"] == "No licence found for the XLSX dataset"
        assert licence["status"] not in {"not_specified_in_archive", "conflicting_source_terms"}


def test_nested_station_codes_and_classification_labels_survive_readable_rendering() -> None:
    assert tables.cell_text({"headers": ["Código"], "source_value": "82989"}) == "Código: 82989"
    assert (
        tables.cell_text({"headers": ["Inicio Operação"], "source_value": "7214", "storage": "Excel date serial"})
        == "Inicio Operação: 7214 (armazenamento: Excel date serial)"
    )
    assert (
        tables.cell_text({"headers": ["Fim Operação"], "source_value": None, "storage": "Excel date serial"})
        == "Fim Operação: null (armazenamento: Excel date serial)"
    )
    assert "31693" in tables.cell_text({"id": "81", "nome": "Produto", "categoria": {"31693": "Amendoim"}})
    assert "Amendoim" in tables.cell_text({"id": "81", "nome": "Produto", "categoria": {"31693": "Amendoim"}})


def test_typed_cells_missing_markers_row_context_and_duplicate_multiplicity() -> None:
    text = """# Original
## Contexto compartilhado
{"fields":{"value":{"unit":"ha"}},"table":{"version":"v1"}}
## Campos constantes
{"code":"09022"}
## Contextos das linhas
C1: {"geography":{"name":"A"}}
C2: {"geography":{"name":"B"}}
## Observações
| contexto | value | note |
| --- | --- | --- |
| C1 | null | "" |
| C2 | "0" | ∅ |
| C1 | "1.234" | "a\\u007cb" |
"""
    panel = tables.parse_panel(text)
    assert panel["records"] == [
        {"code": "09022", "value": None, "note": ""},
        {"code": "09022", "value": "0"},
        {"code": "09022", "value": "1.234", "note": "a|b"},
    ]
    assert panel["contexts"][1]["geography"]["name"] == "B"
    assert all(c["table"]["version"] == "v1" for c in panel["contexts"])
    repeated = tables.parse_panel(
        '# X\n## Campos constantes\n{"same":1}\n## Observações\n| _observation |\n| --- |\n| 1 |\n| 2 |'
    )
    assert repeated["records"] == [{"same": 1}, {"same": 1}]
    changed = {"contexts": [{"fields": {"value": {"unit": "g/L"}}}, {"fields": {"value": {"unit": "g/kg"}}}]}
    assert len(tables.definitions(changed, "same-source")) == 2


def test_project_exclusion_and_prepared_metadata_tampering(tmp_path: Path) -> None:
    root, catalog = fixture_corpus(tmp_path)
    data = read_json(catalog)
    data["sources"][0]["project_source_restriction"]["excluded_origin"] = True
    save_json(catalog, data)
    output = tmp_path / "prepared"
    build.prepare(root, output, catalog)
    assert PreparedCorpus(output).groups() == []
    data = read_json(output / "source_catalog.json")
    data["sources"][0]["document_title"] = "Unreviewed title"
    save_json(output / "source_catalog.json", data)
    with pytest.raises(ValueError, match="catalogue checksum changed"):
        PreparedCorpus(output)


def test_separate_turn_context_flag_matches_what_is_actually_shown() -> None:
    from jobs.agro_synth.turns import prompts

    for value, visible in [
        ("", False),
        ("  ", False),
        (None, False),
        ("Data: 3 ha", True),
        ({"area": 3}, True),
        ({}, True),
    ]:
        user = {"question": "What does it mean?", "context": value}
        assert bool(prompts.visible_context(user).strip()) is visible
        assert prompts.user_message(user).endswith(user["question"])


def test_complete_registration_crop_list_crosses_chunk_boundary(tmp_path: Path) -> None:
    root, catalog = fixture_corpus(tmp_path, crops=["Soja", "Milho"])
    output = tmp_path / "prepared"
    build.prepare(root, output, catalog)
    corpus = PreparedCorpus(output)
    group = {"source_id": "agrofit", "content_type": "structured", "chunk_ids": ["c1"]}
    entries = corpus.complete_agrofit_targets(group)
    assert entries[0]["registration_crops"] == ["Milho", "Soja"]
    assert "Milho; Soja" in corpus.evidence(group)["chunks"][0]["text"]


def test_lookup_quote_points_back_to_its_contributing_source_chunk(tmp_path: Path) -> None:
    root, catalog = fixture_corpus(tmp_path)
    output = tmp_path / "prepared"
    build.prepare(root, output, catalog)
    corpus = PreparedCorpus(output)
    sample = {
        "source_id": "agrofit",
        "content_type": "structured",
        "chunk_ids": ["c2"],
        "topic": {"evidence_anchors": [{"chunk_id": "c2", "quote": "Digitaria horizontalis"}]},
    }
    quote = corpus.export_metadata(sample)["evidence_quote"][0]
    assert quote["evidence_chunk_id"] == "c2"
    assert quote["chunk_id"] == "c1" and quote["source_chunk_ids"] == ["c1"]


def test_missing_index_is_not_reported_as_proven_absence(tmp_path: Path) -> None:
    root, catalog = fixture_corpus(tmp_path)
    output = tmp_path / "prepared"
    build.prepare(root, output, catalog)
    corpus = PreparedCorpus(output)
    with pytest.raises(ValueError, match="Unsupported lookup"):
        corpus.lookup("agrofit", "unknown", [])
    with pytest.raises(ValueError, match="no index"):
        corpus.lookup("agrofit", "station", ["82989"])


@pytest.mark.parametrize(
    "key,value",
    [
        ("AnoMes", 202611),
        ("Código IBGE", "5007802"),
        ("Data", 1793836800000),
        ("FimDoMes", 1795996800000),
        ("NRRegistro", "09022"),
    ],
)
def test_human_headers_and_camel_case_time_keys_keep_literal_values(key: str, value: Any) -> None:
    assert tables.cell_text(value, key) == str(value)


def test_numeric_roundtrip_preserves_actual_value_at_many_scales() -> None:
    from decimal import Decimal

    for mantissa in ["0", "-0", "123456789.123456789", "-0.044999989999999997", "1.7898342012934165"]:
        for exponent in range(-12, 13):
            original = Decimal(mantissa).scaleb(exponent)
            displayed = tables.format_number(original)
            assert Decimal(displayed.replace(".", "").replace(",", ".")) == original


def test_ibge_keys_use_actual_geography_and_separate_units_levels_and_classes() -> None:
    record = {
        "table_id": "3940",
        "variable": {"id": "215", "name": "Valor da produção"},
        "unit": "Mil Reais",
        "classifications": [{"id": "654", "categoria": {"32875": "Tambacu, tambatinga"}}],
        "geography": {"id": "1", "nivel": {"id": "N1", "nome": "Brasil"}, "nome": "Brasil"},
    }
    keys = build.entity_keys(record)
    assert len(keys) == 1 and keys[0][0] == "ibge_series"
    assert json.loads(keys[0][1])[-1] == record["geography"]
    # Historical currencies, geographic levels and product classes cannot share a series key.
    for replacement in [
        {"unit": "Mil Cruzados"},
        {"geography": {"id": "1", "nivel": {"id": "N3", "nome": "Unidade da Federação"}}},
        {"classifications": [{"id": "654", "categoria": {"32876": "Tilápia"}}]},
    ]:
        assert build.entity_keys({**record, **replacement}) != keys
    legacy = {**record, "locality": record["geography"]}
    del legacy["geography"]
    assert build.entity_keys(legacy) == keys
