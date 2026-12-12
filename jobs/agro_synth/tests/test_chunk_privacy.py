# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
from pathlib import Path

import pytest

from jobs.agro_synth.policy import canonical, read_json, save_json
from jobs.agro_synth.preparation import build, privacy, tables
from jobs.agro_synth.preparation.corpus import PreparedCorpus
from jobs.agro_synth.tests.test_preparation import fixture_corpus


def test_exact_insurance_fields_preserve_measurements_and_relationships() -> None:
    raw = {
        "NM_SEGURADO": "Pessoa de teste",
        "NR_DOCUMENTO_SEGURADO": "***123***",
        "ID_PROPOSTA": "0012",
        "NR_APOLICE": "0013",
        "NR_DECIMAL_LATITUDE": "-12.34567",
        "NR_GRAU_LONG": "47",
        "NR_AREA_TOTAL": "1234.567890",
        "VL_PREMIO_LIQUIDO": "123.456",
        "NM_CULTURA_GLOBAL": "Soja",
        "NM_MUNICIPIO_PROPRIEDADE": "Goiânia",
        "ANO_APOLICE": "2025",
        "NM_RAZAO_SOCIAL": "Seguradora de teste",
        "NR_REGISTRO": "09022",
    }
    first = privacy.redact_record(raw, b"a" * 32)
    second = privacy.redact_record({**raw, "VL_PREMIO_LIQUIDO": "987.654"}, b"a" * 32)
    assert first["NM_SEGURADO"] == second["NM_SEGURADO"] != raw["NM_SEGURADO"]
    assert first["ID_PROPOSTA"] == second["ID_PROPOSTA"] != raw["ID_PROPOSTA"]
    assert first["NR_DOCUMENTO_SEGURADO"] != raw["NR_DOCUMENTO_SEGURADO"]
    assert first["NR_DECIMAL_LATITUDE"] is None and first["NR_GRAU_LONG"] is None
    for key in set(raw) - set(privacy.IDENTITIES) - privacy.COORDINATES:
        assert first[key] == raw[key]
    assert privacy.redact_record(raw, b"b" * 32)["NM_SEGURADO"] != first["NM_SEGURADO"]
    assert privacy.redact_record({"NR_REGISTRO": "09022", "LATITUDE": "-12.34567"}, b"a" * 32) == {
        "NR_REGISTRO": "09022",
        "LATITUDE": "-12.34567",
    }
    assert privacy.redact_record({"NM_SEGURADO": "", "NR_DOCUMENTO_SEGURADO": None}, b"a" * 32) == {
        "NM_SEGURADO": "",
        "NR_DOCUMENTO_SEGURADO": None,
    }


def insurance_fixture(tmp_path: Path) -> tuple[Path, Path]:
    root, catalog = fixture_corpus(tmp_path)
    rows = [json.loads(line) for line in (root / "index.jsonl").open()]
    records = []
    for n, row in enumerate(rows):
        panel = tables.parse_panel((root / row["file"]).read_text())
        panel["records"][0].update(
            NM_SEGURADO="Pessoa de teste",
            NR_DOCUMENTO_SEGURADO="***123***",
            ID_PROPOSTA=str(100 + n),
            NR_DECIMAL_LATITUDE="-12.34567",
        )
        text = tables.render_typed_panel(panel, "Insurance test")
        row["text_sha256"] = build.sha(text)
        row["token_count"] = 100
        (root / row["file"]).write_text(text + "\n")
        records.append({**row, "text": text, "source_record_ordinals": [n * 10 + 10]})
    (root / "index.jsonl").write_text("".join(canonical(r) + "\n" for r in rows))
    (root / "structured/source/chunks.jsonl").write_text("".join(canonical(r) + "\n" for r in records))
    save_json(root / "structured/source/manifest.json", read_json(root / "manifest.json")["sources"][0])
    return root, catalog


@pytest.mark.parametrize("portable", [False, True])
def test_sanitized_markdown_jsonl_and_lookup_contain_only_transformed_records(tmp_path: Path, portable: bool) -> None:
    root, catalog = insurance_fixture(tmp_path)
    if portable:
        (root / "structured/source/chunks.jsonl").unlink()
    original_index = (root / "index.jsonl").read_bytes()
    output = tmp_path / "sanitized"
    result = privacy.sanitize_chunks(root, output)
    assert result["counts"]["records_pseudonymized"] == 2
    assert result["llm_calls"] == 0
    assert privacy.sanitize_chunks(root, output) == result
    assert (root / "index.jsonl").read_bytes() == original_index
    assert (tmp_path / ".agro-privacy-key").stat().st_mode & 0o777 == 0o600
    assert not list(output.rglob(".agro-privacy-key"))
    for file in (output / "structured/source").iterdir():
        assert "Pessoa de teste" not in file.read_text()
        assert "***123***" not in file.read_text()
        assert "-12.34567" not in file.read_text()
    chunks = [json.loads(line) for line in (output / "structured/source/chunks.jsonl").open()]
    decoded = [tables.parse_panel(c["text"])["records"][0] for c in chunks]
    assert decoded[0]["NM_SEGURADO"] == decoded[1]["NM_SEGURADO"]
    assert decoded[0]["ID_PROPOSTA"] != decoded[1]["ID_PROPOSTA"]
    if portable:
        for chunk, ordinal in zip(chunks, [10, 20]):
            chunk["source_record_ordinals"] = [ordinal]
        (output / "structured/source/chunks.jsonl").write_text("".join(canonical(c) + "\n" for c in chunks))
    prepared = tmp_path / "prepared"
    build.prepare(output, prepared, catalog)
    corpus = PreparedCorpus(prepared)
    found = corpus.lookup("agrofit", "proposal", [decoded[0]["ID_PROPOSTA"]])
    assert found["matched_records"] == 1
    assert found["records"][0]["record"] == decoded[0]
    assert "Pessoa de teste" not in corpus.text("c1")


def test_typed_renderer_preserves_missing_fields_contexts_pipes_and_duplicate_rows() -> None:
    panel = {
        "shared": {"unit": "kg"},
        "records": [{"a": "x | y", "v": None}, {"a": "x | y"}, {"a": "x | y"}],
        "contexts": [
            {"unit": "kg", "geography": "A"},
            {"unit": "kg", "geography": "B"},
            {"unit": "kg", "geography": "B"},
        ],
    }
    parsed = tables.parse_panel(tables.render_typed_panel(panel, "Test"))
    assert parsed["records"] == panel["records"] and parsed["contexts"] == panel["contexts"]


def test_generation_entrypoint_automatically_uses_cleaned_chunks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from jobs.agro_synth.preparation import corpus as corpus_module

    root, catalog = insurance_fixture(tmp_path)
    monkeypatch.setattr(corpus_module, "prepare", lambda source, output: build.prepare(source, output, catalog))
    corpus = PreparedCorpus(root)
    assert corpus.root.name == "original_anonymized_prepared"
    assert corpus.preparation["anonymized"] is True
    assert "Pessoa de teste" not in corpus.text("c1")
    assert corpus.manifest["privacy"]["llm_calls"] == 0
    assert "Pessoa de teste" in (root / "structured/source/000001.md").read_text()
