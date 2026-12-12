# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
import random
import sqlite3
import tarfile
from pathlib import Path

import pytest

from jobs.agro_synth.inputs import Corpus, pack_corpus
from jobs.agro_synth.policy import canonical, read_json, save_json
from jobs.agro_synth.preparation import build, rechunk, rechunk_manifest, verify_rechunk
from jobs.agro_synth.preparation.corpus import generation_corpus
from jobs.agro_synth.tests.test_preparation import fixture_corpus


def test_logical_keys_keep_versions_units_and_crop_relationships() -> None:
    row = {"NR_REGISTRO": "09022", "CULTURA": "Soja", "CLASSE": "Herbicida"}
    first = rechunk.keys(row, {}, "source")
    assert first[2] == canonical("09022") and first[3] == canonical("Soja")
    assert rechunk.keys({**row, "CULTURA": "Trigo"}, {}, "source")[:3] == first[:3]
    series = {
        "table_id": "1001",
        "survey": "PAM",
        "classifications": [{"id": "a"}],
        "period_kind": "annual",
        "geography": {"id": "1", "nivel": {"id": "N1"}},
        "variable": {"id": "109"},
        "unit": "Hectares",
    }
    assert rechunk.keys(series, {}, "archiveA") == rechunk.keys(series, {}, "archiveB")
    assert rechunk.keys({**series, "unit": "Mil Reais"}, {}, "archiveA")[3] != rechunk.keys(series, {}, "archiveA")[3]
    assert (
        rechunk.keys({**series, "geography": {"id": "1", "nivel": {"id": "N3"}}}, {}, "archiveA")[2]
        != rechunk.keys(series, {}, "archiveA")[2]
    )
    with pytest.raises(ValueError, match="Unreviewed"):
        rechunk.keys({"unknown": "value"}, {}, "source")
    assert rechunk.keys({"station_code": "0001", "measurement_header": ["Janeiro", "Déc. 1"]}, {}, "climate")[
        3
    ] == canonical(["01", ["Janeiro", "Déc. 1"]])


def item(n: int, atom: str = "a") -> dict:
    return {
        "record": {"id": str(n), "value": ("agronomic observation " + str(n) + " ") * 15},
        "context": {"unit": "kg"},
        "atom": atom,
        "branch": atom,
    }


def test_soft_ceiling_preserves_groups_and_records_without_discarding_a_tail() -> None:
    packer = rechunk.Packer("Test", minimum=100, soft=200, hard=350)
    atoms = [[item(n, str(n))] for n in range(11)]
    chunks = packer.pack(atoms)
    assert [i["record"]["id"] for chunk in chunks for i in chunk] == [str(n) for n in range(11)]
    assert all(packer.render(c)[1] <= 350 for c in chunks)
    assert len(chunks) > 1


def test_an_oversized_entity_splits_at_its_source_branch_boundaries() -> None:
    packer = rechunk.Packer("Test", minimum=30, soft=120, hard=180)
    atom = [item(n, "crop" + str(n // 2)) for n in range(6)]
    chunks = packer.pack([atom])
    assert sum(map(len, chunks)) == 6
    assert all(packer.render(c)[1] <= 180 for c in chunks)


def test_nonuniform_final_records_cannot_escape_the_amortized_budget_check() -> None:
    rng = random.Random(24)
    for _ in range(30):
        atoms = []
        for n in range(rng.randint(3, 20)):
            atom = []
            for j in range(rng.randint(1, 4)):
                atom.append(
                    {
                        "record": {
                            "id": f"{n}-{j}",
                            "value": (f"soil {n} " * rng.randint(1, 25)),
                            "extra": "condition " * rng.randint(0, 15),
                        },
                        "context": {"unit": "kg"},
                        "atom": str(n),
                        "branch": str(j),
                    }
                )
            atoms.append(atom)
        packer = rechunk.Packer("Test", minimum=100, soft=200, hard=350)
        chunks = packer.pack(atoms)
        assert [i["record"] for c in chunks for i in c] == [i["record"] for a in atoms for i in a]
        assert all(packer.render(chunk)[1] <= 350 for chunk in chunks)


def test_sparse_prices_share_market_scope_without_losing_product_or_unit_identity() -> None:
    base = {
        "id_produto": "1",
        "produto": "Milho",
        "uf": "BA",
        "ano": "2025",
        "dsc_nivel_comercializacao": "Produtor",
        "dsc_unidade_comercializacao": "kg",
    }
    other = {**base, "id_produto": "2", "produto": "Soja"}
    first, second = (rechunk.keys(row, {}, "prices") for row in [base, other])
    assert first[:2] == second[:2] and first[2] != second[2]
    assert rechunk.keys({**base, "dsc_unidade_comercializacao": "saca"}, {}, "prices")[1] != first[1]
    row = {**base, "valor_produto_kg": "215000,0"}
    text = rechunk.Packer("Preços").render([{"record": row, "context": {}}])[0]
    assert "Preço informado (valor_produto_kg)" in text and "Preço por kg" not in text


def test_registration_sections_keep_each_products_facts_with_its_own_targets() -> None:
    records = [
        {
            "record": {
                "NR_REGISTRO": registration,
                "MARCA_COMERCIAL": brand,
                "CULTURA": "Soja",
                "PRAGA_NOME_CIENTIFICO": f"Target {n}",
            },
            "context": {},
        }
        for registration, brand in [("0001", "Brand A"), ("0002", "Brand B")]
        for n in range(4)
    ]
    text = rechunk.Packer("Agrofit").render(records)[0]
    assert text.count("Brand A") == text.count("Brand B") == 1
    left, right = text.split("## Registro 0002")
    assert "Brand A" in left and "Brand B" not in left
    assert "Brand B" in right and "Brand A" not in right
    assert all(f"Target {n}" in left and f"Target {n}" in right for n in range(4))


def test_split_logical_entities_share_history_and_archive_aliases_can_be_selected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    from jobs.agro_synth import __main__ as cli
    from jobs.agro_synth.tests.test_job import make_corpus

    corpus = make_corpus(tmp_path / "seed", {"structured": 2})
    manifest = read_json(corpus.root / "manifest.json")
    manifest.update(structured_group_mode="single", structured_layout="logical_records_v1")
    save_json(corpus.root / "manifest.json", manifest)
    rows = list(map(json.loads, (corpus.root / "index.jsonl").open()))
    for row in rows:
        row.update(
            logical_family="registrations",
            cohort="class",
            source_ids=[row["source_id"], "archive_part_b"],
            logical_coverage=[{"key": "001", "complete": False}],
        )
    (corpus.root / "index.jsonl").write_text("".join(canonical(r) + "\n" for r in rows))
    loaded = Corpus(corpus.root)
    assert len(loaded.groups()) == 2
    assert all(len(group["history_chunk_ids"]) == 2 for group in loaded.groups())
    monkeypatch.setattr(cli, "Corpus", Corpus)
    monkeypatch.setattr(
        "sys.argv", ["job", "budget", "--chunks-root", str(corpus.root), "--source-id", "archive_part_b"]
    )
    cli.main()
    report = json.loads(capsys.readouterr().out)
    assert report["totals"]["inputs"] == 2 and report["structured_tail_chunks"] == 0


def prepared_fixture(tmp_path: Path) -> Path:
    raw, catalog = fixture_corpus(tmp_path)
    data = read_json(catalog)
    data["sources"][0]["category"] = "structured"
    save_json(catalog, data)
    for kind in ["prose", "mixed"]:
        (raw / kind).mkdir()
    manifest = read_json(raw / "manifest.json")
    manifest["sources"][0]["category"] = "structured"
    manifest["privacy"] = {"version": 1}
    save_json(raw / "manifest.json", manifest)
    result = tmp_path / "prepared"
    build.prepare(raw, result, catalog)
    for kind in ["prose", "mixed"]:
        (result / kind).mkdir()
    return result


def test_rechunk_is_lossless_and_stores_readable_md_with_lossless_json_records(tmp_path: Path) -> None:
    source = prepared_fixture(tmp_path)
    before = (source / "index.jsonl").read_bytes()
    output = tmp_path / "grouped"
    report = rechunk.rechunk(source, output)
    assert report["records"] == 2 and report["structured_chunks"] == 1
    assert report["record_values_changed"] == report["records_missing"] == 0
    assert (source / "index.jsonl").read_bytes() == before
    assert rechunk.rechunk(source, output) == report
    row = json.loads((output / "index.jsonl").read_text().strip())
    text = (output / row["file"]).read_text()
    assert "Digitaria horizontalis" in text and "Bidens pilosa" in text
    assert "1.234,56789" in text
    records = json.loads((output / row["records_file"]).read_text().strip())["record_values"]
    assert [r["ordinal"] for r in records] == [10, 20]
    assert records[0]["values"]["NR_REGISTRO"] == "09022"
    assert records[0]["values"]["value"] == "1234.56789"
    with sqlite3.connect(output / "lookup.sqlite") as db:
        assert db.execute("SELECT COUNT(*) FROM records WHERE chunk_id=?", (row["chunk_id"],)).fetchone()[0] == 2
        assert db.execute("SELECT COUNT(*) FROM definition_uses").fetchone()[0] == 1
    assert row["logical_coverage"][0]["complete"] is True
    rechunk_manifest.finalize(output)
    checked = verify_rechunk.verify(source, output)
    assert checked["records_compared"] == 2
    assert checked["typed_records_and_contexts_identical"] is True


def test_generation_loader_uses_logical_singles_and_unchanged_complete_records(tmp_path: Path) -> None:
    source = prepared_fixture(tmp_path)
    corpus = generation_corpus(source)
    assert corpus.root != source
    groups = corpus.groups()
    assert len(groups) == 1 and groups[0]["mode"] == "single"
    evidence = corpus.evidence(groups[0])
    assert evidence["chunks"][0]["logical_coverage"][0]["complete"]
    assert len(evidence["sources"]) == 1
    assert evidence["complete_lookup_scopes"][0]["records_in_group"] == 2
    assert "Alvos por registro" not in evidence["chunks"][0]["text"]
    assert generation_corpus(corpus.root).fingerprint == corpus.fingerprint
    archive = tmp_path / "chunks.tar.gz"
    pack_corpus(corpus, archive)
    with tarfile.open(archive) as packed:
        packed.extractall(tmp_path / "download", filter="data")
    restored = generation_corpus(tmp_path / "download/chunks_v2")
    assert restored.fingerprint == corpus.fingerprint
    assert restored.evidence(restored.groups()[0]) == evidence
