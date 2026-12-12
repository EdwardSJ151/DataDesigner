# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
import tarfile
from pathlib import Path

import pytest

from jobs.agro_synth.download_chunks import install_archive, verify_chunks
from jobs.agro_synth.policy import canonical, read_json, save_json
from jobs.agro_synth.preparation import build
from jobs.agro_synth.preparation.corpus import PreparedCorpus
from jobs.agro_synth.preparation.release import build_release
from jobs.agro_synth.tests.test_preparation import fixture_corpus


def test_prepared_release_is_ready_after_download_and_keeps_typed_records(tmp_path: Path) -> None:
    root, catalogue = fixture_corpus(tmp_path)
    manifest = read_json(root / "manifest.json")
    manifest["source_release"] = "fictional-test"
    save_json(root / "manifest.json", manifest)
    index = [json.loads(line) for line in (root / "index.jsonl").open()]
    for row in index:
        row["token_count"] = 100
    (root / "index.jsonl").write_text("".join(canonical(r) + "\n" for r in index))
    prepared = tmp_path / "prepared"
    build.prepare(root, prepared, catalogue)
    # An internal alias must not become an extra training chunk or unsafe tar link.
    (prepared / "structured/source/shared_1.md").symlink_to("000001.md")
    original = PreparedCorpus(prepared)
    release = build_release(prepared, tmp_path / "release")
    archive = tmp_path / "release/data/chunks_v2.tar.gz"
    with tarfile.open(archive) as stream:
        assert all(m.isfile() for m in stream)
        assert not any("shared_1" in m.name for m in stream)
    installed = install_archive(archive, tmp_path / "installed", release)
    assert verify_chunks(installed, release) == 2
    ready = PreparedCorpus(installed)
    assert ready.catalog == original.catalog
    assert ready.lookup("agrofit", "registration_crop", ["09022", "Soja"]) == original.lookup(
        "agrofit", "registration_crop", ["09022", "Soja"]
    )
    lines = (tmp_path / "release/hf/structured/source/chunks.jsonl").read_text().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["text"] == original.text("c1")
    (installed / "source_catalog.json").write_text("tampered")
    with pytest.raises(ValueError, match="source_catalog.json"):
        verify_chunks(installed, release)
    with pytest.raises(FileExistsError):
        build_release(prepared, tmp_path / "release")
