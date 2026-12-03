# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path
from typing import Any

import pytest

from jobs.agro_synth.download_chunks import RELEASE_PREFIX, download, install_archive, sha256, verify_chunks
from jobs.agro_synth.inputs import pack_corpus
from jobs.agro_synth.tests.test_job import make_corpus


def release_for(seed: Path, archive: Path, chunks: int) -> dict:
    return {
        "archive": {
            "path": f"{RELEASE_PREFIX}/data/chunks_v2.tar.gz",
            "bytes": archive.stat().st_size,
            "sha256": sha256(archive),
        },
        "files": {name: sha256(seed / name) for name in ("manifest.json", "index.jsonl")},
        "eligible_chunks": chunks,
    }


def test_verified_install_and_existing_release_reuse(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import huggingface_hub

    corpus = make_corpus(tmp_path / "seed", {"prose": 3})
    archive = tmp_path / "chunks.tar.gz"
    pack_corpus(corpus, archive)
    release = release_for(corpus.root, archive, 3)
    manifest = tmp_path / "release.json"
    manifest.write_text(json.dumps(release))
    requests: list[str] = []

    def fetch(filename: str, **kwargs: Any) -> str:
        assert kwargs["revision"] == "pinned-test-revision"
        requests.append(filename)
        return str(manifest if filename.endswith("release.json") else archive)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fetch)
    root = download("fictional/chunks", "pinned-test-revision", tmp_path / "inputs")
    assert verify_chunks(root, release) == 3
    assert download("fictional/chunks", "pinned-test-revision", tmp_path / "inputs") == root
    assert requests == [
        f"{RELEASE_PREFIX}/release.json",
        f"{RELEASE_PREFIX}/data/chunks_v2.tar.gz",
        f"{RELEASE_PREFIX}/release.json",
    ]
    chunk = next(root.rglob("*.md"))
    chunk.write_text("changed")
    with pytest.raises(ValueError, match="checksum mismatch"):
        download("fictional/chunks", "pinned-test-revision", tmp_path / "inputs", verify=True)


def test_bad_checksum_never_installs_and_existing_directory_is_not_overwritten(tmp_path: Path) -> None:
    corpus = make_corpus(tmp_path / "seed", {"mixed": 1})
    archive = tmp_path / "chunks.tar.gz"
    pack_corpus(corpus, archive)
    release = release_for(corpus.root, archive, 1)
    bad = {**release, "archive": {**release["archive"], "sha256": "0" * 64}}
    with pytest.raises(ValueError, match="checksum"):
        install_archive(archive, tmp_path / "output", bad)
    assert not (tmp_path / "output/chunks_v2").exists()
    (tmp_path / "output/chunks_v2").mkdir(parents=True)
    marker = tmp_path / "output/chunks_v2/existing.txt"
    marker.write_text("preserve me")
    with pytest.raises(FileExistsError):
        install_archive(archive, tmp_path / "output", release)
    assert marker.read_text() == "preserve me"


@pytest.mark.parametrize("member_name,symlink", [("../escape", False), ("/absolute", False), ("chunks_v2/link", True)])
def test_unsafe_archive_members_are_rejected(tmp_path: Path, member_name: str, symlink: bool) -> None:
    archive = tmp_path / "unsafe.tar.gz"
    with tarfile.open(archive, "w:gz") as stream:
        member = tarfile.TarInfo(member_name)
        if symlink:
            member.type = tarfile.SYMTYPE
            member.linkname = "../../escape"
            stream.addfile(member)
        else:
            member.size = 4
            stream.addfile(member, io.BytesIO(b"data"))
    release = {"archive": {"bytes": archive.stat().st_size, "sha256": sha256(archive)}}
    with pytest.raises(ValueError, match="Unsafe"):
        install_archive(archive, tmp_path / "output", release)
    assert not (tmp_path / "escape").exists()
    assert not (tmp_path / "output/chunks_v2").exists()
