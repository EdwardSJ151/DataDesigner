# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
from pathlib import Path

import pytest

from jobs.agro_synth.sauron.model_view import flatten_snapshot, prepare_model, weight_paths
from jobs.agro_synth.sauron.supervise import MODEL, REVISION, server_command


def snapshot(tmp_path: Path) -> Path:
    root = tmp_path / "snapshot"
    (root / "tensors").mkdir(parents=True)
    for n in (1, 2):
        (root / f"tensors/shard-{n}.safetensors").write_bytes(b"unchanged-test-weight")
    (root / "config.json").write_text('{"model_type":"test"}')
    (root / "tokenizer_config.json").write_text('{}')
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 42}, "weight_map": {"a": "tensors/shard-1.safetensors", "b": "tensors/shard-2.safetensors"}})
    )
    return root


def test_nested_layout_becomes_discoverable_without_changing_weights(tmp_path: Path) -> None:
    source = snapshot(tmp_path)
    original = (source / "model.safetensors.index.json").read_bytes()
    assert list(source.glob("*.safetensors")) == []
    view = flatten_snapshot(source, tmp_path / "view", MODEL, REVISION)
    index = json.loads((view / "model.safetensors.index.json").read_text())
    assert set(index["weight_map"].values()) == {p.name for p in view.glob("*.safetensors")}
    assert index["metadata"] == {"total_size": 42}
    for name in index["weight_map"].values():
        assert (view / name).is_symlink()
        assert (view / name).resolve() == (source / "tensors" / name).resolve()
        assert (view / name).read_bytes() == b"unchanged-test-weight"
    assert (source / "model.safetensors.index.json").read_bytes() == original
    before = (view / "model.safetensors.index.json").stat().st_mtime_ns
    assert flatten_snapshot(source, view, MODEL, REVISION) == view
    assert (view / "model.safetensors.index.json").stat().st_mtime_ns == before
    command = server_command("vllm", view)
    assert command[2] == str(view)
    assert command[command.index("--tokenizer") + 1] == MODEL
    assert command[command.index("--tokenizer-revision") + 1] == REVISION
    assert command[command.index("--load-format") + 1] == "safetensors"
    (view / "model.safetensors.index.json").write_text('{}')
    with pytest.raises(ValueError, match="index changed"):
        flatten_snapshot(source, view, MODEL, REVISION)


@pytest.mark.parametrize("paths", [["../x.safetensors"], ["/x.safetensors"], ["a\\x.safetensors"], ["a/x.safetensors", "b/x.safetensors"], []])
def test_invalid_or_colliding_shard_paths_rejected(paths: list[str]) -> None:
    with pytest.raises(ValueError):
        weight_paths({"weight_map": {str(n): value for n, value in enumerate(paths)}})


def test_missing_cached_shard_does_not_create_a_view(tmp_path: Path) -> None:
    source = snapshot(tmp_path)
    (source / "tensors/shard-2.safetensors").unlink()
    with pytest.raises(ValueError, match="Missing cached"):
        flatten_snapshot(source, tmp_path / "view", MODEL, REVISION)
    assert not (tmp_path / "view").exists()


def test_model_preparation_requests_pinned_shards_and_metadata_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import huggingface_hub

    source = snapshot(tmp_path)

    def fetch_index(model: str, filename: str, *, revision: str) -> str:
        assert (model, filename, revision) == (MODEL, "model.safetensors.index.json", REVISION)
        return str(source / filename)

    def fetch_snapshot(model: str, *, revision: str, allow_patterns: list[str], max_workers: int) -> str:
        assert (model, revision, max_workers) == (MODEL, REVISION, 4)
        assert "tensors/shard-1.safetensors" in allow_patterns
        assert "tensors/shard-2.safetensors" in allow_patterns
        assert "*.json" in allow_patterns and "*.jinja" in allow_patterns
        return str(source)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fetch_index)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", fetch_snapshot)
    assert prepare_model(MODEL, REVISION, tmp_path / "view") == (tmp_path / "view").resolve()
