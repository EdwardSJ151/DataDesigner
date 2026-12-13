# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path, PurePosixPath


def weight_paths(index: dict) -> list[str]:
    """Validate index paths before mapping nested shards into a local flat view."""
    values = sorted(set(index["weight_map"].values()))
    names: set[str] = set()
    if not values:
        raise ValueError("Model weight index is empty")
    for value in values:
        path = PurePosixPath(value)
        if path.is_absolute() or ".." in path.parts or "\\" in value or path.suffix != ".safetensors":
            raise ValueError(f"Unsafe model shard path: {value}")
        if path.name in names:
            raise ValueError(f"Model shard basenames collide: {path.name}")
        names.add(path.name)
    return values


def flatten_snapshot(snapshot: Path, output: Path, model: str, revision: str) -> Path:
    """Link unchanged cached weights and rewrite only their index paths."""
    snapshot = snapshot.resolve()
    original = (snapshot / "model.safetensors.index.json").read_bytes()
    index = json.loads(original)
    shards = weight_paths(index)
    for name in shards:
        if not (snapshot / name).is_file():
            raise ValueError(f"Missing cached model shard: {name}")
    localized = {**index, "weight_map": {key: PurePosixPath(value).name for key, value in index["weight_map"].items()}}
    serialized = json.dumps(localized, ensure_ascii=False, separators=(",", ":")) + "\n"
    marker = {
        "version": 1,
        "model": model,
        "revision": revision,
        "source_index_sha256": hashlib.sha256(original).hexdigest(),
        "view_index_sha256": hashlib.sha256(serialized.encode()).hexdigest(),
        "shards": {PurePosixPath(name).name: (snapshot / name).stat().st_size for name in shards},
    }
    assets = {
        path.name: path.resolve()
        for path in snapshot.iterdir()
        if path.is_file()
        and path.name != "model.safetensors.index.json"
        and path.suffix in {".json", ".txt", ".model", ".tiktoken", ".jinja"}
    }
    assets.update({PurePosixPath(name).name: (snapshot / name).resolve() for name in shards})
    if "config.json" not in assets:
        raise ValueError("Cached model config.json is missing")
    if output.exists():
        if json.loads((output / "view.json").read_text()) != marker:
            raise ValueError("Existing model view differs from the pinned snapshot; left unchanged")
        if (output / "model.safetensors.index.json").read_text() != serialized:
            raise ValueError("Existing model view index changed; left unchanged")
        for name, source in assets.items():
            if not (output / name).is_symlink() or (output / name).resolve() != source:
                raise ValueError(f"Existing model view link changed: {name}")
        return output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".model-view-", dir=output.parent) as temporary:
        staging = Path(temporary) / "ready"
        staging.mkdir()
        for name, source in assets.items():
            (staging / name).symlink_to(source)
        (staging / "model.safetensors.index.json").write_text(serialized)
        (staging / "view.json").write_text(json.dumps(marker, indent=2) + "\n")
        staging.rename(output)
    return output.resolve()


def prepare_model(model: str, revision: str, output: Path) -> Path:
    """Use HF cache/resume, then expose nested safetensors to vLLM's root glob."""
    from huggingface_hub import hf_hub_download, snapshot_download

    index_path = hf_hub_download(model, "model.safetensors.index.json", revision=revision)
    shards = weight_paths(json.loads(Path(index_path).read_text()))
    print(f"Preparing pinned model: {len(shards)} shards; cached files are reused", flush=True)
    snapshot = snapshot_download(
        model,
        revision=revision,
        allow_patterns=["*.json", "*.txt", "*.model", "*.tiktoken", "*.jinja", *shards],
        max_workers=4,
    )
    view = flatten_snapshot(Path(snapshot), output, model, revision)
    print(f"Model ready: {len(shards)} top-level shard links in {view}; weight bytes unchanged", flush=True)
    return view
