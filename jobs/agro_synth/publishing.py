# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from jobs.agro_synth.policy import canonical, digest, read_json, save_json


def write_shards(rows: Iterator[dict], directory: Path, shard_size: int) -> dict:
    """Atomically replace complete JSONL shards, including an empty subset file."""
    directory.mkdir(parents=True, exist_ok=True)
    files: list[str] = []
    count = 0
    stream: Any = None
    temporary: Path | None = None
    try:
        for row in rows:
            if count % shard_size == 0:
                if stream is not None:
                    stream.close()
                    temporary.replace(directory / files[-1])
                files.append(f"part-{len(files):05d}.jsonl")
                temporary = directory / (files[-1] + ".tmp")
                stream = temporary.open("w")
            stream.write(canonical(row) + "\n")
            count += 1
        if stream is not None:
            stream.close()
            temporary.replace(directory / files[-1])
        else:
            files = ["part-00000.jsonl"]
            (directory / files[0]).write_text("")
    finally:
        if stream is not None and not stream.closed:
            stream.close()
    for old in directory.glob("*.jsonl"):
        if old.name not in files:
            old.unlink()
    return {"samples": count, "files": files}


def dataset_card(run_id: str, filtered: bool) -> str:
    """Expose raw and filtered as named HF configurations, each with a train split."""
    configs = ""
    for subset in ("raw", "filtered") if filtered else ("raw",):
        configs += (
            f"- config_name: {subset}\n  data_files:\n    - split: train\n      path: runs/{run_id}/{subset}/*.jsonl\n"
        )
    return f"""---
language:
- pt
task_categories:
- text-generation
tags:
- synthetic
- agriculture
configs:
{configs}---
# Agricultural synthetic conversations

Current run: `{run_id}`. Seed corpus: cleaned and enriched V2.

`raw` contains generated conversations that passed deterministic heuristics, before judging.
`filtered` contains those same conversations with judge score >= 3/5; IDs match `raw`.
Each record includes its source chunk IDs, topic, conversation category, difficulty and evidence anchors.
Filtered records also include the judge score and reason. Run reports contain coverage and rejection counts.
Source provenance and rights remain associated with the original works; this card makes no new license grant.
"""


class Publisher:
    """Publish each completed stage as one HF commit, with JSONL files only."""

    def __init__(self, settings: dict, output: Path, run_id: str, enabled: bool) -> None:
        self.settings = settings
        self.output = output
        self.run_id = run_id
        self.enabled = enabled
        self.repo = os.environ.get(settings["repo_env"])
        if enabled:
            if not self.repo or len(self.repo.split("/")) != 2:
                raise ValueError(f"Set {settings['repo_env']} to the destination owner/dataset")
            if not os.environ.get("HF_TOKEN"):
                raise ValueError("Set HF_TOKEN before starting automatic publication")

    def publish(self, subset: str, report: dict) -> dict:
        """Keep prior runs under immutable run paths and update the visible subsets."""
        exports = self.output / "exports"
        (exports / "README.md").write_text(dataset_card(self.run_id, subset == "filtered"))
        files = sorted((exports / subset).glob("*.jsonl"))
        import hashlib

        signature = digest(
            {
                "subset": subset,
                "files": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in files},
                "report": report,
            }
        )
        receipt_path = self.output / f"published_{subset}.json"
        if not self.enabled:
            return {"status": "disabled", "subset": subset}
        if receipt_path.exists():
            receipt = read_json(receipt_path)
            if receipt.get("signature") == signature and receipt.get("repo") == self.repo:
                return receipt
        from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi

        api = HfApi(token=os.environ["HF_TOKEN"])
        api.create_repo(repo_id=self.repo, repo_type="dataset", private=self.settings["private"], exist_ok=True)
        prefix = f"runs/{self.run_id}/{subset}/"
        remote = api.list_repo_files(self.repo, repo_type="dataset")
        desired = {prefix + path.name for path in files}
        operations: list = [
            CommitOperationDelete(path_in_repo=name)
            for name in remote
            if name.startswith(prefix) and name.endswith(".jsonl") and name not in desired
        ]
        operations.extend(CommitOperationAdd(path_in_repo=prefix + path.name, path_or_fileobj=path) for path in files)
        operations.append(CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=exports / "README.md"))
        operations.append(
            CommitOperationAdd(
                path_in_repo=f"runs/{self.run_id}/reports/{subset}.json", path_or_fileobj=canonical(report).encode()
            )
        )
        commit = api.create_commit(
            repo_id=self.repo,
            repo_type="dataset",
            operations=operations,
            commit_message=f"Publish {subset} agricultural synthetic data ({self.run_id})",
        )
        receipt = {
            "status": "uploaded",
            "subset": subset,
            "repo": self.repo,
            "signature": signature,
            "commit": commit.oid,
        }
        save_json(receipt_path, receipt)
        return receipt
