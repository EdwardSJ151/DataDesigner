# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One-way upgrade for interrupted, pre-calibration v3 generation on 8ce31f2."""

from pathlib import Path

from jobs.agro_synth.policy import read_json, save_json

BEFORE = "4c280fa341e433a86680e60f949c7f2f3746dc0e8851153ad760971f911ea42b"
AFTER = "478624ddb33aac9ac335b2bb00c02c530448fb2ade7082c72221df0a1c71cd9c"


def upgrade_template_binding(
    output: Path, implementation: str, corpus: str, settings: dict, identity: dict, groups: list[dict]
) -> None:
    """Run under the CLI output lock. Every other mismatch goes to the normal strict resume check."""
    path = output / "binding.json"
    if implementation != AFTER or not path.exists():
        return
    previous = read_json(path)
    if previous != {
        "implementation": BEFORE,
        "corpus": corpus,
        "settings": {k: v for k, v in settings.items() if k != "publishing"},
        "models": identity,
    }:
        return
    if any((output / name).exists() for name in ("exports", "clarification/plan.json", "everyday_farming/plan.json")):
        return
    selection = output / "selection.json"
    if not selection.exists() or set(read_json(selection)) != {g["group_id"] for g in groups}:
        return
    backup = output / "binding.before-literal-evidence.json"
    if backup.exists() and read_json(backup) != previous:
        raise ValueError("Conflicting original run binding, left unchanged")
    if not backup.exists():
        save_json(backup, previous)
    save_json(path, {**previous, "implementation": implementation})
    print(
        "Resuming v3 with literal evidence. Original binding backed up and generation checkpoints retained.", flush=True
    )
