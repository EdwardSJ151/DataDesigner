# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import argparse
import asyncio
import fcntl
import json
from collections import Counter
from pathlib import Path

from jobs.agro_synth.inputs import Corpus, budget, pack_corpus, select_pilot
from jobs.agro_synth.policy import load_settings, save_json


def parser() -> argparse.ArgumentParser:
    """Define CPU-only planning commands separately from live generation."""
    root = argparse.ArgumentParser(description="Agricultural V2 DataDesigner job")
    sub = root.add_subparsers(dest="command", required=True)
    for name in ("budget", "pack-inputs", "run"):
        command = sub.add_parser(name)
        command.add_argument("--chunks-root", type=Path, required=True)
        if name != "pack-inputs":
            command.add_argument("--source-id", action="append", help="Restrict to one or more indexed source IDs")
            command.add_argument(
                "--pilot-per-type", type=int, default=0, help="Select this many evidence groups per type"
            )
        if name in ("pack-inputs", "run"):
            command.add_argument("--output", type=Path, required=True)
        if name == "budget":
            command.add_argument("--save", type=Path)
            command.add_argument("--config", type=Path, default=Path(__file__).with_name("config.example.json"))
        if name == "run":
            command.add_argument("--config", type=Path, default=Path(__file__).with_name("config.example.json"))
            command.add_argument("--stage", choices=("all", "generate", "judge"), default="all")
            command.add_argument("--no-publish", action="store_true", help="Keep both subsets local, e.g. for a pilot")
            command.add_argument("--quiet", action="store_true")
    return root


async def run(args: argparse.Namespace, corpus: Corpus, groups: list[dict]) -> None:
    """Execute a locked, resumable job using native DataDesigner model clients."""
    from jobs.agro_synth.models import DataDesignerBackend
    from jobs.agro_synth.runner import Job

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("Another process already owns this output directory") from exc
        settings = load_settings(args.config)
        backend = DataDesignerBackend(settings)
        try:
            job = Job(
                corpus,
                groups,
                settings,
                args.output,
                backend,
                backend.identity,
                publish=not args.no_publish,
                quiet=args.quiet,
            )
            report = await job.run(args.stage)
            print(
                json.dumps(
                    {"output": str(args.output), "run_id": report["run_id"], "coverage": report["coverage"]["counts"]},
                    indent=2,
                )
            )
        finally:
            save_json(args.output / "model_usage_this_process.json", backend.usage())
            await backend.close()


def main() -> None:
    """Plan, package or execute the job from the fork's root directory."""
    args = parser().parse_args()
    corpus = Corpus(args.chunks_root)
    if args.command == "pack-inputs":
        pack_corpus(corpus, args.output)
        print(f"Wrote {args.output}")
        return
    groups = corpus.groups()
    if args.source_id:
        known = {sid for row in corpus.rows.values() for sid in row.get("source_ids", [row["source_id"]])}
        unknown = set(args.source_id) - known
        if unknown:
            raise ValueError(f"Unknown source IDs: {sorted(unknown)}")
        groups = [
            group
            for group in groups
            if any(
                sid in args.source_id
                for key in group["chunk_ids"]
                for sid in corpus.rows[key].get("source_ids", [group["source_id"]])
            )
        ]
    if args.pilot_per_type < 0:
        raise ValueError("pilot-per-type cannot be negative")
    if args.pilot_per_type:
        groups = select_pilot(groups, args.pilot_per_type)
    if args.command == "budget":
        report = budget(groups, load_settings(args.config))
        scoped_rows = [
            row
            for row in corpus.rows.values()
            if not args.source_id or set(row.get("source_ids", [row["source_id"]])).intersection(args.source_id)
        ]
        eligible = Counter(row["category"] for row in scoped_rows)
        used = {chunk_id for group in groups for chunk_id in group["chunk_ids"]}
        report.update(
            corpus_fingerprint=corpus.fingerprint,
            eligible_chunks=dict(eligible),
            generation_eligible_chunks=dict(Counter(corpus.rows[key]["category"] for key in used)),
            structured_tail_chunks=sum(
                1 for row in scoped_rows if row["category"] == "structured" and row["chunk_id"] not in used
            )
            if not args.pilot_per_type
            else None,
        )
        print(json.dumps(report, indent=2))
        if args.save:
            save_json(args.save, report)
    else:
        asyncio.run(run(args, corpus, groups))


if __name__ == "__main__":
    main()
