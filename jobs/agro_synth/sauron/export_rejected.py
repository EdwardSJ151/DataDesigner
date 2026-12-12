# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import argparse
import ast
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def digest(value: Any) -> str:
    text = json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def definitions(path: Path, names: set[str], namespace: dict) -> None:
    """Load trusted local definitions without executing imports or using third-party libraries."""
    nodes = []
    for node in ast.parse(path.read_text()).body:
        name = None
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            name = node.name
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            name = node.target.id
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
        if name in names:
            nodes.append(node)
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    module = ast.fix_missing_locations(ast.Module(body=[future, *nodes], type_ignores=[]))
    exec(compile(module, str(path), "exec"), namespace)
    if names - namespace.keys():
        raise ValueError(f"Missing required local definitions in {path}: {sorted(names - namespace.keys())}")


def helpers() -> dict:
    root = Path("jobs/agro_synth")
    namespace = {
        "__name__": "agro_export_helpers",
        "json": json,
        "hashlib": hashlib,
        "Path": Path,
        "Counter": Counter,
        "defaultdict": defaultdict,
    }
    definitions(root / "policy.py", {"CATEGORIES", "canonical", "digest"}, namespace)
    definitions(root / "inputs.py", {"Corpus"}, namespace)
    definitions(root / "prompts.py", {"SYSTEM", "CATEGORY_GUIDANCE", "DIFFICULTY", "generation_prompt"}, namespace)
    namespace["legacy_prompt"] = namespace["generation_prompt"]
    return namespace


def separate_replies(run: Path, attempt: dict, include_prompts: bool) -> dict:
    """Read the failed sample's user/assistant passes using only the standard library."""
    key = (attempt.get("sample") or {}).get("turn_trace_id")
    if not isinstance(key, str) or len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
        raise ValueError("Separated sample has no valid turn-trace identifier")
    candidates = [
        run / "turn_generation/samples" / key[:2] / key / "state.json",
        run / "turn_generation/clarification_dialogues" / key / "state.json",
    ]
    state_path = next((p for p in candidates if p.exists()), candidates[0])
    state = read_json(state_path)
    passes = []
    for entry in state.get("pass_trace_ids", []):
        trace = entry["trace_id"]
        if not isinstance(trace, str) or len(trace) != 64 or any(c not in "0123456789abcdef" for c in trace):
            raise ValueError("Invalid turn-pass trace identifier")
        directory = run / "turn_generation/passes" / trace[:2] / trace
        replies = [read_json(path) for path in sorted(directory.glob("completion-*.json"))]
        if not replies:
            raise ValueError(f"No completed raw replies for {entry['stage']} pass {trace}")
        record = {"stage": entry["stage"], "trace_id": trace, "raw_replies": replies}
        if include_prompts:
            manifest = read_json(directory / "request.json")
            record.update(prompt=manifest["prompt"], system_prompt=manifest["system"])
        passes.append(record)
    if not passes:
        raise ValueError("No saved user/assistant passes in the rejected sample")
    return {"raw_turn_passes": passes, "raw_reply_status": "found"}


def export(run: Path, corpus: Any, output: Path, *, include_prompts: bool = False) -> dict:
    """Export only rejected generation attempts; never mutate or call anything in the run."""
    if output.resolve().is_relative_to(run.resolve()):
        raise ValueError("Write the export outside the original run directory")
    if output.exists():
        raise ValueError("Export already exists; choose a new filename")
    binding = read_json(run / "binding.json")
    separate = (run / "turn_generation").is_dir()
    source = helpers()
    prompt_builder = source["legacy_prompt"]
    system = source["SYSTEM"]
    totals = {"rejected_attempts": 0, "raw_replies_found": 0, "attempts_missing_raw_reply": 0}
    output.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if output.suffix == ".gz" else Path.open
    array = output.name.endswith((".json", ".json.gz"))
    with opener(output, "xt", encoding="utf-8") as stream:
        if array:
            stream.write("[\n")
        for path in sorted((run / "groups").glob("*/*.json")):
            state = read_json(path)
            evidence: dict | None = None
            for slot, value in state.get("slots", {}).items():
                category, difficulty = slot.split(":")
                for attempt in value.get("attempts", []):
                    if attempt.get("status") != "rejected":
                        continue
                    row: dict[str, Any] = {
                        "sample_id": attempt["sample_id"],
                        "source_id": state["group"]["source_id"],
                        "group_id": state["group"]["group_id"],
                        "chunk_ids": state["group"]["chunk_ids"],
                        "category": category,
                        "difficulty": difficulty,
                        "topic": attempt.get("topic"),
                        "heuristic_errors": attempt.get("heuristic_errors", []),
                        "error": attempt.get("error"),
                        "parsed_sample": attempt.get("sample"),
                        "raw_reply_status": "missing",
                    }
                    if separate:
                        try:
                            row.update(separate_replies(run, attempt, include_prompts))
                        except (ValueError, KeyError, OSError) as exc:
                            row["raw_reply_error"] = str(exc)
                    else:
                        try:
                            if "history" not in attempt:
                                raise ValueError(
                                    "Original frozen history is missing; cannot identify the exact request"
                                )
                            if evidence is None:
                                evidence = corpus.evidence(state["group"])
                            prompt = prompt_builder(
                                state["group"],
                                category,
                                difficulty,
                                attempt["topic"],
                                evidence,
                                attempt["history"],
                                binding["settings"]["generation"]["language"],
                            )
                            request_id = digest(
                                {
                                    "role": "generation",
                                    "system": system,
                                    "prompt": prompt,
                                    "models": binding["models"],
                                }
                            )
                            cached = run / "requests" / request_id[:2] / (request_id + ".json")
                            if not cached.is_file():
                                raise ValueError(
                                    "Exact cached raw reply not found; request identity or prompt version may differ"
                                )
                            row.update(
                                request_id=request_id,
                                raw_response=read_json(cached)["response"],
                                raw_reply_status="found",
                            )
                            if include_prompts:
                                row.update(system_prompt=system, prompt=prompt)
                        except (ValueError, KeyError, OSError) as exc:
                            row["raw_reply_error"] = str(exc)
                    if array and totals["rejected_attempts"]:
                        stream.write(",\n")
                    stream.write(
                        json.dumps(row, ensure_ascii=False, allow_nan=False, indent=2 if array else None) + "\n"
                    )
                    totals["rejected_attempts"] += 1
                    totals[
                        "raw_replies_found" if row["raw_reply_status"] == "found" else "attempts_missing_raw_reply"
                    ] += 1
        for path in sorted((run / "clarification/states").glob("*.json")):
            state = read_json(path)
            if state.get("status") != "rejected" or not state.get("sample"):
                continue
            sample, group = state["sample"], state["group"]
            row = {
                "sample_id": sample["sample_id"],
                "source_id": group["source_id"],
                "group_id": group["group_id"],
                "chunk_ids": group["chunk_ids"],
                "category": "clarification",
                "difficulty": None,
                "topic": state.get("topic"),
                "heuristic_errors": state.get("heuristic_errors", []),
                "error": state.get("reason") or sample.get("turn_generation_error"),
                "parsed_sample": sample,
                "raw_reply_status": "missing",
            }
            try:
                row.update(separate_replies(run, {"sample": sample}, include_prompts))
            except (ValueError, KeyError, OSError) as exc:
                row["raw_reply_error"] = str(exc)
            if array and totals["rejected_attempts"]:
                stream.write(",\n")
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False, indent=2 if array else None) + "\n")
            totals["rejected_attempts"] += 1
            totals["raw_replies_found" if row["raw_reply_status"] == "found" else "attempts_missing_raw_reply"] += 1
        if array:
            stream.write("]\n")
    return {**totals, "output": str(output), "bytes": output.stat().st_size, "original_run_modified": False}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export only heuristic-rejected attempts and their original raw replies; no inference or uploads"
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--chunks-root", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New .json array or .jsonl, optionally .gz, outside the run directory",
    )
    parser.add_argument(
        "--include-prompts",
        action="store_true",
        help="Include exact source/history context supplied to each rejected request",
    )
    args = parser.parse_args()
    corpus = helpers()["Corpus"](args.chunks_root)
    print(json.dumps(export(args.run_dir, corpus, args.output, include_prompts=args.include_prompts), indent=2))


if __name__ == "__main__":
    main()
