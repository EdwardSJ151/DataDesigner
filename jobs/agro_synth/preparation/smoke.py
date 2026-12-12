# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

from jobs.agro_synth.policy import digest, read_json, save_json
from jobs.agro_synth.preparation.test_connections import exclusive_test_batch, validate_concurrency
from jobs.agro_synth.sauron.native_judge import decode_native_judgment, render_judge_prompt
from jobs.agro_synth.turns import pipeline, prompts
from jobs.agro_synth.turns.run import TurnBackend


async def check(cases: list[dict], output: Path, concurrency: int, retry_errors: bool = False) -> dict:
    """Run diagnostic separate user/assistant passes and a native judge, never publish."""
    validate_concurrency(concurrency)
    semaphore = asyncio.Semaphore(concurrency)
    settings = read_json(Path(__file__).parents[1] / "config.example.json")
    for role, config in settings["models"].items():
        config.update(
            model_env="AGRO_TEST_MODEL",
            context_window=131072,
            max_parallel_requests=concurrency,
            timeout_seconds=900,
            max_output_tokens=8192 if role == "generation" else 3000,
        )
    backend = TurnBackend(settings)
    backend.turn_root = output / "turns"

    async def one(case: dict) -> dict:
        path = output / "samples" / f"{digest(case)}.json"
        record = read_json(path) if path.exists() else {"case_id": case["case_id"]}
        transport_error = any(kind in record.get("error_type", "") for kind in ("Connection", "Transport", "Timeout"))
        if record.get("complete") and not (retry_errors and transport_error):
            return record
        if record.get("complete"):
            save_json(output / "prior_errors" / f"{digest(case)}-{time.time_ns()}.json", record)
            for field in ("complete", "error", "error_type"):
                record.pop(field, None)
        request = case["request"]
        try:
            if "sample" not in record:
                record["sample"] = json.loads(await pipeline.generate(backend, request))
                save_json(path, record)
            sample = record["sample"]
            if sample.get("messages") and "judge" not in record:
                judge_path = output / "judge_responses" / f"{digest(case)}.json"
                if judge_path.exists():
                    envelope = read_json(judge_path)["response"]
                else:
                    prompt = render_judge_prompt({**sample, "category": request["category"]}, request["evidence"])
                    reply = await backend.complete("judge", prompt)
                    envelope = json.loads(reply)
                    save_json(judge_path, {"prompt": prompt, "response": envelope})
                record["judge"] = decode_native_judgment(envelope)
        except Exception as exc:
            record["error"] = str(exc)
            record["error_type"] = type(exc).__name__
        record["complete"] = True
        save_json(path, record)
        print(f"Live separate-turn check finished: {case['case_id']}", flush=True)
        return record

    async def limited(case: dict) -> dict:
        async with semaphore:
            return await one(case)

    try:
        records = await asyncio.gather(*(limited(case) for case in cases))
        result = {
            "cases": len(records),
            "records": records,
            "model": backend.resolved_models,
            "usage": backend.usage(),
            "thinking": "assistant only",
            "deliberate_request_delay_seconds": 0,
        }
        save_json(output / "summary.json", result)
        return result
    finally:
        await backend.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Live diagnostic samples using native DataDesigner columns, without publishing"
    )
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument(
        "--retry-errors",
        action="store_true",
        help="Retry transport failures only; preserve completed generation and prior replies",
    )
    args = parser.parse_args()
    cases = read_json(args.cases)
    for case in cases:
        # Validate that the task envelope uses the actual production prompt constructor.
        request = case["request"]
        if request["protocol"] != "separate_turns_v1":
            raise ValueError("Unexpected smoke-case protocol")
        prompts.column("user")
    with exclusive_test_batch(args.concurrency):
        result = asyncio.run(check(cases, args.output, args.concurrency, args.retry_errors))
    print(json.dumps({"cases": result["cases"], "model": result["model"]}))


if __name__ == "__main__":
    main()
