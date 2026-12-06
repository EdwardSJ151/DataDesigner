# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import argparse
import asyncio
import copy
import fcntl
from datetime import UTC, datetime
from pathlib import Path

from jobs.agro_synth.inputs import Corpus
from jobs.agro_synth.models import DataDesignerBackend
from jobs.agro_synth.policy import digest, load_settings, read_json, save_json
from jobs.agro_synth.prompts import SYSTEM, judge_prompt
from jobs.agro_synth.runner import Job

MAX_ATTEMPTS = 10
RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "agro_judge",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "score": {"type": "integer", "enum": [1, 2, 3, 4, 5]},
                "reason": {"type": "string"},
            },
            "required": ["score", "reason"],
            "additionalProperties": False,
        },
    },
}
POLICY = {"response_format": RESPONSE_FORMAT, "max_attempts": MAX_ATTEMPTS}


def constrained_settings(settings: dict) -> dict:
    """Apply only a judge output-format constraint; keep the original binding settings intact."""
    effective = copy.deepcopy(settings)
    extra = effective["models"]["judge"].setdefault("extra_body", {})
    extra["response_format"] = copy.deepcopy(RESPONSE_FORMAT)
    return effective


def valid_judgment(response: object) -> bool:
    """Use the original job's score/reason checks without interpreting or repairing content."""
    return (
        isinstance(response, dict)
        and type(response.get("score")) is int
        and 1 <= response["score"] <= 5
        and isinstance(response.get("reason"), str)
        and bool(response["reason"].strip())
    )


class JudgeOnlyBackend(DataDesignerBackend):
    """Prevent this continuation from making any probe or conversation-generation call."""

    async def complete(self, role: str, prompt: str) -> str:
        if role != "judge":
            raise RuntimeError("Judge continuation cannot probe or generate conversations")
        return await super().complete(role, prompt)


class ContinuingJudgeJob(Job):
    """Preserve completed judgments and track bounded, resumable formatting retries per sample."""

    async def judge_one(self, sample: dict, semaphore: asyncio.Semaphore) -> None:
        async with semaphore:
            path = self.output / "judges" / f"{sample['sample_id']}.json"
            if path.exists():
                if not valid_judgment(read_json(path)):
                    raise ValueError(f"Existing saved judgment is invalid: {path}; left unchanged")
                self.progress.advance("judge")
                return
            evidence = self.corpus.evidence(self.group_lookup[sample["group_id"]])
            base_prompt = judge_prompt(sample, evidence)
            directory = self.output / "judge_retries" / sample["sample_id"]
            for index in range(MAX_ATTEMPTS):
                ledger = directory / f"{index:02d}.json"
                if ledger.exists() and read_json(ledger)["status"] == "invalid":
                    continue
                # Distinct deterministic keys leave old malformed cached responses untouched.
                prompt = base_prompt + (
                    "\nReturn only a JSON object with score (integer 1–5) "
                    "and reason (one short sentence). "
                    f"Formatting attempt {index + 1}."
                )
                request_id = digest(
                    {"role": "judge", "system": SYSTEM, "prompt": prompt, "models": self.caller.identity}
                )
                attempt = {"attempt": index + 1, "request_id": request_id, "status": "pending"}
                save_json(ledger, attempt)
                try:
                    response = await self.caller.call("judge", prompt)
                    if not valid_judgment(response):
                        raise ValueError("Judge must return integer score 1–5 and a nonempty reason")
                except ValueError as exc:
                    save_json(ledger, {**attempt, "status": "invalid", "error": str(exc)})
                    self.progress.advance("judge_invalid")
                    print(
                        f"Judge {sample['sample_id']}: invalid reply {index + 1}/{MAX_ATTEMPTS}; saved for review",
                        flush=True,
                    )
                    continue
                save_json(
                    path, {"sample_id": sample["sample_id"], "score": response["score"], "reason": response["reason"]}
                )
                save_json(ledger, {**attempt, "status": "accepted"})
                return
            raise RuntimeError(
                f"Judge {sample['sample_id']} exhausted {MAX_ATTEMPTS} invalid replies; "
                "all conversations, responses and completed judgments remain saved"
            )

    def judge_report(self) -> dict:
        report = super().judge_report()
        report["continuation_policy"] = POLICY
        return report


async def continue_judging(args: argparse.Namespace) -> None:
    """Resume the exact saved selection; the original Job validates binding and completeness."""
    output = args.output
    for name in ("binding.json", "selection.json", "raw_report.json"):
        if not (output / name).is_file():
            raise ValueError(f"Missing {output / name}; this command requires a completed generation stage")
    with (output / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("Another process already owns this output directory") from exc
        corpus = Corpus(args.chunks_root)
        selection = set(read_json(output / "selection.json"))
        groups = [group for group in corpus.groups() if group["group_id"] in selection]
        if {group["group_id"] for group in groups} != selection:
            raise ValueError("Saved input selection is not present in this corpus")
        settings = load_settings(args.config)
        backend = JudgeOnlyBackend(constrained_settings(settings))
        try:
            job = ContinuingJudgeJob(
                corpus,
                groups,
                settings,
                output,
                backend,
                backend.identity,
                publish=not args.no_publish,
                quiet=args.quiet,
            )
            save_json(output / "judge_continuation_policy.json", POLICY)
            report = await job.run("judge")
            print(f"Judging complete: {report['filtered']['samples']} filtered samples", flush=True)
        finally:
            stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
            save_json(output / f"judge_usage_{stamp}.json", backend.usage())
            await backend.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Resume judging without regenerating conversations")
    parser.add_argument("--chunks-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--no-publish", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    asyncio.run(continue_judging(parser.parse_args()))


if __name__ == "__main__":
    main()
