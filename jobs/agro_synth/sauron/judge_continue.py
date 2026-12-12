# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import argparse
import asyncio
import copy
import fcntl
import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from data_designer.engine.column_generators.utils.prompt_renderer import create_response_recipe
from jobs.agro_synth.inputs import Corpus
from jobs.agro_synth.models import DataDesignerBackend
from jobs.agro_synth.policy import canonical, digest, load_settings, read_json, save_json
from jobs.agro_synth.prompts import SYSTEM as CACHE_SYSTEM
from jobs.agro_synth.runner import Job
from jobs.agro_synth.sauron.native_judge import (
    JUDGE_SYSTEM,
    decode_native_judgment,
    judge_column,
    render_judge_prompt,
)
from jobs.agro_synth.sauron.runtime import VLLM_VERSION
from jobs.agro_synth.sauron.supervise import MODEL, REVISION, SERVED_MODEL

MAX_ATTEMPTS = 10
CONTRACT = "native_inputs_correctness_v5"
POLICY = {
    "contract": CONTRACT,
    "judge_model": {"repository": MODEL, "revision": REVISION, "served_name": SERVED_MODEL, "vllm": VLLM_VERSION},
    "styles_sha256": digest(read_json(Path(__file__).with_name("judge_styles.json"))),
    "rubric_sha256": digest(Path(__file__).with_name("judge_prompt.txt").read_text()),
    "calibration_sha256": digest(read_json(Path(__file__).with_name("judge_calibration.json"))),
    "native_column": judge_column().model_dump(mode="json"),
    "native_adapter_sha256": digest(Path(__file__).with_name("native_judge.py").read_text()),
    "max_attempts": MAX_ATTEMPTS,
    "system": JUDGE_SYSTEM,
    "sampling": "configured models.judge values",
    "max_output_tokens": "configured models.judge value",
    "target": "conversation messages only",
    "previous_scores": "preserved, re-evaluated under this policy",
}


def constrained_settings(settings: dict) -> dict:
    """Use the corrected judge profile without modifying original generation binding settings."""
    effective = copy.deepcopy(settings)
    judge = effective["models"]["judge"]
    extra = judge.setdefault("extra_body", {})
    extra.pop("response_format", None)  # Native judge recipe supplies the schema and parsing.
    extra.setdefault("chat_template_kwargs", {})["enable_thinking"] = False
    return effective


def judgment_error(response: object) -> str | None:
    """Reject syntactically valid JSON that contains no usable final assessment."""
    if not isinstance(response, dict) or list(response) != ["reason", "score"]:
        return "Return both native criteria with reasoning first and score last"
    if type(response.get("score")) is not int or not 1 <= response["score"] <= 5:
        return "Score must be an integer from 1 to 5"
    reason = response.get("reason")
    if not isinstance(reason, str) or not 60 <= len(reason.strip()) <= 1200:
        return "Reasoning must be a substantive final assessment of 60–1200 characters"
    if sum(char.isalpha() for char in reason) < 40 or len(re.findall(r"[^\W\d_]+", reason)) < 8:
        return "Reasoning must explain the judgment in words, not punctuation or JSON fragments"
    if re.search(r'"(?:overall|reasoning|reason|score)"\s*:', reason):
        return "Reasoning contains an embedded output object rather than an assessment"
    if re.search(
        r"(?:^|[.!?]\s+|\n)\s*(?:wait[,!?]|let me (?:check|re-read|recheck|think)|"
        r"let's re-evaluate|my initial suspicion|no,? wait|deixe-me verificar|vou reavaliar)",
        reason,
        re.IGNORECASE,
    ):
        return "Reasoning contains unfinished deliberation; provide only the resolved assessment"
    return None


def valid_judgment(response: object) -> bool:
    """Use the same substantive validation for live, saved and calibration judgments."""
    return judgment_error(response) is None


def score_prompt(sample: dict, evidence: dict) -> str:
    """Keep learner-visible inputs separate from private verification evidence."""
    return render_judge_prompt(sample, evidence)


class JudgeOnlyBackend(DataDesignerBackend):
    """Prevent this continuation from making any probe or conversation-generation call."""

    def __init__(self, settings: dict) -> None:
        super().__init__(settings)
        self.response_diagnostics: dict[str, dict] = {}

    async def complete(self, role: str, prompt: str) -> str:
        if role != "judge":
            raise RuntimeError("Judge continuation cannot probe or generate conversations")
        from data_designer.engine.models.utils import ChatMessage

        config = self.settings["models"][role]
        estimate = len(self.encoder.encode(JUDGE_SYSTEM + prompt, disallowed_special=())) + 512
        if estimate + config["max_output_tokens"] > config["context_window"]:
            raise ValueError("Judge prompt exceeds context budget; evidence was not truncated")
        response = await self.models[role].acompletion(
            [ChatMessage.as_system(JUDGE_SYSTEM), ChatMessage.as_user(prompt)], allow_multiple_choices=False
        )
        content = response.message.content or ""
        raw = response.raw if isinstance(response.raw, dict) else {}
        self.response_diagnostics[digest(prompt)] = {
            "finish_reason": response.choices[0].finish_reason if response.choices else None,
            "completion_tokens": raw.get("usage", {}).get("completion_tokens"),
            "response_chars": len(content),
            "reasoning_chars": len(response.message.reasoning_content or ""),
        }
        # Keep the exact reply in the durable cache, including malformed/fenced native JSON.
        return canonical({"native_response": content, "diagnostics": self.response_diagnostics[digest(prompt)]})


async def check_output_contract(backend: JudgeOnlyBackend, output: Path) -> None:
    """Verify actual server decoding once before grading any remaining dataset samples."""
    prompt = (
        "Verify output formatting only. For each criterion, write a substantive reasoning sentence "
        "describing successful format verification, then score 3. Do not assess a conversation."
        + "\n\n"
        + create_response_recipe(judge_column()).task_instructions
    )
    raw = await backend.complete("judge", prompt)
    diagnostics = backend.response_diagnostics.pop(digest(prompt), {})
    try:
        response = decode_native_judgment(json.loads(raw))
        valid = (
            valid_judgment(response)
            and response["score"] == 3
            and diagnostics.get("finish_reason") not in {"length", "max_tokens"}
            and diagnostics.get("reasoning_chars", 0) == 0
        )
    except ValueError:
        valid = False
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
    path = output / "judge_contract_checks" / f"{stamp}.json"
    save_json(path, {"contract": CONTRACT, "valid": valid, "response": raw, **diagnostics})
    if not valid:
        raise RuntimeError(f"Server failed the reason-first format check; see {path}. No samples were graded")
    print(f"Judge output format verified against the model: {raw}", flush=True)


async def check_semantic_calibration(backend: JudgeOnlyBackend, output: Path) -> None:
    """Block bulk judging if real positive/negative controls fail the rubric."""
    cases = read_json(Path(__file__).with_name("judge_calibration.json"))
    results = []
    for case in cases:
        prompt = score_prompt(case["sample"], case["evidence"])
        raw = await backend.complete("judge", prompt)
        diagnostics = backend.response_diagnostics.pop(digest(prompt), {})
        try:
            response = decode_native_judgment(json.loads(raw))
            error = judgment_error(response)
            passed = (
                error is None
                and case["minimum_score"] <= response["score"] <= case["maximum_score"]
                and diagnostics.get("finish_reason") not in {"length", "max_tokens"}
                and diagnostics.get("reasoning_chars", 0) == 0
            )
        except ValueError as exc:
            passed, error = False, str(exc)
        result = {"case": case["name"], "passed": passed, "response": raw, "error": error, **diagnostics}
        results.append(result)
        print(f"Judge calibration {case['name']}: {'PASS' if passed else 'FAIL'}; {raw}", flush=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
    path = output / "judge_contract_checks" / f"semantic_{CONTRACT}_{stamp}.json"
    save_json(path, {"policy": POLICY, "results": results})
    if not all(result["passed"] for result in results):
        raise RuntimeError(f"Judge failed semantic calibration; see {path}. Bulk judging was not started")


class ContinuingJudgeJob(Job):
    """Preserve completed judgments and track bounded, resumable formatting retries per sample."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # The original generation binding remains strict. Judge inference has its own identity.
        actual_identity = getattr(self.caller.backend, "identity", self.caller.identity)
        self.judge_policy = {**POLICY, "backend": actual_identity}
        self.judge_policy_key = digest(self.judge_policy)[:20]
        self.caller.identity = {**actual_identity, "judge_policy": digest(self.judge_policy)}

    def judgment_path(self, sample: dict) -> Path:
        return self.output / "judges" / CONTRACT / self.judge_policy_key / f"{sample['sample_id']}.json"

    async def judge_one(self, sample: dict, semaphore: asyncio.Semaphore) -> None:
        async with semaphore:
            path = self.judgment_path(sample)
            if path.exists():
                saved = read_json(path)
                response = {key: saved.get(key) for key in ("reason", "score")}
                if saved.get("contract") != CONTRACT or not valid_judgment(response):
                    raise ValueError(f"Existing saved judgment is invalid: {path}; left unchanged")
                self.progress.advance("judge")
                return
            evidence = self.reference(sample)
            base_prompt = score_prompt(sample, evidence)
            directory = self.output / "judge_retries" / CONTRACT / self.judge_policy_key / sample["sample_id"]
            feedback = ""
            for index in range(MAX_ATTEMPTS):
                ledger = directory / f"{index:02d}.json"
                if ledger.exists() and read_json(ledger)["status"] == "invalid":
                    feedback = (
                        "\nPrevious reply was invalid: "
                        + read_json(ledger).get("error", "invalid assessment")
                        + ". Correct the output; do not discuss the retry."
                    )
                    continue
                # Distinct deterministic keys leave old malformed cached responses untouched.
                prompt = base_prompt + (f"\nOutput contract: {CONTRACT}. Formatting attempt {index + 1}. " + feedback)
                request_id = digest(
                    {"role": "judge", "system": CACHE_SYSTEM, "prompt": prompt, "models": self.caller.identity}
                )
                attempt = {"attempt": index + 1, "request_id": request_id, "status": "pending"}
                save_json(ledger, attempt)
                diagnostics = {}
                try:
                    envelope = await self.caller.call("judge", prompt)
                    diagnostics = envelope.get("diagnostics", {}) if isinstance(envelope, dict) else {}
                    response = decode_native_judgment(envelope)
                    error = judgment_error(response)
                    diagnostics = getattr(self.caller.backend, "response_diagnostics", {}).get(
                        digest(prompt), diagnostics
                    )
                    if diagnostics.get("finish_reason") in {"length", "max_tokens"}:
                        error = "Completion was truncated; a complete final assessment is required"
                    if diagnostics.get("reasoning_chars", 0):
                        error = "Server returned hidden reasoning despite thinking being disabled"
                    if error:
                        raise ValueError(error)
                except ValueError as exc:
                    feedback = f"\nPrevious reply was invalid: {exc}. Correct the output; do not discuss the retry."
                    diagnostics = getattr(self.caller.backend, "response_diagnostics", {}).pop(
                        digest(prompt), diagnostics
                    )
                    save_json(ledger, {**attempt, "status": "invalid", "error": str(exc), **diagnostics})
                    self.progress.advance("judge_invalid")
                    print(
                        f"Judge {sample['sample_id']}: invalid reply {index + 1}/{MAX_ATTEMPTS}: {exc}; "
                        f"finish_reason={diagnostics.get('finish_reason')}; saved for review",
                        flush=True,
                    )
                    continue
                save_json(
                    path,
                    {
                        "sample_id": sample["sample_id"],
                        "reason": response["reason"],
                        "score": response["score"],
                        "contract": CONTRACT,
                        "native_judge": {"overall": {"reasoning": response["reason"], "score": response["score"]}},
                    },
                )
                diagnostics = getattr(self.caller.backend, "response_diagnostics", {}).pop(digest(prompt), diagnostics)
                save_json(ledger, {**attempt, "status": "accepted", **diagnostics})
                return
            raise RuntimeError(
                f"Judge {sample['sample_id']} exhausted {MAX_ATTEMPTS} invalid replies; "
                "all conversations, responses and completed judgments remain saved"
            )

    def judge_report(self) -> dict:
        scores: Counter = Counter()
        categories: dict[str, Counter] = defaultdict(Counter)
        for sample in self.accepted():
            judge = read_json(self.judgment_path(sample))
            scores[str(judge["score"])] += 1
            key = f"{sample['content_type']}:{sample['category']}:{sample['difficulty']}"
            categories[key]["judged"] += 1
            categories[key]["kept" if judge["score"] >= 3 else "rejected"] += 1
        return {
            "score_distribution": dict(scores),
            "by_category_and_difficulty": {key: dict(value) for key, value in categories.items()},
            "continuation_policy": self.judge_policy,
            "previous_judgments_preserved": sum(
                1
                for path in (self.output / "judges").rglob("*.json")
                if not path.is_relative_to(self.output / "judges" / CONTRACT / self.judge_policy_key)
            ),
        }

    def filtered(self) -> Iterator[dict]:
        """Publish only judgments made under the corrected, consistent policy."""
        for sample in self.accepted():
            judge = read_json(self.judgment_path(sample))
            if judge["score"] >= self.settings["publishing"]["minimum_judge_score"]:
                yield {**sample, "judge": {"reason": judge["reason"], "score": judge["score"]}}


async def verify_previous_failure(job: ContinuingJudgeJob) -> None:
    """Replay one actually exhausted case before starting the remaining grading queue."""
    failed_ids: set[str] = set()
    for directory in (job.output / "judge_retries").glob("*"):
        if not directory.is_dir() or len(directory.name) != 32:
            continue
        records = [read_json(path) for path in directory.glob("[0-9][0-9].json")]
        if sum(record.get("status") == "invalid" for record in records) >= MAX_ATTEMPTS:
            failed_ids.add(directory.name)
    if not failed_ids:
        return
    sample = next((sample for sample in job.accepted() if sample["sample_id"] in failed_ids), None)
    if sample is None:
        return
    print(f"Verifying previously exhausted case {sample['sample_id']} before the grading queue", flush=True)
    await job.judge_one(sample, asyncio.Semaphore(1))
    judgment = read_json(job.judgment_path(sample))
    print(
        f"Previously failing case: {canonical({'reason': judgment['reason'], 'score': judgment['score']})}", flush=True
    )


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
                read_json(output / "binding.json")["models"],
                publish=not args.no_publish,
                quiet=args.quiet,
            )
            save_json(output / f"judge_continuation_policy_{CONTRACT}_{job.judge_policy_key}.json", job.judge_policy)
            try:
                await check_output_contract(backend, output)
                await check_semantic_calibration(backend, output)
                await verify_previous_failure(job)
            except Exception:
                job.progress.close()
                job.duplicates.close()
                raise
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
