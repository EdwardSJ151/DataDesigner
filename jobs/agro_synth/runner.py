# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import asyncio
import hashlib
from collections import Counter, defaultdict
from collections.abc import Iterator
from pathlib import Path

from jobs.agro_synth.heuristics import DuplicateIndex, check_sample, message_texts, partition_topics
from jobs.agro_synth.inputs import Corpus, budget
from jobs.agro_synth.models import Backend, Caller
from jobs.agro_synth.policy import CATEGORIES, digest, read_json, save_json
from jobs.agro_synth.progress import Progress
from jobs.agro_synth.prompts import generation_prompt, judge_prompt, probe_prompt
from jobs.agro_synth.publishing import Publisher, write_shards


def code_fingerprint() -> str:
    """Bind resumes to the actual job implementation and prompts."""
    root = Path(__file__).parent
    return digest({path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(root.glob("*.py"))})


class Job:
    """Run scoped, sequential diversity decisions in parallel across distinct sources."""

    def __init__(
        self,
        corpus: Corpus,
        groups: list[dict],
        settings: dict,
        output: Path,
        backend: Backend,
        identity: dict,
        *,
        publish: bool = True,
        quiet: bool = False,
    ) -> None:
        self.corpus, self.groups, self.settings, self.output = corpus, groups, settings, output
        self.output.mkdir(parents=True, exist_ok=True)
        fingerprint_settings = {key: value for key, value in settings.items() if key != "publishing"}
        self.binding = {
            "corpus": corpus.fingerprint,
            "settings": fingerprint_settings,
            "implementation": code_fingerprint(),
            "models": identity,
        }
        binding_path = output / "binding.json"
        if binding_path.exists() and read_json(binding_path) != self.binding:
            raise ValueError(
                "Resume binding changed (source, prompts/code, settings or models); use a new output directory"
            )
        save_json(binding_path, self.binding)
        selection_path = output / "selection.json"
        selected = {group["group_id"] for group in groups}
        if selection_path.exists() and not set(read_json(selection_path)).issubset(selected):
            raise ValueError("A resumed selection may expand (pilot to full), but cannot remove prior inputs")
        save_json(selection_path, sorted(selected))
        self.run_id = digest(self.binding)[:20]
        self.publisher = Publisher(settings["publishing"], output, self.run_id, publish)
        totals = budget(groups, settings)["totals"]
        self.progress = Progress(
            {
                "sources": len({group["source_id"] for group in groups}),
                "probe": totals["probing_calls"],
                "generation": totals["generation_calls"],
                "judge": totals["judge_calls_maximum"],
                "heuristic_pass": totals["generation_calls"],
                "upload_raw_completed": 1,
                "upload_filtered_completed": 1,
            },
            quiet=quiet,
        )
        self.caller = Caller(backend, output / "requests", identity, self.progress)
        self.duplicates = DuplicateIndex(output / "duplicates.sqlite3")
        self.group_lookup = {group["group_id"]: group for group in groups}

    def state_path(self, group: dict) -> Path:
        """Keep each source's checkpoints together."""
        return self.output / "groups" / digest(group["source_id"])[:20] / f"{group['group_id']}.json"

    def state(self, group: dict) -> dict:
        """Load the durable probes, topic reservations and per-slot attempts."""
        path = self.state_path(group)
        return read_json(path) if path.exists() else {"group": group, "probes": {}, "slots": {}}

    def save(self, state: dict) -> None:
        """Persist one group's progress after each decision."""
        save_json(self.state_path(state["group"]), state)

    def history_entry(self, attempt: dict, group: dict, category: str, difficulty: str) -> dict:
        """Rejected attempts contribute targets/questions, never asserted answer facts."""
        sample = attempt.get("sample")
        accepted = attempt.get("status") == "accepted"
        return {
            "sample_id": attempt["sample_id"],
            "chunk_ids": group["chunk_ids"],
            "category": category,
            "difficulty": difficulty,
            "topic": attempt["topic"]["topic"],
            "status": attempt.get("status", "pending"),
            "questions": message_texts(sample)[0]
            if sample
            and isinstance(sample.get("messages"), list)
            and all(
                isinstance(m, dict) and "role" in m and isinstance(m.get("content"), str) for m in sample["messages"]
            )
            else "",
            "answer_summary": sample.get("answer_summary", "") if accepted else "",
        }

    def relevant_history(self, history: dict[str, dict], group: dict) -> list[dict]:
        """Share all categories/difficulties, including overlapping single/bundle groups."""
        primary = set(group["history_chunk_ids"])
        return [item for item in history.values() if primary.intersection(item["chunk_ids"])]

    def generation_slots(self, group: dict, state: dict) -> dict:
        """Return ordinary category/difficulty slots for this input."""
        return CATEGORIES[group["content_type"]]

    async def generate_group(self, group: dict, history: dict[str, dict]) -> None:
        """Probe categories and fill required difficulty slots using distinct topics."""
        state = self.state(group)
        try:
            evidence = self.corpus.evidence(group)
        except ValueError as exc:
            state["blocked_evidence"] = str(exc)
            self.save(state)
            return
        for category in CATEGORIES[group["content_type"]]:
            if category not in state["probes"]:
                prompt = probe_prompt(group, category, evidence, self.relevant_history(history, group))
                try:
                    response = await self.caller.call("probe", prompt)
                    topics, rejected = partition_topics(response, evidence)
                    state["probes"][category] = {"topics": topics, "rejected_topics": rejected}
                except ValueError as exc:
                    state["probes"][category] = {"topics": [], "error": str(exc)}
                self.save(state)
            else:
                self.progress.advance("probe")
        for category, difficulties in self.generation_slots(group, state).items():
            for difficulty in difficulties:
                slot_key = f"{category}:{difficulty}"
                slot = state["slots"].setdefault(slot_key, {"attempts": [], "done": False})
                if slot["done"]:
                    self.progress.advance("generation")
                    continue
                while not slot["done"] and len(slot["attempts"]) <= self.settings["generation"]["max_slot_attempts"]:
                    pending = (
                        slot["attempts"][-1]
                        if slot["attempts"] and slot["attempts"][-1]["status"] == "pending"
                        else None
                    )
                    if pending is None:
                        if len(slot["attempts"]) >= self.settings["generation"]["max_slot_attempts"]:
                            slot.update(done=True, failure="attempts_exhausted")
                            break
                        used = {
                            attempt["topic"]["topic_id"]
                            for key, other in state["slots"].items()
                            if key.startswith(category + ":")
                            for attempt in other["attempts"]
                        }
                        topics = [
                            topic
                            for topic in state["probes"][category]["topics"]
                            if topic["topic_id"] not in used
                            and difficulty
                            in topic.get("supported_difficulties", CATEGORIES[group["content_type"]][category])
                        ]
                        if not topics:
                            slot.update(done=True, failure="no_unused_supported_topic")
                            self.progress.advance("unsupported_slots")
                            break
                        pending = {
                            "sample_id": digest(
                                {"group": group["group_id"], "slot": slot_key, "attempt": len(slot["attempts"])}
                            )[:32],
                            "topic": topics[0],
                            "status": "pending",
                        }
                        slot["attempts"].append(pending)
                        history[pending["sample_id"]] = self.history_entry(pending, group, category, difficulty)
                        self.save(state)
                    # Freeze history with the reservation so a mid-call restart has the identical request key.
                    if "history" not in pending:
                        pending["history"] = self.relevant_history(
                            {key: value for key, value in history.items() if key != pending["sample_id"]}, group
                        )
                        self.save(state)
                    prompt = generation_prompt(
                        group,
                        category,
                        difficulty,
                        pending["topic"],
                        evidence,
                        pending["history"],
                        self.settings["generation"]["language"],
                    )
                    try:
                        candidate = await self.caller.call("generation", prompt)
                        if isinstance(candidate, dict) and candidate.get("unsupported") is True:
                            errors = ["unsupported_category_or_difficulty"]
                            pending["unsupported_reason"] = candidate.get("reason", "unspecified")
                        else:
                            errors = check_sample(candidate, evidence, category, self.settings["heuristics"])
                        if isinstance(candidate, dict):
                            pending["sample"] = candidate
                        if not errors:
                            candidate.update(
                                sample_id=pending["sample_id"],
                                group_id=group["group_id"],
                                source_id=group["source_id"],
                                content_type=group["content_type"],
                                mode=group["mode"],
                                chunk_ids=group["chunk_ids"],
                                evidence_chunk_ids=[c["chunk_id"] for c in evidence["chunks"]],
                                category=category,
                                difficulty=difficulty,
                                topic=pending["topic"],
                                source_release=self.corpus.manifest.get("source_release"),
                            )
                            errors.extend(
                                self.duplicates.check_and_add(
                                    candidate,
                                    group["history_chunk_ids"],
                                    self.settings["heuristics"]["near_question_edit_distance"],
                                )
                            )
                        pending["heuristic_errors"] = errors
                        pending["status"] = "rejected" if errors else "accepted"
                        self.progress.advance("heuristic_reject" if errors else "heuristic_pass")
                    except ValueError as exc:
                        pending.update(status="rejected", heuristic_errors=["invalid_completion"], error=str(exc))
                        self.progress.advance("heuristic_reject")
                    history[pending["sample_id"]] = self.history_entry(pending, group, category, difficulty)
                    if pending["status"] == "accepted":
                        slot["done"] = True
                    self.save(state)
                self.save(state)

    async def generate_source(self, groups: list[dict], semaphore: asyncio.Semaphore) -> None:
        """Serialize a source's overlapping evidence groups; parallelize other sources."""
        async with semaphore:
            history: dict[str, dict] = {}
            for group in groups:
                state = self.state(group)
                for key, slot in state["slots"].items():
                    category, difficulty = key.split(":")
                    for attempt in slot["attempts"]:
                        if attempt["status"] != "pending":
                            history[attempt["sample_id"]] = self.history_entry(attempt, group, category, difficulty)
            for group in groups:
                await self.generate_group(group, history)
            self.progress.advance("sources")

    def accepted(self) -> Iterator[dict]:
        """Yield heuristic survivors in stable input/slot order."""
        for group in self.groups:
            for slot in self.state(group)["slots"].values():
                for attempt in slot["attempts"]:
                    if attempt["status"] == "accepted":
                        yield attempt["sample"]

    def coverage_report(self) -> dict:
        """Account for every planned slot, including blocked and rejected material."""
        counts: Counter = Counter()
        by_category: dict[str, Counter] = defaultdict(Counter)
        failures: list[dict] = []
        for group in self.groups:
            state = self.state(group)
            for category, difficulties in self.generation_slots(group, state).items():
                for difficulty in difficulties:
                    slot = state["slots"].get(f"{category}:{difficulty}", {})
                    accepted = any(attempt["status"] == "accepted" for attempt in slot.get("attempts", []))
                    counts["planned_slots"] += 1
                    counts["filled_slots" if accepted else "unfilled_slots"] += 1
                    bucket = by_category[f"{group['content_type']}:{category}:{difficulty}"]
                    bucket["planned"] += 1
                    bucket["filled" if accepted else "unfilled"] += 1
                    for attempt in slot.get("attempts", []):
                        counts["generated_candidates"] += attempt["status"] != "pending"
                        for error in attempt.get("heuristic_errors", []):
                            counts[f"rejection:{error}"] += 1
                    if not accepted:
                        failures.append(
                            {
                                "group_id": group["group_id"],
                                "category": category,
                                "difficulty": difficulty,
                                "reason": state.get("blocked_evidence") or slot.get("failure") or "pending",
                            }
                        )
        return {
            "counts": dict(counts),
            "by_category_and_difficulty": {key: dict(value) for key, value in by_category.items()},
            "failures": failures,
        }

    async def judge_one(self, sample: dict, semaphore: asyncio.Semaphore) -> None:
        """Run one overall quality judge per heuristic survivor, using its seed evidence."""
        async with semaphore:
            path = self.output / "judges" / f"{sample['sample_id']}.json"
            if path.exists():
                self.progress.advance("judge")
                return
            evidence = self.reference(sample)
            response = await self.caller.call("judge", judge_prompt(sample, evidence))
            if (
                not isinstance(response, dict)
                or type(response.get("score")) is not int
                or not 1 <= response["score"] <= 5
            ):
                raise ValueError(f"Invalid judge score for {sample['sample_id']}; filtered stage not published")
            if not isinstance(response.get("reason"), str) or not response["reason"].strip():
                raise ValueError(f"Missing judge reason for {sample['sample_id']}")
            save_json(
                path, {"sample_id": sample["sample_id"], "score": response["score"], "reason": response["reason"]}
            )

    def filtered(self) -> Iterator[dict]:
        """Retain original IDs/messages and attach judge results for scores >=3."""
        for sample in self.accepted():
            judge = read_json(self.output / "judges" / f"{sample['sample_id']}.json")
            if judge["score"] >= self.settings["publishing"]["minimum_judge_score"]:
                yield {**sample, "judge": {"score": judge["score"], "reason": judge["reason"]}}

    def judge_report(self) -> dict:
        """Summarize acceptance and score distributions without additional model calls."""
        scores: Counter = Counter()
        by_category: dict[str, Counter] = defaultdict(Counter)
        for sample in self.accepted():
            judge = read_json(self.output / "judges" / f"{sample['sample_id']}.json")
            scores[str(judge["score"])] += 1
            key = f"{sample['content_type']}:{sample['category']}:{sample['difficulty']}"
            by_category[key]["judged"] += 1
            by_category[key]["kept" if judge["score"] >= 3 else "rejected"] += 1
        return {
            "score_distribution": dict(scores),
            "by_category_and_difficulty": {key: dict(value) for key, value in by_category.items()},
        }

    async def finish_generation(self) -> None:
        """Optional categories complete before either subset is exported."""

    def reference(self, sample: dict) -> dict:
        return self.corpus.evidence(self.group_lookup[sample["group_id"]])

    def require_generation_complete(self) -> None:
        """Require completed probes before accepting an empty supported-slot allocation."""
        for group in self.groups:
            state = self.state(group)
            probes_done = all(category in state["probes"] for category in CATEGORIES[group["content_type"]])
            slots_done = all(
                state["slots"].get(f"{category}:{difficulty}", {}).get("done")
                for category, difficulties in self.generation_slots(group, state).items()
                for difficulty in difficulties
            )
            if not state.get("blocked_evidence") and not (probes_done and slots_done):
                raise ValueError("Generation is incomplete; run generate/all before judge")

    async def run(self, stage: str = "all") -> dict:
        """Generate/upload raw, then judge/upload filtered, with durable boundaries."""
        try:
            by_source: dict[str, list[dict]] = defaultdict(list)
            for group in self.groups:
                by_source[group["source_id"]].append(group)
            workers = self.settings["generation"]["source_workers"]
            if stage in ("all", "generate"):
                semaphore = asyncio.Semaphore(workers)
                tasks = [asyncio.create_task(self.generate_source(groups, semaphore)) for groups in by_source.values()]
                await self._await_tasks(tasks)
                await self.finish_generation()
            else:
                self.require_generation_complete()
            report = {
                "run_id": self.run_id,
                "coverage": self.coverage_report(),
                "budget": budget(self.groups, self.settings),
            }
            size = self.settings["publishing"]["shard_size"]
            report["raw"] = write_shards(self.accepted(), self.output / "exports/raw", size)
            save_json(self.output / "raw_report.json", report)
            self.progress.advance("upload_raw_started")
            report["raw_upload"] = self.publisher.publish("raw", report)
            self.progress.advance("upload_raw_completed")
            if stage in ("all", "judge"):
                semaphore = asyncio.Semaphore(workers)
                # Bound task creation as well as active requests; large runs do not queue every sample's evidence.
                tasks: list[asyncio.Task] = []
                for sample in self.accepted():
                    tasks.append(asyncio.create_task(self.judge_one(sample, semaphore)))
                    if len(tasks) >= workers * 4:
                        await self._await_tasks(tasks)
                        tasks = []
                await self._await_tasks(tasks)
                report["filtered"] = write_shards(self.filtered(), self.output / "exports/filtered", size)
                report["judging"] = self.judge_report()
                self.progress.advance("upload_filtered_started")
                report["filtered_upload"] = self.publisher.publish("filtered", report)
                self.progress.advance("upload_filtered_completed")
            report["facade_calls_this_process"] = dict(self.caller.counts)
            report["facade_call_history"] = self.caller.summary()
            save_json(self.output / "report.json", report)
            return report
        finally:
            save_json(self.output / "progress.json", dict(self.progress.counts))
            save_json(self.output / "calls_this_process.json", dict(self.caller.counts))
            self.progress.close()
            self.duplicates.close()

    async def _await_tasks(self, tasks: list[asyncio.Task]) -> None:
        try:
            await asyncio.gather(*tasks)
        except BaseException:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise
