# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import asyncio
import itertools
import json
import os
from collections.abc import Iterator
from copy import deepcopy
from pathlib import Path
from typing import Any

from jobs.agro_synth import models, publishing, runner
from jobs.agro_synth.clarification import selection as clarification_selection
from jobs.agro_synth.clarification.job import ClarificationJob, chunk_counts
from jobs.agro_synth.everyday import job as everyday
from jobs.agro_synth.inputs import budget as original_budget
from jobs.agro_synth.policy import CATEGORIES, digest, read_json
from jobs.agro_synth.preparation import build as preparation_build
from jobs.agro_synth.preparation import exports
from jobs.agro_synth.preparation.corpus import PreparedCorpus, generation_corpus
from jobs.agro_synth.revisions import heuristics_v2, validation
from jobs.agro_synth.sauron.judge_continue import (
    ContinuingJudgeJob,
    JudgeOnlyBackend,
    check_semantic_calibration,
    constrained_settings,
)
from jobs.agro_synth.sauron.resume import upgrade_template_binding
from jobs.agro_synth.turns import native, pipeline, prompts, reasoning
from jobs.agro_synth.turns.selection import structured_candidates

original_dataset_card = publishing.dataset_card
original_fingerprint = runner.code_fingerprint


def dataset_card(run_id: str, filtered: bool) -> str:
    card = original_dataset_card(run_id, filtered).replace(
        "conversation category, difficulty and evidence anchors.",
        "conversation category and difficulty. Needed source excerpts and tables appear in the user messages.",
    )
    return exports.with_features(
        card
        + "\nUser and assistant turns were generated in separate native DataDesigner columns.\nAssistant-answer generation produces training thinking; the post-dialogue editor uses low thinking internally. Probe, user and judge passes keep thinking off. `assistant_reasoning` stores training reasoning separately, with a zero-based `message_index` pointing to its assistant message.\n`assistant_reasoning_raw` preserves provider traces; `assistant_reasoning_edits` records exact before/after edits. Invalid edits retain raw traces without derived training reasoning. Source evidence also grounds assistant passes; private simulation plans and undisclosed user facts remain excluded. Reasoning is excluded from later conversation inputs. Judge scores evaluate\nthe conversation messages; the captured reasoning is not included in that judge input.\n",
        filtered,
    )


def options() -> tuple[bool, int]:
    thinking = os.environ.get("AGRO_ASSISTANT_THINKING", "1").lower()
    if thinking not in {"0", "1", "false", "true"}:
        raise ValueError("AGRO_ASSISTANT_THINKING must be 0/1 or false/true")
    limit = int(os.environ.get("AGRO_MAX_USER_TURNS", "4"))
    if limit < 1:
        raise ValueError("AGRO_MAX_USER_TURNS must be positive")
    return thinking in {"1", "true"}, limit


def call_budget(groups: list[dict], settings: dict | None = None) -> dict:
    """Retain logical slot counts for resume/progress; expose the actual pass-call bounds."""
    report = original_budget(groups)
    selected = structured_candidates(groups)
    for row in report["rows"]:
        if row["content_type"] == "structured":
            count = sum(
                group["group_id"] in selected and group["mode"] == row["mode"]
                for group in groups
                if group["content_type"] == "structured"
            )
            row["probing_calls"] = count * len(CATEGORIES["structured"])
            row["generation_calls"] = count
            row["judge_calls_maximum"] = count
            row["total_calls_maximum"] = row["probing_calls"] + 2 * count
    for key in report["totals"]:
        report["totals"][key] = sum(row[key] for row in report["rows"])
    thinking, limit = options()
    editing = thinking and (settings or {}).get("reasoning_editing", {}).get("enabled", False)
    for row in [*report["rows"], report["totals"]]:
        samples, probes, judges = row["generation_calls"], row["probing_calls"], row["judge_calls_maximum"]
        row.update(
            generation_samples=samples,
            user_pass_calls_one_turn=samples,
            assistant_pass_calls_one_turn=samples,
            generation_pass_calls_one_turn=2 * samples,
            generation_pass_calls_maximum=2 * limit * samples,
            total_calls_one_turn=probes + 2 * samples + judges,
            total_calls_maximum=probes + 2 * limit * samples + judges,
            generation_and_probe_completion_ceiling=(probes + 2 * limit * samples) * (native.MAX_CORRECTIONS + 1),
        )
    report["notes"] += [
        "generation_calls remains the number of logical sample slots; use generation_pass_calls_* for actual user/assistant requests.",
        f"Each complete exchange uses one user pass and one assistant pass. The user stage chooses 1–{limit} exchanges only where supported.",
        "One-turn counts assume each planned sample is supported. Judges evaluate the completed sample once, not once per turn.",
        "The completion ceiling includes native format corrections for generation/probing; outer slot and judge retries are additional.",
    ]
    report["clarification"] = clarification_selection.budget(settings or {}, chunk_counts(groups))
    report["everyday_farming"] = everyday.budget(groups, settings or {})
    for row in [*report["rows"], report["totals"]]:
        one = row["generation_samples"] if editing else 0
        maximum = limit * one
        row["reasoning_edit_calls_one_turn"] = one
        row["reasoning_edit_calls_maximum"] = maximum
        row["total_calls_one_turn"] += one
        row["total_calls_maximum"] += maximum
        row["generation_and_probe_completion_ceiling"] += maximum * (native.MAX_CORRECTIONS + 1)
    for name in ("clarification", "everyday_farming"):
        row = report[name]
        edits = row["assistant_calls_maximum"] if editing else 0
        row["reasoning_edit_calls_maximum"] = edits
        row["total_calls_maximum"] += edits
    report["notes"].append(
        "Reasoning editing adds at most one low-thinking review per nonempty assistant trace, with a 32768-token output budget. Traces without matching keyword sentences use a local unchanged decision and no provider call. No edits run with assistant thinking disabled."
    )
    report["all_categories_calls_maximum"] = (
        report["totals"]["total_calls_maximum"]
        + report["clarification"]["total_calls_maximum"]
        + report["everyday_farming"]["total_calls_maximum"]
    )
    return report


class TurnBackend(JudgeOnlyBackend):
    """Keep probing/judging and split each generation slot into alternating native passes."""

    def __init__(self, settings: dict) -> None:
        effective = deepcopy(settings)
        for role in ("probe", "generation", "judge"):
            effective["models"][role].setdefault("extra_body", {}).setdefault("chat_template_kwargs", {})[
                "enable_thinking"
            ] = False
        # Generation defaults off; only the assistant's individual request overrides it.
        super().__init__(constrained_settings(effective))
        self.assistant_thinking, self.max_user_turns = options()
        self.reasoning_edits_enabled = settings.get("reasoning_editing", {}).get("enabled", False)
        if type(self.reasoning_edits_enabled) is not bool:
            raise ValueError("reasoning_editing.enabled must be boolean")
        self.identity = {
            **self.identity,
            "conversation_protocol": "separate_turns_v1",
            "assistant_reference_policy": prompts.REFERENCE_POLICY,
            "reasoning_edit_policy": reasoning.policy(self),
            "assistant_thinking": self.assistant_thinking,
            "max_user_turns": self.max_user_turns,
        }
        self.turn_root: Path | None = None
        self.turn_progress: Any = None

    async def complete(self, role: str, prompt: str) -> str:
        if role == "judge":
            return await super().complete(role, prompt)
        if role == "probe":
            if self.turn_root is None:
                raise ValueError("Set the turn checkpoint directory before probing")
            result = await native.run(
                self.models[role],
                role,
                prompt,
                self.settings["models"][role],
                self.identity,
                self.encoder,
                self.turn_root / "passes",
                thinking=False,
                max_user_turns=self.max_user_turns,
            )
            return (
                json.dumps(result["content"], ensure_ascii=False)
                if result["valid"]
                else result.get("raw_response") or ""
            )
        if role != "generation":
            raise ValueError(f"Unknown model role: {role}")
        request = json.loads(prompt)
        if request.get("protocol") != "separate_turns_v1":
            raise ValueError("Expected a separate-turn generation request")
        return await pipeline.generate(self, request)


class TurnJob(ContinuingJudgeJob):
    def __init__(
        self,
        corpus: runner.Corpus,
        groups: list[dict],
        settings: dict,
        output: Path,
        backend: Any,
        identity: dict,
        **kwargs: Any,
    ) -> None:
        if (output / "binding.json").exists():
            upgrade_template_binding(output, runner.code_fingerprint(), corpus.fingerprint, settings, identity, groups)
        super().__init__(corpus, groups, settings, output, backend, identity, **kwargs)
        if isinstance(self.caller.backend, TurnBackend):
            self.caller.backend.turn_root = self.output / "turn_generation"
            self.caller.backend.turn_progress = self.progress
        self._calibration: asyncio.Task[None] | None = None
        self.clarification = ClarificationJob(self)
        self.everyday = everyday.EverydayJob(self)
        bound = self.clarification.report()["budget"]
        stages = {
            "clarification_probe": bound["probe_calls_maximum"],
            "clarification_blueprint": bound["blueprint_calls_maximum"],
            "clarification_overlap": bound["topic_overlap_calls_maximum"],
            "clarification_user_pass": bound["user_calls_maximum"],
            "clarification_assistant_pass": bound["assistant_calls_maximum"],
        }
        everyday_bound = self.everyday.report()["budget"]
        stages.update(
            {
                "everyday_probe": everyday_bound["probe_calls_maximum"],
                "everyday_blueprint": everyday_bound["blueprint_calls_maximum"],
                "everyday_user_pass": everyday_bound["user_calls_maximum"],
                "everyday_assistant_pass": everyday_bound["assistant_calls_maximum"],
            }
        )
        self.progress.totals.update(stages)
        self.progress.totals["judge"] += bound["judge_calls_maximum"]
        self.progress.totals["judge"] += everyday_bound["judge_calls_maximum"]
        if self.progress.view is not None:
            for stage in ("user_pass", "assistant_pass", "reasoning_edit"):
                self.progress.tasks[stage] = self.progress.view.add_task(stage, total=None)
            for stage, count in stages.items():
                self.progress.tasks[stage] = self.progress.view.add_task(stage, total=count)
            self.progress.view.update(self.progress.tasks["judge"], total=self.progress.totals["judge"])

    def structured_selection(self) -> set[str]:
        if not hasattr(self, "_structured_candidates"):
            preserved = {
                group["group_id"]
                for group in self.groups
                if group["content_type"] == "structured" and "ordinary_allocation" in self.state(group)
            }
            self._structured_candidates = structured_candidates(self.groups) | preserved
        return self._structured_candidates

    async def generate_group(self, group: dict, history: dict[str, dict]) -> None:
        if group["content_type"] == "structured" and group["group_id"] not in self.structured_selection():
            state = self.state(group)
            state["ordinary_excluded_by_capacity"] = True
            for category in CATEGORIES["structured"]:
                state["probes"].setdefault(category, {"topics": [], "excluded_by_capacity": True})
            self.save(state)
            return
        await super().generate_group(group, history)

    def generation_slots(self, group: dict, state: dict) -> dict:
        if group["content_type"] != "structured":
            return super().generation_slots(group, state)
        if group["group_id"] not in self.structured_selection():
            return {}
        if not all(category in state["probes"] for category in CATEGORIES["structured"]):
            return {}
        if "ordinary_allocation" not in state:
            candidates = []
            for category, difficulties in CATEGORIES["structured"].items():
                topics = state["probes"].get(category, {}).get("topics", [])
                for difficulty in difficulties:
                    if any(difficulty in topic.get("supported_difficulties", ["normal", "easy"]) for topic in topics):
                        candidates.append((category, difficulty))
            chosen = candidates[int(digest(group["group_id"])[:16], 16) % len(candidates)] if candidates else None
            state["ordinary_allocation"] = {chosen[0]: [chosen[1]]} if chosen else {}
            self.save(state)
        return state["ordinary_allocation"]

    def heuristic_survivors(self) -> Iterator[dict]:
        from jobs.agro_synth.delivery_audit import validate_row

        for sample in itertools.chain(super().accepted(), self.clarification.accepted(), self.everyday.accepted()):
            if isinstance(self.corpus, PreparedCorpus):
                sample = self.corpus.export_metadata(sample)
                validate_row(sample, self.corpus.catalog)
                yield sample
            else:
                yield sample

    def accepted(self) -> Iterator[dict]:
        retained = getattr(self, "_semantic_keep", None)
        for sample in self.heuristic_survivors():
            if retained is None or sample["sample_id"] in retained:
                yield sample

    async def deduplicate(self) -> None:
        from jobs.agro_synth import semantic_dedup

        self.semantic_report = await semantic_dedup.run(
            list(self.heuristic_survivors()), self.settings, self.output / "semantic_dedup"
        )
        self._semantic_keep = set(self.semantic_report["retained_sample_ids"])

    def filtered(self) -> Iterator[dict]:
        from jobs.agro_synth.delivery_audit import validate_row
        from jobs.agro_synth.turns.selection import balanced

        rows = [{**sample, "nota_validador": sample["judge"]["score"]} for sample in super().filtered()]
        if self.settings["publishing"].get("balance_pools", True) and {
            group["content_type"] for group in self.groups
        } == set(CATEGORIES):
            rows, self.balance_report = balanced(rows)
        for row in rows:
            if isinstance(self.corpus, PreparedCorpus):
                validate_row(row, self.corpus.catalog)
            yield row

    async def generate_source(self, groups: list[dict], semaphore: Any) -> None:
        """Share topic avoidance across files while retaining source-local generation order."""
        async with semaphore:
            if not hasattr(self, "_shared_history"):
                self._shared_history = {}
                for prior_group in self.groups:
                    for key, slot in self.state(prior_group)["slots"].items():
                        category, difficulty = key.split(":")
                        for attempt in slot["attempts"]:
                            if attempt["status"] != "pending":
                                self._shared_history[attempt["sample_id"]] = self.history_entry(
                                    attempt, prior_group, category, difficulty
                                )
            for group in groups:
                await self.generate_group(group, self._shared_history)
            self.progress.advance("sources")

    def relevant_history(self, history: dict[str, dict], group: dict) -> list[dict]:
        from jobs.agro_synth.clarification.topics import normalized

        overlaps = super().relevant_history(history, group)
        seen = {item["sample_id"] for item in overlaps}
        source_words = set(normalized("\n".join(self.corpus.text(key) for key in group["chunk_ids"])).split())
        related = []
        for item in history.values():
            words = {word for word in normalized(item["topic"]).split() if len(word) > 3}
            if item["sample_id"] not in seen and (
                (len(words) >= 3 and words <= source_words)
                or (item.get("concept_key") and set(normalized(item["concept_key"]).split()) <= source_words)
            ):
                related.append(item)
        return overlaps + related[-24:]

    def history_entry(self, attempt: dict, group: dict, category: str, difficulty: str) -> dict:
        entry = super().history_entry(attempt, group, category, difficulty)
        entry["concept_key"] = attempt["topic"].get("concept_key")
        sample = attempt.get("sample") or {}
        if sample.get("user_questions"):
            # Full tables remain in the actual conversation. Avoidance history needs
            # the covered questions, not repeated copies of their visible source data.
            entry["questions"] = "\n".join(sample["user_questions"])
        if sample.get("answer_summary_is_excerpt"):
            entry["answer_summary_is_excerpt"] = True
        return entry

    def coverage_report(self) -> dict:
        report = super().coverage_report()
        selected = self.structured_selection()
        unsupported = [
            group
            for group in self.groups
            if group["group_id"] in selected and self.state(group).get("ordinary_allocation") == {}
        ]
        for group in unsupported:
            report["counts"]["planned_slots"] = report["counts"].get("planned_slots", 0) + 1
            report["counts"]["unfilled_slots"] = report["counts"].get("unfilled_slots", 0) + 1
            report["failures"].append(
                {
                    "group_id": group["group_id"],
                    "category": None,
                    "difficulty": None,
                    "reason": "no_supported_structured_task",
                }
            )

        report["separate_turn_generation"] = native.summary(self.output / "turn_generation/passes")
        report["generation_call_budget"] = call_budget(self.groups, self.settings)["totals"]
        report["complete_call_budget"] = call_budget(self.groups, self.settings)
        report["clarification"] = self.clarification.report()
        report["everyday_farming"] = self.everyday.report()
        if hasattr(self, "semantic_report"):
            report["semantic_dedup"] = self.semantic_report
        target = report["clarification"]["budget"]["planned_conversations"]
        filled = len(self.clarification.accepted())
        report["counts"]["planned_slots"] = report["counts"].get("planned_slots", 0) + target
        report["counts"]["filled_slots"] = report["counts"].get("filled_slots", 0) + filled
        report["counts"]["unfilled_slots"] = report["counts"].get("unfilled_slots", 0) + target - filled
        # Topic caps are not quotas: unused capacity is not a failed sample slot.
        target = report["everyday_farming"]["supported_topics"]
        filled = report["everyday_farming"]["accepted"]
        report["counts"]["planned_slots"] += target
        report["counts"]["filled_slots"] += filled
        report["counts"]["unfilled_slots"] += target - filled
        return report

    async def finish_generation(self) -> None:
        await self.clarification.run()
        await self.everyday.run()
        await self.deduplicate()

    def reference(self, sample: dict) -> dict:
        evidence = super().reference(sample)
        if sample.get("category") == "clarification":
            state = read_json(self.clarification.root / "states" / (sample["group_id"] + ".json"))
            evidence["private_user_simulation_plan"] = state["blueprint"]
            evidence["private_plan_scope"] = (
                "Check user-fact consistency and disclosure only. These facts are never assistant-available input until disclosed in the visible conversation."
            )
        elif sample.get("category") == "everyday_farming":
            state = read_json(self.everyday.root / "states" / (sample["group_id"] + ".json"))
            conversation = next(
                c for c in state["conversations"] if c.get("sample", {}).get("sample_id") == sample["sample_id"]
            )
            evidence["private_user_simulation_plan"] = conversation["blueprint_result"]["content"]
            evidence["private_plan_scope"] = (
                "Check natural user behavior and stable user circumstances only. This plan is not assistant input, "
                "a worked answer or an additional scientific authority. Only visible messages supply user facts."
            )
        return evidence

    async def judge_one(self, sample: dict, semaphore: asyncio.Semaphore) -> None:
        # The runner schedules grading only after raw publication. Concurrent workers
        # share one calibration result, including any failure, before the first new grade.
        if not self.judgment_path(sample).exists():
            if self._calibration is None:
                self._calibration = asyncio.create_task(check_semantic_calibration(self.caller.backend, self.output))
            await self._calibration
        await super().judge_one(sample, semaphore)

    async def run(self, stage: str) -> dict:
        if stage == "judge":
            self.require_generation_complete()
            if self.everyday.groups:
                path = self.everyday.root / "plan.json"
                if not path.exists() or not read_json(path)["complete"]:
                    raise ValueError("Complete everyday farming generation before running judge-only")
        if stage == "judge" and self.clarification.policy["enabled"]:
            path = self.clarification.root / "plan.json"
            if not path.exists() or not read_json(path)["complete"]:
                raise ValueError("Complete clarification generation before running judge-only")
        if stage == "judge":
            await self.deduplicate()
        report = await super().run(stage)
        if hasattr(self, "balance_report"):
            from jobs.agro_synth.policy import save_json

            report["balanced_selection"] = self.balance_report
            save_json(self.output / "balanced_selection.json", self.balance_report)
            save_json(self.output / "report.json", report)
        return report


def fingerprint() -> str:
    return digest(
        {
            "base": original_fingerprint(),
            "validation": {
                p.name: p.read_text() for p in sorted((Path(__file__).parents[1] / "revisions").glob("*.py"))
            },
            "preparation": {
                p.name: p.read_text()
                for p in sorted(Path(preparation_build.__file__).parent.glob("*.py"))
                if p.name
                in {
                    "build.py",
                    "tables.py",
                    "quotes.py",
                    "corpus.py",
                    "exports.py",
                    "privacy.py",
                    "rechunk.py",
                    "rechunk_manifest.py",
                }
            },
            "export_schema": read_json(exports.SCHEMA),
            "turns": {path.name: path.read_text() for path in sorted(Path(__file__).parent.glob("*.py"))},
            "clarification": {
                p.name: p.read_text() for p in sorted((Path(__file__).parents[1] / "clarification").glob("*.py"))
            },
            "everyday_farming": {
                p.name: p.read_text()
                for p in sorted((Path(__file__).parents[1] / "everyday").glob("*"))
                if p.suffix in {".py", ".json"}
            },
        }
    )


def install() -> None:
    runner.write_shards = exports.write_shards
    runner.check_sample = heuristics_v2.check_sample
    runner.partition_topics = prompts.partition_supported_topics
    runner.probe_prompt = prompts.probe_task
    runner.generation_prompt = prompts.generation_request
    runner.DuplicateIndex = validation.DuplicateIndex
    runner.Caller = validation.Caller
    runner.code_fingerprint = fingerprint
    runner.budget = call_budget
    runner.Job = TurnJob
    models.parse_json_response = validation.parse_json_response
    models.DataDesignerBackend = TurnBackend
    publishing.dataset_card = dataset_card


def main() -> None:
    from jobs.agro_synth import __main__ as cli

    install()
    cli.Corpus = generation_corpus
    cli.budget = call_budget
    cli.main()


if __name__ == "__main__":
    main()
