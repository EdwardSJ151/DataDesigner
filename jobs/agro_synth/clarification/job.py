# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from collections import Counter
from typing import Any

from jobs.agro_synth.clarification import dialogue, prompts, selection, topics
from jobs.agro_synth.policy import digest, read_json, save_json
from jobs.agro_synth.revisions.heuristics_v2 import check_sample, partition_topics
from jobs.agro_synth.turns import native


def chunk_counts(groups: list[dict]) -> dict[str, int]:
    return {
        pool: len({key for g in groups if g["content_type"] == pool for key in g["chunk_ids"]})
        for pool in selection.POOLS
    }


class ClarificationJob:
    """A bounded category after ordinary probing; use the same inputs and native DD columns."""

    def __init__(self, job: Any) -> None:
        self.job = job
        self.root = job.output / "clarification"
        self.policy = selection.settings(job.settings, chunk_counts(job.groups))

    def states(self) -> list[dict]:
        return [read_json(path) for path in sorted((self.root / "states").glob("*.json"))]

    def accepted(self) -> list[dict]:
        return [state["sample"] for state in self.states() if state.get("status") == "accepted"]

    def report(self) -> dict:
        states = self.states()
        by_pool = {
            pool: Counter(s.get("status", "pending") for s in states if s["group"]["content_type"] == pool)
            for pool in selection.POOLS
        }
        return {
            "budget": selection.budget(self.job.settings, chunk_counts(self.job.groups)),
            "by_pool": {pool: dict(counts) for pool, counts in by_pool.items()},
            "unfilled": {
                pool: self.policy["pool_targets"][pool] - counts["accepted"] for pool, counts in by_pool.items()
            }
            if self.policy["enabled"]
            else {},
            "probe_calls": sum("probe_result" in s for s in states),
            "blueprint_calls": sum("blueprint_result" in s for s in states),
            "overlap_calls": sum("overlap_result" in s for s in states),
        }

    async def stage(self, kind: str, task: str, *, column_config: Any = None) -> dict:
        backend = self.job.caller.backend
        role = "probe" if kind in {"clarification_probe", "clarification_overlap"} else "generation"
        config = column_config or (prompts.probe_column() if kind == "clarification_probe" else prompts.column(kind))
        result = await native.run(
            backend.models[role],
            kind,
            task,
            backend.settings["models"][role],
            backend.identity,
            backend.encoder,
            backend.turn_root / "passes",
            thinking=False,
            max_user_turns=self.policy["max_exchanges"],
            column_config=config,
        )
        self.job.progress.advance(kind)
        return result

    async def run(self) -> None:
        if not self.policy["enabled"]:
            return
        ledger = topics.ordinary_probes(self.job)
        binding = {
            "run": self.job.run_id,
            "groups": sorted(g["group_id"] for g in self.job.groups),
            "policy": self.policy,
            "ordinary_topics": digest(sorted(ledger.entries)),
        }
        path = self.root / "plan.json"
        if path.exists() and read_json(path)["binding"] != binding:
            raise ValueError("Clarification inputs/probe targets changed; use a new run directory")
        plan = read_json(path) if path.exists() else {"binding": binding, "complete": False}
        if plan["complete"]:
            return
        save_json(path, plan)
        for state in self.states():
            if state.get("reserved"):
                ledger.add(state["group"], "clarification", state["topic"], goal=state["blueprint"]["goal"])
        ranked = selection.ranked_candidates(self.job.corpus, self.job.groups)
        for pool in selection.POOLS:
            target = self.policy["pool_targets"][pool]
            for candidate in ranked[pool]:
                group = candidate["group"]
                location = self.root / "states" / (group["group_id"] + ".json")
                state = read_json(location) if location.exists() else None
                if state and state.get("status") != "pending":
                    continue
                previous = self.states()
                own = [s for s in previous if s["group"]["content_type"] == pool]
                if state is None and (
                    sum("blueprint_result" in s for s in own) >= target
                    or sum("probe_result" in s for s in own) >= 2 * target
                    or sum("probe_result" in s for s in previous) >= self.policy["max_probe_calls"]
                ):
                    break
                if state is None:
                    state = {"group": group, "status": "pending", "ranking_features": candidate["ranking_features"]}
                    save_json(location, state)
                try:
                    await self.candidate(state, location, ledger)
                except ValueError as exc:
                    state.update(status="rejected", reason=str(exc))
                    save_json(location, state)
        plan["complete"] = True
        save_json(path, plan)
        save_json(self.root / "report.json", self.report())

    async def candidate(self, state: dict, path: Any, ledger: topics.TopicLedger) -> None:
        group = state["group"]
        evidence = self.job.corpus.evidence(group)
        reserved = ledger.relevant(group, evidence)
        if "probe_result" not in state:
            state["probe_result"] = await self.stage(
                "clarification_probe",
                prompts.probe_task(group, evidence, reserved),
                column_config=prompts.probe_column(evidence),
            )
            save_json(path, state)
        probe = state["probe_result"]
        if not probe["valid"]:
            raise ValueError("Clarification probe returned invalid output")
        if "topic" not in state:
            supported, rejected = partition_topics(probe["content"], evidence)
            supported = [
                t
                for t in supported
                if isinstance(t.get("clarification_need"), str)
                and t["clarification_need"].strip()
                and not ledger.exact_conflict(t["topic"], reserved)
            ]
            state["rejected_probe_topics"] = rejected
            if not supported:
                state.update(status="unsupported", reason="No distinct supported clarification target")
                save_json(path, state)
                return
            state["topic"] = supported[0]
            save_json(path, state)
        if "blueprint_result" not in state:
            state["blueprint_result"] = await self.stage(
                "clarification_blueprint",
                prompts.blueprint_task(
                    state["topic"],
                    evidence,
                    reserved,
                    self.job.settings["generation"]["language"],
                    self.policy["max_exchanges"],
                ),
            )
            save_json(path, state)
        result = state["blueprint_result"]
        if not result["valid"]:
            raise ValueError("Clarification blueprint returned invalid output")
        blueprint = result["content"]
        if blueprint.get("unsupported"):
            state.update(status="unsupported", reason=blueprint.get("reason") or "Unsupported clarification plan")
            save_json(path, state)
            return
        if not all(
            isinstance(blueprint.get(field), str) and blueprint[field].strip()
            for field in ("goal", "essential_uncertainty", "user_behavior", "completion_condition")
        ):
            raise ValueError("Clarification blueprint is missing its goal or disclosure procedure")
        state["blueprint"] = blueprint
        if not state.get("reserved"):
            if ledger.exact_conflict(blueprint["goal"], reserved):
                state.update(status="topic_overlap", reason="Blueprint duplicates a reserved direct topic")
                save_json(path, state)
                return
            if "overlap_result" not in state:
                state["overlap_result"] = await self.stage(
                    "clarification_overlap", prompts.overlap_task(blueprint, state["topic"], evidence, reserved)
                )
                save_json(path, state)
            audit = state["overlap_result"]
            if not audit["valid"] or not all(
                audit["content"][k] is True
                for k in ("distinct", "supported", "genuine_information_need", "consistent_user_facts")
            ):
                state.update(
                    status="topic_overlap_or_unsupported",
                    reason=audit.get("content", {}).get("reason", audit.get("error")),
                )
                save_json(path, state)
                return
            state["reserved"] = True
            save_json(path, state)
            ledger.add(group, "clarification", state["topic"], goal=blueprint["goal"])
        sample = await dialogue.generate(
            self.job.caller.backend,
            blueprint,
            evidence,
            self.job.settings["generation"]["language"],
            self.policy["max_exchanges"],
        )
        sample.update(
            sample_id=digest({"clarification": group["group_id"]})[:32],
            group_id=group["group_id"],
            source_id=group["source_id"],
            content_type=group["content_type"],
            mode=group["mode"],
            chunk_ids=group["chunk_ids"],
            evidence_chunk_ids=[c["chunk_id"] for c in evidence["chunks"]],
            category="clarification",
            difficulty=None,
            topic=state["topic"],
            source_release=self.job.corpus.manifest.get("source_release"),
            clarification_plan_id=digest(blueprint),
        )
        errors = check_sample(sample, evidence, "clarification", self.job.settings["heuristics"])
        if not errors:
            errors += self.job.duplicates.check_and_add(
                sample, group["history_chunk_ids"], self.job.settings["heuristics"]["near_question_edit_distance"]
            )
        state.update(sample=sample, heuristic_errors=errors, status="rejected" if errors else "accepted")
        save_json(path, state)
        self.job.progress.advance("clarification_reject" if errors else "clarification_accept")
