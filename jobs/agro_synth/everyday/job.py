# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from jobs.agro_synth.clarification import dialogue
from jobs.agro_synth.clarification.topics import TopicLedger
from jobs.agro_synth.everyday import prompts
from jobs.agro_synth.policy import digest, read_json, save_json
from jobs.agro_synth.revisions.heuristics_v2 import check_sample, partition_topics
from jobs.agro_synth.turns import native

SOURCES = Path(__file__).with_name("sources.json")


def history_entry(conversation: dict) -> dict:
    sample = conversation.get("sample", {})
    return {
        "topic": conversation["topic"]["topic"],
        "questions": sample.get("user_questions", []),
        "answer_excerpts_for_avoidance_only": [
            m["content"][:600] for m in sample.get("messages", []) if m["role"] == "assistant"
        ],
    }


def settings(config: dict) -> dict:
    policy = {
        "enabled": True,
        "single_topics": 3,
        "batch_topics": 5,
        "max_exchanges": 10,
        **config.get("everyday_farming", {}),
    }
    if type(policy["enabled"]) is not bool:
        raise ValueError("everyday_farming.enabled must be boolean")
    for key, maximum in (("single_topics", 3), ("batch_topics", 5), ("max_exchanges", 10)):
        if type(policy[key]) is not int or not 1 <= policy[key] <= maximum:
            raise ValueError(f"everyday_farming.{key} must be an integer from 1 to {maximum}")
    return policy


def eligible(groups: list[dict]) -> list[dict]:
    ids = {source["source_id"] for source in read_json(SOURCES)["sources"]}
    return [
        g
        for g in groups
        if g["source_id"] in ids and g["content_type"] in {"prose", "mixed"} and g["mode"] in {"single", "bundle_3"}
    ]


def budget(groups: list[dict], config: dict) -> dict:
    policy = settings(config)
    selected = eligible(groups) if policy["enabled"] else []
    samples = sum(policy["single_topics"] if g["mode"] == "single" else policy["batch_topics"] for g in selected)
    # A done=true request after an early finish fits within the exchange ceiling;
    # at the ceiling the dialogue stops without an extra user request.
    user = samples * policy["max_exchanges"]
    assistant = samples * policy["max_exchanges"]
    return {
        "groups": len(selected),
        "planned_conversations_maximum": samples,
        "probe_calls_maximum": len(selected),
        "blueprint_calls_maximum": samples,
        "user_calls_maximum": user,
        "assistant_calls_maximum": assistant,
        "judge_calls_maximum": samples,
        "total_calls_maximum": len(selected) + samples * 2 + user + assistant,
        "note": "Topic caps, not quotas; native format corrections and transport retries are additional.",
    }


class EverydayJob:
    """A source-restricted optional category using native DD columns and shared rollout."""

    def __init__(self, job: Any) -> None:
        self.job = job
        self.root = job.output / "everyday_farming"
        self.policy = settings(job.settings)
        self.groups = eligible(job.groups) if self.policy["enabled"] else []

    def states(self) -> list[dict]:
        return [read_json(p) for p in sorted((self.root / "states").glob("*.json"))]

    def accepted(self) -> list[dict]:
        return [
            s["sample"]
            for state in self.states()
            for s in state.get("conversations", [])
            if s.get("status") == "accepted"
        ]

    def report(self) -> dict:
        states = self.states()
        return {
            "budget": budget(self.job.groups, self.job.settings),
            "groups_complete": sum(s.get("complete", False) for s in states),
            "supported_topics": sum(len(s.get("topics", [])) for s in states),
            "invalid_probes": sum(not s["probe_result"]["valid"] for s in states if "probe_result" in s),
            "groups_without_supported_topics": sum(s.get("complete", False) and not s.get("topics") for s in states),
            "topics": dict(Counter(s["status"] for state in states for s in state.get("conversations", []))),
            "accepted": len(self.accepted()),
        }

    async def stage(self, kind: str, task: str, column: Any) -> dict:
        backend = self.job.caller.backend
        role = "probe" if kind == "everyday_probe" else "generation"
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
            column_config=column,
        )
        self.job.progress.advance(kind)
        return result

    async def run(self) -> None:
        if not self.groups:
            return
        binding = {
            "groups": [g["group_id"] for g in self.groups],
            "policy": self.policy,
            "sources": digest(read_json(SOURCES)),
            "run": self.job.run_id,
        }
        path = self.root / "plan.json"
        if path.exists() and read_json(path)["binding"] != binding:
            raise ValueError("Everyday selection changed; use a new run directory")
        save_json(path, {"binding": binding, "complete": False})
        ledger = TopicLedger()
        for state in self.states():
            for conversation in state.get("conversations", []):
                if conversation.get("status") != "pending":
                    ledger.add(state["group"], "everyday_farming", conversation["topic"])
        for group in self.groups:
            location = self.root / "states" / f"{group['group_id']}.json"
            state = read_json(location) if location.exists() else {"group": group, "conversations": []}
            if state.get("complete"):
                continue
            evidence = self.job.corpus.evidence(group)
            history = ledger.relevant(group, evidence)
            # Share prior user questions throughout a document, including single/batch reuse.
            history += [
                history_entry(c)
                for old in self.states()
                if old["group"]["source_id"] == group["source_id"]
                for c in old.get("conversations", [])
                if c.get("status") != "pending"
            ]
            limit = self.policy["single_topics"] if group["mode"] == "single" else self.policy["batch_topics"]
            if "probe_result" not in state:
                state["probe_result"] = await self.stage(
                    "everyday_probe",
                    prompts.probe_task(group, evidence, history, limit),
                    prompts.probe_column(evidence, limit),
                )
                save_json(location, state)
            if "topics" not in state:
                result = state["probe_result"]
                accepted, rejected = partition_topics(result["content"], evidence) if result["valid"] else ([], [])
                state.update(topics=accepted[:limit], rejected_probe_topics=rejected)
                save_json(location, state)
            for index, topic in enumerate(state["topics"]):
                if index < len(state["conversations"]) and state["conversations"][index].get("status") != "pending":
                    continue
                if index == len(state["conversations"]):
                    state["conversations"].append({"topic": topic, "status": "pending"})
                conversation = state["conversations"][index]
                if ledger.exact_conflict(topic["topic"], history):
                    conversation.update(status="topic_overlap")
                    save_json(location, state)
                    continue
                if "blueprint_result" not in conversation:
                    conversation["blueprint_result"] = await self.stage(
                        "everyday_blueprint",
                        prompts.blueprint_task(
                            topic,
                            evidence,
                            history,
                            self.job.settings["generation"]["language"],
                            self.policy["max_exchanges"],
                        ),
                        prompts.column("everyday_blueprint"),
                    )
                    save_json(location, state)
                result = conversation["blueprint_result"]
                if not result["valid"] or result["content"].get("unsupported"):
                    conversation.update(status="unsupported" if result["valid"] else "invalid_blueprint")
                else:
                    blueprint = result["content"]
                    sample = await dialogue.generate(
                        self.job.caller.backend,
                        blueprint,
                        evidence,
                        self.job.settings["generation"]["language"],
                        self.policy["max_exchanges"],
                        category="everyday_farming",
                    )
                    sample.update(
                        sample_id=digest({"everyday": group["group_id"], "topic": topic})[:32],
                        group_id=group["group_id"],
                        source_id=group["source_id"],
                        content_type=group["content_type"],
                        mode=group["mode"],
                        chunk_ids=group["chunk_ids"],
                        evidence_chunk_ids=[c["chunk_id"] for c in evidence["chunks"]],
                        category="everyday_farming",
                        difficulty=None,
                        topic=topic,
                        evidence_anchors=topic["evidence_anchors"],
                        source_release=self.job.corpus.manifest.get("source_release"),
                        everyday_plan_id=digest(blueprint),
                    )
                    errors = check_sample(sample, evidence, "everyday_farming", self.job.settings["heuristics"])
                    if not errors:
                        errors += self.job.duplicates.check_and_add(
                            sample,
                            group["history_chunk_ids"],
                            self.job.settings["heuristics"]["near_question_edit_distance"],
                        )
                    conversation.update(
                        sample=sample, heuristic_errors=errors, status="rejected" if errors else "accepted"
                    )
                ledger.add(group, "everyday_farming", topic)
                history.append(history_entry(conversation))
                save_json(location, state)
            state["complete"] = True
            save_json(location, state)
        save_json(path, {"binding": binding, "complete": True})
        save_json(self.root / "report.json", self.report())
