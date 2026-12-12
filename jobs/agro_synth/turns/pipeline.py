# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from typing import Any

from jobs.agro_synth.policy import canonical, digest, read_json, save_json
from jobs.agro_synth.turns import native, prompts, reasoning
from jobs.agro_synth.turns.rendering import contextual_source_ranges, readable_excerpt


async def generate(backend: Any, request: dict) -> str:
    """Alternate native passes, grounding answers in evidence without exposing user plans."""
    root = backend.turn_root
    if root is None:
        raise ValueError("Set the separated-turn checkpoint directory before generation")
    binding = {
        "request": request,
        "model": backend.identity,
        "generation_config": backend.settings["models"]["generation"],
        "max_user_turns": backend.max_user_turns,
        "assistant_thinking": backend.assistant_thinking,
        "assistant_config": native.assistant_config(backend.settings),
        "assistant_reference_policy": prompts.REFERENCE_POLICY,
        "reasoning_edit_policy": reasoning.policy(backend),
    }
    key = digest(binding)
    directory = root / "samples" / key[:2] / key
    manifest = directory / "request.json"
    if manifest.exists() and read_json(manifest) != binding:
        raise ValueError("Sample binding changed; checkpoints were left unchanged")
    if not manifest.exists():
        save_json(manifest, binding)
    path = directory / "state.json"
    state = (
        read_json(path)
        if path.exists()
        else {
            "messages": [],
            "user_questions": [],
            "assistant_reasoning": [],
            "pass_trace_ids": [],
            "visible_context_turns": [],
            "phase": "user",
            "planned_user_turns": None,
        }
    )

    async def stage(kind: str, task: str) -> dict:
        result = await native.run(
            backend.models["generation"],
            kind,
            task,
            native.assistant_config(backend.settings)
            if kind == "assistant"
            else backend.settings["models"]["generation"],
            backend.identity,
            backend.encoder,
            root / "passes",
            thinking=backend.assistant_thinking if kind == "assistant" else False,
            max_user_turns=backend.max_user_turns,
            conversation=state["messages"] if kind == "assistant" else None,
            reference=request["evidence"] if kind == "assistant" else None,
        )
        if backend.turn_progress is not None:
            backend.turn_progress.advance(kind + "_pass")
        state["pass_trace_ids"].append({"stage": kind, "trace_id": result["trace_id"]})
        return result

    while state["phase"] != "done":
        if state["phase"] == "user":
            completed = len(state["messages"]) // 2
            remaining = state["planned_user_turns"] - completed if state["planned_user_turns"] else None
            reply = await stage(
                "user", prompts.user_task(request, state["messages"], remaining, backend.max_user_turns)
            )
            if not reply["valid"]:
                state.update(phase="done", error=reply["error"])
            elif reply["content"].get("unsupported") is True and not reply["content"].get("question"):
                state.update(phase="done", stop_reason=reply["content"]["reason"])
                if not state["messages"]:
                    state["unsupported"] = True
            else:
                user = dict(reply["content"])
                try:
                    user = render_source_excerpts(user, request["evidence"])
                except ValueError as exc:
                    state.update(phase="done", error=str(exc))
                    save_json(path, state)
                    continue
                if state["planned_user_turns"] is None:
                    planned = user.get("user_turns", 1)
                    state["planned_user_turns"] = (
                        planned if type(planned) is int and 1 <= planned <= backend.max_user_turns else 1
                    )
                if prompts.visible_context(user).strip():
                    state.setdefault("visible_context_turns", []).append(len(state["messages"]))
                state["messages"].append({"role": "user", "content": prompts.user_message(user)})
                state["user_questions"].append(user["question"])
                state["phase"] = "assistant"
        else:
            reply = await stage("assistant", prompts.assistant_task(state["messages"]))
            if not reply["valid"]:
                state.update(phase="done", error=reply["error"])
            elif not reply["content"].strip():
                state.update(phase="done", error="Assistant pass returned no final answer")
            else:
                index = len(state["messages"])
                state["messages"].append({"role": "assistant", "content": reply["content"]})
                if reply.get("reasoning_content"):
                    state["assistant_reasoning"].append(
                        {"message_index": index, "reasoning_content": reply["reasoning_content"]}
                    )
                state["phase"] = "done" if len(state["messages"]) // 2 >= state["planned_user_turns"] else "user"
        save_json(path, state)
    await reasoning.finish(backend, state, path)
    if state.get("unsupported"):
        return canonical({"unsupported": True, "reason": state["stop_reason"], "turn_trace_id": key})
    result = {
        "messages": state["messages"],
        "user_questions": state["user_questions"],
        "assistant_reasoning": state["assistant_reasoning"],
        "turn_trace_id": key,
        "com_contexto": bool(state.get("visible_context_turns")),
        "context_message_indices": state.get("visible_context_turns", []),
        "pass_trace_ids": state["pass_trace_ids"],
    }
    for field in ("assistant_reasoning_raw", "assistant_reasoning_edits"):
        if field in state:
            result[field] = state[field]
    if state.get("error"):
        # An empty/unfinished conversation is rejected by the existing structural gate.
        # Do not silently keep an earlier partial sample after a failed assistant turn.
        result["turn_generation_error"] = state["error"]
        result["messages"] = []
    answers = [message["content"] for message in state["messages"] if message["role"] == "assistant"]
    if answers:
        result["answer_summary"] = answers[-1][:600]
        result["answer_summary_is_excerpt"] = True
    return canonical(result)


def render_source_excerpts(user: dict, evidence: dict) -> dict:
    """Copy verified source passages into the actual visible user message."""
    chunks = {chunk["chunk_id"]: chunk for chunk in evidence["chunks"] if "chunk_id" in chunk}
    excerpts = user.get("source_excerpts", [])
    if not isinstance(excerpts, list):
        raise ValueError("source_excerpts must be a list")
    # Collect source offsets before rendering. Sorting and merging them prevents
    # a later enclosing selection from appending an earlier header after its rows.
    selected: dict[str, list[tuple[int, int]]] = {}
    for excerpt in excerpts:
        if not isinstance(excerpt, dict):
            raise ValueError("Invalid source excerpt")
        chunk_id = excerpt.get("chunk_id")
        chunk = chunks.get(chunk_id)
        if chunk is None:
            raise ValueError("Source excerpt is not an exact passage in the supplied evidence")
        source = chunk["text"]
        if "start_line" in excerpt or "end_line" in excerpt:
            start, end = excerpt.get("start_line"), excerpt.get("end_line")
            lines = source.splitlines(keepends=True)
            if type(start) is not int or type(end) is not int or not 1 <= start <= end <= len(lines):
                raise ValueError("Invalid source line range")
            left = sum(map(len, lines[: start - 1]))
            right = sum(map(len, lines[:end]))
        else:
            text = excerpt.get("text")
            if not isinstance(text, str) or not text.strip() or text not in source:
                raise ValueError("Source excerpt is not an exact passage in the supplied evidence")
            left = source.index(text)
            right = left + len(text)
        selected.setdefault(chunk_id, []).append((left, right))
    rendered = []
    for chunk_id, ranges in selected.items():
        source = chunks[chunk_id]["text"]
        merged: list[tuple[int, int]] = []
        for left, right in sorted(contextual_source_ranges(source, ranges)):
            if merged and (left <= merged[-1][1] or not source[merged[-1][1] : left].strip()):
                merged[-1] = (merged[-1][0], max(merged[-1][1], right))
            else:
                merged.append((left, right))
        for left, right in merged:
            rendered.append(readable_excerpt(source[left:right].rstrip("\r\n")))
    context = prompts.visible_context(user)
    return {**user, "context": "\n\n".join([*rendered, *([context] if context.strip() else [])])}
