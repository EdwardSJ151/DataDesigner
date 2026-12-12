# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from typing import Any

from jobs.agro_synth.clarification import prompts
from jobs.agro_synth.policy import digest, read_json, save_json
from jobs.agro_synth.turns import native, reasoning
from jobs.agro_synth.turns import prompts as turn_prompts
from jobs.agro_synth.turns.pipeline import render_source_excerpts


async def generate(
    backend: Any,
    blueprint: dict,
    evidence: dict,
    language: str,
    maximum: int,
    *,
    category: str = "clarification",
) -> dict:
    """Keep user plans private while giving the assistant source evidence and real chat turns."""
    if type(maximum) is not int or not 1 <= maximum <= 10:
        raise ValueError("Clarification allows one to ten user–assistant exchanges")
    if category == "everyday_farming":
        from jobs.agro_synth.everyday import prompts as dialogue_prompts

        prefix = "everyday"
    elif category == "clarification":
        dialogue_prompts = prompts
        prefix = "clarification"
    else:
        raise ValueError(f"Unknown dialogue category: {category}")
    binding = {
        "blueprint": blueprint,
        "evidence_sha256": digest(evidence),
        "language": language,
        "maximum": maximum,
        "models": backend.identity,
        "config": backend.settings["models"]["generation"],
        "assistant_thinking": backend.assistant_thinking,
        "assistant_config": native.assistant_config(backend.settings),
        "assistant_reference_policy": turn_prompts.REFERENCE_POLICY,
        "reasoning_edit_policy": reasoning.policy(backend),
    }
    if category != "clarification":
        binding["category"] = category
    key = digest(binding)
    directory = backend.turn_root / f"{prefix}_dialogues" / key
    request_path = directory / "request.json"
    if request_path.exists() and read_json(request_path) != binding:
        raise ValueError("Clarification checkpoint binding changed")
    save_json(request_path, binding)
    path = directory / "state.json"
    state = (
        read_json(path)
        if path.exists()
        else {
            "messages": [],
            "user_questions": [],
            "assistant_reasoning": [],
            "pass_trace_ids": [],
            "context_message_indices": [],
            "phase": "user",
        }
    )
    while state["phase"] != "done":
        user_stage = state["phase"] == "user"
        kind = f"{prefix}_user" if user_stage else "assistant"
        task = (
            dialogue_prompts.user_task(
                blueprint, state["messages"], language, maximum - len(state["messages"]) // 2, evidence
            )
            if user_stage
            else turn_prompts.assistant_task(state["messages"])
        )
        reply = await native.run(
            backend.models["generation"],
            kind,
            task,
            backend.settings["models"]["generation"] if user_stage else native.assistant_config(backend.settings),
            backend.identity,
            backend.encoder,
            backend.turn_root / "passes",
            thinking=False if user_stage else backend.assistant_thinking,
            max_user_turns=maximum,
            column_config=dialogue_prompts.column(kind) if user_stage else None,
            conversation=None if user_stage else state["messages"],
            reference=None if user_stage else evidence,
        )
        state["pass_trace_ids"].append({"stage": kind, "trace_id": reply["trace_id"]})
        if backend.turn_progress is not None:
            backend.turn_progress.advance(f"{prefix}_user_pass" if user_stage else f"{prefix}_assistant_pass")
        if not reply["valid"]:
            state.update(phase="done", error=reply["error"])
        elif user_stage:
            value = reply["content"]
            if value.get("done") is True:
                state.update(phase="done", stop_reason="user_done")
            else:
                if not isinstance(value.get("message"), str) or not value["message"].strip():
                    state.update(phase="done", error="Clarification user turn needs a message or done=true")
                    save_json(path, state)
                    continue
                value = {**value, "question": value["message"]}
                try:
                    value = render_source_excerpts(value, evidence)
                except ValueError as exc:
                    state.update(phase="done", error=str(exc))
                    save_json(path, state)
                    continue
                if turn_prompts.visible_context(value).strip():
                    state["context_message_indices"].append(len(state["messages"]))
                state["messages"].append({"role": "user", "content": turn_prompts.user_message(value)})
                state["user_questions"].append(value["question"])
                state["phase"] = "assistant"
        elif not reply["content"].strip():
            state.update(phase="done", error="Empty assistant answer")
        else:
            index = len(state["messages"])
            state["messages"].append({"role": "assistant", "content": reply["content"]})
            if reply.get("reasoning_content"):
                state["assistant_reasoning"].append(
                    {"message_index": index, "reasoning_content": reply["reasoning_content"]}
                )
            if len(state["messages"]) // 2 >= maximum:
                state.update(phase="done", stop_reason="exchange_limit")
            else:
                state["phase"] = "user"
        save_json(path, state)
    await reasoning.finish(backend, state, path)
    result = {key: value for key, value in state.items() if key not in {"phase", "error", "stop_reason"}}
    result.update(
        turn_trace_id=key,
        com_contexto=bool(state["context_message_indices"]),
        **{f"{prefix}_stop_reason": state.get("stop_reason")},
    )
    if state.get("error"):
        result.update(messages=[], turn_generation_error=state["error"])
    answers = [m["content"] for m in state["messages"] if m["role"] == "assistant"]
    if answers:
        result.update(answer_summary=answers[-1][:600], answer_summary_is_excerpt=True)
    return result
