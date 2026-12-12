# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from collections import Counter
from collections.abc import Iterable


def validate_row(row: dict, catalog: dict[str, dict] | None = None) -> None:
    """Check the delivery contract, without imposing another semantic quality filter."""
    if row.get("frente") != row.get("content_type") or row.get("subtipo") != row.get("category"):
        raise ValueError("Exported pool/style labels disagree with the conversation")
    metadata = row.get("source_metadata")
    if not isinstance(metadata, dict):
        raise ValueError("Missing reviewed source metadata")
    if catalog is not None and metadata != catalog.get(metadata.get("source_id")):
        raise ValueError("Source metadata disagrees with the reviewed catalogue")
    source = row.get("fonte")
    if not isinstance(source, dict):
        raise ValueError("Missing source attribution")
    for field, original in (
        ("arquivo", "file_name"),
        ("documento", "document_title"),
        ("url", "source_url"),
        ("source_id", "source_id"),
    ):
        if not source.get(field) or source[field] != metadata.get(original):
            raise ValueError(f"Source {field} disagrees with reviewed catalogue")
    if (
        not isinstance(row.get("licenca"), dict)
        or row["licenca"] != metadata.get("license")
        or not row["licenca"].get("status")
    ):
        raise ValueError("License evidence was lost or changed")
    if not row.get("contributing_sources"):
        raise ValueError("Missing contributing source attribution")
    for contributor in row["contributing_sources"]:
        if (
            not contributor.get("source_id")
            or not contributor.get("file_name")
            or not contributor.get("document_title")
            or not contributor.get("source_url")
            or not contributor.get("license", {}).get("status")
        ):
            raise ValueError("Incomplete contributing source attribution")
        if catalog is not None and contributor != catalog.get(contributor["source_id"]):
            raise ValueError("Contributing source disagrees with the reviewed catalogue")
    if metadata.get("source_id") not in {s["source_id"] for s in row["contributing_sources"]}:
        raise ValueError("Primary source missing from contributing sources")
    if not row.get("evidence_quote") or any(
        not item.get("text") or not item.get("source_chunk_ids") for item in row["evidence_quote"]
    ):
        raise ValueError("Verified evidence quotations were lost")
    messages = row.get("messages", [])
    if not messages or len(messages) % 2:
        raise ValueError("Incomplete exported conversation")
    for index, message in enumerate(messages):
        if (
            set(message) != {"role", "content"}
            or message["role"] != ("user" if index % 2 == 0 else "assistant")
            or not isinstance(message["content"], str)
            or not message["content"].strip()
        ):
            raise ValueError("Invalid exported conversation turn")
    for field in ("assistant_reasoning", "assistant_reasoning_raw"):
        seen = set()
        for trace in row.get(field, []):
            index = trace.get("message_index")
            if (
                type(index) is not int
                or index not in range(len(messages))
                or messages[index]["role"] != "assistant"
                or index in seen
                or not isinstance(trace.get("reasoning_content"), str)
                or not trace["reasoning_content"]
            ):
                raise ValueError("Thinking trace is missing or attached to the wrong message")
            seen.add(index)
    if row.get("assistant_reasoning_edits"):
        from jobs.agro_synth.turns.reasoning import apply_sentence_edits, instruction_sentences, selection_id

        raw = {r["message_index"]: r["reasoning_content"] for r in row.get("assistant_reasoning_raw", [])}
        derived = {r["message_index"]: r["reasoning_content"] for r in row.get("assistant_reasoning", [])}
        reviewed = set()
        for decision in row["assistant_reasoning_edits"]:
            index = decision["message_index"]
            if index in reviewed or index not in raw or not decision.get("trace_id"):
                raise ValueError("Reasoning edit has no unique original trace or pass ID")
            reviewed.add(index)
            status = decision.get("status")
            sentences = instruction_sentences(raw[index])
            if decision["trace_id"].startswith("no-keywords:") and (
                sentences
                or decision["trace_id"] != selection_id({"message_index": index, "reasoning_content": raw[index]})
                or decision["edits"]
                or status != "unchanged"
            ):
                raise ValueError("Invalid local reasoning-selection decision")
            if status == "invalid":
                if index in derived or not decision.get("error"):
                    raise ValueError("Invalid reasoning edit was exported as training reasoning")
            elif status in {"edited", "unchanged"}:
                expected = apply_sentence_edits(raw[index], decision["edits"], sentences)
                if derived.get(index) != expected or decision.get("error"):
                    raise ValueError("Training reasoning disagrees with the recorded exact edits")
                if (expected == raw[index]) != (status == "unchanged"):
                    raise ValueError("Reasoning edit status disagrees with its result")
            else:
                raise ValueError("Unknown reasoning edit status")
        if reviewed != set(raw) or set(derived) - reviewed:
            raise ValueError("Reasoning edit audit is incomplete")
    if type(row.get("com_contexto")) is not bool:
        raise ValueError("Missing source-context indicator")
    indices = row.get("context_message_indices", [])
    if row["com_contexto"] != bool(indices) or any(
        type(i) is not int or i not in range(len(messages)) or messages[i]["role"] != "user" for i in indices
    ):
        raise ValueError("Source-context indices disagree with conversation")
    judge = row.get("judge") or {}
    if row.get("nota_validador") != judge.get("score"):
        raise ValueError("Exported validator score disagrees with saved judgment")


def audit(rows: Iterable[dict], catalog: dict[str, dict] | None = None) -> dict:
    counts: Counter = Counter()
    licenses: Counter = Counter()
    errors = []
    traces = 0
    for row in rows:
        counts[row.get("content_type", "missing")] += 1
        licenses[(row.get("licenca") or {}).get("status", "missing")] += 1
        traces += len(row.get("assistant_reasoning", []))
        try:
            validate_row(row, catalog)
        except ValueError as error:
            errors.append({"sample_id": row.get("sample_id"), "error": str(error)})
    return {
        "rows": sum(counts.values()),
        "by_pool": dict(counts),
        "license_statuses_preserved": dict(licenses),
        "thinking_traces": traces,
        "errors": errors,
        "passed": not errors,
    }
