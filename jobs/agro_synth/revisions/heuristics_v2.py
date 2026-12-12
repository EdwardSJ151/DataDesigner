# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import ast
import html
import math
import re
from decimal import Decimal, InvalidOperation
from typing import Any

from jobs.agro_synth import heuristics as old
from jobs.agro_synth.policy import canonical, digest

NUMBER = re.compile(r"(?<![\w])[-+]?\d+(?:[.,]\d+)*(?:[eE][-+]?\d+)?")


def numeric_values(text: str) -> list[float]:
    """Read decimal comma/dot and Brazilian or international grouping without splitting values."""
    result = []
    for token in NUMBER.findall(text):
        value = token
        if "," in value and "." in value:
            decimal = "," if value.rfind(",") > value.rfind(".") else "."
            value = value.replace("." if decimal == "," else ",", "").replace(decimal, ".")
        elif value.count(".") > 1 or re.fullmatch(r"[-+]?\d{1,3}(?:\.\d{3})+", value):
            result.append(float(value.replace(".", "")))
            # A single separator with three trailing digits is intrinsically ambiguous.
            if value.count(".") != 1:
                continue
        elif value.count(",") > 1:
            value = value.replace(",", "")
        else:
            value = value.replace(",", ".")
        try:
            result.append(float(value))
        except ValueError:
            continue
    return result


def decimal_text(value: Any) -> str:
    """Auxiliary calculation numbers accept Portuguese decimals, including grouped numbers."""
    text = str(value).strip()
    if "," in text and "." in text:
        decimal = "," if text.rfind(",") > text.rfind(".") else "."
        text = text.replace("." if decimal == "," else ",", "").replace(decimal, ".")
    elif text.count(",") > 1:
        text = text.replace(",", "")
    elif "," in text:
        text = text.replace(",", ".")
    elif text.count(".") > 1:
        text = text.replace(".", "")
    return text


def ambiguous_number(text: str) -> bool:
    """A lone three-digit separator may mean grouping or a decimal fraction."""
    return re.fullmatch(r"[-+]?\d{1,3}[.,]\d{3}", text.strip()) is not None


def matches_display(actual: float, displayed: Any) -> bool:
    """Accept the precision actually displayed; 60.00 cannot stand for 59.97994."""
    try:
        if isinstance(displayed, bool) or not isinstance(displayed, (str, int, float)):
            return False
        if isinstance(displayed, str) and ambiguous_number(displayed):
            # Either reading is possible; the semantic judge resolves the source convention.
            if math.isclose(actual, float(displayed.replace(",", "").replace(".", "")), rel_tol=1e-4, abs_tol=1e-6):
                return True
        number = Decimal(decimal_text(displayed))
        if not number.is_finite():
            return False
        precision = max(0, -number.as_tuple().exponent)
        tolerance = float(Decimal("0.5").scaleb(-precision))
        return math.isfinite(float(number)) and abs(actual - float(number)) <= max(tolerance, 1e-6, abs(actual) * 1e-4)
    except (ValueError, TypeError, InvalidOperation):
        return False


def expression_value(expression: str) -> float:
    """Keep bounded arithmetic evaluation; additionally permit a single-argument abs operation."""
    if len(expression) > 300:
        raise ValueError("Calculation too complex")
    expression = re.sub(r"(?<=\d),(?=\d)", ".", expression)
    tree = ast.parse(expression, mode="eval")
    if len(expression) > 300 or len(list(ast.walk(tree))) > 100:
        raise ValueError("Calculation too complex")

    class AbsoluteValue(ast.NodeTransformer):
        def visit_Call(self, node: ast.Call) -> ast.AST:
            if not isinstance(node.func, ast.Name) or node.func.id != "abs" or len(node.args) != 1 or node.keywords:
                raise ValueError("Unsupported calculation function")
            return ast.copy_location(ast.Constant(value=abs(expression_value(ast.unparse(node.args[0])))), node)

    tree = AbsoluteValue().visit(tree)
    return old.evaluate_expression(ast.unparse(tree))


def anchors_valid(anchors: Any, evidence: dict, require_primary: bool = True) -> bool:
    """Verify whitespace-equivalent excerpts or unchanged table cells in their named chunks."""
    if not isinstance(anchors, list) or not anchors:
        return False
    chunks = {c["chunk_id"]: c for c in evidence["chunks"]}
    primary = False
    for anchor in anchors:
        if (
            not isinstance(anchor, dict)
            or not isinstance(anchor.get("chunk_id"), str)
            or anchor["chunk_id"] not in chunks
        ):
            return False
        quote = anchor.get("quote")
        if not isinstance(quote, str) or not quote.strip():
            return False
        chunk = chunks[anchor["chunk_id"]]

        def compact(text: str) -> str:
            return re.sub(r"\s+", " ", text).strip()

        def plain(text: str) -> str:
            return compact(html.unescape(re.sub(r"</?[A-Za-z][^>]*>", "", text)))

        if compact(quote) not in compact(chunk["text"]) and plain(quote) not in plain(chunk["text"]):

            def cells(line: str) -> tuple[str, ...] | None:
                line = line.strip()
                # An explicit context label with a mistaken outer quote is a row-boundary defect.
                if re.match(r'^"C\d+\s*\|', line):
                    line = "|" + line[1:]
                if not line.startswith("|") or not line.endswith("|") or line.count("|") < 3:
                    return None

                def cell_value(cell: str) -> str:
                    value = compact(cell)
                    # Quoted and unquoted identical numeric text preserve the value. Never collapse
                    # leading zeros, missing markers, booleans or alternative numerical spellings.
                    if len(value) >= 2 and value[0] == value[-1] == '"':
                        inner = value[1:-1]
                        if re.fullmatch(r"-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?", inner):
                            return inner
                    return value

                return tuple(cell_value(cell) for cell in line[1:-1].split("|"))

            source_rows = {cells(line) for line in chunk["text"].splitlines()} - {None}
            quoted_rows = [cells(line) for line in quote.splitlines() if line.strip()]
            if not quoted_rows or any(row is None or row not in source_rows for row in quoted_rows):
                return False
        primary |= chunk["role"] == "primary"
    return primary or not require_primary


def available_numbers(question: str) -> list[float]:
    """Include transparent year differences and counts from supplied table/list rows."""
    values = numeric_values(question)
    words = {
        "one": 1,
        "two": 2,
        "three": 3,
        "four": 4,
        "five": 5,
        "six": 6,
        "seven": 7,
        "eight": 8,
        "nine": 9,
        "ten": 10,
        "um": 1,
        "uma": 1,
        "dois": 2,
        "duas": 2,
        "três": 3,
        "tres": 3,
        "quatro": 4,
        "cinco": 5,
        "seis": 6,
        "sete": 7,
        "oito": 8,
        "nove": 9,
        "dez": 10,
        "onze": 11,
        "doze": 12,
    }
    values += [float(words[w]) for w in re.findall(r"[^\W\d_]+", question.casefold()) if w in words]
    # Repeated explicitly denominated prices form a countable inline observation list.
    price_units = re.findall(r"R\$\s*\d+(?:[.,]\d+)*\s*/\s*([a-zA-Z]+)", question)
    if len(price_units) > 1 and len(set(price_units)) == 1:
        values.append(float(len(price_units)))
    years = {int(v) for v in values if v.is_integer() and 1900 <= v <= 2100}
    values += [float(abs(a - b)) for a in years for b in years if a != b]
    rows = [line for line in question.splitlines() if line.strip().startswith("|")]
    # Count each independent table, rather than counting its repeated headers as records.
    blocks = re.findall(r"(?:^\s*\|[^\n]*\n?)+", question, flags=re.MULTILINE)
    table_counts = []
    for block in blocks:
        lines = [line for line in block.splitlines() if line.strip()]
        if len(lines) >= 3 and re.fullmatch(r"[\s|:\-]+", lines[1]):
            table_counts.append(float(len(lines) - 2))
    values += table_counts
    if table_counts:
        values.append(sum(table_counts))
    # A semicolon-separated field explicitly supplies a countable list of names.
    counts = [float(len(field.split(";"))) for row in rows for field in row.split("|") if ";" in field]
    values += counts
    if counts:
        values.append(sum(counts))
    return values


def arithmetic_review(sample: dict, question: str, answer: str) -> tuple[list[str], list[str]]:
    """Audit side calculations without using auxiliary metadata to reject a conversation."""
    notes = []
    calculation = sample.get("calculation")
    if not isinstance(calculation, dict) or not isinstance(calculation.get("steps"), list) or not calculation["steps"]:
        return [], ["calculation_metadata_missing_or_malformed"]
    available = available_numbers(question)
    computed = []
    for step in calculation["steps"]:
        try:
            expression = step["expression"]
            if not isinstance(expression, str):
                raise ValueError("Expression is not text")
            # Parse machine expressions as decimal-dot, rather than guessing thousands separators.
            operands = [float(n) for n in NUMBER.findall(re.sub(r"(?<=\d),(?=\d)", ".", expression))]
            if any(not old.close_number(abs(n), [abs(v) for v in available] + [100.0]) for n in operands):
                notes.append("operand_visibility_requires_semantic_review")
            actual = expression_value(expression)
            try:
                reported = float(decimal_text(step["result"]))
            except (ValueError, TypeError, KeyError):
                notes.append("calculation_metadata_requires_review")
            else:
                ambiguous = any(ambiguous_number(token) for token in NUMBER.findall(expression))
                if not math.isfinite(reported) or isinstance(step["result"], bool):
                    notes.append("calculation_metadata_requires_review")
                elif not matches_display(actual, step["result"]):
                    # Side metadata can disagree with an otherwise correct conversation.
                    # The source-grounded judge must recompute the actual answer.
                    notes.append(
                        "ambiguous_numeric_notation" if ambiguous else "incorrect_calculation_requires_semantic_review"
                    )
            available.append(actual)
            if matches_display(actual, step["result"]):
                available.append(float(decimal_text(step["result"])))
            computed.append(actual)
        except (ValueError, TypeError, KeyError, SyntaxError, ZeroDivisionError, OverflowError):
            notes.append("calculation_metadata_requires_review")
    if not computed:
        return [], list(dict.fromkeys(notes))
    # Multiple requested outputs need not designate the final step as the sole final result.
    final = calculation.get("final_result")
    finals = NUMBER.findall(str(final))
    if finals and not all(any(matches_display(actual, token) for actual in computed) for token in finals):
        notes.append("final_metadata_requires_review")
    # Require some computed result in the answer, at its stated precision.
    displays = NUMBER.findall(answer)
    if displays and not (
        any(matches_display(actual, display) for actual in computed for display in displays)
        or any(old.close_number(actual, numeric_values(answer)) for actual in computed)
    ):
        notes.append("answer_result_requires_review")
    # Unit equivalence (including currency surrounding the amount) is a semantic check.
    # Missing or mismatched units remain visible to the source-grounded judge.
    if not calculation.get("final_unit"):
        notes.append("unit_requires_review")
    return [], list(dict.fromkeys(notes))


def normalize_sample(sample: dict) -> None:
    """Recover explicit JSON nesting mistakes without generating or rewriting a message."""
    messages = sample.get("messages")
    if not isinstance(messages, list):
        return
    expanded = []
    repairs = []
    for message in messages:
        if not isinstance(message, dict):
            expanded.append(message)
            continue
        if message.get("role") == "user" and isinstance(message.get("assistant"), str) and message["assistant"].strip():
            expanded.append({key: value for key, value in message.items() if key != "assistant"})
            expanded.append({"role": "assistant", "content": message["assistant"]})
            repairs.append("expanded_explicit_nested_assistant")
        else:
            expanded.append(message)
    annotations = [
        {
            "message_index": index,
            **{key: message[key] for key in ("answer_summary", "evidence_anchors", "calculation") if key in message},
        }
        for index, message in enumerate(expanded)
        if isinstance(message, dict)
        and any(key in message for key in ("answer_summary", "evidence_anchors", "calculation"))
    ]
    if annotations:
        sample["nested_message_metadata"] = annotations
    for field in ("answer_summary", "evidence_anchors", "calculation"):
        if sample.get(field) is not None:
            continue
        values = [
            message[field]
            for message in expanded
            if isinstance(message, dict) and message.get("role") == "assistant" and message.get(field) is not None
        ]
        unique = {canonical(value): value for value in values}
        if field == "evidence_anchors" and values and all(isinstance(value, list) for value in values):
            sample[field] = list({canonical(anchor): anchor for value in values for anchor in value}.values())
            repairs.append("promoted_nested_" + field)
        elif len(unique) == 1:
            sample[field] = next(iter(unique.values()))
            repairs.append("promoted_nested_" + field)
    # Auxiliary annotations are not learner-visible turns. Preserve them at the sample
    # level (and in the untouched request cache), never as extra message content.
    sample["messages"] = [
        {
            key: value
            for key, value in message.items()
            if key not in {"answer_summary", "evidence_anchors", "calculation"}
        }
        if isinstance(message, dict)
        else message
        for message in expanded
    ]
    if repairs:
        previous = sample.get("format_repairs", [])
        if not isinstance(previous, list) or not all(isinstance(item, str) for item in previous):
            sample["original_format_repairs"] = previous
            previous = []
        sample["format_repairs"] = sorted(set(previous + repairs))
    if sample.get("unsupported") is True and complete_messages(sample.get("messages")):
        sample["original_unsupported"] = True
        sample["unsupported"] = False


def complete_messages(messages: Any) -> bool:
    """Whether explicit, complete turns exist despite a contradictory unsupported flag."""
    return (
        isinstance(messages, list)
        and len(messages) >= 2
        and len(messages) % 2 == 0
        and all(
            isinstance(message, dict)
            and message.get("role") == ("user" if index % 2 == 0 else "assistant")
            and isinstance(message.get("content"), str)
            and bool(message["content"].strip())
            for index, message in enumerate(messages)
        )
    )


def check_sample(sample: Any, evidence: dict, category: str, settings: dict) -> list[str]:
    """Reject only unusable conversation structure.

    Content similarity, repetitions, answer length and references to a table's layout
    cannot establish that an answer is unusable. Auxiliary quotations and calculations
    are audit notes, not learner-visible answers. The judge receives the actual source.
    """
    if not isinstance(sample, dict):
        return ["invalid_sample_object"]
    normalize_sample(sample)
    if sample.get("unsupported") is True:
        return ["unsupported_category_or_difficulty"]
    messages = sample.get("messages")
    if not isinstance(messages, list) or len(messages) < 2 or len(messages) % 2:
        return ["invalid_conversation"]
    for index, message in enumerate(messages):
        if not isinstance(message, dict) or message.get("role") != ("user" if index % 2 == 0 else "assistant"):
            return ["invalid_conversation_roles"]
        if not isinstance(message.get("content"), str) or not message["content"].strip():
            return ["empty_message"]
    notes = []
    anchors = sample.get("evidence_anchors")
    verified = (
        [anchor for anchor in anchors if anchors_valid([anchor], evidence, require_primary=False)]
        if isinstance(anchors, list)
        else []
    )
    if not verified:
        notes.append("unverified_evidence_anchors_require_semantic_review")
    elif not anchors_valid(verified, evidence):
        notes.append("verified_companion_anchors_without_primary_quote")
    if verified and len(verified) != len(anchors):
        notes.append("additional_unverified_anchors_require_review")
    if sample.get("original_unsupported") is True:
        notes.append("unsupported_flag_conflicts_with_complete_conversation")
    if not isinstance(sample.get("answer_summary"), str) or not sample["answer_summary"].strip():
        # This is an avoidance aid, not part of the conversation's answer.
        notes.append("answer_summary_missing")
    if category == "arithmetic":
        question, answer = old.message_texts(sample)
        _, arithmetic_notes = arithmetic_review(sample, question, answer)
        notes.extend(arithmetic_notes)
    if notes:
        sample["heuristic_review_notes"] = list(dict.fromkeys(notes))
    return []


def partition_topics(response: Any, evidence: dict) -> tuple[list[dict], list[dict]]:
    """Keep supported targets; repair administrative labels without assigning difficulty."""
    if not isinstance(response, dict) or not isinstance(response.get("topics"), list):
        raise ValueError("Probe must return an object with a topics list")
    accepted, rejected = [], []
    seen_ids, seen_targets = set(), set()
    available = {c["chunk_id"] for c in evidence["chunks"]}
    for raw in response["topics"]:
        try:
            if not isinstance(raw, dict):
                raise ValueError("Probe topics must be objects")
            topic = dict(raw)
            # Difficulty is chosen later by the slot, never by a probe annotation.
            topic.pop("difficulty", None)
            if not isinstance(topic.get("topic"), str) or not topic["topic"].strip():
                raise ValueError("Missing topic field: topic")
            anchors = topic.get("evidence_anchors")
            verified = (
                [a for a in anchors if anchors_valid([a], evidence, require_primary=False)]
                if isinstance(anchors, list)
                else []
            )
            if not anchors_valid(verified, evidence):
                raise ValueError("Topic anchors are not verified primary evidence")
            required = topic.get("required_companion_evidence", [])
            if not isinstance(required, list) or not all(
                isinstance(item, str) and item in available for item in required
            ):
                raise ValueError("Topic requires unavailable companion evidence")
            if not isinstance(topic.get("source_scope"), str) or not topic["source_scope"].strip():
                topic["source_scope"] = ", ".join(dict.fromkeys(a["chunk_id"] for a in verified))
            target = canonical(
                {
                    "topic": topic["topic"],
                    "source_scope": topic["source_scope"],
                    "anchors": verified,
                    "required": required,
                }
            )
            if target in seen_targets:
                raise ValueError("Repeated identical anchored topic in category pool")
            if (
                not isinstance(topic.get("topic_id"), str)
                or not topic["topic_id"].strip()
                or topic["topic_id"] in seen_ids
            ):
                topic["topic_id"] = "recovered-" + digest(target)
                while topic["topic_id"] in seen_ids:
                    topic["topic_id"] += "-unique"
            accepted.append(topic)
            seen_ids.add(topic["topic_id"])
            seen_targets.add(target)
        except ValueError as exc:
            rejected.append({"topic": raw, "error": str(exc)})
    return accepted, rejected
