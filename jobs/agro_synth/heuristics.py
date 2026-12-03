# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import ast
import math
import operator
import re
import sqlite3
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from jobs.agro_synth.policy import digest


def normalize(text: str) -> str:
    """Normalize formatting without removing numbers, units, accents or negations."""
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def distance_at_most(left: str, right: str, limit: int) -> bool:
    """Use banded Levenshtein distance, bounded by the requested edit limit."""
    if abs(len(left) - len(right)) > limit:
        return False
    if len(left) > len(right):
        left, right = right, left
    previous = {column: column for column in range(min(len(right), limit) + 1)}
    for row, char in enumerate(left, 1):
        current = {0: row} if row <= limit else {}
        for column in range(max(1, row - limit), min(len(right), row + limit) + 1):
            current[column] = min(
                current.get(column - 1, limit + 1) + 1,
                previous.get(column, limit + 1) + 1,
                previous.get(column - 1, limit + 1) + (char != right[column - 1]),
            )
        if not current or min(current.values()) > limit:
            return False
        previous = current
    return previous.get(len(right), limit + 1) <= limit


def validate_anchors(anchors: Any, evidence: dict, require_primary: bool = True) -> bool:
    """Accept only exact quotes from the supplied, hash-verified chunks."""
    chunks = {chunk["chunk_id"]: chunk for chunk in evidence["chunks"]}
    if not isinstance(anchors, list) or not anchors:
        return False
    primary = False
    for anchor in anchors:
        if not isinstance(anchor, dict) or anchor.get("chunk_id") not in chunks:
            return False
        quote = anchor.get("quote")
        chunk = chunks[anchor["chunk_id"]]
        if not isinstance(quote, str) or len(quote.strip()) < 12 or quote not in chunk["text"]:
            return False
        primary |= chunk["role"] == "primary"
    return primary or not require_primary


def validate_topics(response: Any, evidence: dict) -> list[dict]:
    """Reject malformed, unanchored or difficulty-assigned probe outputs."""
    if not isinstance(response, dict) or not isinstance(response.get("topics"), list):
        raise ValueError("Probe must return an object with a topics list")
    topics: list[dict] = []
    seen_ids: set[str] = set()
    seen_targets: set[str] = set()
    companions = {chunk["chunk_id"] for chunk in evidence["chunks"] if chunk["role"] == "companion"}
    for topic in response["topics"]:
        if not isinstance(topic, dict) or "difficulty" in topic:
            raise ValueError("Probe topics must be objects without difficulty assignments")
        for field in ("topic_id", "topic", "source_scope"):
            if not isinstance(topic.get(field), str) or not topic[field].strip():
                raise ValueError(f"Missing topic field: {field}")
        if topic["topic_id"] in seen_ids or normalize(topic["topic"]) in seen_targets:
            raise ValueError("Repeated topic ID or target in a category pool")
        if not validate_anchors(topic.get("evidence_anchors"), evidence):
            raise ValueError("Topic anchors are not verbatim primary evidence")
        required = topic.get("required_companion_evidence", [])
        if not isinstance(required, list) or not all(isinstance(item, str) and item in companions for item in required):
            raise ValueError("Topic requires unavailable companion evidence")
        seen_ids.add(topic["topic_id"])
        seen_targets.add(normalize(topic["topic"]))
        topics.append(topic)
    return topics


def evaluate_expression(expression: str) -> float:
    """Evaluate bounded numeric arithmetic, never Python calls or attributes."""
    if len(expression) > 300:
        raise ValueError("Calculation expression too long")
    tree = ast.parse(expression, mode="eval")
    if len(list(ast.walk(tree))) > 100:
        raise ValueError("Calculation expression too complex")
    operations = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}

    def walk(node: ast.AST) -> float:
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            result = float(node.value)
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            result = -walk(node.operand) if isinstance(node.op, ast.USub) else walk(node.operand)
        elif isinstance(node, ast.BinOp) and type(node.op) in operations:
            result = operations[type(node.op)](walk(node.left), walk(node.right))
        else:
            raise ValueError("Only numeric + - * / expressions are permitted")
        if not math.isfinite(result) or abs(result) > 1e100:
            raise ValueError("Non-finite or excessive calculation value")
        return result

    return walk(tree.body)


def partition_topics(response: Any, evidence: dict) -> tuple[list[dict], list[dict]]:
    """Quarantine invalid individual topics without losing independently verified targets."""
    if not isinstance(response, dict) or not isinstance(response.get("topics"), list):
        raise ValueError("Probe must return an object with a topics list")
    accepted: list[dict] = []
    rejected: list[dict] = []
    seen_ids: set[str] = set()
    seen_targets: set[str] = set()
    for raw in response["topics"]:
        try:
            topic = validate_topics({"topics": [raw]}, evidence)[0]
            if topic["topic_id"] in seen_ids or normalize(topic["topic"]) in seen_targets:
                raise ValueError("Repeated topic ID or target in category pool")
            seen_ids.add(topic["topic_id"])
            seen_targets.add(normalize(topic["topic"]))
            accepted.append(topic)
        except ValueError as exc:
            rejected.append({"topic": raw, "error": str(exc)})
    return accepted, rejected


def numeric_values(text: str) -> list[float]:
    """Recognize decimal-dot and decimal-comma numbers for input/result checks."""
    values: list[float] = []
    for match in re.findall(r"(?<![\w])[-+]?\d+(?:[.,]\d+)?(?:[eE][-+]?\d+)?", text):
        try:
            values.append(float(match.replace(",", ".")))
        except ValueError:
            continue
    return values


def close_number(value: float, candidates: list[float]) -> bool:
    """Allow ordinary display rounding, not material numerical discrepancies."""
    return any(math.isclose(value, candidate, rel_tol=1e-4, abs_tol=1e-6) for candidate in candidates)


def arithmetic_errors(sample: dict, question: str, answer: str) -> list[str]:
    """Recompute explicit arithmetic and require visible inputs and final result."""
    calculation = sample.get("calculation")
    if not isinstance(calculation, dict) or not isinstance(calculation.get("steps"), list) or not calculation["steps"]:
        return ["missing_calculation"]
    available = numeric_values(question)
    try:
        for step in calculation["steps"]:
            if not isinstance(step, dict) or not isinstance(step.get("expression"), str):
                return ["malformed_calculation"]
            operands = numeric_values(step["expression"])
            # 100 is allowed for percentage conversions; other constants must be visible inputs or prior results.
            if any(not close_number(abs(value), [abs(v) for v in available] + [100.0]) for value in operands):
                return ["hidden_calculation_input"]
            result = evaluate_expression(step["expression"])
            if not close_number(result, [float(step["result"])]):
                return ["incorrect_calculation"]
            if not isinstance(step.get("unit"), str) or not step["unit"].strip():
                return ["missing_calculation_unit"]
            available.append(result)
        final = float(calculation["final_result"])
        unit = calculation["final_unit"]
        if not close_number(final, [available[-1]]) or not close_number(final, numeric_values(answer)):
            return ["final_result_mismatch"]
        if not isinstance(unit, str) or not unit.strip() or normalize(unit) not in normalize(answer):
            return ["missing_final_unit"]
    except (ValueError, TypeError, KeyError, SyntaxError, ZeroDivisionError, OverflowError):
        return ["malformed_calculation"]
    return []


def message_texts(sample: dict) -> tuple[str, str]:
    """Extract all questions and answers, including follow-ups."""
    messages = sample.get("messages", [])
    return tuple(
        "\n".join(item["content"] for item in messages if item["role"] == role) for role in ("user", "assistant")
    )


def check_sample(sample: Any, evidence: dict, category: str, settings: dict) -> list[str]:
    """Apply conservative CPU checks; the source-grounded judge handles semantics."""
    if not isinstance(sample, dict):
        return ["invalid_sample_object"]
    messages = sample.get("messages")
    if not isinstance(messages, list) or len(messages) < 2 or len(messages) % 2:
        return ["invalid_conversation"]
    for index, item in enumerate(messages):
        if not isinstance(item, dict) or item.get("role") != ("user" if index % 2 == 0 else "assistant"):
            return ["invalid_conversation_roles"]
        if not isinstance(item.get("content"), str) or not item["content"].strip():
            return ["empty_message"]
    question, answer = message_texts(sample)
    errors: list[str] = []
    arithmetic = category == "arithmetic"
    if len(answer.strip()) < settings["min_answer_chars"] and not arithmetic:
        errors.append("short_answer")
    q, a = normalize(question), normalize(answer)
    if (q == a) if arithmetic else distance_at_most(q, a, settings["echo_edit_distance"]):
        errors.append("question_answer_echo")
    if not validate_anchors(sample.get("evidence_anchors"), evidence):
        errors.append("unverified_evidence_anchors")
    if not isinstance(sample.get("answer_summary"), str) or not sample["answer_summary"].strip():
        errors.append("missing_answer_summary")
    if re.search(
        r"\{\{.*?\}\}|<\/?(?:placeholder|insert_here)>|\[(?:insert|TODO|TBD)[^\]]*\]", question + answer, re.I
    ):
        errors.append("placeholder")
    if re.search(
        r"(?:as an ai language model|como (?:uma? )?modelo de linguagem|i cannot answer this question)", answer, re.I
    ):
        errors.append("stock_nonanswer")
    paragraphs = [normalize(p) for p in re.split(r"\n\s*\n", answer) if len(p.strip()) >= 60]
    if len(paragraphs) != len(set(paragraphs)):
        errors.append("paragraph_loop")
    # A demonstrative source reference without supplied material is a strong hidden-context signal.
    if re.search(r"(?:tabela|table|trecho|passage|documento|document)\s+(?:acima|abaixo|above|below)", question, re.I):
        if "\n" not in question and "|" not in question:
            errors.append("missing_referenced_material")
    if arithmetic:
        errors.extend(arithmetic_errors(sample, question, answer))
    return errors


class DuplicateIndex:
    """Index global exact copies and near questions sharing primary evidence."""

    def __init__(self, path: Path) -> None:
        self.connection = sqlite3.connect(path)
        self.connection.executescript("""
            CREATE TABLE IF NOT EXISTS samples(id TEXT PRIMARY KEY, exact_hash TEXT, question TEXT);
            CREATE INDEX IF NOT EXISTS exact_hash_idx ON samples(exact_hash);
            CREATE TABLE IF NOT EXISTS chunks(chunk TEXT, sample TEXT, PRIMARY KEY(chunk,sample));
            CREATE INDEX IF NOT EXISTS chunk_idx ON chunks(chunk);
        """)

    def check_and_add(self, sample: dict, chunk_ids: list[str], limit: int) -> list[str]:
        """Atomically keep accepted candidates, excluding a resumed candidate itself."""
        question, _ = message_texts(sample)
        normalized = normalize(question)
        exact_hash = digest(
            [{"role": item["role"], "content": normalize(item["content"])} for item in sample["messages"]]
        )
        cursor = self.connection.cursor()
        if cursor.execute(
            "SELECT 1 FROM samples WHERE exact_hash=? AND id!=?", (exact_hash, sample["sample_id"])
        ).fetchone():
            return ["exact_duplicate"]
        placeholders = ",".join("?" for _ in chunk_ids)
        candidates = cursor.execute(
            f"SELECT DISTINCT s.question FROM samples s JOIN chunks c ON c.sample=s.id "
            f"WHERE c.chunk IN ({placeholders}) AND s.id!=?",
            [*chunk_ids, sample["sample_id"]],
        )
        numbers = re.findall(r"\d+(?:[.,]\d+)?", normalized)
        for (previous,) in candidates:
            if re.findall(r"\d+(?:[.,]\d+)?", previous) != numbers:
                continue
            if max(len(previous), len(normalized)) < 40 or abs(len(previous) - len(normalized)) > limit:
                continue
            if not distance_at_most(previous, normalized, limit):
                continue
            # Changed content words (including entities, units and negations) make automatic rejection unsafe.
            changed: list[str] = []
            old, new = previous.split(), normalized.split()
            for tag, i, j, k, m in SequenceMatcher(None, old, new).get_opcodes():
                if tag != "equal":
                    changed.extend(old[i:j] + new[k:m])
            harmless = {
                "qual",
                "quais",
                "o",
                "a",
                "os",
                "as",
                "de",
                "do",
                "da",
                "the",
                "what",
                "which",
                "please",
                "por",
                "favor",
            }
            if not changed or all(word.strip("?,.!:;") in harmless for word in changed):
                return ["near_duplicate_question"]
        cursor.execute("INSERT OR REPLACE INTO samples VALUES(?,?,?)", (sample["sample_id"], exact_hash, normalized))
        cursor.executemany(
            "INSERT OR IGNORE INTO chunks VALUES(?,?)", [(chunk, sample["sample_id"]) for chunk in chunk_ids]
        )
        self.connection.commit()
        return []

    def close(self) -> None:
        """Close the resumable duplicate index."""
        self.connection.close()
