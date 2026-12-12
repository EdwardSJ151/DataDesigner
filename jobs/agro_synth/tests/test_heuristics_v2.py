# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from pathlib import Path

import pytest

from jobs.agro_synth.policy import read_json
from jobs.agro_synth.revisions.heuristics_v2 import (
    anchors_valid,
    arithmetic_review,
    available_numbers,
    expression_value,
    matches_display,
    numeric_values,
    partition_topics,
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("19.606.391", 19606391),
        ("3.799.600", 3799600),
        ("5.266,60", 5266.6),
        ("5,266.60", 5266.6),
        ("19,8", 19.8),
        ("2.500 g", 2500),
        ("1.2e-3", 0.0012),
    ],
)
def test_localized_numbers(text: str, expected: float) -> None:
    assert expected in numeric_values(text)


@pytest.mark.parametrize(
    ("actual", "display", "accepted"),
    [
        (32.5241125, "32.52", True),
        (17.204301, "17.20", True),
        (59.979939819, "60.00", False),
        (59.979939819, "59.98", True),
        (100, "110", False),
        (0.3628423765, "0.36284236", True),
    ],
)
def test_rounding_preserves_wrong_calculation_rejection(actual: float, display: str, accepted: bool) -> None:
    assert matches_display(actual, display) is accepted


@pytest.mark.parametrize(("expr", "result"), [("18,63 - 17,3", 1.33), ("abs(2-5)", 3), ("abs(abs(-3)-7)", 4)])
def test_safe_arithmetic(expr: str, result: float) -> None:
    assert expression_value(expr) == pytest.approx(result)


@pytest.mark.parametrize("expr", ['__import__("os")', 'open("/tmp/test")', "2**1000", "abs(1, 2)", "[1][0]"])
def test_unsafe_expressions_cannot_execute(expr: str) -> None:
    with pytest.raises((ValueError, SyntaxError)):
        expression_value(expr)


def test_derived_inputs_and_unseen_observations() -> None:
    text = "| Species | Names |\n|---|---|\n| A | a; b; c |\n| B | d; e; f |\n2017 to 2025"
    assert 3 in available_numbers(text) and 8 in available_numbers(text)
    s = {
        "calculation": {
            "steps": [{"expression": "3039/4675", "result": "0.65", "unit": "ratio"}],
            "final_result": "0.65",
        }
    }
    errors, notes = arithmetic_review(s, "Calculate the insured share for proposal 12.", "The share is 0.65.")
    assert errors == []
    assert "operand_visibility_requires_semantic_review" in notes


def test_multiple_outputs_and_equivalent_units() -> None:
    s = {
        "calculation": {
            "steps": [
                {"expression": "20-10", "result": "10", "unit": "ha"},
                {"expression": "10/10*100", "result": "100", "unit": "%"},
            ],
            "final_result": "10",
            "final_unit": "hectares",
        }
    }
    assert (
        arithmetic_review(s, "Area increased from 10 to 20 ha. Calculate change and percent.", "10 ha; 100%.")[0] == []
    )
    s = {
        "calculation": {
            "steps": [{"expression": "41.32*4/4", "result": "41.32", "unit": "R$/kg"}],
            "final_result": "41.32",
            "final_unit": "R$/kg",
        }
    }
    assert arithmetic_review(s, "Four weeks at R$ 41,32/kg each.", "R$ 41,32/kg.")[0] == []


def test_whitespace_only_anchor_and_probe_changes() -> None:
    evidence = {"chunks": [{"chunk_id": "x", "text": "The crop\nneeds 20 kg of nitrogen.", "role": "primary"}]}
    anchor = {"chunk_id": "x", "quote": "The crop needs 20 kg of nitrogen."}
    assert anchors_valid([anchor], evidence)
    assert not anchors_valid([{**anchor, "quote": "The crop needs 30 kg of nitrogen."}], evidence)
    topic = {"topic_id": "1", "topic": "nitrogen", "source_scope": "x", "evidence_anchors": [anchor]}
    accepted, rejected = partition_topics({"topics": [topic, topic]}, evidence)
    assert accepted == [topic] and len(rejected) == 1
    assert accepted[0]["evidence_anchors"][0]["quote"] == anchor["quote"]


def test_absent_auxiliary_metadata_is_reviewed_not_certified() -> None:
    errors, notes = arithmetic_review({"calculation": None}, "What is 2+2?", "4")
    assert errors == [] and notes == ["calculation_metadata_missing_or_malformed"]


def test_explicit_nested_assistant_and_metadata_are_recovered_losslessly() -> None:
    from jobs.agro_synth.revisions.heuristics_v2 import normalize_sample

    original_question = "Count the two supplied items."
    original_answer = "There are two items."
    sample = {"messages": [{"role": "user", "content": original_question, "assistant": original_answer}]}
    normalize_sample(sample)
    assert sample["messages"] == [
        {"role": "user", "content": original_question},
        {"role": "assistant", "content": original_answer},
    ]
    sample = {
        "messages": [
            {"role": "user", "content": original_question},
            {
                "role": "assistant",
                "content": original_answer,
                "answer_summary": "Two items",
                "calculation": {"steps": []},
            },
        ]
    }
    normalize_sample(sample)
    assert sample["answer_summary"] == "Two items" and sample["calculation"] == {"steps": []}
    assert set(sample["messages"][1]) == {"role", "content"}
    assert [m["content"] for m in sample["messages"]] == [original_question, original_answer]
    sample = {
        "messages": [
            {"role": "assistant", "content": "A", "answer_summary": "First"},
            {"role": "assistant", "content": "B", "answer_summary": "Different"},
        ]
    }
    normalize_sample(sample)
    assert "answer_summary" not in sample


def test_verified_rows_can_be_noncontiguous_without_changing_cells() -> None:
    source = '| C4 | "POSSE" | 22.5 |\n| C4 | "POSSE" | 22.6 |\n| C4 | "POSSE" | 22.4 |'
    evidence = {"chunks": [{"chunk_id": "x", "text": source, "role": "primary"}]}
    quote = '| C4 | "POSSE" | 22.4 |\n| C4 | "POSSE" | 22.5 |\n| C4 | "POSSE" | 22.6 |'
    assert anchors_valid([{"chunk_id": "x", "quote": quote}], evidence)
    assert not anchors_valid([{"chunk_id": "x", "quote": quote.replace("22.6", "99.6")}], evidence)
    assert anchors_valid([{"chunk_id": "x", "quote": '"C4 | "POSSE" | 22.5 |'}], evidence)


def test_numeric_cell_quotes_do_not_collapse_identifiers_or_boolean_meanings() -> None:
    evidence = {"chunks": [{"chunk_id": "x", "text": '| C1 | 0 | "001" | false |', "role": "primary"}]}
    assert anchors_valid([{"chunk_id": "x", "quote": '| C1 | "0" | "001" | false |'}], evidence)
    assert not anchors_valid([{"chunk_id": "x", "quote": "| C1 | 0 | 1 | false |"}], evidence)
    assert not anchors_valid([{"chunk_id": "x", "quote": '| C1 | 0 | "001" | null |'}], evidence)


def test_separate_tables_supply_separate_counts() -> None:
    question = "| Name |\n|---|\n" + "| species |\n" * 13 + "\nOther list:\n| Name |\n|---|\n| first |\n| second |\n"
    assert 13 in available_numbers(question) and 2 in available_numbers(question)


def test_factual_short_answer_is_not_a_question_echo_and_inline_inputs_suffice() -> None:
    from jobs.agro_synth.revisions.heuristics_v2 import check_sample

    settings = {"min_answer_chars": 20, "echo_edit_distance": 20}
    anchor = {"chunk_id": "x", "quote": "The source states the factual values used for this check."}
    evidence = {"chunks": [{"chunk_id": "x", "text": anchor["quote"], "role": "primary"}]}
    sample = {
        "messages": [
            {
                "role": "user",
                "content": "Qual foi o percentual da área plantada de milho da 2ª safra em relação ao total geral em Pernambuco no ano de 2016?",
            },
            {
                "role": "assistant",
                "content": "Em 2016, o percentual da área plantada de milho da 2ª safra em relação ao total geral em Pernambuco foi de 49,44%.",
            },
        ],
        "answer_summary": "49.44 percent",
        "evidence_anchors": [anchor],
    }
    assert "question_answer_echo" not in check_sample(sample, evidence, "normal_qa", settings)
    sample["messages"][0]["content"] = "Calcule a média dos preços da tabela abaixo: R$ 20,80/kg e R$ 20,76/kg."
    sample["messages"][1]["content"] = "A média aritmética é de R$ 20,78/kg."
    sample["calculation"] = {
        "steps": [{"expression": "(20.80+20.76)/2", "result": "20.78"}],
        "final_result": "20.78",
        "final_unit": "R$/kg",
    }
    assert "missing_referenced_material" not in check_sample(sample, evidence, "arithmetic", settings)


def test_repetition_for_distinct_entities_is_not_automatically_a_loop() -> None:
    from jobs.agro_synth.revisions.heuristics_v2 import check_sample

    settings = {"min_answer_chars": 20, "echo_edit_distance": 20}
    repeated = "Filtros: Tipo de Imóvel IRU, Módulo Fiscal 0 a 4, Condição Aguardando análise, Situação Ativo."
    sample = {
        "messages": [
            {"role": "user", "content": "Compare os dois municípios."},
            {
                "role": "assistant",
                "content": "Município A\n\n" + repeated + "\n\nDados A\n\nMunicípio B\n\n" + repeated + "\n\nDados B",
            },
        ],
        "answer_summary": "Two municipalities",
        "evidence_anchors": [{"chunk_id": "x", "quote": repeated}],
    }
    evidence = {"chunks": [{"chunk_id": "x", "text": repeated, "role": "primary"}]}
    assert "paragraph_loop" not in check_sample(sample, evidence, "comparison", settings)
    sample["messages"][1]["content"] = "\n\n".join([repeated] * 3)
    assert "paragraph_loop" not in check_sample(sample, evidence, "comparison", settings)


def test_all_manual_case_decisions_match_saved_replay_and_missing_input_list() -> None:
    root = Path(__file__).parents[1] / "validation"
    manual = read_json(root / "heuristics_v2_manual_review.json")
    replay = read_json(root / "heuristics_v2_replay.json")
    actual = {r["sample_id"]: r for r in replay["records"]}
    assert len(manual["records"]) == len(actual) == 100
    missing = set(read_json(root / "manual_review_missing_inputs.json"))
    unresolved = set()
    for case in manual["records"]:
        if case["manual_decision"] == "unresolved_original_reply_missing":
            unresolved.add(case["sample_id"])
        else:
            eligible = actual[case["sample_id"]]["eligible_for_judging"]
            assert case["manual_decision"] == ("eligible_for_judging" if eligible else "reject")
        assert case["manual_reason"]
    assert unresolved == missing and len(unresolved) == 12


@pytest.mark.parametrize(
    "answer",
    [
        "Sim.",
        "Nitrogênio.",
        "What is the crop?",
        "See the table below.",
        "As an AI language model, I can explain the crop.",
        "[TODO] This is source text being discussed.",
        "\n\n".join(["The same calculation legitimately applies to each region in this comparison."] * 4),
        "Let me recheck the same calculation. Vamos re-verificar o cálculo.",
    ],
)
def test_removed_content_heuristics_cannot_reject_any_more(answer: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from jobs.agro_synth import heuristics as legacy
    from jobs.agro_synth.revisions.heuristics_v2 import check_sample

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("The revised gate must never call the legacy content heuristics")

    monkeypatch.setattr(legacy, "check_sample", forbidden)
    evidence = {"chunks": [{"chunk_id": "x", "text": "The crop is maize.", "role": "primary"}]}
    sample = {
        "messages": [{"role": "user", "content": "What is the crop?"}, {"role": "assistant", "content": answer}],
        "evidence_anchors": [{"chunk_id": "x", "quote": "maize"}],
    }
    assert check_sample(sample, evidence, "normal_qa", {"min_answer_chars": 20, "echo_edit_distance": 20}) == []


def test_wrong_auxiliary_arithmetic_is_not_a_structural_rejection() -> None:
    from jobs.agro_synth.revisions.heuristics_v2 import check_sample

    evidence = {"chunks": [{"chunk_id": "x", "text": "The values are 598 and 997.", "role": "primary"}]}
    sample = {
        "messages": [
            {"role": "user", "content": "Compute 598/997*100."},
            {"role": "assistant", "content": "The answer is 60.00 percent."},
        ],
        "evidence_anchors": [{"chunk_id": "x", "quote": "598 and 997"}],
        "calculation": {"steps": [{"expression": "598/997*100", "result": "60.00"}], "final_result": "60.00"},
    }
    assert check_sample(sample, evidence, "arithmetic", {}) == []
    assert "incorrect_calculation_requires_semantic_review" in sample["heuristic_review_notes"]
    sample["messages"][1]["content"] = " "
    assert check_sample(sample, evidence, "arithmetic", {}) == ["empty_message"]
