# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from jobs.agro_synth.turns.run import TurnJob, call_budget
from jobs.agro_synth.turns.selection import balanced


def test_structured_choice_is_supported_single_and_frozen() -> None:
    job = TurnJob.__new__(TurnJob)
    job.save = lambda state: None
    group = {"content_type": "structured", "group_id": "stable"}
    job.groups = [group | {"source_id": "source", "mode": "single"}]
    state = {"probes": {}}
    job.state = lambda group: state
    assert job.generation_slots(group, state) == {}
    assert "ordinary_allocation" not in state
    state["probes"] = {
        "normal_qa": {"topics": []},
        "comparison": {"topics": []},
        "arithmetic": {"topics": [{"supported_difficulties": ["medium"]}]},
    }
    assert job.generation_slots(group, state) == {"arithmetic": ["medium"]}
    state["probes"]["arithmetic"]["topics"] = []
    assert job.generation_slots(group, state) == {"arithmetic": ["medium"]}


def test_balancing_preserves_all_controls_and_counts_clarification() -> None:
    samples = [
        {
            "content_type": kind,
            "source_id": str(i % 2),
            "category": "clarification" if i == 0 else "ordinary",
            "sample_id": f"{kind}{i}",
        }
        for kind, count in (("prose", 4), ("mixed", 3), ("structured", 8))
        for i in range(count)
    ]
    chosen, report = balanced(samples)
    assert report["per_pool"] == 3
    assert len(chosen) == 9
    assert len(samples) == 15
    assert balanced(list(reversed(samples))) == (chosen, report)
    assert balanced(samples[:4])[1]["per_pool"] == 0


def test_native_budget_counts_only_one_structured_sample() -> None:
    groups = [
        {
            "content_type": "structured",
            "mode": "single",
            "chunk_ids": [str(i)],
            "group_id": str(i),
            "source_id": "source",
        }
        for i in range(4)
    ]
    report = call_budget(groups, {"clarification": {"enabled": False}})
    assert report["totals"]["generation_samples"] == 4
    assert report["totals"]["probing_calls"] == 12


def test_source_excerpt_values_are_copied_exactly() -> None:
    import pytest

    from jobs.agro_synth.turns.pipeline import render_source_excerpts

    evidence = {"chunks": [{"chunk_id": "private", "text": "| Area | Year |\n| 12 | 2025 |"}]}
    user = {
        "question": "What is the area?",
        "source_excerpts": [{"chunk_id": "private", "text": "| Area | Year |\n| 12 | 2025 |"}],
    }
    result = render_source_excerpts(user, evidence)
    assert result["context"] == evidence["chunks"][0]["text"]
    assert "private" not in result["context"]
    user["source_excerpts"][0]["text"] = "| 13 | 2025 |"
    with pytest.raises(ValueError, match="exact passage"):
        render_source_excerpts(user, evidence)


def test_structured_selection_caps_calls_and_rotates_sources() -> None:
    from collections import Counter

    from jobs.agro_synth.turns.selection import structured_candidates

    groups = [
        {"content_type": kind, "group_id": f"{kind}{i}", "source_id": f"source{i % 3}"}
        for kind, count in (("prose", 1), ("mixed", 1), ("structured", 20))
        for i in range(count)
    ]
    selected = structured_candidates(groups)
    assert len(selected) == 6
    assert Counter(group["source_id"] for group in groups if group["group_id"] in selected) == {
        "source0": 2,
        "source1": 2,
        "source2": 2,
    }


def test_line_ranges_insert_original_values_without_model_recopying() -> None:
    import pytest

    from jobs.agro_synth.turns.pipeline import render_source_excerpts

    evidence = {"chunks": [{"chunk_id": "a", "text": "Title\n| kg |\n| 12,50 |\nNote"}]}
    value = {"question": "Compare these.", "source_excerpts": [{"chunk_id": "a", "start_line": 2, "end_line": 4}]}
    assert render_source_excerpts(value, evidence)["context"] == "| kg |\n| 12,50 |\nNote"
    value["source_excerpts"][0]["end_line"] = 20
    with pytest.raises(ValueError, match="line range"):
        render_source_excerpts(value, evidence)


def test_probe_without_explicit_supported_difficulty_is_skipped() -> None:
    from jobs.agro_synth.turns.prompts import partition_supported_topics

    topic = {
        "topic_id": "a",
        "topic": "A biological mechanism",
        "source_scope": "a",
        "evidence_anchors": [{"chunk_id": "a", "quote": "Source passage"}],
        "required_companion_evidence": [],
    }
    evidence = {"chunks": [{"chunk_id": "a", "role": "primary", "text": "Source passage"}]}
    supported, rejected = partition_supported_topics({"topics": [topic]}, evidence)
    assert not supported and rejected
    topic.update(supported_difficulties=["normal"], difficulty_basis="One direct mechanism.")
    supported, rejected = partition_supported_topics({"topics": [topic]}, evidence)
    assert len(supported) == 1 and not rejected


def test_source_table_preserves_grouped_headers_units_and_values() -> None:
    from jobs.agro_synth.turns.rendering import readable_excerpt

    source = '<table><thead><tr><th rowspan="2">Dose</th><th colspan="2">Revenue</th></tr><tr><th>Urea</th><th>Nitrate</th></tr></thead><tbody><tr><td>kg/ha</td><td colspan="2">R$/ha</td></tr><tr><td>150</td><td>11,703</td><td>9,248</td></tr></tbody></table>\nFootnote: estimated.'
    rendered = readable_excerpt(source)
    assert "| Dose | Revenue | Revenue |" in rendered
    assert "| Dose | Urea | Nitrate |" in rendered
    assert "| kg/ha | R$/ha | R$/ha |" in rendered
    assert "| 150 | 11,703 | 9,248 |" in rendered
    assert rendered.endswith("Footnote: estimated.")


def test_judge_only_requires_structured_probes_before_empty_allocation(tmp_path) -> None:
    import asyncio
    from pathlib import Path

    import pytest

    from jobs.agro_synth.policy import load_settings
    from jobs.agro_synth.tests.test_job import FakeBackend, make_corpus
    from jobs.agro_synth.turns.run import TurnJob

    corpus = make_corpus(tmp_path / "seed", {"structured": 4})
    config = load_settings(Path(__file__).parents[1] / "config.example.json")
    config["clarification"] = {"enabled": False}
    job = TurnJob(corpus, corpus.groups(), config, tmp_path / "run", FakeBackend(), {}, publish=False, quiet=True)
    try:
        with pytest.raises(ValueError, match="Generation is incomplete"):
            asyncio.run(job.run("judge"))
        assert all("ordinary_allocation" not in job.state(group) for group in job.groups)
    finally:
        job.progress.close()
        job.duplicates.close()


def test_overlapping_source_ranges_are_inserted_once() -> None:
    from jobs.agro_synth.turns.pipeline import render_source_excerpts

    evidence = {"chunks": [{"chunk_id": "a", "text": "Heading\nFirst paragraph\nSecond paragraph\nNote"}]}
    user = {
        "question": "Explain this.",
        "source_excerpts": [
            {"chunk_id": "a", "start_line": 1, "end_line": 3},
            {"chunk_id": "a", "start_line": 2, "end_line": 4},
        ],
    }
    assert render_source_excerpts(user, evidence)["context"].count("First paragraph") == 1
    assert render_source_excerpts(user, evidence)["context"].endswith("Note")


def test_html_anchor_preserves_units_without_requiring_markup() -> None:
    from jobs.agro_synth.revisions.heuristics_v2 import anchors_valid

    evidence = {
        "chunks": [{"chunk_id": "a", "role": "primary", "text": "Dose of 225 kg ha<sup>-1</sup> in the trial."}]
    }
    assert anchors_valid([{"chunk_id": "a", "quote": "225 kg ha-1"}], evidence)
    assert not anchors_valid([{"chunk_id": "a", "quote": "250 kg ha-1"}], evidence)


def test_enclosing_source_range_restores_headers_before_rows() -> None:
    from jobs.agro_synth.turns.pipeline import render_source_excerpts

    text = "Municipality A\n| Area (ha) |\n|---:|\n| 12,5 |\nFootnote"
    evidence = {"chunks": [{"chunk_id": "a", "text": text}]}
    user = {
        "question": "Interpret the area.",
        "source_excerpts": [
            {"chunk_id": "a", "start_line": 3, "end_line": 5},
            {"chunk_id": "a", "start_line": 1, "end_line": 4},
        ],
    }
    assert render_source_excerpts(user, evidence)["context"] == text


def test_equal_values_from_different_sources_are_not_silently_removed() -> None:
    from jobs.agro_synth.turns.pipeline import render_source_excerpts

    evidence = {"chunks": [{"chunk_id": key, "text": "| 12,5 |"} for key in ["a", "b"]]}
    user = {
        "question": "Compare the reported values.",
        "source_excerpts": [{"chunk_id": key, "start_line": 1, "end_line": 1} for key in ["a", "b"]],
    }
    assert render_source_excerpts(user, evidence)["context"].count("| 12,5 |") == 2


def test_selected_table_rows_keep_headers_and_constant_scope() -> None:
    from jobs.agro_synth.turns.pipeline import render_source_excerpts

    source = "# Source\n\n## Valores comuns às observações\n- Unit: kg\n- Year: 2026\n\n## Observações\n| State | Price |\n|---|---:|\n| PR | 1,20 |\n| SC | 1,05 |"
    user = {"question": "Compare these.", "source_excerpts": [{"chunk_id": "a", "start_line": 10, "end_line": 10}]}
    context = render_source_excerpts(user, {"chunks": [{"chunk_id": "a", "text": source}]})["context"]
    assert "Unit: kg" in context and "Year: 2026" in context
    assert "| State | Price |" in context and "| PR | 1,20 |" in context
    assert "| SC | 1,05 |" not in context


def test_selected_html_row_keeps_its_complete_table() -> None:
    from jobs.agro_synth.turns.pipeline import render_source_excerpts

    source = "<table>\n<tr><th>Rate (kg/ha)</th></tr>\n<tr><td>25</td></tr>\n</table>"
    user = {"question": "Read this rate.", "source_excerpts": [{"chunk_id": "a", "start_line": 3, "end_line": 3}]}
    context = render_source_excerpts(user, {"chunks": [{"chunk_id": "a", "text": source}]})["context"]
    assert "Rate (kg/ha)" in context and "25" in context and "<tr>" not in context


def test_selected_rows_include_only_their_referenced_note_definitions() -> None:
    from jobs.agro_synth.turns.pipeline import render_source_excerpts

    source = "| State | Value | Notes |\n|---|---:|---|\n| PR | 1,20 | Nota 9 |\n| SC | 1,05 | Nota 10 |\n\n### Nota 9\nSource scope for Paraná.\n\n### Nota 10\nSource scope for Santa Catarina."
    user = {"question": "Interpret this.", "source_excerpts": [{"chunk_id": "a", "start_line": 3, "end_line": 3}]}
    context = render_source_excerpts(user, {"chunks": [{"chunk_id": "a", "text": source}]})["context"]
    assert "| State | Value | Notes |" in context and "Source scope for Paraná." in context
    assert "Source scope for Santa Catarina." not in context


def test_selected_table_rows_keep_source_units_declared_above_common_fields() -> None:
    from jobs.agro_synth.turns.pipeline import render_source_excerpts

    source = "# Land cover\n- annual column units: ha: y2024; y2025\n- table: collection: coverage_10m_collection_4\n\n## Valores comuns às observações\n- Geography type: states\n\n## Observações\n| State | 2024 | 2025 |\n|---|---:|---:|\n| RO | 7.769.783,21 | 7.730.603,04 |\n| PA | 19.194.939,84 | 19.097.927,35 |"
    user = {"question": "Compare the years.", "source_excerpts": [{"chunk_id": "a", "start_line": 11, "end_line": 11}]}
    context = render_source_excerpts(user, {"chunks": [{"chunk_id": "a", "text": source}]})["context"]
    assert "annual column units: ha: y2024; y2025" in context
    assert "collection: coverage_10m_collection_4" in context
    assert "Geography type: states" in context
    assert "| RO | 7.769.783,21 | 7.730.603,04 |" in context
    assert "| PA |" not in context
