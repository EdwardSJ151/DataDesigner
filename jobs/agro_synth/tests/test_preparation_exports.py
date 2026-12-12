# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pytest
import yaml

from jobs.agro_synth.policy import read_json
from jobs.agro_synth.preparation import exports
from jobs.agro_synth.preparation.build import CATALOG
from jobs.agro_synth.turns.run import dataset_card


def test_export_preserves_generation_annotations_and_native_reasoning_arrays() -> None:
    sample = {
        "sample_id": "one",
        "messages": [{"role": "user", "content": "Question"}, {"role": "assistant", "content": "Answer"}],
        "assistant_reasoning": [{"message_index": 1, "reasoning_content": "Reasoning"}],
        "topic": {"source_scope": {"geography": "Brazil"}},
        "additional_annotation": {"a": [1, 2]},
    }
    row = exports.training_row(sample)
    assert row["messages"] == sample["messages"] and row["assistant_reasoning"] == sample["assistant_reasoning"]
    assert json.loads(row["topic"]) == sample["topic"]
    assert json.loads(row["generation_metadata"]) == {"additional_annotation": sample["additional_annotation"]}
    assert row["nota_validador"] is None
    assert list(row["judge"]) == ["reason", "score"]
    assert set(row) == set(exports.schema()["columns"])


def assert_source_fields_preserved(original: Any, loaded: Any) -> None:
    if isinstance(original, dict):
        for key, value in original.items():
            assert_source_fields_preserved(value, loaded[key])
    elif isinstance(loaded, datetime):
        assert datetime.fromisoformat(original.replace("Z", "+00:00")) == loaded
    elif isinstance(loaded, date):
        assert date.fromisoformat(original) == loaded
    else:
        assert original == loaded


def test_hf_loads_all_source_metadata_across_jsonl_shards_and_empty_optional_arrays(
    tmp_path: Path, monkeypatch: Any
) -> None:
    datasets = pytest.importorskip("datasets")
    monkeypatch.setenv("HF_DATASETS_OFFLINE", "1")
    sources = read_json(CATALOG)["sources"]
    rows = []
    for n, source in enumerate(sources):
        rows.append(
            {
                "sample_id": str(n),
                "source_id": source["source_id"],
                "source_metadata": source,
                "licenca": source["license"],
                "fonte": {
                    "arquivo": source["file_name"],
                    "documento": source["document_title"],
                    "url": source["source_url"],
                    "source_id": source["source_id"],
                },
                "messages": [
                    {"role": "user", "content": "Schema test question"},
                    {"role": "assistant", "content": "Schema test answer"},
                ],
                "assistant_reasoning": []
                if n == 0
                else [{"message_index": 1, "reasoning_content": "Separate reasoning"}],
                "topic": {"source_scope": {} if n == 0 else "scope"},
                "evidence_quote": []
                if n == 0
                else [
                    {
                        "chunk_id": "source",
                        "evidence_chunk_id": "source",
                        "source_chunk_ids": ["source"],
                        "representation": "readable_view",
                        "text": "Quote",
                    }
                ],
            }
        )
    rows[2]["assistant_reasoning_raw"] = [
        {"message_index": 1, "reasoning_content": "Supplied material. Separate reasoning"}
    ]
    rows[2]["assistant_reasoning_edits"] = [
        {
            "message_index": 1,
            "edits": [{"before": "Supplied material. ", "after": ""}],
            "trace_id": "edit-pass",
            "status": "edited",
            "error": None,
        }
    ]
    exports.write_shards(iter(rows), tmp_path / "runs/check/raw", 7)
    exports.write_shards(
        iter([{**r, "judge": {"reason": "Resolved judgment", "score": 4}, "nota_validador": 4} for r in rows]),
        tmp_path / "runs/check/filtered",
        7,
    )
    (tmp_path / "README.md").write_text(dataset_card("check", True))
    for subset in ["raw", "filtered"]:
        loaded = datasets.load_dataset(
            str(tmp_path), subset, split="train", keep_in_memory=True, cache_dir=str(tmp_path / "cache")
        )
        assert len(loaded) == 175
        for row, source in zip(loaded, sources):
            assert_source_fields_preserved(source, row["source_metadata"])
            assert row["fonte"]["arquivo"] == source["file_name"]
            assert row["licenca"]["id"] == source["license"]["id"]
            assert row["nota_validador"] == (4 if subset == "filtered" else None)
        assert loaded[0]["source_metadata"]["collected_at"].utcoffset().total_seconds() == 0
        assert loaded[0]["assistant_reasoning"] == []
        assert loaded[1]["assistant_reasoning"][0]["message_index"] == 1
        assert loaded[2]["assistant_reasoning_raw"] == rows[2]["assistant_reasoning_raw"]
        assert loaded[2]["assistant_reasoning_edits"] == rows[2]["assistant_reasoning_edits"]
        assert loaded[0]["evidence_quote"] == []
        assert loaded[1]["evidence_quote"][0]["text"] == "Quote"
        assert json.loads(loaded[0]["topic"])["source_scope"] == {}
        assert json.loads(loaded[1]["topic"])["source_scope"] == "scope"
    header = yaml.safe_load(dataset_card("check", True).split("---", 2)[1])
    assert [info["config_name"] for info in header["dataset_info"]] == ["raw", "filtered"]
