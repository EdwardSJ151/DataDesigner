# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from copy import deepcopy

import pytest

from jobs.agro_synth.delivery_audit import audit, validate_row


def row() -> dict:
    license = {"id": None, "status": "not_specified_in_archive"}
    source = {
        "file_name": "source.xml",
        "document_title": "Actual paper title",
        "source_url": "https://source.invalid/paper",
        "source_id": "work",
        "license": license,
    }
    return {
        "sample_id": "one",
        "content_type": "mixed",
        "frente": "mixed",
        "category": "evidence_reasoning",
        "subtipo": "evidence_reasoning",
        "fonte": {
            "arquivo": source["file_name"],
            "documento": source["document_title"],
            "url": source["source_url"],
            "source_id": "work",
        },
        "source_metadata": source,
        "licenca": license,
        "contributing_sources": [source],
        "evidence_quote": [{"text": "Original verified passage", "source_chunk_ids": ["work__1"]}],
        "messages": [
            {"role": "user", "content": "What follows from these results?"},
            {"role": "assistant", "content": "A qualified conclusion."},
        ],
        "assistant_reasoning": [{"message_index": 1, "reasoning_content": "Original returned trace"}],
        "com_contexto": False,
        "context_message_indices": [],
        "judge": {"score": 4, "reason": "Resolved assessment"},
        "nota_validador": 4,
    }


def test_unknown_license_is_preserved_without_inventing_permission() -> None:
    item = row()
    before = deepcopy(item)
    validate_row(item)
    assert item == before and item["licenca"]["id"] is None
    assert audit([item])["license_statuses_preserved"] == {"not_specified_in_archive": 1}


@pytest.mark.parametrize(
    "field,value",
    [
        ("fonte", {}),
        ("evidence_quote", []),
        ("assistant_reasoning", [{"message_index": 0, "reasoning_content": "Wrong turn"}]),
        ("nota_validador", 5),
        ("com_contexto", True),
        ("frente", "structured"),
    ],
)
def test_delivery_audit_detects_metadata_and_trace_corruption(field: str, value: object) -> None:
    item = row()
    item[field] = value
    report = audit([item])
    assert not report["passed"] and report["errors"][0]["sample_id"] == "one"
    with pytest.raises(ValueError):
        validate_row(item)


def test_catalogue_check_catches_consistently_wrong_source_or_license() -> None:
    item = row()
    catalogue = {"work": deepcopy(item["source_metadata"])}
    validate_row(item, catalogue)
    item["fonte"]["documento"] = item["source_metadata"]["document_title"] = "Wrong title"
    with pytest.raises(ValueError, match="reviewed catalogue"):
        validate_row(item, catalogue)


def test_contributing_source_license_and_primary_membership_are_checked() -> None:
    item = row()
    catalogue = {"work": deepcopy(item["source_metadata"])}
    item["contributing_sources"] = [deepcopy(item["source_metadata"])]
    item["contributing_sources"][0]["license"]["status"] = "invented_permission"
    with pytest.raises(ValueError, match="Contributing source"):
        validate_row(item, catalogue)
    other = deepcopy(catalogue["work"])
    other["source_id"] = "other"
    item["contributing_sources"] = [other]
    with pytest.raises(ValueError, match="Primary source missing"):
        validate_row(item)
