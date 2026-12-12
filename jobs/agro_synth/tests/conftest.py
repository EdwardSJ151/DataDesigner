# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def no_external_embedding_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unit fixtures use scripted models; live embedding validation runs in the pilot."""
    monkeypatch.setenv("AGRO_SEMANTIC_DEDUP", "0")
