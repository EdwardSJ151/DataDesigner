# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import fcntl
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

# Two logical diagnostic requests permit at most two active generation connections
# plus two retained judge connections. Never overlap independent test batches.
MAX_TEST_REQUESTS = 2
LOCK_ROOT = Path("/tmp")


def validate_concurrency(concurrency: int) -> None:
    if not 1 <= concurrency <= MAX_TEST_REQUESTS:
        raise ValueError(f"Diagnostic concurrency must be between 1 and {MAX_TEST_REQUESTS}")


@contextmanager
def exclusive_test_batch(concurrency: int) -> Iterator[None]:
    validate_concurrency(concurrency)
    path = LOCK_ROOT / f"agro-qwen-tests-{os.getuid()}.lock"
    with path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another Qwen diagnostic batch is running; finish it before starting this one") from exc
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)
