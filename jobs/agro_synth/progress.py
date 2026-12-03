# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import sys
import time
from collections import Counter
from typing import Any


class Progress:
    """Display stage bars interactively and periodic counters in batch logs."""

    def __init__(self, totals: dict[str, int], quiet: bool = False) -> None:
        self.totals = totals
        self.counts: Counter = Counter()
        self.quiet = quiet
        self.last_log = 0.0
        self.view: Any = None
        self.tasks: dict[str, Any] = {}
        if not quiet and sys.stderr.isatty():
            from rich.console import Console
            from rich.progress import BarColumn, TaskProgressColumn, TimeRemainingColumn
            from rich.progress import Progress as RichProgress

            self.view = RichProgress(
                "{task.description}",
                BarColumn(),
                TaskProgressColumn(),
                "{task.completed}/{task.total}",
                TimeRemainingColumn(),
                console=Console(stderr=True),
            )
            self.tasks = {stage: self.view.add_task(stage, total=total) for stage, total in totals.items()}
            self.view.start()

    def advance(self, stage: str, amount: int = 1, failed: bool = False) -> None:
        """Count attempted work, heuristic outcomes and skipped/unsupported slots."""
        self.counts[stage] += amount
        if failed:
            self.counts[f"{stage}_failed"] += amount
        if self.view is not None and stage in self.tasks:
            self.view.update(self.tasks[stage], completed=self.counts[stage])
        if self.view is not None and stage in ("heuristic_pass", "heuristic_reject"):
            self.view.update(
                self.tasks["generation"],
                description=f"generation (pass {self.counts['heuristic_pass']}, reject {self.counts['heuristic_reject']})",
            )
        now = time.monotonic()
        if not self.quiet and self.view is None and now - self.last_log >= 10:
            print(f"Progress: {dict(self.counts)}", file=sys.stderr, flush=True)
            self.last_log = now

    def close(self) -> None:
        """Finish terminal rendering and print final counters for batch jobs."""
        if self.view is not None:
            self.view.stop()
        if not self.quiet:
            print(f"Progress totals: {dict(self.counts)}", file=sys.stderr, flush=True)
