# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from jobs.agro_synth.policy import canonical
from jobs.agro_synth.preparation import check_qwen, smoke


def test_qwen_checker_saves_failures_and_reuses_completed_checks(tmp_path: Path, monkeypatch: Any) -> None:
    class Model:
        model_name = "test"
        calls = 0
        closed = 0

        async def agenerate(self, **kwargs: Any) -> tuple[dict, list]:
            self.calls += 1
            assert kwargs["max_correction_steps"] == 2
            return {"valid": False, "issues": ["A real source mismatch"]}, []

        async def aclose(self) -> None:
            self.closed += 1

    model = Model()

    class Designer:
        def __init__(self, **kwargs: Any) -> None:
            pass

        def get_models(self, *args: Any, **kwargs: Any) -> dict:
            config = kwargs["model_configs"][0]
            assert config.inference_parameters.extra_body["chat_template_kwargs"]["enable_thinking"] is False
            return {"review": model}

    monkeypatch.setattr(check_qwen, "DataDesigner", Designer)
    cases = [{"case_id": "case", "task": "Check the data"}]
    for _ in range(2):
        report = asyncio.run(
            check_qwen.run(cases, tmp_path, model_name="test", api_base="http://unused.test/v1", concurrency=2)
        )
        assert report["flagged"] == 1 and report["errors"] == 0
    assert model.calls == 1 and model.closed == 2


def test_smoke_preserves_invalid_judge_responses_and_does_not_repeat_completed_calls(
    tmp_path: Path, monkeypatch: Any
) -> None:
    class Backend:
        calls = 0

        def __init__(self, settings: dict) -> None:
            self.resolved_models = {"judge": "test"}

        async def complete(self, role: str, prompt: str) -> str:
            type(self).calls += 1
            return canonical({"native_response": ":", "stage": "judge"})

        def usage(self) -> dict:
            return {}

        async def close(self) -> None:
            pass

    async def generate(backend: Any, request: dict) -> str:
        return canonical(
            {"messages": [{"role": "user", "content": "Question"}, {"role": "assistant", "content": "Answer"}]}
        )

    monkeypatch.setattr(smoke, "TurnBackend", Backend)
    monkeypatch.setattr(smoke.pipeline, "generate", generate)
    cases = [{"case_id": "one", "request": {"category": "normal_qa", "evidence": {"chunks": []}}}]
    for _ in range(2):
        result = asyncio.run(smoke.check(cases, tmp_path, 2))
        assert result["records"][0]["error_type"] == "ValueError"
        assert result["records"][0]["sample"]["messages"]
    assert Backend.calls == 1
    assert len(list((tmp_path / "judge_responses").glob("*.json"))) == 1


def test_qwen_transport_retry_preserves_original_error_record(tmp_path: Path, monkeypatch: Any) -> None:
    class Model:
        calls = 0

        async def agenerate(self, **kwargs: Any) -> tuple[dict, list]:
            self.calls += 1
            if self.calls == 1:
                raise ConnectionError("Temporary endpoint outage")
            return {"valid": True, "issues": []}, []

        async def aclose(self) -> None:
            pass

    model = Model()

    class Designer:
        def __init__(self, **kwargs: Any) -> None:
            pass

        def get_models(self, *args: Any, **kwargs: Any) -> dict:
            return {"review": model}

    monkeypatch.setattr(check_qwen, "DataDesigner", Designer)
    cases = [{"case_id": "case", "task": "Check"}]
    first = asyncio.run(
        check_qwen.run(cases, tmp_path, model_name="test", api_base="http://unused.test", concurrency=2)
    )
    assert first["errors"] == 1
    resumed = asyncio.run(
        check_qwen.run(
            cases, tmp_path, model_name="test", api_base="http://unused.test", concurrency=2, retry_errors=True
        )
    )
    assert resumed["valid"] == 1 and model.calls == 2
    assert len(list((tmp_path / "prior_errors").glob("*.json"))) == 1


def test_diagnostics_disallow_parallel_batches_and_large_connection_limits(tmp_path: Path, monkeypatch: Any) -> None:
    import pytest

    from jobs.agro_synth.preparation import test_connections
    from jobs.agro_synth.preparation.test_connections import exclusive_test_batch, validate_concurrency

    monkeypatch.setattr(test_connections, "LOCK_ROOT", tmp_path)

    for invalid in (0, 3, 64):
        with pytest.raises(ValueError):
            validate_concurrency(invalid)
    with exclusive_test_batch(2):
        with pytest.raises(RuntimeError, match="Another Qwen"):
            with exclusive_test_batch(1):
                pass
    with exclusive_test_batch(1):
        pass


def test_checker_bounds_actual_calls_even_when_many_cases_are_queued(tmp_path: Path, monkeypatch: Any) -> None:
    class Model:
        active = 0
        peak = 0

        async def agenerate(self, **kwargs: Any) -> tuple[dict, list]:
            self.active += 1
            self.peak = max(self.peak, self.active)
            await asyncio.sleep(0)
            self.active -= 1
            return {"valid": True, "issues": []}, []

        async def aclose(self) -> None:
            pass

    model = Model()

    class Designer:
        def __init__(self, **kwargs: Any) -> None:
            pass

        def get_models(self, *args: Any, **kwargs: Any) -> dict:
            return {"review": model}

    monkeypatch.setattr(check_qwen, "DataDesigner", Designer)
    cases = [{"case_id": str(i), "task": f"Check {i}"} for i in range(10)]
    result = asyncio.run(
        check_qwen.run(cases, tmp_path, model_name="test", api_base="http://unused.test", concurrency=2)
    )
    assert result["valid"] == 10 and model.peak == 2
