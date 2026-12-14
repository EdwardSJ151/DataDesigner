# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml

from jobs.agro_synth.sauron import supervise
from jobs.agro_synth.sauron.preflight import verify_versions
from jobs.agro_synth.sauron.runtime import IMAGE, VLLM_VERSION
from jobs.agro_synth.sauron.server_preflight import (
    OFFICIAL_NCCL_OVERRIDE,
    OFFICIAL_TELEMETRY_WARNINGS,
    validate_pip_check,
)


def test_server_and_client_context_and_model_match() -> None:
    command = supervise.server_command("/image/bin/vllm")
    assert command[:2] == ["/image/bin/vllm", "serve"]
    assert VLLM_VERSION.replace(".", "") in supervise.SERVED_MODEL
    config = json.loads((Path(__file__).parents[1] / "config.qwen.example.json").read_text())
    assert command[command.index("--max-model-len") + 1] == "131072"
    assert all(role["context_window"] == 131072 for role in config["models"].values())
    assert command[command.index("--revision") + 1] == supervise.REVISION
    assert command[command.index("--tokenizer-revision") + 1] == supervise.REVISION
    assert command[command.index("--served-model-name") + 1] == supervise.SERVED_MODEL
    assert json.loads(command[command.index("--engram-config") + 1]) == {"cpu_offload": True}
    assert "--enable-auto-tool-choice" not in command and "--tool-call-parser" not in command
    assert command[command.index("--reasoning-parser") + 1] == "qwen3"
    assert command[command.index("--host") + 1] == "127.0.0.1"
    assert command[command.index("--dtype") + 1] == "bfloat16"
    assert command[command.index("--kv-cache-dtype") + 1] == "fp8"
    assert command[command.index("--attention-config.indexer_kv_dtype") + 1] == "fp8"
    pilot, full = supervise.client_command(3, True), supervise.client_command(0, False)
    assert "--no-publish" in pilot and "--no-publish" not in full
    assert "--pilot-per-type" not in full
    assert pilot[pilot.index("--output") + 1] == full[full.index("--output") + 1]
    with pytest.raises(ValueError):
        supervise.client_command(-1, True)


def test_sauron_yaml_uses_supported_fields_and_bounded_allocations() -> None:
    root = Path(__file__).parents[1]
    allowed = {"name", "image", "gpus", "vram", "memory", "max_time", "workspace", "script", "env"}
    for name, limit in (("full", "48h"), ("full-turns-v3", "48h"), ("judge", "48h")):
        yaml_path = root / "sauron" / f"{name}.yaml"
        job = yaml.safe_load(yaml_path.read_text())
        assert set(job) <= allowed
        assert job["image"] == IMAGE == "vllm/vllm-openai:v0.34.0"
        assert job["gpus"] == 1 and job["max_time"] == limit
        assert "HF_TOKEN" not in job["env"]
        # Sauron resolves the script relative to the submitted YAML, not the workspace.
        assert (yaml_path.parent / job["script"]).is_file()
        assert int(job["env"]["AGRO_RUN_SECONDS"]) < int(limit[:-1]) * 3600


def test_judge_launcher_selects_only_continuation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGRO_STAGE", "judge")
    command = supervise.client_command(3, False)
    assert command[2] == "jobs.agro_synth.sauron.judge_continue"
    assert "run" not in command and "--pilot-per-type" not in command
    assert command[command.index("--output") + 1] == "runs/agro-b200-v2"
    server = supervise.server_command("/image/bin/vllm")
    assert "--reasoning-parser" not in server
    assert "--tool-call-parser" not in server
    assert "--enable-auto-tool-choice" not in server
    assert json.loads(server[server.index("--default-chat-template-kwargs") + 1]) == {"enable_thinking": False}


def test_startup_and_runtime_fail_on_server_exit(monkeypatch: pytest.MonkeyPatch) -> None:
    dead = Mock(returncode=7)
    dead.poll.return_value = 7
    alive = Mock()
    alive.poll.return_value = None
    stop = threading.Event()
    monkeypatch.setattr(supervise, "healthy", lambda _: False)
    with pytest.raises(RuntimeError, match="startup"):
        supervise.wait_ready(dead, time.monotonic() + 1, stop)
    with pytest.raises(RuntimeError, match="while generating"):
        supervise.monitor(dead, alive, time.monotonic() + 1, stop)
    assert supervise.monitor(alive, alive, time.monotonic() - 1, stop) == 124
    stop.set()
    assert supervise.monitor(alive, alive, time.monotonic() + 1, stop) == 143
    with pytest.raises(TimeoutError):
        supervise.wait_ready(alive, time.monotonic() + 1, stop)


def test_supervisor_runs_client_and_cleans_up_server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("jobs.agro_synth.sauron.model_view.prepare_model", lambda *_: tmp_path / "model")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AGRO_VLLM_EXECUTABLE", "unused-in-test")
    monkeypatch.setenv("AGRO_JOB_STARTED_AT", str(time.time()))
    monkeypatch.setenv("AGRO_RUN_SECONDS", "10")
    monkeypatch.setenv("AGRO_PILOT_PER_TYPE", "3")
    monkeypatch.setenv("AGRO_NO_PUBLISH", "1")
    monkeypatch.setattr(supervise, "healthy", lambda _: True)
    processes: list[subprocess.Popen] = []
    original_popen = subprocess.Popen

    def spawn(*args: object, **kwargs: object) -> subprocess.Popen:
        process = original_popen(*args, **kwargs)
        processes.append(process)
        return process

    monkeypatch.setattr(supervise.subprocess, "Popen", spawn)
    monkeypatch.setattr(supervise, "server_command", lambda *_: [sys.executable, "-c", "import time; time.sleep(30)"])
    code = (
        "import os,json; from pathlib import Path; "
        "Path('env.json').write_text(json.dumps({k:v for k,v in os.environ.items() "
        "if k in ['AGRO_API_BASE','AGRO_GENERATION_MODEL']}))"
    )
    monkeypatch.setattr(supervise, "client_command", lambda *_: [sys.executable, "-c", code])
    old_handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        assert supervise.main() == 0
    finally:
        for sig, handler in old_handlers.items():
            signal.signal(sig, handler)
        for process in processes:
            supervise.terminate(process, grace_seconds=0.1)
    captured = json.loads((tmp_path / "env.json").read_text())
    assert captured["AGRO_API_BASE"] == supervise.API_BASE
    assert captured["AGRO_GENERATION_MODEL"] == supervise.SERVED_MODEL
    assert all(process.poll() is not None for process in processes)
    with pytest.raises(ProcessLookupError):
        os.killpg(processes[0].pid, 0)


def test_stop_escalates_when_process_ignores_term() -> None:
    process = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); print('ready',flush=True); time.sleep(30)",
        ],
        start_new_session=True,
        stdout=subprocess.PIPE,
        text=True,
    )
    assert process.stdout is not None
    try:
        assert process.stdout.readline().strip() == "ready"
        supervise.terminate(process, grace_seconds=0.01)
        assert process.returncode == -signal.SIGKILL
    finally:
        supervise.terminate(process, grace_seconds=0.01)
        process.stdout.close()


def test_server_dependency_audit_rejects_new_conflicts() -> None:
    assert validate_pip_check(0, "No broken requirements found.\n") == []
    assert validate_pip_check(1, OFFICIAL_NCCL_OVERRIDE) == [OFFICIAL_NCCL_OVERRIDE]
    baseline = [OFFICIAL_NCCL_OVERRIDE, *OFFICIAL_TELEMETRY_WARNINGS]
    assert validate_pip_check(1, "\n".join(baseline)) == baseline
    with pytest.raises(RuntimeError, match="Unexpected server"):
        validate_pip_check(1, OFFICIAL_NCCL_OVERRIDE + "\nother-package requires missing-library")
    with pytest.raises(RuntimeError, match="Unexpected server"):
        validate_pip_check(2, "")


def test_client_version_audit_checks_every_pin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lock = tmp_path / "requirements.lock"
    lock.write_text("# Comment\nfirst==1.0\nsecond==2.0\n")
    versions = {
        "first": "1.0",
        "second": "2.0",
        **{name: "0.0.0+agro.local" for name in ("data-designer", "data-designer-config", "data-designer-engine")},
    }
    monkeypatch.setattr("importlib.metadata.version", versions.__getitem__)
    assert verify_versions(lock) == versions
    versions["second"] = "2.1"
    with pytest.raises(RuntimeError, match="second"):
        verify_versions(lock)


def test_failed_server_prints_actual_error_in_batch_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    monkeypatch.setattr("jobs.agro_synth.sauron.model_view.prepare_model", lambda *_: tmp_path / "model")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AGRO_VLLM_EXECUTABLE", "unused-in-test")
    monkeypatch.setenv("AGRO_JOB_STARTED_AT", str(time.time()))
    monkeypatch.setenv("AGRO_RUN_SECONDS", "10")
    monkeypatch.setattr(
        supervise,
        "server_command",
        lambda *_: [sys.executable, "-c", "print('actual startup failure',flush=True); raise SystemExit(1)"],
    )
    monkeypatch.setattr(supervise, "healthy", lambda _: False)
    handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        with pytest.raises(RuntimeError, match="startup"):
            supervise.main()
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
    assert "actual startup failure" in capsys.readouterr().err


def test_server_log_tail_is_bounded(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    path = tmp_path / "server.log"
    path.write_text("earliest line\n" + "x\n" * 40000 + "last error\n")
    supervise.show_server_error(path)
    output = capsys.readouterr().err
    assert "last error" in output and "earliest line" not in output
    assert len(output) < 1000


def test_new_nvidia_model_is_pinned() -> None:
    assert supervise.MODEL == "nvidia/Qwen3.8-Flash-Next-FP4-Local"
    assert supervise.REVISION == "b9ce18a6887e18c089fdea8509a33e63429a3300"
    assert "fp4local" in supervise.SERVED_MODEL


def test_separate_turn_launcher_has_separate_checkpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGRO_GENERATION_REVISION", "v3")
    command = supervise.client_command(0, False)
    assert command[2] == "jobs.agro_synth.turns.run"
    assert command[command.index("--output") + 1] == "runs/agro-b200-turns-v3-r2"
    assert command[command.index("--chunks-root") + 1] == "inputs/ready-v3/chunks_v2"
    monkeypatch.setenv("AGRO_STAGE", "judge")
    command = supervise.client_command(0, True)
    assert command[2] == "jobs.agro_synth.turns.run"
    assert command[command.index("--stage") + 1] == "judge"
    monkeypatch.setenv("AGRO_GENERATION_REVISION", "invalid")
    with pytest.raises(ValueError, match="revision"):
        supervise.client_command(0, False)


def test_launcher_checks_selected_embedding_interpreter_before_generation() -> None:
    script = (Path(__file__).parents[1] / "sauron/launch.sh").read_text()
    selected = '"$AGRO_EMBEDDING_PYTHON" -m jobs.agro_synth.embedding_worker --check'
    assert selected in script
    assert script.index(selected) < script.index("source .venv-sauron-client/bin/activate")
    assert script.index(selected) < script.index("exec python3 -m jobs.agro_synth.sauron.supervise")


def test_v3_judge_yaml_resumes_full_output(monkeypatch: pytest.MonkeyPatch) -> None:
    root = Path(__file__).parents[1] / "sauron"
    job = yaml.safe_load((root / "judge-turns-v3.yaml").read_text())
    full = yaml.safe_load((root / "full-turns-v3.yaml").read_text())
    assert job["env"] == {**full["env"], "AGRO_STAGE": "judge"}
    assert (root / job["script"]).is_file()
    for key, value in job["env"].items():
        monkeypatch.setenv(key, value)
    command = supervise.client_command(0, False)
    assert command[command.index("--output") + 1] == "runs/agro-b200-turns-v3-r2"
    assert command[-2:] == ["--stage", "judge"]
