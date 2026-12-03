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
from jobs.agro_synth.sauron.server_preflight import OFFICIAL_NCCL_OVERRIDE, validate_pip_check


def test_server_and_client_context_and_model_match() -> None:
    command = supervise.server_command("/image/bin/vllm")
    config = json.loads((Path(__file__).parents[1] / "config.qwen.example.json").read_text())
    assert command[command.index("--max-model-len") + 1] == "131072"
    assert all(role["context_window"] == 131072 for role in config["models"].values())
    assert command[command.index("--revision") + 1] == supervise.REVISION
    assert command[command.index("--tokenizer-revision") + 1] == supervise.REVISION
    assert command[command.index("--served-model-name") + 1] == supervise.SERVED_MODEL
    assert json.loads(command[command.index("--engram-config") + 1]) == {"cpu_offload": True}
    assert command[command.index("--host") + 1] == "127.0.0.1"
    pilot, full = supervise.client_command(3, True), supervise.client_command(0, False)
    assert "--no-publish" in pilot and "--no-publish" not in full
    assert "--pilot-per-type" not in full
    assert pilot[pilot.index("--output") + 1] == full[full.index("--output") + 1]
    with pytest.raises(ValueError):
        supervise.client_command(-1, True)


def test_sauron_yaml_uses_supported_fields_and_bounded_allocations() -> None:
    root = Path(__file__).parents[1]
    allowed = {"name", "image", "gpus", "vram", "memory", "max_time", "workspace", "script", "env"}
    for name, limit in (("pilot", "2h"), ("full", "48h")):
        yaml_path = root / "sauron" / f"{name}.yaml"
        job = yaml.safe_load(yaml_path.read_text())
        assert set(job) <= allowed
        assert job["image"] == "vllm/vllm-openai:v0.30.0"
        assert job["gpus"] == 1 and job["max_time"] == limit
        assert "HF_TOKEN" not in job["env"]
        # Sauron resolves the script relative to the submitted YAML, not the workspace.
        assert (yaml_path.parent / job["script"]).is_file()
        assert int(job["env"]["AGRO_RUN_SECONDS"]) < int(limit[:-1]) * 3600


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
    monkeypatch.setattr(supervise, "server_command", lambda _: [sys.executable, "-c", "import time; time.sleep(30)"])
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
