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
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

from jobs.agro_synth.sauron.runtime import IMAGE, VLLM_VERSION

MODEL = "nvidia/Qwen3.8-Flash-Next-FP4-Local"
REVISION = "b9ce18a6887e18c089fdea8509a33e63429a3300"
SERVED_MODEL = f"agro-qwen38-fp4local-v{VLLM_VERSION.replace('.', '')}-{REVISION[:12]}"
API_BASE = "http://127.0.0.1:8000/v1"


def server_command(executable: str, model_path: Path | None = None) -> list[str]:
    """Keep the model, tokenizer and served identity pinned across resumed jobs."""
    command = [
        executable,
        "serve",
        str(model_path) if model_path is not None else MODEL,
        "--revision",
        REVISION,
        "--tokenizer-revision",
        REVISION,
        "--served-model-name",
        SERVED_MODEL,
        "--host",
        "127.0.0.1",
        "--port",
        "8000",
        "--tensor-parallel-size",
        "1",
        "--gpu-memory-utilization",
        "0.95",
        "--max-model-len",
        "131072",
        "--max-num-seqs",
        "32",
        "--enable-prefix-caching",
        "--dtype",
        "bfloat16",
        "--kv-cache-dtype",
        "fp8",
        "--attention-config.indexer_kv_dtype",
        "fp8",
        "--engram-config",
        '{"cpu_offload":true}',
        "--speculative-config",
        '{"method":"mtp","num_speculative_tokens":3}',
    ]
    if model_path is not None:
        command.extend(["--tokenizer", MODEL, "--load-format", "safetensors"])
    if os.environ.get("AGRO_STAGE", "all") == "judge":
        command.extend(
            [
                "--default-chat-template-kwargs",
                '{"enable_thinking":false}',
                "--structured-outputs-config",
                '{"backend":"xgrammar","disable_any_whitespace":true}',
            ]
        )
    else:
        command.extend(["--reasoning-parser", "qwen3"])
    return command


def client_command(pilot: int, no_publish: bool) -> list[str]:
    """Expand the pilot to the full corpus using the identical checkpoint directory."""
    if pilot < 0:
        raise ValueError("AGRO_PILOT_PER_TYPE must be nonnegative")
    command = [
        sys.executable,
        "-m",
        "jobs.agro_synth",
        "run",
        "--chunks-root",
        "inputs/chunks_v2",
        "--config",
        "jobs/agro_synth/config.qwen.example.json",
        "--output",
        "runs/agro-b200-v2",
    ]
    revision = os.environ.get("AGRO_GENERATION_REVISION", "v1")
    if revision not in {"v1", "v3"}:
        raise ValueError(f"Unknown generation revision: {revision}")
    if revision == "v3":
        command[2] = "jobs.agro_synth.turns.run"
        command[-1] = "runs/agro-b200-turns-v3-r2"
        command[command.index("--chunks-root") + 1] = "inputs/ready-v3/chunks_v2"
    stage = os.environ.get("AGRO_STAGE", "all")
    if stage == "judge":
        if revision == "v3":
            command.extend(["--stage", "judge"])
        else:
            command[2:4] = ["jobs.agro_synth.sauron.judge_continue"]
        pilot = 0
    elif stage != "all":
        raise ValueError(f"Unknown AGRO_STAGE: {stage}")
    if pilot:
        command.extend(["--pilot-per-type", str(pilot)])
    if no_publish:
        command.append("--no-publish")
    return command


def healthy(url: str) -> bool:
    """Probe only the local server; never send credentials to a remote health URL."""
    try:
        with urllib.request.urlopen(url, timeout=2) as response:
            return response.status == 200
    except (OSError, urllib.error.URLError):
        return False


def wait_ready(server: subprocess.Popen, deadline: float, stop: threading.Event, *, poll_seconds: float = 2) -> None:
    """Fail on startup exit, interruption or time budget instead of waiting forever."""
    while not stop.is_set() and time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"vLLM exited during startup with status {server.returncode}")
        if healthy("http://127.0.0.1:8000/health"):
            return
        stop.wait(poll_seconds)
    raise TimeoutError("vLLM readiness interrupted or startup/job time budget exhausted")


def monitor(
    server: subprocess.Popen,
    client: subprocess.Popen,
    deadline: float,
    stop: threading.Event,
    *,
    poll_seconds: float = 1,
) -> int:
    """Observe both processes; a dead server must not leave the client retrying for hours."""
    while True:
        result = client.poll()
        if result is not None:
            return result
        if server.poll() is not None:
            raise RuntimeError(f"vLLM exited while generating with status {server.returncode}")
        if stop.is_set():
            return 143
        if time.monotonic() >= deadline:
            return 124
        stop.wait(poll_seconds)


def terminate(process: subprocess.Popen | None, *, grace_seconds: float = 30) -> None:
    """Stop a complete process group, including vLLM workers, with bounded cleanup."""
    if process is None:
        return
    # The parent may have died while worker descendants remain in the same group.
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=grace_seconds)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()


def show_server_error(path: Path) -> None:
    """Expose the underlying server error in Sauron logs without reading an entire large log."""
    try:
        with path.open("rb") as stream:
            stream.seek(max(path.stat().st_size - 65536, 0))
            tail = stream.read().decode("utf-8", errors="replace").splitlines()[-100:]
        print(f"Last vLLM output ({path}):", file=sys.stderr, flush=True)
        print("\n".join(tail) or "(server produced no output)", file=sys.stderr, flush=True)
    except OSError as exc:
        print(f"Could not read vLLM log {path}: {exc}", file=sys.stderr, flush=True)


def main() -> int:
    """Run the local API and DD client within one bounded Sauron allocation."""
    started = float(os.environ.get("AGRO_JOB_STARTED_AT", time.time()))
    remaining = float(os.environ.get("AGRO_RUN_SECONDS", "6600")) - (time.time() - started)
    if remaining <= 0:
        raise ValueError("Setup consumed the allocation's run budget; resubmit to reuse installed inputs")
    pilot = int(os.environ.get("AGRO_PILOT_PER_TYPE", "3"))
    client_args = client_command(pilot, os.environ.get("AGRO_NO_PUBLISH", "1") == "1")
    from jobs.agro_synth.sauron.model_view import prepare_model

    model_path = prepare_model(MODEL, REVISION, Path("inputs/model-views") / MODEL.replace("/", "--") / REVISION)
    server_args = server_command(os.environ["AGRO_VLLM_EXECUTABLE"], model_path)
    remaining = float(os.environ.get("AGRO_RUN_SECONDS", "6600")) - (time.time() - started)
    if remaining <= 0:
        raise ValueError("Model download consumed the run budget; resubmit to reuse cached weights")
    stop = threading.Event()
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, lambda *_: stop.set())
    deadline = time.monotonic() + remaining
    logs = Path("runs/agro-b200-v2/launcher")
    logs.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
    (logs / f"{stamp}.json").write_text(
        json.dumps(
            {
                "server_command": server_args,
                "client_command": client_args,
                "image": IMAGE,
                "model_revision": REVISION,
            },
            indent=2,
        )
        + "\n"
    )
    env = dict(os.environ)
    env.update(
        AGRO_API_BASE=API_BASE,
        AGRO_API_KEY="local",
        AGRO_PROBE_MODEL=SERVED_MODEL,
        AGRO_GENERATION_MODEL=SERVED_MODEL,
        AGRO_JUDGE_MODEL=SERVED_MODEL,
    )
    server = client = None
    with (logs / f"{stamp}.vllm.log").open("w") as server_log:
        try:
            print(f"Starting {SERVED_MODEL}; vLLM log: {server_log.name}", flush=True)
            server = subprocess.Popen(
                server_args, stdout=server_log, stderr=subprocess.STDOUT, start_new_session=True, env=env
            )
            wait_ready(server, min(deadline, time.monotonic() + 3600), stop)
            client = subprocess.Popen(client_args, start_new_session=True, env=env)
            result = monitor(server, client, deadline, stop)
            if result in (124, 143):
                print("Stopping; resubmit the same YAML to resume durable job checkpoints.", flush=True)
            return result
        except Exception:
            server_log.flush()
            show_server_error(Path(server_log.name))
            raise
        finally:
            terminate(client)
            terminate(server)


if __name__ == "__main__":
    raise SystemExit(main())
