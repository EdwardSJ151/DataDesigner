#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# CPU-only installation/check; also runnable inside the exact image without a GPU.
set -euo pipefail
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export UV_DYNAMIC_VERSIONING_BYPASS=0.0.0+agro.local
for executable in python3 date; do
    command -v "$executable" >/dev/null || { echo "Missing executable: $executable" >&2; exit 1; }
done
server_python=$(command -v python3)
"$server_python" - <<'PY'
import importlib.util
import sys
for module in ('pip', 'venv', 'ssl', 'sqlite3', 'zlib', 'bz2', 'lzma', 'ctypes'):
    if importlib.util.find_spec(module) is None:
        raise SystemExit(f'Missing Python module in image: {module}')
if sys.version_info[:2] != (3, 12):
    raise SystemExit('The audited client lock targets Python 3.12.')
PY
client_venv=.venv-sauron-client
if [[ ! -x "$client_venv/bin/python3" ]]; then
    "$server_python" -m venv --without-pip "$client_venv"
fi
report_dir=runs/agro-b200-v2/setup
mkdir -p "$report_dir"
stamp=$(date -u +%Y%m%dT%H%M%S)
# pip --python installs into the isolated venv even when that venv has no pip.
"$server_python" -m pip --python "$client_venv/bin/python3" install \
    --build-constraint jobs/agro_synth/sauron/requirements-build.lock \
    --requirement jobs/agro_synth/sauron/requirements-client.lock \
    --report "$report_dir/$stamp.install.json" \
    ./packages/data-designer-config \
    ./packages/data-designer-engine \
    ./packages/data-designer
"$server_python" -m pip --python "$client_venv/bin/python3" check
export TIKTOKEN_CACHE_DIR="$PWD/.cache/agro-tiktoken"
"$client_venv/bin/python3" -m jobs.agro_synth.sauron.preflight \
    > "$report_dir/$stamp.preflight.json"
echo "Client dependency checks passed; reports: $report_dir/$stamp.*.json"
