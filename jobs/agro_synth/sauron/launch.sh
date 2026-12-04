#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Run only through Sauron, from ~/workspace/DataDesigner.
set -euo pipefail
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1

# Preserve scheduler GPU visibility and its shared HF_HOME/TORCH_HOME caches.
server_python=$(command -v python3)
server_vllm=$(command -v vllm)
export AGRO_VLLM_EXECUTABLE="$server_vllm"
export AGRO_JOB_STARTED_AT
AGRO_JOB_STARTED_AT=$(date +%s)
if [[ ! -f .env ]]; then
    echo 'Create .env using jobs/agro_synth/sauron/env.example first.' >&2
    exit 1
fi
set -a
source .env
set +a
: "${HF_TOKEN:?Set HF_TOKEN in .env for the private input release}"
if [[ ${AGRO_NO_PUBLISH:-0} != 1 ]]; then
    : "${AGRO_HF_REPO:?Set AGRO_HF_REPO in .env to your synthetic output repo}"
fi

# Check the allocated GPU and image before downloading data or installing anything.
"$server_python" - <<'PY'
from importlib.metadata import version
from jobs.agro_synth.sauron.runtime import VLLM_VERSION
import torch
if version('vllm') != VLLM_VERSION:
    raise SystemExit(f'This launcher requires the pinned vLLM {VLLM_VERSION} image.')
if torch.cuda.device_count() != 1 or 'B200' not in torch.cuda.get_device_name(0):
    raise SystemExit('Expected one scheduler-allocated B200; check placement/visibility.')
print('Allocated GPU:', torch.cuda.get_device_name(0), flush=True)
PY
mkdir -p runs/agro-b200-v2/setup
"$server_python" -m jobs.agro_synth.sauron.server_preflight \
    > "runs/agro-b200-v2/setup/$AGRO_JOB_STARTED_AT.server.json"

# Install/check the client without inheriting or modifying server packages.
bash jobs/agro_synth/sauron/install_client.sh
source .venv-sauron-client/bin/activate
export TIKTOKEN_CACHE_DIR="$PWD/.cache/agro-tiktoken"

python3 jobs/agro_synth/download_chunks.py --output inputs
exec python3 -m jobs.agro_synth.sauron.supervise
