# Sauron: one B200

These jobs run vLLM and the DataDesigner client together, using the
[Sauron guide's same-container approach](https://josericardo-fo.github.io/sauron-guide/#vllm).
Run preparation/submission commands on the login node; inference runs only inside the job.

```bash
cd ~/workspace
git clone https://github.com/EdwardSJ151/DataDesigner.git
cd DataDesigner
cp jobs/agro_synth/sauron/env.example .env
chmod 600 .env
# Edit .env: HF_TOKEN and your synthetic-output AGRO_HF_REPO.
sauron submit -f jobs/agro_synth/sauron/full.yaml --dry-run
sauron submit -f jobs/agro_synth/sauron/full.yaml
sauron logs JOB_ID -f
```

If the checkout already exists, use that copy. `workspace: DataDesigner` must match its
directory under `~/workspace`. The launcher installs the fork's client packages in an
isolated venv, downloads/verifies the pinned HF chunks, and leaves the image's vLLM
installation intact. It preserves the scheduler's GPU mask and shared model caches.

The full job processes the complete selected corpus. `pilot.yaml` is optional: it
selects three input groups per content type without uploads. Both perform the same setup
and model loading. Results are in `runs/agro-b200-v2/exports/{raw,filtered}/`;
server logs are in `runs/agro-b200-v2/launcher/`. Startup failures also print the last
100 server-log lines directly to Sauron logs.

The full job expands the same run, preserves pilot results and resumes checkpoints.
It uploads `raw` after generation/heuristics finish, then `filtered` after judging.
If time runs out first, resubmit the **same full.yaml** to continue. Exit 124 means the
launcher's time budget expired; 143 means interruption. These are incomplete runs,
not successful completion. Keep code, profile, checkpoint directory and model identity
unchanged between continuations. The served model identity includes the vLLM version
to prevent reusing model responses across a runtime upgrade. Keep backups of `runs/agro-b200-v2` off the cluster.

Configuration is pinned to vLLM **0.34.0** and model revision
`103a7608316173ca6edd49929544244de7ffda70`. The server uses **131,072 tokens**,
TP1, BF16 activations, FP8 main/indexer KV caches, prefix caching, CPU embedding
offload and MTP3. Model weights remain NVFP4. This release includes FP8 main-cache
support for Qwen4Exp: [versioned implementation](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/models/qwen4_exp/nvidia/qsa.py).
The client's Qwen profile has the same context limit and disables thinking for all roles.
Tool-call parsing is retained from the requested command; this job sends no tool calls.
The server permits 32 sequences; the client currently runs up to four sources concurrently.

The client uses an isolated Python 3.12 environment with 93 exact dependency pins and
explicit build-tool constraints. Git is not needed: all three fork packages share an
explicit local build version. Each launch runs `pip check`, verifies every pin, tests
binary imports/SQLite, primes the tokenizer cache and constructs all three model clients
before model loading. Reports are in `runs/agro-b200-v2/setup/`. The image is audited
separately; the image's known NCCL override and telemetry metadata warnings are recorded
without changing those packages. Unexpected dependency conflicts stop setup. CPU installation/import checks passed in the exact image;
GPU model loading remains to be checked in the full allocation.

The checkpoint index totals **182,738,792,440 bytes**. Its BF16 offloaded embedding table
alone is **102,400,491,520 bytes (95.4 GiB)**. The current `memory: 300g` request allows
loading/runtime headroom; measure the actual peak before reducing it. `vram: 179` selects
a VRAM class, not a GPU model: verify the live queue/placement. The launcher checks for
one visible B200. Memory fit and throughput require a real B200 run;
local checks cannot establish these. The runtime recipe requires vLLM >=0.30.0:
[official model recipe](https://recipes.vllm.ai/Qwen/Qwen3.8-Flash-Next).

`pilot.yaml` requests two hours, including setup, and stops the launcher at 110 minutes.
`full.yaml` requests the allowed 48 hours and stops at 47h40m. Each subprocess is stopped
with bounded cleanup. Job checkpoints and cached responses survive interruption; an
in-flight request may need repeating. No ephemeral/preemptible allocation is requested.

To continue judging, submit `sauron submit -f jobs/agro_synth/sauron/judge.yaml`.
The judge writes a brief `reason` first and its final `score` last. It evaluates only the
conversation messages, treating source quotations/annotations as reference material.
The rubric distinguishes source ambiguity from an actual answer error and does not penalize
irrelevant omissions. The judge uses the model card's non-thinking sampling profile and a
2,048-token output allowance. Thinking stays disabled.

Corrected judgments are saved under `judges/reason_first_v1/`; old judgments, conversations
and cached responses remain untouched. All samples are judged under the corrected policy
for a consistent filtered set. Retries are saved under `judge_retries/reason_first_v1/`.
The job first checks the output format, then replays a previously exhausted case and prints
its reason and score before the main queue. No conversation-generation calls are made.
The effective judge policy is recorded locally and in the filtered report.

Local verification (no inference or uploads):

```bash
bash -n jobs/agro_synth/sauron/launch.sh
python -m pytest -q -o addopts='' jobs/agro_synth/tests
```
