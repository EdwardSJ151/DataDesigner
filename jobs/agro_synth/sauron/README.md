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
sauron submit -f jobs/agro_synth/sauron/full-turns-v3.yaml --dry-run
sauron submit -f jobs/agro_synth/sauron/full-turns-v3.yaml
sauron logs JOB_ID -f
```

If the checkout already exists, use that copy. `workspace: DataDesigner` must match its
directory under `~/workspace`. The launcher installs the fork's client packages in an
isolated venv, downloads/verifies the pinned HF chunks, and leaves the image's vLLM
installation intact. The separate-turn job downloads the already prepared release to
`inputs/ready-v3/chunks_v2`: source/licence metadata, readable tables, logical structured
chunks, insurance pseudonyms and complete-record lookups are included. It verifies and
loads these files without rebuilding them. Precise property coordinates and the private
pseudonym key are not included in the published generation inputs.
It preserves the scheduler's GPU mask and shared model caches.

The new full job processes the complete selected corpus and writes `runs/agro-b200-turns-v3-r2/exports/{raw,filtered}/`;
server logs are in `runs/agro-b200-v2/launcher/`. Startup failures also print the last
100 server-log lines directly to Sauron logs.

Each job protocol resumes its own checkpoint directory.
It uploads `raw` after generation/heuristics finish, then `filtered` after judging.
If time runs out first, resubmit the **same job YAML** to continue. Exit 124 means the
launcher's time budget expired; 143 means interruption. These are incomplete runs,
not successful completion. Keep code, profile, checkpoint directory and model identity
unchanged between continuations. The served model identity includes the vLLM version
to prevent reusing model responses across a runtime upgrade. Keep backups of `runs/agro-b200-v2` off the cluster.

Configuration is pinned to vLLM **0.34.0** and
**nvidia/Qwen3.8-Flash-Next-FP4-Local**, revision
`b9ce18a6887e18c089fdea8509a33e63429a3300`. It uses **131,072 tokens**, TP1,
BF16 activations, FP8 main/indexer KV caches, CPU embedding offload and MTP3.
The exact vLLM image passed CPU checks for this checkpoint's mixed-precision config,
CSF scale decompression and weight-stream pairing. B200 weight loading and inference
with this new checkpoint have not yet been run. The model card warns about custom-container requirements; these checks establish the
CSF and NVFP4 PLE paths present in this exact image. Startup verifies those loader features.

For the existing run, use **judge.yaml** to re-evaluate saved conversations with the new model.
The original generation binding remains unchanged; judge model/policy identities have separate
cache and score namespaces. Continuing generation under a different model in that same run
is rejected by the binding check. Raw conversations and old judgments are preserved.

The client uses an isolated Python 3.12 environment with 93 exact dependency pins and
explicit build-tool constraints. Git is not needed: all three fork packages share an
explicit local build version. Each launch runs `pip check`, verifies every pin, tests
binary imports/SQLite, primes the tokenizer cache and constructs all three model clients
before model loading. Reports are in `runs/agro-b200-v2/setup/`. The image is audited
separately; the image's known NCCL override and telemetry metadata warnings are recorded
without changing those packages. Unexpected dependency conflicts stop setup. CPU installation/import checks passed in the exact image;
GPU model loading remains to be checked in the full allocation.

The new checkpoint contains **102,192,011,716 bytes** of safetensors (about **95.2 GiB**).
Its n-gram embedding table is NVFP4 rather than the previous BF16 table. The existing
`memory: 300g` allocation is retained. Actual B200 memory use remains to be measured.

The full jobs request the allowed 48 hours and stop at 47h40m. Each subprocess is stopped
with bounded cleanup. Job checkpoints and cached responses survive interruption; an
in-flight request may need repeating. No ephemeral/preemptible allocation is requested.

For v3, resubmit `full-turns-v3.yaml` to resume. Generation and raw publication finish before
the first new grade triggers calibration. A failed control leaves the raw export intact.

For the legacy v2 run only, submit `sauron submit -f jobs/agro_synth/sauron/judge.yaml`.
The judge uses DataDesigner's native `LLMJudgeColumnConfig` and built-in response recipe,
renderer and parser, configured in [native_judge.py](native_judge.py). The judge scores
`available_inputs` and `correctness` separately and keeps the lower score and its reasoning. Score descriptions and the shared
and applicable category rubric are embedded in the native schema; no hand-written API
response grammar is applied. Existing export fields `judge.reason` and `judge.score`
are retained for compatibility. Each candidate answer
is separated from its preceding `available_input`; private source evidence cannot supply
missing numerical inputs. Such tasks must score below 3, even if their answers match the source.
The shared rubric is in [judge_prompt.txt](judge_prompt.txt); conversation-specific checks are
in [judge_styles.json](judge_styles.json). Neither contains prompt examples. Thinking stays disabled.

New judgments go to `judges/native_inputs_correctness_v5/<policy-key>/`; old judgments, raw conversations and cached
responses are preserved. Completed grades under the same policy are reused. Invalid reasons
(punctuation, embedded JSON, overlong or unfinished self-corrections) are retried up to ten times,
with specific validation feedback. Truncated replies and hidden reasoning are also rejected.
Before bulk judging, eight source-backed positive/negative controls must pass, including the
actual MapBiomas missing-input failure and the same task with its inputs supplied. A failure
stops the job and saves the replies for inspection. These controls do not establish perfect
accuracy across the dataset. Calibration uses saved conversations. The policy and rubric
hashes are recorded in the report, and filtered publication occurs only after judging completes.

Local verification (no inference or uploads):

```bash
bash -n jobs/agro_synth/sauron/launch.sh
python -m pytest -q -o addopts='' jobs/agro_synth/tests
```

The new full job uses **separate user and assistant passes**. The user stage returns a
question and visible context; that context is included in the actual exported user message.
For table-dependent questions it must include the observations, headers, units, dates and
qualifications needed to answer. The assistant receives the visible conversation and technical source evidence. Private user
plans, undisclosed user facts, reserved-topic controls and other-sample history are excluded.
Follow-ups are generated after the actual preceding assistant answer.

Probing and both conversation stages share one native column executor through DataDesigner's registry:
`LLMStructuredCellGenerator` for user turns and `LLMTextCellGenerator` for answers.
DataDesigner owns rendering, parsing, format corrections, traces and reasoning extraction.
The job-specific coordinator preserves topic/history decisions, assembles visible context
and checkpoints JSON records; it does not replace the native generation/correction engine.
The pattern follows the repository's [separate question/answer recipe](../../../docs/assets/recipes/chart_qa/chart_qa.py).
The job uses DataDesigner's `get_models()` interface and native columns directly so that
the requested JSON checkpoints and exports remain readable. It does not call the public
`create()` dataset scheduler, whose durable artifacts use Parquet. The remaining coordinator
enforces shared sample history and per-turn resume; native DataDesigner handles model requests,
parsing, correction conversations and reasoning extraction.

Assistant answers enable thinking; the enabled post-dialogue reasoning editor uses low
thinking with a 32,768-token output budget on keyword-matching sentences only. User/probe/judge
passes keep thinking off. Original teacher traces and exact edits are preserved separately. Native `assistant_answer__reasoning_content` is
exported as `assistant_reasoning`, with zero-based `message_index` values linking it to
assistant messages. Reasoning is excluded from later learner-visible inputs and from the
existing conversation judge input; judge scores apply to conversation messages.
User and assistant native traces/replies are under `turn_generation/passes/`, with sample
checkpoints under `turn_generation/samples/`. Completed replies are replayed on resume
without provider calls. Optional side metadata cannot reject otherwise usable content.

A one-exchange sample needs **two generation calls**; each follow-up adds two. The initial
user stage chooses a natural length, defaulting to one exchange, with a configurable cap
`AGRO_MAX_USER_TURNS=4`. A follow-up can stop early when unsupported. Native format
corrections permit up to two extra replies per pass; outer slot retries are additional.
The job reports user/assistant pass counters and updated call bounds.

| Job | Local checkpoint | Generation |
|---|---|---|
| `full.yaml` | `runs/agro-b200-v2` | Original frozen job |
| **`full-turns-v3.yaml`** | **`runs/agro-b200-turns-v3-r2`** | **Separate native user/assistant passes; assistant thinking only** |

Keep the original job YAML for an original-run continuation. The new protocol has a
separate binding and output directory; old samples, caches and judgments are preserved.
The model, chunk grouping, categories, difficulty choices and shared avoidance history
are retained. Raw uploads occur after generation/heuristics; filtered uploads follow judging.

Read-only rejected-attempt export, using only Python's standard library:

```bash
python3 -S jobs/agro_synth/sauron/export_rejected.py \
  --run-dir runs/agro-b200-v2 --chunks-root inputs/chunks_v2 \
  --output agro-rejected.json --include-prompts
```

Choose a new export filename for each run. The exporter includes malformed original replies
and rejection reasons, flags missing caches explicitly, and supports old and separate-turn
checkpoints. It does not modify the run or make model calls.

Verification records: [heuristic audit](../validation/heuristics_gate_audit.json),
[separate turns](../validation/separate_turn_review.json),
[updated call budget](../validation/separate_turn_budget.json).
