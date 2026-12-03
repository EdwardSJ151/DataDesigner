# Agricultural V2 generation job

Run these commands from the fork root. Requires Python 3.11+.

For a B200 on Sauron, use the [cluster job files](sauron/README.md) instead of the local install below.

## Install

```bash
git clone https://github.com/EdwardSJ151/DataDesigner.git
cd DataDesigner
conda create -n agro-synth python=3.12 -y
conda activate agro-synth
python -m pip install 'uv>=0.13.4'
uv sync --frozen --package data-designer
```

## Download the chunks

The input release is [agrodata / releases/v2-chunks](https://huggingface.co/datasets/EdwardSJ151/agrodata/tree/main/releases/v2-chunks).
This command downloads the pinned release, verifies it and extracts the category/source folders:

```bash
export HF_TOKEN='your-hugging-face-write-token'
uv run --frozen --package data-designer python jobs/agro_synth/download_chunks.py --output inputs
```

The resulting seed directory is `inputs/chunks_v2`. The private release uses `HF_TOKEN`
or an existing Hugging Face login with access to the dataset.
Re-running the downloader reuses the existing release; add `--verify` to rehash every chunk.

## Configure

```bash
cp jobs/agro_synth/config.qwen.example.json jobs/agro_synth/config.local.json
export AGRO_API_BASE='https://your-model-endpoint/v1'
export AGRO_API_KEY='your-model-api-key'
export AGRO_GENERATION_MODEL='your-model-id'
export AGRO_PROBE_MODEL="$AGRO_GENERATION_MODEL"
export AGRO_JUDGE_MODEL="$AGRO_GENERATION_MODEL"
export AGRO_HF_REPO='EdwardSJ151/your-synthetic-dataset'
```

The Qwen profile uses a 131,072-token context and disables reasoning. Edit the profile
for your endpoint; `config.example.json` is a generic starting point. HF output repos
are private by default and should be separate from the input corpus.

## Generation

| Input type | Categories | Samples/input |
|---|---|---:|
| Prose | Knowledge/explanation; practical guidance; rules and conditions | 6 |
| Mixed | Study/method explanation; evidence reasoning; quantitative application; **application** | 8 |
| Structured | Normal QA; comparison; arithmetic | 7 |

Application starts from a practical goal and source-supported conditions: what to do,
how to proceed, or how to choose an approach. It does not require a calculation.

Prose/mixed use singles plus groups of three, stride three. Structured uses groups of
four, stride four. Groups stay within each source; short final bundles are excluded.
Each category has its own topic probe. Non-arithmetic categories generate normal + hard;
arithmetic generates easy + medium + hard. Topics are consumed, and overlapping inputs
share previous questions and coverage to discourage repetition.

The job applies heuristics, publishes JSONL **raw**, judges its samples, then publishes
JSONL **filtered** with scores >=3/5. Both are HF subsets with matching sample IDs.

## Pilot, then full run

```bash
uv run --frozen --package data-designer python -m jobs.agro_synth run \
  --chunks-root inputs/chunks_v2 --config jobs/agro_synth/config.local.json \
  --output runs/agro-v2 --pilot-per-type 30 --no-publish
```

Review the local `exports/raw/`, `exports/filtered/` and `report.json`. Then expand the
same run, reusing the pilot results and enabling automatic uploads:

```bash
uv run --frozen --package data-designer python -m jobs.agro_synth run \
  --chunks-root inputs/chunks_v2 --config jobs/agro_synth/config.local.json \
  --output runs/agro-v2
```

Progress bars appear in terminals; batch runs print counters. Repeat the command to
resume after a transport interruption. Invalid judge replies stop for review. Use a
new output directory after changing code, prompts, model identity or generation settings.

Useful options: `--source-id ID` selects a document; `--stage generate` stops after raw;
`--stage judge` resumes judging; `--no-publish` keeps outputs local.

```bash
python -m jobs.agro_synth budget --chunks-root inputs/chunks_v2
python -m pytest -q -o addopts='' jobs/agro_synth/tests
```

The full first-pass budget is **254,272 calls** before replacements/retries. Heuristic
failures reduce judge calls. Offline tests make no inference calls or uploads.
