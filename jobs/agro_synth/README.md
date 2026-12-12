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

The input release is [agrodata / releases/v2-chunks-prepared](https://huggingface.co/datasets/EdwardSJ151/agrodata/tree/main/releases/v2-chunks-prepared).
This command downloads the pinned release, verifies it and extracts the category/source folders:

```bash
export HF_TOKEN='your-hugging-face-write-token'
uv run --frozen --package data-designer python jobs/agro_synth/download_chunks.py --output inputs/ready-v3
```

The resulting seed directory is `inputs/ready-v3/chunks_v2`. The private release uses `HF_TOKEN`
or an existing Hugging Face login with access to the dataset.
Re-running the downloader reuses the existing release; add `--verify` to rehash every chunk.

## Prepare sources and readable evidence

The current release already includes anonymization, readable table preparation, structured
regrouping and reviewed filename/title/licence metadata. The separate-turn job loads
`inputs/ready-v3/chunks_v2` directly; it does not rebuild these inputs. Older raw releases
remain supported by the preparation tools. The private anonymization key is not published.
The [licence review](validation/license_source_review.json) records the official sources checked.

Generated rows carry `fonte` (filename and actual document name), `licenca`, verified `evidence_quote`,
`frente`, `subtipo` and actual `com_contexto`; filtered rows also carry `nota_validador`.
HF exports declare their schema so optional metadata and empty reasoning/quotation arrays
load consistently across JSONL shards. `topic` and `source_release` are lossless JSON text;
other native columns are retained, with any additional annotations in `generation_metadata`.
For regrouped tables, `source_id` retains the logical group identity; `fonte` and
`source_metadata` identify an actual file contributing to that chunk.
`contributing_sources` retains attribution and license evidence for supporting sources, including
linked legal passages. A missing licence is labelled “no licence found” after the documented search.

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

The Qwen profile uses a 131,072-token context. Assistant answers have a 32,768-token
output budget shared by thinking and the final answer. Assistant-answer passes enable thinking; the reasoning editor uses low thinking with a
32,768-token output budget. Probing, user turns and judging keep thinking off. Edit the profile
for your endpoint; `config.example.json` is a generic starting point. HF output repos
are private by default and should be separate from the input corpus.

## Generation

| Input type | Categories | Samples/input |
|---|---|---:|
| Prose | Knowledge/explanation; practical guidance; rules and conditions | 6 |
| Mixed | Study/method explanation; evidence reasoning; quantitative application; **application** | 8 |
| Structured | One supported category/difficulty from normal QA, comparison or arithmetic | 1 |

Structured inputs are spread across source families and capped to the smaller prose/mixed
sample budget. The filtered export contains equal numbers of prose, mixed and structured conversations.

Application starts from a practical goal and source-supported conditions: what to do,
how to proceed, or how to choose an approach. It does not require a calculation.

Prose/mixed use singles plus groups of three, stride three. Structured uses each rebuilt
logical chunk once as an input, with an 8k–16k token target and a 24k hard ceiling. Complete
logical groups may exceed the soft target; small source/cohort remainders are retained.
Records are grouped by registration, station, territory, series or product/market scope.
IBGE time partitions and SICAR pages from the same reviewed table can share a chunk;
all contributing sources remain recorded. Each of the 79 structured sources keeps its directory.
Shared chunks have readable links in each contributing directory and enter generation only once.
Markdown is directly readable; `chunks.jsonl` retains original typed values and record lineage,
and `contexts.json` preserves the original source-scoped explanations. Prose/mixed text is unchanged.
Each category has its own topic probe. Prose/mixed generate normal + hard where supported;
structured chooses one supported style/difficulty per selected input. Arithmetic levels are easy,
medium and hard. Topics are consumed, and overlapping inputs
share previous questions and coverage to discourage repetition.

The job applies heuristics and embedding deduplication, publishes JSONL **raw**, then judges
and publishes the balanced **filtered** subset with scores >=3/5. Generation checkpoints remain intact.

Deduplication uses native DataDesigner embeddings with pinned `Qwen/Qwen3-Embedding-0.6B`,
global cosine similarity >0.96, and a saved duplicate-to-retained-ID report. It embeds user requests
without pasted source attachments or thinking. The cutoff is conservative, not exhaustive topic matching.
Set `AGRO_EMBEDDING_PYTHON` to a Python containing PyTorch, Transformers >=4.51 and NumPy;
the Sauron launcher uses its checked image runtime. For a local environment:

```bash
python -m pip install torch 'transformers>=4.51,<6' numpy
export AGRO_EMBEDDING_PYTHON="$(command -v python)"
"$AGRO_EMBEDDING_PYTHON" -m jobs.agro_synth.embedding_worker --check
```

The embedding weights download on first use if absent; subsequent runs use the shared HF cache.
`semantic_dedup` controls threshold/device/batch settings. Numeric vectors are cached separately;
training conversations remain JSONL.

## Clarification

This separate category uses 5% of eligible prose chunks, 5% of mixed and 1% of structured,
rounded upward per pool. Candidates are ranked from source conditions and relationships,
with source coverage; the probe checks suitability. It uses the same singles/bundles as
each pool and has no difficulty variants.

After ordinary category probing, a private user blueprint is checked against all reserved
topics on overlapping evidence, including unused probe targets and split logical entities.
Conflicting or uncertain plans are dropped. User and assistant alternate for up to ten
exchanges and may finish earlier. Only the user simulator sees the plan during generation;
the assistant receives source evidence plus real user/assistant chat turns and uses thinking. The simulator emits one
natural user message, with source excerpts inserted separately; private fact IDs are withheld. The judge receives the plan
separately to check user-fact consistency. Plans stay in checkpoints, outside training rows.
Clarification samples use the same raw/filtered exports and judge threshold, without
regenerating rejected samples. `clarification` in the config controls fractions and limits;
the budget report includes probing, blueprints, overlap checks, turns and judging.

## Run

`everyday_farming` adds simple farmer questions and flexible dialogues from the twelve full
documents listed in `everyday/sources.json`. It reuses existing chunks: up to three distinct
topics per single and five per non-overlapping triple, with no difficulty variants. These are
caps, not quotas. Probe and blueprint columns see the evidence; the simulated user sees its
private plan and the actual conversation, without pasted papers. The assistant keeps the
same prompt and thinking behavior as the other categories. Topic history is shared between
singles and batches. Samples use the existing deduplication, judge and raw/filtered exports.
Configure `enabled`, `single_topics`, `batch_topics` and `max_exchanges` in this section.

```bash
uv run --frozen --package data-designer python -m jobs.agro_synth.turns.run run \
  --chunks-root inputs/ready-v3/chunks_v2 --config jobs/agro_synth/config.local.json \
  --output runs/agro-v3
```

User questions and assistant replies run as separate native DataDesigner columns.
Needed source excerpts and tables are included in the actual user message, with table headers,
source-declared units, common dimensions and referenced notes retained. Assistant
passes receive technical source background plus the visible conversation, without private plans or undisclosed user facts. Follow-ups use the preceding assistant reply.
When `reasoning_editing.enabled` is `true`, a native structured pass reviews each assistant trace
after the dialogue. It is enabled in the supplied profiles and uses low thinking with a
32,768-token output budget. Only keyword-matching sentences are sent, with no neighboring
sentences; a trace without matches stays unchanged without a model call. The selector
preserves scientific abbreviations within their actual sentence. Residual reference misses
observed in live tests remain recorded in the validation reports.
It returns only a JSON list of exact `before`/`after` replacements removing references to hidden
background or instructions. `assistant_reasoning` contains the resulting training trace;
`assistant_reasoning_raw` preserves the original, and `assistant_reasoning_edits` records each
patch and its status. All are linked by assistant message index. Answers are unchanged.
Each patch may remove/replace at most 10 words and insert at most 10 words; identical matching
context is excluded. Adjacent changes share that limit, preventing consecutive split patches from
bypassing it. Removing an explicit verbosity setting may remove its level number; factual numbers
remain protected. Ambiguous, overlapping, oversized or otherwise numerically altered patches are blocked: the conversation and raw
trace remain available, but that trace has no derived training version. No semantic regeneration
is performed. The pass is checkpointed and adds one review call per nonempty trace; set
`reasoning_editing.enabled` to `false` to disable it. The judge evaluates conversation messages.

Results are in `exports/raw/`, `exports/filtered/` and `report.json`. Repeat the same
command to resume; old runs retain their own checkpoints.

Progress bars appear in terminals; batch runs print counters. Repeat the command to
resume after a transport interruption. Invalid judge replies stop for review. Use a
new output directory after changing code, prompts, model identity or generation settings.

Useful options: `--source-id ID` selects a document; `--stage generate` stops after raw;
`--stage judge` resumes judging; `--no-publish` keeps outputs local.

```bash
python -m jobs.agro_synth.turns.run budget --chunks-root inputs/ready-v3/chunks_v2
python -m pytest -q -o addopts='' jobs/agro_synth/tests
```

Use the budget command for current counts after reviewed source exclusions. Each supported
follow-up adds a user and an assistant call. Offline tests make no inference calls or uploads.
