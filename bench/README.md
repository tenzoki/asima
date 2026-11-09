# bench

Measurement and checking for asima. Everything in this directory stands outside the shipped runtime. The harness times asima and the comparison projects (ONNX Runtime, Ollama, llama.cpp, MLX) under the measurement protocol of the spec, and it checks results against the publishers' reference implementations. This directory is the only place in the repository where third-party software runs.

## Layout

The table is the planned layout. The steps of the implementation plan create and fill these paths one after another, so a path that is missing has not been reached yet.

| Path | Holds |
|---|---|
| `harness/` | The harness: protocol runner, statistics, result records, machine checks, one adapter per project, the readers of the request sets and check sets, the frozen check and the raw-results format (`raw.py`). Every module imports the standard library only, so `make bench-selftest` runs under the system `python3`; the reference runners lie under `tools/reference/` |
| `models.toml` | The model manifest: repository, pinned revision, files and hashes per model, and the table of source documents |
| `sources/pages.json` | The record of the fetched source pages: key, language, URL, path, size, SHA-256 and fetch date per page. Written by `make fetch-models` |
| `requests/` | One request set per model with the statement of how it reflects the workload; `sets.toml` describes every set, and `make request-sets` builds the request files from it |
| `checksets/` | Check sets for tokenizers, closeness, chat templates and generation |
| `reference/` | Records generated from the reference implementations, one directory per model: `tokenizer.json` (ids and normalised string per text of the tokenizer check set), `closeness.json` (the closeness check set's results in the format of `harness/raw.py`), `hidden-states.json` and `hidden-states.bin` (hidden states after every layer for three texts), `request-lengths.json` (token lengths of the request set beside the facts file), `tekken-agreement.json` for ministral-3:14b, and one `<runner>-record.json` per runner with the files' hashes, the libraries and the settings. Written by `make reference PART=encoders`, checked by `make reference-check PART=encoders` |
| `results/` | Result records the harness writes: baseline, bounds, comparisons, memory |
| `tools/` | Scripts outside the timed sessions: `fetch_models.py` (the downloader and verifier, standard library only), `request_sets.py` (the request-set tool, run with `.venv`), `eurlex_units.py` (cuts a source page into units), `reference/` (the reference runners `tokenizers.py` and `encoders.py`, which import torch, transformers and wtpsplit and run with `.venv`) and their tests under `tests/`, run by `make request-sets-selftest` |
| `ort-go/`, `llamacpp/`, `asima-go/` | Runner programs: ONNX Runtime through Go, llama.cpp through its C interface, asima through its Go package |
| `.venv/`, `.uv-cache/`, `vendor/` | The Python environment, the wheel cache, and third-party checkouts and libraries. Git ignores all three. `vendor/eurlex/` holds the fetched source pages; `vendor/hf-home/` is the Hugging Face home of the reference runners, where the library copies the publisher code of snowflake-arctic-embed-m-v2.0 before it imports it |

## Rules

- A request set is frozen before the first measurement and is not edited afterwards. A changed set invalidates every earlier figure for its model.
- A result file is machine output. It is committed as the harness wrote it.
- Third-party packages, checkouts and libraries stay inside `.venv/`, `.uv-cache/` and `vendor/`. Nothing from this directory is linked into the runtime.

## Model files and source pages

`make fetch-models` fetches exactly the files `models.toml` lists, each from its repository at its pinned revision, and the ten EUR-Lex pages of the source table. A file is complete only once its size and every hash its entry carries (`sha256`, `git_oid` or both) have been checked; an interrupted file resumes on the next run, and a complete file is not fetched again. Where a file lies is decided by one function, `Manifest.location` in `harness/manifest.py`: `models/<dir>/<path>` for a file of the model, also for one from another repository; `models/<dir>/ort/<path>` for a fetched comparison file; the root's directory for a comparison file read in place, which is never fetched. `make verify-models` checks all of it and the pages without changing anything.

## Set descriptions

`requests/sets.toml` describes every request set, and `make request-sets` (one model with `MODEL=<name>`) builds `requests/<dir>/requests.jsonl` and `requests/<dir>/facts.json` from it. The same pages, tokenizer files and description give the same bytes. The header of `tools/request_sets.py` is the full definition; this is the shape.

```toml
schema = 1

[[sets]]
model = "multilingual-e5-base"       # a name or directory name of the manifest
languages = ["EN", "DE"]             # the requests of a block take these in turn

[[sets.blocks]]                      # the ids e-001, e-002, ... run on across blocks
kind = "embed"                       # embed | label_tokens | label_pairs | generate
role = "passage"                     # embed only
texts_per_request = [4, 8, 8, 16]    # one entry per request
unit = "packed"                      # packed | paragraph | title
documents = ["D1", "D2", "D3", "D4"] # source keys, in order
pack = { target = 200, max = 256, min = 100 }   # packed only; paragraph and title
                                                # take length = { min = 8, max = 64 }

[[sets.blocks]]
kind = "label_pairs"
premises_per_request = [32, 32]      # every premise meets every hypothesis
unit = "paragraph"
documents = ["D1"]
length = { min = 8, max = 64 }
hypotheses = ["...", "..."]

[[sets.blocks]]
kind = "generate"
fill = "briefing"                    # briefing (b.5) | report (b.6)
system = "..."
user = "Briefing sheet {n}: {title}\n..."   # slots: {n} {title} {fields} {excerpts} {context};
                                            # the report rule takes {n} {title} {notes}
requests = [{ document = "D1", language = "EN" }, { document = "D3", language = "DE" }]
prompt_window = { min = 11382, max = 11612 }
template_vars = {}
max_tokens = 857
temperature = 0
```

Counting follows b.0 of the report: an embedder's prefix for the role plus the text with special tokens; a token-label text alone; a pair as the model encodes it; a generation prompt as the published `chat_template.jinja` renders the messages. The packer `pack(target, max, min)`, the stream per block and language, and the two fill rules are stated in the module header. A stream that runs out stops the build with the block, the request and the shortfall named; no file is written by hand.

The facts file holds `model`, `kind`, the tokenizer file (and chat template) with SHA-256, the pages used with SHA-256 and fetch date, `requests_count`, `texts_count`, `total_tokens`, a histogram of lengths in bins of 32 tokens, and one object per request with `id`, `tokens`, `language`, `texts` or `pairs`, and the unit index ranges used per document. The protocol runner reads `id` and `tokens` of a generation set.

`python -m bench.tools.request_sets units --model <name> --document D5 --language EN [--unit paragraph|title|article]` lists the units of one document as JSON lines with their token counts, for the authors of the check sets.

## Commands

Run `make help` in the repository root. The harness targets are listed under "Measurement harness", and a target marked `planned` has no rule yet.
