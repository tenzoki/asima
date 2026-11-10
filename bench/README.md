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
| `reference/` | Records generated from the reference implementations, one directory per model. Encoder part (`make reference PART=encoders`, checked by `make reference-check PART=encoders`): `tokenizer.json` (ids and normalised string per text of the tokenizer check set), `closeness.json` (the closeness check set's results in the format of `harness/raw.py`), `hidden-states.json` and `hidden-states.bin` (hidden states after every layer for three texts), `request-lengths.json` (token lengths of the request set beside the facts file), `tekken-agreement.json` for ministral-3:14b, and `tokenizers-record.json` and `encoders-record.json` with the files' hashes, the libraries and the settings. Generation part (`make reference PART=generation`, checked by `make reference-check PART=generation`): `chat.json` (per conversation of the chat check set the input beside the rendered prompt) with `chat-record.json`, `generation.json` (per check prompt the original's continuation with the most likely token and the five highest scores at every position) with `generation-record.json`, and `decoded.json` (the decoded text of the tokenizer check set) |
| `results/` | Result records the harness writes, one subdirectory per model under each: `baseline/` (full sessions of `make baseline`), `dry/` (dry runs, `make baseline DRY=1`), `closeness/` (one closeness record per measured configuration, `<session>-<project>-<configuration>.json`, written by `make configurations`), `selection/` (one selection record per model and project with candidates, `<session>-<project>.json`, written by `make configurations`), later the bounds, the comparisons and the memory records. The raw results a closeness record points to lie under `build/closeness-raw/<model>/`, which git ignores; the record carries their SHA-256 |
| `tools/` | Scripts outside the timed sessions: `fetch_models.py` (the downloader and verifier, standard library only), `request_sets.py` (the request-set tool, run with `.venv`), `eurlex_units.py` (cuts a source page into units), `reference/` (the reference runners `tokenizers.py`, `encoders.py`, `chat.py` and `generation.py`, which import torch, transformers, wtpsplit and jinja2 and run with `.venv`) and their tests under `tests/`, run by `make request-sets-selftest` |
| `ort-go/`, `llamacpp/`, `asima-go/` | Runner programs: ONNX Runtime through Go (`ort-go/`, built by `make ort-go` into `build/ort-go/ort-runner`; the adapter `harness/adapters/ort.py` starts it as its child), llama.cpp through its C interface (`llamacpp/runner.cpp` with its `CMakeLists.txt`, built by `make llamacpp` into `build/llamacpp/llamacpp-runner`; the adapter `harness/adapters/llamacpp.py` starts it as its child and speaks the same JSON lines as to the ONNX Runtime runner), asima through its Go package |
| `harness/adapters/llamacpp.py` | llama.cpp at the release `v0.9.0`, commit `cd959bae99ff4bed22bef2604f45241c09bbb8c8`; see "llama.cpp" below. `tools/build_llamacpp.sh` (`make llamacpp`) clones, builds, builds the quantiser and the runner, converts and builds the generative ladder |
| `harness/adapters/ollama.py` | Ollama has no runner program of its own: the adapter drives the local server at `http://127.0.0.1:11434` over `POST /v1/chat/completions` with exactly the fields ax-k2-1 sends (`model`, `messages`, `max_tokens`, `temperature` 0, `reasoning_effort` `none`, no `response_format`, not streamed), takes part for the two generative models only, and reads the runner process the server starts for the model (a child of `ollama serve`, not of the harness). The server is restarted for the baseline with `make ollama-serve` and put back with `make ollama-restore`; see "Ollama server" below |
| `.venv/`, `.uv-cache/`, `vendor/` | The Python environment, the wheel cache, and third-party checkouts and libraries. Git ignores all three. `vendor/eurlex/` holds the fetched source pages; `vendor/hf-home/` is the Hugging Face home of the reference runners, where the library copies the publisher code of snowflake-arctic-embed-m-v2.0 before it imports it. For the ONNX Runtime runner: `vendor/go-mod/` is the Go module cache (`GOMODCACHE`, holding `yalue/onnxruntime_go` v1.28.0 and `daulet/tokenizers` v1.27.0), `vendor/go-cache/` the Go build cache (`GOCACHE`), `vendor/go-path/` the `GOPATH` for the checksum database cache, and `vendor/ort/` the two native libraries: `onnxruntime_arm64.dylib` (ONNX Runtime 1.25.0, copied out of the Go module, SHA-256 `2475226c9bc2c5dde0204e0db3c79fa0c03dca0cfcf2b22469da4c0a6c145f08`, ax-k2-1's pin) and `libtokenizers.a` (from the release archive `libtokenizers.darwin-arm64.tar.gz` of daulet/tokenizers v1.27.0, archive SHA-256 `fb84b8b2e349a5952767ffe80ccd862fc44084de47f3b0cc3f0b7c9d4e649cf7`, extracted file `c91ae814afb8fe4f000099972208f60c3aa2d13899a7cd5a31fee2e9e2efbac7`). `make ort-go` fetches and checks them; the `ORT_GO_ENV` variable of the `Makefile` holds the environment that keeps every Go write inside the tree. For llama.cpp: `vendor/llama.cpp/` is the checkout at the pinned commit with its build tree `build/` (which also holds `bin/llama-quantize` and the common library the runner links) and the static libraries installed under `install/`; `vendor/gguf/` holds the converted encoder models, `<dir>-f16.gguf` and `<dir>-f32.gguf` per model, about 12 GB for the six models the converter takes, the generative ladder, `<dir>-bf16.gguf`, `<dir>-q8_0.gguf` and `<dir>-q4_k_m.gguf` per model, about 84 GB for both, and `vendor/gguf/staging/` the linked copies of the three models staged for the converter |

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

## Configurations and closeness

A configuration is a named setting of one project for one model: a candidate of llama.cpp or MLX, a rung of a generative ladder, or the single way ONNX Runtime, Ollama and asima run a model, named `default`. `make configurations PROJECT=<p> [MODEL=<m> | PART=<part>] [CANDIDATE=<name> ...]` measures the closeness of every candidate on the frozen check set against the reference record, writes one closeness record per candidate under `results/closeness/<model>/`, screens the candidates that pass with one warm-up and three runs on the request set, and writes the selection record under `results/selection/<model>/`. `make baseline` reads the newest selection record of each model and project and times the selected configurations, one session per selected position; a project without a record runs in `default`. The closeness records of ONNX Runtime and Ollama carry the flag that their verdict does not decide participation: the configuration is taken as ax-k2-1 runs it whatever the figure.

The machine check before a session waits for an idle machine: one reading per second, passing at three consecutive readings with the one-minute load average under the load bar and the GPU under 5 percent, refusing after ten minutes; mains power is read once. The load bar is 3.0 by default, a quarter of the twelve cores: the report put it at 1.0, which the reference machine does not reach while a session runs, and the user ruled the default of 3.0 on 2026-11-10. `make configurations LOAD_MAX=<bar>` and `make baseline LOAD_MAX=<bar>` set another bar for one run (the environment variable `ASIMA_BENCH_LOAD_MAX` behind them). Every machine record carries the bars in force (`load_max`, `gpu_max_percent`) beside the seconds waited and the last readings, so a result record names the limit it ran under.

## llama.cpp

llama.cpp takes part for the encoder models (plan step 14) and the generative models (plan step 15) at the release current on the day step 14 ran, `v0.9.0` (commit `cd959bae99ff4bed22bef2604f45241c09bbb8c8`, 2026-11-04). `make llamacpp` runs `tools/build_llamacpp.sh`: it clones the repository into `vendor/llama.cpp`, checks that the tag resolves to the pinned commit, builds the library in release mode with Metal as static libraries (cmake from Homebrew, Apple clang, nothing installed outside the tree) into `vendor/llama.cpp/install`, builds the project's common library and its quantiser `llama-quantize` into the checkout's build tree, builds the runner into `build/llamacpp/llamacpp-runner`, converts the originals under `models/` with the project's own converter at that commit into `vendor/gguf/` (encoders one file per output type, `<dir>-f16.gguf` and `<dir>-f32.gguf`; generative models the bf16 file `<dir>-bf16.gguf`, the published precision, with the vision tower and projector of both checkpoints left out by the converter's text mode), and builds the generative ladder with the quantiser from the bf16 file: `<dir>-q8_0.gguf` (Q8_0) and `<dir>-q4_k_m.gguf` (Q4_K_M, the type Ollama's file of the 14B model uses). The ladder checks the free space before every file and stops below 30 GiB. The converter needs the `.venv` of `make venv`.

The generative part of the runner builds the prompt as llama-server builds it: the chat template embedded in the GGUF file, which the converter copies from the publisher's `chat_template.jinja`, rendered by llama.cpp's own jinja engine (`common/chat.cpp`) with `add_generation_prompt` and the request's `template_vars` as `chat_template_kwargs`; the rendered prompt is tokenised by the model's own tokenizer, and the record states whether the embedded template equals the published file (for the 14B model llama.cpp patches one condition of the Mistral template at load, which changes no prompt of the request or check sets). The runner then drives the decode loop itself with a sampler chain of `llama_sampler_init_logit_bias` (minus infinity on every end-of-generation token of the vocabulary) and `llama_sampler_init_greedy` (temperature 0): it stops after exactly `max_tokens` tokens and never on an end token, and reports its own token count and the stop cause `limit`, the report's token rule. For the agreement measurement it is fed the token ids of each check prompt followed by the reference continuation, reads the scores at every position with `llama_get_logits_ith` and returns the most likely token (argmax, lowest id on a tie, nothing excluded). Candidates of a generative model (`make configurations PROJECT=llamacpp PART=generation`) are the rungs `q4_k_m`, `q8_0` and `bf16`, the smallest weights first, and for the 14B model `ollama-q4_k_m`, which loads the blob Ollama runs from its store (`$OLLAMA_MODELS` or `~/.ollama/models`, size and SHA-256 checked against `models.toml`) and stands in for the project `ollama`: its closeness record is written under that name and it is never timed. Generated text has no verdict yet, so the selection record selects every rung, and `make baseline PROJECT=llamacpp PART=generation` runs one session per rung. The closeness record of the generation kind carries the three figures of the report (the share of positions whose most likely token equals the original's, the share where it is among the original's five highest, and per prompt the first differing position), the verdict `none`, and beside them the number of reference tie positions (`bf16_tie_positions` of step 11's record, where the publisher's bf16 rounding would have tied the two highest scores), the number of them where the configuration differs, and the share outside them; a tie position counts like every other, against the token the reference resolved in float32. The tokens a configuration returned lie under `build/closeness-raw/<model>/`. Every rung runs with a context of 16 384 tokens, the prompt fed in chunks of 2 048 and a scored sequence in chunks of 512. The 9B model's architecture (`qwen35`) is supported by the converter and the library at the pinned commit: the converted file loads, renders every check prompt to the reference's token ids and generates.

The runner (`llamacpp/runner.cpp`) loads a model with every layer on the GPU, tokenises with the model's own tokenizer from the GGUF file, packs the texts of a request into multi-sequence batches and reads the pooled result of each sequence: the embedding under the pooling the manifest prescribes, normalised in the runner, or for the pair classifier the scores of the classification head that the pooling type RANK attaches to the graph. A text over the model's limit is shortened to it and reported apart, as the reference did; a pair over the limit is refused. Candidates (`make configurations PROJECT=llamacpp`) are `f16-whole`, `f16-sorted-s1`, `f16-sorted-s4`, `f16-sorted-s16` and the same four for `f32`: the output type of the file, whether the texts of a request are packed in order with as many sequences per batch as the budget allows (`whole`) or sorted by length into batches of at most n sequences (`sorted-sn`); the budget is max(8192, the model's limit) tokens per batch and the context size.

What the project cannot run, and why, stands in the adapter's `CANNOT_RUN` with the converter's own message: snowflake-arctic-embed-m-v2.0 (the architecture `GteModel` is not supported by the converter and has no graph in the library), sat-3l-sm and xlm-roberta-base-mapa_coarse-ner (their token-classification architectures are not supported, and the library has no token-classification head). For these the selection record selects nothing and `make baseline` writes the `cannot_run` record. bge-m3 and bge-m3-zeroshot-v2.0-c are converted from a staged copy whose `tokenizer.json` carries the precompiled character map as its only normalizer, because the converter reads neither the publisher's Sequence normalizer nor a `sentencepiece.bpe.model` the manifest does not fetch; ministral-3-14b is converted from a staged copy without `tekken.json`, because with it present transformers 5 answers the converter's `AutoTokenizer` call with its mistral-common backend, which has no vocabulary to read and whose ids differ from `tokenizer.json`'s on every prompt (step 11's finding), and without it the converter reads `tokenizer.json`, the manifest's and the reference's tokenizer file. The script's header states both.

## Ollama server

Ollama is timed as ax-k2-1 runs it on the reference machine: version 0.40.0, class `local-32gb`, whose server runs with `OLLAMA_CONTEXT_LENGTH=32768` and no other variable, both generative models pulled under the tags `qwen3.5:9b` and `ministral-3:14b`. The harness does not start the server; it refuses a session when the loaded model does not report that context in `/api/ps`. The restart procedure, for a machine whose server runs with other settings:

1. Record how the server runs: `pid=$(lsof -nP -iTCP:11434 -sTCP:LISTEN -t); ps -o pid,ppid,lstart,command -p $pid; ps eww -o command= -p $pid | tr ' ' '\n' | grep '^OLLAMA_'; lsof -p $pid -d 1,2` (the process, its parent, its `OLLAMA_*` variables and its log file), and whether a launchd agent or `brew services` manages it.
2. `make ollama-serve`: stops that server (SIGTERM, which unloads its runners), starts `ollama serve` detached with every inherited `OLLAMA_*` variable removed and `OLLAMA_CONTEXT_LENGTH=32768` set, logs to `build/ollama/serve.log` and prints the new process's pid, version and variables.
3. Run the sessions: `make baseline PROJECT=ollama DRY=1`, later `make baseline PROJECT=ollama`.
4. `make ollama-restore OLLAMA_RESTORE_ENV="<the variables of step 1>" OLLAMA_RESTORE_LOG=<the log file of step 1>`: stops the benchmark server and starts `ollama serve` again with those variables. The defaults are what the reference machine ran on 2026-11-10 (`OLLAMA_HOST=127.0.0.1:11434`, started by `nohup`, no launchd agent, no Homebrew service). A server that launchd or Homebrew manages is restored with that manager's own start command instead.

Per session the record carries the Ollama version, the context the loaded model runs with, the output of `ollama show` with the parameters stored in the model (which ax-k2-1 does not override), the runner `ollama ps` and `/api/ps` name, `size` and `size_vram`, the variant digest checked against `models.toml` (the tag `ministral-3:14b` holds two variants, and the adapter picks the one the manifest names, never the first row), and the runner process. Per request it carries `usage.completion_tokens`, the endpoint's `finish_reason` (`length` is the stop cause `limit`, `stop` the `end_token`) and the cached prompt tokens. Next-token scores cannot be read through this endpoint, so the closeness of Ollama's files is measured through a candidate of llama.cpp or MLX that stands in for it.

Three commands check the records:

- `python3 -B -m bench.harness.records --check bench/results/baseline` (or `bench/results/dry`): the result records.
- `python3 -B -m bench.harness.closeness --check bench/results/closeness`: the closeness records, each check-set hash against `bench/checksets/FROZEN.sha256`.
- `python3 -B -m bench.harness.configurations --check bench/results/selection`: the selection records.

## Commands

Run `make help` in the repository root. The harness targets are listed under "Measurement harness", and a target marked `planned` has no rule yet.
