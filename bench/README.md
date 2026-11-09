# bench

Measurement and checking for asima. Everything in this directory stands outside the shipped runtime. The harness times asima and the comparison projects (ONNX Runtime, Ollama, llama.cpp, MLX) under the measurement protocol of the spec, and it checks results against the publishers' reference implementations. This directory is the only place in the repository where third-party software runs.

## Layout

The table is the planned layout. The steps of the implementation plan create and fill these paths one after another, so a path that is missing has not been reached yet.

| Path | Holds |
|---|---|
| `harness/` | The harness: protocol runner, statistics, result records, machine checks, one adapter per project, and the reference runners |
| `models.toml` | The model manifest: repository, pinned revision, files and hashes per model |
| `requests/` | One request set per model with the statement of how it reflects the workload |
| `checksets/` | Check sets for tokenizers, closeness, chat templates and generation |
| `reference/` | Records generated from the reference implementations |
| `results/` | Result records the harness writes: baseline, bounds, comparisons, memory |
| `tools/` | Scripts that fetch models and build comparison projects |
| `ort-go/`, `llamacpp/`, `asima-go/` | Runner programs: ONNX Runtime through Go, llama.cpp through its C interface, asima through its Go package |
| `.venv/`, `.uv-cache/`, `vendor/` | The Python environment, the wheel cache, and third-party checkouts and libraries. Git ignores all three |

## Rules

- A request set is frozen before the first measurement and is not edited afterwards. A changed set invalidates every earlier figure for its model.
- A result file is machine output. It is committed as the harness wrote it.
- Third-party packages, checkouts and libraries stay inside `.venv/`, `.uv-cache/` and `vendor/`. Nothing from this directory is linked into the runtime.

## Commands

Run `make help` in the repository root. The harness targets are listed under "Measurement harness", and a target marked `planned` has no rule yet.
