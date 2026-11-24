# asirl

**Language:** de
**Artifact language:** en

asirl is an inference runtime for Apple Silicon Macs, written in this project, that runs the encoder and generative models of its model set on the GPU, takes text and returns embeddings, labels or generated text, and is callable from C and from Go. Version 1 succeeds only if, on the reference machine, it is faster than the fastest of ONNX Runtime, Ollama, llama.cpp and MLX for every model while its results stay close to those of the uncompressed originals.

The two language lines above bind every session: replies in the chat are German; every record and file (specs, plans, issues, decisions, commit messages, code, comments, READMEs) is English.

## Rules that bind every edit

- **The shipped runtime contains code written in this project, Apple's system libraries and frameworks, and the static archives of exactly the two foreign projects `runtime/foreign-libraries.json` lists at their pinned versions, with licences under `LICENSES/`, and nothing else**; asirl's own code calls none of the symbols the list forbids (llama.cpp's whole-file quantiser `llama_model_quantize`, its tokenizer functions `llama_tokenize`, `llama_detokenize` and `llama_token_to_piece`, and its template function `llama_chat_apply_template`), `make audit-own-code` holds the link line and the own objects to that list, a change to the list is a change to the spec, and other third-party software runs only inside `bench/.venv/`, `bench/.uv-cache/` and `bench/vendor/`. The runtime is Rust on the stable toolchain with the standard library, one Objective-C module and Metal Shading Language, and the code over mlx-c and llama.cpp is Rust against their C headers with no C++ compilation unit.
- **A frozen request set is never edited.** A file that a `FROZEN.sha256` lists is not changed after it is frozen (the request sets will live under `bench/requests/`); a changed set invalidates every earlier figure for its model. A result file is machine output and is committed as the harness wrote it.
- **The reference project is read-only.** `/projects/productive/F03_digital-leadership/ax-k2-1` is read as the source of the model list and the workload shape. Nothing in it is changed, and three of its paths are never read: its `.secrets` files, `Axibra/route-access.json` and anything under `Axibra/sessions/`.
- **Downloaded models live in `models/` and never in git.** They are fetched at the pinned revisions of `bench/models.toml`. `.gitignore` excludes `/models/`, `/build/`, `/target/` and the three `bench/` directories named above; keep it that way.
- **Shell commands are written on a single line**, without backslash-newline continuations, in files and in replies alike.

## Validating a change

`make help` is the entry point: it lists every target of the plan, and a target marked `planned` has no rule yet. A change to the runtime is validated with the first four of these, `make lint` runs after every Rust edit, and the fifth runs only after a change to the files it names:

- `make build`: builds the runtime library; `rust-toolchain.toml` pins the compiler and `runtime/build.rs` compiles the Objective-C Metal host module with the system clang.
- `make test`: runs the units and the GPU routines, which need no model (the GPU self-test on the device among them), then the model walk of `runtime/tests/capi_models.rs` in release over every encoder model fetched under `models/`, skipping a model that is not fetched by name; with `models/` filled the walk takes minutes.
- `make lint`: rustfmt, then clippy with warnings as errors.
- `make audit-own-code`: confirms that the workspace holds no external package, that the link line names only system libraries, frameworks and the archives `runtime/foreign-libraries.json` lists in their listed build directories, that no object of asirl's own references a symbol that list forbids, that every listed project and component has its licence under `LICENSES/` naming its pin, and that every build of the shipped runtime (the own settings and the newest build record of each listed project) names a CPU target the list admits, at most `apple-m2`, and never `native`.
- `make nvfp4-check MODEL=qwen3.5-9b`: after a change to `runtime/gpu/kernels/nvfp4.metal`, `runtime/src/gpu/routines/nvfp4.rs` or `runtime/src/mlx/recipe.rs`, compares the 9B's nvfp4 tensors in asirl's cached file block for block with the reference file and holds them to spec C5.8, which no unit test reaches; it needs the 9B fetched, Ollama's 9B store present and a built cache.

A change to the harness is validated with:

- `make bench-selftest`: the harness's own tests against a fake adapter.
- `make venv`: the harness's Python environment in `bench/.venv`, built from the lock file.
- `python3 -B -m bench.harness.manifest --check bench/models.toml`: checks the model manifest.

## Spec and plan

The spec is `261109-1521-spec-apple-silicon-inference-runtime-v1.md`; the implementation plan is `261109-1644-plan-apple-silicon-inference-runtime-v1.md`. Both are records in the workbench under `fusion-workbench/`, and a record can move inside it, so look one up by its file name: `find fusion-workbench -name '<file name>'`.
