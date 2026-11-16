# asirl

asirl is an inference runtime for Apple Silicon Macs, written by this project. Version 1 is specified to run a named set of encoder models and generative models on the GPU, to take text in and return embeddings, labels or generated text, and to be callable from C and from Go. The shipped runtime is to contain only code written in this project and calls into Apple's system libraries.

Version 1 succeeds on one measure. On the reference machine, an Apple M2 Max with 64 GB, it has to be faster than the fastest of ONNX Runtime, Ollama, llama.cpp and MLX for every model of its model set, while its results stay close to those of the uncompressed original models.

## Layout

The table is the planned layout. The steps of the implementation plan create and fill these directories one after another, so a directory that is missing has not been reached yet.

| Path | Holds |
|---|---|
| `runtime/` | The runtime: model loading, tokenizers, chat templates, the encoder and generation pipelines, the GPU routines, and the C interface |
| `go/asirl/` | The Go package `asirl`, built on the C interface |
| `examples/` | Example programs in C and Go that use only the published interfaces |
| `bench/` | The measurement harness and its data, outside the shipped runtime. See `bench/README.md` |
| `docs/` | The interface description, the measurement instructions, the hardware coverage and the list of steps kept on the CPU |
| `tools/` | Project tools that generate tables and time single routines |
| `models/` | Downloaded model files. Git ignores this directory |

## Commands

`make help` lists every target of the plan. A target marked `planned` has no rule yet.

## Spec and plan

The spec is `261109-1521-spec-apple-silicon-inference-runtime-v1.md`. The implementation plan is `261109-1644-plan-apple-silicon-inference-runtime-v1.md`. Both are records in the project's workbench under `fusion-workbench/`, and a record can move inside it, so look one up by its file name:

```sh
find fusion-workbench -name '261109-1521-spec-apple-silicon-inference-runtime-v1.md'
```
