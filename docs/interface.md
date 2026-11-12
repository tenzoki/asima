# The interface of the runtime

asima is called from C through `runtime/include/asima.h` and the static library `target/release/libasima.a`, and from Go through the package `go/asima`, which wraps the C interface and nothing else. This document describes the first cut (plan step 31): loading a model, embedding texts, releasing, and the error object. It grows with the label calls of step 37, the completion of the encoder interface in step 42 and the generation calls of step 53; the header's comments and the Go package's documentation are the exact contract, and `runtime/tests/capi_layout.rs` holds the header and the Rust declarations together.

## What the library is, and how it is linked

The library is own code over Apple's system libraries. Its link line asks the consumer for `-lobjc -framework Foundation -framework Metal` beside the archive and the C library, nothing else (`make audit-own-code` reads the archive's `native-static-libs` line and holds it to that). `make build` writes the archive and `make examples` builds the two example programs against it, the C one with the system clang and linker (`examples/c/embed.c`), the Go one through the package (`examples/go/embed`). The deployment target is macOS 15.

```
clang -std=c11 -I runtime/include examples/c/embed.c target/release/libasima.a -lobjc -framework Foundation -framework Metal -o embed
```

The Go package requires no other module: its `go.mod` names the module and the Go version, and its cgo directives name the header directory and the archive by their paths in this repository, so `go build` and `go test` work from the tree as it lies with the module proxy switched off (`make test-go` runs them with `GOFLAGS=-mod=mod GOPROXY=off`). A consumer outside the repository points `CGO_CFLAGS` at its copy of the header and `CGO_LDFLAGS` at its copy of the archive and the three link flags above.

## The C interface

| Function | Does | Ownership |
|---|---|---|
| `asima_version()` | The library's version: the crate version, `+`, and the build id, the first twelve characters of the git commit the library was built from, `.dirty` appended when the library's inputs differed from that commit, `unknown` where git could not say | A static string; never freed |
| `asima_build()` | The build in words: the full commit, whether the inputs matched it, the cargo profile and the deployment target | A static string; never freed |
| `asima_model_load(dir, options, &model, &error)` | Loads the model of a directory as the publisher ships it (`config.json`, `tokenizer.json`, the sentence-transformers files, the safetensors files) on the default GPU; `options` may be NULL | The caller owns `model` and releases it with `asima_model_release` |
| `asima_model_release(model)` | Releases the model and every GPU resource it holds | Accepts NULL; never while a call on the model is in flight |
| `asima_model_dimension(model)`, `asima_model_token_limit(model)`, `asima_model_load_seconds(model)` | The width of an uncut vector, the limit a text is shortened to unless the caller sets one, and the seconds the load took | Read from the model; 0 for NULL |
| `asima_embed(model, texts, count, options, &result, &error)` | Embeds `count` NUL-terminated UTF-8 texts, one vector each, in the caller's order; `count` may be 0 and `options` NULL | The caller owns `result` and releases it with `asima_result_release`; the texts stay the caller's and are read during the call only |
| `asima_result_count(result)`, `asima_result_dimension(result)` | The number of embeddings and the length of every vector | Read from the result |
| `asima_result_vector(result, index)` | The vector of text `index`, `dimension` floats | Owned by the result, valid until it is released; NULL for an index out of range |
| `asima_result_shortened(result, index)`, `asima_result_tokens(result, index)` | 1 when the text was shortened to the token limit, else 0; the tokens the text was embedded from, special tokens included | Read from the result |
| `asima_result_release(result)` | Releases a result | Accepts NULL |
| `asima_error_code(error)`, `asima_error_message(error)` | The code, one of `ASIMA_ERROR_*`; the reason in words with the file it concerns in front where one is known | The message is owned by the error, valid until it is freed; 0 and "" for NULL |
| `asima_error_free(error)` | Frees an error | Accepts NULL |

**Status and errors.** Every call that can fail returns `int32_t`: `ASIMA_OK` (0), or the error's code, the same integer `asima_error_code` gives. When the call's `error` argument is not NULL, `*error` receives the error object on failure and NULL on success; with `error` NULL the reason is dropped and the code is all the caller learns. The codes are the numbers of `Code` in `runtime/src/error.rs`, fixed and never reordered:

| Constant | Number | Meaning |
|---|---|---|
| `ASIMA_ERROR_IO` | 1 | A file could not be read or opened |
| `ASIMA_ERROR_FORMAT` | 2 | A file's content is not what its format requires |
| `ASIMA_ERROR_MISSING` | 3 | A file lacks something the runtime needs |
| `ASIMA_ERROR_UNSUPPORTED` | 4 | A file names something the runtime does not implement: an architecture, a tokenizer stage, a pooling |
| `ASIMA_ERROR_MEMORY` | 5 | The model needs more memory than the machine, or the caller's limit, provides |
| `ASIMA_ERROR_GPU` | 6 | The GPU refused a call or failed a pass |
| `ASIMA_ERROR_ARGUMENT` | 7 | An argument the runtime cannot act on: a NULL where a value is needed, a text that is not UTF-8, a cut beyond the width, a token limit beyond the position table |
| `ASIMA_ERROR_INTERNAL` | 8 | A defect of the runtime: a panic caught at the boundary, the message carrying the panic's text |

**Panics never cross.** Every `extern "C"` function runs its body under `std::panic::catch_unwind` (`runtime/src/capi/mod.rs`, `guarded`), so a panic inside the runtime becomes `ASIMA_ERROR_INTERNAL` with its message rather than an abort of the caller's process; the release functions swallow one, because they have no way to report it.

**Options.** `asima_load_options` carries `memory_limit` (bytes; 0 for the machine's own figure), the bar the memory check before any GPU buffer exists is held to. `asima_embed_options` carries `prefix` (put in front of every text before tokenisation, the query instruction of a model that has one; the caller applies the prefix its role prescribes and the runtime adds none of its own; NULL or "" for none), `dimensions` (keep the first n values of every vector, scaled to unit length again; 0 for the whole vector) and `token_limit` (shorten every text to this many tokens, special tokens included; 0 for the model's own limit). Both structs are `#[repr(C)]` over fixed-width fields; a NULL options pointer sets nothing.

**Types.** Opaque handles, the two option structs, `size_t`, `int32_t`, `uint64_t`, `double`, `const char *` and `const float *`; no Rust type crosses. Strings are UTF-8 and NUL-terminated in both directions.

## The Go package

```go
import "asima.local/go/asima"

model, err := asima.Load("models/all-MiniLM-L6-v2", nil)   // *asima.LoadOptions{MemoryLimit}
defer model.Close()
result, err := model.Embed(texts, &asima.EmbedOptions{Prefix: "query: ", Dimensions: 0, TokenLimit: 0})
for _, e := range result.Embeddings { _ = e.Vector; _ = e.Shortened; _ = e.Tokens }
```

`Load`, `(*Model).Close`, `(*Model).Embed`, `(*Model).Dimension`, `(*Model).TokenLimit`, `(*Model).LoadSeconds`, `Version()` and `Build()` mirror the C functions. A failure is an `*asima.Error` with `Code` (`asima.CodeIO` to `asima.CodeInternal`, the numbers above) and `Message`; `errors.Is(err, &asima.Error{Code: asima.CodeArgument})` tests the code. `Embed` copies the vectors out of the runtime before it returns, so a result needs no release; `Close` releases the model's GPU resources, waits for calls in flight, and is the one thing the garbage collector does not do, so every `Load` is paired with a `Close`. A call on a closed model returns an error of `CodeArgument`. A string holding a NUL character is refused with `CodeArgument` before the call, because the C interface takes NUL-terminated strings.

## Thread safety

A loaded model may be used from several threads or goroutines at once, as the pipeline gives it (`runtime/src/pipeline/embed.rs`): the texts of a call are tokenised in parallel outside any lock, and the GPU passes of one model run one after another behind the model's own lock, one workspace per model (`Model::workspace`). A result and an error object belong to the thread that holds them, as any heap object does. Releasing a model while another call on it is in flight is a caller's error the interface cannot catch; the Go package serialises `Close` against calls in flight with a read-write lock.

## What is not here yet

The label calls (`asima_label_tokens`, `asima_label_pairs`, step 37), the completion of the encoder interface (step 42), the generation calls (`asima_generate_start`, `asima_generate_next`, the token count, the stop cause and the switch that continues past the end token, step 53) and the scoring call the harness uses for the closeness of generated text (`asima_score`, step 53) are listed in the plan's `## API Changes` and arrive with their steps. The runtime loads the BERT path today; every other architecture of the model set is refused with `ASIMA_ERROR_UNSUPPORTED` naming the plan step that brings it up.
