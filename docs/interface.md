# The interface of the runtime

asima is called from C through `runtime/include/asima.h` and the static library `target/release/libasima.a`, and from Go through the package `go/asima`, which wraps the C interface and nothing else. This document describes the first cut of plan step 31, loading a model, embedding texts, releasing, and the error object, and the first cut of step 37, the two label calls over the same result handle. It grows with the completion of the encoder interface in step 42 and the generation calls of step 53; the header's comments and the Go package's documentation are the exact contract, and `runtime/tests/capi_layout.rs` holds the header and the Rust declarations together.

**What a model answers follows its head**, read from `config.json`: an embedder (a `...Model` class with its sentence-transformers files) answers `asima_embed`, a token classifier (`...ForTokenClassification`, wtpsplit's `SubwordXLMForTokenClassification` among them) `asima_label_tokens`, and a sequence classifier (`...ForSequenceClassification`) `asima_label_pairs`. A call on a model of another head fails with `ASIMA_ERROR_ARGUMENT` naming the call the model takes. The three calls hand out one result type, `asima_result`, whose accessors answer for the kind that made it and give 0 or NULL for the others.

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
| `asima_label_tokens(model, texts, count, options, &result, &error)` | Labels every token of `count` texts, in the caller's order: per text the token ids, one label per id and one probability per id, the one the label was decided from; `count` may be 0 and `options` NULL | As `asima_embed` |
| `asima_label_pairs(model, pairs, count, options, &result, &error)` | Labels `count` pairs (`asima_pair`: premise and hypothesis), in the caller's order: per pair the label, the argmax of the class probabilities, and the probabilities, the softmax over the head's scores; `count` may be 0 and `options` NULL, of which only `token_limit` is read | As `asima_embed`; the pairs stay the caller's |
| `asima_result_count(result)` | The number of entries: the texts, or the pairs, of the call | Read from the result |
| `asima_result_dimension(result)` | The length of every vector of an embedding result; 0 for a label result | Read from the result |
| `asima_result_label_count(result)`, `asima_result_label_name(result, label)` | The number of label names of a label result and the name of label `label` as `config.json` gives it; 0 and NULL for an embedding result | The name is owned by the result, valid until it is released |
| `asima_result_vector(result, index)` | The vector of text `index`, `dimension` floats | Owned by the result, valid until it is released; NULL for a label result or an index out of range |
| `asima_result_ids(result, index)` | The token ids of text `index` of a token-label result, `asima_result_tokens(result, index)` values | Owned by the result; NULL for another result or an index out of range |
| `asima_result_labels(result, index)` | The labels of entry `index`, each an index into the label names: one per id of a text, the one label of a pair | Owned by the result; NULL for an embedding result or an index out of range |
| `asima_result_scores(result, index)` | The probabilities of entry `index`: one per id of a text, or `label_count` class probabilities of a pair | Owned by the result; NULL for an embedding result or an index out of range |
| `asima_result_shortened(result, index)`, `asima_result_tokens(result, index)` | 1 when the entry was shortened to the token limit, else 0; the tokens of the entry: the tokens a text was embedded from, the ids a labelled text carries, the tokens a pair was encoded to | Read from the result |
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

**Options.** `asima_load_options` carries `memory_limit` (bytes; 0 for the machine's own figure), the bar the memory check before any GPU buffer exists is held to. `asima_embed_options` carries `prefix` (put in front of every text before tokenisation, the query instruction of a model that has one; the caller applies the prefix its role prescribes and the runtime adds none of its own; NULL or "" for none), `dimensions` (keep the first n values of every vector, scaled to unit length again; 0 for the whole vector) and `token_limit` (shorten every text to this many tokens, special tokens included; 0 for the model's own limit). `asima_label_options` carries `token_limit` (the window of a token-label call and the limit of a pair, special tokens included; 0 for the model's own), and for token labels the window settings of wtpsplit and of ax-k2-1's token-label packages: `stride` (run a text over the window in windows advanced by this many tokens and average the scores where they overlap; 0 shortens such a text to the window with the flag), `last_window_remainder` (1 when the last window holds the rest of the text; 0 when it is pulled back to hold a full body, as wtpsplit does), `drop_special_positions` (1 when the ids and labels leave out the template's special tokens, as wtpsplit reports them; 0 when they carry them, as the reference library's token classifier reports them) and `threshold` (for a head with one score per token, the probability above which the label is 1; 0 for 0.5; wtpsplit's threshold for its `sm` models is 0.25). `runtime/src/pipeline/label_tokens.rs` states the windows exactly. The structs are `#[repr(C)]` over fixed-width fields; a NULL options pointer sets nothing.

**Labels.** For a head with several labels the label of a token is the argmax over its scores and the score the result carries is that label's softmax probability; for a head with one score (sat-3l-sm, whose score is the newline score) the label is 1 when the sigmoid of the score is above the threshold and the score carried is that sigmoid. Where windows overlap the scores are averaged before the label is decided. A pair's label is the argmax of the softmax over the head's scores, which the result carries as the probabilities.

**Types.** Opaque handles, the three option structs, the pair struct, `size_t`, `int32_t`, `uint32_t`, `uint64_t`, `double`, `float`, `const char *`, `const float *` and `const uint32_t *`; no Rust type crosses. Strings are UTF-8 and NUL-terminated in both directions.

## The Go package

```go
import "asima.local/go/asima"

model, err := asima.Load("models/all-MiniLM-L6-v2", nil)   // *asima.LoadOptions{MemoryLimit}
defer model.Close()
result, err := model.Embed(texts, &asima.EmbedOptions{Prefix: "query: ", Dimensions: 0, TokenLimit: 0})
for _, e := range result.Embeddings { _ = e.Vector; _ = e.Shortened; _ = e.Tokens }

sat, err := asima.Load("models/sat-3l-sm", nil)
labelled, err := sat.LabelTokens(texts, &asima.LabelOptions{Stride: 256, DropSpecialPositions: true, Threshold: 0.25})
for _, t := range labelled.Texts { _ = t.IDs; _ = t.Labels; _ = t.Scores; _ = t.Shortened }   // labelled.Names holds the label names

classifier, err := asima.Load("models/bge-m3-zeroshot-v2.0-c", nil)
pairs, err := classifier.LabelPairs([]asima.Pair{{First: premise, Second: hypothesis}}, &asima.LabelOptions{TokenLimit: 512})
for _, p := range pairs.Pairs { _ = p.Label; _ = p.Probabilities; _ = p.Shortened; _ = p.Tokens }
```

`Load`, `(*Model).Close`, `(*Model).Embed`, `(*Model).LabelTokens`, `(*Model).LabelPairs`, `(*Model).Dimension`, `(*Model).TokenLimit`, `(*Model).LoadSeconds`, `Version()` and `Build()` mirror the C functions; `LabelOptions` mirrors `asima_label_options` with Go booleans for its two flags. A failure is an `*asima.Error` with `Code` (`asima.CodeIO` to `asima.CodeInternal`, the numbers above) and `Message`; `errors.Is(err, &asima.Error{Code: asima.CodeArgument})` tests the code. The three calls copy their results out of the runtime before they return, so a result needs no release; `Close` releases the model's GPU resources, waits for calls in flight, and is the one thing the garbage collector does not do, so every `Load` is paired with a `Close`. A call on a closed model returns an error of `CodeArgument`. A string holding a NUL character is refused with `CodeArgument` before the call, because the C interface takes NUL-terminated strings.

## Thread safety

A loaded model may be used from several threads or goroutines at once, as the pipelines give it (`runtime/src/pipeline/`): the texts or pairs of a call are tokenised in parallel outside any lock, and the GPU passes of one model run one after another behind the model's own lock, one workspace per model (`Model::workspace`). A result and an error object belong to the thread that holds them, as any heap object does. Releasing a model while another call on it is in flight is a caller's error the interface cannot catch; the Go package serialises `Close` against calls in flight with a read-write lock.

## What is not here yet

The completion of the encoder interface (step 42), the generation calls (`asima_generate_start`, `asima_generate_next`, the token count, the stop cause and the switch that continues past the end token, step 53) and the scoring call the harness uses for the closeness of generated text (`asima_score`, step 53) are listed in the plan's `## API Changes` and arrive with their steps. The runtime loads the BERT and XLM-RoBERTa encoders today, with or without a label head; every other architecture of the model set is refused with `ASIMA_ERROR_UNSUPPORTED` naming the plan step that brings it up.
