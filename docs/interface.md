# The interface of the runtime

asima is called from C through `runtime/include/asima.h` and the static library `target/release/libasima.a`, and from Go through the package `go/asima`, which wraps the C interface and nothing else. This document describes the encoder interface as plan steps 31, 37 and 42 completed it: loading a model, its kind, embedding texts, labelling tokens, labelling pairs, one result handle for the three calls, releasing, and the error object. The generation calls and the scoring call of step 53 are listed at the end. The header's comments and the Go package's documentation are the exact contract; `runtime/tests/capi_layout.rs` holds the header and the Rust declarations together, and `runtime/tests/capi_models.rs` and `go/asima/asima_test.go` hold both interfaces to the models.

**What a model answers follows its head**, read from `config.json`, and `asima_model_kind` says which: an embedder (a `...Model` class with its sentence-transformers files, `ASIMA_KIND_EMBED`) answers `asima_embed`, a token classifier (`...ForTokenClassification`, wtpsplit's `SubwordXLMForTokenClassification` among them, `ASIMA_KIND_LABEL_TOKENS`) `asima_label_tokens`, and a sequence classifier (`...ForSequenceClassification`, `ASIMA_KIND_LABEL_PAIRS`) `asima_label_pairs`. A call on a model of another kind fails with `ASIMA_ERROR_ARGUMENT` naming the call the model takes. The three calls hand out one result type, `asima_result`, whose accessors answer for the kind that made it and give 0 or NULL for the others.

## What the library is, and how it is linked

The library is own code over Apple's system libraries. Its link line asks the consumer for `-lobjc -framework Foundation -framework Metal` beside the archive and the C library, nothing else (`make audit-own-code` reads the archive's `native-static-libs` line and holds it to that). `make build` writes the archive; `make examples` builds the four example programs against it, the C ones with the system clang and linker (`examples/c/embed.c`, `examples/c/labels.c`), the Go ones through the package (`examples/go/embed`, `examples/go/labels`), and runs each on its model where that model is fetched under `models/`. The deployment target is macOS 15.

```
clang -std=c11 -I runtime/include examples/c/labels.c target/release/libasima.a -lobjc -framework Foundation -framework Metal -o labels
```

The Go package requires no other module: its `go.mod` names the module and the Go version, and its cgo directives name the header directory and the archive by their paths in this repository, so `go build` and `go test` work from the tree as it lies with the module proxy switched off (`make test-go` runs them with `GOFLAGS=-mod=mod GOPROXY=off`). A consumer outside the repository points `CGO_CFLAGS` at its copy of the header and `CGO_LDFLAGS` at its copy of the archive and the three link flags above.

## The C interface

| Function | Does | Ownership |
|---|---|---|
| `asima_version()` | The library's version: the crate version, `+`, and the build id, the first twelve characters of the git commit the library was built from, `.dirty` appended when the library's inputs differed from that commit, `unknown` where git could not say | A static string; never freed |
| `asima_build()` | The build in words: the full commit, whether the inputs matched it, the cargo profile and the deployment target | A static string; never freed |
| `asima_model_load(dir, options, &model, &error)` | Loads the model of a directory as the publisher ships it (`config.json`, `tokenizer.json`, the sentence-transformers files of an embedder, the safetensors files or the checkpoint archive) on the default GPU; `options` may be NULL | The caller owns `model` and releases it with `asima_model_release` |
| `asima_model_release(model)` | Releases the model and every GPU resource it holds | Accepts NULL; never while a call on the model is in flight |
| `asima_model_kind(model)` | Which call the model answers: `ASIMA_KIND_EMBED` (1), `ASIMA_KIND_LABEL_TOKENS` (2) or `ASIMA_KIND_LABEL_PAIRS` (3) | Read from the model; 0 for NULL |
| `asima_model_dimension(model)`, `asima_model_token_limit(model)`, `asima_model_load_seconds(model)` | The width of an uncut vector (the hidden size), the limit a text is held to unless the caller sets one (the publisher's `max_seq_length`, at most the position table), and the seconds the load took | Read from the model; 0 for NULL |
| `asima_embed(model, texts, count, options, &result, &error)` | Embeds `count` NUL-terminated UTF-8 texts, one vector each, in the caller's order; `count` may be 0 and `options` NULL | The caller owns `result` and releases it with `asima_result_release`; the texts stay the caller's and are read during the call only |
| `asima_label_tokens(model, texts, count, options, &result, &error)` | Labels every token of `count` texts, in the caller's order: per text the token ids, one label per id and one probability per id, the one the label was decided from; `count` may be 0 and `options` NULL | As `asima_embed` |
| `asima_label_pairs(model, pairs, count, options, &result, &error)` | Labels `count` pairs (`asima_pair`: premise and hypothesis), in the caller's order: per pair the label, the argmax of the class probabilities, and the probabilities, the softmax over the head's scores; `count` may be 0 and `options` NULL, of which only `token_limit` and `refuse_over_limit` are read | As `asima_embed`; the pairs stay the caller's |
| `asima_result_count(result)` | The number of entries: the texts, or the pairs, of the call | Read from the result |
| `asima_result_dimension(result)` | The length of every vector of an embedding result; 0 for a label result | Read from the result |
| `asima_result_label_count(result)`, `asima_result_label_name(result, label)` | The number of label names of a label result, one per label the call can decide, and the name of label `label` as `config.json` gives it; 0 and NULL for an embedding result. A token head with one score has two: label 1 carries the head's one name, label 0 the empty string | The name is owned by the result, valid until it is released |
| `asima_result_vector(result, index)` | The vector of text `index`, `dimension` floats | Owned by the result, valid until it is released; NULL for a label result or an index out of range |
| `asima_result_ids(result, index)` | The token ids of text `index` of a token-label result, `asima_result_tokens(result, index)` values | Owned by the result; NULL for another result or an index out of range |
| `asima_result_labels(result, index)` | The labels of entry `index`, each an index into the label names: one per id of a text, the one label of a pair | Owned by the result; NULL for an embedding result or an index out of range |
| `asima_result_scores(result, index)` | The probabilities of entry `index`: one per id of a text, or `label_count` class probabilities of a pair | Owned by the result; NULL for an embedding result or an index out of range |
| `asima_result_shortened(result, index)`, `asima_result_tokens(result, index)` | 1 when the entry was shortened to the token limit, else 0; the tokens of the entry: the tokens a text was embedded from, the ids a labelled text carries, the tokens a pair was encoded to | Read from the result |
| `asima_result_release(result)` | Releases a result | Accepts NULL |
| `asima_error_code(error)`, `asima_error_message(error)` | The code, one of `ASIMA_ERROR_*`; the reason in words with the file it concerns in front where one is known | The message is owned by the error, valid until it is freed; 0 and "" for NULL |
| `asima_error_free(error)` | Frees an error | Accepts NULL |

**Status and errors.** Every call that can fail returns `int32_t`: `ASIMA_OK` (0), or the error's code, the same integer `asima_error_code` gives. When the call's `error` argument is not NULL, `*error` receives the error object on failure and NULL on success; with `error` NULL the reason is dropped and the code is all the caller learns. The codes are the numbers of `Code` in `runtime/src/error.rs`, fixed and never reordered. Each row's example is a message a test provokes (`runtime/src/capi/mod.rs`, `runtime/tests/capi_models.rs`, `go/asima/asima_test.go`), with the file's path in front where one is known:

| Constant | Number | Meaning | Provoked by, and the message |
|---|---|---|---|
| `ASIMA_ERROR_IO` | 1 | A file could not be read or opened | A directory with no model: `<dir>/config.json: No such file or directory (os error 2)` |
| `ASIMA_ERROR_FORMAT` | 2 | A file's content is not what its format requires | A damaged `config.json` (`{"model_type": "bert",`): `<dir>/config.json: line 1, column 23: expected a key, found the end of input` |
| `ASIMA_ERROR_MISSING` | 3 | A file is well formed but lacks something the runtime needs | A `config.json` of `model_type` and `architectures` alone: `<dir>/config.json: the field `hidden_size` is required and absent` |
| `ASIMA_ERROR_UNSUPPORTED` | 4 | A file names something the runtime does not implement: an architecture, a tokenizer stage, a pooling | A `config.json` with `"model_type": "gpt2"`: `<dir>/config.json: unknown architecture "gpt2" (class GPT2Model)` |
| `ASIMA_ERROR_MEMORY` | 5 | The model needs more memory than the machine, or the caller's limit, provides | all-MiniLM-L6-v2 under `memory_limit` 1: `the model needs 0.09 GiB (0.08 GiB of weight files and 0.01 GiB of activations at 512 tokens) and 0.00 GiB (64.00 GiB on the machine, limited by the caller to 0.00 GiB) is available` |
| `ASIMA_ERROR_GPU` | 6 | The GPU refused a call or failed a pass | Not provoked by a test: the device is the machine's; the message carries the host module's text |
| `ASIMA_ERROR_ARGUMENT` | 7 | An argument the runtime cannot act on: a NULL where a value is needed, a text that is not UTF-8, a cut beyond the width, a token limit beyond the position table, a stride beyond the window, a call the model's kind does not answer, a text over the limit under `refuse_over_limit` | A text of 50 tokens under a limit of 6 with the flag: `texts[1] has 50 tokens, special tokens included, over the limit of 6; the call refuses shortening` |
| `ASIMA_ERROR_INTERNAL` | 8 | A defect of the runtime: a panic caught at the boundary, the message carrying the panic's text | A panic in a unit test: `a panic inside the runtime: a defect at line 7` |

**Panics never cross.** Every `extern "C"` function runs its body under `std::panic::catch_unwind` (`runtime/src/capi/mod.rs`, `guarded`), so a panic inside the runtime becomes `ASIMA_ERROR_INTERNAL` with its message rather than an abort of the caller's process; the release functions swallow one, because they have no way to report it.

**Options.** The structs are `#[repr(C)]` over fixed-width fields; a NULL options pointer, and a zero field, set nothing.

| Struct | Field | Meaning |
|---|---|---|
| `asima_load_options` | `memory_limit` | Bytes; the bar the memory check before any GPU buffer exists is held to, below what the machine provides. 0: the machine's own figure |
| `asima_embed_options` | `prefix` | Put in front of every text before tokenisation: the query instruction or the passage prefix the model publishes for the text's role (below). NULL or "": none |
| | `dimensions` | Keep the first n values of every vector, scaled to unit length again (the published cut of a model that allows one). 0: the whole vector; more than the width is an argument error |
| | `token_limit` | Hold every text to this many tokens, special tokens included. 0: the model's own limit; more than the position table is an argument error |
| | `refuse_over_limit` | 1: a text over the limit fails the call. 0: it is shortened with the flag (below) |
| `asima_label_options` | `token_limit` | The longest sequence the model sees, special tokens included: the window of a token-label call, the limit of a pair. 0: the model's own limit |
| | `stride` | Token labels: run a text over the window in windows advanced by this many tokens and average the scores where they overlap. 0: such a text is shortened to the window with the flag, or refused. More than the window less the special tokens is an argument error |
| | `last_window_remainder` | Token labels in windows: 1 when the last window holds the rest of the text (ax-k2-1's named-entity package); 0 when it is pulled back to hold a full body (wtpsplit, ax-k2-1's sentence package) |
| | `drop_special_positions` | Token labels: 1 when the ids and labels leave out the template's special tokens, as wtpsplit reports them; 0 when they carry them, as the reference library's token classifier reports them |
| | `threshold` | Token labels of a head with one score per token: the probability above which the label is 1. 0: 0.5; wtpsplit's threshold for its `sm` models is 0.25. Outside 0 to 1 is an argument error |
| | `refuse_over_limit` | 1: a text or pair over the limit fails the call. 0: it is shortened with the flag. A pair call reads this field and `token_limit` alone |

`runtime/src/pipeline/label_tokens.rs` states the windows exactly. **The window settings are the caller's**, not the model's: wtpsplit's `extract` and ax-k2-1's two token-label packages set the stride, the geometry of the last window, the special positions and the threshold in their own code, and the model's files carry none of them, so the runtime holds no table of per-model policy and two callers of one model may legitimately differ. The harness adapter (`bench/harness/adapters/asima.py`) imports ax-k2-1's settings and passes them to the timing runner, which passes them on.

**Texts over the token limit.** Every call holds a text, or a pair, to a token limit, special tokens included: the model's own or the caller's. By default a longer text is shortened to the limit and its entry says so (`asima_result_shortened`, `Shortened`), which is the spec's default (C2) and what the comparison records measure; with `refuse_over_limit` set the call fails instead with `ASIMA_ERROR_ARGUMENT` naming the first entry over the limit and its token count (the row above), and nothing is computed. A pair is shortened from its longer text first, as the reference library does; a token-label call with a `stride` runs a longer text in windows and shortens nothing, so there the flag refuses nothing.

**Queries and documents.** A model whose embeddings differ by role publishes a query instruction, and some a passage prefix; in the model set, as `bench/models.toml` records them: multilingual-e5-base `query: ` and `passage: `, snowflake-arctic-embed-m-v2.0 `query: `, Qwen3-Embedding-0.6B `Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:` (ending on the colon, no space). The caller marks a text as a query by passing that instruction as `prefix` (Go: `EmbedOptions.Prefix`), and as a document by passing the passage prefix or none; the runtime puts the prefix in front of the text as the publisher's code does, with no separator of its own, and adds no prefix on its own, because the model files carry the instruction for some models only (Qwen3 and snowflake name theirs in `config_sentence_transformers.json`, the E5 model does not), and a prefix applied silently for some models and not others would be a silent gap. A batch of both roles is two calls.

**Labels.** For a head with several labels the label of a token is the argmax over its scores and the score the result carries is that label's softmax probability; for a head with one score (sat-3l-sm, whose score is the newline score) the label is 1 when the sigmoid of the score is above the threshold and the score carried is that sigmoid, and the result's two label names are the empty string for 0 and the head's one name for 1, because the model's files name the scored class alone and the runtime invents no name. Where windows overlap the scores are averaged before the label is decided. A pair's label is the argmax of the softmax over the head's scores, which the result carries as the probabilities.

**Types.** Opaque handles, the three option structs, the pair struct, `size_t`, `int32_t`, `uint32_t`, `uint64_t`, `double`, `float`, `const char *`, `const float *` and `const uint32_t *`; no Rust type crosses. Strings are UTF-8 and NUL-terminated in both directions.

## The Go package

```go
import "asima.local/go/asima"

model, err := asima.Load("models/multilingual-e5-base", nil)   // *asima.LoadOptions{MemoryLimit}
defer model.Close()
switch model.Kind() { case asima.KindEmbed, asima.KindLabelTokens, asima.KindLabelPairs: }
queries, err := model.Embed(texts, &asima.EmbedOptions{Prefix: "query: "})
passages, err := model.Embed(texts, &asima.EmbedOptions{Prefix: "passage: ", RefuseOverLimit: true})
for _, e := range queries.Embeddings { _ = e.Vector; _ = e.Shortened; _ = e.Tokens }

sat, err := asima.Load("models/sat-3l-sm", nil)
labelled, err := sat.LabelTokens(texts, &asima.LabelOptions{Stride: 256, DropSpecialPositions: true, Threshold: 0.25})
for _, t := range labelled.Texts { _ = t.IDs; _ = t.Labels; _ = t.Scores; _ = t.Shortened }   // labelled.Names holds the label names

classifier, err := asima.Load("models/bge-m3-zeroshot-v2.0-c", nil)
pairs, err := classifier.LabelPairs([]asima.Pair{{First: premise, Second: hypothesis}}, &asima.LabelOptions{TokenLimit: 512})
for _, p := range pairs.Pairs { _ = p.Label; _ = p.Probabilities; _ = p.Shortened; _ = p.Tokens }
```

`Load`, `(*Model).Close`, `(*Model).Kind`, `(*Model).Embed`, `(*Model).LabelTokens`, `(*Model).LabelPairs`, `(*Model).Dimension`, `(*Model).TokenLimit`, `(*Model).LoadSeconds`, `Version()` and `Build()` mirror the C functions; `EmbedOptions` and `LabelOptions` mirror the two option structs field by field, with Go booleans for the flags (`RefuseOverLimit`, `LastWindowRemainder`, `DropSpecialPositions`), and `Kind` mirrors `ASIMA_KIND_*` (`KindEmbed`, `KindLabelTokens`, `KindLabelPairs`, printed as the harness's kind names). A failure is an `*asima.Error` with `Code` (`asima.CodeIO` to `asima.CodeInternal`, the numbers above) and `Message`; `errors.Is(err, &asima.Error{Code: asima.CodeArgument})` tests the code. The three calls copy their results out of the runtime before they return, so a result needs no release; `Close` releases the model's GPU resources, waits for calls in flight, and is the one thing the garbage collector does not do, so every `Load` is paired with a `Close`. A call on a closed model returns an error of `CodeArgument`, and `Kind`, `Dimension`, `TokenLimit` and `LoadSeconds` return 0. A string holding a NUL character and a negative option are refused with `CodeArgument` before the call, because the C interface takes NUL-terminated strings and unsigned sizes.

## Thread safety

A loaded model may be used from several threads or goroutines at once, as the pipelines give it (`runtime/src/pipeline/`): the texts or pairs of a call are tokenised in parallel outside any lock, and the GPU passes of one model run one after another behind the model's own lock, one workspace per model (`Model::workspace`). A call's result does not depend on what other threads run: a call packs its own texts into its own batches, the passes of one model are serialised, and no routine reduces in an order the scheduler chooses (`runtime/gpu/kernels/` holds no atomic; its reductions are simdgroup and threadgroup sums in a fixed order), so the same texts give the same bytes from sixteen threads as from one. `runtime/tests/capi_models.rs` holds the C interface to that with sixteen threads on all-MiniLM-L6-v2, each embedding the same 24 texts from its own starting point so that the packing differs, and `go/asima/asima_test.go` the Go package with sixteen goroutines, both bit for bit against the sequential call. A result and an error object belong to the thread that holds them, as any heap object does. Releasing a model while another call on it is in flight is a caller's error the interface cannot catch; the Go package serialises `Close` against calls in flight with a read-write lock.

## What the tests hold the interface to

- `runtime/tests/capi_layout.rs`: the header and the Rust declarations name the same functions with the same signatures, the same option structs with the same fields in the same order, the same handles, and the same constants.
- `runtime/src/capi/`, unit tests: NULL arguments, a NUL in a text, the panic guard, and the codes a missing directory, a damaged, an incomplete and an unsupported `config.json` give (scratch files under the system's temporary directory, never under `models/`).
- `runtime/tests/capi_models.rs` and `go/asima/asima_test.go`, under `ASIMA_MODELS` (`make test`, `make test-go`): every encoder model of the Makefile's `CLOSENESS_ENCODERS` loaded and called through the call its kind names, a model that is not fetched skipped by name; the memory refusal; a text, a labelled text and a pair over the limit shortened by default and refused on request; sixteen threads or goroutines on one model.
- `make examples`: the four example programs built against the published interface and run on their models where fetched.

## What is not here yet

The generation calls (`asima_generate_start`, `asima_generate_next`, the token count, the stop cause and the switch that continues past the end token, step 53) and the scoring call the harness uses for the closeness of generated text (`asima_score`, step 53) are listed in the plan's `## API Changes` and arrive with their step. The runtime loads the BERT, XLM-RoBERTa and GTE encoders, with or without a label head, and the Qwen3 decoder as an embedder; every other architecture of the model set is refused with `ASIMA_ERROR_UNSUPPORTED` naming the plan step that brings it up.
