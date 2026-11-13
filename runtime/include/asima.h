/*
 * asima: an inference runtime for Apple Silicon Macs. The C interface.
 *
 * This header is the published interface of the static library
 * target/release/libasima.a (`make build`). It declares the encoder
 * interface of plan steps 31, 37 and 42: loading a model, its kind,
 * embedding texts, labelling tokens, labelling pairs, one result handle for
 * the three, releasing, and the error object. The generation calls and the
 * scoring call follow in step 53. docs/interface.md describes the
 * interface; runtime/src/capi/ implements it; runtime/tests/capi_layout.rs
 * holds this header and the Rust declarations together, so a prototype
 * here stands on one line, ending in `);`, and a constant on one line as
 * `#define ASIMA_<NAME> <integer>`.
 *
 * Linking. The library is own code over Apple's system libraries and asks
 * its consumer for nothing else: beside the archive, the link line names
 * `-lobjc -framework Foundation -framework Metal` (and the C library, which
 * every link has). `make audit-own-code` holds it to that.
 *
 * Types. Every type is ABI stable: the opaque handles, the option structs
 * and the pair struct of fixed-width integers, `float` and pointers,
 * `size_t`, `int32_t`, `uint32_t`, `uint64_t`, `double`, `float`,
 * `const char *`, `const float *` and `const uint32_t *`. No Rust type
 * crosses.
 *
 * What a model answers follows its head, read from `config.json`, and
 * `asima_model_kind` says which: an embedder (a `...Model` class with its
 * sentence-transformers files, `ASIMA_KIND_EMBED`) answers `asima_embed`,
 * a token classifier (`...ForTokenClassification`,
 * `ASIMA_KIND_LABEL_TOKENS`) `asima_label_tokens`, a sequence classifier
 * (`...ForSequenceClassification`, `ASIMA_KIND_LABEL_PAIRS`)
 * `asima_label_pairs`. A call on a model of another kind fails with
 * `ASIMA_ERROR_ARGUMENT` naming the call the model takes. The three calls
 * hand out one result type, `asima_result`, whose accessors answer for the
 * kind that made it and give 0 or NULL for the others (the table in
 * runtime/src/capi/result.rs).
 *
 * Texts over the token limit. Every call holds a text, or a pair, to a
 * token limit, special tokens included: the model's own
 * (`asima_model_token_limit`) or the caller's `token_limit`. By default a
 * longer text is shortened to the limit and its entry says so
 * (`asima_result_shortened`); with `refuse_over_limit` set in the options
 * the call fails instead with `ASIMA_ERROR_ARGUMENT` naming the first entry
 * over the limit and its token count, and nothing is computed. A token-label
 * call with a `stride` runs a longer text in windows and shortens nothing.
 *
 * Queries and documents. A model whose embeddings differ by role publishes
 * a query instruction, and some a passage prefix (in the model set, as
 * bench/models.toml records them: multilingual-e5-base `query: ` and
 * `passage: `, snowflake-arctic-embed-m-v2.0 `query: `,
 * Qwen3-Embedding-0.6B its instruction ending on `Query:`); the caller
 * marks a text as a query by passing that instruction as `prefix` of
 * `asima_embed_options`, and as a document by passing the passage prefix or
 * none. The runtime puts the prefix in front of the text as the publisher's
 * code does, with no separator of its own, and adds no prefix on its own,
 * because the model files carry the instruction for some models only; a
 * batch of both roles is two calls.
 *
 * Status and errors. Every call that can fail returns `int32_t`: `ASIMA_OK`
 * (0), or the error's code, the same integer `asima_error_code` gives, one
 * of the `ASIMA_ERROR_*` constants below (the numbers of `Code` in
 * runtime/src/error.rs, fixed and never reordered). When the call's `error`
 * argument is not NULL, `*error` receives an error object on failure, which
 * the caller owns and frees with `asima_error_free`; on success `*error` is
 * set to NULL. With `error` NULL the reason is dropped and the code is all
 * the caller learns. A panic inside the runtime never crosses the boundary:
 * it is caught and reported as `ASIMA_ERROR_INTERNAL` with its message.
 *
 * Ownership. Whatever a call hands out through an `out` argument, the
 * caller owns and releases with the matching release function
 * (`asima_model_release`, `asima_result_release`, `asima_error_free`).
 * Whatever a call hands out as a plain pointer (`asima_error_message`,
 * `asima_result_vector`, `asima_result_ids`, `asima_result_labels`,
 * `asima_result_scores`, `asima_result_label_name`, `asima_version`,
 * `asima_build`) belongs to the object it was read from, or to the
 * library, and stays valid until that object is released; the caller never
 * frees it. Every release function accepts NULL and does nothing with it.
 * Input strings and input pairs belong to the caller and are read during
 * the call only. Strings are UTF-8 and NUL-terminated, in both directions.
 *
 * Threads. A loaded model may be used from several threads at once:
 * tokenisation runs outside any lock, and the GPU passes of one model run
 * one after another behind the model's own lock (one workspace per model).
 * A call's result does not depend on what other threads run: the same texts
 * give the same bytes from sixteen threads as from one
 * (runtime/tests/capi_models.rs holds it to that). A result and an error
 * object belong to the thread that holds them, as any heap object does.
 * `asima_model_release` must not run while another call on the model is
 * in flight.
 */

#ifndef ASIMA_H
#define ASIMA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* --- Status codes, the numbers of runtime/src/error.rs -------------------- */

#define ASIMA_OK 0
#define ASIMA_ERROR_IO 1
#define ASIMA_ERROR_FORMAT 2
#define ASIMA_ERROR_MISSING 3
#define ASIMA_ERROR_UNSUPPORTED 4
#define ASIMA_ERROR_MEMORY 5
#define ASIMA_ERROR_GPU 6
#define ASIMA_ERROR_ARGUMENT 7
#define ASIMA_ERROR_INTERNAL 8

/* --- Kinds of model, what `asima_model_kind` answers ------------------------ */

/* An embedder: answers `asima_embed`. */
#define ASIMA_KIND_EMBED 1
/* A token classifier: answers `asima_label_tokens`. */
#define ASIMA_KIND_LABEL_TOKENS 2
/* A sequence classifier: answers `asima_label_pairs`. */
#define ASIMA_KIND_LABEL_PAIRS 3

/* --- Opaque handles --------------------------------------------------------- */

/* A loaded model; `asima_model_load` makes one, `asima_model_release` ends it. */
typedef struct asima_model asima_model;
/* The result of one encoder call: the embeddings of `asima_embed`, the
 * token labels of `asima_label_tokens` or the pair labels of
 * `asima_label_pairs`; `asima_result_release` ends it. */
typedef struct asima_result asima_result;
/* What went wrong; a failing call makes one, `asima_error_free` ends it. */
typedef struct asima_error asima_error;

/* --- Options ---------------------------------------------------------------- */

/* What a caller may set when loading. Zero means "not set". */
typedef struct asima_load_options {
    /* The memory the model may take, in bytes, below what the machine
     * provides; the memory check before any GPU buffer exists is held to it.
     * 0: the machine's own figure. */
    uint64_t memory_limit;
} asima_load_options;

/* What a caller may set for an embedding call. NULL or zero means "not set". */
typedef struct asima_embed_options {
    /* Put in front of every text before tokenisation: the query instruction
     * or the passage prefix the model publishes for the text's role (the
     * header's "Queries and documents"). The caller applies the prefix its
     * role prescribes; the runtime adds none of its own. NULL or "": none. */
    const char *prefix;
    /* Keep the first `dimensions` values of every vector, scaled to unit
     * length again (the published cut of a model that allows one). 0: the
     * whole vector. More than the model's width is an argument error. */
    size_t dimensions;
    /* Hold every text to this many tokens, special tokens included.
     * 0: the model's own limit (`asima_model_token_limit`). More than the
     * model's position table holds is an argument error. */
    size_t token_limit;
    /* 1: a text over the token limit fails the call with
     * `ASIMA_ERROR_ARGUMENT` naming it. 0: it is shortened to the limit and
     * `asima_result_shortened` says so. */
    int32_t refuse_over_limit;
} asima_embed_options;

/* What a caller may set for a label call. Zero means "not set". A pair call
 * reads `token_limit` and `refuse_over_limit` alone. The window settings
 * are the caller's policy over a long text, as wtpsplit's `extract` and
 * ax-k2-1's token-label packages set them in their own code and not in the
 * model's files; runtime/src/pipeline/label_tokens.rs states the windows
 * exactly. */
typedef struct asima_label_options {
    /* The longest sequence the model sees, special tokens included: the
     * window of a token-label call, the limit of a pair. 0: the model's own
     * limit (`asima_model_token_limit`). */
    size_t token_limit;
    /* Token labels: run a text over the window in windows advanced by this
     * many tokens and average the scores where they overlap. 0: such a text
     * is shortened to the window with the flag, or refused with
     * `refuse_over_limit`. More than the window less the special tokens is
     * an argument error. */
    size_t stride;
    /* Token labels in windows: 1 when the last window holds the rest of the
     * text; 0 when it is pulled back to hold a full body (wtpsplit). */
    int32_t last_window_remainder;
    /* Token labels: 1 when the ids and labels leave out the template's
     * special tokens, as wtpsplit reports them; 0 when they carry them, as
     * the reference library's token classifier reports them. */
    int32_t drop_special_positions;
    /* Token labels of a head with one score per token: the probability above
     * which the label is 1. 0: 0.5. Outside 0 to 1 is an argument error. */
    float threshold;
    /* 1: a text or pair over the token limit fails the call with
     * `ASIMA_ERROR_ARGUMENT` naming it. 0: it is shortened to the limit and
     * `asima_result_shortened` says so. */
    int32_t refuse_over_limit;
} asima_label_options;

/* A pair of texts for `asima_label_pairs`: the premise and the hypothesis,
 * each a NUL-terminated UTF-8 string of the caller's. */
typedef struct asima_pair {
    const char *first;
    const char *second;
} asima_pair;

/* --- The library ------------------------------------------------------------ */

/* The library's version: the crate version, then `+` and the build id, the
 * first twelve characters of the git commit the library was built from and
 * `.dirty` when its inputs differed from that commit (`unknown` where git
 * could not say). A static string; never freed. */
const char *asima_version(void);
/* The build in words: the full commit, whether the inputs matched it, the
 * cargo profile and the deployment target. A static string; never freed. */
const char *asima_build(void);

/* --- Models ----------------------------------------------------------------- */

/* Loads the model of the directory `dir` (config.json, tokenizer.json, the
 * sentence-transformers files of an embedder, and the weight files, as the
 * publisher ships them) on the default GPU. `options` may be NULL. On
 * success `*out` is the model the caller owns. */
int32_t asima_model_load(const char *dir, const asima_load_options *options, asima_model **out, asima_error **error);
/* Releases a model and every GPU resource it holds. NULL does nothing. */
void asima_model_release(asima_model *model);
/* Which call the model answers: one of `ASIMA_KIND_*`; 0 for NULL. */
int32_t asima_model_kind(const asima_model *model);
/* The width of an uncut embedding, which is the model's hidden size. */
size_t asima_model_dimension(const asima_model *model);
/* The token limit a text is held to unless the caller sets one: the
 * publisher's `max_seq_length`, at most the model's position table. */
size_t asima_model_token_limit(const asima_model *model);
/* The seconds the load took, files to bound path. */
double asima_model_load_seconds(const asima_model *model);

/* --- Embedding -------------------------------------------------------------- */

/* Embeds `count` texts, one vector each, in the caller's order. `texts`
 * points to `count` NUL-terminated UTF-8 strings; `count` may be 0.
 * `options` may be NULL. On success `*out` is the result the caller owns. */
int32_t asima_embed(asima_model *model, const char *const *texts, size_t count, const asima_embed_options *options, asima_result **out, asima_error **error);

/* --- Labels ----------------------------------------------------------------- */

/* Labels every token of `count` texts, in the caller's order: per text the
 * token ids the labels stand for, one label per id and one probability per
 * id, the one the label was decided from (the softmax of the chosen label
 * for a head with several labels; the sigmoid of the one score for a head
 * with one, labelled 1 above the threshold). `texts` as for `asima_embed`;
 * `options` may be NULL. On success `*out` is the result the caller owns. */
int32_t asima_label_tokens(asima_model *model, const char *const *texts, size_t count, const asima_label_options *options, asima_result **out, asima_error **error);
/* Labels `count` pairs, in the caller's order: per pair the label, the
 * argmax of the class probabilities, and the probabilities themselves, the
 * softmax over the head's scores, one per label name. `pairs` points to
 * `count` pairs; `count` may be 0. `options` may be NULL; only its
 * `token_limit` and `refuse_over_limit` are read, and a pair over the limit
 * is shortened with the flag, the longer text giving first, or refused. On
 * success `*out` is the result the caller owns. */
int32_t asima_label_pairs(asima_model *model, const asima_pair *pairs, size_t count, const asima_label_options *options, asima_result **out, asima_error **error);

/* --- Results ---------------------------------------------------------------- */

/* The number of entries: the texts, or the pairs, of the call. */
size_t asima_result_count(const asima_result *result);
/* The length of every vector of an embedding result: the model's width, or
 * the caller's cut. 0 for a label result. */
size_t asima_result_dimension(const asima_result *result);
/* The number of label names of a label result, one per label the call can
 * decide: the classes a pair's probabilities run over, the head's labels
 * of a text, or 2 for a token head with one score (0: below the
 * threshold, 1: above). 0 for an embedding result. */
size_t asima_result_label_count(const asima_result *result);
/* The name of label `label` as `config.json` gives it; for a token head
 * with one score, label 1 carries the head's one name and label 0 the
 * empty string, because the model's files name the scored class alone.
 * Owned by the result and valid until it is released. NULL for an
 * embedding result or a label out of range. */
const char *asima_result_label_name(const asima_result *result, size_t label);
/* The vector of text `index`: `asima_result_dimension` floats, owned by the
 * result and valid until it is released. NULL for a label result or an
 * index out of range. */
const float *asima_result_vector(const asima_result *result, size_t index);
/* The token ids of text `index` of a token-label result:
 * `asima_result_tokens(result, index)` values, owned by the result and valid
 * until it is released. NULL for another result or an index out of range. */
const uint32_t *asima_result_ids(const asima_result *result, size_t index);
/* The labels of entry `index`, each an index into the label names: one per
 * id of a text (`asima_result_tokens` values), the one label of a pair.
 * Owned by the result and valid until it is released. NULL for an
 * embedding result or an index out of range. */
const uint32_t *asima_result_labels(const asima_result *result, size_t index);
/* The probabilities of entry `index`: one per id of a text, or
 * `asima_result_label_count` class probabilities of a pair. Owned by the
 * result and valid until it is released. NULL for an embedding result or
 * an index out of range. */
const float *asima_result_scores(const asima_result *result, size_t index);
/* 1 when entry `index` was shortened to the token limit, else 0 (always 0
 * for a call with `refuse_over_limit`, which fails instead). */
int32_t asima_result_shortened(const asima_result *result, size_t index);
/* The tokens of entry `index`: the tokens a text was embedded from, special
 * tokens included; the ids a labelled text carries; the tokens a pair was
 * encoded to. */
size_t asima_result_tokens(const asima_result *result, size_t index);
/* Releases a result. NULL does nothing. */
void asima_result_release(asima_result *result);

/* --- Errors ----------------------------------------------------------------- */

/* The code, one of `ASIMA_ERROR_*`; 0 for NULL. */
int32_t asima_error_code(const asima_error *error);
/* The reason in words, with the file it concerns in front where one is
 * known; owned by the error and valid until it is freed. "" for NULL. */
const char *asima_error_message(const asima_error *error);
/* Frees an error. NULL does nothing. */
void asima_error_free(asima_error *error);

#ifdef __cplusplus
}
#endif

#endif /* ASIMA_H */
