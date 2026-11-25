/*
 * asirl: an inference runtime for Apple Silicon Macs. The C interface.
 *
 * This header is the published interface of the static library
 * target/release/libasirl.a (`make build`). It declares the encoder
 * interface of plan steps 31, 37 and 42: loading a model, its kind,
 * embedding texts, labelling tokens, labelling pairs, one result handle for
 * the three, releasing, and the error object; and the generation interface
 * of step 53: generating text from a prompt or a chat conversation, whole
 * or piece by piece, with the token count and the stop cause, and the
 * scoring call. docs/interface.md describes the
 * interface; runtime/src/capi/ implements it; runtime/tests/capi_layout.rs
 * holds this header and the Rust declarations together, so a prototype
 * here stands on one line, ending in `);`, and a constant on one line as
 * `#define ASIRL_<NAME> <integer>`.
 *
 * Linking. The library is own code over Apple's system libraries and the
 * archives of the two foreign projects runtime/foreign-libraries.json
 * lists. Beside the archive, the link line names `-lobjc -framework
 * Foundation -framework Metal`, the mlx-c archives `-lmlxc -lmlx -ljaccl
 * -lgguflib` from the build directory the list names (`make mlxc`), the
 * llama.cpp archives `-lllama -lggml -lggml-base -lggml-cpu -lggml-blas
 * -lggml-metal` from the build directory the list names for it (`make
 * llamacpp`), and `-framework Accelerate -lc++`, which those archives need
 * (and the C library, which every link has). `make audit-own-code` holds
 * it to that.
 * The library and the archives are built for macOS 27.0, the minimum
 * system. A model that runs over MLX needs MLX's shader library
 * `mlx.metallib` at run time: beside the caller's executable, or where the
 * load option `shader_library` names it. A model that runs over llama.cpp
 * needs a cache directory, the load option `cache_dir`, where the load
 * builds the GGUF file it runs on once and finds it every later time.
 * `asirl_model_backend` and `asirl_model_weights` say which backend and
 * weights a load took and why.
 *
 * Types. Every type is ABI stable: the opaque handles, the option structs
 * and the pair struct of fixed-width integers, `float` and pointers,
 * `size_t`, `int32_t`, `uint32_t`, `uint64_t`, `double`, `float`,
 * `const char *`, `const float *` and `const uint32_t *`. No Rust type
 * crosses.
 *
 * What a model answers follows its head, read from `config.json`, and
 * `asirl_model_kind` says which: an embedder (a `...Model` class with its
 * sentence-transformers files, `ASIRL_KIND_EMBED`) answers `asirl_embed`,
 * a token classifier (`...ForTokenClassification`,
 * `ASIRL_KIND_LABEL_TOKENS`) `asirl_label_tokens`, a sequence classifier
 * (`...ForSequenceClassification`, `ASIRL_KIND_LABEL_PAIRS`)
 * `asirl_label_pairs`, a generative model (`qwen3_5`, `mistral3`,
 * `ASIRL_KIND_GENERATE`) `asirl_generate`, `asirl_generate_start` and
 * `asirl_score`. A call on a model of another kind fails with
 * `ASIRL_ERROR_ARGUMENT` naming the call the model takes. The three calls
 * hand out one result type, `asirl_result`, whose accessors answer for the
 * kind that made it and give 0 or NULL for the others (the table in
 * runtime/src/capi/result.rs).
 *
 * Texts over the token limit. Every call holds a text, or a pair, to a
 * token limit, special tokens included: the model's own
 * (`asirl_model_token_limit`) or the caller's `token_limit`. By default a
 * longer text is shortened to the limit and its entry says so
 * (`asirl_result_shortened`); with `refuse_over_limit` set in the options
 * the call fails instead with `ASIRL_ERROR_ARGUMENT` naming the first entry
 * over the limit and its token count, and nothing is computed. A token-label
 * call with a `stride` runs a longer text in windows and shortens nothing.
 *
 * Queries and documents. A model whose embeddings differ by role publishes
 * a query instruction, and some a passage prefix (in the model set, as
 * bench/models.toml records them: multilingual-e5-base `query: ` and
 * `passage: `, snowflake-arctic-embed-m-v2.0 `query: `,
 * Qwen3-Embedding-0.6B its instruction ending on `Query:`); the caller
 * marks a text as a query by passing that instruction as `prefix` of
 * `asirl_embed_options`, and as a document by passing the passage prefix or
 * none. The runtime puts the prefix in front of the text as the publisher's
 * code does, with no separator of its own, and adds no prefix on its own,
 * because the model files carry the instruction for some models only; a
 * batch of both roles is two calls.
 *
 * Status and errors. Every call that can fail returns `int32_t`: `ASIRL_OK`
 * (0), or the error's code, the same integer `asirl_error_code` gives, one
 * of the `ASIRL_ERROR_*` constants below (the numbers of `Code` in
 * runtime/src/error.rs, fixed and never reordered). When the call's `error`
 * argument is not NULL, `*error` receives an error object on failure, which
 * the caller owns and frees with `asirl_error_free`; on success `*error` is
 * set to NULL. With `error` NULL the reason is dropped and the code is all
 * the caller learns. A panic inside the runtime never crosses the boundary:
 * it is caught and reported as `ASIRL_ERROR_INTERNAL` with its message.
 *
 * Ownership. Whatever a call hands out through an `out` argument, the
 * caller owns and releases with the matching release function
 * (`asirl_model_release`, `asirl_result_release`,
 * `asirl_generation_release`, `asirl_error_free`).
 * Whatever a call hands out as a plain pointer (`asirl_error_message`,
 * `asirl_result_vector`, `asirl_result_ids`, `asirl_result_labels`,
 * `asirl_result_scores`, `asirl_result_label_name`, `asirl_version`,
 * `asirl_build`, `asirl_model_weights`) belongs to the object it was read
 * from, or to the library, and stays valid until that object is released;
 * the caller never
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
 * `asirl_model_release` must not run while another call on the model is
 * in flight, nor while a generation started on it is unreleased.
 *
 * Generation. A generative model takes a prompt (`asirl_prompt`): a text,
 * tokenised as the model's tokenizer prescribes, or a chat conversation,
 * rendered into the prompt by the runtime's own interpreter of the model's
 * published chat_template.jinja with the assistant's turn opened, the
 * special tokens of tokenizer_config.json and the caller's template
 * variables (a JSON value each, such as `enable_thinking` = `false`). The
 * loop, the sampling and the stop handling are the runtime's own for every
 * backend; no backend's tokenizer, template or sampler is called.
 * `asirl_generate` runs to the end and the handle then holds the text;
 * `asirl_generate_start` returns at once after the prompt pass and
 * `asirl_generate_next` pulls one piece per generated token, until it
 * returns `ASIRL_DONE`. A piece may be empty: the bytes of a character not
 * yet complete, or text that may begin a stop sequence, are held back and
 * come with a later piece. Generation ends on an end token (unless
 * `ignore_end_token` is set), on a stop sequence, whose text and what
 * follows are not output, or on `max_tokens`; `asirl_generation_token_count`
 * and `asirl_generation_stop_cause` say how many tokens were generated and
 * why it ended, during a stream and after it. One generation runs on a
 * model at a time: a second start, a second `asirl_generate` or an
 * `asirl_score` on the same model, from any thread, waits until the first
 * generation has ended or is released. A generation must therefore not be
 * started on a model while the same thread holds another unended stream on
 * it.
 */

#ifndef ASIRL_H
#define ASIRL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* --- Status codes, the numbers of runtime/src/error.rs -------------------- */

#define ASIRL_OK 0
#define ASIRL_ERROR_IO 1
#define ASIRL_ERROR_FORMAT 2
#define ASIRL_ERROR_MISSING 3
#define ASIRL_ERROR_UNSUPPORTED 4
#define ASIRL_ERROR_MEMORY 5
#define ASIRL_ERROR_GPU 6
#define ASIRL_ERROR_ARGUMENT 7
#define ASIRL_ERROR_INTERNAL 8

/* --- Kinds of model, what `asirl_model_kind` answers ------------------------ */

/* An embedder: answers `asirl_embed`. */
#define ASIRL_KIND_EMBED 1
/* A token classifier: answers `asirl_label_tokens`. */
#define ASIRL_KIND_LABEL_TOKENS 2
/* A sequence classifier: answers `asirl_label_pairs`. */
#define ASIRL_KIND_LABEL_PAIRS 3
/* A generative model: answers `asirl_generate`, `asirl_generate_start` and
 * `asirl_score`. */
#define ASIRL_KIND_GENERATE 4

/* --- The end of a stream, what `asirl_generate_next` returns at the end ---- */

/* No piece is left: neither `ASIRL_OK` nor an error. */
#define ASIRL_DONE -1

/* --- Stop causes, what `asirl_generation_stop_cause` answers --------------- */

/* The generation runs, or the handle is NULL. */
#define ASIRL_STOP_NONE 0
/* An end token of the model was generated (counted, not output). */
#define ASIRL_STOP_END_TOKEN 1
/* A stop sequence was found; the text ends before it. */
#define ASIRL_STOP_SEQUENCE 2
/* `max_tokens` tokens were generated. */
#define ASIRL_STOP_LIMIT 3

/* --- Backends, what the load option `backend` takes ----------------------- */

/* The load is routed: the runtime chooses the backend. */
#define ASIRL_BACKEND_ROUTED 0
/* The own Metal path. */
#define ASIRL_BACKEND_OWN 1
/* MLX through mlx-c. */
#define ASIRL_BACKEND_MLX 2
/* llama.cpp as a linked library. */
#define ASIRL_BACKEND_LLAMACPP 3

/* --- Chip classes, what `asirl_device_chip_class` and
 * `asirl_model_chip_class` answer ------------------------------------------- */

/* A GPU of the Apple8 family: the M2 generation, asirl's floor. */
#define ASIRL_CHIP_CLASS_M2 1
/* A GPU of the Apple9 family or later: the M3 generation and after. */
#define ASIRL_CHIP_CLASS_M3 2

/* --- Routes, why the backend `asirl_model_backend` answers was taken -------- */

/* No route chose it: the model is NULL. Every load is routed, so a loaded
 * model answers one of the four below. */
#define ASIRL_ROUTE_NONE 0
/* The model is one of the set: its routing entry for the device's chip
 * class, recognised by the SHA-256 of its config.json. */
#define ASIRL_ROUTE_MEMBER 1
/* The model is outside the set: the first backend of its family's
 * preference order that has model code for it. */
#define ASIRL_ROUTE_FAMILY 2
/* The caller named the backend in the load option `backend`. */
#define ASIRL_ROUTE_OVERRIDE 3
/* The path names a GGUF file a caller brings (it ends in `.gguf`), which
 * llama.cpp alone reads. */
#define ASIRL_ROUTE_FILE 4

/* --- Cache states, what `asirl_model_cache_state` answers ------------------ */

/* The load needed no cached file. */
#define ASIRL_CACHE_UNUSED 0
/* The load found the cached file and accepted it. */
#define ASIRL_CACHE_HIT 1
/* The load built the cached file. */
#define ASIRL_CACHE_BUILT 2

/* --- Opaque handles --------------------------------------------------------- */

/* A loaded model; `asirl_model_load` makes one, `asirl_model_release` ends it. */
typedef struct asirl_model asirl_model;
/* The result of one encoder call: the embeddings of `asirl_embed`, the
 * token labels of `asirl_label_tokens` or the pair labels of
 * `asirl_label_pairs`; `asirl_result_release` ends it. */
typedef struct asirl_result asirl_result;
/* What went wrong; a failing call makes one, `asirl_error_free` ends it. */
typedef struct asirl_error asirl_error;
/* A generation, running or ended; `asirl_generate_start` or
 * `asirl_generate` makes one, `asirl_generation_release` ends it. */
typedef struct asirl_generation asirl_generation;

/* --- Options ---------------------------------------------------------------- */

/* What a caller may set when loading. Zero means "not set". */
typedef struct asirl_load_options {
    /* The memory the model may take, in bytes, below what the machine
     * provides; the memory check before any GPU buffer exists is held to it.
     * 0: the machine's own figure. */
    uint64_t memory_limit;
    /* The backend the model runs over, one of `ASIRL_BACKEND_*`, in place of
     * the routed choice. A backend without model code for the model's
     * architecture is refused with `ASIRL_ERROR_UNSUPPORTED` naming both;
     * another number is `ASIRL_ERROR_ARGUMENT`. 0: routed. */
    int32_t backend;
    /* The path of MLX's shader library `mlx.metallib`, read by a load over
     * MLX. A missing file is `ASIRL_ERROR_MISSING` naming the path and this
     * option, before any GPU operation. MLX takes the location once per
     * process: a later load naming another file is `ASIRL_ERROR_ARGUMENT`
     * naming both. NULL: `mlx.metallib` beside the caller's executable. */
    const char *shader_library;
    /* The cache directory, the one directory for every file the runtime
     * derives from a model's published weights (the GGUF file of a load
     * over llama.cpp). Each file is written once, keyed by the hash of its
     * source, and found by every later load; a build interrupted leaves
     * nothing a load accepts. A directory that is missing or no directory
     * is `ASIRL_ERROR_ARGUMENT`, one that cannot be written on a miss or
     * whose disk lacks the space is `ASIRL_ERROR_IO`, each naming the
     * directory and the reason; a build that does not fit the memory check
     * is `ASIRL_ERROR_MEMORY` before any byte is written. NULL: none, which
     * a load whose backend needs a cached file refuses with
     * `ASIRL_ERROR_ARGUMENT`. */
    const char *cache_dir;
    /* The weights the model runs, in place of the routed ones, where the
     * backend offers them: `f16` on every encoder backend. A name the
     * backend does not offer is `ASIRL_ERROR_ARGUMENT` naming what it
     * offers. NULL: the routed weights. */
    const char *weights;
    /* The kernel variants of the own path, in place of the routing entry's
     * `apple9_kernels`: "m2" takes the M2 defaults for every kernel,
     * "apple9:<kernel>,<kernel>" the Apple9 macro set for the kernels named
     * and the M2 defaults for the rest. A kernel without an Apple9 set
     * (`mlp`), or any Apple9 set on a device below GPU family Apple9, is
     * `ASIRL_ERROR_UNSUPPORTED` naming the kernel and the device's family;
     * another text, an unknown kernel, or the option on a load over MLX or
     * llama.cpp is `ASIRL_ERROR_ARGUMENT`. NULL: the routing entry's, the
     * M2 defaults everywhere on the M2 class and for a model outside the
     * routing table. */
    const char *kernel_variants;
} asirl_load_options;

/* What a caller may set for an embedding call. NULL or zero means "not set". */
typedef struct asirl_embed_options {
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
     * 0: the model's own limit (`asirl_model_token_limit`). More than the
     * model's position table holds is an argument error. */
    size_t token_limit;
    /* 1: a text over the token limit fails the call with
     * `ASIRL_ERROR_ARGUMENT` naming it. 0: it is shortened to the limit and
     * `asirl_result_shortened` says so. */
    int32_t refuse_over_limit;
} asirl_embed_options;

/* What a caller may set for a label call. Zero means "not set". A pair call
 * reads `token_limit` and `refuse_over_limit` alone. The window settings
 * are the caller's policy over a long text, as wtpsplit's `extract` and
 * ax-k2-1's token-label packages set them in their own code and not in the
 * model's files; runtime/src/pipeline/label_tokens.rs states the windows
 * exactly. */
typedef struct asirl_label_options {
    /* The longest sequence the model sees, special tokens included: the
     * window of a token-label call, the limit of a pair. 0: the model's own
     * limit (`asirl_model_token_limit`). */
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
     * `ASIRL_ERROR_ARGUMENT` naming it. 0: it is shortened to the limit and
     * `asirl_result_shortened` says so. */
    int32_t refuse_over_limit;
} asirl_label_options;

/* A pair of texts for `asirl_label_pairs`: the premise and the hypothesis,
 * each a NUL-terminated UTF-8 string of the caller's. */
typedef struct asirl_pair {
    const char *first;
    const char *second;
} asirl_pair;

/* One message of a chat conversation; each string NUL-terminated UTF-8. */
typedef struct asirl_message {
    /* `system`, `user` or `assistant`. */
    const char *role;
    /* The message's text. */
    const char *content;
    /* An assistant turn's reasoning, which a template may render apart from
     * the content. NULL: none. */
    const char *reasoning_content;
} asirl_message;

/* A template variable of a chat conversation: its name and its value as
 * JSON text, such as `false`, `"de"` or `[1, 2]`. */
typedef struct asirl_template_variable {
    const char *name;
    const char *value_json;
} asirl_template_variable;

/* What a generation starts from: a text, or a conversation. With `text`
 * not NULL the prompt is that text and the other fields are 0; with `text`
 * NULL it is the `message_count` messages, rendered with the
 * `variable_count` variables (`variables` may be NULL for none). */
typedef struct asirl_prompt {
    const char *text;
    const asirl_message *messages;
    size_t message_count;
    const asirl_template_variable *variables;
    size_t variable_count;
} asirl_prompt;

/* What a caller may set for a generation. Zero means "not set". The
 * controls act in this order: repetition penalty, temperature, top-k,
 * top-p (runtime/src/pipeline/sampler.rs). */
typedef struct asirl_generate_options {
    /* 0: greedy decoding, the most likely token, the lowest id on a tie;
     * the same request gives the same text on every run. Above 0: a token is
     * drawn from the softmax of the scores divided by it. Negative is an
     * argument error. */
    float temperature;
    /* Only the `top_k` most likely tokens can be drawn. 0: every token. */
    uint32_t top_k;
    /* Only the smallest set of the most likely tokens whose probabilities
     * sum to at least `top_p` can be drawn, (0, 1]. 0: every token. */
    float top_p;
    /* A token already in the prompt or generated has its score divided by
     * this where positive and multiplied where not: above 1 repeats less,
     * below 1 more. 0: no penalty. */
    float repetition_penalty;
    /* The seed of the draw at a temperature above 0; the same seed draws
     * the same tokens. */
    uint64_t seed;
    /* The most tokens to generate. 0: what the model's context leaves after
     * the prompt. A prompt and `max_tokens` beyond the context is an
     * argument error before anything runs. */
    size_t max_tokens;
    /* `stop_count` stop sequences, NUL-terminated UTF-8, none empty: the
     * generation ends where the text holds one, and the text ends before
     * it. NULL with a count of 0: none. */
    const char *const *stop;
    size_t stop_count;
    /* 1: an end token does not end the generation; it is generated like any
     * other token and the generation ends on a stop sequence or on
     * `max_tokens`. 0: an end token ends it. */
    int32_t ignore_end_token;
} asirl_generate_options;

/* One piece of a stream: its UTF-8 bytes, NUL-terminated, `length` bytes
 * before the NUL, owned by the generation and valid until the next call on
 * it. */
typedef struct asirl_piece {
    const char *text;
    size_t length;
} asirl_piece;

/* --- The library ------------------------------------------------------------ */

/* The library's version: the crate version, then `+` and the build id, the
 * first twelve characters of the git commit the library was built from and
 * `.dirty` when its inputs differed from that commit (`unknown` where git
 * could not say). A static string; never freed. */
const char *asirl_version(void);
/* The build in words: the full commit, whether the inputs matched it, the
 * cargo profile, the deployment target and the CPU target. A static
 * string; never freed. */
const char *asirl_build(void);

/* --- The device ------------------------------------------------------------- */

/* The chip class of this machine, picked by the highest Apple GPU family of
 * its default GPU: `ASIRL_CHIP_CLASS_M2` for Apple8, `ASIRL_CHIP_CLASS_M3`
 * for Apple9 and later. A GPU below Apple8 is below asirl's floor, the M2:
 * the call returns 0 and hands out an error of `ASIRL_ERROR_UNSUPPORTED`
 * naming the chip and the floor; without a GPU it returns 0 with
 * `ASIRL_ERROR_GPU`. The answer is determined once per process, by this
 * call or the first load, and every load refuses a GPU below the floor
 * with the same error before it reads a file. */
int32_t asirl_device_chip_class(asirl_error **error);

/* --- Models ----------------------------------------------------------------- */

/* Loads the model of the directory `dir` (config.json, tokenizer.json, the
 * sentence-transformers files of an embedder, and the weight files, as the
 * publisher ships them) on the default GPU. A `dir` ending in `.gguf` names
 * a GGUF file a caller brings instead, loaded over llama.cpp as it is, with
 * the model's tokenizer.json and, for a generative file, its
 * chat_template.jinja in the same directory (docs/interface.md). `options`
 * may be NULL. On success `*out` is the model the caller owns. */
int32_t asirl_model_load(const char *dir, const asirl_load_options *options, asirl_model **out, asirl_error **error);
/* Releases a model and every GPU resource it holds. NULL does nothing. */
void asirl_model_release(asirl_model *model);
/* Which call the model answers: one of `ASIRL_KIND_*`; 0 for NULL. */
int32_t asirl_model_kind(const asirl_model *model);
/* The width of an uncut embedding, which is the model's hidden size. */
size_t asirl_model_dimension(const asirl_model *model);
/* The token limit a text is held to unless the caller sets one: the
 * publisher's `max_seq_length`, at most the model's position table. */
size_t asirl_model_token_limit(const asirl_model *model);
/* The seconds the load took, files to bound path. */
double asirl_model_load_seconds(const asirl_model *model);
/* The chip class the load ran under, one of `ASIRL_CHIP_CLASS_*`; 0 for
 * NULL. */
int32_t asirl_model_chip_class(const asirl_model *model);
/* The backend the load took, one of `ASIRL_BACKEND_OWN`,
 * `ASIRL_BACKEND_MLX` and `ASIRL_BACKEND_LLAMACPP`, with why it was taken,
 * one of `ASIRL_ROUTE_*`, written to `reason` where it is not NULL; 0 and
 * `ASIRL_ROUTE_NONE` for NULL. */
int32_t asirl_model_backend(const asirl_model *model, int32_t *reason);
/* The weights the model runs: `f16` on every encoder backend; "" for NULL.
 * The string belongs to the model. */
const char *asirl_model_weights(const asirl_model *model);
/* The kernel variants the model's forward dispatches,
 * "<kernel>=<m2|apple9>,..." sorted by kernel over every kernel with
 * tunables it dispatches (attention, embed, gate, linear, norm, pool), as in
 * "attention=m2,embed=m2,linear=apple9,norm=m2,pool=m2"; "" on the MLX and
 * llama.cpp paths and for NULL. The string belongs to the model. */
const char *asirl_model_kernel_variants(const asirl_model *model);
/* The limits the model's backend applied at load. On the MLX path: returns
 * 1 and writes MLX's memory limit (the budget's available amount) and its
 * cache limit in bytes to the pointers that are not NULL; MLX holds both
 * per process, so a later load over the MLX path sets them anew. On a path
 * that sets no limits, and for NULL, returns 0 and writes nothing. */
int32_t asirl_model_backend_limits(const asirl_model *model, uint64_t *memory_limit, uint64_t *cache_limit);
/* How the load used the cache directory, one of `ASIRL_CACHE_*`:
 * `ASIRL_CACHE_HIT` or `ASIRL_CACHE_BUILT` on a backend that runs from a
 * cached file, `ASIRL_CACHE_UNUSED` on the others and for NULL. */
int32_t asirl_model_cache_state(const asirl_model *model);
/* The seconds the load spent building the cached file, part of
 * `asirl_model_load_seconds`; 0 where it built nothing and for NULL. */
double asirl_model_cache_build_seconds(const asirl_model *model);

/* --- Embedding -------------------------------------------------------------- */

/* Embeds `count` texts, one vector each, in the caller's order. `texts`
 * points to `count` NUL-terminated UTF-8 strings; `count` may be 0.
 * `options` may be NULL. On success `*out` is the result the caller owns. */
int32_t asirl_embed(asirl_model *model, const char *const *texts, size_t count, const asirl_embed_options *options, asirl_result **out, asirl_error **error);

/* --- Labels ----------------------------------------------------------------- */

/* Labels every token of `count` texts, in the caller's order: per text the
 * token ids the labels stand for, one label per id and one probability per
 * id, the one the label was decided from (the softmax of the chosen label
 * for a head with several labels; the sigmoid of the one score for a head
 * with one, labelled 1 above the threshold). `texts` as for `asirl_embed`;
 * `options` may be NULL. On success `*out` is the result the caller owns. */
int32_t asirl_label_tokens(asirl_model *model, const char *const *texts, size_t count, const asirl_label_options *options, asirl_result **out, asirl_error **error);
/* Labels `count` pairs, in the caller's order: per pair the label, the
 * argmax of the class probabilities, and the probabilities themselves, the
 * softmax over the head's scores, one per label name. `pairs` points to
 * `count` pairs; `count` may be 0. `options` may be NULL; only its
 * `token_limit` and `refuse_over_limit` are read, and a pair over the limit
 * is shortened with the flag, the longer text giving first, or refused. On
 * success `*out` is the result the caller owns. */
int32_t asirl_label_pairs(asirl_model *model, const asirl_pair *pairs, size_t count, const asirl_label_options *options, asirl_result **out, asirl_error **error);

/* --- Results ---------------------------------------------------------------- */

/* The number of entries: the texts, or the pairs, of the call. */
size_t asirl_result_count(const asirl_result *result);
/* The length of every vector of an embedding result: the model's width, or
 * the caller's cut. 0 for a label result. */
size_t asirl_result_dimension(const asirl_result *result);
/* The number of label names of a label result, one per label the call can
 * decide: the classes a pair's probabilities run over, the head's labels
 * of a text, or 2 for a token head with one score (0: below the
 * threshold, 1: above). 0 for an embedding result. */
size_t asirl_result_label_count(const asirl_result *result);
/* The name of label `label` as `config.json` gives it; for a token head
 * with one score, label 1 carries the head's one name and label 0 the
 * empty string, because the model's files name the scored class alone.
 * Owned by the result and valid until it is released. NULL for an
 * embedding result or a label out of range. */
const char *asirl_result_label_name(const asirl_result *result, size_t label);
/* The vector of text `index`: `asirl_result_dimension` floats, owned by the
 * result and valid until it is released. NULL for a label result or an
 * index out of range. */
const float *asirl_result_vector(const asirl_result *result, size_t index);
/* The token ids of text `index` of a token-label result:
 * `asirl_result_tokens(result, index)` values, owned by the result and valid
 * until it is released. NULL for another result or an index out of range. */
const uint32_t *asirl_result_ids(const asirl_result *result, size_t index);
/* The labels of entry `index`, each an index into the label names: one per
 * id of a text (`asirl_result_tokens` values), the one label of a pair.
 * Owned by the result and valid until it is released. NULL for an
 * embedding result or an index out of range. */
const uint32_t *asirl_result_labels(const asirl_result *result, size_t index);
/* The probabilities of entry `index`: one per id of a text, or
 * `asirl_result_label_count` class probabilities of a pair. Owned by the
 * result and valid until it is released. NULL for an embedding result or
 * an index out of range. */
const float *asirl_result_scores(const asirl_result *result, size_t index);
/* 1 when entry `index` was shortened to the token limit, else 0 (always 0
 * for a call with `refuse_over_limit`, which fails instead). */
int32_t asirl_result_shortened(const asirl_result *result, size_t index);
/* The tokens of entry `index`: the tokens a text was embedded from, special
 * tokens included; the ids a labelled text carries; the tokens a pair was
 * encoded to. */
size_t asirl_result_tokens(const asirl_result *result, size_t index);
/* Releases a result. NULL does nothing. */
void asirl_result_release(asirl_result *result);

/* --- Generation ------------------------------------------------------------ */

/* Generates from `prompt` to the end: on success `*out` holds the whole
 * text (`asirl_generation_text`), the token count and the stop cause, and
 * the caller owns it. `options` may be NULL. */
int32_t asirl_generate(asirl_model *model, const asirl_prompt *prompt, const asirl_generate_options *options, asirl_generation **out, asirl_error **error);
/* Starts a stream: renders and tokenises the prompt, runs the prompt pass
 * and returns; on success `*out` is the generation the caller owns, pulled
 * with `asirl_generate_next`. `options` may be NULL. */
int32_t asirl_generate_start(asirl_model *model, const asirl_prompt *prompt, const asirl_generate_options *options, asirl_generation **out, asirl_error **error);
/* Generates the next token and writes its piece to `*piece`: returns
 * `ASIRL_OK` with a piece (which may be empty), `ASIRL_DONE` once the
 * generation has ended and every piece was returned, or an error's code,
 * which ends the generation. */
int32_t asirl_generate_next(asirl_generation *generation, asirl_piece *piece, asirl_error **error);
/* The text generated so far, NUL-terminated, its byte count written to
 * `length` where it is not NULL: the whole text once the generation has
 * ended. Owned by the generation and valid until the next call on it; ""
 * for NULL. */
const char *asirl_generation_text(const asirl_generation *generation, size_t *length);
/* The tokens of the prompt; 0 for NULL. */
size_t asirl_generation_prompt_tokens(const asirl_generation *generation);
/* The tokens generated so far, an end token included; 0 for NULL. */
size_t asirl_generation_token_count(const asirl_generation *generation);
/* Why the generation ended, one of `ASIRL_STOP_*`; `ASIRL_STOP_NONE` while
 * it runs and for NULL. */
int32_t asirl_generation_stop_cause(const asirl_generation *generation);
/* Releases a generation; one that had not ended frees the model for the
 * next. NULL does nothing. */
void asirl_generation_release(asirl_generation *generation);

/* --- Scoring ---------------------------------------------------------------- */

/* For `count` token ids, writes to `most_likely_next` the most likely next
 * token after each position (the lowest id on an exact tie), from one prompt
 * pass with nothing sampled: the measurement of the closeness of generated
 * text, which the harness reads through the Go package. Waits for a
 * generation on the model as a start does. */
int32_t asirl_score(asirl_model *model, const uint32_t *ids, size_t count, uint32_t *most_likely_next, asirl_error **error);

/* --- Errors ----------------------------------------------------------------- */

/* The code, one of `ASIRL_ERROR_*`; 0 for NULL. */
int32_t asirl_error_code(const asirl_error *error);
/* The reason in words, with the file it concerns in front where one is
 * known; owned by the error and valid until it is freed. "" for NULL. */
const char *asirl_error_message(const asirl_error *error);
/* Frees an error. NULL does nothing. */
void asirl_error_free(asirl_error *error);

#ifdef __cplusplus
}
#endif

#endif /* ASIRL_H */
