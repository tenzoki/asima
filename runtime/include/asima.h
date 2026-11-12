/*
 * asima: an inference runtime for Apple Silicon Macs. The C interface.
 *
 * This header is the published interface of the static library
 * target/release/libasima.a (`make build`). It declares the first cut of
 * plan step 31: loading a model, embedding texts, releasing, and the error
 * object. The label calls (step 37), the generation calls (step 53) and the
 * scoring call follow in later steps. docs/interface.md describes the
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
 * Types. Every type is ABI stable: the opaque handles, two option structs of
 * fixed-width integers and pointers, `size_t`, `int32_t`, `uint64_t`,
 * `double`, `const char *` and `const float *`. No Rust type crosses.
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
 * `asima_result_vector`, `asima_version`, `asima_build`) belongs to the
 * object it was read from, or to the library, and stays valid until that
 * object is released; the caller never frees it. Every release function
 * accepts NULL and does nothing with it. Input strings belong to the caller
 * and are read during the call only. Strings are UTF-8 and NUL-terminated,
 * in both directions.
 *
 * Threads. A loaded model may be used from several threads at once:
 * tokenisation runs outside any lock, and the GPU passes of one model run
 * one after another behind the model's own lock (one workspace per model).
 * A result and an error object belong to the thread that holds them, as
 * any heap object does. `asima_model_release` must not run while another
 * call on the model is in flight.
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

/* --- Opaque handles --------------------------------------------------------- */

/* A loaded model; `asima_model_load` makes one, `asima_model_release` ends it. */
typedef struct asima_model asima_model;
/* The embeddings of one call; `asima_embed` makes one, `asima_result_release` ends it. */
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
     * of a model that has one. The caller applies the prefix its role
     * prescribes; the runtime adds none of its own. NULL or "": none. */
    const char *prefix;
    /* Keep the first `dimensions` values of every vector, scaled to unit
     * length again (the published cut of a model that allows one). 0: the
     * whole vector. More than the model's width is an argument error. */
    size_t dimensions;
    /* Shorten every text to this many tokens, special tokens included.
     * 0: the model's own limit (`asima_model_token_limit`). More than the
     * model's position table holds is an argument error. */
    size_t token_limit;
} asima_embed_options;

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
 * sentence-transformers files and the safetensors files, as the publisher
 * ships them) on the default GPU. `options` may be NULL. On success
 * `*out` is the model the caller owns. */
int32_t asima_model_load(const char *dir, const asima_load_options *options, asima_model **out, asima_error **error);
/* Releases a model and every GPU resource it holds. NULL does nothing. */
void asima_model_release(asima_model *model);
/* The width of an uncut embedding. */
size_t asima_model_dimension(const asima_model *model);
/* The token limit a text is shortened to unless the caller sets one. */
size_t asima_model_token_limit(const asima_model *model);
/* The seconds the load took, files to bound path. */
double asima_model_load_seconds(const asima_model *model);

/* --- Embedding -------------------------------------------------------------- */

/* Embeds `count` texts, one vector each, in the caller's order. `texts`
 * points to `count` NUL-terminated UTF-8 strings; `count` may be 0.
 * `options` may be NULL. On success `*out` is the result the caller owns. */
int32_t asima_embed(asima_model *model, const char *const *texts, size_t count, const asima_embed_options *options, asima_result **out, asima_error **error);
/* The number of embeddings, the number of texts of the call. */
size_t asima_result_count(const asima_result *result);
/* The length of every vector: the model's width, or the caller's cut. */
size_t asima_result_dimension(const asima_result *result);
/* The vector of text `index`: `asima_result_dimension` floats, owned by the
 * result and valid until it is released. NULL for an index out of range. */
const float *asima_result_vector(const asima_result *result, size_t index);
/* 1 when text `index` was shortened to the token limit, else 0. */
int32_t asima_result_shortened(const asima_result *result, size_t index);
/* The tokens text `index` was embedded from, special tokens included. */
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
