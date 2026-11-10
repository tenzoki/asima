// llamacpp-runner runs one model through llama.cpp's C interface
// (include/llama.h) for the measurement harness (plan steps 14 and 15), in
// process, with every layer on the GPU through Metal: an encoder model
// (--kind embed or label_pairs) or a generative model (--kind generate).
//
// The harness adapter bench/harness/adapters/llamacpp.py starts this program
// as its child, one process per model and configuration, with the model
// loaded once, and drives it over standard input and output with one JSON
// object per line, the wire shape of bench/ort-go:
//
//   {"op": "load"}                       -> {"ok": true, "seconds": s}
//   {"op": "info"}                       -> {"ok": true, "version": "0.9.0", "settings": {...}, "details": {...}}
//   {"op": "run", "requests": [...]}     -> {"ok": true, "seconds": s, "outcomes": [{"id": ...}, ...]}
//   {"op": "single", "requests": [...]}  -> {"ok": true, "seconds": [s, ...]}           (encoders)
//   {"op": "results", "requests": [...]} -> {"ok": true, "results": [...]}              (encoders)
//   {"op": "first_piece", "requests": [...]} -> {"ok": true, "seconds": [s, ...]}       (generate)
//   {"op": "render", "requests": [...]}  -> {"ok": true, "prompts": [{"id", "tokens", "ids", "text"}, ...]} (generate)
//   {"op": "scores", "sequences": [[id, ...], ...]} -> {"ok": true, "tokens": [[id, ...], ...]}  (generate)
//   {"op": "exit"}                       -> the process ends
//
// A request is {"id", "role", "texts"} for an embedder, {"id", "pairs":
// [[premise, hypothesis], ...]} for the classifier and {"id", "messages":
// [{"role", "content"}, ...], "template_vars": {...}, "max_tokens",
// "temperature"} for a generative model. "run" takes every request in turn
// and times the loop in this process from the first request to the last
// result. A failure reports {"ok": false, "error": "..."} for the whole
// operation.
//
// Encoders. Every text of the request is tokenised by the model's own
// tokenizer from the GGUF file (the special tokens as the file's
// add_bos_token and add_eos_token say; a text that exceeds --limit keeps its
// first limit-1 tokens and its last token, the closing special token, and is
// reported as shortened). The sequences are then packed into batches of at
// most --seqs sequences and --budget tokens: the layout "whole" takes them in
// request order with as many sequences per batch as fit, the layout "sorted"
// sorts them by length first. Each batch goes through llama_decode as one
// multi-sequence batch (sequence ids per token, positions from 0 per
// sequence), and the pooled result of each sequence is read back with
// llama_get_embeddings_seq: the embedding under the pooling type the model
// prescribes (mean, CLS or last token, --pooling), normalised here to unit
// length; or, for the classifier, the scores of the classification head
// that the pooling type RANK attaches to the graph (llama.h, line 184), the
// label as their argmax and the probabilities as their softmax. "single"
// times the first text or pair of each request as one call. "results"
// returns one entry per text or pair in the layout of bench/harness/raw.py.
//
// A pair is encoded as the XLM-RoBERTa tokenizer encodes it, <s> premise
// </s></s> hypothesis </s>, from the bos and eos tokens of the vocabulary and
// the two texts tokenised without special tokens; the token ids of each
// distinct hypothesis are encoded once and cached, as ax-k2-1 does. A pair
// over the limit is refused, never shortened.
//
// Encoder context: n_ctx = n_batch = n_ubatch = --budget, n_seq_max = --seqs
// (or the library's maximum for "whole"), one unified KV buffer, flash
// attention as the library decides ("auto"), the thread count the library
// defaults to. Models of the BERT family have no KV cache in llama.cpp; the
// Qwen3 embedder has one, cleared before every batch.
//
// Generative models (plan step 15). The prompt is built as llama-server
// builds it: the chat template embedded in the GGUF file (the converter
// copies the publisher's chat_template.jinja into it) is rendered by
// llama.cpp's own jinja engine (common/chat.cpp, common_chat_templates_apply)
// with add_generation_prompt and the request's template_vars as
// chat_template_kwargs, enable_thinking read from them as the server reads
// it; when the vocabulary adds a bos token, the engine strips the bos the
// template rendered so that tokenisation (add_special, parse_special) adds it
// once. The runner then drives the decode loop itself: the prompt is fed in
// chunks of --batch tokens, and every further token is the choice of a
// sampler chain of llama_sampler_init_logit_bias, which puts -infinity on
// every end-of-generation token of the vocabulary, and
// llama_sampler_init_greedy (temperature 0, the lowest id on an exact tie).
// The loop stops after exactly max_tokens tokens and never on an end token;
// the stop cause reported is therefore always "limit", and the count is the
// runner's own (the report's token rule, part (c)). "first_piece" repeats the
// loop per request only until the first token whose piece is a non-empty
// string, and reports the seconds from the start of the request to it.
// "render" returns the rendered prompt and its token ids without generating.
// A file without an embedded template (Ollama's blob, whose template lives
// in Ollama's own model layer) loads and serves "scores", and refuses "run",
// "first_piece" and "render": the stand-in is measured, never timed.
//
// "scores" serves the agreement measurement: each sequence is the token ids
// of a reference prompt followed by the reference continuation; the runner
// feeds it in chunks of --score-batch tokens with the scores requested at
// every position, reads them with llama_get_logits_ith and returns the
// most likely token after every position (argmax over the whole vocabulary,
// the lowest id on an exact tie, nothing excluded). The memory of the
// context, KV cache and recurrent state alike, is cleared before every
// request and every sequence. Generative context: n_ctx = --ctx, n_batch =
// n_ubatch = --batch, one sequence, flash attention "auto", the KV types the
// library defaults to.
#include "llama.h"

#include "chat.h"
#include "common.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef LLAMACPP_COMMIT
#define LLAMACPP_COMMIT "unknown"
#endif

using json = nlohmann::json;

namespace {

const char * KIND_EMBED = "embed";
const char * KIND_LABEL_PAIRS = "label_pairs";
const char * KIND_GENERATE = "generate";

const char * STATE_OK = "ok";
const char * STATE_SHORTENED = "shortened";
const char * STATE_REFUSED = "refused";

// The stop cause the harness reads (bench/harness/adapters/base.py, STOP_LIMIT).
const char * STOP_LIMIT = "limit";

struct Options {
    std::string model;
    std::string kind;
    std::string pooling;     // embed: mean | cls | last
    int limit = 0;           // encoders: tokens per text or pair, special tokens included
    std::string layout;      // encoders: whole | sorted
    int seqs = 0;            // encoders: sequences per batch; 0 = as many as the library allows
    int budget = 0;          // encoders: tokens per batch: n_ctx = n_batch = n_ubatch
    std::string query_prefix;
    std::string passage_prefix;
    int dimension = 0;       // embed: the width the model must yield
    int labels = 0;          // label_pairs: the number of classes the head must yield; 0 leaves it unchecked
    int ctx = 0;             // generate: the context size
    int batch = 0;           // generate: tokens per llama_decode call while the prompt is fed
    int score_batch = 0;     // generate: tokens per llama_decode call while a sequence is scored
};

struct Failure : std::runtime_error {
    using std::runtime_error::runtime_error;
};

Options parse_options(int argc, char ** argv) {
    Options o;
    auto value = [&](int & i) -> std::string {
        if (i + 1 >= argc) {
            throw Failure(std::string(argv[i]) + " needs a value");
        }
        return argv[++i];
    };
    for (int i = 1; i < argc; ++i) {
        std::string flag = argv[i];
        if (flag == "--model") o.model = value(i);
        else if (flag == "--kind") o.kind = value(i);
        else if (flag == "--pooling") o.pooling = value(i);
        else if (flag == "--limit") o.limit = std::stoi(value(i));
        else if (flag == "--layout") o.layout = value(i);
        else if (flag == "--seqs") o.seqs = std::stoi(value(i));
        else if (flag == "--budget") o.budget = std::stoi(value(i));
        else if (flag == "--query-prefix") o.query_prefix = value(i);
        else if (flag == "--passage-prefix") o.passage_prefix = value(i);
        else if (flag == "--dimension") o.dimension = std::stoi(value(i));
        else if (flag == "--labels") o.labels = std::stoi(value(i));
        else if (flag == "--ctx") o.ctx = std::stoi(value(i));
        else if (flag == "--batch") o.batch = std::stoi(value(i));
        else if (flag == "--score-batch") o.score_batch = std::stoi(value(i));
        else throw Failure("unknown flag " + flag);
    }
    if (o.model.empty()) throw Failure("--model is required");
    if (o.kind == KIND_GENERATE) {
        if (o.ctx <= 0) throw Failure("--ctx must be positive");
        if (o.batch <= 0) throw Failure("--batch must be positive");
        if (o.score_batch <= 0 || o.score_batch > o.batch) throw Failure("--score-batch must be positive and at most --batch");
        return o;
    }
    if (o.kind != KIND_EMBED && o.kind != KIND_LABEL_PAIRS) throw Failure("--kind must be embed, label_pairs or generate");
    if (o.limit < 3) throw Failure("--limit must exceed the special tokens of a text");
    if (o.layout != "whole" && o.layout != "sorted") throw Failure("--layout must be whole or sorted");
    if (o.seqs < 0) throw Failure("--seqs must be 0 or positive");
    if (o.budget < o.limit) throw Failure("--budget must hold at least one text of --limit tokens");
    if (o.kind == KIND_EMBED) {
        if (o.pooling != "mean" && o.pooling != "cls" && o.pooling != "last") throw Failure("--pooling must be mean, cls or last");
        if (o.dimension <= 0) throw Failure("--dimension must be positive");
    } else {
        if (o.labels < 0) throw Failure("--labels must be 0 (unchecked) or positive");
    }
    return o;
}

// Warnings and errors of the library go to standard error; its progress
// lines do not, so that the harness's terminal stays readable.
void log_callback(ggml_log_level level, const char * text, void *) {
    if (level == GGML_LOG_LEVEL_WARN || level == GGML_LOG_LEVEL_ERROR) {
        std::fputs(text, stderr);
        std::fflush(stderr);
    }
}

struct Sequence {
    std::vector<llama_token> ids;
    std::string state = STATE_OK;
    std::string note;
};

struct Message {
    std::string role;
    std::string content;
};

struct Request {
    std::string id;
    std::string role;
    std::vector<std::string> texts;
    std::vector<std::pair<std::string, std::string>> pairs;
    std::vector<Message> messages;
    json template_vars = json::object();
    int max_tokens = 0;
    double temperature = 0.0;
};

Request parse_request(const json & object) {
    Request r;
    r.id = object.at("id").get<std::string>();
    if (object.contains("role")) r.role = object.at("role").get<std::string>();
    if (object.contains("texts")) r.texts = object.at("texts").get<std::vector<std::string>>();
    if (object.contains("pairs")) {
        for (const auto & pair : object.at("pairs")) {
            if (!pair.is_array() || pair.size() != 2) throw Failure("a pair is not a list of two texts");
            r.pairs.emplace_back(pair[0].get<std::string>(), pair[1].get<std::string>());
        }
    }
    if (object.contains("messages")) {
        for (const auto & message : object.at("messages")) {
            r.messages.push_back({message.at("role").get<std::string>(), message.at("content").get<std::string>()});
        }
        if (object.contains("template_vars")) {
            r.template_vars = object.at("template_vars");
            if (!r.template_vars.is_object()) throw Failure("request " + r.id + ": template_vars is not an object");
        }
        r.max_tokens = object.at("max_tokens").get<int>();
        r.temperature = object.value("temperature", 0.0);
    }
    return r;
}

class Runner {
public:
    explicit Runner(Options options) : o_(std::move(options)) {}

    ~Runner() {
        if (sampler_) llama_sampler_free(sampler_);
        if (ctx_) llama_free(ctx_);
        if (model_) llama_model_free(model_);
    }

    double load() {
        const auto started = std::chrono::steady_clock::now();
        llama_model_params mparams = llama_model_default_params();
        mparams.n_gpu_layers = 999;  // every layer on the GPU
        model_ = llama_model_load_from_file(o_.model.c_str(), mparams);
        if (model_ == nullptr) throw Failure("llama_model_load_from_file failed for " + o_.model);
        vocab_ = llama_model_get_vocab(model_);
        if (o_.kind == KIND_GENERATE) {
            load_generative();
        } else {
            load_encoder();
        }
        const auto ended = std::chrono::steady_clock::now();
        return std::chrono::duration<double>(ended - started).count();
    }

    json info() const {
        json settings = {
            {"kind", o_.kind},
            {"backend", "Metal, every layer offloaded (n_gpu_layers 999)"},
            {"flash_attention", "auto, as the library decides per model"},
            {"n_ctx", llama_n_ctx(ctx_)},
            {"n_batch", llama_n_batch(ctx_)},
            {"n_ubatch", llama_n_ubatch(ctx_)},
            {"n_seq_max", llama_n_seq_max(ctx_)},
            {"threads", llama_n_threads(ctx_)},
            {"threads_batch", llama_n_threads_batch(ctx_)},
            {"add_bos_token", llama_vocab_get_add_bos(vocab_)},
            {"add_eos_token", llama_vocab_get_add_eos(vocab_)},
            {"model_file_type", ftype_name()},
        };
        json details;
        if (o_.kind == KIND_GENERATE) {
            generative_info(settings, details);
        } else {
            encoder_info(settings);
        }
        char description[256];
        llama_model_desc(model_, description, sizeof(description));
        details["program"] = "bench/llamacpp";
        details["commit"] = LLAMACPP_COMMIT;
        details["model_file"] = o_.model;
        details["model_description"] = description;
        details["model_parameters"] = llama_model_n_params(model_);
        details["model_bytes"] = llama_model_size(model_);
        details["n_ctx_train"] = llama_model_n_ctx_train(model_);
        details["system_info"] = llama_print_system_info();
        return {{"ok", true}, {"version", llama_version()}, {"settings", settings}, {"details", details}};
    }

    // run: every request in turn; for an encoder all its texts or pairs in
    // one call, for a generative model the prompt and max_tokens tokens.
    json run(const std::vector<Request> & requests) {
        const auto started = std::chrono::steady_clock::now();
        json outcomes = json::array();
        for (const auto & r : requests) {
            if (o_.kind == KIND_GENERATE) {
                outcomes.push_back(generate(r, r.max_tokens, false).outcome);
            } else {
                std::vector<Sequence> sequences = sequences_of(r, -1);
                compute(sequences);
                outcomes.push_back({{"id", r.id}});
            }
        }
        const auto ended = std::chrono::steady_clock::now();
        return {{"ok", true}, {"seconds", std::chrono::duration<double>(ended - started).count()}, {"outcomes", outcomes}};
    }

    // single: the first text or pair of each request as one call.
    json single(const std::vector<Request> & requests) {
        require_encoder("single");
        json seconds = json::array();
        for (const auto & r : requests) {
            const auto started = std::chrono::steady_clock::now();
            std::vector<Sequence> sequences = sequences_of(r, 0);
            compute(sequences);
            const auto ended = std::chrono::steady_clock::now();
            seconds.push_back(std::chrono::duration<double>(ended - started).count());
        }
        return {{"ok", true}, {"seconds", seconds}};
    }

    json results(const std::vector<Request> & requests) {
        require_encoder("results");
        json results = json::array();
        for (const auto & r : requests) {
            std::vector<Sequence> sequences = sequences_of(r, -1);
            std::vector<std::vector<float>> outputs = compute(sequences);
            for (size_t i = 0; i < sequences.size(); ++i) {
                json entry = {{"request", r.id}, {"index", (int) i}, {"state", sequences[i].state}, {"tokens", (int) sequences[i].ids.size()}};
                if (!sequences[i].note.empty()) entry["note"] = sequences[i].note;
                if (sequences[i].state == STATE_REFUSED) {
                    results.push_back(entry);
                    continue;
                }
                if (o_.kind == KIND_EMBED) {
                    entry["vector"] = outputs[i];
                } else {
                    const std::vector<float> & scores = outputs[i];
                    int label = 0;
                    for (int j = 1; j < (int) scores.size(); ++j) {
                        if (scores[j] > scores[label]) label = j;
                    }
                    entry["label"] = label;
                    entry["probabilities"] = softmax(scores);
                }
                results.push_back(entry);
            }
        }
        return {{"ok", true}, {"results", results}};
    }

    // first_piece: per request the seconds from its start to the first
    // token whose piece is a non-empty string.
    json first_piece(const std::vector<Request> & requests) {
        require_generative("first_piece");
        json seconds = json::array();
        for (const auto & r : requests) {
            Generation g = generate(r, r.max_tokens, true);
            if (g.first_piece_seconds < 0) throw Failure("request " + r.id + ": no token of " + std::to_string(r.max_tokens) + " has a non-empty piece");
            seconds.push_back(g.first_piece_seconds);
        }
        return {{"ok", true}, {"seconds", seconds}};
    }

    // render: the prompt of each request as the decode loop would see it.
    json render(const std::vector<Request> & requests) {
        require_generative("render");
        json prompts = json::array();
        for (const auto & r : requests) {
            Prompt p = prompt_of(r);
            prompts.push_back({{"id", r.id}, {"tokens", (int) p.ids.size()}, {"ids", p.ids}, {"text", p.text}});
        }
        return {{"ok", true}, {"prompts", prompts}};
    }

    // scores: the most likely token after every position of each sequence.
    json scores(const std::vector<std::vector<llama_token>> & sequences) {
        require_generative("scores");
        json tokens = json::array();
        const int n_vocab = llama_vocab_n_tokens(vocab_);
        for (const auto & ids : sequences) {
            if (ids.empty()) throw Failure("a sequence to score is empty");
            if ((int) ids.size() > (int) llama_n_ctx(ctx_)) {
                throw Failure("a sequence of " + std::to_string(ids.size()) + " tokens exceeds the context of " + std::to_string(llama_n_ctx(ctx_)));
            }
            llama_memory_clear(llama_get_memory(ctx_), true);
            std::vector<llama_token> most_likely;
            most_likely.reserve(ids.size());
            for (size_t at = 0; at < ids.size(); at += o_.score_batch) {
                const int n = (int) std::min<size_t>(o_.score_batch, ids.size() - at);
                feed(ids, at, n, true);
                for (int i = 0; i < n; ++i) {
                    const float * logits = llama_get_logits_ith(ctx_, i);
                    if (logits == nullptr) throw Failure("llama_get_logits_ith returned nothing for position " + std::to_string(at + i));
                    most_likely.push_back(argmax(logits, n_vocab));
                }
            }
            tokens.push_back(most_likely);
        }
        return {{"ok", true}, {"tokens", tokens}};
    }

private:
    // --- Loading -----------------------------------------------------------------

    void load_encoder() {
        n_seq_max_ = o_.seqs == 0 ? (int) llama_max_parallel_sequences() : o_.seqs;
        if (n_seq_max_ > (int) llama_max_parallel_sequences()) {
            throw Failure("--seqs exceeds the library's maximum of " + std::to_string(llama_max_parallel_sequences()));
        }
        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx = o_.budget;
        cparams.n_batch = o_.budget;
        cparams.n_ubatch = o_.budget;
        cparams.n_seq_max = n_seq_max_;
        cparams.embeddings = true;
        cparams.kv_unified = true;
        cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
        cparams.pooling_type = pooling_type();
        ctx_ = llama_init_from_model(model_, cparams);
        if (ctx_ == nullptr) throw Failure("llama_init_from_model failed");
        batch_ = llama_batch_init(o_.budget, 0, 1);
        batch_allocated_ = true;

        n_out_ = llama_model_n_embd_out(model_);
        if (o_.kind == KIND_EMBED && n_out_ != o_.dimension) {
            throw Failure("the model yields " + std::to_string(n_out_) + " dimensions, the manifest records " + std::to_string(o_.dimension));
        }
        if (o_.kind == KIND_LABEL_PAIRS) {
            const int n_cls = (int) llama_model_n_cls_out(model_);
            if (o_.labels != 0 && n_cls != o_.labels) {
                throw Failure("the classification head yields " + std::to_string(n_cls) + " classes, the reference records " + std::to_string(o_.labels));
            }
            n_out_ = n_cls;
            if (!llama_vocab_get_add_bos(vocab_) || !llama_vocab_get_add_eos(vocab_)) {
                throw Failure("the vocabulary adds no bos and eos tokens, so a pair cannot be composed as the tokenizer composes it");
            }
        }
    }

    void load_generative() {
        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx = o_.ctx;
        cparams.n_batch = o_.batch;
        cparams.n_ubatch = o_.batch;
        cparams.n_seq_max = 1;
        cparams.embeddings = false;
        cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
        ctx_ = llama_init_from_model(model_, cparams);
        if (ctx_ == nullptr) throw Failure("llama_init_from_model failed");
        batch_ = llama_batch_init(o_.batch, 0, 1);
        batch_allocated_ = true;
        // A file without a template (Ollama's blob, whose template lives in
        // Ollama's own model layer) loads and serves "scores"; rendering a
        // prompt for it is refused, because the fallback template the common
        // library would substitute is not the project's handling of the model.
        if (llama_model_chat_template(model_, nullptr) != nullptr) {
            templates_ = common_chat_templates_init(model_, "");
        }

        const int n_vocab = llama_vocab_n_tokens(vocab_);
        std::vector<llama_logit_bias> biases;
        for (llama_token id = 0; id < n_vocab; ++id) {
            if (llama_vocab_is_eog(vocab_, id)) {
                biases.push_back({id, -std::numeric_limits<float>::infinity()});
                end_tokens_.push_back(id);
            }
        }
        if (end_tokens_.empty()) throw Failure("the vocabulary names no end-of-generation token");
        sampler_ = llama_sampler_chain_init(llama_sampler_chain_default_params());
        llama_sampler_chain_add(sampler_, llama_sampler_init_logit_bias(n_vocab, (int32_t) biases.size(), biases.data()));
        llama_sampler_chain_add(sampler_, llama_sampler_init_greedy());
    }

    // --- Info ------------------------------------------------------------------------

    void encoder_info(json & settings) const {
        settings["kv_unified"] = true;
        settings["layout"] = o_.layout;
        settings["sequences_per_batch"] = o_.seqs == 0 ? "as many as the budget allows" : std::to_string(o_.seqs);
        settings["token_budget_per_batch"] = o_.budget;
        settings["limit"] = o_.limit;
        settings["tokenizer"] = "the model's own, from the GGUF file; special tokens as its add_bos_token and add_eos_token say";
        if (o_.kind == KIND_EMBED) {
            settings["pooling"] = o_.pooling;
            settings["normalise"] = "L2, in this runner";
            settings["dimension"] = n_out_;
            settings["query_prefix"] = o_.query_prefix;
            settings["passage_prefix"] = o_.passage_prefix;
            settings["over_limit"] = "shortened to the first limit-1 tokens and the closing special token";
        } else {
            settings["pooling"] = "rank: the classification head on the first token, as llama.cpp attaches it";
            settings["pair"] = "<s> premise </s></s> hypothesis </s>";
            settings["hypotheses"] = "the token ids of each distinct hypothesis encoded once and cached";
            settings["labels"] = n_out_;
            settings["label_rule"] = "argmax over the scores of the head; probabilities are the softmax";
            settings["over_limit"] = "refused, never shortened";
            json labels = json::array();
            for (int i = 0; i < n_out_; ++i) {
                const char * label = llama_model_cls_label(model_, i);
                labels.push_back(label == nullptr ? std::to_string(i) : std::string(label));
            }
            settings["class_labels"] = labels;
        }
    }

    void generative_info(json & settings, json & details) const {
        json end_tokens = json::array();
        for (llama_token id : end_tokens_) {
            end_tokens.push_back({{"id", id}, {"piece", common_token_to_piece(vocab_, id, true)}});
        }
        settings["template"] = {
            {"source", "the chat template embedded in the GGUF file (tokenizer.chat_template, copied from the publisher's chat_template.jinja by the converter), rendered by llama.cpp's own jinja engine (common/chat.cpp) as llama-server renders it"},
            {"add_generation_prompt", true},
            {"chat_template_kwargs", "the request's template_vars, each value as JSON; enable_thinking is read from them as llama-server reads it"},
            {"bos", llama_vocab_get_add_bos(vocab_) ? "the bos the template renders is stripped and tokenisation adds it once" : "as the template renders it"},
        };
        settings["tokenizer"] = "the model's own, from the GGUF file; the rendered prompt is tokenised in one call with add_special and parse_special, as llama-server tokenises a chat prompt";
        settings["sampling"] = {
            {"temperature", 0},
            {"rule", "greedy: the token with the highest score, the lowest id on an exact tie (llama_sampler_init_greedy)"},
            {"end_token_exclusion", "llama_sampler_init_logit_bias puts -infinity on every end-of-generation token of the vocabulary"},
            {"end_tokens_excluded", end_tokens},
        };
        settings["token_rule"] = "the runner drives the decode loop and stops after exactly max_tokens tokens, never on an end token; the stop cause is the limit";
        settings["prompt_feed"] = "chunks of n_batch tokens, scores requested for the last token only";
        settings["first_piece"] = "the seconds from the start of a request to the first generated token whose piece is a non-empty string";
        settings["scores"] = {
            {"read", "llama_get_logits_ith at every position of prompt and continuation, fed in chunks"},
            {"chunk", o_.score_batch},
            {"rule", "argmax over the whole vocabulary, the lowest id on an exact tie, no token excluded"},
        };
        settings["memory"] = "KV cache and recurrent state cleared before every request and every scored sequence";
        details["chat_template"] = templates_ ? json(common_chat_templates_source(templates_.get())) : json(nullptr);
        details["recurrent"] = llama_model_is_recurrent(model_);
        details["hybrid"] = llama_model_is_hybrid(model_);
    }

    void require_encoder(const std::string & op) const {
        if (o_.kind == KIND_GENERATE) throw Failure(op + " is an encoder operation; this runner serves a generative model");
    }

    void require_generative(const std::string & op) const {
        if (o_.kind != KIND_GENERATE) throw Failure(op + " is a generation operation; this runner serves an encoder");
    }

    // --- Generation ---------------------------------------------------------------------

    struct Prompt {
        std::string text;
        std::vector<llama_token> ids;
    };

    Prompt prompt_of(const Request & r) {
        if (r.messages.empty()) throw Failure("request " + r.id + " carries no messages");
        if (!templates_) throw Failure("request " + r.id + ": the model file carries no chat template, so the prompt cannot be built as llama-server builds it");
        if (r.temperature != 0.0) throw Failure("request " + r.id + ": the runner samples greedily and serves temperature 0 only, not " + std::to_string(r.temperature));
        common_chat_templates_inputs inputs;
        inputs.use_jinja = true;
        inputs.add_generation_prompt = true;
        for (const Message & m : r.messages) {
            common_chat_msg message;
            message.role = m.role;
            message.content = m.content;
            inputs.messages.push_back(message);
        }
        for (const auto & [key, value] : r.template_vars.items()) {
            inputs.chat_template_kwargs[key] = value.dump();
        }
        // As tools/server/server-common.cpp reads the kwarg into enable_thinking.
        const auto thinking = inputs.chat_template_kwargs.find("enable_thinking");
        if (thinking != inputs.chat_template_kwargs.end()) {
            if (thinking->second == "true") inputs.enable_thinking = true;
            else if (thinking->second == "false") inputs.enable_thinking = false;
            else throw Failure("request " + r.id + ": enable_thinking is not a boolean");
        }
        common_chat_params params = common_chat_templates_apply(templates_.get(), inputs);
        Prompt p;
        p.text = params.prompt.str();
        p.ids = common_tokenize(vocab_, p.text, true, true);
        if (p.ids.empty()) throw Failure("request " + r.id + ": the prompt encodes to no tokens");
        return p;
    }

    struct Generation {
        json outcome;
        double first_piece_seconds = -1.0;
    };

    // The decode loop of one request. `until_first_piece` ends it at the
    // first token with a non-empty piece, which is what first_piece needs.
    Generation generate(const Request & r, int max_tokens, bool until_first_piece) {
        const auto started = std::chrono::steady_clock::now();
        if (max_tokens <= 0) throw Failure("request " + r.id + ": max_tokens must be positive");
        Prompt p = prompt_of(r);
        const int n_ctx = (int) llama_n_ctx(ctx_);
        if ((int) p.ids.size() + max_tokens > n_ctx) {
            throw Failure("request " + r.id + ": a prompt of " + std::to_string(p.ids.size()) + " tokens and " + std::to_string(max_tokens) + " generated tokens exceed the context of " + std::to_string(n_ctx));
        }
        llama_memory_clear(llama_get_memory(ctx_), true);
        llama_sampler_reset(sampler_);
        for (size_t at = 0; at < p.ids.size(); at += o_.batch) {
            const int n = (int) std::min<size_t>(o_.batch, p.ids.size() - at);
            feed(p.ids, at, n, false);
        }
        Generation g;
        int generated = 0;
        size_t characters = 0;
        std::vector<llama_token> last(1);
        while (generated < max_tokens) {
            const llama_token token = llama_sampler_sample(sampler_, ctx_, -1);
            ++generated;
            const std::string piece = common_token_to_piece(vocab_, token, false);
            characters += piece.size();
            if (g.first_piece_seconds < 0 && !piece.empty()) {
                g.first_piece_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
                if (until_first_piece) break;
            }
            if (generated == max_tokens) break;
            last[0] = token;
            feed(last, 0, 1, false, (llama_pos) (p.ids.size() + generated - 1));
        }
        g.outcome = {
            {"id", r.id},
            {"prompt_tokens", (int) p.ids.size()},
            {"generated_tokens", generated},
            {"stop_cause", STOP_LIMIT},
            {"details", {{"prompt_characters", p.text.size()}, {"generated_bytes", characters}}},
        };
        return g;
    }

    // Decode `n` tokens of `ids` from `at`, at positions from `at` (or from
    // `position` when given), as the single sequence 0; scores for every
    // token when `all_logits`, else for the last one only.
    void feed(const std::vector<llama_token> & ids, size_t at, int n, bool all_logits, llama_pos position = -1) {
        batch_.n_tokens = 0;
        for (int i = 0; i < n; ++i) {
            const int b = batch_.n_tokens++;
            batch_.token[b] = ids[at + i];
            batch_.pos[b] = position < 0 ? (llama_pos) (at + i) : position + i;
            batch_.n_seq_id[b] = 1;
            batch_.seq_id[b][0] = 0;
            batch_.logits[b] = all_logits || i == n - 1;
        }
        const int status = llama_decode(ctx_, batch_);
        if (status != 0) throw Failure("llama_decode returned " + std::to_string(status) + " for a batch of " + std::to_string(n) + " tokens");
    }

    static llama_token argmax(const float * logits, int n_vocab) {
        llama_token best = 0;
        for (llama_token id = 1; id < n_vocab; ++id) {
            if (logits[id] > logits[best]) best = id;
        }
        return best;
    }

    // --- Encoders -------------------------------------------------------------------------

    enum llama_pooling_type pooling_type() const {
        if (o_.kind == KIND_LABEL_PAIRS) return LLAMA_POOLING_TYPE_RANK;
        if (o_.pooling == "mean") return LLAMA_POOLING_TYPE_MEAN;
        if (o_.pooling == "cls") return LLAMA_POOLING_TYPE_CLS;
        return LLAMA_POOLING_TYPE_LAST;
    }

    std::string ftype_name() const {
        const char * name = llama_ftype_name(llama_model_ftype(model_));
        return name == nullptr ? "unknown" : name;
    }

    std::vector<llama_token> tokenize(const std::string & text, bool add_special) const {
        std::vector<llama_token> ids(text.size() + 8);
        int n = llama_tokenize(vocab_, text.c_str(), (int32_t) text.size(), ids.data(), (int32_t) ids.size(), add_special, true);
        if (n < 0) {
            ids.resize(-n);
            n = llama_tokenize(vocab_, text.c_str(), (int32_t) text.size(), ids.data(), (int32_t) ids.size(), add_special, true);
        }
        if (n < 0) throw Failure("llama_tokenize failed");
        ids.resize(n);
        return ids;
    }

    // One sequence per text or pair of the request; `only` selects one index,
    // -1 takes all of them.
    std::vector<Sequence> sequences_of(const Request & r, int only) {
        std::vector<Sequence> sequences;
        if (o_.kind == KIND_EMBED) {
            const std::string * prefix;
            if (r.role == "query") prefix = &o_.query_prefix;
            else if (r.role == "passage") prefix = &o_.passage_prefix;
            else throw Failure("request " + r.id + ": role " + r.role + " is neither query nor passage");
            if (r.texts.empty()) throw Failure("request " + r.id + " carries no texts");
            for (size_t i = 0; i < r.texts.size(); ++i) {
                if (only >= 0 && (int) i != only) continue;
                Sequence s;
                s.ids = tokenize(*prefix + r.texts[i], true);
                if (s.ids.empty()) throw Failure("request " + r.id + ": a text encodes to no tokens");
                if ((int) s.ids.size() > o_.limit) {
                    const int n = (int) s.ids.size();
                    const llama_token last = s.ids.back();
                    s.ids.resize(o_.limit - 1);
                    s.ids.push_back(last);
                    s.state = STATE_SHORTENED;
                    s.note = std::to_string(n) + " tokens, over the limit of " + std::to_string(o_.limit) + "; the runner kept the first " + std::to_string(o_.limit - 1) + " tokens and the closing special token";
                }
                sequences.push_back(std::move(s));
            }
        } else {
            if (r.pairs.empty()) throw Failure("request " + r.id + " carries no pairs");
            const llama_token bos = llama_vocab_bos(vocab_);
            const llama_token eos = llama_vocab_eos(vocab_);
            for (size_t i = 0; i < r.pairs.size(); ++i) {
                if (only >= 0 && (int) i != only) continue;
                const std::vector<llama_token> premise = tokenize(r.pairs[i].first, false);
                const std::vector<llama_token> & hypothesis = hypothesis_ids(r.pairs[i].second);
                if (premise.empty()) throw Failure("request " + r.id + ": a premise encodes to no tokens");
                Sequence s;
                s.ids.reserve(premise.size() + hypothesis.size() + 4);
                s.ids.push_back(bos);
                s.ids.insert(s.ids.end(), premise.begin(), premise.end());
                s.ids.push_back(eos);
                s.ids.push_back(eos);
                s.ids.insert(s.ids.end(), hypothesis.begin(), hypothesis.end());
                s.ids.push_back(eos);
                if ((int) s.ids.size() > o_.limit) {
                    s.state = STATE_REFUSED;
                    s.note = "the pair is " + std::to_string(s.ids.size()) + " tokens (premise " + std::to_string(premise.size()) + ", hypothesis " + std::to_string(hypothesis.size()) + "), over the limit of " + std::to_string(o_.limit) + "; the runner refuses the pair";
                }
                sequences.push_back(std::move(s));
            }
        }
        return sequences;
    }

    const std::vector<llama_token> & hypothesis_ids(const std::string & text) {
        auto found = hypotheses_.find(text);
        if (found != hypotheses_.end()) return found->second;
        std::vector<llama_token> ids = tokenize(text, false);
        if (ids.empty()) throw Failure("a hypothesis encodes to no tokens");
        return hypotheses_.emplace(text, std::move(ids)).first->second;
    }

    // Pack the answered sequences into batches by the layout, decode each
    // batch and return one output per sequence, in the caller's order; a
    // refused sequence gets an empty output.
    std::vector<std::vector<float>> compute(const std::vector<Sequence> & sequences) {
        std::vector<std::vector<float>> outputs(sequences.size());
        std::vector<size_t> order;
        for (size_t i = 0; i < sequences.size(); ++i) {
            if (sequences[i].state != STATE_REFUSED) order.push_back(i);
        }
        if (o_.layout == "sorted") {
            std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return sequences[a].ids.size() < sequences[b].ids.size(); });
        }
        size_t at = 0;
        while (at < order.size()) {
            std::vector<size_t> members;
            int tokens = 0;
            while (at < order.size() && (int) members.size() < n_seq_max_) {
                const int n = (int) sequences[order[at]].ids.size();
                if (n > o_.budget) throw Failure("a sequence of " + std::to_string(n) + " tokens exceeds the budget of " + std::to_string(o_.budget));
                if (tokens + n > o_.budget) break;
                members.push_back(order[at]);
                tokens += n;
                ++at;
            }
            decode(sequences, members, outputs);
        }
        return outputs;
    }

    void decode(const std::vector<Sequence> & sequences, const std::vector<size_t> & members, std::vector<std::vector<float>> & outputs) {
        // The metadata is cleared, not the buffers: a cleared cell is masked
        // out and overwritten before it is read, and zeroing the whole cache
        // of the causal embedder costs tens of milliseconds per batch.
        llama_memory_t memory = llama_get_memory(ctx_);
        if (memory != nullptr) llama_memory_clear(memory, false);
        batch_.n_tokens = 0;
        for (size_t slot = 0; slot < members.size(); ++slot) {
            const std::vector<llama_token> & ids = sequences[members[slot]].ids;
            for (size_t p = 0; p < ids.size(); ++p) {
                const int i = batch_.n_tokens++;
                batch_.token[i] = ids[p];
                batch_.pos[i] = (llama_pos) p;
                batch_.n_seq_id[i] = 1;
                batch_.seq_id[i][0] = (llama_seq_id) slot;
                batch_.logits[i] = 1;
            }
        }
        const int status = llama_decode(ctx_, batch_);
        if (status != 0) throw Failure("llama_decode returned " + std::to_string(status) + " for a batch of " + std::to_string(batch_.n_tokens) + " tokens in " + std::to_string(members.size()) + " sequences");
        for (size_t slot = 0; slot < members.size(); ++slot) {
            const float * pooled = llama_get_embeddings_seq(ctx_, (llama_seq_id) slot);
            if (pooled == nullptr) throw Failure("llama_get_embeddings_seq returned nothing for sequence " + std::to_string(slot));
            std::vector<float> out(pooled, pooled + n_out_);
            if (o_.kind == KIND_EMBED) normalise(out);
            outputs[members[slot]] = std::move(out);
        }
    }

    static void normalise(std::vector<float> & v) {
        double sum = 0.0;
        for (float x : v) sum += (double) x * (double) x;
        if (sum == 0.0) return;
        const double inverse = 1.0 / std::sqrt(sum);
        for (float & x : v) x = (float) (x * inverse);
    }

    static std::vector<float> softmax(const std::vector<float> & scores) {
        double largest = scores[0];
        for (float x : scores) largest = std::max(largest, (double) x);
        std::vector<double> exps(scores.size());
        double sum = 0.0;
        for (size_t j = 0; j < scores.size(); ++j) {
            exps[j] = std::exp((double) scores[j] - largest);
            sum += exps[j];
        }
        std::vector<float> out(scores.size());
        for (size_t j = 0; j < scores.size(); ++j) out[j] = (float) (exps[j] / sum);
        return out;
    }

    Options o_;
    llama_model * model_ = nullptr;
    llama_context * ctx_ = nullptr;
    const llama_vocab * vocab_ = nullptr;
    llama_batch batch_ = {};
    bool batch_allocated_ = false;
    int n_seq_max_ = 1;
    int n_out_ = 0;
    std::map<std::string, std::vector<llama_token>> hypotheses_;
    // Generation only.
    common_chat_templates_ptr templates_;
    llama_sampler * sampler_ = nullptr;
    std::vector<llama_token> end_tokens_;

public:
    void free_batch() {
        if (batch_allocated_) {
            llama_batch_free(batch_);
            batch_allocated_ = false;
        }
    }
};

json fail(const std::string & message) {
    return {{"ok", false}, {"error", message}};
}

void reply(const json & value) {
    std::cout << value.dump() << '\n';
    std::cout.flush();
}

int serve(const Options & options) {
    llama_log_set(log_callback, nullptr);
    llama_backend_init();
    Runner * runner = nullptr;
    std::string line;
    int code = 0;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        json command;
        try {
            command = json::parse(line);
        } catch (const json::exception & error) {
            std::fprintf(stderr, "llamacpp-runner: a command line is not a JSON object: %s\n", error.what());
            code = 1;
            break;
        }
        const std::string op = command.value("op", "");
        if (op == "exit") break;
        try {
            if (op == "load") {
                if (runner != nullptr) throw Failure("the model is already loaded");
                runner = new Runner(options);
                try {
                    const double seconds = runner->load();
                    reply({{"ok", true}, {"seconds", seconds}});
                } catch (...) {
                    delete runner;
                    runner = nullptr;
                    throw;
                }
                continue;
            }
            if (runner == nullptr) throw Failure(op + " before load");
            std::vector<Request> requests;
            if (command.contains("requests")) {
                for (const auto & object : command.at("requests")) requests.push_back(parse_request(object));
            }
            if (op == "info") reply(runner->info());
            else if (op == "run") reply(runner->run(requests));
            else if (op == "single") reply(runner->single(requests));
            else if (op == "results") reply(runner->results(requests));
            else if (op == "first_piece") reply(runner->first_piece(requests));
            else if (op == "render") reply(runner->render(requests));
            else if (op == "scores") reply(runner->scores(command.at("sequences").get<std::vector<std::vector<llama_token>>>()));
            else throw Failure("unknown op " + op);
        } catch (const std::exception & error) {
            reply(fail(error.what()));
        }
    }
    if (runner != nullptr) {
        runner->free_batch();
        delete runner;
    }
    llama_backend_free();
    return code;
}

}  // namespace

int main(int argc, char ** argv) {
    try {
        const Options options = parse_options(argc, argv);
        return serve(options);
    } catch (const std::exception & error) {
        std::fprintf(stderr, "llamacpp-runner: %s\n", error.what());
        return 1;
    }
}
