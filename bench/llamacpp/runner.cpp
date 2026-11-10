// llamacpp-runner runs one encoder model through llama.cpp's C interface
// (include/llama.h) for the measurement harness (plan step 14), in process,
// with every layer on the GPU through Metal.
//
// The harness adapter bench/harness/adapters/llamacpp.py starts this program
// as its child, one process per model and configuration, with the model
// loaded once, and drives it over standard input and output with one JSON
// object per line, the wire shape of bench/ort-go:
//
//   {"op": "load"}                       -> {"ok": true, "seconds": s}
//   {"op": "info"}                       -> {"ok": true, "version": "0.9.0", "settings": {...}, "details": {...}}
//   {"op": "run", "requests": [...]}     -> {"ok": true, "seconds": s, "outcomes": [{"id": ...}, ...]}
//   {"op": "single", "requests": [...]}  -> {"ok": true, "seconds": [s, ...]}
//   {"op": "results", "requests": [...]} -> {"ok": true, "results": [...]}
//   {"op": "exit"}                       -> the process ends
//
// A request is {"id", "role", "texts"} for an embedder and {"id", "pairs":
// [[premise, hypothesis], ...]} for the classifier. "run" takes every request
// in turn, all its texts in one call, and times the loop in this process from
// the first request to the last result. "single" times the first text or pair
// of each request as one call. "results" returns one entry per text or pair
// in the layout of bench/harness/raw.py: request, index, state, note, tokens
// and, by the kind, the vector or the label with the class probabilities. A
// failure reports {"ok": false, "error": "..."} for the whole operation.
//
// What one call does. Every text of the request is tokenised by the model's
// own tokenizer from the GGUF file (the special tokens as the file's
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
// label as their argmax and the probabilities as their softmax.
//
// A pair is encoded as the XLM-RoBERTa tokenizer encodes it, <s> premise
// </s></s> hypothesis </s>, from the bos and eos tokens of the vocabulary and
// the two texts tokenised without special tokens; the token ids of each
// distinct hypothesis are encoded once and cached, as ax-k2-1 does. A pair
// over the limit is refused, never shortened.
//
// Context: n_ctx = n_batch = n_ubatch = --budget, n_seq_max = --seqs (or the
// library's maximum for "whole"), one unified KV buffer, flash attention as
// the library decides ("auto"), the thread count the library defaults to.
// Models of the BERT family have no KV cache in llama.cpp; the Qwen3 embedder
// has one, cleared before every batch.
#include "llama.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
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

const char * STATE_OK = "ok";
const char * STATE_SHORTENED = "shortened";
const char * STATE_REFUSED = "refused";

struct Options {
    std::string model;
    std::string kind;
    std::string pooling;     // embed: mean | cls | last
    int limit = 0;           // tokens per text or pair, special tokens included
    std::string layout;      // whole | sorted
    int seqs = 0;            // sequences per batch; 0 = as many as the library allows
    int budget = 0;          // tokens per batch: n_ctx = n_batch = n_ubatch
    std::string query_prefix;
    std::string passage_prefix;
    int dimension = 0;       // embed: the width the model must yield
    int labels = 0;          // label_pairs: the number of classes the head must yield; 0 leaves it unchecked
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
        else throw Failure("unknown flag " + flag);
    }
    if (o.model.empty()) throw Failure("--model is required");
    if (o.kind != KIND_EMBED && o.kind != KIND_LABEL_PAIRS) throw Failure("--kind must be embed or label_pairs");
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

struct Request {
    std::string id;
    std::string role;
    std::vector<std::string> texts;
    std::vector<std::pair<std::string, std::string>> pairs;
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
    return r;
}

class Runner {
public:
    explicit Runner(Options options) : o_(std::move(options)) {}

    ~Runner() {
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
            {"kv_unified", true},
            {"threads", llama_n_threads(ctx_)},
            {"threads_batch", llama_n_threads_batch(ctx_)},
            {"layout", o_.layout},
            {"sequences_per_batch", o_.seqs == 0 ? "as many as the budget allows" : std::to_string(o_.seqs)},
            {"token_budget_per_batch", o_.budget},
            {"limit", o_.limit},
            {"tokenizer", "the model's own, from the GGUF file; special tokens as its add_bos_token and add_eos_token say"},
            {"add_bos_token", llama_vocab_get_add_bos(vocab_)},
            {"add_eos_token", llama_vocab_get_add_eos(vocab_)},
            {"model_file_type", ftype_name()},
        };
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
        char description[256];
        llama_model_desc(model_, description, sizeof(description));
        json details = {
            {"program", "bench/llamacpp"},
            {"commit", LLAMACPP_COMMIT},
            {"model_file", o_.model},
            {"model_description", description},
            {"model_parameters", llama_model_n_params(model_)},
            {"model_bytes", llama_model_size(model_)},
            {"n_ctx_train", llama_model_n_ctx_train(model_)},
            {"system_info", llama_print_system_info()},
        };
        return {{"ok", true}, {"version", llama_version()}, {"settings", settings}, {"details", details}};
    }

    // run: every text or pair of every request, all of a request in one call.
    json run(const std::vector<Request> & requests) {
        const auto started = std::chrono::steady_clock::now();
        json outcomes = json::array();
        for (const auto & r : requests) {
            std::vector<Sequence> sequences = sequences_of(r, -1);
            compute(sequences);
            outcomes.push_back({{"id", r.id}});
        }
        const auto ended = std::chrono::steady_clock::now();
        return {{"ok", true}, {"seconds", std::chrono::duration<double>(ended - started).count()}, {"outcomes", outcomes}};
    }

    // single: the first text or pair of each request as one call.
    json single(const std::vector<Request> & requests) {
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

private:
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
