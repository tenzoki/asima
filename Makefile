# asirl: build, test and measurement entry points.
#
# How this file documents itself:
#   "##@ <heading>"               starts a group in the output of `make help`.
#   "## <target>: <description>"  documents one target.
# `help` prints these lines and marks a documented target that has no rule in
# this file as "planned". The lines below document every target of the
# implementation plan; most have no rule yet.
#
# When you add a target, write its rule directly below its "##" line and leave
# `help` alone. A target without a "##" line is not listed, so give a new
# target one. Ordinary comments take a single "#".

.DEFAULT_GOAL := help
.PHONY: help

# The awk program runs over this file twice: pass 1 collects every name that
# has a rule, pass 2 prints the documentation lines. Make expands the variable
# when it exports it, which is why awk's "$0" is written "$$0" here.
define HELP_AWK
pass == 1 {
    if ($$0 ~ /^[A-Za-z0-9][A-Za-z0-9 _-]*:([^=]|$$)/) {
        names = $$0
        sub(/:.*/, "", names)
        count = split(names, name_list, " ")
        for (i = 1; i <= count; i++) has_rule[name_list[i]] = 1
    }
    next
}
/^##@ / {
    printf "\n%s\n", substr($$0, 5)
    next
}
/^## / {
    line = substr($$0, 4)
    separator = index(line, ": ")
    name = substr(line, 1, separator - 1)
    printf "  %-18s%-9s%s\n", name, (name in has_rule) ? "" : "planned", substr(line, separator + 2)
}
endef
export HELP_AWK

##@ General
## help: List every target; "planned" marks a target that has no rule yet
help:
	@echo 'Usage: make <target> [VARIABLE=value]'
	@awk "$$HELP_AWK" pass=1 $(MAKEFILE_LIST) pass=2 $(MAKEFILE_LIST)
	@echo ''
	@echo 'Variables'
	@echo '  MODEL=<name>                      one model of the model set, for example all-MiniLM-L6-v2'
	@echo '  PART=encoders|generation          one part of the model set'
	@echo '  PROJECT=asirl|ort|ollama|llamacpp|mlx   one project of the harness'
	@echo '  DRY=1                             dry run'

# MLX's shader library, which `make mlxc` places in the mlx-c build
# directory of runtime/foreign-libraries.json. The MLX path loads it from
# beside the running program unless a load names its location (spec C10), so
# every rule that builds and runs a program places a symbolic link to it
# beside that program: the test binaries of both cargo profiles, the
# examples and the timing runner. LINK_METALLIB places the link in the
# directory $(1).
MLX_METALLIB = $(CURDIR)/bench/vendor/mlx-c/build/mlx.metallib
LINK_METALLIB = mkdir -p $(1) && ln -sfn $(MLX_METALLIB) $(1)/mlx.metallib

## check: Run build, tests, lint, examples, Go tests and the own-code audit

##@ Runtime and interfaces
## build: Build the runtime library
build:
	cargo build --workspace --release --offline
# rust-toolchain.toml pins the compiler, .cargo/config.toml sets the
# deployment target (macOS 27.0) and the CPU target (apple-m1) and keeps
# cargo offline; runtime/build.rs compiles the Objective-C Metal host module
# with the system clang for the same two targets and links the mlx-c
# archives from the build directory runtime/foreign-libraries.json names,
# failing with a pointer to `make mlxc` when they are missing.
.PHONY: build
## routing: Write runtime/routing.json, the routing table the runtime embeds, from the manifest's routing entries
routing:
	python3 -B -m bench.harness.routing --manifest $(ROUTING_MANIFEST) --write runtime/routing.json
.PHONY: routing
## routing-check: Confirm that runtime/routing.json is the table the manifest's routing entries generate
routing-check:
	python3 -B -m bench.harness.routing --manifest $(ROUTING_MANIFEST) --check runtime/routing.json
.PHONY: routing-check
# bench/harness/routing.py says what the table holds and what it refuses;
# runtime/src/route.rs embeds the file. The table is generated from the
# routing entries of bench/models.toml (layer plan step 13 wrote those of the
# nine encoders); the fixture manifest of bench/harness/tests/routing_fixture.py
# serves the harness tests only. `make test` runs the check first, so a stale
# table fails before any runtime test.
ROUTING_MANIFEST = bench/models.toml
## test: Run the runtime tests that need no model, units and GPU routines, then the C-interface walk over the fetched models
test: routing-check
	$(call LINK_METALLIB,target/debug/deps)
	$(call LINK_METALLIB,target/release/deps)
	cargo test --workspace --offline
	ASIRL_MODELS=$(CURDIR)/models cargo test --offline --release --test capi_models --test generate_prompts
# runtime/tests/gpu_selftest.rs runs every function of the Metal host module
# on the device, so the target needs a GPU of the Apple8 family or later,
# asirl's floor (runtime/src/device.rs; runtime/tests/device.rs).
# The second command is runtime/tests/capi_models.rs (plan step 42): every
# encoder model of CLOSENESS_ENCODERS loaded and called through the C
# interface, the error paths that need a model, and one model from sixteen
# threads; a model that is not fetched is skipped by name. It runs in
# release, because the tokenisation of nine models is slow in debug, and
# shares the library build of `make build`. The same command runs
# runtime/tests/generate_prompts.rs (plan step 53): every check prompt of
# the two generative models rendered and tokenised by asirl's own template
# interpreter and tokenizer must give the reference's prompt ids, and the
# end ids must be the reference's; it loads no weights. The first command also runs
# the MLX tests: runtime/tests/mlx_layout.rs (every declaration of
# runtime/src/mlx/ffi.rs held to the mlx-c headers),
# runtime/tests/mlx_selftest.rs (MLX's kernels against the CPU) and
# runtime/tests/mlx_shader_library.rs (the shader library is the one the
# load sets, each case in a process of its own, against the compiled-in
# path of the newest mlx-c build record). The shader library is linked
# beside the test binaries of both profiles first.
.PHONY: test
## lint: Check formatting and run the linter with warnings as errors
lint:
	cargo fmt --all --check
	cargo clippy --workspace --all-targets --offline -- -D warnings
.PHONY: lint
## audit-own-code: Confirm that the runtime uses no third-party package, links only system libraries and the archives runtime/foreign-libraries.json lists, that its own objects reference no symbol that list forbids, and that its build settings name the list's deployment target and an admitted CPU target
audit-own-code:
	python3 -B runtime/audit_own_code.py
# The script's header says what it checks: the dependency tree and Cargo.lock
# hold the workspace's packages only; the linker command of the probe
# program and the static library's native-static-libs line name system
# frameworks and libraries, the build's own objects and the archives of
# runtime/foreign-libraries.json in their listed build directories, nothing
# else; and nm -u over the runtime's own compiled objects names none of the
# list's forbidden symbols; and the own build settings (.cargo/config.toml,
# runtime/build.rs, every -mmacosx-version-min of this file and of
# go/asirl/*.go) name the list's deployment target and a CPU target of its
# cpu_targets, and none names the build machine. Its test,
# bench/harness/tests/test_audit_own_code.py, runs under `make bench-selftest`.
.PHONY: audit-own-code
## examples: Build the C and Go example programs against the published interface and run each one whose model is fetched
examples: build
	mkdir -p build/examples
	$(call LINK_METALLIB,build/examples)
	clang -std=c11 -Wall -Wextra -Werror -mmacosx-version-min=27.0 -I runtime/include examples/c/embed.c target/release/libasirl.a $(ASIRL_LINK_LIBS) -o build/examples/embed-c
	clang -std=c11 -Wall -Wextra -Werror -mmacosx-version-min=27.0 -I runtime/include examples/c/labels.c target/release/libasirl.a $(ASIRL_LINK_LIBS) -o build/examples/labels-c
	rm -f build/examples/embed-go && cd examples/go/embed && $(GO_ENV) go build -o $(CURDIR)/build/examples/embed-go .
	rm -f build/examples/labels-go && cd examples/go/labels && $(GO_ENV) go build -o $(CURDIR)/build/examples/labels-go .
	clang -std=c11 -Wall -Wextra -Werror -mmacosx-version-min=27.0 -I runtime/include examples/c/generate.c target/release/libasirl.a $(ASIRL_LINK_LIBS) -o build/examples/generate-c
	rm -f build/examples/generate-go && cd examples/go/generate && $(GO_ENV) go build -o $(CURDIR)/build/examples/generate-go .
	$(call RUN_EXAMPLE,embed-c,$(EXAMPLE_EMBED_MODEL))
	$(call RUN_EXAMPLE,embed-go,$(EXAMPLE_EMBED_MODEL))
	$(call RUN_EXAMPLE,labels-c,$(EXAMPLE_TOKENS_MODEL))
	$(call RUN_EXAMPLE,labels-go,$(EXAMPLE_TOKENS_MODEL))
	$(call RUN_EXAMPLE,labels-c,$(EXAMPLE_PAIRS_MODEL))
	$(call RUN_EXAMPLE,labels-go,$(EXAMPLE_PAIRS_MODEL))
	$(call RUN_GENERATE_EXAMPLE,generate-c,$(EXAMPLE_GENERATE_MODEL))
	$(call RUN_GENERATE_EXAMPLE,generate-go,$(EXAMPLE_GENERATE_MODEL))
# The C examples (examples/c/embed.c, examples/c/labels.c) are compiled with
# the system clang for macOS 27.0 against runtime/include/asirl.h and linked
# with the system linker against the static library and what its
# native-static-libs line asks for, which `make audit-own-code` reads: the
# frameworks, the mlx-c archives and the libraries those need. The Go
# examples (examples/go/embed, examples/go/labels) use the Go package
# go/asirl, whose cgo directives name the same archives and frameworks. Each
# loads a model from a path argument:
#     build/examples/embed-c models/all-MiniLM-L6-v2 "A sentence."
#     build/examples/labels-go models/sat-3l-sm "Ein Satz. Und noch einer."
# After the build the target runs each program on its model (plan step 42):
# the embedding examples on the first embedder, the label examples on the
# sentence-boundary model and on the zero-shot classifier, and a program
# whose model is not fetched under models/ is skipped with a line saying so.
# The generation examples (examples/c/generate.c, examples/go/generate, plan
# step 53) stream a reply on the 9B with build/asirl-cache/ as the cache
# directory, and run only where the 9B is fetched and its routed cached file
# lies there: a load that found none would build it, minutes and about
# 6 GiB, which `make configurations PROJECT=asirl MODEL=qwen3.5-9b` does.
# A Go binary is removed before its build, because the Go build cache does
# not read the archive's content: with the output in place a rebuilt
# libasirl.a would not be linked again. The shader library is linked beside
# the four programs, so that a program run over MLX finds it.
ASIRL_LINK_LIBS = -lobjc -framework Foundation -framework Metal -L$(CURDIR)/bench/vendor/mlx-c/build -lmlxc -lmlx -ljaccl -lgguflib -L$(CURDIR)/bench/vendor/llama.cpp/install-lib/lib -lllama -lggml -lggml-base -lggml-cpu -lggml-blas -lggml-metal -framework Accelerate -lc++
EXAMPLE_EMBED_MODEL = all-MiniLM-L6-v2
EXAMPLE_TOKENS_MODEL = sat-3l-sm
EXAMPLE_PAIRS_MODEL = bge-m3-zeroshot-v2.0-c
EXAMPLE_GENERATE_MODEL = qwen3.5-9b
ASIRL_CACHE_DIR = build/asirl-cache
# Run example $(1) on models/$(2) when that model is fetched, else say so.
RUN_EXAMPLE = @if [ -f models/$(2)/config.json ]; then echo "build/examples/$(1) models/$(2)"; build/examples/$(1) models/$(2) || exit 1; else echo "build/examples/$(1): skipped, models/$(2) is not fetched"; fi
# Run generation example $(1) on models/$(2) when that model is fetched and
# a cached file of it lies in the cache directory, else say so.
RUN_GENERATE_EXAMPLE = @if [ -f models/$(2)/config.json ] && ls $(ASIRL_CACHE_DIR)/$(2)-* >/dev/null 2>&1; then echo "build/examples/$(1) models/$(2) $(ASIRL_CACHE_DIR)"; build/examples/$(1) models/$(2) $(ASIRL_CACHE_DIR) || exit 1; else echo "build/examples/$(1): skipped, models/$(2) is not fetched or has no cached file in $(ASIRL_CACHE_DIR)"; fi
.PHONY: examples
## test-go: Run the tests of the Go package with the module proxy switched off
test-go: build
	cd go/asirl && $(GO_ENV) go vet ./... && ASIRL_MODELS=$(CURDIR)/models $(GO_ENV) go test ./...
# go/asirl/asirl_test.go loads all-MiniLM-L6-v2, sat-3l-sm and
# bge-m3-zeroshot-v2.0-c under ASIRL_MODELS when they are fetched, and
# walks every model of CLOSENESS_ENCODERS through the package (plan step
# 42), skipping a model that is not fetched by name; the error-path tests
# over scratch files run without a model. go/asirl/generate_test.go (plan
# step 53) loads the two generative models with build/asirl-cache/ as the
# cache directory, skipping one that is not fetched or has no cached file
# there, and tests every control of the generation on the 9B. GO_ENV keeps the module proxy off
# (the package requires nothing), the build cache inside the tree and the
# toolchain local.
GO_ENV = GOCACHE=$(CURDIR)/build/go-cache GOFLAGS=-mod=mod GOPROXY=off GOTOOLCHAIN=local GOENV=off
.PHONY: test-go
## unicode-tables: Regenerate the Unicode lookup tables from the Unicode Character Database files
unicode-tables:
	cargo run --release --offline -p unicode-gen -- category --ucd data/ucd/8.0.0 --out runtime/src/unicode/tables_category.rs
	cargo run --release --offline -p unicode-gen -- white-space --ucd data/ucd/17.0.0 --out runtime/src/unicode/tables_white_space.rs
	cargo run --release --offline -p unicode-gen -- decomposition --ucd data/ucd/9.0.0 --out runtime/src/unicode/tables_decomposition.rs
	cargo run --release --offline -p unicode-gen -- grapheme --ucd data/ucd/17.0.0 --out runtime/src/unicode/tables_grapheme.rs
	cargo run --release --offline -p unicode-gen -- composition --ucd data/ucd/9.0.0 --out runtime/src/unicode/tables_composition.rs
	cargo run --release --offline -p unicode-gen -- category --ucd data/ucd/16.0.0 --out runtime/src/unicode/tables_category_regex.rs
# One table per Unicode version its reference component uses (plan steps 28,
# 33, 39 and 40; the header of runtime/src/unicode/mod.rs says how each version
# was established): the general category from 8.0.0, the White_Space property
# from 17.0.0, the canonical decompositions and combining classes from 9.0.0,
# the grapheme cluster properties from 17.0.0, the primary composites and the
# NFC quick check from 9.0.0, and the general category again from 16.0.0 for
# the character classes of the split pattern. The inputs lie under
# data/ucd/<version>/ with a README each; the generated files are committed,
# and `git diff --exit-code runtime/src/unicode` after this target proves
# they match the inputs.
.PHONY: unicode-tables

##@ Checks against the reference records (need the downloaded models)
## tok-check: Compare token ids with the reference tokenizer's for every text of the check set (MODEL)
tok-check:
	@test -n "$(MODEL)" || { echo "MODEL is required: a model directory under models/, for example all-MiniLM-L6-v2" >&2; exit 2; }
	ASIRL_MODELS=models ASIRL_TOK_MODEL=$(MODEL) cargo test --offline --test tok_exact -- --ignored --nocapture
# Reads models/<MODEL>/tokenizer.json with the runtime's tokenizer and
# compares, for every text of bench/reference/<MODEL>/tokenizer.json (plan
# step 10), the ids and the normalised form with the record's; for a
# byte-level decoder also the decoded text, all at once and piece by piece,
# with bench/reference/<MODEL>/decoded.json where the model has one. The
# test prints the count of texts compared and differing, and names the
# first differing text. The rule knows no model: steps 34, 40 and 46 run
# it for theirs as it stands.
.PHONY: tok-check
## gguf-check: Convert Qwen3-Embedding-0.6B and Ministral 3 14B to GGUF and compare them with the Python converter's and llama-quantize's files, key for key and tensor for tensor
gguf-check:
	cargo test --offline --release --test gguf -- --ignored --nocapture
# The ignored part of runtime/tests/gguf.rs (plan step 10) needs
# models/Qwen3-Embedding-0.6B and bench/vendor/gguf/Qwen3-Embedding-0.6B-f16.gguf,
# the file convert_hf_to_gguf.py wrote at the pinned llama.cpp commit. It
# converts the model through the cache module into a scratch directory under
# the system's temporary directory, loads it again (a hit), and compares:
# every metadata key with its value, the expected differences listed (the
# general.* provenance keys and the asirl.* stamp), and every tensor's name,
# shape, type and bytes. It also reports the SHA-256 throughput over the
# model's weight file and the projection to the 9B's 17 GB. The writer's
# unit tests (runtime/src/gguf/mod.rs, a synthetic file read back) and
# runtime/tests/cache.rs (the cache's properties, over a synthetic format in
# scratch directories) need no model and run under `make test`. The two
# tests of mistral3 (layer plan step 22) need models/ministral-3-14b and
# bench/vendor/gguf/ministral-3-14b-{q8_0,q5_k_m}.gguf, the files
# llama-quantize wrote from the Python converter's bf16 file: q8_0 is built
# through the load into build/asirl-cache (14 GB on a miss, the file the
# next-token check hits) and scores a short prompt over the decoder path,
# q5_k_m is converted tensor by tensor in memory; each prints every type's
# equality with llama-quantize's (all must hold) and the share of
# byte-equal tensors, each differing tensor listed.
.PHONY: gguf-check
## template-check: Compare rendered chat prompts with the reference's, character for character (MODEL)
template-check:
	@test -n "$(MODEL)" || { echo "MODEL is required: a generative model directory under models/, for example qwen3.5-9b" >&2; exit 2; }
	ASIRL_MODELS=models ASIRL_TEMPLATE_MODEL=$(MODEL) cargo test --offline --test template_exact -- --ignored --nocapture
# Reads models/<MODEL>/chat_template.jinja with the runtime's template
# interpreter (plan steps 47 and 48) and renders every conversation of
# bench/reference/<MODEL>/chat.json (plan step 11) from the record's own
# messages, template_vars, add_generation_prompt and the special tokens the
# reference passed; each prompt must equal the record's character for
# character. The test prints the count of conversations compared and
# identical, and names the first differing one with the offset.
.PHONY: template-check
## nvfp4-check: Compare the nvfp4 tensors of asirl's cached MLX file with Ollama's reference file, block for block, on the CPU, and write the record under bench/results/nvfp4-check/ (MODEL)
nvfp4-check:
	@test -n "$(MODEL)" || { echo "MODEL is required: a model with a [models.ollama] table in bench/models.toml, for example qwen3.5-9b" >&2; exit 2; }
	bench/.venv/bin/python -B -m bench.tools.nvfp4_check --model $(MODEL)
# Spec C5.8 (companion plan 261116-1028, step 26): in each nvfp4 tensor at
# least 99.97 percent of the blocks of 16 carry the reference's scale and all
# 16 codes, and every global scale is bit-equal. Reads the cached file
# build/asirl-cache/<MODEL>-nvfp4mo_mxfp8-<hex>.safetensors, which the
# runtime builds (asirl::model::mlx_cached_file), and the reference in
# Ollama's store ($OLLAMA_MODELS or ~/.ollama/models) in place, each blob it
# compares checked against its digest; it fetches and writes nothing there.
# Numpy under bench/.venv (`make venv`), no GPU. Exits 1 on the verdict
# fail, 2 when it cannot compare; bench/tools/nvfp4_check.py's header has
# the record's fields. The runtime reads none of this.
.PHONY: nvfp4-check
## next-token-check: Hold the most likely next token to the harness's run of the same configuration and to the original (MODEL, optional BACKEND)
next-token-check:
	@test -n "$(MODEL)" || { echo "MODEL is required: a generative model directory under models/, for example qwen3.5-9b" >&2; exit 2; }
	$(call LINK_METALLIB,target/release/deps)
	ASIRL_MODELS=models ASIRL_MODEL=$(MODEL) ASIRL_CACHE_DIR=build/asirl-cache ASIRL_NEXT_TOKEN_PICKS=build/next-token/$(MODEL).json ASIRL_NEXT_TOKEN_BACKEND=$(BACKEND) cargo test --offline --release --test next_token -- --ignored --nocapture
	python3 -B -m bench.harness.next_token build/next-token/$(MODEL).json
# Layer plan steps 21's and 22's engineering check, not the C7 criterion
# (revision of 2026-11-25): runtime/tests/next_token.rs loads models/<MODEL>
# over the backend of its routing entry, MLX or llama.cpp, from its cached
# quantised file in build/asirl-cache (built on a miss,
# the build's seconds and bytes printed), feeds every prompt of
# bench/reference/<MODEL>/generation.json with its reference continuation
# (teacher forcing) through the decoder's prompt call and writes the most
# likely tokens to build/next-token/<MODEL>.json. bench/harness/next_token.py
# then holds them to two bars and fails where either fails: (a) the
# harness's tokens over the same quantised configuration (mlx_lm's for mlx,
# the llama.cpp comparison runner's for llamacpp), from the raw results of
# the newest closeness record of <backend> <configuration> measured on this machine,
# at 99 percent of the continuation positions or more; (b) the original's at
# no fewer positions than the model's P54 bar of closeness_generation.py.
# The reference's bf16 tie positions are counted apart under both. The
# configuration is the routing entry of the device's chip class; BACKEND=<b>
# takes the first entry of this class, then of the other, that names <b>,
# the other class's by the load option backend (the 14B's mlx entry on an
# M2-class machine, BACKEND=mlx); the test prints which.
.PHONY: next-token-check
## closeness: Run the closeness test against the uncompressed original (MODEL or PART)
closeness:
	@test -n "$(CLOSENESS_MODELS)" || { echo "MODEL=<name> or PART=encoders is required: a model directory under models/, for example all-MiniLM-L6-v2, or the encoder models brought up so far" >&2; exit 2; }
	$(call LINK_METALLIB,target/release/deps)
	@for m in $(CLOSENESS_MODELS); do echo "closeness $$m: the layer test, then the check set"; ASIRL_MODELS=models ASIRL_MODEL=$$m cargo test --offline --release --test layers_exact -- --ignored --nocapture || exit 1; ASIRL_MODELS=models ASIRL_MODEL=$$m cargo test --offline --release --test closeness -- --ignored --nocapture every_text || exit 1; done
# The runtime's bring-up test (plan step 30), which records nothing; the
# harness's `configurations` target writes the closeness record later. Per
# model, two ignored tests in release (the GPU work is the same in debug,
# the tokenisation is not): runtime/tests/layers_exact.rs compares the
# hidden state after the embedding and after each layer with the step-10
# record for three texts and names the first deviating layer;
# runtime/tests/closeness.rs embeds the full check set and holds every
# cosine against the reference vector to the 0.999 of the spec's C7. The
# filter `every_text` keeps the wall-time measurement of the same file out
# of the target; its header says how to run it. From step 37 the test reads
# the record's kind and holds a label model to the token-label or pair-label
# bar of C7 in the same way. PART=encoders takes every encoder model brought
# up so far, the list below, which the steps that bring up a model extend.
# Each model runs over its routed backend, the routing entry of the device's
# chip class (layer plan step 14; no variable chooses a backend), with the
# shader library linked beside the test binaries: where the route names MLX
# (runtime/src/mlx/encoder_bert_mlx.rs) the layer test reports its
# per-level maxima without gating and gates on the own path as before, and
# the check set gates on C7 through the routed backend.
CLOSENESS_ENCODERS = all-MiniLM-L6-v2 bge-small-en-v1.5 multilingual-e5-base bge-m3 sat-3l-sm xlm-roberta-base-mapa_coarse-ner bge-m3-zeroshot-v2.0-c snowflake-arctic-embed-m-v2.0 Qwen3-Embedding-0.6B
CLOSENESS_MODELS = $(if $(MODEL),$(MODEL),$(if $(filter encoders,$(PART)),$(CLOSENESS_ENCODERS)))
.PHONY: closeness

##@ Measurement harness (bench/)
## bench-selftest: Run the harness's own tests against a fake adapter
bench-selftest:
	python3 -B -m unittest discover -s bench/harness/tests -t .
# -B: the run leaves no bytecode cache in the tree.
.PHONY: bench-selftest

## venv: Build the harness's Python environment in bench/.venv from the lock file
venv:
	@test -x bench/.venv/bin/python || $(HARNESS_UV) venv --python 3.11 bench/.venv
	$(HARNESS_UV) pip sync --python bench/.venv/bin/python --require-hashes bench/harness/requirements.lock
# The rule has no stamp file: `pip sync` compares the environment with the lock
# file on every run, installs what is missing, removes what the lock file does
# not name, and changes nothing when the two agree.
# The settings keep every write inside the tree and every package as locked:
# the wheel cache lies in bench/.uv-cache, no uv configuration outside the tree
# is read, and uv uses a Python 3.11 that is already installed and never
# downloads one. --require-hashes refuses a package whose hash the lock file
# does not hold.
HARNESS_UV = UV_CACHE_DIR=bench/.uv-cache UV_NO_CONFIG=1 UV_NO_MANAGED_PYTHON=1 UV_PYTHON_DOWNLOADS=never uv
.PHONY: venv
## fetch-models: Download the original models named in the manifest into models/ and the source pages into bench/vendor/eurlex/
fetch-models:
	python3 -u -B -m bench.tools.fetch_models $(if $(MODEL),--model $(MODEL))
# Resumable: a rerun fetches what is missing or incomplete and nothing else.
.PHONY: fetch-models
## verify-models: Verify every manifest file by size and hash (SHA-256 or git blob id), the files under a root in place, and the source pages
verify-models:
	python3 -B -m bench.tools.fetch_models --verify $(if $(MODEL),--model $(MODEL))
.PHONY: verify-models
## request-sets: Build the request files and facts files from bench/requests/sets.toml (MODEL)
request-sets:
	bench/.venv/bin/python -B -m bench.tools.request_sets build $(if $(MODEL),--model $(MODEL))
.PHONY: request-sets
## request-sets-selftest: Run the tests under bench/tools/tests/: the downloader, the request-set tool and the reference runners
request-sets-selftest:
	bench/.venv/bin/python -B -m unittest discover -s bench/tools/tests -t .
.PHONY: request-sets-selftest
## reference: Record the results of the publishers' reference implementations (PART)
reference:
	$(REFERENCE_PART_CHECK)
	@for runner in $(REFERENCE_RUNNERS_$(PART)); do echo "bench/.venv/bin/python -B -m bench.tools.reference.$$runner $(if $(MODEL),--model $(MODEL))"; bench/.venv/bin/python -B -m bench.tools.reference.$$runner $(if $(MODEL),--model $(MODEL)) || exit 1; done
# PART=encoders runs the tokenizer runner and the encoder runner (plan step
# 10); PART=generation runs the chat runner and the generation runner (step
# 11). The tokenizer runner records every model's tokenizer, the generative
# ones included, because their records belong to the encoder part as well.
# MODEL=<name> restricts the runners to one model. Resumable: a model whose
# records are complete and hashed is skipped, and the generation runner takes
# an interrupted model up at the prompt it stopped at; the runners' --force
# writes a model again. The runners switch the network off and keep the
# Hugging Face home at bench/vendor/hf-home (bench/tools/reference/__init__.py).
.PHONY: reference
## reference-check: Rerun a sample of the reference records and compare (PART)
reference-check:
	$(REFERENCE_PART_CHECK)
	@for runner in $(REFERENCE_CHECKS_$(PART)); do echo "bench/.venv/bin/python -B -m bench.tools.reference.$$runner --check $(if $(MODEL),--model $(MODEL))"; bench/.venv/bin/python -B -m bench.tools.reference.$$runner --check $(if $(MODEL),--model $(MODEL)) || exit 1; done
# Encoders: reruns the three hidden-state texts of every complete model and
# compares vectors, labels, probabilities and hidden states with the records.
# Generation: renders every chat conversation again, and reruns one prompt per
# model for a shorter continuation and compares the most likely tokens.
.PHONY: reference-check
REFERENCE_RUNNERS_encoders = tokenizers encoders
REFERENCE_RUNNERS_generation = chat generation
REFERENCE_CHECKS_encoders = encoders
REFERENCE_CHECKS_generation = chat generation
REFERENCE_PART_CHECK = @test -n "$(REFERENCE_RUNNERS_$(PART))" || { echo "PART must be encoders or generation" >&2; exit 2; }
## ort-go: Build the ONNX Runtime runner bench/ort-go into build/ort-go/ against the modules and libraries vendored under bench/vendor/
ort-go: bench/vendor/ort/libtokenizers.a bench/vendor/ort/onnxruntime_arm64.dylib
	mkdir -p build/ort-go && cd bench/ort-go && $(ORT_GO_ENV) go build -o $(CURDIR)/build/ort-go/ort-runner .
# The two Go modules (yalue/onnxruntime_go v1.28.0, daulet/tokenizers v1.27.0)
# are downloaded into bench/vendor/go-mod, the build cache lies in
# bench/vendor/go-cache and the sumdb cache in bench/vendor/go-path, so Go
# writes nothing outside the tree. The ONNX Runtime library is the one the Go
# module bundles (1.25.0) and the tokenizers archive is the release asset of
# the pinned version; both are checked against ax-k2-1's pins before use.
ORT_GO_ENV = GOMODCACHE=$(CURDIR)/bench/vendor/go-mod GOCACHE=$(CURDIR)/bench/vendor/go-cache GOPATH=$(CURDIR)/bench/vendor/go-path GOFLAGS=-mod=mod GOTOOLCHAIN=local GOENV=off CGO_LDFLAGS=-L$(CURDIR)/bench/vendor/ort
ORT_TOKENIZERS_TGZ_URL = https://github.com/daulet/tokenizers/releases/download/v1.27.0/libtokenizers.darwin-arm64.tar.gz
ORT_TOKENIZERS_TGZ_SHA256 = fb84b8b2e349a5952767ffe80ccd862fc44084de47f3b0cc3f0b7c9d4e649cf7
ORT_TOKENIZERS_A_SHA256 = c91ae814afb8fe4f000099972208f60c3aa2d13899a7cd5a31fee2e9e2efbac7
ORT_LIBRARY_SHA256 = 2475226c9bc2c5dde0204e0db3c79fa0c03dca0cfcf2b22469da4c0a6c145f08
bench/vendor/ort/libtokenizers.a:
	mkdir -p bench/vendor/ort && curl -sSL -o bench/vendor/ort/libtokenizers.darwin-arm64.tar.gz $(ORT_TOKENIZERS_TGZ_URL) && echo "$(ORT_TOKENIZERS_TGZ_SHA256)  bench/vendor/ort/libtokenizers.darwin-arm64.tar.gz" | shasum -a 256 -c - && tar xzf bench/vendor/ort/libtokenizers.darwin-arm64.tar.gz -C bench/vendor/ort && echo "$(ORT_TOKENIZERS_A_SHA256)  $@" | shasum -a 256 -c -
bench/vendor/ort/onnxruntime_arm64.dylib:
	mkdir -p bench/vendor/ort && cd bench/ort-go && $(ORT_GO_ENV) go mod download && cp $(CURDIR)/bench/vendor/go-mod/github.com/yalue/onnxruntime_go@v1.28.0/test_data/onnxruntime_arm64.dylib $(CURDIR)/$@ && chmod u+w $(CURDIR)/$@ && echo "$(ORT_LIBRARY_SHA256)  $(CURDIR)/$@" | shasum -a 256 -c - || { rm -f $(CURDIR)/$@; exit 1; }
# The library's rule runs in bench/ort-go, so every path it names is
# absolute: the hash check named the relative $@ there until companion plan
# 261116-2028 step 34 and failed on a fresh machine (issue 261120-1945). A
# failing step removes the file, so a second `make ort-go` never takes an
# unchecked library as built; the rule removes it itself rather than the
# whole file setting .DELETE_ON_ERROR, which would reach every file target.
.PHONY: ort-go
## llamacpp: Clone llama.cpp at the pin of runtime/foreign-libraries.json into bench/vendor/llama.cpp, build the comparison build with Metal, the runner bench/llamacpp and the GGUF files under bench/vendor/gguf/ (plan steps 14, 15), and the library build for the list's deployment target and the ceiling of its cpu_targets (apple-m2, never the build machine) into install-lib/ with its build record under bench/results/llamacpp-build/ (layer plan step 6; plan step 28 of the second companion)
llamacpp:
	bench/tools/build_llamacpp.sh
# Every step is skipped when its result is there: the checkout at the pinned
# commit, the comparison build's static libraries installed under
# bench/vendor/llama.cpp/install, llama-quantize and the common library in the
# checkout's build tree, the runner, one GGUF file per encoder model and
# output type, per generative model the bf16 file and the ladder
# llama-quantize builds from it (plan step 15: q8_0 and q4_k_m), and the
# library build the shipped runtime links: build-lib/ installed to
# install-lib/, static, Metal with the embedded library, without the common
# library and the tools, for the list's deployment target, with the stamp
# naming its commit and target. A library tree built otherwise is removed and
# built anew; its record carries the minos of every archive member, and the
# script writes a record with status failed, and exits 1, when the build
# fails or a member carries another minos. The script's header names the
# pins it reads, the components it checks and the two directories it stages
# before converting. Needs the harness environment of `make venv` for the
# converter.
.PHONY: llamacpp
## mlxc: Clone mlx-c at the pin of runtime/foreign-libraries.json into bench/vendor/mlx-c, build it with MLX in release for the list's deployment target without a chosen metallib path, and write the build record under bench/results/mlxc-build/ (layer plan step 5)
mlxc:
	bench/tools/build_mlxc.sh
# Every step is skipped when its result is there: the checkout at the pinned
# commit and the release build (libmlxc.a, libmlx.a and mlx.metallib under
# bench/vendor/mlx-c/build/, with the stamp naming its commits, target and
# configuration). A tree configured otherwise is removed and built anew. The
# record carries the deployment target, the minos of every archive member,
# the metallib's size and the compiled-in default metallib path; the script
# writes a record with status failed, and exits 1, when the build fails or a
# member carries another minos. The record also states the CPU target the
# archives' CPU code was compiled for, read from the tree's
# compile_commands.json, and is failed when a command names the build
# machine. The stamp is written only after a built record is on disk, so a
# failed record leaves the tree to be built anew. One record per build; a
# run that builds nothing writes none, and `bench/tools/build_mlxc.sh
# record` records the tree that is there without building. The script's
# header names the pins it reads, the version check against the harness's
# wheel, how the configure options reach MLX and the tools it needs, the
# Metal compiler of Xcode among them. The runtime links these archives
# (runtime/build.rs).
.PHONY: mlxc
## foreign-bundle: Pack the archives runtime/foreign-libraries.json lists, mlx.metallib, the headers the runtime declares against and both build stamps into build/asirl-foreign-<hex>.tar and write the bundle record under bench/results/foreign-bundle/
foreign-bundle:
	python3 -B -m bench.tools.foreign_bundle pack
# Companion plan 261116-2028, step 31 (bench/tools/foreign_bundle.py, whose
# header states what the bundle holds). Run on the M2 Max, the machine that
# builds the foreign archives (`make mlxc`, `make llamacpp`): every file is
# checked against the newest build record it came from, the tar is
# deterministic and named by its SHA-256, and the record names every file's
# path, size and SHA-256, the build records and the list's SHA-256. A run
# whose tar and list both equal the newest record's writes no record; the
# same tar under a changed list gets a new record. The tar lies under
# build/, which git ignores.
.PHONY: foreign-bundle
## foreign-unpack: Place the files of a bundle at their build directories after checking the tar against the newest bundle record (BUNDLE)
foreign-unpack:
	@test -n "$(BUNDLE)" || { echo "BUNDLE is required: the tar make foreign-bundle made, for example build/asirl-foreign-<hex>.tar" >&2; exit 2; }
	python3 -B -m bench.tools.foreign_bundle unpack --bundle $(BUNDLE)
# Run on the M3 Max, after `make llamacpp-comparison` has cloned llama.cpp
# (a clone refuses a directory that already holds files). Refuses a tar
# whose SHA-256, files, sizes or hashes differ from the newest bundle
# record, or that was made under another runtime/foreign-libraries.json,
# before it writes anything; then writes each file whose bytes differ at its
# path inside the listed checkouts and touches no other path.
.PHONY: foreign-unpack
## llamacpp-comparison: Run the comparison-project steps of bench/tools/build_llamacpp.sh (clone build tools runner convert ladder), never the library build
llamacpp-comparison:
	@for step in clone build tools runner convert ladder; do echo "bench/tools/build_llamacpp.sh $$step"; bench/tools/build_llamacpp.sh $$step || exit 1; done
# The second measurement machine builds llama.cpp as the comparison project
# in its own configuration, as the M2 Max does, and takes the library build
# the shipped runtime links from the bundle (`make foreign-unpack`), never
# from a build of its own. Needs the harness environment of `make venv` and
# the models of `make fetch-models` for the converter.
.PHONY: llamacpp-comparison
## setup-check: Check that this machine is set up as a measurement machine and write the setup-check record under bench/results/setup-check/ (COMMIT; LOAD_MAX)
setup-check: asirl-go
	$(LOAD_MAX_ENV) python3 -B -m bench.harness.setup_check $(if $(COMMIT),--commit $(COMMIT))
# Companion plan 261116-2028, step 31 (bench/harness/setup_check.py, whose
# header names every check): git HEAD and the tree, the Rust toolchain,
# Xcode's SDK and the macOS version, the venv against the lock, the models
# (as `make verify-models`), the frozen sets, the comparison projects'
# versions, the foreign files against the newest bundle record, the chip
# class the runtime reports through the runner's `info`, the free disk, and
# from step 34 on the one-minute load under the machine check's bar
# (LOAD_MAX), read through the checked machine reading; the Go and uv
# versions are recorded and not held.
# The runner is built first against the current library. COMMIT=<sha> is
# the form for a session of record: HEAD must be that commit and nothing
# may be uncommitted. `python3 -B -m bench.harness.setup_check --check
# bench/results/setup-check` checks the records.
.PHONY: setup-check
## asirl-go: Build the timing runner bench/asirl-go into build/asirl-go/ against the Go package and the runtime library
asirl-go: build
	$(call LINK_METALLIB,build/asirl-go)
	rm -f build/asirl-go/asirl-runner && cd bench/asirl-go && $(GO_ENV) go build -o $(CURDIR)/build/asirl-go/asirl-runner .
# The runner uses the Go package go/asirl alone (plan step 31, "asirl as a
# project of the harness"); the adapter bench/harness/adapters/asirl.py
# starts it as its child. It depends on `build` so that the archive it links
# is the current one, and the binary is removed first for the reason the
# `examples` rule states. The shader library is linked beside the runner,
# where the MLX path of a load it makes looks for it.
.PHONY: asirl-go
# The ONNX Runtime and llama.cpp runners are built first when PROJECT names
# their project or every project; asirl's runner when PROJECT names asirl
# (`configurations` requires PROJECT, and `baseline` times the comparison
# projects alone; `compare` names asirl-go outright, because it times asirl
# in every run). Make expands a prerequisite list when it reads the rule, so
# the variables stand above the rules that use them.
ORT_RUNNER_NEEDED = $(if $(if $(PROJECT),$(filter ort,$(PROJECT)),ort),ort-go)
LLAMACPP_RUNNER_NEEDED = $(if $(if $(PROJECT),$(filter llamacpp,$(PROJECT)),llamacpp),llamacpp)
ASIRL_RUNNER_NEEDED = $(if $(filter asirl,$(PROJECT)),asirl-go)
## configurations: Measure the closeness of a project's candidates, screen them and select what the protocol times (PROJECT; MODEL or PART; CANDIDATE; LOAD_MAX)
configurations: $(ORT_RUNNER_NEEDED) $(LLAMACPP_RUNNER_NEEDED) $(ASIRL_RUNNER_NEEDED)
	@test -n "$(PROJECT)" || { echo "PROJECT is required" >&2; exit 2; }
	$(LOAD_MAX_ENV) python3 -B -m bench.harness.configurations --project $(PROJECT) $(if $(MODEL),--model $(MODEL)) $(if $(PART),--part $(PART)) $(foreach name,$(CANDIDATE),--candidate $(name))
# Writes one closeness record per candidate to bench/results/closeness/ and,
# for a project with candidates, the selection record to
# bench/results/selection/; the raw results go to build/closeness-raw/.
# LOAD_MAX=<bar> sets the load bar of the machine check for this run.
# PROJECT=asirl measures the runtime through bench/asirl-go, built first
# against the current library, in its one candidate: the routing entry's
# <backend>-<weights> for the chip class the runner reports (layer plan
# step 14).
.PHONY: configurations
## baseline: Time the comparison projects under the measurement protocol (PROJECT, PART, DRY, LOAD_MAX)
baseline: $(ORT_RUNNER_NEEDED) $(LLAMACPP_RUNNER_NEEDED)
	$(LOAD_MAX_ENV) python3 -B -m bench.harness.protocol --out $(if $(DRY),bench/results/dry,bench/results/baseline) $(if $(PROJECT),--project $(PROJECT)) $(if $(MODEL),--model $(MODEL)) $(if $(PART),--part $(PART)) $(if $(DRY),--dry)
# A full run writes to bench/results/baseline/, a dry run (DRY=1) to
# bench/results/dry/, so that the first directory holds the records of full
# sessions only. The runner reads the newest selection record of each project
# and model under bench/results/selection/. LOAD_MAX=<bar> sets the load bar
# of the machine check for this run.
.PHONY: baseline
# The load bar of the machine check (bench/harness/machine.py): 3.0 by default
# by the user's ruling of 2026-11-10, where the report had 1.0. LOAD_MAX=<bar>
# passes another bar through the environment variable the harness reads.
LOAD_MAX_ENV = $(if $(LOAD_MAX),ASIRL_BENCH_LOAD_MAX=$(LOAD_MAX))
## ollama-serve: Restart the local Ollama server with the settings of ax-k2-1's class local-32gb, OLLAMA_CONTEXT_LENGTH=32768 and no other variable (plan step 13)
ollama-serve:
	$(OLLAMA_STOP)
	mkdir -p build/ollama && (nohup env $(OLLAMA_UNSET) OLLAMA_CONTEXT_LENGTH=$(OLLAMA_CONTEXT_LENGTH) ollama serve >> build/ollama/serve.log 2>&1 &) && $(OLLAMA_WAIT)
# Stops the server that listens on 127.0.0.1:11434 (SIGTERM, which unloads
# its runners), then starts `ollama serve` detached with every inherited
# OLLAMA_* variable removed and the one variable of the class set, so that
# the server binds the default address and runs with the class's context and
# nothing else. The log goes to build/ollama/serve.log, which git ignores.
# The subshell holds nothing but the background start, so the server is
# reparented to launchd at once; a `cd` inside it would leave the recipe's
# shell alive as the server's parent (tried on 2026-11-10).
# `make ollama-restore` puts the previous server back; the adapter
# bench/harness/adapters/ollama.py refuses a session when the loaded model does
# not report this context.
.PHONY: ollama-serve
## ollama-restore: Stop the benchmark server and start `ollama serve` again as it ran before (OLLAMA_RESTORE_ENV, OLLAMA_RESTORE_LOG)
ollama-restore:
	$(OLLAMA_STOP)
	mkdir -p $(dir $(OLLAMA_RESTORE_LOG)) && (nohup env $(OLLAMA_UNSET) $(OLLAMA_RESTORE_ENV) ollama serve >> $(OLLAMA_RESTORE_LOG) 2>&1 &) && $(OLLAMA_WAIT)
# The defaults are what the reference machine ran on 2026-11-10 before step 13:
# `ollama serve` detached by nohup with OLLAMA_HOST=127.0.0.1:11434 as its only
# OLLAMA_* variable, no launchd agent and no Homebrew service. Pass
# OLLAMA_RESTORE_ENV="VAR=value ..." and OLLAMA_RESTORE_LOG=<file> where a
# machine ran it differently; the server's previous environment is read with
# `ps eww -o command -p <pid>` and its log file with `lsof -p <pid> -d 1`.
.PHONY: ollama-restore
OLLAMA_CONTEXT_LENGTH = 32768
OLLAMA_RESTORE_ENV = OLLAMA_HOST=127.0.0.1:11434
OLLAMA_RESTORE_LOG = build/ollama/serve-restored.log
# Every OLLAMA_* variable of the inherited environment, as `-u` flags for env.
OLLAMA_UNSET = $$(env | sed -n 's/^\(OLLAMA_[A-Za-z0-9_]*\)=.*/-u \1/p' | tr '\n' ' ')
# Stop the server on the default address and wait until the port is free, at most 60 seconds.
OLLAMA_STOP = @pid=$$(lsof -nP -iTCP:11434 -sTCP:LISTEN -t | head -1); if [ -n "$$pid" ]; then echo "stopping ollama serve (pid $$pid, $$(ps eww -o command= -p $$pid | tr ' ' '\n' | grep '^OLLAMA_' | tr '\n' ' '))"; kill $$pid; i=0; while lsof -nP -iTCP:11434 -sTCP:LISTEN -t >/dev/null 2>&1; do i=$$((i+1)); [ $$i -lt 60 ] || { echo "the server did not stop within 60 seconds" >&2; exit 1; }; sleep 1; done; else echo "no server listens on 127.0.0.1:11434"; fi
# Wait until the new server answers, at most 60 seconds, then name it.
OLLAMA_WAIT = i=0; until curl -sf http://127.0.0.1:11434/api/version >/dev/null 2>&1; do i=$$((i+1)); [ $$i -lt 60 ] || { echo "the server did not answer within 60 seconds" >&2; exit 1; }; sleep 1; done; pid=$$(lsof -nP -iTCP:11434 -sTCP:LISTEN -t | head -1); echo "ollama serve pid $$pid, $$(curl -s http://127.0.0.1:11434/api/version), $$(ps eww -o command= -p $$pid | tr ' ' '\n' | grep '^OLLAMA_' | tr '\n' ' ')"
## baseline-check: Confirm that every pair of model and project shows, in each selected configuration, ten timed runs on a checked machine with the frozen request set and a closeness record that passes, or a "cannot meet token rule", "cannot run" or "does not take part" record (PART; MACHINE)
baseline-check:
	python3 -B -m bench.harness.baseline_check $(if $(PART),--part $(PART)) $(if $(MACHINE),--machine $(MACHINE))
# Reads bench/results/baseline/, bench/results/selection/ and
# bench/results/closeness/ and joins them by model, project and configuration
# (plan step 18). compare-check (step 32) calls the same module with the
# comparison directory and --must-be-timed asirl. Each machine with result
# records is checked against its own selection and closeness records and
# printed as its own block (companion plan 261116-2028, step 30); a record
# without a machine id is the M2 Max's. MACHINE=<id> checks that machine
# alone (`python3 -B -m bench.harness.machine --id` prints this one's).
.PHONY: baseline-check
## kernel-bench: Time a synthetic forward pass with random weights, a bound and not a comparison, or sweep the kernel variants (PART=encoders|variants)
kernel-bench:
	@test "$(PART)" = encoders -o "$(PART)" = variants || { echo "PART=encoders or PART=variants is required; the generation part was removed by layer plan step 15" >&2; exit 2; }
	@if [ "$(PART)" = variants ]; then machine=$$(python3 -B -m bench.harness.machine --id) || exit 1; session=$$(date -u +%Y%m%dT%H%M%SZ); previous=$$(ls bench/results/kernel-variants/$$machine/*.json 2>/dev/null | tail -n 1); echo "kernel-bench variants: bench/results/kernel-variants/$$machine/$$session.json$${previous:+, read beside $$previous}"; cargo run --release --offline -p kernel-bench -- --part variants --out bench/results/kernel-variants/$$machine/$$session.json $(if $(MODEL),--model $(MODEL)) --passes $(if $(PASSES),$(PASSES),10) --warm-up 2 $${previous:+--previous $$previous}; else cargo run --release --offline -p kernel-bench -- --part $(PART) --out bench/results/kernel-bounds/$(PART).json $(if $(MODEL),--model $(MODEL)) $(if $(PASSES),--passes $(PASSES)); fi
# PART=variants (companion plan 261116-2028, step 32; tools/kernel-bench,
# variants.rs) writes bench/results/kernel-variants/<machine id>/<session
# id>.json: per kernel with tunables (runtime/src/gpu/variants.rs), the M2
# defaults and every candidate of the kernel's sweep grid, run over the
# shapes of one layer of each own-capable encoder with random weights, ten
# timed passes after two warm-up passes by default, each candidate's median
# and spread, and its output held to the defaults' within the tolerance of
# runtime/tests/kernel_f16.rs. The candidates run interleaved and rotated,
# the defaults a candidate like any other (issue 261118-1735; the record's
# method.order), and the machine's newest earlier record is passed as
# --previous, so each kernel says whether that record's best survives or is
# not a finding (method.finding_rule). The machine id is
# `python3 -B -m bench.harness.machine --id`, the session id the UTC start.
# Writes bench/results/kernel-bounds/<PART>.json (plan step 23;
# tools/kernel-bench). PART=encoders writes two bounds per model, the fp32
# path's and the measured path's (the activation and weight types the
# runtime ships for the model, plan step 44), beside the fastest baseline
# median and the fastest comparison project of the newest interim session.
# The figure is a lower bound on asirl's time per request set, not a
# comparison: random weights, no tokenisation. Step 24's PART=generation,
# which timed the own decoding kernels, was removed with them by layer plan
# step 15; its record under bench/results/kernel-bounds/ stays as machine
# output. MODEL=<name> restricts the run to one model, PASSES=<n> sets the
# timed passes (five by default). The run takes no machine check; it
# records the load average and the power source.
.PHONY: kernel-bench
## compare: Run asirl and the comparison projects under the full protocol, one session per model, after asirl's closeness and selection run (MODEL or PART; DRY, LOAD_MAX)
compare: $(ORT_RUNNER_NEEDED) $(LLAMACPP_RUNNER_NEEDED) asirl-go
	@test -n "$(MODEL)$(PART)" || { echo "MODEL=<name> or PART=encoders|generation is required" >&2; exit 2; }
	$(LOAD_MAX_ENV) python3 -B -m bench.harness.compare $(if $(MODEL),--model $(MODEL)) $(if $(PART),--part $(PART)) $(if $(DRY),--dry)
# Plan step 32. Per model the command first runs `make configurations
# PROJECT=asirl MODEL=<m>` (bench/harness/configurations.py), so that asirl's
# closeness record and selection record belong to the build that is timed,
# then one session through the protocol runner over asirl and the four
# comparison projects, each in the configuration its newest selection record
# names. MODEL=<m> writes to bench/results/interim/, PART=<part> to
# bench/results/compare-<part>/, DRY=1 skips asirl's closeness run and writes
# a dry session to bench/results/dry/ as `baseline` does; the module header
# of bench/harness/compare.py states the three. Every runner is built first:
# PROJECT is not read here, since every project takes part, and asirl's
# runner is linked against the current library.
.PHONY: compare
## compare-check: Check the comparison records of one part: every model shows asirl timed in its selected configuration with a closeness record of the same build that passes, and the four comparison projects as baseline-check holds them, per machine (PART; MACHINE)
compare-check:
	@test -n "$(PART)" || { echo "PART is required: encoders or generation" >&2; exit 2; }
	python3 -B -m bench.harness.compare --check --part $(PART) $(if $(MACHINE),--machine $(MACHINE))
# Calls bench/harness/baseline_check.py over bench/results/compare-<PART>/
# with the projects asirl, ort, ollama, llamacpp and mlx and asirl as the
# project whose deciding record has to be timed; the directory and the
# project list are bench/harness/compare.py's, so that they are spelled once.
# One block per machine with records there, as baseline-check prints them;
# MACHINE=<id> checks one machine alone, for example apple-m3-max-128gb.
.PHONY: compare-check
## asirl-session: Time two or more of asirl's configurations of one model against each other in one session, with the lead test in both directions (MODEL, CONFIGURATIONS; MEASURE_CLOSENESS, LOAD_MAX)
asirl-session: asirl-go
	@test -n "$(MODEL)" || { echo "MODEL is required: a model by its name or directory, for example all-MiniLM-L6-v2" >&2; exit 2; }
	@test -n "$(CONFIGURATIONS)" || { echo "CONFIGURATIONS is required: two or more of asirl's configurations, separated by commas, for example own-f16,mlx-f16" >&2; exit 2; }
	$(LOAD_MAX_ENV) python3 -B -m bench.harness.asirl_session --model $(MODEL) --configurations $(CONFIGURATIONS) $(if $(MEASURE_CLOSENESS),--measure-closeness)
# Companion plan 261116-2028, step 30 (bench/harness/asirl_session.py). The
# protocol over asirl's configurations alone: the machine check, the
# warm-up, ten rounds with the configurations alternating, one session mode.
# Each configuration needs a passing closeness record of this machine and of
# the build that is timed (make configurations PROJECT=asirl MODEL=<m>, which
# measures the routed configuration alone); MEASURE_CLOSENESS=1 measures the
# closeness of every configuration named first and writes those records
# without a selection record, so the selection in force stays. The
# record goes to bench/results/asirl-sessions/<model>/<session id>.json with
# each configuration's median and spread and the lead test in both
# directions for each pair; `python3 -B -m bench.harness.asirl_session
# --check bench/results/asirl-sessions` checks it.
.PHONY: asirl-session
## variant-selection: On the M3 Max, select the Apple9 kernel variants that ship for one model, one asirl-only session per candidate by its share of the GPU time (MODEL; LOAD_MAX)
variant-selection: asirl-go
	@test -n "$(MODEL)" || { echo "MODEL is required: an own-capable encoder by its name or directory, for example all-MiniLM-L6-v2" >&2; exit 2; }
	$(call LINK_METALLIB,target/release/deps)
	$(LOAD_MAX_ENV) python3 -B -m bench.harness.variant_selection --model $(MODEL)
# Companion plan 261116-2028, step 34 (bench/harness/variant_selection.py,
# whose header states the procedure). It refuses to run unless the runner
# reports the chip class m3. The stage shares come from one timed pass with
# the M2 defaults (the ignored test stage_shares_of_one_timed_pass of
# runtime/tests/variants.rs, in release); then the closeness of own-f16 and
# of each extended set through asirl's adapter, written under
# bench/results/closeness/ without a selection record, and one session of
# the current set against the extended set per candidate under
# bench/results/asirl-sessions/. The record goes to
# bench/results/variant-selection/<model>/<session id>.json with the order,
# the shares, each session's verdict and the set that ships;
# `python3 -B -m bench.harness.variant_selection --check
# bench/results/variant-selection` checks it.
.PHONY: variant-selection
## routing-sessions: On the M3 Max, time asirl's configurations with model code per encoder in one asirl-only session and report the M3 class's candidate entry (PART=encoders; MODEL; LOAD_MAX)
routing-sessions: asirl-go
	@test "$(PART)" = encoders || { echo "PART=encoders is required" >&2; exit 2; }
	$(LOAD_MAX_ENV) python3 -B -m bench.harness.routing_sessions --part $(PART) $(if $(MODEL),--model $(MODEL))
# Companion plan 261116-2028, step 34 (bench/harness/routing_sessions.py).
# Per encoder: the configurations of the capability list with model code,
# the own path with the set the newest variant-selection record of this
# machine ships, a closeness record of each, and one session over those
# that pass under bench/results/asirl-sessions/; the lowest median is
# printed as the candidate entry, which step 36 writes. A model with one
# configuration is reported without a session. MODEL=<m> runs one encoder.
.PHONY: routing-sessions
## mem: Measure asirl's peak memory per model against the budgets of C8 and write the memory records (MODEL or PART; CONFIGURATIONS; LOAD_MAX)
mem: asirl-go
	@test -n "$(MODEL)$(PART)" || { echo "MODEL=<name> or PART=encoders is required" >&2; exit 2; }
	$(LOAD_MAX_ENV) python3 -B -m bench.harness.memory $(if $(MODEL),--model $(MODEL)) $(if $(PART),--part $(PART)) $(if $(CONFIGURATIONS),--configurations $(CONFIGURATIONS))
# Plan step 43. Per model one run through asirl's adapter on an idle machine
# behind the machine check: load, the frozen request set once as a warm-up
# and once more, unload; no protocol session. The record under
# bench/results/memory/<model>/<session>-asirl-<configuration>.json, one per
# configuration, carries both
# memory readings of the harness as peaks, the file term (the weight files
# asirl maps, summed), the ruled reading (footprint plus file term, the
# user's ruling 4.6 of 2026-11-12) against the 12 GiB and 5 GiB budgets of
# C8, and the estimate of runtime/src/weights/budget.rs beside it;
# bench/harness/memory.py defines the layout and `python3 -B -m
# bench.harness.memory --check bench/results/memory` checks the records.
# The runner is built first against the current library, as `compare` does.
# Without CONFIGURATIONS the run measures the adapter's one candidate, the
# routed configuration of the device's chip class (own-f16, mlx-f16 or
# llamacpp-f16); CONFIGURATIONS=a,b names the configurations instead, the
# one way to reach the measurement configurations the MLX cache rule was
# chosen from (mlx-f16-cache0x, -cache2x, -cache4x, mlx-f16-nocache), which
# no candidate list and so no selection names (issue 261117-2122).
.PHONY: mem
