# asima: build, test and measurement entry points.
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
	@echo '  PROJECT=ort|ollama|llamacpp|mlx   one comparison project'
	@echo '  DRY=1                             dry run'

## check: Run build, tests, lint, examples, Go tests and the own-code audit

##@ Runtime and interfaces
## build: Build the runtime library
## test: Run the runtime tests that need no model: units and GPU routines
## lint: Check formatting and run the linter with warnings as errors
## audit-own-code: Confirm that the runtime uses no third-party package and links only system libraries
## examples: Build the C and Go example programs against the published interface
## test-go: Run the tests of the Go package with the module proxy switched off
## unicode-tables: Regenerate the Unicode lookup tables from the Unicode Character Database files

##@ Checks against the reference records (need the downloaded models)
## tok-check: Compare token ids with the reference tokenizer's for every text of the check set (MODEL)
## template-check: Compare rendered chat prompts with the reference's, character for character (MODEL)
## next-token-check: Compare the most likely next token with the uncompressed original's (MODEL)
## closeness: Run the closeness test against the uncompressed original (MODEL or PART)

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
## baseline: Time the comparison projects under the measurement protocol (PROJECT, PART, DRY)
## baseline-check: Confirm that every pair of model and project has ten timed runs or a "cannot run" record
## kernel-bench: Time a synthetic forward pass with random weights, a bound and not a comparison (PART)
## compare: Run asima and the comparison projects under the full protocol in one session (MODEL or PART)
## compare-check: Check the comparison records of one part (PART)
## mem: Measure peak memory per model against the memory budget (PART)
