"""The memory run of plan step 43: asirl's peak memory per model, held
against the budgets of C8, and the memory record it writes.

    python3 -B -m bench.harness.memory --part encoders
    python3 -B -m bench.harness.memory --model bge-m3
    python3 -B -m bench.harness.memory --check bench/results/memory

The reading (ruling 4.6)
------------------------

The user ruled on 2026-11-12 (work item
`261109-1629-apple-silicon-inference-runtime-v1.md`, `## The user's words`,
4.6; option 6 of the report `261112-1144-is-a-lead-reachable.md`, `### 4.
The memory reading`) that the figure held against the budgets of C8 is

    the peak footprint of the asirl process
    + the bytes of the weight files asirl has mapped and wrapped as GPU buffers.

The two probes behind it (`bench/results/probes/readers.json`,
`bench/results/probes/mapped_buffer.json`; the header of `readers.py`): the
footprint (`ri_lifetime_max_phys_footprint`) counts every Metal buffer the
runtime allocates, the weight copies and the fused projection buffers of
`PathOptions` among them, and leaves out the pages of a mapped file the GPU
alone reads; no counter of the process counts those pages. So the file term
adds the mapped files and nothing else, and where a later configuration
copies weights into Metal buffers those bytes move into the footprint and the
file term drops, so the rule stays right.

**The invariant the file term rests on: asirl maps each weight file once and
whole, never a range** (`runtime/src/weights/mod.rs`, `Weights::open` and
`wrap`: the single `model.safetensors`, the shards an index names, or
`pytorch_model.bin`, each mapped read-only from its page-aligned start and
wrapped as one Metal buffer without a copy). The file term is therefore the
summed size on disk of those files, and `weight_files` selects them by the
same rule as `Weights::open`. A change to the readers that mapped a range,
or copied a file, is the one thing that would have to keep or change this
term; nothing else in the harness touches it.

**A configuration that copies its weights has a file term of zero.** The
invariant holds for the own path's configuration (`default` until layer
plan step 14, `own-f16` since); the MLX configurations of
the asirl experiment (plan
`261114-1033-plan-asirl-experiment-multilingual-e5-base-over-mlx-c.md`,
step 6) copy every parameter into MLX's buffers, which the footprint counts,
and wrap no file. The ruling foresaw this ("where a later configuration
copies weights into Metal buffers those bytes move into the footprint and
the file term drops, so the rule stays right"), so the run asks the adapter
module, through `wraps_weight_files(configuration)`, whether the
configuration wraps the mapped files as GPU buffers: where it does, the file
term is the files as above; where it does not, the term is zero with
`FILE_TERM_RULE_COPIED` as its rule and no file, and the ruled reading is
the footprint alone (`READING_RULE_COPIED`). The estimate below stays
`budget.rs`'s in either case, its weight term the files' bytes, because the
copies are what the estimate's `copy_bytes` bounds and the files are what
its `weight_bytes` counts; the record states the difference as before, and
the gap an MLX cache opens between the two is the cache's and not the
estimate's (the plan's step 6). A record of a copying configuration also
carries `settings.cache_limit_bytes`, the limit of MLX's buffer cache the
run applied, null without one.

The run
-------

One run per model and configuration through asirl's adapter
(`bench/harness/adapters/asirl.py`, the runner `bench/asirl-go` as its
child): every candidate the adapter module's `candidates` names for the
model gets its own record under one session id, which for asirl is the one
routed configuration (`own-f16`, `mlx-f16` or `llamacpp-f16`, the routing
entry of the device's chip class), a module without `candidates` one in its
single configuration. `--configurations a,b` (`make mem
CONFIGURATIONS=a,b`) names the configurations in place of the candidates:
that is how a measurement reaches the configurations the cache rule was
chosen from (`mlx-f16-cache0x`, `-cache2x`, `-cache4x`, `-nocache`), which
the adapter accepts by name and never offers as candidates, so no selection
can take one (issue `261117-2122-…`). Each run is on an idle machine behind the
machine check as every timed session: load, the whole frozen request set
once as a warm-up, once more as the timed pass, then unload. No protocol
session, no record of times; both memory figures of step 4 are read after
each pass as peaks over the run (the footprint's peak from
`proc_pid_rusage`, the resident size's from `wait4` at the end of the
child), and the GPU is not read, because C2.5's GPU reading comes from the
result records of the interim sessions and the part comparison
(`docs/cpu-steps.md`).

The estimate
------------

`runtime/src/weights/budget.rs` estimates a model's need before any GPU
buffer exists, and `Model::load` refuses with `ASIRL_ERROR_MEMORY` what does
not fit (C5.3). It estimates the same quantity the ruled reading measures,
so the record holds the two side by side: an estimate below the reading is
a defect of the estimate. The runtime publishes no accessor for its figure,
so `estimate` transcribes the formula of `budget.rs` `# The formula` for the
encoder families the part holds (BERT, XLM-RoBERTa, GTE, the Qwen3 embedder)
from the same fields of `config.json`, and refuses any other `model_type`
(the generative models have their own transcription since plan step 55,
"The generative configurations" below). `test_memory.py` pins the
transcription to the figures of `budget.rs`'s own tests, and
`runtime/tests/budget_harness.rs` (`make test`) holds it equal to the
runtime's own estimates, term by term, on every fetched model; a change to
the formula is a change to both files. An MLX configuration (its settings
naming the backend `mlx`) carries the MLX path's estimate instead,
`Need::estimate_mlx` of `budget.rs` `# The MLX path` (layer plan
`261115-1524-…`, step 8): the weight term zero, every floating-point
parameter at 2 bytes (the label head's among them), their host staging
as many bytes again (`staging_bytes`, issue `261122-1600-…`), the tables,
the fp16 activations, MLX's runtime constant `MLX_RUNTIME_BYTES` and the
cache term of the configuration's cache rule (`settings.cache_multiple`
times the activation term, or, with no cache limit of its own, what
`settings.memory_limit_bytes` leaves), seven terms under
`estimate.backend` `mlx` and `estimate.cache_rule`; a record written before
that issue carries six, no staging term and no head, and `--check` reads it
as written. The experiment's
MLX records of 2026-11-14 name no backend in their settings and carry the
own path's four terms, and `--check` reads them as written. Since plan step 44 the activations are
those of the largest batch the pipeline packs under its token bound
(`BATCH_TOKENS`), and the estimate carries that batch's rows as
`batch_tokens`; a record written at step 43 holds the earlier formula's
figure for the unbounded batch of sixteen sequences and no such field, and
`--check` reads a record's own numbers, so those records stay as written.

The record
----------

One file per model and configuration, `<session id>-asirl-<configuration>.json`
under `bench/results/memory/<model directory>/`, written once and never
overwritten (the plan's `## Data Structures`, "Memory record"):

    {
      "schema": 1, "model", "project": "asirl", "configuration": "own-f16",
      "project_version", "date", "session": {"id"},
      "request_set": {"path", "sha256", "kind", "requests"},
      "machine": the machine report, naming the machine by its id from plan
                 step 30 on (a record without the id is the M2 Max's by the
                 legacy rule of `records.machine_of`), "settings", "model_files",
      "run": {"loading_seconds", "warmup_seconds", "timed_seconds"},
      "readings": {"peak_footprint_bytes", "peak_resident_bytes", "peak_resident_source"},
      "file_term": {"rule", "files": [{"path", "bytes"}], "bytes"},
      "reading": {"rule", "bytes"},
      "budgets": [{"tier", "budget_bytes", "verdict": "within" | "over"}, ...],
      "estimate": {"source", "max_length", "sequences", "batch_tokens", "weight_bytes", "copy_bytes",
                   "table_bytes", "activation_bytes", "bytes", "difference_bytes", "above_reading"}
                  (an MLX configuration adds "backend": "mlx", "cache_rule", "runtime_bytes",
                   "cache_bytes", "staging_bytes", its weight term zero)
    }

`--check` holds a record to the layout and its arithmetic (the reading is
the footprint plus the file term, each verdict follows from the reading and
its budget, the estimate's sum and difference are consistent; a file term
under `FILE_TERM_RULE_COPIED` is zero with no file, its reading carries
`READING_RULE_COPIED`, and its settings carry `cache_limit_bytes`) and
compares the request set's hash with the frozen one for the model's set.

The llama.cpp configuration and the build reading
-------------------------------------------------

A configuration whose settings name the backend `llamacpp` (layer plan
`261115-1524-…`, step 11; the adapter's `llamacpp-f16`) runs Qwen3-Embedding
over llama.cpp from an f16 GGUF file the runtime builds into its cache
directory. llama.cpp maps that file whole and the Metal backend wraps the
mapping without a copy, so the configuration's file term is the cached file
(`FILE_TERM_RULE_CACHED`), not the published safetensors; its estimate is
`Need::estimate_llama` of `budget.rs` `# The llama.cpp path`, transcribed by
`llama_estimate`: the GGUF's bytes, no copies, the tables, the key-value
cache of the context and the bound of its compute buffers, and
`LLAMA_RUNTIME_BYTES`, five terms under `estimate.backend` `llamacpp`.

**The build reading.** Where the adapter module says, through
`builds_cached_file(configuration)`, that a configuration loads a cached
file, the run gives the adapter an empty cache directory under the run's own
temporary directory (`use_cache_dir`) and makes one load before the ordinary
run: that load builds the file, and its peak footprint, read after the load,
is the build's reading. The footprint is a peak over the process, so it
bounds the build's own peak from above: it counts the load that follows the
build as well. The file term of the build is the largest range it wrapped at
once as a GPU buffer, zero for the f16 cast, which reads the source on the
CPU through its mapping (`BUILD_FILE_TERM_RULE`; `budget.rs` `# The build`).
The record's `build` block carries that reading with its rule and its budget
verdicts, the build's duration as the runtime reported it
(`asirl_model_cache_build_seconds`), the footprint of the ordinary run's load
after it, which hits the file the first load built, and the estimate of what
the reading measures beside them (`building_load_estimate`).

**What the build reading measures, against C5.9.** C5.9 asks that building
stays within the 12 GiB budget under the ruled reading and that the record
state the build's peak reading. The reading above is the peak of the whole
load that built: the build, and then llama.cpp's model and context, which
the footprint's peak cannot tell apart. It bounds the build's own peak from
above, so a reading within a budget shows the build within it, and C5.9's
reading is this bound and not the build alone. Sampled every 10 ms on
2026-11-22 on the M2 Max for Qwen3-Embedding-0.6B (issue `261122-1600-…`),
the footprint stayed under 140 MB through the build and rose to 3.96 GB only
once llama.cpp made the context. `Need::estimate_build`, the term the
runtime checks before the build starts, bounds the build alone; held beside
the reading of the whole load it fell 3.6 GB short in the records of
2026-11-22, because the two measured different things. The record therefore
holds the reading to the estimate of the same thing, the two figures that
load is admitted under together: the load's estimate over the cached file
(`load_bytes`, `Need::estimate_llama`, the record's own estimate) plus the
build term (`table_bytes`, `activation_bytes`), with `difference_bytes` and
`above_reading`. A record written before carries the build term alone with
no difference, and `--check` reads it as written. The ordinary run is
then the run of every configuration, its load a hit; the run refuses a first
load that did not build or a second that did not hit. The temporary
directory and the file in it are removed afterwards; `models/` and
`build/asirl-cache/` are not touched. The directory lies under the
system's temporary directory, `TMPDIR` where set, so a run on a full disk
names another place for it there; a build needs room for its one file.

The generative configurations
-----------------------------

Plan step 55 measures the two generative models of the generation part
in the configurations the adapter names for them: the routed one of the
device's chip class and, where the adapter names it apart, the 16 GB
evidence configuration (`mlx-nvfp4mo_mxfp8` for the 9B, its own evidence;
`llamacpp-q8_0` and the evidence `llamacpp-q5_k_m` for the 14B on the M2
class, `mlx-q8_g64` and the same evidence on the M3 class). Every one of them runs from a quantised file the runtime builds
into the cache directory, so every record carries the build reading
above, the build made from the published weights into the run's empty
directory, and the ordinary run over the frozen request set of the
generation kind loads the file that build wrote.

**The readings, per path** (spec C8, the reading ruled per path). The
llama.cpp path maps the cached GGUF whole and wraps it, so its file term
is the cached file as on the embedder (`FILE_TERM_RULE_CACHED`). The MLX
path copies the cached file's tensors into MLX arrays one at a time and
wraps no part of it (`crate::mlx::decoder`), so its file term is the zero
term of a copying configuration and its reading the footprint alone
(`FILE_TERM_RULE_COPIED`; layer plan, `### The quantisation ruling and
the cache`). The build's file term is the largest range it wrapped at
once as a GPU buffer: on the MLX build the pages of the largest nvfp4
tensor, which the own kernel reads from the source's mapping
(`BUILD_FILE_TERM_RULE_WRAPPED`, the tensor named), zero on an MLX build
whose file holds no nvfp4 tensor, the affine `mlx-q8_g64`, which wraps
nothing and whose build estimate's weight term is zero with it
(`BUILD_FILE_TERM_RULE_UNWRAPPED`, issue 261126-1634), and zero on the
quantised GGUF, whose rows the quantiser widens on the CPU
(`BUILD_FILE_TERM_RULE_QUANTISED`).

**The estimates** transcribe `budget.rs`: `Need::estimate_mlx_generate`
(`mlx_generate_estimate`) and `Need::estimate_llama_generate`
(`llama_generate_estimate`) for the load, at the positions
`generate_context` gives, over the cached file's length and, on the MLX
path, its largest tensor, both read from the file the build wrote; and
`Need::estimate_mlx_build` over `Recipe::build_terms` (`mlx_build_terms`,
read back from that file's header and the published headers) and
`Need::estimate_quantise_build` (`quantise_build_estimate`) for the build
term. The build block's estimate is again the load's beside the build
term, under `BUILDING_LOAD_ESTIMATE_SOURCE_GENERATE`; the MLX build's
carries the six terms of its build term, its weight term the build's file
term. The run holds the MLX load's cache term to the cache limit the
runtime reports having applied (`settings.cache_limit_bytes`, the rule
`CacheRule::RULE` of one activation term), and refuses the record where
the two differ, and `runtime/tests/budget_harness.rs` holds every one of
these transcriptions equal to the runtime's estimates on the fetched
models.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from bench.harness import closeness, machine, manifest, protocol, records
from bench.harness.adapters.base import (
    DEFAULT_CONFIGURATION,
    Adapter,
    AdapterContext,
    AdapterContractError,
    AdapterError,
    CannotRun,
    DoesNotTakePart,
    ProjectInfo,
)
from bench.harness.readers import ReaderError, SystemReaders
from bench.harness.requests import RequestFileError

SCHEMA = 1
PROJECT = "asirl"

MEMORY_ROOT = "bench/results/memory"
MODELS_ROOT = "models"
FROZEN_REQUESTS = "bench/requests/FROZEN.sha256"

GIB = 2**30

# The budgets of C8, standing in for the two machine tiers (spec, `### C8`
# and `## User Decisions Pending` item 4, read as GiB as the plan reads them).
BUDGET_16_GB = ("16 GB", 12 * GIB)
BUDGET_8_GB = ("8 GB", 5 * GIB)
BUDGETS = (BUDGET_16_GB, BUDGET_8_GB)

VERDICT_WITHIN = "within"
VERDICT_OVER = "over"
VERDICTS = (VERDICT_WITHIN, VERDICT_OVER)

READING_RULE = (
    "the peak footprint of the asirl process plus the bytes of the weight files it mapped and wrapped "
    "as GPU buffers (ruling 4.6 of 2026-11-12)"
)
FILE_TERM_RULE = (
    "the weight files asirl maps once and whole, by the rule of runtime/src/weights/mod.rs Weights::open: "
    "model.safetensors, else the shards model.safetensors.index.json names, else pytorch_model.bin"
)
# The two rules of a configuration that copies its weights (module header,
# "A configuration that copies its weights").
FILE_TERM_RULE_COPIED = (
    "zero: this configuration copies every weight into MLX's buffers, which the footprint counts, and wraps "
    "no mapped file as a GPU buffer (ruling 4.6: the bytes move into the footprint and the file term drops)"
)
READING_RULE_COPIED = (
    "the peak footprint of the asirl process alone, the file term being zero for a configuration that copies "
    "its weights (ruling 4.6 of 2026-11-12)"
)


def _spellings(rule: str) -> set[str]:
    """A rule as this module writes it and as the records written before the
    project's rename carry it, the old name in place of the new
    (`records.PROJECT_ALIASES`): those records are machine output and keep
    their text, and the check reads them as it reads the new ones."""
    return {rule} | {rule.replace(new, old) for old, new in records.PROJECT_ALIASES.items() if new == PROJECT}


ESTIMATE_SOURCE = "runtime/src/weights/budget.rs, Need::estimate at the model's configured length (Model::load)"
ESTIMATE_SOURCE_LLAMA = (
    "runtime/src/weights/budget.rs, Need::estimate_llama at the model's configured length (Model::load), "
    "with the physical batch llama::embedder::UBATCH"
)
BUILD_ESTIMATE_SOURCE = "runtime/src/weights/budget.rs, Need::estimate_build (# The build)"
BUILDING_LOAD_ESTIMATE_SOURCE = (
    "runtime/src/weights/budget.rs: Need::estimate_llama of the load over the cached file (load_bytes) plus "
    "Need::estimate_build (# The build), the two figures a load that builds is admitted under; the build reading "
    "is the peak of that whole load"
)
# The file term of a configuration that runs from a cached file, and the two
# rules of the build reading (module header, "The llama.cpp configuration and
# the build reading").
FILE_TERM_RULE_CACHED = (
    "the cached GGUF file llama.cpp maps whole, which the Metal backend wraps as buffers without a copy: "
    "the one file of the configuration in the cache directory the run gave the runtime"
)
BUILD_FILE_TERM_RULE = (
    "the largest range the build wrapped at once as a GPU buffer: zero, the f16 cast reads every tensor on the CPU "
    "through the source's mapping and wraps none of it (runtime/src/weights/budget.rs, # The build)"
)
BUILD_READING_RULE = (
    "the peak footprint of a load that built the cached file into an empty cache directory, which bounds the build's "
    "own peak from above, plus the build's file term (ruling 4.6 of 2026-11-12)"
)
ESTIMATE_SOURCE_MLX = (
    "runtime/src/weights/budget.rs, Need::estimate_mlx at the model's configured length (Model::load), "
    "with the cache rule the configuration names"
)
# The generative configurations (module header, "The generative
# configurations").
ESTIMATE_SOURCE_MLX_GENERATE = (
    "runtime/src/weights/budget.rs, Need::estimate_mlx_generate over the cached quantised file at the positions of "
    "crate::model::generate_context, under the cache rule CacheRule::RULE"
)
ESTIMATE_SOURCE_LLAMA_GENERATE = (
    "runtime/src/weights/budget.rs, Need::estimate_llama_generate over the cached quantised GGUF at the positions of "
    "crate::model::generate_context, with the physical batch crate::llama::decoder::BATCH"
)
BUILD_ESTIMATE_SOURCE_QUANTISE = (
    "runtime/src/weights/budget.rs, Need::estimate_quantise_build with crate::gguf::quantise::buffer_bytes (# The build)"
)
BUILD_ESTIMATE_SOURCE_MLX = (
    "runtime/src/weights/budget.rs, Need::estimate_mlx_build over Recipe::build_terms, read back from the cached file "
    "and the published weights (# The build)"
)
BUILDING_LOAD_ESTIMATE_SOURCE_GENERATE = (
    "runtime/src/weights/budget.rs: the generative load's estimate over the cached file (load_bytes) plus the build "
    "term of its path (# The build), the two figures a load that builds is admitted under; the build reading is the "
    "peak of that whole load"
)
BUILD_FILE_TERM_RULE_QUANTISED = (
    "the largest range the build wrapped at once as a GPU buffer: zero, the quantiser widens every tensor's rows on "
    "the CPU through the source's mapping and wraps none of it (runtime/src/weights/budget.rs, # The build)"
)
BUILD_FILE_TERM_RULE_WRAPPED = (
    "the largest range the build wrapped at once as a GPU buffer: the pages of the largest nvfp4 tensor, which the "
    "own kernel reads from the source's mapping (runtime/src/weights/budget.rs, # The build, the weights term of "
    "Need::estimate_mlx_build)"
)
# An MLX build whose file holds no nvfp4 tensor, the 14B's affine
# `mlx-q8_g64` of the M3 class: `Recipe::build_terms` leaves `wrapped` at
# zero, and `Need::estimate_mlx_build` its weight term with it.
BUILD_FILE_TERM_RULE_UNWRAPPED = (
    "the largest range the build wrapped at once as a GPU buffer: zero, the cached file holds no nvfp4 tensor, "
    "mlx_quantize reads every source tensor as an MLX array and the build wraps none of the source's mapping "
    "(runtime/src/weights/budget.rs, # The build, the weights term of Need::estimate_mlx_build)"
)
BUILD_FILE_TERM_RULES_ZERO = (BUILD_FILE_TERM_RULE, BUILD_FILE_TERM_RULE_QUANTISED, BUILD_FILE_TERM_RULE_UNWRAPPED)

# The weight files as `Weights::open` looks for them, in its order.
SINGLE_FILE = "model.safetensors"
INDEX_FILE = "model.safetensors.index.json"
TORCH_FILE = "pytorch_model.bin"


class MemoryRunError(RuntimeError):
    """The run or the check cannot do what it was asked."""


class MemoryRecordError(records.RecordError):
    """A memory record does not have the layout this module defines."""


# --- The file term -------------------------------------------------------------------


def weight_files(model_dir: Path) -> list[Path]:
    """The files asirl maps for the model in `model_dir`, by the rule of
    `Weights::open` (module header, the invariant)."""
    single = model_dir / SINGLE_FILE
    if single.is_file():
        return [single]
    index = model_dir / INDEX_FILE
    if index.is_file():
        try:
            weight_map = json.loads(index.read_text(encoding="utf-8")).get("weight_map")
        except (OSError, ValueError) as error:
            raise MemoryRunError(f"{index} cannot be read as the shard index: {error}") from error
        if not isinstance(weight_map, dict) or not weight_map:
            raise MemoryRunError(f"{index} holds no weight_map")
        shards = sorted(set(str(shard) for shard in weight_map.values()))
        return [model_dir / shard for shard in shards]
    torch = model_dir / TORCH_FILE
    if torch.is_file():
        return [torch]
    raise MemoryRunError(f"{model_dir} holds none of {SINGLE_FILE}, {INDEX_FILE} and {TORCH_FILE}")


def mapped_weight_files(model_dir: Path, recorded: Sequence[Mapping[str, str]]) -> list[dict]:
    """Every weight file asirl maps with its size on disk, each one a file
    the adapter recorded and checked against the manifest."""
    known = {str(Path(entry["path"]).resolve()) for entry in recorded}
    files = []
    for path in weight_files(model_dir):
        if str(path.resolve()) not in known:
            raise MemoryRunError(f"{path} is a weight file asirl maps, and the adapter did not record it from the manifest")
        files.append({"path": str(path), "bytes": os.stat(path).st_size})
    return files


def file_term(files: Sequence[Mapping[str, Any]], wraps_weight_files: bool) -> dict:
    """The file term of a configuration: the mapped weight files `files`
    summed where the configuration wraps them as GPU buffers, zero where it
    copies its weights instead (module header)."""
    if wraps_weight_files:
        return {"rule": FILE_TERM_RULE, "files": list(files), "bytes": sum(entry["bytes"] for entry in files)}
    return {"rule": FILE_TERM_RULE_COPIED, "files": [], "bytes": 0}


CACHED_SUFFIXES = (".gguf", ".safetensors")


def cached_files(cache_dir: Path) -> list[dict]:
    """The cached file in `cache_dir` with its size on disk, a GGUF file or
    a quantised safetensors file: the file term's file of a llama.cpp
    configuration, and the file the estimate of a generative one is read
    over (module header); none, or more than one, is an error."""
    files = sorted(path for path in cache_dir.iterdir() if path.is_file() and path.suffix in CACHED_SUFFIXES)
    if len(files) != 1:
        raise MemoryRunError(f"{cache_dir} holds {len(files)} cached files after the load; the run expects one")
    return [{"path": str(path), "bytes": os.stat(path).st_size} for path in files]


def copies_weights(file_term_: Mapping[str, Any]) -> bool:
    """Whether a file term is the zero term of a copying configuration."""
    return file_term_.get("rule") == FILE_TERM_RULE_COPIED


# --- The estimate of budget.rs -------------------------------------------------------

# The constants of `budget.rs`, by their names there: the bytes of one
# activation value (fp32, the precision every path starts in), of one copied
# product weight (fp16), of the runtime's tables per vocabulary entry and
# beside them; the sequences and the tokens of one packed batch at most
# (`runtime/src/pipeline/mod.rs`, `BATCH_SEQUENCES` and `BATCH_TOKENS`, the
# token bound of plan step 44); the length over which the Qwen3 path splits
# a sequence's attention into key chunks and the chunk, with the query block
# of the kernel (`runtime/src/model/encoder_bert.rs` `OnePass::SPLIT_LENGTH`,
# `runtime/src/gpu/routines/attention.rs` `AttentionShape`).
ACTIVATION_BYTES = 4
COPY_BYTES = 2
TABLE_BYTES_PER_ENTRY = 1024
RUNTIME_BYTES = 32 << 20
BATCH_SEQUENCES = 16
BATCH_TOKENS = 8192
SPLIT_LENGTH = 4096
LONG_KEY_CHUNK = 4096
QUERY_BLOCK = 32

# The MLX path's constants of `budget.rs` (`# The MLX path`): one fp16
# activation value, one token id, MLX's runtime state as measured on the
# M2 Max on 2026-11-17 (1.5 GiB), and the cache rule `CacheRule::RULE`, once
# the model's MLX activation term. The backend's name in the records and the
# word of the unlimited rule.
MLX_ACTIVATION_BYTES = 2
ID_BYTES = 4
MLX_RUNTIME_BYTES = 3 << 29
MLX_CACHE_RULE = 1
BACKEND_MLX = "mlx"
CACHE_RULE_UNLIMITED = "none"

# The llama.cpp path's constants of `budget.rs` (`# The llama.cpp path`, `#
# The build`): one key or value element in f16, the library's runtime state,
# the measured columns of the hidden width per context cell of the
# embedder's compute buffers (the decoder's bound has no such term), the
# measured constant of the compute buffers of both, the converter's two
# write buffers, and the physical batch `UBATCH` of
# `runtime/src/llama/embedder.rs` (`None`: the context's rows). The
# backend's name in the records.
LLAMA_KV_BYTES = 2
LLAMA_RUNTIME_BYTES = 1 << 29
LLAMA_CELL_COLUMNS = 18
LLAMA_COMPUTE_BYTES = 160 << 20
LLAMA_UBATCH: int | None = 2048
BUILD_BUFFER_BYTES = (8 << 20) + (1 << 16) * 4
BACKEND_LLAMACPP = "llamacpp"

BERT_TYPES = ("bert", "xlm-roberta", "xlm-token")
GTE_TYPE = "gte"
QWEN3_TYPE = "qwen3"
ENCODER_TYPES = BERT_TYPES + (GTE_TYPE,)

# The generative paths' constants (module header, "The generative
# configurations"), by their names in the runtime: the positions a
# generative load is sized for (`crate::mlx::decoder::GENERATE_CONTEXT`,
# taken by `crate::model::generate_context` on both paths), the rows of one
# prompt chunk and of one block of head scores on the MLX path
# (`PREFILL_CHUNK`, `HEAD_ROWS`), the physical batch of the llama.cpp
# decoder (`crate::llama::decoder::BATCH`), and the quantising writer's
# elements per task and its most tasks per round
# (`crate::gguf::quantise::TASK_ELEMENTS`, `threads`).
QWEN3_5_TYPE = "qwen3_5"
MISTRAL3_TYPE = "mistral3"
GENERATIVE_TYPES = (QWEN3_5_TYPE, MISTRAL3_TYPE)
FULL_ATTENTION = "full_attention"
GENERATE_CONTEXT = 16384
PREFILL_CHUNK = 2048
HEAD_ROWS = 256
LLAMA_DECODER_BATCH = 2048
QUANTISE_TASK_ELEMENTS = 1 << 20
QUANTISE_THREADS_MAX = 16


def read_config(model_dir: Path) -> dict:
    path = model_dir / "config.json"
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except OSError as error:
        raise MemoryRunError(f"{path} cannot be read: {error}") from error
    except ValueError as error:
        raise MemoryRunError(f"{path} is not JSON: {error}") from error
    if not isinstance(config, dict):
        raise MemoryRunError(f"{path} is not a JSON object")
    return config


def _field(config: Mapping[str, Any], key: str, default: int | None = None) -> int:
    value = config.get(key, default)
    if type(value) is not int or value <= 0:
        raise MemoryRunError(f"config.json: {key} is {value!r}, not a positive integer")
    return value


def _split_scratch(sequences: int, max_length: int, head_dim: int) -> int:
    """The partials of the split attention of one batch of `sequences`
    sequences, the longest of `max_length` tokens, one head per dispatch:
    per sequence, query block and key chunk a block of `QUERY_BLOCK` rows of
    `head_dim + 2` floats; nothing at or under the split length (`budget.rs`,
    `split_scratch`)."""
    if max_length <= SPLIT_LENGTH:
        return 0
    blocks = sequences * -(-max_length // QUERY_BLOCK) * -(-max_length // LONG_KEY_CHUNK)
    return blocks * QUERY_BLOCK * (head_dim + 2) * ACTIVATION_BYTES


def estimate(config: Mapping[str, Any], weight_bytes: int) -> dict:
    """`Need::estimate` of `budget.rs` for the model of `config` with
    `weight_bytes` of weight files, at the length `Model::load` configures,
    the position table, and the largest batch the pipeline packs: at most
    `BATCH_TOKENS` tokens, unless one sequence of the position table's
    length is longer and stands alone (module header, "The estimate"; the
    table of `budget.rs` `# The formula`)."""
    model_type = config.get("model_type")
    hidden = _field(config, "hidden_size")
    intermediate = _field(config, "intermediate_size")
    layers = _field(config, "num_hidden_layers")
    vocab = _field(config, "vocab_size")
    max_length = _field(config, "max_position_embeddings")
    rows = max(BATCH_TOKENS, max_length)
    if model_type in ENCODER_TYPES:
        # Two feed-forward products and `I` intermediate rows on the BERT
        # paths; three products and `2 I` rows on the GTE path with its gate.
        ffn = 3 if model_type == GTE_TYPE else 2
        copies = layers * (4 * hidden * hidden + ffn * hidden * intermediate) * COPY_BYTES
        activations = rows * (8 * hidden + (ffn - 1) * intermediate + 1) * ACTIVATION_BYTES
    elif model_type == QWEN3_TYPE:
        heads = _field(config, "num_attention_heads")
        kv_heads = _field(config, "num_key_value_heads", heads)
        head_dim = _field(config, "head_dim", hidden // max(heads, 1))
        qkv = heads * head_dim + 2 * kv_heads * head_dim
        copies = layers * (hidden * qkv + hidden * heads * head_dim + 3 * hidden * intermediate) * COPY_BYTES
        activations = rows * (4 * hidden + qkv + heads * head_dim + intermediate + 1) * ACTIVATION_BYTES
        # The larger of the partials of a batch of `BATCH_SEQUENCES`
        # sequences the longest of min(BATCH_TOKENS, L) tokens and of a
        # batch of the one sequence of L tokens, the two shapes a batch
        # under the bound can take.
        activations += max(
            _split_scratch(BATCH_SEQUENCES, min(BATCH_TOKENS, max_length), head_dim),
            _split_scratch(1, max_length, head_dim),
        )
    else:
        raise MemoryRunError(
            f"no transcription of the budget estimate for the model_type {model_type!r}; "
            f"the encoder families are {', '.join(ENCODER_TYPES)} and {QWEN3_TYPE}; the generative families "
            f"{', '.join(GENERATIVE_TYPES)} are estimated over their cached file (generative_estimates)"
        )
    tables = vocab * TABLE_BYTES_PER_ENTRY + RUNTIME_BYTES
    return {
        "source": ESTIMATE_SOURCE,
        "max_length": max_length,
        "sequences": BATCH_SEQUENCES,
        "batch_tokens": rows,
        "weight_bytes": weight_bytes,
        "copy_bytes": copies,
        "table_bytes": tables,
        "activation_bytes": activations,
        "bytes": weight_bytes + copies + tables + activations,
    }


def cache_rule_name(multiple: int | None) -> str:
    """The name of a cache rule in a record, as `CacheRule::name` writes it:
    `<k>x` for a multiple, `none` for no cache limit of its own."""
    return CACHE_RULE_UNLIMITED if multiple is None else f"{multiple}x"


def mlx_activation_bytes(config: Mapping[str, Any]) -> int:
    """The MLX path's activation term of `budget.rs` (`mlx_encoder_
    activations`): `R (8 H + I)` fp16 values and one id per row of the
    largest batch."""
    _mlx_family(config)
    rows = max(BATCH_TOKENS, _field(config, "max_position_embeddings"))
    columns = 8 * _field(config, "hidden_size") + _field(config, "intermediate_size")
    return rows * (columns * MLX_ACTIVATION_BYTES + ID_BYTES)


def _mlx_family(config: Mapping[str, Any]) -> None:
    if config.get("model_type") not in BERT_TYPES:
        raise MemoryRunError(
            f"no transcription of the MLX estimate for the model_type {config.get('model_type')!r}; "
            f"the MLX path serves {', '.join(BERT_TYPES)}"
        )


def mlx_head_parameters(config: Mapping[str, Any]) -> int:
    """`mlx_head_parameters` of `budget.rs`: the label head the class name,
    the first entry of `architectures`, announces, over the labels of
    `id2label` (`crate::config`, `ModelConfig::head`): `L (H + 1)` for a
    token head, `H² + H + L (H + 1)` for a pair head with its dense map,
    none for an embedder."""
    classes = config.get("architectures")
    name = classes[0] if isinstance(classes, list) and classes and isinstance(classes[0], str) else ""
    hidden = _field(config, "hidden_size")
    labels = config.get("id2label")
    count = len(labels) if isinstance(labels, dict) else 0
    if name.endswith("ForSequenceClassification"):
        return hidden * hidden + hidden + count * (hidden + 1)
    if name.endswith("ForTokenClassification"):
        return count * (hidden + 1)
    return 0


def mlx_estimate(config: Mapping[str, Any], cache_multiple: int | None, memory_limit: int) -> dict:
    """`Need::estimate_mlx` of `budget.rs` for the model of `config` with the
    cache limit at `cache_multiple` times its activation term, or with no
    cache limit of its own (`None`), where the cache takes what
    `memory_limit`, MLX's memory limit, leaves (module header, "The
    estimate"): every parameter the path copies, the label head's among
    them, and the host staging of those copies, as many bytes again."""
    _mlx_family(config)
    hidden = _field(config, "hidden_size")
    intermediate = _field(config, "intermediate_size")
    layers = _field(config, "num_hidden_layers")
    vocab = _field(config, "vocab_size")
    max_length = _field(config, "max_position_embeddings")
    types = _field(config, "type_vocab_size", 1)
    rows = max(BATCH_TOKENS, max_length)
    parameters = (vocab + max_length + types) * hidden + 2 * hidden
    parameters += layers * (4 * hidden * hidden + 2 * hidden * intermediate + 9 * hidden + intermediate)
    parameters += mlx_head_parameters(config)
    terms = {
        "weight_bytes": 0,
        "copy_bytes": parameters * COPY_BYTES,
        "staging_bytes": parameters * COPY_BYTES,
        "table_bytes": vocab * TABLE_BYTES_PER_ENTRY + RUNTIME_BYTES,
        "activation_bytes": mlx_activation_bytes(config),
        "runtime_bytes": MLX_RUNTIME_BYTES,
    }
    if cache_multiple is None:
        cache = max(memory_limit - sum(terms.values()), 0)
    else:
        cache = cache_multiple * terms["activation_bytes"]
    terms["cache_bytes"] = cache
    return {
        "source": ESTIMATE_SOURCE_MLX,
        "backend": BACKEND_MLX,
        "cache_rule": cache_rule_name(cache_multiple),
        "max_length": max_length,
        "sequences": BATCH_SEQUENCES,
        "batch_tokens": rows,
        **terms,
        "bytes": sum(terms.values()),
    }


def _llama_family(config: Mapping[str, Any]) -> None:
    if config.get("model_type") != QWEN3_TYPE:
        raise MemoryRunError(
            f"no transcription of the llama.cpp estimate for the model_type {config.get('model_type')!r}; "
            f"the llama.cpp path serves {QWEN3_TYPE}"
        )


def llama_estimate(config: Mapping[str, Any], gguf_bytes: int, ubatch: int | None = LLAMA_UBATCH) -> dict:
    """`Need::estimate_llama` of `budget.rs` for the Qwen3 embedder of
    `config` with its cached GGUF of `gguf_bytes`, at the length `Model::load`
    configures, with the physical batch `ubatch` (`None`: the context's rows;
    module header, "The llama.cpp configuration and the build reading")."""
    _llama_family(config)
    hidden = _field(config, "hidden_size")
    intermediate = _field(config, "intermediate_size")
    layers = _field(config, "num_hidden_layers")
    vocab = _field(config, "vocab_size")
    max_length = _field(config, "max_position_embeddings")
    heads = _field(config, "num_attention_heads")
    kv_heads = _field(config, "num_key_value_heads", heads)
    head_dim = _field(config, "head_dim", hidden // max(heads, 1))
    rows = max(BATCH_TOKENS, max_length)
    batch = rows if ubatch is None else min(ubatch, rows)
    columns = 4 * hidden + heads * head_dim + 2 * kv_heads * head_dim + heads * head_dim + intermediate
    kv = layers * 2 * rows * kv_heads * head_dim * LLAMA_KV_BYTES
    compute = (
        batch * (columns + 4 * hidden) * ACTIVATION_BYTES
        + batch * rows * 2 * LLAMA_KV_BYTES
        + rows * LLAMA_CELL_COLUMNS * hidden * ACTIVATION_BYTES
        + LLAMA_COMPUTE_BYTES
    )
    terms = {
        "weight_bytes": gguf_bytes,
        "copy_bytes": 0,
        "table_bytes": vocab * TABLE_BYTES_PER_ENTRY + RUNTIME_BYTES,
        "activation_bytes": kv + compute,
        "runtime_bytes": LLAMA_RUNTIME_BYTES,
    }
    return {
        "source": ESTIMATE_SOURCE_LLAMA,
        "backend": BACKEND_LLAMACPP,
        "max_length": max_length,
        "sequences": BATCH_SEQUENCES,
        "batch_tokens": rows,
        **terms,
        "bytes": sum(terms.values()),
    }


def build_estimate(config: Mapping[str, Any]) -> dict:
    """`Need::estimate_build` of `budget.rs` for the cached f16 GGUF of the
    Qwen3 embedder of `config`: the runtime's tables and the converter's copy
    of the vocabulary, and the two buffers the build writes through."""
    _llama_family(config)
    vocab = _field(config, "vocab_size")
    terms = {"table_bytes": 2 * vocab * TABLE_BYTES_PER_ENTRY + RUNTIME_BYTES, "activation_bytes": BUILD_BUFFER_BYTES}
    return {"source": BUILD_ESTIMATE_SOURCE, **terms, "bytes": sum(terms.values())}


def building_load_estimate(
    load_bytes: int,
    build: Mapping[str, Any],
    reading_bytes: int,
    source: str = BUILDING_LOAD_ESTIMATE_SOURCE,
) -> dict:
    """The estimate of what the build reading measures, the load that built
    (module header, "The build reading"): the load's estimate over the
    cached file, `load_bytes`, plus every term of the build term `build`
    (`build_estimate`, `quantise_build_estimate` or `mlx_build_estimate`),
    with its difference to the build reading `reading_bytes`."""
    terms = {"load_bytes": load_bytes, **{key: build[key] for key in build_term_keys(build)}}
    total = sum(terms.values())
    difference = total - reading_bytes
    return {
        "source": source,
        **terms,
        "bytes": total,
        "difference_bytes": difference,
        "above_reading": difference >= 0,
    }


def build_term_keys(build: Mapping[str, Any]) -> tuple[str, ...]:
    """The terms a build term carries: the MLX build's six where it names a
    weight term, else the two of the GGUF builds."""
    return BUILD_ESTIMATE_TERMS_MLX if "weight_bytes" in build else BUILD_ESTIMATE_TERMS


# --- The generative configurations ---------------------------------------------------


def _text_config(config: Mapping[str, Any]) -> Mapping[str, Any]:
    """The decoder's fields of a generative model, under `text_config` as
    `crate::config` reads them for `qwen3_5` and `mistral3`."""
    text = config.get("text_config")
    if not isinstance(text, Mapping):
        raise MemoryRunError(f"config.json of model_type {config.get('model_type')!r} has no text_config object")
    return text


def _decoder(config: Mapping[str, Any]) -> dict:
    """The decoder dimensions `crate::config::DecoderConfig` holds, with its
    defaults: the key-value heads are the query heads, the head width the
    hidden width over the heads, where absent."""
    text = _text_config(config)
    hidden = _field(text, "hidden_size")
    heads = _field(text, "num_attention_heads")
    return {
        "hidden": hidden,
        "layers": _field(text, "num_hidden_layers"),
        "heads": heads,
        "kv_heads": _field(text, "num_key_value_heads", heads),
        "head_dim": _field(text, "head_dim", hidden // max(heads, 1)),
        "intermediate": _field(text, "intermediate_size"),
        "vocab": _field(text, "vocab_size"),
        "positions": _field(text, "max_position_embeddings"),
    }


def generate_context(config: Mapping[str, Any]) -> int:
    """The positions a generative load is sized for, `generate_context` of
    `crate::model`: `GENERATE_CONTEXT`, or fewer where the model was trained
    for fewer."""
    return max(min(GENERATE_CONTEXT, _decoder(config)["positions"]), 1)


def _generative_family(config: Mapping[str, Any], served: Sequence[str], path: str) -> str:
    model_type = config.get("model_type")
    if model_type not in served:
        raise MemoryRunError(
            f"no transcription of the generative {path} estimate for the model_type {model_type!r}; "
            f"the {path} path generates with {', '.join(served)}"
        )
    return str(model_type)


def mlx_generate_activation_bytes(config: Mapping[str, Any]) -> int:
    """The activation term of `Need::estimate_mlx_generate` (`budget.rs`, `#
    The generative MLX path`): the key-value cache of every full-attention
    layer at the context's positions in bf16 and one layer's once more, the
    recurrent state of every linear-attention layer with its convolution
    inputs, the working rows of one prompt chunk, and two float32 blocks of
    the head's scores."""
    model_type = _generative_family(config, GENERATIVE_TYPES, "MLX")
    decoder = _decoder(config)
    rows = generate_context(config)
    if model_type == QWEN3_5_TYPE:
        text = _text_config(config)
        layer_types = text.get("layer_types")
        if not isinstance(layer_types, list) or len(layer_types) != decoder["layers"]:
            raise MemoryRunError(f"config.json: text_config.layer_types is not a list of {decoder['layers']} layer kinds")
        full = sum(1 for kind in layer_types if kind == FULL_ATTENTION)
        linear = len(layer_types) - full
        key_width = _field(text, "linear_num_key_heads") * _field(text, "linear_key_head_dim")
        value_heads = _field(text, "linear_num_value_heads")
        value_dim = _field(text, "linear_value_head_dim")
        conv_width = 2 * key_width + value_heads * value_dim
        state = value_heads * value_dim * _field(text, "linear_key_head_dim") * ACTIVATION_BYTES
        state += max(_field(text, "linear_conv_kernel_dim") - 1, 0) * conv_width * MLX_ACTIVATION_BYTES
        recurrent = linear * state
        widest = max(conv_width, 2 * decoder["heads"] * decoder["head_dim"])
    else:
        full, recurrent = decoder["layers"], 0
        widest = decoder["heads"] * decoder["head_dim"]
    layer_kv = 2 * rows * decoder["kv_heads"] * decoder["head_dim"] * MLX_ACTIVATION_BYTES
    chunk = min(PREFILL_CHUNK, rows)
    working = chunk * ACTIVATION_BYTES * (6 * decoder["hidden"] + 3 * decoder["intermediate"] + 2 * widest)
    head = 2 * HEAD_ROWS * decoder["vocab"] * ACTIVATION_BYTES
    return (full + 1) * layer_kv + recurrent + working + head


def mlx_generate_estimate(
    config: Mapping[str, Any], file_bytes: int, largest_tensor: int, cache_multiple: int = MLX_CACHE_RULE
) -> dict:
    """`Need::estimate_mlx_generate` of `budget.rs` for the generative model
    of `config` over its cached quantised file of `file_bytes`, whose
    largest tensor is `largest_tensor` bytes, under the cache rule
    `cache_multiple` (module header, "The generative configurations"): no
    weight term, the file's tensors copied, the largest of them staged, the
    tables, the activations, MLX's runtime and the cache."""
    decoder = _decoder(config)
    rows = generate_context(config)
    activations = mlx_generate_activation_bytes(config)
    terms = {
        "weight_bytes": 0,
        "copy_bytes": file_bytes,
        "staging_bytes": largest_tensor,
        "table_bytes": decoder["vocab"] * TABLE_BYTES_PER_ENTRY + RUNTIME_BYTES,
        "activation_bytes": activations,
        "runtime_bytes": MLX_RUNTIME_BYTES,
        "cache_bytes": cache_multiple * activations,
    }
    return {
        "source": ESTIMATE_SOURCE_MLX_GENERATE,
        "backend": BACKEND_MLX,
        "cache_rule": cache_rule_name(cache_multiple),
        "max_length": rows,
        "sequences": 1,
        "batch_tokens": min(PREFILL_CHUNK, rows),
        **terms,
        "bytes": sum(terms.values()),
    }


def _llama_activations(decoder: Mapping[str, int], rows: int, batch: int) -> int:
    """The key-value cache of `rows` cells and the decoder's compute bound
    at a physical batch of `batch` rows (`budget.rs`, `llama_kv_bytes` and
    `llama_generate_compute_bytes`): the batch's terms of the embedder's
    bound and the graph's scores over the vocabulary, one float32 row per
    batch row, in place of the embedder's cell term (`# The generative terms
    against the readings`, derived from llama.cpp's reported buffers)."""
    hidden, heads, head_dim = decoder["hidden"], decoder["heads"], decoder["head_dim"]
    columns = 4 * hidden + heads * head_dim + 2 * decoder["kv_heads"] * head_dim + heads * head_dim + decoder["intermediate"]
    kv = decoder["layers"] * 2 * rows * decoder["kv_heads"] * head_dim * LLAMA_KV_BYTES
    compute = (
        batch * (columns + 4 * hidden) * ACTIVATION_BYTES
        + batch * rows * 2 * LLAMA_KV_BYTES
        + batch * decoder["vocab"] * ACTIVATION_BYTES
        + LLAMA_COMPUTE_BYTES
    )
    return kv + compute


def llama_generate_estimate(config: Mapping[str, Any], gguf_bytes: int, ubatch: int = LLAMA_DECODER_BATCH) -> dict:
    """`Need::estimate_llama_generate` of `budget.rs` for the Ministral 3
    decoder of `config` over its cached quantised GGUF of `gguf_bytes`
    (module header, "The generative configurations"): the file, the
    key-value cache and the compute bound of the context, the output rows of
    one batch, the tables and llama.cpp's runtime."""
    _generative_family(config, (MISTRAL3_TYPE,), "llama.cpp")
    decoder = _decoder(config)
    rows = generate_context(config)
    batch = min(ubatch, rows)
    output = batch * decoder["vocab"] * ACTIVATION_BYTES
    terms = {
        "weight_bytes": gguf_bytes,
        "copy_bytes": 0,
        "table_bytes": decoder["vocab"] * TABLE_BYTES_PER_ENTRY + RUNTIME_BYTES,
        "activation_bytes": _llama_activations(decoder, rows, batch) + output,
        "runtime_bytes": LLAMA_RUNTIME_BYTES,
    }
    return {
        "source": ESTIMATE_SOURCE_LLAMA_GENERATE,
        "backend": BACKEND_LLAMACPP,
        "max_length": rows,
        "sequences": 1,
        "batch_tokens": rows,
        **terms,
        "bytes": sum(terms.values()),
    }


def quantise_threads() -> int:
    """The quantising writer's tasks per round, `threads` of
    `crate::gguf::quantise`: the machine's parallelism, at most 16."""
    return min(os.cpu_count() or 1, QUANTISE_THREADS_MAX)


def quantise_build_estimate(config: Mapping[str, Any], threads: int | None = None) -> dict:
    """`Need::estimate_quantise_build` of `budget.rs` for the quantised GGUF
    of the Ministral 3 decoder of `config`: the converter's vocabulary
    beside the runtime's tables, the write buffer and the quantiser's
    `threads` tasks of float32 rows with their output (`buffer_bytes`)."""
    _generative_family(config, (MISTRAL3_TYPE,), "quantised GGUF build")
    vocab = _decoder(config)["vocab"]
    tasks = quantise_threads() if threads is None else threads
    terms = {
        "table_bytes": 2 * vocab * TABLE_BYTES_PER_ENTRY + RUNTIME_BYTES,
        "activation_bytes": BUILD_BUFFER_BYTES + tasks * QUANTISE_TASK_ELEMENTS * (4 + 2),
    }
    return {"source": BUILD_ESTIMATE_SOURCE_QUANTISE, **terms, "bytes": sum(terms.values())}


def safetensors_tensors(path: Path) -> dict[str, dict]:
    """The tensors a safetensors file's header names, each with its type and
    its bytes (the span of its data offsets)."""
    try:
        with open(path, "rb") as file:
            length = int.from_bytes(file.read(8), "little")
            header = json.loads(file.read(length))
    except (OSError, ValueError) as error:
        raise MemoryRunError(f"{path} cannot be read as a safetensors header: {error}") from error
    tensors = {}
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        try:
            start, end = entry["data_offsets"]
            tensors[name] = {"dtype": entry["dtype"], "bytes": int(end) - int(start)}
        except (KeyError, TypeError, ValueError) as error:
            raise MemoryRunError(f"{path}: the header entry {name} has no data offsets: {error}") from error
    return tensors


def mlx_build_terms(cached: Mapping[str, Mapping[str, Any]], sources: Mapping[str, Mapping[str, Any]], page: int, vocab: int) -> dict:
    """`Recipe::build_terms` of `crate::mlx::recipe`, read back from the file
    the build wrote (`cached`, its tensors) and the published tensors it read
    (`sources`): a stem written with a `global_scale` is an nvfp4 tensor, one
    with `scales` an mxfp8 or affine tensor, every other tensor a bf16 or
    kept one. Per kind the largest: the nvfp4 source with the two pages
    around its range (`wrapped`, with the tensor's name) and its output; the
    quantised source and output of `mlx_quantize`; the bf16 output."""
    quantised = {name[: -len(".scales")] for name in cached if name.endswith(".scales")}
    terms = {"wrapped": 0, "wrapped_tensor": None, "nvfp4_output": 0, "mlx_input": 0, "mlx_output": 0, "converted": 0, "vocab": vocab}
    for stem in sorted(quantised):
        parts = [name for name in cached if name.rpartition(".")[0] == stem]
        output = sum(cached[name]["bytes"] for name in parts)
        source_name = f"{stem}.weight"
        if source_name not in sources:
            raise MemoryRunError(f"the cached file holds the quantised {stem} and the published weights no {source_name}")
        source = sources[source_name]["bytes"]
        if f"{stem}.global_scale" in cached:
            if source + 2 * page > terms["wrapped"]:
                terms["wrapped"], terms["wrapped_tensor"] = source + 2 * page, source_name
            terms["nvfp4_output"] = max(terms["nvfp4_output"], output)
        else:
            terms["mlx_input"] = max(terms["mlx_input"], source)
            terms["mlx_output"] = max(terms["mlx_output"], output)
    for name, entry in cached.items():
        if name.rpartition(".")[0] not in quantised:
            terms["converted"] = max(terms["converted"], entry["bytes"])
    return terms


def mlx_build_estimate(terms: Mapping[str, Any]) -> dict:
    """`Need::estimate_mlx_build` of `budget.rs` over the build terms of
    `mlx_build_terms`: the largest wrapped range, the larger of an nvfp4
    tensor's output twice and `mlx_quantize`'s input and output, the
    largest bf16 output staged, the tables, the write buffer and MLX's
    runtime."""
    estimate_ = {
        "weight_bytes": terms["wrapped"],
        "copy_bytes": max(2 * terms["nvfp4_output"], terms["mlx_input"] + terms["mlx_output"]),
        "staging_bytes": terms["converted"],
        "table_bytes": terms["vocab"] * TABLE_BYTES_PER_ENTRY + RUNTIME_BYTES,
        "activation_bytes": BUILD_BUFFER_BYTES,
        "runtime_bytes": MLX_RUNTIME_BYTES,
    }
    return {"source": BUILD_ESTIMATE_SOURCE_MLX, **estimate_, "bytes": sum(estimate_.values())}


def source_tensors(model_dir: Path) -> dict[str, dict]:
    """The published tensors of every weight file of `model_dir` with their
    bytes, from the safetensors headers (`weight_files`' rule)."""
    tensors: dict[str, dict] = {}
    for path in weight_files(model_dir):
        tensors.update(safetensors_tensors(path))
    return tensors


def page_bytes() -> int:
    """The bytes of a page, `crate::gpu::page_size` (16 384 on Apple Silicon)."""
    return os.sysconf("SC_PAGE_SIZE")


def generative_estimates(
    config: Mapping[str, Any], settings: Mapping[str, Any], cached: Path, model_dir: Path
) -> tuple[dict, dict, dict]:
    """The estimates of a generative configuration over its cached file
    `cached` (module header, "The generative configurations"): the load's,
    the build term, and the build's file term. On the MLX path the cache
    limit the runtime reports in `settings` must equal the cache term of the
    transcription, the check that the two did not drift apart."""
    file_bytes = os.stat(cached).st_size
    backend = settings.get("backend")
    if backend == BACKEND_MLX:
        tensors = safetensors_tensors(cached)
        load = mlx_generate_estimate(config, file_bytes, max(entry["bytes"] for entry in tensors.values()))
        if settings.get("cache_limit_bytes") != load["cache_bytes"]:
            raise MemoryRunError(
                f"the runtime applied the MLX cache limit {settings.get('cache_limit_bytes')!r} and the transcription of "
                f"Need::estimate_mlx_generate gives the cache term {load['cache_bytes']}; runtime/src/weights/budget.rs "
                "and bench/harness/memory.py disagree"
            )
        terms = mlx_build_terms(tensors, source_tensors(model_dir), page_bytes(), _decoder(config)["vocab"])
        build = mlx_build_estimate(terms)
        if terms["wrapped_tensor"] is None:
            term = {"rule": BUILD_FILE_TERM_RULE_UNWRAPPED, "files": [], "bytes": 0}
        else:
            term = {"rule": BUILD_FILE_TERM_RULE_WRAPPED, "tensor": terms["wrapped_tensor"], "files": [], "bytes": terms["wrapped"]}
        return load, build, term
    if backend == BACKEND_LLAMACPP:
        load = llama_generate_estimate(config, file_bytes)
        return load, quantise_build_estimate(config), {"rule": BUILD_FILE_TERM_RULE_QUANTISED, "files": [], "bytes": 0}
    raise MemoryRunError(f"a generative configuration's settings name the backend {backend!r}; the paths are mlx and llamacpp")


def configuration_estimate(config: Mapping[str, Any], weight_bytes: int, settings: Mapping[str, Any]) -> dict:
    """The estimate of the configuration whose record carries `settings`:
    the MLX path's where `settings.backend` names it, with the cache rule
    and the memory limit its settings carry, the llama.cpp path's over the
    cached file's `weight_bytes` where it names that, else the own path's."""
    if settings.get("backend") == BACKEND_LLAMACPP:
        return llama_estimate(config, weight_bytes)
    if settings.get("backend") != BACKEND_MLX:
        return estimate(config, weight_bytes)
    multiple = settings.get("cache_multiple")
    memory_limit = settings.get("memory_limit_bytes")
    if (multiple is not None and (type(multiple) is not int or multiple < 0)) or type(memory_limit) is not int:
        raise MemoryRunError(
            f"an MLX configuration's settings carry the cache multiple {multiple!r} and the memory limit "
            f"{memory_limit!r}; the estimate needs a non-negative integer or null and a byte count"
        )
    return mlx_estimate(config, multiple, memory_limit)


# --- The run ---------------------------------------------------------------------------


def budget_verdicts(reading_bytes: int) -> list[dict]:
    return [
        {"tier": tier, "budget_bytes": budget, "verdict": VERDICT_WITHIN if reading_bytes <= budget else VERDICT_OVER}
        for tier, budget in BUDGETS
    ]


def memory_record(
    *,
    model: str,
    configuration: str,
    info: ProjectInfo,
    started: datetime,
    request_set: Any,
    machine_report: machine.MachineReport,
    run: Mapping[str, float],
    readings: Mapping[str, Any],
    file_term_: Mapping[str, Any],
    estimate_: Mapping[str, Any],
) -> dict:
    """The record of one run (module header, "The record")."""
    reading = int(readings["peak_footprint_bytes"]) + int(file_term_["bytes"])
    difference = int(estimate_["bytes"]) - reading
    reading_rule = READING_RULE_COPIED if copies_weights(file_term_) else READING_RULE
    return {
        "schema": SCHEMA,
        "model": model,
        "project": PROJECT,
        "configuration": configuration,
        "project_version": info.version,
        "date": protocol.iso_date(started),
        "session": {"id": protocol.session_id(started)},
        "request_set": records.request_set_field(request_set),
        "machine": machine_report.as_record(),
        "settings": dict(info.settings),
        "model_files": [{"path": file.path, "sha256": file.sha256} for file in info.model_files],
        "run": dict(run),
        "readings": dict(readings),
        "file_term": dict(file_term_),
        "reading": {"rule": reading_rule, "bytes": reading},
        "budgets": budget_verdicts(reading),
        "estimate": {**dict(estimate_), "difference_bytes": difference, "above_reading": difference >= 0},
    }


def run_model(
    *,
    model: Mapping[str, Any],
    models: manifest.Manifest,
    module: Any,
    requests_root: Path,
    models_root: Path,
    out: Path,
    started: datetime,
    readers: protocol.Readers | None,
    machine_check: Callable[[], machine.MachineReport],
    configurations: Sequence[str] | None = None,
) -> list[Path]:
    """Run one model in every configuration the adapter module names, or in
    the `configurations` a measurement names in their place, and write one
    record each (module header, "The run"); an empty list where asirl cannot
    run the model, with the reason printed."""
    request_set, _ = protocol.read_request_set(requests_root, model)

    def context(configuration: str | None) -> AdapterContext:
        return AdapterContext(
            model=model, manifest=models, request_set=request_set, repository_root=Path.cwd(), configuration=configuration
        )

    candidates = getattr(module, "candidates", None)
    try:
        if configurations:
            names: list[str | None] = list(configurations)
        elif candidates is None:
            names = [None]
        else:
            names = [entry.name for entry in candidates(context(None))]
    except (DoesNotTakePart, CannotRun) as reason:
        print(f"{model['name']}: no memory record, {PROJECT} cannot run it: {reason}")
        return []
    if not names:
        raise AdapterContractError(f"{PROJECT}: candidates() names no configuration for {model['name']}")
    wraps = getattr(module, "wraps_weight_files", None)
    if wraps is None:
        raise AdapterContractError(
            f"{PROJECT}: the adapter module has no function wraps_weight_files(configuration), which the file term needs"
        )
    builds = getattr(module, "builds_cached_file", None)
    readers = readers or SystemReaders()
    written = []
    for name in names:
        try:
            adapter: Adapter = module.create(context(name))
        except (DoesNotTakePart, CannotRun) as reason:
            print(f"{model['name']}: no memory record, {PROJECT} cannot run it: {reason}")
            return written
        if adapter.project != PROJECT:
            raise AdapterContractError(f"the adapter for {PROJECT} names itself {adapter.project}")
        written.append(
            run_configuration(
                model=model,
                adapter=adapter,
                wraps_weight_files=bool(wraps(adapter.configuration)),
                builds_cached_file=builds is not None and bool(builds(adapter.configuration)),
                request_set=request_set,
                models_root=models_root,
                out=out,
                started=started,
                readers=readers,
                machine_check=machine_check,
            )
        )
    return written


def run_configuration(
    *,
    model: Mapping[str, Any],
    adapter: Adapter,
    wraps_weight_files: bool,
    request_set: Any,
    models_root: Path,
    out: Path,
    started: datetime,
    readers: protocol.Readers,
    machine_check: Callable[[], machine.MachineReport],
    builds_cached_file: bool = False,
) -> Path:
    """One run of `adapter` behind the machine check, and its record; for a
    configuration that loads a cached file, the build reading first, in an
    empty cache directory under the run's own temporary directory (module
    header, "The build reading")."""
    report = machine_check()
    if report.checked and report.failures:
        raise protocol.MachineNotReady("the machine is not ready: " + "; ".join(report.failures))
    model_dir = models_root / model["dir"]
    if not builds_cached_file:
        measured = _measure(adapter, request_set.requests, readers)
        files = mapped_weight_files(model_dir, [{"path": file.path} for file in measured.info.model_files])
        term = file_term(files, wraps_weight_files)
        weight_bytes = sum(entry["bytes"] for entry in files)
        return _write_record(model, adapter, measured, request_set, started, report, term, weight_bytes, model_dir, out, build=None)
    use_cache_dir = getattr(adapter, "use_cache_dir", None)
    if use_cache_dir is None:
        raise AdapterContractError(
            f"{PROJECT}: the configuration {adapter.configuration} loads a cached file, and the adapter has no "
            "use_cache_dir(path), which the build reading needs"
        )
    config = read_config(model_dir)
    with tempfile.TemporaryDirectory(prefix="asirl-memory-cache-") as scratch:
        cache_dir = Path(scratch)
        use_cache_dir(cache_dir)
        build = _build_reading(adapter, readers)
        measured = _measure(adapter, request_set.requests, readers)
        state = _cache_state(measured.info)
        if state != "hit":
            raise MemoryRunError(f"{PROJECT}: the load after the build reports the cache state {state!r}, not 'hit'")
        build["hit_load_footprint_bytes"] = measured.load_footprint
        cached = cached_files(cache_dir)
        if wraps_weight_files:
            term = {"rule": FILE_TERM_RULE_CACHED, "files": cached, "bytes": sum(entry["bytes"] for entry in cached)}
        else:
            # A cached MLX configuration is read as the MLX path is: the
            # path copies the cached file's tensors (module header, "The
            # generative configurations").
            term = file_term([], wraps_weight_files=False)
        if config.get("model_type") in GENERATIVE_TYPES:
            load, build_term, build_file_term = generative_estimates(config, measured.info.settings, Path(cached[0]["path"]), model_dir)
            source = BUILDING_LOAD_ESTIMATE_SOURCE_GENERATE
        else:
            load = configuration_estimate(config, term["bytes"], measured.info.settings)
            build_term, build_file_term = build_estimate(config), {"rule": BUILD_FILE_TERM_RULE, "files": [], "bytes": 0}
            source = BUILDING_LOAD_ESTIMATE_SOURCE
        _complete_build(build, build_file_term)
        build["estimate"] = building_load_estimate(load["bytes"], build_term, build["reading"]["bytes"], source)
        return _write_record(
            model, adapter, measured, request_set, started, report, term, term["bytes"], model_dir, out, build=build, estimate_=load
        )


class _Measured:
    """What one ordinary run read: the info, the times and the readings."""

    def __init__(self, **fields: Any) -> None:
        self.__dict__.update(fields)


def _measure(adapter: Adapter, requests: Sequence[Any], readers: protocol.Readers) -> _Measured:
    """Load, warm-up, the timed pass, unload, with the memory read after the
    load and after each pass (module header, "The run")."""
    peak_footprint = 0
    largest_resident = 0
    loaded = False

    def read_memory() -> int:
        nonlocal peak_footprint, largest_resident
        memory = readers.memory(adapter.process_id())
        peak_footprint = max(peak_footprint, memory.peak_footprint_bytes)
        largest_resident = max(largest_resident, memory.resident_bytes)
        return memory.peak_footprint_bytes

    loading_seconds = adapter.load()
    loaded = True
    try:
        info = protocol.checked_info(PROJECT, adapter.info())
        load_footprint = read_memory()
        warmup = adapter.run(requests)
        read_memory()
        timed = adapter.run(requests)
        read_memory()
        loaded = False
        wait4_peak = adapter.unload()
    finally:
        if loaded:
            adapter.unload()
    for result in (warmup, timed):
        if [outcome.request_id for outcome in result.outcomes] != [request.id for request in requests]:
            raise AdapterContractError(f"{PROJECT}: a run does not report one outcome per request in order")
    if wait4_peak is not None:
        resident, source = max(wait4_peak, largest_resident), records.RESIDENT_FROM_WAIT4
    else:
        resident, source = largest_resident, records.RESIDENT_FROM_SAMPLES
    return _Measured(
        info=info,
        loading_seconds=loading_seconds,
        warmup=warmup,
        timed=timed,
        load_footprint=load_footprint,
        readings={"peak_footprint_bytes": peak_footprint, "peak_resident_bytes": resident, "peak_resident_source": source},
    )


def _cache_state(info: ProjectInfo) -> Any:
    """The cache state the runner reports under `details.cache.state`."""
    cache = info.details.get("cache") if isinstance(info.details, Mapping) else None
    return cache.get("state") if isinstance(cache, Mapping) else None


def _build_reading(adapter: Adapter, readers: protocol.Readers) -> dict:
    """The load that builds the cached file, its footprint read after the
    load, and the build block of the record (module header, "The build
    reading")."""
    loading_seconds = adapter.load()
    loaded = True
    try:
        info = protocol.checked_info(PROJECT, adapter.info())
        footprint = readers.memory(adapter.process_id()).peak_footprint_bytes
        loaded = False
        adapter.unload()
    finally:
        if loaded:
            adapter.unload()
    state = _cache_state(info)
    if state != "built":
        raise MemoryRunError(f"{PROJECT}: the load into the empty cache directory reports the cache state {state!r}, not 'built'")
    seconds = info.details["cache"].get("build_seconds")
    if type(seconds) not in (int, float) or seconds < 0:
        raise MemoryRunError(f"{PROJECT}: the load that built reports the build's seconds {seconds!r}")
    return {
        "cache_state": state,
        "build_seconds": seconds,
        "loading_seconds": loading_seconds,
        "readings": {"peak_footprint_bytes": footprint},
    }


def _complete_build(build: dict, file_term_: Mapping[str, Any]) -> None:
    """The build block's file term `file_term_`, its ruled reading (the
    build's peak footprint plus that term) and the verdicts of the reading
    (module header, "The build reading")."""
    reading = build["readings"]["peak_footprint_bytes"] + int(file_term_["bytes"])
    build["file_term"] = dict(file_term_)
    build["reading"] = {"rule": BUILD_READING_RULE, "bytes": reading}
    build["budgets"] = budget_verdicts(reading)


def _write_record(
    model: Mapping[str, Any],
    adapter: Adapter,
    measured: _Measured,
    request_set: Any,
    started: datetime,
    report: machine.MachineReport,
    term: Mapping[str, Any],
    weight_bytes: int,
    model_dir: Path,
    out: Path,
    *,
    build: Mapping[str, Any] | None,
    estimate_: Mapping[str, Any] | None = None,
) -> Path:
    """The record of one measured run, with the build block where the run
    made one; the estimate is `estimate_` where the caller computed it, else
    the configuration's with the weight term `weight_bytes`."""
    info = measured.info
    if estimate_ is None:
        estimate_ = configuration_estimate(read_config(model_dir), weight_bytes, info.settings)
    record = memory_record(
        model=model["name"],
        configuration=adapter.configuration,
        info=info,
        started=started,
        request_set=request_set,
        machine_report=report,
        run={
            "loading_seconds": measured.loading_seconds,
            "warmup_seconds": measured.warmup.seconds,
            "timed_seconds": measured.timed.seconds,
        },
        readings=measured.readings,
        file_term_=term,
        estimate_=estimate_,
    )
    if build is not None:
        record["build"] = dict(build)
    return write(record, out / model["dir"])


# --- The record --------------------------------------------------------------------------


def problems(record: Any) -> list[str]:
    """Name everything in which `record` departs from the layout or its
    arithmetic. An empty list is a valid record."""
    if not isinstance(record, dict):
        return ["the record is not a JSON object"]
    found: list[str] = []
    check = records._Check(record, found)
    check.equal("schema", SCHEMA)
    # A record written before the rename names the project's old name and
    # is held to the same layout (`records.PROJECT_ALIASES`).
    project = record.get("project")
    if not isinstance(project, str) or records.project_name(project) != PROJECT:
        found.append(f"project is not {PROJECT!r}")
    for key in ("model", "configuration", "project_version", "date"):
        check.text(key)
    session = check.mapping("session")
    if session is not None:
        records._Check(session, found, "session.").text("id")
    request_set = check.mapping("request_set")
    if request_set is not None:
        inner = records._Check(request_set, found, "request_set.")
        inner.text("path")
        inner.sha256("sha256")
        inner.text("kind")
        inner.count("requests", minimum=1)
    if check.mapping("machine") is not None:
        found.extend(records.machine_problems(record["machine"]))
    settings = check.mapping("settings")
    model_files = record.get("model_files")
    if not isinstance(model_files, list) or not model_files:
        found.append("model_files is not a non-empty list")
    else:
        for index, model_file in enumerate(model_files):
            if not isinstance(model_file, dict):
                found.append(f"model_files[{index}] is not an object")
                continue
            inner = records._Check(model_file, found, f"model_files[{index}].")
            inner.text("path")
            inner.sha256("sha256")
    run = check.mapping("run")
    if run is not None:
        inner = records._Check(run, found, "run.")
        for key in ("loading_seconds", "warmup_seconds", "timed_seconds"):
            inner.seconds(key)

    readings = check.mapping("readings")
    footprint = None
    if readings is not None:
        inner = records._Check(readings, found, "readings.")
        inner.count("peak_footprint_bytes", minimum=1)
        inner.count("peak_resident_bytes", minimum=1)
        if readings.get("peak_resident_source") not in (records.RESIDENT_FROM_WAIT4, records.RESIDENT_FROM_SAMPLES):
            found.append("readings.peak_resident_source names neither of the two sources")
        footprint = readings.get("peak_footprint_bytes")

    term = check.mapping("file_term")
    term_bytes = None
    copied = False
    if term is not None:
        inner = records._Check(term, found, "file_term.")
        inner.text("rule")
        copied = copies_weights(term)
        files = term.get("files")
        if copied:
            # The zero term of a copying configuration (module header).
            inner.equal("bytes", 0)
            if files != []:
                found.append("file_term.files is not empty under the rule of a configuration that copies its weights")
            if settings is not None:
                records._Check(settings, found, "settings.").count("cache_limit_bytes", minimum=0, nullable=True)
        elif not isinstance(files, list) or not files:
            inner.count("bytes", minimum=1)
            found.append("file_term.files is not a non-empty list")
        else:
            inner.count("bytes", minimum=1)
            total = 0
            for index, entry in enumerate(files):
                if not isinstance(entry, dict):
                    found.append(f"file_term.files[{index}] is not an object")
                    continue
                entry_check = records._Check(entry, found, f"file_term.files[{index}].")
                entry_check.text("path")
                entry_check.count("bytes", minimum=1)
                if type(entry.get("bytes")) is int:
                    total += entry["bytes"]
            if type(term.get("bytes")) is int and term["bytes"] != total:
                found.append("file_term.bytes is not the sum of its files")
        term_bytes = term.get("bytes")

    reading = check.mapping("reading")
    reading_bytes = None
    if reading is not None:
        inner = records._Check(reading, found, "reading.")
        inner.text("rule")
        inner.count("bytes", minimum=1)
        if (reading.get("rule") in _spellings(READING_RULE_COPIED)) != copied:
            found.append("reading.rule does not follow from file_term.rule: the footprint alone goes with the zero file term")
        reading_bytes = reading.get("bytes")
        if type(footprint) is int and type(term_bytes) is int and reading_bytes != footprint + term_bytes:
            found.append("reading.bytes is not the peak footprint plus the file term")

    budgets = record.get("budgets")
    if not isinstance(budgets, list) or [entry.get("tier") for entry in budgets if isinstance(entry, dict)] != [
        tier for tier, _ in BUDGETS
    ]:
        found.append(f"budgets does not list the tiers {', '.join(tier for tier, _ in BUDGETS)} in order")
    else:
        for (tier, budget), entry in zip(BUDGETS, budgets):
            inner = records._Check(entry, found, f"budgets[{tier}].")
            inner.equal("budget_bytes", budget)
            verdict = entry.get("verdict")
            if verdict not in VERDICTS:
                found.append(f"budgets[{tier}].verdict is {verdict!r}, not one of {', '.join(VERDICTS)}")
            elif type(reading_bytes) is int and verdict != (VERDICT_WITHIN if reading_bytes <= budget else VERDICT_OVER):
                found.append(f"budgets[{tier}].verdict does not follow from the reading and the budget")

    estimate_ = check.mapping("estimate")
    if estimate_ is not None:
        inner = records._Check(estimate_, found, "estimate.")
        inner.text("source")
        inner.count("max_length", minimum=1)
        inner.count("sequences", minimum=1)
        # The rows of the largest batch, written since plan step 44; a
        # record of step 43 carries the unbounded batch and no such field.
        if "batch_tokens" in estimate_:
            inner.count("batch_tokens", minimum=1)
        # The MLX path's estimate carries its six terms, the weight term zero
        # and the cache term zero under the tight limit; the llama.cpp path's
        # five, its copy term zero; the own path's four, and so does every
        # record written before step 8.
        mlx = estimate_.get("backend") == BACKEND_MLX
        llama = estimate_.get("backend") == BACKEND_LLAMACPP
        if "backend" in estimate_ and not (mlx or llama):
            found.append(
                f"estimate.backend is {estimate_.get('backend')!r}; only {BACKEND_MLX!r} and {BACKEND_LLAMACPP!r} are written"
            )
        # An MLX estimate written since issue 261122-1600 carries the host
        # staging of the copies as a seventh term; the earlier ones, six.
        if mlx and "staging_bytes" in estimate_:
            terms = ESTIMATE_TERMS_MLX_STAGED
        else:
            terms = ESTIMATE_TERMS_MLX if mlx else ESTIMATE_TERMS_LLAMA if llama else ESTIMATE_TERMS
        for key in terms:
            zero_allowed = (key in ("weight_bytes", "runtime_bytes", "cache_bytes") and mlx) or (key == "copy_bytes" and llama)
            inner.count(key, minimum=0 if zero_allowed else 1)
        if llama:
            inner.equal("copy_bytes", 0)
            if term is not None and term.get("rule") != FILE_TERM_RULE_CACHED:
                found.append("estimate.backend names the llama.cpp path, and the file term is not the cached file's")
        if mlx:
            inner.equal("weight_bytes", 0)
            inner.text("cache_rule")
            if not copied:
                found.append("estimate.backend names the MLX path, and the file term is not the zero term of a copying configuration")
        inner.count("bytes", minimum=1)
        inner.integer("difference_bytes")
        inner.typed("above_reading", bool)
        if all(type(estimate_.get(key)) is int for key in terms + ("bytes",)):
            if estimate_["bytes"] != sum(estimate_[key] for key in terms):
                found.append(f"estimate.bytes is not the sum of its {TERM_COUNT_WORDS[len(terms)]} terms")
            # A copying configuration's weight term is the files' bytes, which
            # its zero file term no longer states; the term is then held to
            # being a count alone (above).
            if not copied and type(term_bytes) is int and estimate_["weight_bytes"] != term_bytes:
                found.append("estimate.weight_bytes is not the file term")
            if type(reading_bytes) is int and type(estimate_.get("difference_bytes")) is int:
                if estimate_["difference_bytes"] != estimate_["bytes"] - reading_bytes:
                    found.append("estimate.difference_bytes is not the estimate minus the reading")
                if estimate_.get("above_reading") != (estimate_["difference_bytes"] >= 0):
                    found.append("estimate.above_reading does not follow from difference_bytes")
    if "build" in record:
        found.extend(build_problems(record["build"]))
    return found


def build_problems(build: Any) -> list[str]:
    """Name everything in which a record's `build` block departs from its
    layout and arithmetic (module header, "The build reading")."""
    if not isinstance(build, dict):
        return ["build is not an object"]
    found: list[str] = []
    check = records._Check(build, found, "build.")
    check.equal("cache_state", "built")
    check.seconds("build_seconds")
    check.seconds("loading_seconds")
    check.count("hit_load_footprint_bytes", minimum=1)
    readings = check.mapping("readings")
    footprint = None
    if readings is not None:
        records._Check(readings, found, "build.readings.").count("peak_footprint_bytes", minimum=1)
        footprint = readings.get("peak_footprint_bytes")
    term = check.mapping("file_term")
    if term is not None:
        inner = records._Check(term, found, "build.file_term.")
        # Zero where the build reads its source on the CPU (the f16 cast, the
        # quantised GGUF), the largest wrapped nvfp4 range on the MLX build.
        if term.get("rule") == BUILD_FILE_TERM_RULE_WRAPPED:
            inner.count("bytes", minimum=1)
            inner.text("tensor")
        elif term.get("rule") in BUILD_FILE_TERM_RULES_ZERO:
            inner.equal("bytes", 0)
        else:
            found.append("build.file_term.rule is none of the build's rules")
        if term.get("files") != []:
            found.append("build.file_term.files is not empty under the rule of the build")
    reading = check.mapping("reading")
    reading_bytes = None
    if reading is not None:
        inner = records._Check(reading, found, "build.reading.")
        inner.equal("rule", BUILD_READING_RULE)
        inner.count("bytes", minimum=1)
        reading_bytes = reading.get("bytes")
        if type(footprint) is int and term is not None and type(term.get("bytes")) is int:
            if reading_bytes != footprint + term["bytes"]:
                found.append("build.reading.bytes is not the build's peak footprint plus its file term")
    budgets = build.get("budgets")
    if type(reading_bytes) is int and budgets != budget_verdicts(reading_bytes):
        found.append("build.budgets do not follow from the build's reading and the budgets of C8")
    estimate_ = check.mapping("estimate")
    if estimate_ is not None:
        inner = records._Check(estimate_, found, "build.estimate.")
        inner.text("source")
        # Since issue 261122-1600 the estimate is that of the load that
        # built, the load's estimate beside the build term, held to the
        # reading; a record written before carries the build term alone and
        # no difference, and is read as written.
        whole = "load_bytes" in estimate_
        if not whole:
            terms = BUILD_ESTIMATE_TERMS
        elif "weight_bytes" in estimate_:
            terms = BUILDING_LOAD_ESTIMATE_TERMS_MLX
            # The MLX build's weight term is its file term, the wrapped range.
            if term is not None and type(term.get("bytes")) is int and estimate_.get("weight_bytes") != term["bytes"]:
                found.append("build.estimate.weight_bytes is not the build's file term")
            if term is not None and term.get("rule") not in (BUILD_FILE_TERM_RULE_WRAPPED, BUILD_FILE_TERM_RULE_UNWRAPPED):
                found.append("build.file_term.rule is not a rule of the MLX build")
        else:
            terms = BUILDING_LOAD_ESTIMATE_TERMS
            if term is not None and term.get("rule") in (BUILD_FILE_TERM_RULE_WRAPPED, BUILD_FILE_TERM_RULE_UNWRAPPED):
                found.append("build.file_term.rule is a rule of the MLX build, and the estimate is not the MLX build's")
        # Zero only where the MLX build wrapped nothing: its weight term is
        # the zero file term then.
        unwrapped = term is not None and term.get("rule") == BUILD_FILE_TERM_RULE_UNWRAPPED
        for key in terms:
            inner.count(key, minimum=0 if unwrapped and key == "weight_bytes" else 1)
        inner.count("bytes", minimum=1)
        if whole:
            inner.integer("difference_bytes")
            inner.typed("above_reading", bool)
        if all(type(estimate_.get(key)) is int for key in terms + ("bytes",)):
            if estimate_["bytes"] != sum(estimate_[key] for key in terms):
                found.append(f"build.estimate.bytes is not the sum of its {TERM_COUNT_WORDS[len(terms)]} terms")
            if whole and type(reading_bytes) is int and type(estimate_.get("difference_bytes")) is int:
                if estimate_["difference_bytes"] != estimate_["bytes"] - reading_bytes:
                    found.append("build.estimate.difference_bytes is not the estimate minus the build reading")
                if estimate_.get("above_reading") != (estimate_["difference_bytes"] >= 0):
                    found.append("build.estimate.above_reading does not follow from difference_bytes")
    return found


ESTIMATE_TERMS = ("weight_bytes", "copy_bytes", "table_bytes", "activation_bytes")
ESTIMATE_TERMS_MLX = ESTIMATE_TERMS + ("runtime_bytes", "cache_bytes")
ESTIMATE_TERMS_MLX_STAGED = ESTIMATE_TERMS_MLX + ("staging_bytes",)
ESTIMATE_TERMS_LLAMA = ESTIMATE_TERMS + ("runtime_bytes",)
BUILD_ESTIMATE_TERMS = ("table_bytes", "activation_bytes")
BUILD_ESTIMATE_TERMS_MLX = ("weight_bytes", "copy_bytes", "staging_bytes", "table_bytes", "activation_bytes", "runtime_bytes")
BUILDING_LOAD_ESTIMATE_TERMS = ("load_bytes",) + BUILD_ESTIMATE_TERMS
BUILDING_LOAD_ESTIMATE_TERMS_MLX = ("load_bytes",) + BUILD_ESTIMATE_TERMS_MLX
TERM_COUNT_WORDS = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven"}


def check(record: Any) -> None:
    found = problems(record)
    if found:
        raise MemoryRecordError("; ".join(found))


def record_name(record: Mapping[str, Any]) -> str:
    return f"{record['session']['id']}-{record['project']}-{record['configuration']}.json"


def write(record: Mapping[str, Any], directory: str | Path) -> Path:
    """Check the record and write it; an existing file is never overwritten."""
    check(record)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / record_name(record)
    text = json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    with open(path, "x", encoding="utf-8", newline="\n") as file:
        file.write(text)
    return path


def read(path: str | Path) -> dict:
    """Read one memory record and check it."""
    try:
        record = json.loads(Path(path).read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise MemoryRecordError(f"{path}: not a JSON file: {error}") from error
    found = problems(record)
    if found:
        raise MemoryRecordError(f"{path}: " + "; ".join(found))
    return record


def frozen_problems(record: Mapping[str, Any], frozen: Mapping[str, str]) -> list[str]:
    """Compare the record's request-set hash with the frozen one for the
    model's set: the frozen file names `<directory>/requests.jsonl` below
    `bench/requests/`, the record the path from the repository root."""
    parts = Path(record["request_set"]["path"]).parts
    name = "/".join(parts[-2:])
    if name not in frozen:
        return [f"the request set {record['request_set']['path']} is not named in FROZEN.sha256"]
    if frozen[name] != record["request_set"]["sha256"]:
        return [f"the request set's SHA-256 differs from the frozen one for {name}"]
    return []


# --- Command line ----------------------------------------------------------------------


def main(
    arguments: Sequence[str] | None = None,
    *,
    find_module: Callable[[str, str], Any] = protocol.find_adapter_module,
    readers: protocol.Readers | None = None,
    machine_check: Callable[[], machine.MachineReport] | None = None,
    now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
) -> int:
    """The keyword parameters exist for the tests, which hand in a fake
    adapter module, stand-in readers, a stand-in machine check and a fixed
    clock."""
    parser = argparse.ArgumentParser(
        prog="python3 -B -m bench.harness.memory",
        description="Measure asirl's peak memory per model against the budgets of C8, or check memory records.",
    )
    parser.add_argument("--check", nargs="+", metavar="PATH", help="memory records or directories to check")
    parser.add_argument("--frozen", default=FROZEN_REQUESTS, help="the frozen request sets, for --check")
    chosen = parser.add_mutually_exclusive_group()
    chosen.add_argument("--model", help="one model, by its name or its directory name")
    chosen.add_argument("--part", choices=manifest.PARTS, help="every model of one part")
    parser.add_argument("--manifest", default="bench/models.toml", help="the model manifest")
    parser.add_argument("--requests", default="bench/requests", help="the directory of the request sets")
    parser.add_argument("--models", default=MODELS_ROOT, help="the directory of the downloaded models")
    parser.add_argument("--out", default=MEMORY_ROOT, help="the directory the records go to, one subdirectory per model")
    parser.add_argument(
        "--configurations",
        help="asirl's configurations to measure, separated by commas, in place of the adapter's candidates: "
        "how a measurement reaches the cache-limit configurations, which no candidate list names",
    )
    parser.add_argument(
        "--skip-machine-checks",
        action="store_true",
        help="record the machine state without checking it; the record says so",
    )
    options = parser.parse_args(arguments)

    if options.check:
        if options.model or options.part:
            parser.error("--check takes neither --model nor --part")
        return _check_files(options.check, options.frozen)
    if not options.model and not options.part:
        parser.error("--model or --part is required unless --check is given")
    if machine_check is None:
        machine_check = machine.read_unchecked if options.skip_machine_checks else machine.check
    try:
        models = manifest.load(options.manifest)
        if options.model:
            chosen_models = [models.model(options.model)]
        else:
            chosen_models = [model for model in models.models if manifest.part_of(model) == options.part]
        previous: datetime | None = None
        for model in chosen_models:
            started = protocol._next_start(now(), previous)
            previous = started
            paths = run_model(
                model=model,
                models=models,
                module=find_module(PROJECT, manifest.part_of(model)),
                requests_root=Path(options.requests),
                models_root=Path(options.models),
                out=Path(options.out),
                started=started,
                readers=readers,
                machine_check=machine_check,
                configurations=[name for name in (options.configurations or "").split(",") if name] or None,
            )
            for path in paths:
                record = read(path)
                verdicts = ", ".join(f"{entry['tier']} {entry['verdict']}" for entry in record["budgets"])
                print(f"{path}  reading {record['reading']['bytes']} bytes; {verdicts}; estimate {record['estimate']['bytes']} bytes")
    except OSError as error:
        print(f"error: {error.filename}: {error.strerror}", file=sys.stderr)
        return 1
    except (
        MemoryRunError,
        protocol.ProtocolError,
        AdapterContractError,
        AdapterError,
        RequestFileError,
        manifest.ManifestError,
        records.RecordError,
        machine.MachineError,
        ReaderError,
    ) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


def _check_files(names: Sequence[str], frozen_file: str) -> int:
    files: list[Path] = []
    for name in names:
        path = Path(name)
        if path.is_dir():
            files.extend(sorted(path.rglob("*.json")))
        else:
            files.append(path)
    if not files:
        print("no memory record found", file=sys.stderr)
        return 1
    try:
        frozen = closeness.frozen_hashes(frozen_file)
    except (OSError, closeness.ClosenessError) as error:
        print(f"FAILED  {error}", file=sys.stderr)
        return 1
    failed = 0
    for path in files:
        try:
            record = read(path)
            found = frozen_problems(record, frozen)
            if found:
                raise MemoryRecordError(f"{path}: " + "; ".join(found))
        except (MemoryRecordError, OSError) as error:
            failed += 1
            print(f"FAILED  {error}", file=sys.stderr)
        else:
            verdicts = ", ".join(f"{entry['tier']} {entry['verdict']}" for entry in record["budgets"])
            above = "above" if record["estimate"]["above_reading"] else "BELOW"
            build = record.get("build", {}).get("estimate", {})
            built = ""
            if "above_reading" in build:
                built = "; build estimate " + ("above" if build["above_reading"] else "BELOW") + " the build reading"
            print(f"ok      {path}  reading {record['reading']['bytes']} bytes; {verdicts}; estimate {above} the reading{built}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
