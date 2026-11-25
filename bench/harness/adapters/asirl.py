"""asirl through its Go package: the adapter of the project `asirl` (plan
step 31, "asirl as a project of the harness").

asirl is the fifth project of the harness and is driven as the four
comparison projects are: `create(context)` builds the adapter, `run` times
the session, `results` serves the closeness measurement, and `make
configurations PROJECT=asirl MODEL=<m>` writes its closeness record and
selection record beside theirs. For every encoder model `candidates` names
one candidate, the routed configuration (module header, "The configuration
names"): the command writes a selection record for a project with
candidates only (`bench/harness/configurations.py`), the `compare-check` of
step 32 reads it, and a single candidate is selected without a screening,
so naming it costs no run. A generative model has the routed configuration
and, where the layer plan's step 19 names it apart, the 16 GB evidence
configuration (module header, "Generation"). The closeness record of asirl carries the flag
"the verdict does not decide participation" unset, because asirl's verdict
decides.

The adapter starts the Go program `build/asirl-go/asirl-runner`
(`bench/asirl-go/`, built by `make asirl-go` against the runtime library of
`make build`) as its child, one process per model with the model loaded
once, and drives it over standard input and output with one JSON object per
line, the wire shape of `bench/ort-go` (the protocol is in the runner's
header). The runner uses the Go package `go/asirl` alone, so asirl is timed
through its published interface, and it measures every time in its own
process; this adapter forwards requests and figures and takes no time of its
own.

What the record carries as the project version is the runtime build the
runner reports from the library itself (`asirl.Version()`: the crate version,
`+` and the first twelve characters of the commit the library was built
from, `.dirty` when its inputs differed from that commit), so that a
closeness record and a result record of the same build can be joined; the
build in words (commit, tree state, profile, deployment target) stands in
`settings.build` and `details.build`. The model files are every file of the
model's `files` table in the manifest, found through `Manifest.location`
under `models/<dir>/`, each checked against the manifest by size and by the
hash its entry carries (SHA-256, the git blob id, or both) before the first
load; the record carries their SHA-256.

What the project cannot run yet, the adapter says at `create`, so that a
run over a part records `cannot_run` for the model and goes on: a kind the
runner does not serve (the three encoder kinds are served from step 37 on,
generation from step 53), and an architecture the runtime has no path
for, read as `model_type` of the model's `config.json` and held to
`BUILT_MODEL_TYPES`, the list `Model::load` in `runtime/src/model/mod.rs`
accepts; the steps that bring up an architecture extend both.

Settings per model, taken from the manifest and passed to the runner as
flags: the token limit a text or pair is held to (`base.token_limit`: the
limit the run names, which the closeness run takes from the reference
record so that asirl answers in full what the reference answered in full,
else ax-k2-1's `token_cap` where it has one, else the model's `token_limit`,
the rule the llama.cpp and MLX adapters apply through the same function);
for an embedder the dimension the model must yield and the prefix per role;
for a token-label model the window settings of ax-k2-1, imported from
`bench/harness/adapters/ort.py` (`TOKEN_LABEL_SETTINGS`) as the MLX adapter
imports them, so that the three projects run the same windows: the window,
the stride, the geometry of the last window, whether the two special
positions are kept in the ids and labels, and the threshold of a head with
one score. The runtime implements the windows itself
(`runtime/src/pipeline/label_tokens.rs`), so the runner passes them on.

The configuration names (layer plan `261115-1524-…`, step 14). A
configuration is named `<backend>-<weights>`: `own-f16`, `mlx-f16` and
`llamacpp-f16`, the backend and the weights of a routing entry of the
manifest (`[models.routing.<class>]` of `bench/models.toml`). `candidates`
names exactly one, the entry of the chip class the runner reports
(`asirl-runner --chip-class`, the device's class from
`asirl.DeviceChipClass`), so `make configurations PROJECT=asirl` on either
machine measures the configuration the router loads there. `create` takes a
named configuration or, unnamed, the same routed one, and passes the
configuration's backend and weights to the runner as `--backend` and
`--weights`, which the runner hands the runtime as the load options
`backend` and `weights`: the configuration, and never the environment,
picks the backend, so one process can create adapters of several backends
(`make asirl-session`, issue `261117-1311-…`). A configuration whose
backend has no model code for the model's architecture or kind
(`manifest.BACKEND_CAPABILITIES`, the capability list the routing table
carries) cannot run. The runner reports the backend, route and weights the
library took (`details.backend`), and `info` holds them, and the class it
reports, to the configuration. The record's `settings` carry the backend,
the weights and the class. The experiment's names `default` and
`mlx-f16-cache` are not produced; the records that name them stay as
written.

The MLX path. Its shader library is the `mlx.metallib` that `make asirl-go`
places beside the runner. The result record's `settings` carry, besides the
backend, the mask form the runner reports from the environment, the load
(every floating-point parameter copied into MLX arrays as fp16, the three
projections fused), the pooling and the normalisation in the words the MLX
runner's record uses for the same facts, the cache rule with the two limits
the runtime applied, and the mlx-c and MLX versions the archives were built
from, read from the newest build record under `bench/results/mlxc-build/`.

The cache rule (layer plan `261115-1524-…`, step 8). The runtime sets MLX's
memory limit to the budget's available amount and its cache limit by the
rule `CacheRule::RULE` of `runtime/src/weights/budget.rs`, a multiple of the
model's MLX activation term, and reports both through
`asirl_model_backend_limits`; the runner carries them into
`details.backend`. The configuration `mlx-f16` is the runtime's own load
over MLX, the rule in force, and the runner's environment carries no
override. **The measurement configurations** the rule was chosen from are
each the same load with `ASIRL_MLX_CACHE_MULTIPLE` set: the multiples of
`MLX_CACHE_MULTIPLES` other than the rule's, named `mlx-f16-cache<k>x` (0,
the tight limit the runtime constant is measured under, then 1, 2 and 4),
and `mlx-f16-nocache`, whose cache limit is the memory limit. They are no
routing configuration: `candidates` never names them, so neither
`make configurations` nor `make compare` can select one (issue
`261117-2122-…`; `mlx-f16-nocache` read 41.15 GiB). `create` accepts them
by name alone (`MEASUREMENT_CONFIGURATIONS`), which is how a measurement
reaches them: `make mem MODEL=<m> CONFIGURATIONS=mlx-f16,mlx-f16-nocache`
(`bench/harness/memory.py --configurations`) or `make asirl-session`. The
adapter holds the cache limit the runtime reports to the one
`bench/harness/memory.py`'s transcription of the formula gives for the
configuration (the multiple times `memory.mlx_activation_bytes`, or the
reported memory limit for `mlx-f16-nocache`), so a record cannot carry a
limit the runtime did not apply or a transcription that drifted from
`budget.rs`. `wraps_weight_files` answers `memory.py`'s question per
configuration: `own-f16` wraps the mapped weight files as GPU buffers (the
invariant its file term rests on), the MLX configurations copy every weight
and wrap none.

The kernel variants (plan `261116-2028-…`, step 32). The own path's
kernels take their M2 defaults or their Apple9 macro set
(`runtime/src/gpu/variants.rs`). `own-f16` runs the M2 defaults
everywhere; `own-f16-a9.<k>.<k>`, the kernels sorted and named once from
`KERNELS` (the kernels with an Apple9 set; a name with any other kernel,
`linear` or `gate` among them, is no configuration), runs the Apple9 set
for the kernels named. The routed
configuration of an `own` entry is `own-f16`, or the `a9` name of the
entry's `apple9_kernels` where it lists any. The runner's flags carry
`--kernel-variants m2` or `--kernel-variants apple9:<k>,<k>` on every own
configuration, so the configuration and not the routing table picks the
set; the runner reports what the forward dispatches under
`details.backend.kernel_variants`, which `info` holds to the configuration
(every kernel named takes apple9, every other m2; "" off the own path) and
puts into every record's `settings["kernel_variants"]`.

The llama.cpp configuration (layer plan `261115-1524-…`, step 11).
`llamacpp-f16` serves the models the runtime's llama.cpp path serves
(`model_type` `qwen3` as an embedder); the runner's flags carry
`--cache-dir` with the cache directory `build/asirl-cache/` (git-ignored,
made by the runner where missing), where the load builds the f16 GGUF file
the path runs on and finds it on every later load. The runner reports the
cache state and the build's duration under `details.cache` (spec C5.9); the
adapter takes the backend's facts into `settings`. `wraps_weight_files`
answers that the configuration wraps a mapped file, the cached GGUF, and
`builds_cached_file` answers that it runs from a cached file, so that
`memory.py` makes its build reading in an empty directory of its own, which
it hands the adapter through `use_cache_dir`. The settings name the
llama.cpp release and commit the linked archives were built from, as the
newest build record with the status `built` under
`bench/results/llamacpp-build/` states them (`llama_cpp_version`,
`llama_cpp_commit`; spec C2.4), as an MLX configuration names mlx-c's and
MLX's. `ASIRL_LLAMACPP_UBATCH`, the
runtime's screening override, is removed from the runner's environment, so
a record carries the runtime's own value.

The chip class (companion plan
`261116-2028-plan-asirl-m2-floor-m3-machine-and-apple9-variants-v1.md`,
steps 29 and 30). The runner's `info` reply names the class the load ran
under, `m2` or `m3`, from `asirl_model_chip_class`; the adapter carries it
into `settings.chip_class`, so every closeness, result, selection and memory
record of asirl states the class the runtime chose beside the machine block
that names the machine (`bench/harness/machine.py`). A runner that names no
class, or another, is refused: it was built before step 29.

Generation (plan step 53). A generative model (`qwen3_5`, `mistral3`) runs
in a quantised configuration, `<backend>-<weights>` of its routing entry
(`mlx-nvfp4mo_mxfp8` for the 9B on both classes, `llamacpp-q8_0` for the
14B on the M2 class and `mlx-q8_g64` on the M3 class), from a file the
runtime builds once into the cache directory `build/asirl-cache/` and finds
on every later load, so the runner is given `--cache-dir` for it and
`builds_cached_file` answers yes. `candidates` names that configuration and,
where it differs, the 16 GB evidence configuration of the model, which the
manifest states in the comments of its routing entries and
`EVIDENCE_CONFIGURATIONS` restates: llama.cpp q5_k_m for the 14B on both
classes, none apart for the 9B, whose evidence is its routed configuration.
The runner (its header) generates each request through the Go package with
the option to continue past the end token set, so every request generates
exactly `max_tokens` tokens and reports the prompt's tokens, the generated
tokens and the stop cause, which the protocol holds to the token rule;
`first_piece_times` streams to the first non-empty piece; and
`most_likely_tokens` is served by the package's `Score`, so that `make
configurations PROJECT=asirl MODEL=<generative model>` writes asirl's
closeness record of the generation kind through the adapter that is timed.
The template, the tokenizer, the loop and the sampler are the runtime's own
on every backend. The record's `settings` carry the backend, the weights
and the versions of the archives the backend links, as an encoder
configuration's do; the cache state stays in `details.cache`.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any, Mapping, Sequence

from bench.harness import manifest, memory, raw, readers
from bench.harness.adapters.base import (
    Adapter,
    AdapterContext,
    AdapterContractError,
    AdapterError,
    Candidate,
    CannotRun,
    ModelFile,
    ProjectInfo,
    RequestOutcome,
    RunResult,
    token_limit,
)
from bench.harness.adapters.ort import TOKEN_LABEL_SETTINGS
from bench.harness.requests import (
    ENCODER_KINDS,
    KIND_EMBED,
    KIND_GENERATE,
    KIND_LABEL_PAIRS,
    KIND_LABEL_TOKENS,
    GenerateRequest,
    Request,
)

PROJECT = "asirl"

RUNNER = Path("build/asirl-go/asirl-runner")
BUILD_TARGET = "make asirl-go"
MODELS_ROOT = Path("models")

# The architectures the runtime loads today: the `model_type` values
# `Model::load` (runtime/src/model/mod.rs) binds to a path. The steps that
# bring up another architecture add it here and there: `bert` from step 30,
# `xlm-roberta` and `xlm-token` (wtpsplit's name for the same encoder,
# runtime/src/config.rs) from step 35, `gte` from step 38, `qwen3` (the
# decoder as an embedder) from step 41, `qwen3_5` and `mistral3` (the two
# generative models) from layer steps 21 and 22 with step 53.
BUILT_MODEL_TYPES = ("bert", "xlm-roberta", "xlm-token", "gte", "qwen3", "qwen3_5", "mistral3")

# The chip classes `asirl_model_chip_class` names (runtime/src/device.rs).
CHIP_CLASSES = ("m2", "m3")

# The kinds the runner serves: the three encoder kinds and generation.
SERVED_KINDS = (*ENCODER_KINDS, KIND_GENERATE)

# The 16 GB evidence configuration of a generative model where it differs
# from the routed one (module header, "Generation"), by model name: the
# comments of the model's routing entries in bench/models.toml state it
# (layer plan step 19), and the manifest has no field for it.
EVIDENCE_CONFIGURATIONS = {"ministral-3:14b": "llamacpp-q5_k_m"}

# The configuration names (module header): one per backend and weights of
# the routing entries, `<backend>-<weights>`.
BACKEND_OWN = "own"
BACKEND_MLX = "mlx"
BACKEND_LLAMACPP = "llamacpp"
MASK_FORM_VARIABLE = "ASIRL_MLX_MASK_FORM"
MLXC_BUILD_RECORDS = Path("bench/results/mlxc-build")
LLAMACPP_BUILD_RECORDS = Path("bench/results/llamacpp-build")


def configuration_name(backend: str, weights: str) -> str:
    """The configuration of a routing entry: `<backend>-<weights>`."""
    return f"{backend}-{weights}"


# Every routing configuration: each backend with each weights it offers.
ROUTING_CONFIGURATIONS = {
    configuration_name(backend, weights): (backend, weights)
    for backend in manifest.BACKENDS
    for weights in manifest.BACKEND_CAPABILITIES[backend]["weights"]
}
OWN_CONFIGURATION = configuration_name(BACKEND_OWN, "f16")

# The kernel variants (module header): the kernels with an Apple9 set, as
# `Kernel::with_apple9()` of runtime/src/gpu/variants.rs gives them (gate and
# linear have none: the M3 Max's sweep found no set that leads their M2
# defaults); every kernel the runtime has, as `Kernel::ALL` names them, which
# the runner may report with its variant; and the prefix of a configuration
# that runs some of `KERNELS` on their Apple9 set.
KERNELS = ("attention", "embed", "norm", "pool")
RUNTIME_KERNELS = ("attention", "embed", "gate", "linear", "norm", "pool")
APPLE9_PREFIX = f"{OWN_CONFIGURATION}-a9."


def apple9_configuration(kernels: Sequence[str]) -> str:
    """The own configuration that runs `kernels` on their Apple9 set:
    `own-f16` for none, `own-f16-a9.<k>.<k>` with the kernels sorted.
    A kernel outside `KERNELS` is a contract error."""
    unknown = sorted(set(kernels) - set(KERNELS))
    if unknown:
        raise AdapterContractError(f"{PROJECT}: no Apple9 set for {', '.join(unknown)}; the kernels are {', '.join(KERNELS)}")
    if not kernels:
        return OWN_CONFIGURATION
    return APPLE9_PREFIX + ".".join(sorted(set(kernels)))


def apple9_kernels(configuration: str) -> tuple[str, ...] | None:
    """The kernels an `a9` configuration names, or `None` where the name is
    no such configuration: the prefix, then at least one kernel of
    `KERNELS`, sorted and each once."""
    if not configuration.startswith(APPLE9_PREFIX):
        return None
    kernels = tuple(configuration[len(APPLE9_PREFIX) :].split("."))
    if not all(kernel in KERNELS for kernel in kernels) or list(kernels) != sorted(set(kernels)):
        return None
    return kernels


def kernel_variants_flag(configuration: str) -> str | None:
    """The runner's `--kernel-variants` for `configuration`: `m2` for
    `own-f16`, `apple9:<k>,<k>` for an `a9` name, `None` off the own path."""
    kernels = apple9_kernels(configuration)
    if kernels is not None:
        return "apple9:" + ",".join(kernels)
    return "m2" if configuration == OWN_CONFIGURATION else None

# The cache rule (module header): the variable that replaces the runtime's
# rule for one load, the configuration of the rule in force, and the
# measurement configurations the rule was chosen from, each a multiple of the
# model's MLX activation term or `None` for no cache limit of its own.
CACHE_MULTIPLE_VARIABLE = "ASIRL_MLX_CACHE_MULTIPLE"
MLX_CONFIGURATION = configuration_name(BACKEND_MLX, "f16")
MLX_NO_CACHE_CONFIGURATION = "mlx-f16-nocache"
MLX_CACHE_MULTIPLES = (0, 1, 2, 4)
CACHE_LIMIT_SOURCE_RULE = (
    "the rule CacheRule::RULE of runtime/src/weights/budget.rs: the multiple times the model's MLX activation term, "
    "as the runtime reports it (asirl_model_backend_limits)"
)
CACHE_LIMIT_SOURCE_MULTIPLE = (
    f"{CACHE_MULTIPLE_VARIABLE}: the multiple times the model's MLX activation term, in place of the rule, "
    "as the runtime reports it (asirl_model_backend_limits)"
)
CACHE_LIMIT_SOURCE_NONE = (
    f"{CACHE_MULTIPLE_VARIABLE}={memory.CACHE_RULE_UNLIMITED}: no cache limit of its own, the cache limit set to the "
    "memory limit, as the runtime reports it (asirl_model_backend_limits)"
)


def mlx_configurations() -> dict[str, int | None]:
    """The MLX configurations by name with the cache multiple each runs
    under (`None`: no cache limit of its own), the rule's first (module
    header, "The cache rule"): `mlx-f16`, then the measurement
    configurations."""
    rule = memory.MLX_CACHE_RULE
    names: dict[str, int | None] = {MLX_CONFIGURATION: rule}
    for multiple in MLX_CACHE_MULTIPLES:
        if multiple != rule:
            names[f"{MLX_CONFIGURATION}-cache{multiple}x"] = multiple
    names[MLX_NO_CACHE_CONFIGURATION] = None
    return names


MLX_CONFIGURATIONS = tuple(mlx_configurations())
# The configurations a measurement names and selection never sees (module
# header, "The measurement configurations"): the backend and weights each
# runs with.
MEASUREMENT_CONFIGURATIONS = {name: (BACKEND_MLX, "f16") for name in MLX_CONFIGURATIONS if name != MLX_CONFIGURATION}

# The llama.cpp configuration (module header): its name, the cache
# directory the runner is given, the runtime's screening override the
# runner's environment drops, and what the path does in words.
LLAMACPP_CONFIGURATION = configuration_name(BACKEND_LLAMACPP, "f16")
CACHE_DIR = Path("build/asirl-cache")
UBATCH_VARIABLE = "ASIRL_LLAMACPP_UBATCH"
LLAMACPP_LOAD = (
    "the published weights cast to f16 by the runtime's own converter into a GGUF file in the cache directory, "
    "mapped by llama.cpp with every layer on the GPU"
)
LLAMACPP_NORMALISE = "L2, in the runtime's llama.cpp path over the pooled float32 vector, accumulated in float64"

# What the MLX path does, in the words the MLX runner's record uses for the
# same facts (bench/results/compare-encoders/<model>/*-mlx.json, `settings`).
MLX_LOAD = "every floating-point parameter copied into MLX arrays as fp16; the three projections fused"
MLX_NORMALISE = "L2, in the runtime's MLX path; the last hidden state is cast to float32 before pooling and normalisation"

_RESULT_TYPES = {
    KIND_EMBED: raw.EmbedResult,
    KIND_LABEL_TOKENS: raw.TokenLabelsResult,
    KIND_LABEL_PAIRS: raw.PairLabelsResult,
}


def _refuse_kind_not_served(model: Mapping[str, Any]) -> None:
    kind = model["kind"]
    if kind not in SERVED_KINDS:
        raise CannotRun(f"asirl serves the kinds {', '.join(SERVED_KINDS)}, not {kind}")


def _all_configurations() -> dict[str, tuple[str, str]]:
    return {**ROUTING_CONFIGURATIONS, **MEASUREMENT_CONFIGURATIONS}


def known_configuration(configuration: str) -> bool:
    """Whether `configuration` is a routing, `a9` or measurement name."""
    return configuration in _all_configurations() or apple9_kernels(configuration) is not None


def backend_and_weights(configuration: str) -> tuple[str, str]:
    """The backend and the weights `configuration` runs (module header):
    those of its name for a routing configuration, `own` and `f16` for an
    `a9` name, `mlx` and `f16` for a measurement configuration. Any other
    name is a contract error."""
    if apple9_kernels(configuration) is not None:
        return ROUTING_CONFIGURATIONS[OWN_CONFIGURATION]
    try:
        return _all_configurations()[configuration]
    except KeyError:
        raise AdapterContractError(
            f"{PROJECT}: no configuration {configuration}; the names are {', '.join(_all_configurations())}"
        ) from None


def runner_chip_class(root: Path) -> str:
    """The chip class the runner reports for this device
    (`asirl-runner --chip-class`, module header): `m2` or `m3`."""
    runner = root / RUNNER
    if not runner.is_file():
        raise AdapterError(f"{runner} is missing; build it with {BUILD_TARGET}")
    try:
        done = subprocess.run([str(runner), "--chip-class"], cwd=root, capture_output=True, text=True, check=False)
    except OSError as error:
        raise AdapterError(f"{runner} could not be started: {error}") from error
    chip_class = done.stdout.strip()
    if done.returncode != 0 or chip_class not in CHIP_CLASSES:
        raise AdapterError(
            f"{PROJECT}: {runner} --chip-class answered {chip_class!r} with exit code {done.returncode} "
            f"({done.stderr.strip()}), not one of {', '.join(CHIP_CLASSES)}; rebuild it with {BUILD_TARGET}"
        )
    return chip_class


def routed_configuration(model: Mapping[str, Any], chip_class: str) -> str:
    """The configuration of the model's routing entry for `chip_class`
    (module header): `<backend>-<weights>` of `[models.routing.<class>]`."""
    entry = (model.get("routing") or {}).get(chip_class)
    if not isinstance(entry, Mapping):
        raise CannotRun(f"{model['name']} has no routing entry for chip class {chip_class} in the manifest")
    name = configuration_name(str(entry.get("backend")), str(entry.get("weights")))
    if name not in ROUTING_CONFIGURATIONS:
        raise AdapterContractError(f"{PROJECT}: the routing entry of {model['name']} for {chip_class} names {name}, no configuration")
    if name == OWN_CONFIGURATION:
        return apple9_configuration(list(entry.get("apple9_kernels") or []))
    return name


def wraps_weight_files(configuration: str) -> bool:
    """Whether `configuration` wraps a mapped weight file as GPU buffers
    (module header): `own-f16` its weight files, `llamacpp-f16` the cached
    GGUF; the MLX configurations copy every weight and do not. `memory.py`
    asks this for the file term of its record."""
    return backend_and_weights(configuration)[0] != BACKEND_MLX


def builds_cached_file(configuration: str) -> bool:
    """Whether `configuration` runs from a file the runtime builds into the
    cache directory (module header): every llama.cpp configuration, its
    GGUF file, and every quantised MLX configuration, its quantised
    safetensors file; the f16 MLX and own configurations read the published
    weights. `memory.py` asks this for the build reading."""
    backend, weights = backend_and_weights(configuration)
    return backend == BACKEND_LLAMACPP or (backend == BACKEND_MLX and weights != "f16")


def expected_cache_limit(configuration: str, model_dir: Path) -> int | None:
    """The cache limit `memory.py`'s transcription of `budget.rs` gives for
    the MLX `configuration` of the model in `model_dir`: its multiple times
    the model's MLX activation term, or `None` for `mlx-f16-nocache`, whose
    limit is the memory limit the runtime reports (module header, "The cache
    rule")."""
    multiple = mlx_configurations()[configuration]
    if multiple is None:
        return None
    try:
        return multiple * memory.mlx_activation_bytes(memory.read_config(model_dir))
    except memory.MemoryRunError as error:
        raise AdapterError(f"the cache limit of {configuration} cannot be computed for {model_dir}: {error}") from error


def runner_environment(configuration: str) -> dict[str, str]:
    """The environment the runner runs in for `configuration`: the process's
    own, with the cache rule set as a measurement configuration needs it and
    the runtime's measurement overrides removed otherwise, so that the
    runtime applies the rule and the physical batch the configuration names
    whatever else the environment holds. The backend is no part of it: the
    runner's flags name it (module header)."""
    environment = {
        key: value for key, value in os.environ.items() if key not in (CACHE_MULTIPLE_VARIABLE, UBATCH_VARIABLE)
    }
    if configuration in MEASUREMENT_CONFIGURATIONS:
        multiple = mlx_configurations()[configuration]
        environment[CACHE_MULTIPLE_VARIABLE] = memory.CACHE_RULE_UNLIMITED if multiple is None else str(multiple)
    return environment


def mlx_versions(root: Path) -> dict[str, str]:
    """The mlx-c and MLX versions the linked archives were built from, as the
    newest build record of step 1 states them (module header)."""
    records = sorted((root / MLXC_BUILD_RECORDS).glob("*.json"))
    if not records:
        raise AdapterError(f"no build record under {root / MLXC_BUILD_RECORDS}; run make mlxc")
    try:
        record = json.loads(records[-1].read_text(encoding="utf-8"))
        return {"mlx_c_version": record["mlx_c"]["tag"], "mlx_version": record["mlx"]["tag"]}
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise AdapterError(f"{records[-1]} does not carry the two tags: {error}") from error


def llamacpp_versions(root: Path) -> dict[str, str]:
    """The llama.cpp release and commit the linked archives were built from,
    as the newest build record with the status `built` states them (module
    header); the record of a failed build is passed over."""
    for path in sorted((root / LLAMACPP_BUILD_RECORDS).glob("*.json"), reverse=True):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            if record.get("status") != "built":
                continue
            return {"llama_cpp_version": record["llama_cpp"]["tag"], "llama_cpp_commit": record["llama_cpp"]["commit"]}
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            raise AdapterError(f"{path} does not carry llama.cpp's tag and commit: {error}") from error
    raise AdapterError(f"no build record with the status built under {root / LLAMACPP_BUILD_RECORDS}; run make llamacpp")


def candidates(context: AdapterContext) -> Sequence[Candidate]:
    """The one routed configuration: the model's routing entry for the
    chip class the runner reports (module header, "The configuration
    names"). The measurement configurations are never candidates."""
    _refuse_kind_not_served(context.model)
    chip_class = runner_chip_class(context.repository_root)
    routed = routed_configuration(context.model, chip_class)
    found = [Candidate(routed)]
    evidence = EVIDENCE_CONFIGURATIONS.get(context.model["name"]) if context.model["kind"] == KIND_GENERATE else None
    if evidence is not None and evidence != routed:
        found.append(Candidate(evidence))
    return found


def create(context: AdapterContext) -> Adapter:
    model = context.model
    kind = model["kind"]
    _refuse_kind_not_served(model)
    configuration = context.configuration
    if configuration is not None and not known_configuration(configuration):
        raise CannotRun(
            f"asirl has the configurations {', '.join(ROUTING_CONFIGURATIONS)}, {APPLE9_PREFIX}<kernel>.<kernel> "
            f"over {', '.join(KERNELS)} sorted and, for a measurement, {', '.join(MEASUREMENT_CONFIGURATIONS)}; "
            f"not {configuration}"
        )
    root = context.repository_root
    files = [
        checked_model_file(context.manifest, entry, root)
        for entry in manifest.file_entries(model)
        if entry.role == manifest.ROLE_MODEL
    ]
    model_dir = root / MODELS_ROOT / model["dir"]
    model_type = read_model_type(model_dir / "config.json")
    if model_type not in BUILT_MODEL_TYPES:
        raise CannotRun(
            f"the runtime has no path for the architecture {model_type} of {model['name']} yet; "
            f"Model::load in runtime/src/model/mod.rs names the plan step that brings it up"
        )
    runner = root / RUNNER
    if not runner.is_file():
        raise AdapterError(f"{runner} is missing; build it with {BUILD_TARGET}")
    # Unnamed, the routed configuration of the class the runner reports,
    # which `info` holds the runner to.
    chip_class = None
    if configuration is None:
        chip_class = runner_chip_class(root)
        configuration = routed_configuration(model, chip_class)
    backend, weights = backend_and_weights(configuration)
    capability = manifest.BACKEND_CAPABILITIES[backend]
    group = manifest.model_code(backend, model_type)
    if group is None or kind not in group["kinds"] or weights not in group["weights"]:
        raise CannotRun(
            f"the backend {backend} of {configuration} has no model code for model_type {model_type} of kind {kind} "
            f"with weights {weights}; it serves model_type {', '.join(capability['model_types'])} of kind "
            f"{', '.join(capability['kinds'])}"
        )
    cache_limit = expected_cache_limit(configuration, model_dir) if configuration in mlx_configurations() else None
    cache_dir = root / CACHE_DIR if builds_cached_file(configuration) else None
    variants = kernel_variants_flag(configuration)
    variant_flags = ["--kernel-variants", variants] if variants is not None else []
    return AsirlAdapter(
        root=root,
        runner=runner,
        model_dir=model_dir,
        model_files=tuple(files),
        kind=kind,
        arguments=[*arguments(model, None if kind == KIND_GENERATE else token_limit(context)), "--backend", backend, "--weights", weights, *variant_flags],
        cache_dir=cache_dir,
        configuration=configuration,
        environment=runner_environment(configuration),
        pooling=model.get("pooling"),
        cache_limit=cache_limit,
        chip_class=chip_class,
    )


def read_model_type(config_path: Path) -> str:
    """The `model_type` of a model's `config.json`."""
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except OSError as error:
        raise AdapterError(f"{config_path} cannot be read: {error}") from error
    except ValueError as error:
        raise AdapterError(f"{config_path} is not JSON: {error}") from error
    model_type = config.get("model_type") if isinstance(config, dict) else None
    if not isinstance(model_type, str) or not model_type:
        raise AdapterError(f"{config_path} names no model_type")
    return model_type


def file_hashes(path: Path) -> tuple[str, str]:
    """The SHA-256 and the git blob id of a file, read once."""
    size = path.stat().st_size
    sha256 = hashlib.sha256()
    blob = hashlib.sha1(f"blob {size}\0".encode("ascii"))
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1 << 20)
            if not chunk:
                break
            sha256.update(chunk)
            blob.update(chunk)
    return sha256.hexdigest(), blob.hexdigest()


def checked_model_file(models: manifest.Manifest, entry: manifest.FileEntry, root: Path) -> ModelFile:
    """The file's location and SHA-256, after its size and every hash its
    manifest entry carries matched."""
    path = models.location(entry, models_root=root / MODELS_ROOT)
    if not path.is_file():
        raise AdapterError(f"{path} is missing ({entry.path} of {entry.model['name']}); fetch it with make fetch-models")
    if entry.size is not None and path.stat().st_size != entry.size:
        raise AdapterError(f"{path} has {path.stat().st_size} bytes; the manifest records {entry.size}")
    sha256, blob = file_hashes(path)
    if entry.sha256 is not None and sha256 != entry.sha256:
        raise AdapterError(f"{path} has the SHA-256 {sha256}; the manifest records {entry.sha256}")
    if entry.git_oid is not None and blob != entry.git_oid:
        raise AdapterError(f"{path} has the git blob id {blob}; the manifest records {entry.git_oid}")
    return ModelFile(path=str(path), sha256=sha256)


def arguments(model: Mapping[str, Any], limit: int | None) -> list[str]:
    """The runner's flags for the model, beside the model directory (module
    header, "Settings per model"); `limit` is what the run holds a text or
    pair to. A token-label model is held to its window instead, and a
    generative model to its context, which the runtime reads: its flags are
    the kind alone."""
    kind = model["kind"]
    flags = ["--kind", kind]
    if kind == KIND_GENERATE:
        return flags
    if kind == KIND_EMBED:
        return flags + [
            "--limit", str(limit),
            "--dimension", str(model["dimension"]),
            "--query-prefix", model["query_prefix"],
            "--passage-prefix", model["passage_prefix"],
        ]
    if kind == KIND_LABEL_TOKENS:
        settings = TOKEN_LABEL_SETTINGS.get(model["name"])
        if settings is None:
            raise CannotRun(f"no window settings of ax-k2-1 are recorded for {model['name']}")
        flags += ["--limit", str(settings["window"]), "--stride", str(settings["stride"])]
        flags += ["--last-window", settings["last-window"], "--special-positions", settings["special-positions"]]
        if "threshold" in settings:
            flags += ["--threshold", str(settings["threshold"])]
        return flags
    if kind == KIND_LABEL_PAIRS:
        return flags + ["--limit", str(limit)]
    raise AdapterContractError(f"{PROJECT}: no flags for the kind {kind}")


class AsirlAdapter(Adapter):
    project = PROJECT
    configuration = OWN_CONFIGURATION

    def __init__(
        self,
        *,
        root: Path,
        runner: Path,
        model_dir: Path,
        model_files: tuple[ModelFile, ...],
        kind: str,
        arguments: Sequence[str],
        configuration: str = OWN_CONFIGURATION,
        environment: Mapping[str, str] | None = None,
        pooling: str | None = None,
        cache_limit: int | None = None,
        cache_dir: Path | None = None,
        chip_class: str | None = None,
    ) -> None:
        self._root = root
        self._runner = runner
        self._model_dir = model_dir
        self._model_files = model_files
        self._kind = kind
        self._arguments = list(arguments)
        self.configuration = configuration
        self._environment = dict(os.environ if environment is None else environment)
        self._pooling = pooling
        self._cache_limit = cache_limit
        self._cache_dir = cache_dir
        # The class the routed configuration was read for; `None` where the
        # caller named the configuration.
        self._chip_class = chip_class
        self._process: subprocess.Popen | None = None

    def use_cache_dir(self, path: Path) -> None:
        """Gives the runner the cache directory `path` in place of
        `build/asirl-cache/` from the next load on: `memory.py`'s build
        reading hands it an empty directory of its own (module header)."""
        if self._cache_dir is None:
            raise AdapterContractError(f"{PROJECT}: the configuration {self.configuration} runs from no cached file")
        self._cache_dir = Path(path)

    # --- The child process ---------------------------------------------------------

    def load(self) -> float:
        if self._process is not None:
            raise AdapterContractError(f"{PROJECT}: load called while the runner is running")
        command = [str(self._runner), "--model", str(self._model_dir), *self._arguments]
        if self._cache_dir is not None:
            command += ["--cache-dir", str(self._cache_dir)]
        try:
            self._process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                cwd=self._root,
                env=self._environment,
                text=True,
                encoding="utf-8",
            )
        except OSError as error:
            raise AdapterError(f"{self._runner} could not be started: {error}") from error
        try:
            reply = self._call({"op": "load"})
        except AdapterError:
            # A runner that could not load is reaped here, so that the
            # adapter can be loaded again and no pipe stays open.
            process, self._process = self._process, None
            if process is not None:
                for pipe in (process.stdin, process.stdout):
                    if pipe is not None:
                        pipe.close()
                # `_call` polled the child; one that already ended is reaped.
                if process.returncode is None:
                    readers.reap_child(process)
            raise
        return reply["seconds"]

    def _call(self, command: Mapping[str, Any]) -> dict:
        process = self._process
        if process is None or process.stdin is None or process.stdout is None:
            raise AdapterContractError(f"{PROJECT}: the runner is not running")
        try:
            process.stdin.write(json.dumps(command, ensure_ascii=False) + "\n")
            process.stdin.flush()
            line = process.stdout.readline()
        except (OSError, ValueError) as error:
            raise AdapterError(f"{PROJECT}: the runner stopped answering: {error}") from error
        if not line:
            code = process.poll()
            raise AdapterError(f"{PROJECT}: the runner ended without an answer (exit code {code})")
        reply = json.loads(line)
        if not reply.get("ok"):
            raise AdapterError(f"{PROJECT}: {reply.get('error', 'the runner reported a failure without a message')}")
        return reply

    def process_id(self) -> int:
        if self._process is None:
            raise AdapterContractError(f"{PROJECT}: process identifier asked while the runner is not running")
        return self._process.pid

    def unload(self) -> int | None:
        process = self._process
        if process is None:
            raise AdapterContractError(f"{PROJECT}: unload called while the runner is not running")
        self._process = None
        try:
            if process.stdin is not None:
                process.stdin.write(json.dumps({"op": "exit"}) + "\n")
                process.stdin.flush()
                process.stdin.close()
        except (OSError, ValueError):
            pass
        exit_ = readers.reap_child(process)
        if process.stdout is not None:
            process.stdout.close()
        if exit_.returncode != 0:
            raise AdapterError(f"{PROJECT}: the runner exited with the code {exit_.returncode}")
        return exit_.peak_resident_bytes

    # --- What the runner reports -----------------------------------------------------

    def info(self) -> ProjectInfo:
        reply = self._call({"op": "info"})
        version = reply["version"]
        if not isinstance(version, str) or "+" not in version:
            raise AdapterError(f"{PROJECT}: the runner reports the version {version!r}, not <crate>+<build id>")
        chip_class = reply.get("chip_class")
        if chip_class not in CHIP_CLASSES:
            raise AdapterError(
                f"{PROJECT}: the runner reports the chip class {chip_class!r}, not one of {', '.join(CHIP_CLASSES)}; "
                f"rebuild it with {BUILD_TARGET}"
            )
        if self._chip_class is not None and chip_class != self._chip_class:
            raise AdapterError(
                f"{PROJECT}: the configuration {self.configuration} is the routing entry of chip class {self._chip_class} "
                f"and the loaded model reports the class {chip_class}"
            )
        settings = dict(reply["settings"])
        settings["configuration"] = self.configuration
        settings["chip_class"] = chip_class
        details = dict(reply["details"])
        details["model_dir"] = str(self._model_dir)
        backend, weights = backend_and_weights(self.configuration)
        reported = details.get("backend")
        taken = (reported.get("backend"), reported.get("weights")) if isinstance(reported, Mapping) else (None, None)
        if taken != (backend, weights):
            raise AdapterError(
                f"{PROJECT}: the configuration {self.configuration} asks for the backend {backend} with the weights {weights} "
                f"and the runner reports {taken[0]!r} with {taken[1]!r}; rebuild it with {BUILD_TARGET}"
            )
        settings["backend"] = backend
        settings["weights"] = weights
        settings["kernel_variants"] = self._kernel_variants(reported)
        if self._kind == KIND_GENERATE:
            settings.update(self._generative_settings(details, backend))
        elif backend == BACKEND_MLX:
            settings.update(self._mlx_settings(details))
        elif backend == BACKEND_LLAMACPP:
            settings.update(self._llamacpp_settings(details))
        return ProjectInfo(version=version, settings=settings, model_files=self._model_files, details=details)

    def _kernel_variants(self, reported: Mapping[str, Any]) -> str:
        """The kernel variants the runner reports under
        `details.backend.kernel_variants`, held to the configuration (module
        header, "The kernel variants"): on the own path each kernel reported
        once, apple9 exactly for the kernels the name lists; "" off it."""
        text = reported.get("kernel_variants")
        if not isinstance(text, str):
            raise AdapterError(
                f"{PROJECT}: the runner reports the kernel variants {text!r}, not a text; rebuild it with {BUILD_TARGET}"
            )
        flag = kernel_variants_flag(self.configuration)
        if flag is None:
            if text != "":
                raise AdapterError(f"{PROJECT}: the configuration {self.configuration} dispatches no own kernel and the runner reports {text!r}")
            return text
        named = set(apple9_kernels(self.configuration) or ())
        entries = [entry.split("=", 1) for entry in text.split(",")] if text else []
        kernels = [entry[0] for entry in entries]
        wrong = [
            "=".join(entry)
            for entry in entries
            if len(entry) != 2 or entry[0] not in RUNTIME_KERNELS or entry[1] != ("apple9" if entry[0] in named else "m2")
        ]
        if not entries or wrong or kernels != sorted(set(kernels)):
            raise AdapterError(
                f"{PROJECT}: the configuration {self.configuration} runs the Apple9 set for {', '.join(sorted(named)) or 'no kernel'} "
                f"and the runner reports {text!r}; rebuild it with {BUILD_TARGET}"
            )
        return text

    def _mlx_settings(self, details: Mapping[str, Any]) -> dict[str, Any]:
        """The record's `settings` of an MLX configuration (module header):
        what the runner reports under `details.backend` (the backend `info`
        has held to the configuration), the path's facts in the MLX runner's
        words, and the versions of the build record."""
        reported = details["backend"]
        # The runner reports the rule its environment names and the limits
        # the runtime applied; the adapter set the one and computed the other
        # (module header, "The cache rule"), so the three have to agree for
        # the record to carry what the runtime did.
        multiple = mlx_configurations()[self.configuration]
        if self.configuration == MLX_CONFIGURATION:
            override = None
        else:
            override = memory.CACHE_RULE_UNLIMITED if multiple is None else str(multiple)
        if reported.get("cache_multiple") != override:
            raise AdapterError(
                f"{PROJECT}: the configuration {self.configuration} runs with {CACHE_MULTIPLE_VARIABLE}={override!r} and "
                f"the runner reports {reported.get('cache_multiple')!r}"
            )
        memory_limit, cache_limit = reported.get("memory_limit_bytes"), reported.get("cache_limit_bytes")
        if type(memory_limit) is not int or type(cache_limit) is not int:
            raise AdapterError(
                f"{PROJECT}: the runner reports the memory limit {memory_limit!r} and the cache limit {cache_limit!r}, "
                f"not two byte counts; rebuild it with {BUILD_TARGET}"
            )
        expected = memory_limit if self._cache_limit is None else self._cache_limit
        if cache_limit != expected:
            raise AdapterError(
                f"{PROJECT}: the configuration {self.configuration} expects the cache limit {expected} from "
                f"bench/harness/memory.py's transcription of runtime/src/weights/budget.rs, and the runtime applied {cache_limit}"
            )
        if self.configuration == MLX_CONFIGURATION:
            source = CACHE_LIMIT_SOURCE_RULE
        elif multiple is None:
            source = CACHE_LIMIT_SOURCE_NONE
        else:
            source = CACHE_LIMIT_SOURCE_MULTIPLE
        return {
            "backend": BACKEND_MLX,
            "mask_form": reported.get("mask_form"),
            "load": MLX_LOAD,
            "pooling": self._pooling,
            "normalise": MLX_NORMALISE,
            "cache_rule": memory.cache_rule_name(multiple),
            "cache_multiple": multiple,
            "cache_limit_bytes": cache_limit,
            "cache_limit_source": source,
            "memory_limit_bytes": memory_limit,
            "memory_limit_source": "the budget's available amount: the machine's memory, the runner setting no memory_limit",
            **mlx_versions(self._root),
        }

    def _generative_settings(self, details: Mapping[str, Any], backend: str) -> dict[str, Any]:
        """The record's `settings` of a generative configuration (module
        header, "Generation"): the backend, the limits the runtime reports
        for an MLX load, and the versions of the archives the backend links.
        The configuration runs from a cached file, so the runner must report
        a cache that was hit or built."""
        cache = details.get("cache")
        state = cache.get("state") if isinstance(cache, Mapping) else None
        if state not in ("hit", "built"):
            raise AdapterError(
                f"{PROJECT}: the configuration {self.configuration} runs from a cached file and the runner reports the "
                f"cache state {state!r}; rebuild it with {BUILD_TARGET}"
            )
        reported = details["backend"]
        found: dict[str, Any] = {"backend": backend}
        if backend == BACKEND_MLX:
            found["memory_limit_bytes"] = reported.get("memory_limit_bytes")
            found["cache_limit_bytes"] = reported.get("cache_limit_bytes")
            found.update(mlx_versions(self._root))
        else:
            found.update(llamacpp_versions(self._root))
        return found

    def _llamacpp_settings(self, details: Mapping[str, Any]) -> dict[str, Any]:
        """The record's `settings` of the llama.cpp configuration (module
        header): the backend the runner reports and the path's facts; the
        cache state stays in `details.cache`, where the runner reports it,
        since it differs between two loads of one configuration."""
        cache = details.get("cache")
        if not isinstance(cache, Mapping) or cache.get("state") not in ("hit", "built"):
            state = cache.get("state") if isinstance(cache, Mapping) else None
            raise AdapterError(
                f"{PROJECT}: the configuration {self.configuration} runs from a cached file and the runner reports the "
                f"cache state {state!r}; rebuild it with {BUILD_TARGET}"
            )
        return {
            "backend": BACKEND_LLAMACPP,
            "load": LLAMACPP_LOAD,
            "pooling": self._pooling,
            "normalise": LLAMACPP_NORMALISE,
            "n_ubatch": memory.LLAMA_UBATCH,
            **llamacpp_versions(self._root),
        }

    def run(self, requests: Sequence[Request]) -> RunResult:
        reply = self._call({"op": "run", "requests": [request_object(request) for request in requests]})
        return RunResult(
            seconds=reply["seconds"],
            outcomes=tuple(parse_outcome(outcome) for outcome in reply["outcomes"]),
        )

    def single_text_times(self, requests: Sequence[Request]) -> Sequence[float]:
        if self._kind == KIND_GENERATE:
            return super().single_text_times(requests)
        reply = self._call({"op": "single", "requests": [request_object(request) for request in requests]})
        return list(reply["seconds"])

    def first_piece_times(self, requests: Sequence[Request]) -> Sequence[float]:
        if self._kind != KIND_GENERATE:
            return super().first_piece_times(requests)
        reply = self._call({"op": "first_piece", "requests": [request_object(request) for request in requests]})
        return list(reply["seconds"])

    def results(self, requests: Sequence[Request]) -> Sequence[raw.Result]:
        if self._kind == KIND_GENERATE:
            return super().results(requests)
        reply = self._call({"op": "results", "requests": [request_object(request) for request in requests]})
        return parse_results(reply["results"], self._kind)

    def most_likely_tokens(self, sequences: Sequence[Sequence[int]]) -> Sequence[Sequence[int]]:
        if self._kind != KIND_GENERATE:
            return super().most_likely_tokens(sequences)
        reply = self._call({"op": "scores", "sequences": [list(sequence) for sequence in sequences]})
        tokens = [list(entry) for entry in reply["tokens"]]
        if [len(entry) for entry in tokens] != [len(sequence) for sequence in sequences]:
            raise AdapterContractError(f"{PROJECT}: the runner returned token lists that do not match the sequences")
        return tokens


def request_object(request: Request) -> dict:
    """One request as the runner reads it."""
    if request.kind == KIND_EMBED:
        return {"id": request.id, "role": request.role, "texts": list(request.texts)}
    if request.kind == KIND_LABEL_TOKENS:
        return {"id": request.id, "texts": list(request.texts)}
    if request.kind == KIND_LABEL_PAIRS:
        return {"id": request.id, "pairs": [list(pair) for pair in request.pairs]}
    if isinstance(request, GenerateRequest):
        return {
            "id": request.id,
            "messages": [{"role": message.role, "content": message.content} for message in request.messages],
            "template_vars": dict(request.template_vars),
            "max_tokens": request.max_tokens,
            "temperature": request.temperature,
        }
    raise AdapterContractError(f"{PROJECT}: a request of the kind {request.kind} cannot be sent to the runner")


def parse_outcome(outcome: Mapping[str, Any]) -> RequestOutcome:
    """A runner outcome as the protocol runner reads it: the three token
    fields and the details of a generation request, the id alone for an
    encoder request."""
    if "generated_tokens" not in outcome:
        return RequestOutcome(outcome["id"])
    return RequestOutcome(
        outcome["id"],
        prompt_tokens=outcome["prompt_tokens"],
        generated_tokens=outcome["generated_tokens"],
        stop_cause=outcome["stop_cause"],
        details=dict(outcome.get("details", {})),
    )


def parse_results(entries: Sequence[Mapping[str, Any]], kind: str = KIND_EMBED) -> list[raw.Result]:
    """The runner's result entries as the result type of `kind`, every list
    a tuple."""
    result_type = _RESULT_TYPES[kind]
    results = []
    for entry in entries:
        fields = dict(entry)
        for key in ("vector", "ids", "labels", "probabilities"):
            if key in fields:
                fields[key] = tuple(fields[key])
        results.append(result_type(**fields))
    return results
