"""asirl through its Go package: the adapter of the project `asirl` (plan
step 31, "asirl as a project of the harness").

asirl is the fifth project of the harness and is driven as the four
comparison projects are: `create(context)` builds the adapter, `run` times
the session, `results` serves the closeness measurement, and `make
configurations PROJECT=asirl MODEL=<m>` writes its closeness record and
selection record beside theirs. For every encoder model the project has the
single configuration `default`, which `candidates` names as the one
candidate: the command writes a selection record for a project with
candidates only (`bench/harness/configurations.py`), the step asks for
asirl's selection record and the `compare-check` of step 32 reads it, and a
single candidate is selected without a screening, so naming it costs no
run. Step 54 adds the compression schemes of the generative models beside
it. The closeness record of asirl carries the flag "the verdict does not
decide participation" unset, because asirl's verdict decides.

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
generation comes with step 53), and an architecture the runtime has no path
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

The experiment switch (plan
`261114-1033-plan-asirl-experiment-multilingual-e5-base-over-mlx-c.md`,
step 3). With `ASIRL_BACKEND=mlx` in the environment the adapter offers
the MLX configurations in place of `default`; `create` accepts those names
and refuses `default` while the variable stands, and the runner's
environment carries the variable, so that the runtime takes its MLX path
(`runtime/src/model/mod.rs`, "The backend"; the MLX path is part of every
build since layer plan step 7, and its shader library is the
`mlx.metallib` that `make asirl-go` places beside the runner). The result
record's `settings` then carry the backend, the mask form the runner
reports from the environment, the load (every floating-point parameter
copied into MLX arrays as fp16, the three projections fused), the pooling
and the normalisation in the words the MLX runner's record uses for the
same facts, the cache rule with the two limits the runtime applied, and the
mlx-c and MLX versions the archives were built from, read from the newest
build record under `bench/results/mlxc-build/`. Unset, the adapter names
`default` and nothing else changes; any other value of the variable is
refused naming the accepted one.

The cache rule (layer plan `261115-1524-…`, step 8). The runtime sets MLX's
memory limit to the budget's available amount and its cache limit by the
rule `CacheRule::RULE` of `runtime/src/weights/budget.rs`, a multiple of the
model's MLX activation term, and reports both through
`asirl_model_backend_limits`; the runner carries them into
`details.backend`. The configuration `mlx-f16` is the runtime's own load
over MLX, the rule in force, and the runner's environment carries no
override. Beside it the adapter offers the candidates the rule was chosen
from, each the same load with `ASIRL_MLX_CACHE_MULTIPLE` set: the multiples
of `MLX_CACHE_MULTIPLES` other than the rule's, named
`mlx-f16-cache<k>x` (0, the tight limit the runtime constant is measured
under, then 1, 2 and 4), and `mlx-f16-nocache`, whose cache limit is the
memory limit. The adapter holds the cache limit the runtime reports to the
one `bench/harness/memory.py`'s transcription of the formula gives for the
configuration (the multiple times `memory.mlx_activation_bytes`, or the
reported memory limit for `mlx-f16-nocache`), so a record cannot carry a
limit the runtime did not apply or a transcription that drifted from
`budget.rs`. The experiment's `ASIRL_MLX_CACHE_LIMIT` and its candidate
`mlx-f16-cache` are retired; the records that name them stay as written.
`wraps_weight_files` answers `memory.py`'s question per configuration:
`default` wraps the mapped weight files as GPU buffers (the invariant its
file term rests on), the MLX configurations copy every weight and wrap none.

The llama.cpp configuration (layer plan `261115-1524-…`, step 11). With
`ASIRL_BACKEND=llamacpp` in the environment the adapter offers the one
configuration `llamacpp-f16` in place of `default`, for the models the
runtime's llama.cpp path serves (`model_type` `qwen3` as an embedder); the
runner's environment carries the variable, and its flags carry
`--cache-dir` with the cache directory `build/asirl-cache/` (git-ignored,
made by the runner where missing), where the load builds the f16 GGUF file
the path runs on and finds it on every later load. The runner reports the
cache state and the build's duration under `details.cache` (spec C5.9); the
adapter takes the backend's facts into `settings`. `wraps_weight_files`
answers that the configuration wraps a mapped file, the cached GGUF, and
`builds_cached_file` answers that it runs from a cached file, so that
`memory.py` makes its build reading in an empty directory of its own, which
it hands the adapter through `use_cache_dir`. The configuration is keyed by
the environment as the MLX ones are, which issue `261117-1311-…` (the
adapter picks the backend by environment) names; it is one candidate, so
the selection question of issue `261117-2122-…` does not arise for it.
`ASIRL_LLAMACPP_UBATCH`, the runtime's screening override, is removed from
the runner's environment, so a record carries the runtime's own value.

The chip class (companion plan
`261116-2028-plan-asirl-m2-floor-m3-machine-and-apple9-variants-v1.md`,
steps 29 and 30). The runner's `info` reply names the class the load ran
under, `m2` or `m3`, from `asirl_model_chip_class`; the adapter carries it
into `settings.chip_class`, so every closeness, result, selection and memory
record of asirl states the class the runtime chose beside the machine block
that names the machine (`bench/harness/machine.py`). A runner that names no
class, or another, is refused: it was built before step 29.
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
    DEFAULT_CONFIGURATION,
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
from bench.harness.requests import ENCODER_KINDS, KIND_EMBED, KIND_LABEL_PAIRS, KIND_LABEL_TOKENS, Request

PROJECT = "asirl"

RUNNER = Path("build/asirl-go/asirl-runner")
BUILD_TARGET = "make asirl-go"
MODELS_ROOT = Path("models")

# The architectures the runtime loads today: the `model_type` values
# `Model::load` (runtime/src/model/mod.rs) binds to a path. The steps that
# bring up another architecture add it here and there: `bert` from step 30,
# `xlm-roberta` and `xlm-token` (wtpsplit's name for the same encoder,
# runtime/src/config.rs) from step 35, `gte` from step 38, `qwen3` (the
# decoder as an embedder) from step 41.
BUILT_MODEL_TYPES = ("bert", "xlm-roberta", "xlm-token", "gte", "qwen3")

# The chip classes `asirl_model_chip_class` names (runtime/src/device.rs).
CHIP_CLASSES = ("m2", "m3")

# The kinds the runner serves today, with the step that adds the others.
KINDS_NOT_YET = {"generate": "step 53"}

# The experiment switch (module header): the variable the runtime and this
# adapter read, its one accepted value, the variables the MLX path reads
# beside it, and the configuration names of the MLX path.
BACKEND_VARIABLE = "ASIRL_BACKEND"
BACKEND_MLX = "mlx"
BACKEND_LLAMACPP = "llamacpp"
BACKENDS = (BACKEND_MLX, BACKEND_LLAMACPP)
MASK_FORM_VARIABLE = "ASIRL_MLX_MASK_FORM"
MLXC_BUILD_RECORDS = Path("bench/results/mlxc-build")

# The cache rule (module header): the variable that replaces the runtime's
# rule for one load, the configuration of the rule in force, and the
# candidates the rule was chosen from, each a multiple of the model's MLX
# activation term or `None` for no cache limit of its own.
CACHE_MULTIPLE_VARIABLE = "ASIRL_MLX_CACHE_MULTIPLE"
MLX_CONFIGURATION = "mlx-f16"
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
    header, "The cache rule")."""
    rule = memory.MLX_CACHE_RULE
    names: dict[str, int | None] = {MLX_CONFIGURATION: rule}
    for multiple in MLX_CACHE_MULTIPLES:
        if multiple != rule:
            names[f"{MLX_CONFIGURATION}-cache{multiple}x"] = multiple
    names[MLX_NO_CACHE_CONFIGURATION] = None
    return names


MLX_CONFIGURATIONS = tuple(mlx_configurations())

# The llama.cpp configuration (module header): its name, the cache
# directory the runner is given, the runtime's screening override the
# runner's environment drops, and what the path does in words.
LLAMACPP_CONFIGURATION = "llamacpp-f16"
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
    if kind not in ENCODER_KINDS:
        later = KINDS_NOT_YET.get(kind, "a later step")
        raise CannotRun(f"asirl serves the kind {kind} from {later} on; this build serves the encoder kinds")


def backend() -> str | None:
    """The backend `ASIRL_BACKEND` selects: `mlx` or `llamacpp`, or `None`
    when the variable is unset or empty (the own path). Any other value is
    refused, as the runtime refuses it."""
    value = os.environ.get(BACKEND_VARIABLE, "")
    if value == "":
        return None
    if value not in BACKENDS:
        raise AdapterError(
            f"{BACKEND_VARIABLE} is {value!r}; the switch takes {' or '.join(BACKENDS)}, and unset selects the own path"
        )
    return value


def configuration_names() -> list[str]:
    """The configurations the adapter offers under the environment (module
    header): `default`, the MLX names while `mlx` stands, or
    `llamacpp-f16` while `llamacpp` stands."""
    selected = backend()
    if selected == BACKEND_MLX:
        return list(MLX_CONFIGURATIONS)
    if selected == BACKEND_LLAMACPP:
        return [LLAMACPP_CONFIGURATION]
    return [DEFAULT_CONFIGURATION]


def _all_configurations() -> list[str]:
    return [DEFAULT_CONFIGURATION, *MLX_CONFIGURATIONS, LLAMACPP_CONFIGURATION]


def wraps_weight_files(configuration: str) -> bool:
    """Whether `configuration` wraps a mapped weight file as GPU buffers
    (module header): `default` its weight files, `llamacpp-f16` the cached
    GGUF; the MLX configurations copy every weight and do not. `memory.py`
    asks this for the file term of its record."""
    if configuration in (DEFAULT_CONFIGURATION, LLAMACPP_CONFIGURATION):
        return True
    if configuration in MLX_CONFIGURATIONS:
        return False
    raise AdapterContractError(f"{PROJECT}: no configuration {configuration}; the names are {', '.join(_all_configurations())}")


def builds_cached_file(configuration: str) -> bool:
    """Whether `configuration` runs from a file the runtime builds into the
    cache directory (module header): `llamacpp-f16` does. `memory.py` asks
    this for the build reading."""
    if configuration not in _all_configurations():
        raise AdapterContractError(f"{PROJECT}: no configuration {configuration}; the names are {', '.join(_all_configurations())}")
    return configuration == LLAMACPP_CONFIGURATION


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
    own, with the backend switch and the cache rule set as the configuration
    needs them and removed otherwise, so that the runtime takes the path and
    the rule the configuration names whatever else the environment holds."""
    environment = {
        key: value
        for key, value in os.environ.items()
        if key not in (BACKEND_VARIABLE, CACHE_MULTIPLE_VARIABLE, UBATCH_VARIABLE)
    }
    if configuration == LLAMACPP_CONFIGURATION:
        environment[BACKEND_VARIABLE] = BACKEND_LLAMACPP
    if configuration in MLX_CONFIGURATIONS:
        environment[BACKEND_VARIABLE] = BACKEND_MLX
        if configuration != MLX_CONFIGURATION:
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


def candidates(context: AdapterContext) -> Sequence[Candidate]:
    """The configuration `default`, the MLX configurations while
    `ASIRL_BACKEND=mlx` stands, or `llamacpp-f16` while
    `ASIRL_BACKEND=llamacpp` stands (module header)."""
    _refuse_kind_not_served(context.model)
    return [Candidate(name) for name in configuration_names()]


def create(context: AdapterContext) -> Adapter:
    model = context.model
    kind = model["kind"]
    _refuse_kind_not_served(model)
    names = configuration_names()
    configuration = names[0] if context.configuration is None else context.configuration
    if configuration not in names:
        raise CannotRun(
            f"asirl has the configuration{'s' if len(names) > 1 else ''} {', '.join(names)} under "
            f"{BACKEND_VARIABLE}={os.environ.get(BACKEND_VARIABLE, '') or 'unset'}, not {configuration}"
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
    cache_limit = expected_cache_limit(configuration, model_dir) if configuration in MLX_CONFIGURATIONS else None
    cache_dir = root / CACHE_DIR if configuration == LLAMACPP_CONFIGURATION else None
    return AsirlAdapter(
        root=root,
        runner=runner,
        model_dir=model_dir,
        model_files=tuple(files),
        kind=kind,
        arguments=arguments(model, token_limit(context)),
        cache_dir=cache_dir,
        configuration=configuration,
        environment=runner_environment(configuration),
        pooling=model.get("pooling"),
        cache_limit=cache_limit,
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


def arguments(model: Mapping[str, Any], limit: int) -> list[str]:
    """The runner's flags for the model, beside the model directory (module
    header, "Settings per model"); `limit` is what the run holds a text or
    pair to. A token-label model is held to its window instead."""
    kind = model["kind"]
    flags = ["--kind", kind]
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
    configuration = DEFAULT_CONFIGURATION

    def __init__(
        self,
        *,
        root: Path,
        runner: Path,
        model_dir: Path,
        model_files: tuple[ModelFile, ...],
        kind: str,
        arguments: Sequence[str],
        configuration: str = DEFAULT_CONFIGURATION,
        environment: Mapping[str, str] | None = None,
        pooling: str | None = None,
        cache_limit: int | None = None,
        cache_dir: Path | None = None,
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
        settings = dict(reply["settings"])
        settings["configuration"] = self.configuration
        settings["chip_class"] = chip_class
        details = dict(reply["details"])
        details["model_dir"] = str(self._model_dir)
        if self.configuration in MLX_CONFIGURATIONS:
            settings.update(self._mlx_settings(details))
        if self.configuration == LLAMACPP_CONFIGURATION:
            settings.update(self._llamacpp_settings(details))
        return ProjectInfo(version=version, settings=settings, model_files=self._model_files, details=details)

    def _mlx_settings(self, details: Mapping[str, Any]) -> dict[str, Any]:
        """The record's `settings` of an MLX configuration (module header):
        what the runner reports from the environment under `details.backend`,
        the path's facts in the MLX runner's words, and the versions of the
        build record."""
        reported = details.get("backend")
        if not isinstance(reported, Mapping):
            raise AdapterError(f"{PROJECT}: the runner reports no backend details; rebuild it with {BUILD_TARGET}")
        if reported.get("backend") != BACKEND_MLX:
            raise AdapterError(
                f"{PROJECT}: the configuration {self.configuration} asks for the backend {BACKEND_MLX} and the runner "
                f"reports {reported.get('backend')!r}; the runner did not take {BACKEND_VARIABLE} from its environment"
            )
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

    def _llamacpp_settings(self, details: Mapping[str, Any]) -> dict[str, Any]:
        """The record's `settings` of the llama.cpp configuration (module
        header): the backend the runner reports and the path's facts; the
        cache state stays in `details.cache`, where the runner reports it,
        since it differs between two loads of one configuration."""
        reported = details.get("backend")
        if not isinstance(reported, Mapping) or reported.get("backend") != BACKEND_LLAMACPP:
            got = reported.get("backend") if isinstance(reported, Mapping) else None
            raise AdapterError(
                f"{PROJECT}: the configuration {self.configuration} asks for the backend {BACKEND_LLAMACPP} and the runner "
                f"reports {got!r}; the runner did not take {BACKEND_VARIABLE} from its environment"
            )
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
        }

    def run(self, requests: Sequence[Request]) -> RunResult:
        reply = self._call({"op": "run", "requests": [request_object(request) for request in requests]})
        return RunResult(
            seconds=reply["seconds"],
            outcomes=tuple(RequestOutcome(outcome["id"]) for outcome in reply["outcomes"]),
        )

    def single_text_times(self, requests: Sequence[Request]) -> Sequence[float]:
        reply = self._call({"op": "single", "requests": [request_object(request) for request in requests]})
        return list(reply["seconds"])

    def results(self, requests: Sequence[Request]) -> Sequence[raw.Result]:
        reply = self._call({"op": "results", "requests": [request_object(request) for request in requests]})
        return parse_results(reply["results"], self._kind)


def request_object(request: Request) -> dict:
    """One request as the runner reads it."""
    if request.kind == KIND_EMBED:
        return {"id": request.id, "role": request.role, "texts": list(request.texts)}
    if request.kind == KIND_LABEL_TOKENS:
        return {"id": request.id, "texts": list(request.texts)}
    if request.kind == KIND_LABEL_PAIRS:
        return {"id": request.id, "pairs": [list(pair) for pair in request.pairs]}
    raise AdapterContractError(f"{PROJECT}: a request of the kind {request.kind} cannot be sent to the runner")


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
