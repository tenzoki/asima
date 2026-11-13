"""asima through its Go package: the adapter of the project `asima` (plan
step 31, "asima as a project of the harness").

asima is the fifth project of the harness and is driven as the four
comparison projects are: `create(context)` builds the adapter, `run` times
the session, `results` serves the closeness measurement, and `make
configurations PROJECT=asima MODEL=<m>` writes its closeness record and
selection record beside theirs. For every encoder model the project has the
single configuration `default`, which `candidates` names as the one
candidate: the command writes a selection record for a project with
candidates only (`bench/harness/configurations.py`), the step asks for
asima's selection record and the `compare-check` of step 32 reads it, and a
single candidate is selected without a screening, so naming it costs no
run. Step 54 adds the compression schemes of the generative models beside
it. The closeness record of asima carries the flag "the verdict does not
decide participation" unset, because asima's verdict decides.

The adapter starts the Go program `build/asima-go/asima-runner`
(`bench/asima-go/`, built by `make asima-go` against the runtime library of
`make build`) as its child, one process per model with the model loaded
once, and drives it over standard input and output with one JSON object per
line, the wire shape of `bench/ort-go` (the protocol is in the runner's
header). The runner uses the Go package `go/asima` alone, so asima is timed
through its published interface, and it measures every time in its own
process; this adapter forwards requests and figures and takes no time of its
own.

What the record carries as the project version is the runtime build the
runner reports from the library itself (`asima.Version()`: the crate version,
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
record so that asima answers in full what the reference answered in full,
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
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any, Mapping, Sequence

from bench.harness import manifest, raw, readers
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

PROJECT = "asima"

RUNNER = Path("build/asima-go/asima-runner")
BUILD_TARGET = "make asima-go"
MODELS_ROOT = Path("models")

# The architectures the runtime loads today: the `model_type` values
# `Model::load` (runtime/src/model/mod.rs) binds to a path. The steps that
# bring up another architecture add it here and there: `bert` from step 30,
# `xlm-roberta` and `xlm-token` (wtpsplit's name for the same encoder,
# runtime/src/config.rs) from step 35, `gte` from step 38, `qwen3` (the
# decoder as an embedder) from step 41.
BUILT_MODEL_TYPES = ("bert", "xlm-roberta", "xlm-token", "gte", "qwen3")

# The kinds the runner serves today, with the step that adds the others.
KINDS_NOT_YET = {"generate": "step 53"}

_RESULT_TYPES = {
    KIND_EMBED: raw.EmbedResult,
    KIND_LABEL_TOKENS: raw.TokenLabelsResult,
    KIND_LABEL_PAIRS: raw.PairLabelsResult,
}


def _refuse_kind_not_served(model: Mapping[str, Any]) -> None:
    kind = model["kind"]
    if kind not in ENCODER_KINDS:
        later = KINDS_NOT_YET.get(kind, "a later step")
        raise CannotRun(f"asima serves the kind {kind} from {later} on; this build serves the encoder kinds")


def candidates(context: AdapterContext) -> Sequence[Candidate]:
    """The single configuration `default` (module header)."""
    _refuse_kind_not_served(context.model)
    return [Candidate(DEFAULT_CONFIGURATION)]


def create(context: AdapterContext) -> Adapter:
    model = context.model
    kind = model["kind"]
    _refuse_kind_not_served(model)
    if context.configuration not in (None, DEFAULT_CONFIGURATION):
        raise CannotRun(f"asima has the single configuration {DEFAULT_CONFIGURATION}, not {context.configuration}")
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
    return AsimaAdapter(
        root=root,
        runner=runner,
        model_dir=model_dir,
        model_files=tuple(files),
        kind=kind,
        arguments=arguments(model, token_limit(context)),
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


class AsimaAdapter(Adapter):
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
    ) -> None:
        self._root = root
        self._runner = runner
        self._model_dir = model_dir
        self._model_files = model_files
        self._kind = kind
        self._arguments = list(arguments)
        self._process: subprocess.Popen | None = None

    # --- The child process ---------------------------------------------------------

    def load(self) -> float:
        if self._process is not None:
            raise AdapterContractError(f"{PROJECT}: load called while the runner is running")
        command = [str(self._runner), "--model", str(self._model_dir), *self._arguments]
        try:
            self._process = subprocess.Popen(
                command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd=self._root, text=True, encoding="utf-8"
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
        settings = dict(reply["settings"])
        settings["configuration"] = self.configuration
        details = dict(reply["details"])
        details["model_dir"] = str(self._model_dir)
        return ProjectInfo(version=version, settings=settings, model_files=self._model_files, details=details)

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
