"""ONNX Runtime as ax-k2-1 runs it: the adapter of the project `ort`.

The project takes part for the seven models ax-k2-1 configures an ONNX file
for, which is every model with an `[models.ort]` table in the manifest; for
any other model `create` raises `DoesNotTakePart`. It has the single
configuration `default` and no `candidates`.

The adapter starts the Go program `build/ort-go/ort-runner` (`bench/ort-go/`,
built by `make ort-go`) as its child, one process per model with the model
loaded once, and drives it over standard input and output with one JSON object
per line (the protocol is in that program's header). The program measures
every time in its own process; this adapter forwards requests and figures and
takes no time of its own.

Files. Each of the two files of `[models.ort]` is found through
`manifest.Manifest.location`: in place under the root `ax_models` for the
files ax-k2-1 holds, under `models/<dir>/ort/` for the fetched ones. Before
the first load, size and SHA-256 of both files are compared with the manifest
and a difference stops the adapter; a root that does not exist is an error
that names it. The shared library `bench/vendor/ort/onnxruntime_arm64.dylib`
is ONNX Runtime 1.25.0 as `yalue/onnxruntime_go` v1.28.0 bundles it, and its
SHA-256 must equal ax-k2-1's pin (analysis
`261109-1831-request-sets-and-comparison-protocol.md`, part (a)).

Settings per model group, taken from the manifest and from ax-k2-1's
configuration (`ax:codebase/config/task-model-mapping.yaml`): an embedder's
pooling, dimension, prefixes and cap; a token-label model's window, stride,
threshold and window geometry; the classifier's pair limit. The two
token-label models differ in ax-k2-1's stride and in how their reference
records list the special positions, so their settings stand here by name.
"""

from __future__ import annotations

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
    CannotRun,
    DoesNotTakePart,
    ModelFile,
    ProjectInfo,
    RequestOutcome,
    RunResult,
    capped_token_limit,
)
from bench.harness.frozen import sha256_of
from bench.harness.requests import (
    KIND_EMBED,
    KIND_LABEL_PAIRS,
    KIND_LABEL_TOKENS,
    Request,
)

PROJECT = "ort"

# The ONNX Runtime library ax-k2-1 loads, and its SHA-256 as ax-k2-1 pins it.
LIBRARY = Path("bench/vendor/ort/onnxruntime_arm64.dylib")
LIBRARY_SHA256 = "2475226c9bc2c5dde0204e0db3c79fa0c03dca0cfcf2b22469da4c0a6c145f08"
LIBRARY_VERSION = "1.25.0"

RUNNER = Path("build/ort-go/ort-runner")
BUILD_TARGET = "make ort-go"

# ax-k2-1's sliding windows per token-label model: `max_seq_len`,
# `window_stride` and `threshold` of its configuration (sat-3l-sm at lines
# 285-287, the named-entity model at 376-377, read 2026-11-09), the geometry
# of the last window as each package implements it (`ax:pkg/satchunk/sat_onnx.go`
# pulls the last window back to a full body, `ax:pkg/pseudonym/onnxrec/recogniser.go`
# runs the remainder), and whether the two special positions are kept in the
# ids and labels, which follows the convention of the model's reference record
# (`bench/reference/<dir>/closeness.json`): wtpsplit lists the tokens alone,
# the transformers token classifier lists the special tokens with them.
TOKEN_LABEL_SETTINGS: Mapping[str, Mapping[str, Any]] = {
    "sat-3l-sm": {"window": 512, "stride": 256, "threshold": 0.25, "last-window": "full", "special-positions": "drop"},
    "xlm-roberta-base-mapa_coarse-ner": {"window": 512, "stride": 128, "last-window": "remainder", "special-positions": "keep"},
}

_RESULT_TYPES = {
    KIND_EMBED: raw.EmbedResult,
    KIND_LABEL_TOKENS: raw.TokenLabelsResult,
    KIND_LABEL_PAIRS: raw.PairLabelsResult,
}


def create(context: AdapterContext) -> Adapter:
    model = context.model
    if "ort" not in model:
        raise DoesNotTakePart(f"ax-k2-1 configures no ONNX file for {model['name']}")
    if context.configuration not in (None, DEFAULT_CONFIGURATION):
        raise CannotRun(
            f"ONNX Runtime has the single configuration {DEFAULT_CONFIGURATION}, not {context.configuration}"
        )
    root = context.repository_root
    files = {
        entry.role: _checked_file(context.manifest, entry, root)
        for entry in manifest.file_entries(model)
        if entry.role in (manifest.ROLE_ORT_MODEL, manifest.ROLE_ORT_TOKENIZER)
    }
    library = _checked_library(root)
    runner = root / RUNNER
    if not runner.is_file():
        raise AdapterError(f"{runner} is missing; build it with {BUILD_TARGET}")
    arguments = _arguments(model)
    return OrtAdapter(
        root=root,
        runner=runner,
        library=library,
        model_file=files[manifest.ROLE_ORT_MODEL],
        tokenizer_file=files[manifest.ROLE_ORT_TOKENIZER],
        kind=model["kind"],
        arguments=arguments,
    )


def _checked_file(models: manifest.Manifest, entry: manifest.FileEntry, root: Path) -> ModelFile:
    """The file's location, after its size and SHA-256 matched the manifest."""
    if entry.in_place:
        root_name = entry.table["root"]
        root_directory = Path(models.roots[root_name])
        if not root_directory.is_dir():
            raise AdapterError(
                f"the root {root_name} of the manifest, {root_directory}, does not exist; "
                f"{entry.model['name']} reads {entry.path} in place under it"
            )
    path = models.location(entry, models_root=root / "models")
    if not path.is_file():
        raise AdapterError(f"{path} is missing ({entry.role} of {entry.model['name']})")
    if entry.size is not None and path.stat().st_size != entry.size:
        raise AdapterError(
            f"{path} has {path.stat().st_size} bytes; the manifest records {entry.size}"
        )
    digest = sha256_of(path)
    if digest != entry.sha256:
        raise AdapterError(f"{path} has the SHA-256 {digest}; the manifest records {entry.sha256}")
    return ModelFile(path=str(path), sha256=digest)


def _checked_library(root: Path) -> ModelFile:
    path = root / LIBRARY
    if not path.is_file():
        raise AdapterError(f"{path} is missing; {BUILD_TARGET} installs it from the Go module cache")
    digest = sha256_of(path)
    if digest != LIBRARY_SHA256:
        raise AdapterError(
            f"{path} has the SHA-256 {digest}, not ax-k2-1's pin {LIBRARY_SHA256}; "
            f"it is not the library ax-k2-1 runs"
        )
    return ModelFile(path=str(path), sha256=digest)


def _arguments(model: Mapping[str, Any]) -> list[str]:
    """The runner's flags for the model group, beside the file paths. The
    cap is ax-k2-1's whatever the run: the project is taken as ax-k2-1 runs
    it, so the limit a closeness run names (`AdapterContext.token_limit`)
    does not reach it, and its refusal of a text over the cap stands in its
    closeness record under the flag that the verdict does not decide."""
    kind = model["kind"]
    if kind == KIND_EMBED:
        if model["pooling"] not in ("mean", "cls"):
            raise CannotRun(f"ax-k2-1's embedder pools by mean or CLS, not {model['pooling']}")
        return [
            "--pooling", model["pooling"],
            "--dimension", str(model["dimension"]),
            "--cap", str(capped_token_limit(model)),
            "--query-prefix", model["query_prefix"],
            "--passage-prefix", model["passage_prefix"],
        ]
    if kind == KIND_LABEL_TOKENS:
        settings = TOKEN_LABEL_SETTINGS.get(model["name"])
        if settings is None:
            raise CannotRun(f"no window settings of ax-k2-1 are recorded for {model['name']}")
        arguments = []
        for key, value in settings.items():
            arguments.extend([f"--{key}", str(value)])
        return arguments
    if kind == KIND_LABEL_PAIRS:
        return ["--max-seq", str(model["token_limit"])]
    raise DoesNotTakePart(f"ax-k2-1 runs no model of the kind {kind} through ONNX Runtime")


class OrtAdapter(Adapter):
    project = PROJECT
    configuration = DEFAULT_CONFIGURATION

    def __init__(
        self,
        *,
        root: Path,
        runner: Path,
        library: ModelFile,
        model_file: ModelFile,
        tokenizer_file: ModelFile,
        kind: str,
        arguments: Sequence[str],
    ) -> None:
        self._root = root
        self._runner = runner
        self._library = library
        self._model_file = model_file
        self._tokenizer_file = tokenizer_file
        self._kind = kind
        self._arguments = list(arguments)
        self._process: subprocess.Popen | None = None

    # --- The child process ---------------------------------------------------------

    def load(self) -> float:
        if self._process is not None:
            raise AdapterContractError("ort: load called while the runner is running")
        command = [
            str(self._runner),
            "--library", self._library.path,
            "--model", self._model_file.path,
            "--tokenizer", self._tokenizer_file.path,
            "--kind", self._kind,
            *self._arguments,
        ]
        try:
            self._process = subprocess.Popen(
                command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd=self._root, text=True, encoding="utf-8"
            )
        except OSError as error:
            raise AdapterError(f"{self._runner} could not be started: {error}") from error
        reply = self._call({"op": "load"})
        return reply["seconds"]

    def _call(self, command: Mapping[str, Any]) -> dict:
        process = self._process
        if process is None or process.stdin is None or process.stdout is None:
            raise AdapterContractError("ort: the runner is not running")
        try:
            process.stdin.write(json.dumps(command, ensure_ascii=False) + "\n")
            process.stdin.flush()
            line = process.stdout.readline()
        except (OSError, ValueError) as error:
            raise AdapterError(f"ort: the runner stopped answering: {error}") from error
        if not line:
            code = process.poll()
            raise AdapterError(f"ort: the runner ended without an answer (exit code {code})")
        reply = json.loads(line)
        if not reply.get("ok"):
            raise AdapterError(f"ort: {reply.get('error', 'the runner reported a failure without a message')}")
        return reply

    def process_id(self) -> int:
        if self._process is None:
            raise AdapterContractError("ort: process identifier asked while the runner is not running")
        return self._process.pid

    def unload(self) -> int | None:
        process = self._process
        if process is None:
            raise AdapterContractError("ort: unload called while the runner is not running")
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
            raise AdapterError(f"ort: the runner exited with the code {exit_.returncode}")
        return exit_.peak_resident_bytes

    # --- What the runner reports -----------------------------------------------------

    def info(self) -> ProjectInfo:
        reply = self._call({"op": "info"})
        version = reply["version"]
        if version != LIBRARY_VERSION:
            raise AdapterError(f"ort: the runner loaded ONNX Runtime {version}, not {LIBRARY_VERSION}")
        settings = dict(reply["settings"])
        settings["library"] = {"path": self._library.path, "sha256": self._library.sha256}
        settings["tokenizer_file"] = {"path": self._tokenizer_file.path, "sha256": self._tokenizer_file.sha256}
        return ProjectInfo(
            version=version,
            settings=settings,
            model_files=(self._model_file, self._tokenizer_file),
            details=dict(reply["details"]),
        )

    def run(self, requests: Sequence[Request]) -> RunResult:
        reply = self._call({"op": "run", "requests": [_request_object(request) for request in requests]})
        return RunResult(
            seconds=reply["seconds"],
            outcomes=tuple(RequestOutcome(outcome["id"]) for outcome in reply["outcomes"]),
        )

    def single_text_times(self, requests: Sequence[Request]) -> Sequence[float]:
        reply = self._call({"op": "single", "requests": [_request_object(request) for request in requests]})
        return list(reply["seconds"])

    def results(self, requests: Sequence[Request]) -> Sequence[raw.Result]:
        reply = self._call({"op": "results", "requests": [_request_object(request) for request in requests]})
        result_type = _RESULT_TYPES[self._kind]
        results = []
        for entry in reply["results"]:
            fields = dict(entry)
            for key in ("vector", "ids", "labels", "probabilities"):
                if key in fields:
                    fields[key] = tuple(fields[key])
            results.append(result_type(**fields))
        return results


def _request_object(request: Request) -> dict:
    if request.kind == KIND_EMBED:
        return {"id": request.id, "role": request.role, "texts": list(request.texts)}
    if request.kind == KIND_LABEL_TOKENS:
        return {"id": request.id, "texts": list(request.texts)}
    if request.kind == KIND_LABEL_PAIRS:
        return {"id": request.id, "pairs": [list(pair) for pair in request.pairs]}
    raise AdapterContractError(f"ort: a request of the kind {request.kind} cannot be sent to the runner")
