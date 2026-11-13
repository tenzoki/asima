"""MLX: the adapter of the project `mlx` for the encoder part (plan step 16).
Step 17 adds `mlx_gen` for the generation part; the runner prefers the module
of the part (`adapters/base.py`, "How the runner finds an adapter").

The project is MLX as the harness environment of `make venv` pins it in
`bench/harness/requirements.lock`: `mlx` 0.32.4 and `mlx-embeddings` 0.1.0
(analysis `261109-1831-request-sets-and-comparison-protocol.md`, part (d),
"Versions"). The adapter starts the runner program `bench/mlx/enc.py` as its
child with the Python of `bench/.venv`, one process per model and
configuration, and drives it over standard input and output with one JSON
object per line, the wire shape of `bench/ort-go` and `bench/llamacpp` (the
protocol is in the runner's header). The runner loads the model through
`mlx_embeddings.load`, runs it on the GPU in process and measures every time
in its own process; the harness itself imports no MLX. The adapter checks the
runner's versions against the pins and refuses a session on a difference.

Encoder candidates. A configuration names the precision the model runs in
and the batch layout (analysis, part (d), "MLX: invocation and settings":
"the published precision or 16-bit floats", "the whole request padded to its
longest text, or length-sorted sub-batches"), in the naming scheme of
`bench/harness/adapters/llamacpp.py` so that the records read alike:

    <precision>-whole        every sequence of a request (texts, windows or
                             pairs) in one batch padded to its longest
    <precision>-sorted-s<n>  the sequences sorted by length and fed in
                             batches of at most n

`<precision>` is `f16` or the published precision of the manifest (`f32`
for fp32, `bf16` for bf16); a model published in fp16 has `f16` alone.
`candidates` lists `f16` first, then the published precision, each with the
layouts whole, sorted-s1, sorted-s4 and sorted-s16. The limit a text is held
to is `base.token_limit`'s: the one the run names (the closeness run names
the reference record's), else the manifest's `token_cap` where ax-k2-1 caps
the model, else its `token_limit`; an embedder text over it is shortened as
the reference shortened it, a pair over it is refused, and a token-label
text is taken in windows.

What the project can load, established in step 16 against the pinned
versions (the runner's header states it in full): the BERT and XLM-RoBERTa
embedders and the Qwen3 embedder load from the published files; bge-m3, the
two token-label models and the classifier load from a converted copy under
`bench/vendor/mlx/<dir>/` that the runner writes before its first load (a
change of file layout, no change of values: safetensors in place of the
PyTorch archive, the body tensors under the package's names, the head tensors
set aside), and the runner applies the checkpoint's own classification head
to the package's last hidden state, because the package has none. The GTE
architecture of snowflake-arctic-embed-m-v2.0 has no model code in the
package (`CANNOT_RUN` below): for it `candidates` and `create` raise
`CannotRun`, the selection record selects nothing and the protocol runner
writes the `cannot_run` record (spec C1.3).

Token-label models. The runner mirrors the settings of
`bench/harness/adapters/ort.py` `TOKEN_LABEL_SETTINGS`, imported from there
so that they cannot drift: ax-k2-1's window and stride per model, the
geometry of the last window and whether the two special positions are kept
in the ids and labels, which issue
`261110-1140-step-12-found-the-machine-check-refuses-under-ordinary-load-and-three-gaps-in-the-plan-and-analysis-text.md`
(items 3 and 4) settled for the ONNX Runtime runner against the same
reference records.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any, Mapping, Sequence

from bench.harness import manifest, raw, readers
from bench.harness.adapters.base import (
    Adapter,
    AdapterContext,
    AdapterContractError,
    AdapterError,
    Candidate,
    CannotRun,
    ModelFile,
    NeedsConfiguration,
    ProjectInfo,
    RequestOutcome,
    RunResult,
    token_limit,
)
from bench.harness.adapters.ort import TOKEN_LABEL_SETTINGS
from bench.harness.frozen import sha256_of
from bench.harness.manifest import PART_ENCODERS, part_of
from bench.harness.requests import KIND_EMBED, KIND_LABEL_PAIRS, KIND_LABEL_TOKENS, Request

PROJECT = "mlx"

# The pinned versions of bench/harness/requirements.lock.
VERSION = "0.32.4"
EMBEDDINGS_VERSION = "0.1.0"

PYTHON = Path("bench/.venv/bin/python")
MODULE = "bench.mlx.enc"
VENDOR_ROOT = Path("bench/vendor/mlx")
MODELS_ROOT = Path("models")
VENV_TARGET = "make venv"
FETCH_TARGET = "make fetch-models"

PRECISION_F16 = "f16"
# The candidate precision of each published precision of the manifest.
PRECISION_OF_PUBLISHED: Mapping[str, str] = {"fp32": "f32", "fp16": "f16", "bf16": "bf16"}
LAYOUT_WHOLE = "whole"
LAYOUT_SORTED = "sorted"
SEQUENCES_PER_BATCH = (1, 4, 16)

# The weight files a published checkpoint comes in; a model names exactly one.
WEIGHT_FILES = ("model.safetensors", "pytorch_model.bin")

# The encoder models the project cannot run, with the reason the record
# carries. Established on 2026-11-10 against mlx-embeddings 0.1.0.
CANNOT_RUN: Mapping[str, str] = {
    "snowflake-arctic-embed-m-v2.0": (
        "mlx-embeddings 0.1.0 has no model code for the architecture GteModel (model_type gte): "
        "mlx_embeddings.load raises 'Model type gte not supported', and the package's models directory "
        "holds bert, xlm_roberta, modernbert, qwen3 and others, no GTE"
    ),
}

ENCODER_KINDS = (KIND_EMBED, KIND_LABEL_TOKENS, KIND_LABEL_PAIRS)

_RESULT_TYPES = {
    KIND_EMBED: raw.EmbedResult,
    KIND_LABEL_TOKENS: raw.TokenLabelsResult,
    KIND_LABEL_PAIRS: raw.PairLabelsResult,
}

# The environment the child runs in: the libraries offline and their home
# inside the tree, as the reference runners run (bench/tools/reference/__init__.py).
CHILD_ENVIRONMENT = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "HF_HUB_DISABLE_PROGRESS_BARS": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "TRANSFORMERS_VERBOSITY": "error",
}

# SHA-256 of a file, computed once per process: a candidate set builds eight
# adapters over the same files, and bge-m3's archive is 2.2 GiB.
_DIGESTS: dict[str, str] = {}


# --- Candidates --------------------------------------------------------------------


def precisions(model: Mapping[str, Any]) -> list[str]:
    """The precisions a model is offered in: f16, then the published one
    where it is another."""
    published = PRECISION_OF_PUBLISHED.get(model["precision"])
    if published is None:
        raise AdapterError(f"{model['name']}: the published precision {model['precision']!r} has no candidate precision")
    return [PRECISION_F16] + ([published] if published != PRECISION_F16 else [])


def candidate_names(model: Mapping[str, Any]) -> list[str]:
    """The configuration names in their fixed order."""
    names = []
    for precision in precisions(model):
        names.append(f"{precision}-{LAYOUT_WHOLE}")
        names.extend(f"{precision}-{LAYOUT_SORTED}-s{count}" for count in SEQUENCES_PER_BATCH)
    return names


def parse_candidate(model: Mapping[str, Any], name: str) -> tuple[str, str, int]:
    """(precision, layout, sequences per batch) of a candidate name; 0
    sequences stands for the whole layout. Raises `ValueError` for a name
    the project does not offer for the model."""
    names = candidate_names(model)
    if name not in names:
        raise ValueError(f"{name!r} is not a candidate of {PROJECT} for {model['name']}; the candidates are {', '.join(names)}")
    precision, layout, *rest = name.split("-")
    if layout == LAYOUT_WHOLE:
        return precision, layout, 0
    return precision, layout, int(rest[0][1:])


def _refuse_if_cannot_run(model: Mapping[str, Any]) -> None:
    reason = CANNOT_RUN.get(model["name"])
    if reason is not None:
        raise CannotRun(reason)
    if part_of(model) != PART_ENCODERS or model["kind"] not in ENCODER_KINDS:
        raise CannotRun(f"{PROJECT}_enc serves the encoder part, not a model of the kind {model['kind']}")
    if model["kind"] == KIND_LABEL_TOKENS and model["name"] not in TOKEN_LABEL_SETTINGS:
        raise CannotRun(f"no window settings of ax-k2-1 are recorded for {model['name']}")


def candidates(context: AdapterContext) -> Sequence[Candidate]:
    _refuse_if_cannot_run(context.model)
    return [Candidate(name) for name in candidate_names(context.model)]


# --- create ----------------------------------------------------------------------


def create(context: AdapterContext) -> Adapter:
    model = context.model
    _refuse_if_cannot_run(model)
    if context.configuration is None:
        raise NeedsConfiguration(f"{PROJECT} has candidates for {model['name']} and received no configuration name")
    try:
        precision, layout, sequences = parse_candidate(model, context.configuration)
    except ValueError as error:
        raise AdapterError(str(error)) from error
    root = context.repository_root
    python = root / PYTHON
    if not python.is_file():
        raise AdapterError(f"{python} is missing; build the harness environment with {VENV_TARGET}")
    weights = _checked_file(context.manifest, weights_entry(model), root)
    tokenizer = _checked_file(context.manifest, manifest.tokenizer_entry(model), root)
    return MlxEncoderAdapter(
        root=root,
        python=python,
        model_directory=root / MODELS_ROOT / model["dir"],
        vendor_directory=root / VENDOR_ROOT / model["dir"],
        weights=weights,
        tokenizer=tokenizer,
        configuration=context.configuration,
        arguments=_arguments(model, token_limit(context), precision, layout, sequences),
        kind=model["kind"],
    )


def weights_entry(model: Mapping[str, Any]) -> manifest.FileEntry:
    """The one entry of `files` that holds the published weights."""
    found = [entry for entry in manifest.file_entries(model) if entry.role == manifest.ROLE_MODEL and entry.path in WEIGHT_FILES]
    if len(found) != 1:
        raise AdapterError(
            f"{model['name']}: the manifest names {len(found)} weight file(s) among {', '.join(WEIGHT_FILES)}; the runner needs exactly one"
        )
    return found[0]


def _checked_file(models: manifest.Manifest, entry: manifest.FileEntry, root: Path) -> ModelFile:
    """The file's location, after its size and SHA-256 matched the manifest."""
    path = models.location(entry, models_root=root / MODELS_ROOT)
    if not path.is_file():
        raise AdapterError(f"{path} is missing ({entry.path} of {entry.model['name']}); fetch it with {FETCH_TARGET}")
    if entry.size is not None and path.stat().st_size != entry.size:
        raise AdapterError(f"{path} has {path.stat().st_size} bytes; the manifest records {entry.size}")
    digest = _digest(path)
    if entry.sha256 is not None and digest != entry.sha256:
        raise AdapterError(f"{path} has the SHA-256 {digest}; the manifest records {entry.sha256}")
    return ModelFile(path=str(path), sha256=digest)


def _digest(path: Path) -> str:
    key = str(path)
    if key not in _DIGESTS:
        _DIGESTS[key] = sha256_of(path)
    return _DIGESTS[key]


def _arguments(model: Mapping[str, Any], limit: int, precision: str, layout: str, sequences: int) -> list[str]:
    """The runner's flags for the model and the candidate, beside the paths;
    `limit` is what the run holds a text or pair to."""
    kind = model["kind"]
    arguments = [
        "--kind", kind,
        "--precision", precision,
        "--layout", layout,
        "--seqs", str(sequences),
        "--limit", str(limit),
    ]
    if kind == KIND_EMBED:
        arguments.extend([
            "--pooling", model["pooling"],
            "--dimension", str(model["dimension"]),
            "--query-prefix", model["query_prefix"],
            "--passage-prefix", model["passage_prefix"],
        ])
    elif kind == KIND_LABEL_TOKENS:
        for key, value in TOKEN_LABEL_SETTINGS[model["name"]].items():
            arguments.extend([f"--{key}", str(value)])
    return arguments


# --- The adapter -----------------------------------------------------------------


class MlxEncoderAdapter(Adapter):
    project = PROJECT

    def __init__(
        self,
        *,
        root: Path,
        python: Path,
        model_directory: Path,
        vendor_directory: Path,
        weights: ModelFile,
        tokenizer: ModelFile,
        configuration: str,
        arguments: Sequence[str],
        kind: str,
    ) -> None:
        self.configuration = configuration
        self._root = root
        self._python = python
        self._model_directory = model_directory
        self._vendor_directory = vendor_directory
        self._weights = weights
        self._tokenizer = tokenizer
        self._arguments = list(arguments)
        self._kind = kind
        self._process: subprocess.Popen | None = None

    # --- The child process ---------------------------------------------------------

    def command(self) -> list[str]:
        return [
            str(self._python), "-B", "-m", MODULE,
            "--model-dir", str(self._model_directory),
            "--weights", self._weights.path,
            "--vendor-dir", str(self._vendor_directory),
            "--source-sha256", self._weights.sha256,
            *self._arguments,
        ]

    def load(self) -> float:
        if self._process is not None:
            raise AdapterContractError(f"{PROJECT}: load called while the runner is running")
        environment = {**os.environ, **CHILD_ENVIRONMENT, "HF_HOME": str(self._root / "bench" / "vendor" / "hf-home")}
        try:
            self._process = subprocess.Popen(
                self.command(), stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd=self._root, env=environment, text=True, encoding="utf-8"
            )
        except OSError as error:
            raise AdapterError(f"{self._python} could not be started: {error}") from error
        reply = self._call({"op": "load"})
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
        details = dict(reply["details"])
        if version != VERSION:
            raise AdapterError(f"{PROJECT}: the runner imports mlx {version}, not the pinned {VERSION} of the lock file")
        if details.get("mlx_embeddings") != EMBEDDINGS_VERSION:
            raise AdapterError(
                f"{PROJECT}: the runner imports mlx-embeddings {details.get('mlx_embeddings')}, not the pinned {EMBEDDINGS_VERSION}"
            )
        settings = dict(reply["settings"])
        settings["configuration"] = self.configuration
        settings["tokenizer_file"] = {"path": self._tokenizer.path, "sha256": self._tokenizer.sha256}
        model_files = [ModelFile(path=path, sha256=self._weights.sha256 if path == self._weights.path else _digest(Path(path))) for path in reply["model_files"]]
        if not model_files or model_files[0].path != self._weights.path:
            raise AdapterContractError(f"{PROJECT}: the runner names {reply['model_files']} as its files, not the checked {self._weights.path} first")
        return ProjectInfo(version=version, settings=settings, model_files=(*model_files, self._tokenizer), details=details)

    def run(self, requests: Sequence[Request]) -> RunResult:
        reply = self._call({"op": "run", "requests": [request_object(request) for request in requests]})
        return RunResult(seconds=reply["seconds"], outcomes=tuple(RequestOutcome(outcome["id"]) for outcome in reply["outcomes"]))

    def single_text_times(self, requests: Sequence[Request]) -> Sequence[float]:
        reply = self._call({"op": "single", "requests": [request_object(request) for request in requests]})
        return list(reply["seconds"])

    def results(self, requests: Sequence[Request]) -> Sequence[raw.Result]:
        reply = self._call({"op": "results", "requests": [request_object(request) for request in requests]})
        return parse_results(self._kind, reply["results"])


def request_object(request: Request) -> dict:
    """One request as the runner reads it."""
    if request.kind == KIND_EMBED:
        return {"id": request.id, "role": request.role, "texts": list(request.texts)}
    if request.kind == KIND_LABEL_TOKENS:
        return {"id": request.id, "texts": list(request.texts)}
    if request.kind == KIND_LABEL_PAIRS:
        return {"id": request.id, "pairs": [list(pair) for pair in request.pairs]}
    raise AdapterContractError(f"{PROJECT}: a request of the kind {request.kind} cannot be sent to the runner")


def parse_results(kind: str, entries: Sequence[Mapping[str, Any]]) -> list[raw.Result]:
    """The runner's result entries as the types of `bench/harness/raw.py`."""
    result_type = _RESULT_TYPES[kind]
    results = []
    for entry in entries:
        fields = dict(entry)
        for key in ("vector", "ids", "labels", "probabilities"):
            if key in fields:
                fields[key] = tuple(fields[key])
        results.append(result_type(**fields))
    return results
