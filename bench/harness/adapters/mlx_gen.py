"""MLX: the adapter of the project `mlx` for the generation part (plan step
17). `mlx_enc` serves the encoder part; the runner prefers the module of the
part (`adapters/base.py`, "How the runner finds an adapter").

The project is MLX as the harness environment of `make venv` pins it in
`bench/harness/requirements.lock`: `mlx` 0.32.4 and `mlx-lm` 0.32.2
(analysis `261109-1831-request-sets-and-comparison-protocol.md`, part (d),
"Versions"). The adapter starts the runner program `bench/mlx/gen.py` as its
child with the Python of `bench/.venv`, one process per model and
configuration, and drives it over standard input and output with one JSON
object per line, the wire shape of `bench/ort-go`, `bench/llamacpp` and
`bench/mlx/enc.py` (the protocol is in the runner's header). The runner
loads the model through mlx-lm, runs it on the GPU in process and measures
every time in its own process; the harness itself imports no MLX. The
adapter checks the runner's versions against the pins and refuses a session
on a difference.

The ladder. A configuration of a generative model names a rung of weight
sizes, the smallest weights first, named so that the records read beside
llama.cpp's (`q4_k_m`, `q8_0`, `bf16`):

    q4_g64       mlx-lm's affine quantisation, 4 bits, group size 64, of every
                 linear and embedding layer (the package's default scheme)
    nvfp4_mxfp8  Ollama's mixed recipe of its 9B file: mxfp8 on the head,
                 the embeddings and the full-attention projections, nvfp4
                 with a per-tensor global scale on the other quantised
                 linear layers, the rest bf16
    nvfp4s_mxfp8 the same recipe with each nvfp4 block scale chosen by an
                 error search, as the reference file's were (discussion
                 `261115-1705-…`, C20, C24)
    nvfp4mo_mxfp8 the same recipe with NVIDIA ModelOpt's nvfp4 reproduced,
                 the global scale shared across the fused pairs gate/up
                 and in_proj_qkv/in_proj_z as the reference file's is
                 (analysis `261115-1928-…`)
    nvfp4_g16   nvfp4 with a per-tensor global scale on every linear layer
    q8_g64       affine quantisation, 8 bits, group size 64
    bf16         the published 16-bit precision, every weight as the
                 publisher stored it, in the package's own file layout

The four nvfp4 rungs (layer plan `261115-1524-…`, step 1; discussion
`261114-2125-…`, C2, C10) are offered only for a model whose manifest names
Ollama's MLX runner, the 9B model: they reproduce the scheme of the file
Ollama runs there, and the mixed recipe is written against that file's
layout (the runner's header). Every other generative model keeps the three
rungs.

Each rung is a directory `bench/vendor/mlx/<dir>-<rung>/` that
`mlx_lm.convert` writes from the published files (git-ignored). `create`
has the runner build a rung that is missing (`--prepare`, idempotent: a
built rung is never rebuilt, and the build stops below 30 GiB free) and
then holds the rung's `conversion.json` to the manifest: every published
weight file the manifest names has to appear among the rung's sources with
the same size and SHA-256, so a rung built from other files is refused and
named, never silently used or silently removed. The rung's own weight
files are hashed into the record's `model_files`.

The stand-in. For a model whose manifest names Ollama's MLX runner
(`[models.ollama]` with `runner = "mlx"`, the 9B model), one more
candidate, `ollama-<quantisation>`, loads the file Ollama runs: 788 blobs
in its store (`$OLLAMA_MODELS` or `~/.ollama/models`), one safetensors
file per tensor, read in place and never copied. The candidate stands in
for the project `ollama`: its closeness is recorded under that name and it
is never timed (`Candidate.stands_in_for`). Whether mlx-lm loads that file
was established on 2026-11-11: the package's own `load` refuses it (its
ModelOpt branch takes the algorithm `NVFP4` alone, and the file mixes nvfp4
and mxfp8 tensors), and the runner loads it itself into the package's
`qwen3_5` model class with the package's quantised layers; the runner's
header states the layout and the check that fixed the convention of the
per-tensor scale. The adapter resolves the store's manifest file from the
tag, holds its runner to the manifest's, takes the variant whose digest
starts with the manifest's `id` as the model file (the digest the Ollama
adapter records), checks that blob against its digest and every tensor
blob's size against the manifest; the runner then checks every tensor
blob's SHA-256 before it reads it. The 14B model has no MLX stand-in:
Ollama runs it through llama.cpp from a GGUF blob, which the llama.cpp
adapter loads (plan step 15).

Every rung runs with a context bound of `CONTEXT_SIZE` tokens (the smallest
power of two above the longest prompt plus `max_tokens` of either frozen
request set, 12 313 tokens, and the longest scored sequence of either check
set, 11 745, as llama.cpp runs it): a request over it is refused, never
shortened. The prompt is fed in chunks of `PREFILL` tokens and a scored
sequence in chunks of `SCORE_BATCH`. The chat template is the publisher's
`chat_template.jinja`, which `mlx_lm.convert` copies into the rung and the
runner renders through the tokenizer's own engine; the record states
whether it equals the published file. The runner drives the decode loop
through `generate_step`, stops after exactly `max_tokens` tokens and never
on an end token (the report's token rule, part (c)), and serves
`most_likely_tokens` for the agreement measurement of
`bench/harness/closeness.py`.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from bench.harness import manifest, readers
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
    RunResult,
)
from bench.harness.adapters.llamacpp import (
    STAND_IN_PROJECT,
    ollama_models_root,
    parse_outcome,
    request_object,
    template_summary,
)
from bench.harness.adapters.mlx_enc import (
    CHILD_ENVIRONMENT,
    FETCH_TARGET,
    MODELS_ROOT,
    PYTHON,
    VENDOR_ROOT,
    VENV_TARGET,
    VERSION,
)
from bench.harness.frozen import sha256_of
from bench.harness.manifest import PART_GENERATION, part_of
from bench.harness.requests import KIND_GENERATE, Request

PROJECT = "mlx"

# The pinned version of mlx-lm in bench/harness/requirements.lock; the mlx
# pin is mlx_enc.VERSION.
LM_VERSION = "0.32.2"

MODULE = "bench.mlx.gen"
STAGING_ROOT = VENDOR_ROOT / "staging"
CONVERSION_FILE = "conversion.json"
WEIGHT_PREFIX = "model"
WEIGHT_SUFFIX = ".safetensors"

# The generative ladder, the smallest weights first, and the quantisation
# each rung is built in (the runner's header).
RUNGS = ("q4_g64", "nvfp4_mxfp8", "nvfp4s_mxfp8", "nvfp4mo_mxfp8", "nvfp4_g16", "q8_g64", "bf16")
# The rungs offered only where the manifest names Ollama's MLX runner (module header).
OLLAMA_SCHEME_RUNGS = ("nvfp4_mxfp8", "nvfp4s_mxfp8", "nvfp4mo_mxfp8", "nvfp4_g16")
RUNG_TYPES: Mapping[str, str] = {
    "q4_g64": "affine, 4 bits, group size 64",
    "nvfp4_mxfp8": "Ollama's mixed recipe: mxfp8 group size 32 on the head, the embeddings and the full-attention projections; nvfp4 group size 16 with a per-tensor global scale on the other quantised linear layers; the rest bf16",
    "nvfp4s_mxfp8": "Ollama's mixed recipe as nvfp4_mxfp8, with each nvfp4 block scale chosen by a search over 17 e4m3 values around blockamax / 6 for the smallest squared error instead of from the block's amax",
    "nvfp4mo_mxfp8": "Ollama's mixed recipe as nvfp4_mxfp8, with NVIDIA ModelOpt's nvfp4 reproduced: each block scale searched over all 126 positive e4m3 values for the smallest squared error; gate_proj and up_proj of a layer share the larger global amax before the search, in_proj_qkv and in_proj_z of a layer search at their own and share the larger at export, where each block scale is cast again to e4m3 (round half up) and the codes requantised",
    "nvfp4_g16": "nvfp4, group size 16, with a per-tensor global scale, on every linear layer; the embeddings bf16",
    "q8_g64": "affine, 8 bits, group size 64",
    "bf16": "none: the published bf16 precision",
}
STAND_IN_RUNNER = "mlx"
OLLAMA_MANIFESTS = Path("manifests/registry.ollama.ai/library")
OLLAMA_TENSOR = "application/vnd.ollama.image.tensor"

# The context bound and the two chunk sizes of a generative run (module header).
CONTEXT_SIZE = 16384
PREFILL = 2048
SCORE_BATCH = 2048

# SHA-256 of a file, computed once per process: the bf16 rung of the 14B
# model is 27 GiB, and the candidate set builds every rung's adapter.
_DIGESTS: dict[str, str] = {}


# --- Candidates --------------------------------------------------------------------


def stand_in_name(model: Mapping[str, Any]) -> str | None:
    """The name of the candidate that loads Ollama's file of the model, or
    None where Ollama does not run the model through its MLX runner."""
    table = model.get("ollama")
    if table is None or table.get("runner") != STAND_IN_RUNNER:
        return None
    return f"{STAND_IN_PROJECT}-{str(table['quantisation']).lower()}"


def rungs_of(model: Mapping[str, Any]) -> list[str]:
    """The model's rungs, the smallest weights first (module header)."""
    offered = stand_in_name(model) is not None
    return [rung for rung in RUNGS if offered or rung not in OLLAMA_SCHEME_RUNGS]


def generative_candidates(model: Mapping[str, Any]) -> list[Candidate]:
    found = [Candidate(rung) for rung in rungs_of(model)]
    name = stand_in_name(model)
    if name is not None:
        found.append(Candidate(name, stands_in_for=STAND_IN_PROJECT))
    return found


def _refuse_if_cannot_run(model: Mapping[str, Any]) -> None:
    if part_of(model) != PART_GENERATION or model["kind"] != KIND_GENERATE:
        raise CannotRun(f"{PROJECT}_gen serves the generation part, not a model of the kind {model['kind']}")


def candidates(context: AdapterContext) -> Sequence[Candidate]:
    _refuse_if_cannot_run(context.model)
    return generative_candidates(context.model)


# --- create ----------------------------------------------------------------------


def create(context: AdapterContext) -> Adapter:
    model = context.model
    _refuse_if_cannot_run(model)
    name = context.configuration
    if name is None:
        raise NeedsConfiguration(f"{PROJECT} has candidates for {model['name']} and received no configuration name")
    root = context.repository_root
    python = root / PYTHON
    if not python.is_file():
        raise AdapterError(f"{python} is missing; build the harness environment with {VENV_TARGET}")
    template = root / MODELS_ROOT / model["dir"] / "chat_template.jinja"
    if name in rungs_of(model):
        directory = rung_directory(root, model, name)
        ensure_rung(root, model, name, python)
        shards = tuple(ModelFile(path=str(path), sha256=_digest(path)) for path in weight_files(directory))
        return MlxGeneratorAdapter(
            root=root,
            python=python,
            configuration=name,
            arguments=["--rung-dir", str(directory), "--rung", name, *_bounds()],
            model_files=shards,
            published_template=template if template.is_file() else None,
        )
    if name == stand_in_name(model):
        store = ollama_models_root()
        variant = ollama_variant(model["ollama"], store)
        return MlxGeneratorAdapter(
            root=root,
            python=python,
            configuration=name,
            arguments=["--ollama-manifest", str(ollama_manifest_path(model["ollama"], store)), *_bounds()],
            model_files=(variant,),
            published_template=None,
            stand_in=True,
        )
    offered = ", ".join(candidate.name for candidate in generative_candidates(model))
    raise AdapterError(f"{name!r} is not a candidate of {PROJECT} for {model['name']}; the candidates are {offered}")


def _bounds() -> list[str]:
    return ["--ctx", str(CONTEXT_SIZE), "--prefill", str(PREFILL), "--score-batch", str(SCORE_BATCH)]


def rung_directory(root: Path, model: Mapping[str, Any], rung: str) -> Path:
    return root / VENDOR_ROOT / f"{model['dir']}-{rung}"


def weight_files(directory: Path) -> list[Path]:
    return sorted(path for path in directory.iterdir() if path.name.startswith(WEIGHT_PREFIX) and path.name.endswith(WEIGHT_SUFFIX))


def published_weights(model: Mapping[str, Any]) -> list[manifest.FileEntry]:
    """The published weight files the manifest names with size and SHA-256."""
    found = [
        entry
        for entry in manifest.file_entries(model)
        if entry.role == manifest.ROLE_MODEL and entry.path.startswith(WEIGHT_PREFIX) and entry.path.endswith(WEIGHT_SUFFIX)
    ]
    if not found:
        raise AdapterError(f"{model['name']}: the manifest names no {WEIGHT_PREFIX}*{WEIGHT_SUFFIX} file")
    for entry in found:
        if entry.size is None or entry.sha256 is None:
            raise AdapterError(f"{model['name']}: the manifest names no size and SHA-256 for {entry.path}")
    return found


def build_rung(root: Path, model: Mapping[str, Any], rung: str, python: Path) -> None:
    """Have the runner build the rung; its progress goes to stderr."""
    command = [
        str(python), "-B", "-m", MODULE, "--prepare",
        "--rung", rung,
        "--source-dir", str(root / MODELS_ROOT / model["dir"]),
        "--rung-dir", str(rung_directory(root, model, rung)),
        "--staging-dir", str(root / STAGING_ROOT / model["dir"]),
    ]
    environment = {**os.environ, **CHILD_ENVIRONMENT, "HF_HOME": str(root / "bench" / "vendor" / "hf-home")}
    try:
        completed = subprocess.run(command, cwd=root, env=environment, stdin=subprocess.DEVNULL)
    except OSError as error:
        raise AdapterError(f"{python} could not be started: {error}") from error
    if completed.returncode != 0:
        raise AdapterError(f"{PROJECT}: building the rung {rung} of {model['name']} failed (exit code {completed.returncode})")


def ensure_rung(
    root: Path, model: Mapping[str, Any], rung: str, python: Path, build: Callable[[Path, Mapping[str, Any], str, Path], None] = build_rung
) -> dict:
    """The rung's conversion record, after the rung was built where missing
    and its sources were held to the manifest."""
    directory = rung_directory(root, model, rung)
    record_path = directory / CONVERSION_FILE
    if not record_path.is_file():
        if directory.exists():
            raise AdapterError(f"{directory} exists without {CONVERSION_FILE}; remove it so that the rung is built again")
        build(root, model, rung, python)
        if not record_path.is_file():
            raise AdapterError(f"{PROJECT}: the build of {rung} for {model['name']} left no {record_path}")
    record = json.loads(record_path.read_text(encoding="utf-8"))
    if record.get("rung") != rung:
        raise AdapterError(f"{record_path} records the rung {record.get('rung')!r}, not {rung}")
    sources = {Path(entry["path"]).name: entry for entry in record.get("source", [])}
    for entry in published_weights(model):
        source = sources.get(entry.path)
        if source is None or source.get("size") != entry.size or source.get("sha256") != entry.sha256:
            raise AdapterError(
                f"{directory} was built from other files than the manifest names for {entry.path} "
                f"(size {entry.size}, SHA-256 {entry.sha256}); remove the directory so that the rung is built again"
            )
        published = root / MODELS_ROOT / model["dir"] / entry.path
        if not published.is_file():
            raise AdapterError(f"{published} is missing; fetch it with {FETCH_TARGET}")
        if published.stat().st_size != entry.size:
            raise AdapterError(f"{published} has {published.stat().st_size} bytes; the manifest records {entry.size}")
    if not weight_files(directory):
        raise AdapterError(f"{directory} holds no {WEIGHT_PREFIX}*{WEIGHT_SUFFIX} file")
    return record


def _digest(path: Path) -> str:
    key = str(path)
    if key not in _DIGESTS:
        _DIGESTS[key] = sha256_of(path)
    return _DIGESTS[key]


# --- Ollama's store --------------------------------------------------------------


def ollama_manifest_path(table: Mapping[str, Any], store: Path | None = None) -> Path:
    """The manifest file of the tag in Ollama's store."""
    tag = str(table["tag"])
    name, _, version = tag.partition(":")
    if not name or not version:
        raise AdapterError(f"{tag!r} is not a tag of the form name:version")
    return (store or ollama_models_root()) / OLLAMA_MANIFESTS / name / version


def ollama_variant(table: Mapping[str, Any], store: Path | None = None) -> ModelFile:
    """The variant Ollama runs for the tag, as the blob of its manifest layer
    whose digest starts with the manifest's `id`, checked against its digest;
    every tensor blob is checked by size. Raises `AdapterError`."""
    store = store or ollama_models_root()
    path = ollama_manifest_path(table, store)
    if not path.is_file():
        raise AdapterError(f"{path} is missing; Ollama's store holds no manifest for {table['tag']}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise AdapterError(f"{path}: not a JSON file: {error}") from error
    if data.get("runner") != table.get("runner"):
        raise AdapterError(f"{path} names the runner {data.get('runner')!r}; the manifest records {table.get('runner')!r}")
    layers = data.get("layers") if isinstance(data.get("layers"), list) else []
    prefix = f"sha256:{table['id']}"
    variants = [layer for layer in layers if str(layer.get("digest", "")).startswith(prefix)]
    if len(variants) != 1:
        raise AdapterError(f"{path} lists {len(variants)} layer(s) whose digest starts with the manifest's id {table['id']}")
    blob = _blob_path(store, variants[0]["digest"])
    if not blob.is_file():
        raise AdapterError(f"{blob} is missing; Ollama's store holds no blob {variants[0]['digest']}")
    digest = _digest(blob)
    if digest != blob.name[len("sha256-"):]:
        raise AdapterError(f"{blob} hashes to {digest}, not to the digest its name states")
    tensors = [layer for layer in layers if layer.get("mediaType") == OLLAMA_TENSOR]
    if not tensors:
        raise AdapterError(f"{path} lists no tensor layer")
    for layer in tensors:
        tensor = _blob_path(store, layer["digest"])
        if not tensor.is_file():
            raise AdapterError(f"{tensor} is missing; Ollama's store holds no blob for {layer.get('name')}")
        if tensor.stat().st_size != layer.get("size"):
            raise AdapterError(f"{tensor} has {tensor.stat().st_size} bytes; the manifest records {layer.get('size')} for {layer.get('name')}")
    return ModelFile(path=str(blob), sha256=digest)


def _blob_path(store: Path, digest: str) -> Path:
    hexdigest = digest[len("sha256:"):] if digest.startswith("sha256:") else digest
    return store / "blobs" / f"sha256-{hexdigest}"


# --- The adapter -----------------------------------------------------------------


class MlxGeneratorAdapter(Adapter):
    project = PROJECT

    def __init__(
        self,
        *,
        root: Path,
        python: Path,
        configuration: str,
        arguments: Sequence[str],
        model_files: tuple[ModelFile, ...],
        published_template: Path | None,
        stand_in: bool = False,
    ) -> None:
        self.configuration = configuration
        self._root = root
        self._python = python
        self._arguments = list(arguments)
        self._model_files = model_files
        self._published_template = published_template
        self._stand_in = stand_in
        self._process: subprocess.Popen | None = None

    # --- The child process ---------------------------------------------------------

    def command(self) -> list[str]:
        return [str(self._python), "-B", "-m", MODULE, *self._arguments]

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
        if details.get("mlx_lm") != LM_VERSION:
            raise AdapterError(f"{PROJECT}: the runner imports mlx-lm {details.get('mlx_lm')}, not the pinned {LM_VERSION}")
        settings = dict(reply["settings"])
        settings["configuration"] = self.configuration
        settings["rung_type"] = RUNG_TYPES.get(self.configuration, "Ollama's file as its store holds it")
        details["chat_template"] = template_summary(details.pop("chat_template_source", None), self._published_template)
        if not self._stand_in:
            reported = [str(path) for path in reply["model_files"]]
            if reported != [model_file.path for model_file in self._model_files]:
                raise AdapterContractError(f"{PROJECT}: the runner names {reported} as its files, not the checked rung files")
        return ProjectInfo(version=version, settings=settings, model_files=self._model_files, details=details)

    def run(self, requests: Sequence[Request]) -> RunResult:
        reply = self._call({"op": "run", "requests": [request_object(request) for request in requests]})
        return RunResult(seconds=reply["seconds"], outcomes=tuple(parse_outcome(outcome) for outcome in reply["outcomes"]))

    def first_piece_times(self, requests: Sequence[Request]) -> Sequence[float]:
        reply = self._call({"op": "first_piece", "requests": [request_object(request) for request in requests]})
        return list(reply["seconds"])

    def most_likely_tokens(self, sequences: Sequence[Sequence[int]]) -> Sequence[Sequence[int]]:
        reply = self._call({"op": "scores", "sequences": [list(sequence) for sequence in sequences]})
        tokens = [list(entry) for entry in reply["tokens"]]
        if [len(entry) for entry in tokens] != [len(sequence) for sequence in sequences]:
            raise AdapterContractError(f"{PROJECT}: the runner returned token lists that do not match the sequences")
        return tokens
