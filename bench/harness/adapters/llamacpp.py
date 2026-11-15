"""llama.cpp: the adapter of the project `llamacpp`, serving the encoder part
through the candidates of plan step 14 and the generative part through the
ladder of plan step 15.

The project is pinned to the release `v0.9.0` of llama.cpp, commit
`cd959bae99ff4bed22bef2604f45241c09bbb8c8` (2026-11-04), cloned into
`bench/vendor/llama.cpp` and built in release mode with Metal by
`bench/tools/build_llamacpp.sh` (`make llamacpp`), which also builds the
in-process runner `bench/llamacpp/runner.cpp` into `build/llamacpp/`,
converts the originals with the project's own converter at that commit into
`bench/vendor/gguf/<dir>-<type>.gguf` and builds the generative ladder with
the project's quantiser. The adapter starts the runner as its child, one
process per model and configuration, and drives it over standard input and
output with one JSON object per line, the wire shape of `bench/ort-go` (the
protocol is in the runner's header). The runner measures every time in its
own process.

Encoder candidates. A configuration names the output type of the converted
file (`f16` or `f32`), the batch layout and the number of sequences per batch
(analysis `261109-1831-request-sets-and-comparison-protocol.md`, part (d),
"llama.cpp: invocation and settings"):

    <outtype>-whole        every text of a request packed into as few batches
                           as the token budget allows, in request order
    <outtype>-sorted-s<n>  the texts sorted by length and packed into batches
                           of at most n sequences

`candidates` lists them in a fixed order, the smaller weights first:
f16-whole, f16-sorted-s1, f16-sorted-s4, f16-sorted-s16, then the same four
for f32. Every candidate runs with every layer on the GPU, the pooling the
manifest prescribes, normalisation in the runner, and a token budget per
batch of max(8192, the model's limit) that is also the context size. The
limit a text is held to is `base.token_limit`'s: the one the run names (the
closeness run names the reference record's), else the manifest's `token_cap`
where ax-k2-1 caps the model, else its `token_limit`; a longer text is
shortened to it, as the reference shortened it, and reported apart from the
figures.

What the project cannot run, established in step 14 against the pinned
commit (`CANNOT_RUN` below): the GTE architecture of
snowflake-arctic-embed-m-v2.0 and the two token-label models. For those
`candidates` and `create` raise `CannotRun` with the reason, so that the
selection record selects nothing and the protocol runner writes the
`cannot_run` record (spec C1.3). The two token-label models therefore never
reach the special-position and last-window questions that issue
`261110-1140-step-12-found-the-machine-check-refuses-under-ordinary-load-and-three-gaps-in-the-plan-and-analysis-text.md`
(items 3 and 4) settled for the ONNX Runtime runner; were llama.cpp to gain a
token-label route, its runner would have to emit the special positions and
walk the last window as `bench/ort-go` does, because both are measured
against the same reference records.

The pair classifier runs through the pooling type RANK, under which llama.cpp
attaches the classification head of `XLMRobertaForSequenceClassification`
to the graph; the runner composes each pair as the tokenizer does and reads
the two class scores (`bench/llamacpp/runner.cpp`).

The generative ladder (plan step 15). A configuration of a generative model
names a rung of weight sizes, the smallest weights first:

    q4_k_m   the converted file quantised with llama-quantize to Q4_K_M, the
             type Ollama's file of the 14B model uses (about 4.9 bits per
             weight on the 14B model)
    q5_k_m   the converted file quantised with llama-quantize to Q5_K_M
             (about 5.7 bits per weight), offered only for a model whose
             manifest names the GGUF blob Ollama runs, the 14B model: the
             first rung above the type of Ollama's own file, whose figure
             is the bar (layer plan `261115-1524-…`, step 1; discussion
             `261114-2125-…`, C9). `bench/tools/build_llamacpp.sh` does not
             build it; `create` has the existing build's quantiser write it
             from the bf16 file where it is missing, as the script builds
             the other rungs (into `<file>.partial`, renamed when complete,
             never rebuilt, stopping below 30 GiB free)
    q8_0     the converted file quantised with llama-quantize to Q8_0
    bf16     the converter's bf16 output: the published 16-bit precision of
             both originals, every weight as the publisher stored it

and, for a model whose manifest names the blob Ollama runs (`[models.ollama]`
with `model_blob_digest`, the 14B model), one more candidate,
`ollama-<quantisation>`, which loads that blob directly from Ollama's store
(`$OLLAMA_MODELS` or `~/.ollama/models`, `blobs/sha256-<digest>`) after
checking its size and SHA-256 against the manifest. That candidate stands
in for the project `ollama`: its closeness is recorded under that name and
it is never timed (`Candidate.stands_in_for`). The 9B model has no such
candidate: Ollama runs it through its MLX runner from 788 nvfp4 safetensors
blobs, which llama.cpp does not read. Whether the project runs the 9B
model's architecture was established on 2026-11-10 against the pinned
commit: the converter registers `Qwen3_5ForConditionalGeneration` and the
library carries the architecture `qwen35`; the converted file loads, renders
every check prompt to the reference's token ids and generates, so no
`CannotRun` is raised for it.

Every rung runs with every layer on the GPU, a context of `CONTEXT_SIZE`
tokens (the smallest power of two above the longest prompt plus
`max_tokens` of either frozen request set, 12 313 tokens, and the longest
scored sequence of either check set, 11 745), the prompt fed in chunks of
`PROMPT_BATCH` tokens and a scored sequence in chunks of `SCORE_BATCH`. The
chat template is the one embedded in the GGUF file, which the converter
copied from the publisher's `chat_template.jinja`, rendered by llama.cpp's
own jinja engine as llama-server renders it (the runner's header); the
record states whether it equals the published file. The runner drives the
decode loop, stops after exactly `max_tokens` tokens and never on an end
token (the report's token rule, part (c)), and serves `most_likely_tokens`
for the agreement measurement of `bench/harness/closeness.py`.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from bench.harness import raw, readers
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
from bench.harness.frozen import sha256_of
from bench.harness.manifest import PART_GENERATION, part_of
from bench.harness.requests import KIND_EMBED, KIND_GENERATE, KIND_LABEL_PAIRS, GenerateRequest, Request

PROJECT = "llamacpp"

# The pinned release: the tag and the commit it resolved to on 2026-11-10.
VERSION = "0.9.0"
TAG = "v0.9.0"
COMMIT = "cd959bae99ff4bed22bef2604f45241c09bbb8c8"

RUNNER = Path("build/llamacpp/llamacpp-runner")
GGUF_ROOT = Path("bench/vendor/gguf")
MODELS_ROOT = Path("models")
BUILD_TARGET = "make llamacpp"

OUTTYPES = ("f16", "f32")
LAYOUT_WHOLE = "whole"
LAYOUT_SORTED = "sorted"
SEQUENCES_PER_BATCH = (1, 4, 16)

# The token budget of a batch, which is also the context size: at least this
# many tokens, and never fewer than the model's limit.
MINIMUM_BUDGET = 8192

# The generative ladder, the smallest weights first, and the file type each
# rung is built in (the converter's output type or llama-quantize's type).
RUNGS = ("q4_k_m", "q5_k_m", "q8_0", "bf16")
RUNG_TYPES: Mapping[str, str] = {"q4_k_m": "Q4_K_M", "q5_k_m": "Q5_K_M", "q8_0": "Q8_0", "bf16": "bf16"}
# The rungs this adapter builds itself, offered only beside Ollama's GGUF
# blob (module header); the build script builds the others.
ADAPTER_BUILT_RUNGS = ("q5_k_m",)
QUANTIZE = Path("bench/vendor/llama.cpp/build/bin/llama-quantize")
SOURCE_RUNG = "bf16"
PARTIAL_SUFFIX = ".partial"
MINIMUM_FREE_GIB = 30
GIB = 1 << 30
STAND_IN_PROJECT = "ollama"
OLLAMA_MODELS_VARIABLE = "OLLAMA_MODELS"
OLLAMA_MODELS_DEFAULT = "~/.ollama/models"

# The context and the two chunk sizes of a generative run (module header).
CONTEXT_SIZE = 16384
PROMPT_BATCH = 2048
SCORE_BATCH = 512

# The pooling names of the manifest and the runner's flag for each.
_POOLING_FLAG = {"mean": "mean", "cls": "cls", "last_token": "last"}

# The encoder models the project cannot run, with the reason the record
# carries. Established on 2026-11-10 against the pinned commit: the converter
# `convert_hf_to_gguf.py` registers model classes by the `architectures`
# entry of config.json (`conversion/*.py`), and the inference library has no
# graph for these.
CANNOT_RUN: Mapping[str, str] = {
    "snowflake-arctic-embed-m-v2.0": (
        "the project's converter at commit cd959bae does not support the architecture GteModel "
        "(convert_hf_to_gguf.py: 'Model GteModel is not supported'), and src/llama-arch.cpp names "
        "no GTE architecture; the model cannot be converted to the project's file format"
    ),
    "sat-3l-sm": (
        "the project's converter at commit cd959bae does not support the architecture "
        "SubwordXLMForTokenClassification (convert_hf_to_gguf.py: 'Model SubwordXLMForTokenClassification "
        "is not supported'), and the library has no token-classification head: its classifier pooling "
        "(LLAMA_POOLING_TYPE_RANK) labels a sequence, not its tokens"
    ),
    "xlm-roberta-base-mapa_coarse-ner": (
        "the project's converter at commit cd959bae does not support the architecture "
        "XLMRobertaForTokenClassification (convert_hf_to_gguf.py: 'Model XLMRobertaForTokenClassification "
        "is not supported'), and the library has no token-classification head: its classifier pooling "
        "(LLAMA_POOLING_TYPE_RANK) labels a sequence, not its tokens"
    ),
}

_RESULT_TYPES = {
    KIND_EMBED: raw.EmbedResult,
    KIND_LABEL_PAIRS: raw.PairLabelsResult,
}

# SHA-256 of a model file, computed once per process: a candidate set builds
# eight adapters over the same two files, and the 14B blob is 8 GiB.
_DIGESTS: dict[str, str] = {}


# --- Candidates --------------------------------------------------------------------


def candidate_names() -> list[str]:
    """The encoder configuration names in their fixed order."""
    names = []
    for outtype in OUTTYPES:
        names.append(f"{outtype}-{LAYOUT_WHOLE}")
        names.extend(f"{outtype}-{LAYOUT_SORTED}-s{count}" for count in SEQUENCES_PER_BATCH)
    return names


def parse_candidate(name: str) -> tuple[str, str, int]:
    """(outtype, layout, sequences per batch) of an encoder candidate name;
    0 sequences stands for the whole layout. Raises `ValueError` for a name
    the project does not offer."""
    if name not in candidate_names():
        raise ValueError(f"{name!r} is not a candidate of {PROJECT}; the candidates are {', '.join(candidate_names())}")
    outtype, layout, *rest = name.split("-")
    if layout == LAYOUT_WHOLE:
        return outtype, layout, 0
    return outtype, layout, int(rest[0][1:])


def stand_in_name(model: Mapping[str, Any]) -> str | None:
    """The name of the candidate that loads Ollama's file of the model, or
    None where the manifest names no blob for it."""
    table = model.get("ollama")
    if table is None or table.get("model_blob_digest") is None:
        return None
    return f"{STAND_IN_PROJECT}-{str(table['quantisation']).lower()}"


def rungs_of(model: Mapping[str, Any]) -> list[str]:
    """The model's rungs, the smallest weights first (module header)."""
    offered = stand_in_name(model) is not None
    return [rung for rung in RUNGS if offered or rung not in ADAPTER_BUILT_RUNGS]


def generative_candidates(model: Mapping[str, Any]) -> list[Candidate]:
    """The rungs, the smallest weights first, and the stand-in where the
    manifest names Ollama's blob."""
    found = [Candidate(rung) for rung in rungs_of(model)]
    name = stand_in_name(model)
    if name is not None:
        found.append(Candidate(name, stands_in_for=STAND_IN_PROJECT))
    return found


def _refuse_if_cannot_run(model: Mapping[str, Any]) -> None:
    reason = CANNOT_RUN.get(model["name"])
    if reason is not None:
        raise CannotRun(reason)
    if part_of(model) != PART_GENERATION and model["kind"] not in _RESULT_TYPES:
        raise CannotRun(f"{PROJECT} serves no model of the kind {model['kind']}")


def candidates(context: AdapterContext) -> Sequence[Candidate]:
    _refuse_if_cannot_run(context.model)
    if part_of(context.model) == PART_GENERATION:
        return generative_candidates(context.model)
    return [Candidate(name) for name in candidate_names()]


# --- create ----------------------------------------------------------------------


def create(context: AdapterContext) -> Adapter:
    model = context.model
    _refuse_if_cannot_run(model)
    if context.configuration is None:
        raise NeedsConfiguration(f"{PROJECT} has candidates for {model['name']} and received no configuration name")
    root = context.repository_root
    runner = root / RUNNER
    if not runner.is_file():
        raise AdapterError(f"{runner} is missing; build it with {BUILD_TARGET}")
    if part_of(model) == PART_GENERATION:
        return _create_generative(context, runner)
    try:
        outtype, layout, sequences = parse_candidate(context.configuration)
    except ValueError as error:
        raise AdapterError(str(error)) from error
    gguf = root / GGUF_ROOT / f"{model['dir']}-{outtype}.gguf"
    if not gguf.is_file():
        raise AdapterError(f"{gguf} is missing; convert the model with {BUILD_TARGET}")
    return LlamaCppAdapter(
        root=root,
        runner=runner,
        model_file=ModelFile(path=str(gguf), sha256=_digest(gguf)),
        configuration=context.configuration,
        arguments=_arguments(model, token_limit(context), layout, sequences),
        kind=model["kind"],
    )


def _create_generative(context: AdapterContext, runner: Path) -> Adapter:
    model = context.model
    root = context.repository_root
    name = context.configuration
    if name in rungs_of(model):
        gguf = rung_path(root, model, name)
        if not gguf.is_file() and name in ADAPTER_BUILT_RUNGS:
            build_rung(root, model, name)
        if not gguf.is_file():
            raise AdapterError(f"{gguf} is missing; build the ladder with {BUILD_TARGET}")
        model_file = ModelFile(path=str(gguf), sha256=_digest(gguf))
    elif name is not None and name == stand_in_name(model):
        model_file = ollama_blob(model["ollama"])
    else:
        offered = ", ".join(candidate.name for candidate in generative_candidates(model))
        raise AdapterError(f"{name!r} is not a candidate of {PROJECT} for {model['name']}; the candidates are {offered}")
    template = root / MODELS_ROOT / model["dir"] / "chat_template.jinja"
    return LlamaCppAdapter(
        root=root,
        runner=runner,
        model_file=model_file,
        configuration=name,
        arguments=generative_arguments(),
        kind=KIND_GENERATE,
        published_template=template if template.is_file() else None,
    )


def rung_path(root: Path, model: Mapping[str, Any], rung: str) -> Path:
    return root / GGUF_ROOT / f"{model['dir']}-{rung}.gguf"


def build_rung(root: Path, model: Mapping[str, Any], rung: str, free_bytes: Callable[[Path], int] | None = None) -> None:
    """Quantise the model's bf16 file to the rung's type with the existing
    build's llama-quantize (module header); its output goes to stderr.
    Raises `AdapterError` naming what is missing or what failed."""
    source = rung_path(root, model, SOURCE_RUNG)
    if not source.is_file():
        raise AdapterError(f"{source} is missing; convert the model with {BUILD_TARGET}")
    quantizer = root / QUANTIZE
    if not quantizer.is_file():
        raise AdapterError(f"{quantizer} is missing; build it with {BUILD_TARGET}")
    target = rung_path(root, model, rung)
    free = (free_bytes or (lambda path: shutil.disk_usage(path).free))(target.parent)
    if free < MINIMUM_FREE_GIB * GIB:
        raise AdapterError(f"{free / GIB:.1f} GiB free under {target.parent}, below the {MINIMUM_FREE_GIB} GiB the ladder keeps; {rung} of {model['name']} is not built")
    partial = target.with_name(target.name + PARTIAL_SUFFIX)
    partial.unlink(missing_ok=True)
    command = [str(quantizer), str(source), str(partial), RUNG_TYPES[rung]]
    try:
        completed = subprocess.run(command, cwd=root, stdin=subprocess.DEVNULL, stdout=sys.stderr)
    except OSError as error:
        raise AdapterError(f"{quantizer} could not be started: {error}") from error
    if completed.returncode != 0 or not partial.is_file():
        raise AdapterError(f"{PROJECT}: quantising {source.name} to {RUNG_TYPES[rung]} failed (exit code {completed.returncode})")
    os.rename(partial, target)


def ollama_models_root() -> Path:
    """Ollama's model store: `$OLLAMA_MODELS`, else `~/.ollama/models`."""
    return Path(os.environ.get(OLLAMA_MODELS_VARIABLE) or OLLAMA_MODELS_DEFAULT).expanduser()


def ollama_blob_path(table: Mapping[str, Any], store: Path | None = None) -> Path:
    """The blob the manifest's `[models.ollama]` table names, in the store."""
    digest = str(table["model_blob_digest"])
    hexdigest = digest[len("sha256:"):] if digest.startswith("sha256:") else digest
    return (store or ollama_models_root()) / "blobs" / f"sha256-{hexdigest}"


def ollama_blob(table: Mapping[str, Any], store: Path | None = None) -> ModelFile:
    """Ollama's model file, checked by size and SHA-256 against the manifest.
    Raises `AdapterError` when it is missing or differs."""
    path = ollama_blob_path(table, store)
    if not path.is_file():
        raise AdapterError(f"{path} is missing; Ollama's store holds no blob {table['model_blob_digest']}")
    size = path.stat().st_size
    if size != table["model_blob_size"]:
        raise AdapterError(f"{path} has {size} bytes; the manifest records {table['model_blob_size']}")
    digest = _digest(path)
    if digest != path.name[len("sha256-"):]:
        raise AdapterError(f"{path} hashes to {digest}, not to the digest its name and the manifest state")
    return ModelFile(path=str(path), sha256=digest)


def _digest(path: Path) -> str:
    key = str(path)
    if key not in _DIGESTS:
        _DIGESTS[key] = sha256_of(path)
    return _DIGESTS[key]


def _arguments(model: Mapping[str, Any], limit: int, layout: str, sequences: int) -> list[str]:
    """The runner's flags for an encoder model and the candidate, beside the
    file; `limit` is what the run holds a text or pair to."""
    kind = model["kind"]
    arguments = [
        "--kind", kind,
        "--limit", str(limit),
        "--layout", layout,
        "--seqs", str(sequences),
        "--budget", str(max(MINIMUM_BUDGET, limit)),
    ]
    if kind == KIND_EMBED:
        arguments.extend([
            "--pooling", _POOLING_FLAG[model["pooling"]],
            "--dimension", str(model["dimension"]),
            "--query-prefix", model["query_prefix"],
            "--passage-prefix", model["passage_prefix"],
        ])
    return arguments


def generative_arguments() -> list[str]:
    """The runner's flags for a generative model, the same for every rung."""
    return [
        "--kind", KIND_GENERATE,
        "--ctx", str(CONTEXT_SIZE),
        "--batch", str(PROMPT_BATCH),
        "--score-batch", str(SCORE_BATCH),
    ]


# --- The adapter -----------------------------------------------------------------


class LlamaCppAdapter(Adapter):
    project = PROJECT

    def __init__(
        self,
        *,
        root: Path,
        runner: Path,
        model_file: ModelFile,
        configuration: str,
        arguments: Sequence[str],
        kind: str,
        published_template: Path | None = None,
    ) -> None:
        self.configuration = configuration
        self._root = root
        self._runner = runner
        self._model_file = model_file
        self._arguments = list(arguments)
        self._kind = kind
        self._published_template = published_template
        self._process: subprocess.Popen | None = None

    # --- The child process ---------------------------------------------------------

    def load(self) -> float:
        if self._process is not None:
            raise AdapterContractError(f"{PROJECT}: load called while the runner is running")
        command = [str(self._runner), "--model", self._model_file.path, *self._arguments]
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
            raise AdapterError(f"{PROJECT}: the runner links llama.cpp {version}, not the pinned release {VERSION}")
        if details.get("commit") != COMMIT:
            raise AdapterError(f"{PROJECT}: the runner was built from commit {details.get('commit')}, not the pinned {COMMIT}")
        settings = dict(reply["settings"])
        settings["configuration"] = self.configuration
        details["tag"] = TAG
        if self._kind == KIND_GENERATE:
            details["chat_template"] = template_summary(details.get("chat_template"), self._published_template)
            settings["rung_type"] = RUNG_TYPES.get(self.configuration, "Ollama's file as its store holds it")
        return ProjectInfo(version=version, settings=settings, model_files=(self._model_file,), details=details)

    def run(self, requests: Sequence[Request]) -> RunResult:
        reply = self._call({"op": "run", "requests": [request_object(request) for request in requests]})
        return RunResult(seconds=reply["seconds"], outcomes=tuple(parse_outcome(outcome) for outcome in reply["outcomes"]))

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
        return parse_results(self._kind, reply["results"])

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
    fields of a generation request, nothing else for an encoder request."""
    if "generated_tokens" not in outcome:
        return RequestOutcome(outcome["id"])
    return RequestOutcome(
        outcome["id"],
        prompt_tokens=outcome["prompt_tokens"],
        generated_tokens=outcome["generated_tokens"],
        stop_cause=outcome["stop_cause"],
        details=dict(outcome.get("details", {})),
    )


def parse_results(kind: str, entries: Sequence[Mapping[str, Any]]) -> list[raw.Result]:
    """The runner's result entries as the types of `bench/harness/raw.py`."""
    result_type = _RESULT_TYPES[kind]
    results = []
    for entry in entries:
        fields = dict(entry)
        for key in ("vector", "probabilities"):
            if key in fields:
                fields[key] = tuple(fields[key])
        results.append(result_type(**fields))
    return results


def template_summary(source: Any, published: Path | None) -> dict:
    """What the record keeps of the template the runner rendered: its hash
    and size, and whether it equals the publisher's chat_template.jinja."""
    if not isinstance(source, str):
        return {"present": False}
    summary: dict[str, Any] = {
        "present": True,
        "sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
        "characters": len(source),
        "published_file": None if published is None else str(published),
        "equals_published_file": None,
    }
    if published is not None:
        summary["equals_published_file"] = published.read_text(encoding="utf-8") == source
    return summary
