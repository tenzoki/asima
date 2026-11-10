"""llama.cpp: the adapter of the project `llamacpp`, serving the encoder part
through the candidates of plan step 14. The generative part of step 15 is to
be served from this module as well; its hooks are named at the end and
implement nothing yet.

The project is pinned to the release `v0.9.0` of llama.cpp, commit
`cd959bae99ff4bed22bef2604f45241c09bbb8c8` (2026-11-04), cloned into
`bench/vendor/llama.cpp` and built in release mode with Metal by
`bench/tools/build_llamacpp.sh` (`make llamacpp`), which also builds the
in-process runner `bench/llamacpp/runner.cpp` into `build/llamacpp/` and
converts the encoder originals with the project's own converter at that
commit into `bench/vendor/gguf/<dir>-<outtype>.gguf`. The adapter starts the
runner as its child, one process per model and configuration, and drives it
over standard input and output with one JSON object per line, the wire shape
of `bench/ort-go` (the protocol is in the runner's header). The runner
measures every time in its own process.

Candidates. A configuration of this project names the output type of the
converted file (`f16` or `f32`), the batch layout and the number of sequences
per batch (analysis `261109-1831-request-sets-and-comparison-protocol.md`,
part (d), "llama.cpp: invocation and settings"):

    <outtype>-whole        every text of a request packed into as few batches
                           as the token budget allows, in request order
    <outtype>-sorted-s<n>  the texts sorted by length and packed into batches
                           of at most n sequences

`candidates` lists them in a fixed order, the smaller weights first:
f16-whole, f16-sorted-s1, f16-sorted-s4, f16-sorted-s16, then the same four
for f32. Every candidate runs with every layer on the GPU, the pooling the
manifest prescribes, normalisation in the runner, and a token budget per
batch of max(8192, the model's limit) that is also the context size. The
limit a text is held to is the manifest's `token_cap` where ax-k2-1 caps the
model, else its `token_limit`; a longer text is shortened to it, as the
reference shortened it, and reported apart from the figures.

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
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, Mapping, Sequence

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
)
from bench.harness.frozen import sha256_of
from bench.harness.manifest import PART_GENERATION, part_of
from bench.harness.requests import KIND_EMBED, KIND_LABEL_PAIRS, Request

PROJECT = "llamacpp"

# The pinned release: the tag and the commit it resolved to on 2026-11-10.
VERSION = "0.9.0"
TAG = "v0.9.0"
COMMIT = "cd959bae99ff4bed22bef2604f45241c09bbb8c8"

RUNNER = Path("build/llamacpp/llamacpp-runner")
GGUF_ROOT = Path("bench/vendor/gguf")
BUILD_TARGET = "make llamacpp"

OUTTYPES = ("f16", "f32")
LAYOUT_WHOLE = "whole"
LAYOUT_SORTED = "sorted"
SEQUENCES_PER_BATCH = (1, 4, 16)

# The token budget of a batch, which is also the context size: at least this
# many tokens, and never fewer than the model's limit.
MINIMUM_BUDGET = 8192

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
# eight adapters over the same two files.
_DIGESTS: dict[str, str] = {}


# --- Candidates --------------------------------------------------------------------


def candidate_names() -> list[str]:
    """The configuration names in their fixed order."""
    names = []
    for outtype in OUTTYPES:
        names.append(f"{outtype}-{LAYOUT_WHOLE}")
        names.extend(f"{outtype}-{LAYOUT_SORTED}-s{count}" for count in SEQUENCES_PER_BATCH)
    return names


def parse_candidate(name: str) -> tuple[str, str, int]:
    """(outtype, layout, sequences per batch) of a candidate name; 0 sequences
    stands for the whole layout. Raises `ValueError` for a name the project
    does not offer."""
    if name not in candidate_names():
        raise ValueError(f"{name!r} is not a candidate of {PROJECT}; the candidates are {', '.join(candidate_names())}")
    outtype, layout, *rest = name.split("-")
    if layout == LAYOUT_WHOLE:
        return outtype, layout, 0
    return outtype, layout, int(rest[0][1:])


def _refuse_if_cannot_run(model: Mapping[str, Any]) -> None:
    if part_of(model) == PART_GENERATION:
        raise CannotRun(f"the generative part of {PROJECT} is plan step 15's and is not implemented")
    reason = CANNOT_RUN.get(model["name"])
    if reason is not None:
        raise CannotRun(reason)
    if model["kind"] not in _RESULT_TYPES:
        raise CannotRun(f"{PROJECT} serves no model of the kind {model['kind']}")


def candidates(context: AdapterContext) -> Sequence[Candidate]:
    _refuse_if_cannot_run(context.model)
    return [Candidate(name) for name in candidate_names()]


# --- create ----------------------------------------------------------------------


def create(context: AdapterContext) -> Adapter:
    model = context.model
    _refuse_if_cannot_run(model)
    if context.configuration is None:
        raise NeedsConfiguration(f"{PROJECT} has candidates for {model['name']} and received no configuration name")
    try:
        outtype, layout, sequences = parse_candidate(context.configuration)
    except ValueError as error:
        raise AdapterError(str(error)) from error
    root = context.repository_root
    runner = root / RUNNER
    if not runner.is_file():
        raise AdapterError(f"{runner} is missing; build it with {BUILD_TARGET}")
    gguf = root / GGUF_ROOT / f"{model['dir']}-{outtype}.gguf"
    if not gguf.is_file():
        raise AdapterError(f"{gguf} is missing; convert the model with {BUILD_TARGET}")
    return LlamaCppAdapter(
        root=root,
        runner=runner,
        model_file=ModelFile(path=str(gguf), sha256=_digest(gguf)),
        configuration=context.configuration,
        arguments=_arguments(model, layout, sequences),
        kind=model["kind"],
    )


def _digest(path: Path) -> str:
    key = str(path)
    if key not in _DIGESTS:
        _DIGESTS[key] = sha256_of(path)
    return _DIGESTS[key]


def _arguments(model: Mapping[str, Any], layout: str, sequences: int) -> list[str]:
    """The runner's flags for the model and the candidate, beside the file."""
    kind = model["kind"]
    limit = model.get("token_cap", model["token_limit"])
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
    ) -> None:
        self.configuration = configuration
        self._root = root
        self._runner = runner
        self._model_file = model_file
        self._arguments = list(arguments)
        self._kind = kind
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
        return ProjectInfo(version=version, settings=settings, model_files=(self._model_file,), details=details)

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
        return parse_results(self._kind, reply["results"])


def request_object(request: Request) -> dict:
    """One request as the runner reads it."""
    if request.kind == KIND_EMBED:
        return {"id": request.id, "role": request.role, "texts": list(request.texts)}
    if request.kind == KIND_LABEL_PAIRS:
        return {"id": request.id, "pairs": [list(pair) for pair in request.pairs]}
    raise AdapterContractError(f"{PROJECT}: a request of the kind {request.kind} cannot be sent to the runner")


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


# --- The generative part (plan step 15) ------------------------------------------------
#
# Step 15 adds the ladder of the generative models here: `candidates` lists
# its rungs after the encoder check above, `create` builds an adapter that
# serves `run`, `first_piece_times` and `most_likely_tokens` through the same
# runner, and a rung that loads the file Ollama runs stands in for `ollama`.
# Until then `_refuse_if_cannot_run` answers the generative part with
# `CannotRun`.
