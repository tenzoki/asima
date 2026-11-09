"""The interface every project implements.

An adapter stands for one project running one model. The protocol runner calls
it and never the project itself, so every project is driven the same way.

Where the time is taken. A project is timed in its own process around the
request loop, so that no project is charged for the hop from the harness to its
process. `run` therefore returns the time the project's process measured, from
the first request to the last result, and the runner takes no time of its own.
The same holds for `load`, `single_text_times` and `first_piece_times`.

How the runner finds an adapter. A project named `p` lives in the module
`bench.harness.adapters.p`. A project that splits its adapter by part uses
`bench.harness.adapters.p_enc` for the encoder part and `p_gen` for the
generation part, and the split module is preferred where it exists. The module
exposes

    def create(context: AdapterContext) -> Adapter

which returns an adapter, or raises `DoesNotTakePart` or `CannotRun` with the
reason. The runner writes the matching record for either.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from bench.harness.requests import Request, RequestSet

# Why a generation ended. The token rule is met by `STOP_LIMIT` only.
STOP_LIMIT = "limit"
STOP_END_TOKEN = "end_token"
STOP_SEQUENCE = "stop_sequence"
STOP_CAUSES = (STOP_LIMIT, STOP_END_TOKEN, STOP_SEQUENCE)


class DoesNotTakePart(Exception):
    """The project does not take part for this model, by the rules of the
    comparison. Example: ONNX Runtime for a model ax-k2-1 does not run through it."""


class CannotRun(Exception):
    """The project takes part but cannot run this model. The message is the
    reason the record carries (spec, C1, third criterion)."""


class AdapterContractError(RuntimeError):
    """An adapter returned something the interface does not allow."""


@dataclass(frozen=True)
class ModelFile:
    """A file the project runs the model from. For a project that names its
    model by a tag, `path` is the tag and `sha256` the digest it resolves to."""

    path: str
    sha256: str


@dataclass(frozen=True)
class ProjectInfo:
    version: str
    settings: Mapping[str, Any]
    model_files: tuple[ModelFile, ...]
    # What only this project has to record, for example Ollama's runner and
    # the digest of the variant that ran.
    details: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RequestOutcome:
    """What the project reports for one request of a run. The three token
    fields are required for a generation request and stay `None` otherwise."""

    request_id: str
    prompt_tokens: int | None = None
    generated_tokens: int | None = None
    stop_cause: str | None = None
    # Per-request facts of one project, for example Ollama's cached prompt tokens.
    details: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RunResult:
    # Wall-clock seconds from the first request to the last result, measured
    # in the project's process.
    seconds: float
    # One outcome per request, in the order the requests were given.
    outcomes: tuple[RequestOutcome, ...]


@dataclass(frozen=True)
class AdapterContext:
    """What `create` receives."""

    # The model's entry of the manifest, as `manifest.Manifest.model` returns it.
    model: Mapping[str, Any]
    # The whole manifest, a `manifest.Manifest`; an adapter needs its roots.
    manifest: Any
    request_set: RequestSet
    repository_root: Path


class Adapter(abc.ABC):
    """One project running one model."""

    # The project's name in records and on the command line.
    project: str

    @abc.abstractmethod
    def load(self) -> float:
        """Start the project's process where it has one, load the model and
        return the loading time in seconds. May be called again after `unload`."""

    @abc.abstractmethod
    def info(self) -> ProjectInfo:
        """Version, settings and model files. Called while the model is loaded."""

    @abc.abstractmethod
    def process_id(self) -> int:
        """The process whose GPU time and memory are read: the adapter's own
        child, or for a server the process that runs the model. Called while
        the model is loaded."""

    @abc.abstractmethod
    def run(self, requests: Sequence[Request]) -> RunResult:
        """Issue the requests one after another, never concurrently, each with
        all its texts, and return the measured time with one outcome per request."""

    def single_text_times(self, requests: Sequence[Request]) -> Sequence[float]:
        """Encoder kinds: per request, the seconds for its first text, or its
        first pair, as a single call."""
        raise NotImplementedError(f"{type(self).__name__} does not serve encoder requests")

    def first_piece_times(self, requests: Sequence[Request]) -> Sequence[float]:
        """Generation: one streamed pass; per request, the seconds from sending
        it to the first non-empty piece of text."""
        raise NotImplementedError(f"{type(self).__name__} does not serve generation requests")

    @abc.abstractmethod
    def unload(self) -> int | None:
        """Unload the model and end the adapter's own process. Return that
        process's peak resident size in bytes as `readers.reap_child` reports
        it, or `None` when the process is not a child of the harness."""
