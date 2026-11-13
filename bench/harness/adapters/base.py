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

Configurations. A configuration is a named setting of one project for one
model (plan, `### Configurations, closeness and screening`). A project with
several of them exposes, beside `create`,

    def candidates(context: AdapterContext) -> Sequence[Candidate]

the names in a fixed order, for a ladder the smallest weights first; it may
raise `CannotRun`. `create` then receives the chosen name in
`context.configuration` and raises `NeedsConfiguration` when it receives none.
A project with a single configuration has no `candidates`, receives `None`
and runs in the configuration `default`. `make configurations` measures the
closeness of every candidate and selects what the protocol runner times.

The limit a text is held to. A run names in `context.token_limit` the limit
it measures under, or names none: the closeness run names the limit the
reference record's producer answered under, so that a text the reference
answered in full is answered in full by every candidate (issue
`261113-1251-*`, reading (1), ruled 2026-11-13); a timed run, the protocol
session and the screening alike, names none, and the adapter holds a text to
ax-k2-1's `token_cap` where the manifest has one, else to the model's
`token_limit`. `token_limit(context)` applies the rule for every adapter
that takes the limit from the manifest; the ONNX Runtime adapter does not
read it, because the project is taken as ax-k2-1 runs it whatever the run.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from bench.harness.raw import Result
from bench.harness.requests import Request, RequestSet

# The name of a project's single configuration.
DEFAULT_CONFIGURATION = "default"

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


class NeedsConfiguration(Exception):
    """A project with candidates received no configuration name. The runner
    stops before any load and names `make configurations`."""


class AdapterContractError(RuntimeError):
    """An adapter returned something the interface does not allow."""


class AdapterError(RuntimeError):
    """An adapter cannot be set up: a file, a library or a program it needs is
    missing or differs from what the manifest records. Not a property of the
    model, so neither `CannotRun` nor `DoesNotTakePart`."""


@dataclass(frozen=True)
class Candidate:
    """One configuration a project offers for a model. A candidate that stands
    in for another project (llama.cpp or MLX running the file Ollama runs) has
    its closeness recorded under that project's name and is never timed."""

    name: str
    stands_in_for: str | None = None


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
    # The name `create` builds the adapter for. A project without candidates
    # receives `None`.
    configuration: str | None = None
    # The limit this run holds a text or pair to, where the run names one
    # (module header, "The limit a text is held to"). `None` in a timed run.
    token_limit: int | None = None


def capped_token_limit(model: Mapping[str, Any]) -> int:
    """What a timed run holds a text or pair to: ax-k2-1's cap where the
    manifest has one, else the model's limit."""
    return int(model.get("token_cap", model["token_limit"]))


def token_limit(context: AdapterContext) -> int:
    """The limit a text or pair is held to in the run `context` stands for:
    the one the run names, else `capped_token_limit` of its model."""
    if context.token_limit is not None:
        return int(context.token_limit)
    return capped_token_limit(context.model)


class Adapter(abc.ABC):
    """One project running one model."""

    # The project's name in records and on the command line.
    project: str
    # The configuration the adapter runs in. The runner writes it into the
    # result record and refuses an adapter that names another configuration
    # than the one asked for.
    configuration: str = DEFAULT_CONFIGURATION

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

    def fresh_start(self) -> None:
        """Called by the runner before every timed run and before the passes
        that do not decide, outside every timed window, while the model is
        loaded. A project that carries state from one run into the next which
        would change the next run's work (Ollama's prompt cache, which held the
        frozen prompts across the rounds until the user's ruling of 2026-11-12,
        issue 261112-0706) drops it here; `process_id` may name another
        process afterwards, and the runner closes its GPU reading on the old
        process before the call and opens one on the new process after it.
        The default keeps everything as it is."""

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

    def results(self, requests: Sequence[Request]) -> Sequence[Result]:
        """Encoder kinds: the result of every text or pair of the requests, in
        the order `raw.positions` gives, in the types of `bench/harness/raw.py`.
        The closeness measurement reads them; `request` and `index` name the
        position, `state` says whether the text was answered."""
        raise NotImplementedError(f"{type(self).__name__} returns no results")

    def most_likely_tokens(self, sequences: Sequence[Sequence[int]]) -> Sequence[Sequence[int]]:
        """Generation: for each sequence of prompt ids followed by continuation
        ids, the most likely next token after each of its positions, one per
        id of the sequence, from one prompt pass; the entry at position `i` is
        the token the model puts after `sequence[:i + 1]`. The closeness
        module reads off the entries that stand for the continuation."""
        raise NotImplementedError(f"{type(self).__name__} returns no scores")

    @abc.abstractmethod
    def unload(self) -> int | None:
        """Unload the model and end the adapter's own process. Return that
        process's peak resident size in bytes as `readers.reap_child` reports
        it, or `None` when the process is not a child of the harness."""
