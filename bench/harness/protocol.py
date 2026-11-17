"""The protocol runner: one session of one model over the participating projects.

    python3 -m bench.harness.protocol --out bench/results/baseline --project ort --dry

The procedure is the spec's `## Measurement protocol`, completed by the report
`261109-1831-request-sets-and-comparison-protocol.md`, part (d), "The session",
and part (c) for the token rule.

A session
---------

1. The machine is checked: mains power, load average, idle GPU. A session
   with timed runs does not start on a machine that fails a check. A dry
   session records the state and goes on, because it times nothing.
2. Warm-up. Each project is loaded and runs the whole request set once,
   untimed. The system-wide GPU use is sampled during this run only. After it
   the project's memory is read.
3. The session mode follows from the warm-up. Every project stays loaded
   (`all_loaded`) while the sum of the projects' warm-up memory figures is at
   most 48 GiB. Above that the session is `load_per_round`: each round loads a
   project, sends the first request once untimed, takes the timed run and
   unloads the project. A project's figure is the larger of its peak footprint
   and its resident size after the warm-up run. The report names no figure.
   The footprint is the memory the system cannot give back without swapping,
   and the larger of the two never understates it.
4. Ten rounds. A round runs every project once, and the starting project
   rotates from round to round. Requests are issued one after another. Every
   timed run begins with the adapter's `fresh_start`, outside the timed
   window: a project that would carry state from one run into the next drops
   it there (Ollama's prompt cache, by the user's ruling of 2026-11-12, issue
   261112-0706); for every other project the call does nothing.
5. After the ten rounds, the passes that do not decide: for the encoder kinds
   the first text of each request as a single call, for generation one streamed
   pass with the time to the first non-empty piece, each after a `fresh_start`
   as well. The loading time is that of the project's first load.

A dry session ends after step 2 and writes one record per project, marked dry.

A screening (`bench/harness/configurations.py`) is a session of one candidate
with three rounds in place of ten and without step 5; it writes no record.

The projects are loaded one after another during the warm-up, and the mode is
decided on the running sum. The moment the sum passes the limit, everything is
unloaded and each further project is warmed up alone. The running sum can only
grow, so this decision equals the rule on the full sum, and the machine never
holds more than the limit plus one project.

Token rule
----------

For a generation request set, a request meets the rule when the project
generated exactly `max_tokens` tokens and stopped on the limit. A run counts
only if every request met the rule. A run that misses is recorded with
`token_rule_met: false`, left out of the ten timed runs and repeated once. The
second miss of a project in a session, the repeat or any later run, marks it as
unable to meet the rule for the request set: it leaves the rounds and its
record has the status `cannot_meet_token_rule`. A miss in the warm-up run is
recorded and is not counted, because the warm-up is not a timed run.

GPU time and memory
-------------------

A project's GPU time is read after its warm-up run and after its last timed
run, both while its process lives; in `load_per_round` it is read around every
round's timed run and summed. The reading is closed before every `fresh_start`
and opened again after it, because the adapter's process may be another one
afterwards (Ollama's runner), and the sum over the closed intervals is the same
reading when it is not. The record sets it against the wall time of the runs
between the readings. A run that missed the token rule lies between the
readings too, so its time is part of that wall time. Memory is read after
every run of the rounds, never inside one.

What the command reads
----------------------

The model's entry of the manifest, the request file
`<requests>/<dir>/requests.jsonl` and, for a generation set, the facts file
`<requests>/<dir>/facts.json`, from which it takes the reference prompt size of
every request: an object with the key `requests`, a list of objects with `id`
and `tokens`.

How a session learns its configuration
--------------------------------------

For each project the runner looks for the newest selection record of the
model under `--selection` (`bench/results/selection/<dir>/<session>-<project>.json`).
Where one exists, it passes each selected name to `create(context)`; a record
that selects nothing makes the runner write a `cannot_run` record with the
record's reason. Where none exists, it passes no name: a project with a
single configuration runs in `default`, and a project with candidates raises
`NeedsConfiguration`, which stops the run before any load and names
`make configurations`. Where a project has several selected configurations,
the runner runs one session per position: the first session holds every
project in its first selected configuration, the second every project that
has a second one, and so on. Each session has its own identifier, so each
record file has its own name.

The newest selection record is the newest one of the machine the session
runs on: each measurement machine has its own selection records (spec,
measurement protocol step 11; plan
`261116-2028-plan-asirl-m2-floor-m3-machine-and-apple9-variants-v1.md`, step
30), and a record without a machine id is the M2 Max's by the legacy rule of
`records.machine_of`. A machine with no selection record of its own reads
none, so a project with candidates stops the run there, naming `make
configurations`. Every record the runner writes names the machine: a run
record through its machine report, a not-run record through the machine's
identity block.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import math
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence

from bench.harness import machine, manifest, records
from bench.harness.adapters.base import (
    STOP_CAUSES,
    STOP_LIMIT,
    Adapter,
    AdapterContext,
    AdapterContractError,
    AdapterError,
    CannotRun,
    DoesNotTakePart,
    NeedsConfiguration,
    ProjectInfo,
    RunResult,
)
from bench.harness.readers import ProcessMemory, ReaderError, SystemReaders
from bench.harness.records import MODE_ALL_LOADED, MODE_LOAD_PER_ROUND, TIMED_RUNS
from bench.harness.requests import (
    KIND_GENERATE,
    Request,
    RequestFileError,
    RequestSet,
    read_request_file,
)

# The sum of the warm-up memory figures up to which every project stays loaded.
MEMORY_LIMIT_BYTES = 48 * 2**30

# The comparison projects, in the order of their first round.
COMPARISON_PROJECTS = ("ort", "ollama", "llamacpp", "mlx")

# Where the selection records lie, relative to the repository root.
SELECTION_ROOT = "bench/results/selection"

_ADAPTER_SUFFIX = {manifest.PART_ENCODERS: "enc", manifest.PART_GENERATION: "gen"}
_PROJECT_NAME = re.compile(r"[a-z][a-z0-9_]*")


class ProtocolError(RuntimeError):
    """A session cannot be run as asked."""


class MachineNotReady(ProtocolError):
    """The machine fails a check before a session with timed runs."""


class Sampler(Protocol):
    def stop(self) -> Sequence[float]: ...


class Readers(Protocol):
    """The readings the runner takes. `readers.SystemReaders` reads the
    machine; a test hands in a stand-in."""

    def gpu_time_ns(self, pid: int) -> int: ...

    def memory(self, pid: int) -> ProcessMemory: ...

    def start_system_gpu_sampler(self) -> Sampler: ...


@dataclass(frozen=True)
class SessionResult:
    session_id: str
    mode: str
    # One run record per project, in the order the projects were given.
    records: tuple[dict, ...]


def rotation(projects: Sequence[Any], round_index: int) -> list[Any]:
    """The order of one round: the starting project moves on by one per round."""
    start = round_index % len(projects)
    return list(projects[start:]) + list(projects[:start])


def session_id(started: datetime) -> str:
    return started.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def iso_date(started: datetime) -> str:
    return started.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass
class _Project:
    """What the session knows about one project while it runs."""

    adapter: Adapter
    loaded: bool = False
    info: ProjectInfo | None = None
    loading_seconds: float | None = None
    warmup: dict | None = None
    warmup_memory_bytes: int = 0
    system_samples: tuple[float, ...] = ()
    runs: list[dict] = field(default_factory=list)
    misses: int = 0
    unable: bool = False
    # The GPU reading that opens the interval now running, and the sums over
    # the closed intervals.
    gpu_mark_ns: int | None = None
    gpu_time_ns: int = 0
    gpu_wall_seconds: float = 0.0
    peak_footprint_bytes: int = 0
    largest_resident_sample_bytes: int = 0
    wait4_peak_resident_bytes: int | None = None
    single_text_seconds: list[float] | None = None
    first_piece_seconds: list[float] | None = None

    @property
    def name(self) -> str:
        return self.adapter.project


class Session:
    """One session. `run` returns the records and writes nothing."""

    def __init__(
        self,
        *,
        model: str,
        request_set: RequestSet,
        adapters: Sequence[Adapter],
        dry: bool = False,
        started: datetime | None = None,
        reference_prompt_tokens: Mapping[str, int] | None = None,
        readers: Readers | None = None,
        machine_check: Callable[[], machine.MachineReport] = machine.check,
        memory_limit_bytes: int = MEMORY_LIMIT_BYTES,
        rounds: int = TIMED_RUNS,
        passes_that_do_not_decide: bool = True,
    ) -> None:
        if not adapters:
            raise ProtocolError("a session needs at least one project")
        if rounds < 1:
            raise ProtocolError(f"a session needs at least one round, not {rounds}")
        names = [adapter.project for adapter in adapters]
        if len(set(names)) != len(names):
            raise ProtocolError(f"a project is named twice: {', '.join(names)}")
        if reference_prompt_tokens is not None:
            missing = [r.id for r in request_set.requests if r.id not in reference_prompt_tokens]
            if missing:
                raise ProtocolError(f"no reference prompt size for the request(s) {', '.join(missing)}")
        self._model = model
        self._request_set = request_set
        self._requests: tuple[Request, ...] = request_set.requests
        self._generation = request_set.kind == KIND_GENERATE
        self._projects = [_Project(adapter) for adapter in adapters]
        self._dry = dry
        self._started = started or datetime.now(timezone.utc)
        self._reference = reference_prompt_tokens
        self._readers: Readers = readers or SystemReaders()
        self._machine_check = machine_check
        self._memory_limit = memory_limit_bytes
        self._rounds_count = rounds
        self._with_passes = passes_that_do_not_decide
        self._mode = MODE_ALL_LOADED
        self._memory_sum = 0

    def run(self) -> SessionResult:
        report = self._machine_check()
        if not self._dry and report.checked and report.failures:
            raise MachineNotReady("the machine is not ready: " + "; ".join(report.failures))
        try:
            self._warm_up_all()
            if not self._dry:
                self._rounds()
                if self._with_passes:
                    self._passes_that_do_not_decide()
        finally:
            self._unload_all()
        return SessionResult(
            session_id=session_id(self._started),
            mode=self._mode,
            records=tuple(self._record(project, report) for project in self._projects),
        )

    # --- Loading ---------------------------------------------------------------

    def _load(self, project: _Project) -> None:
        seconds = _seconds(project.adapter.load(), f"{project.name}: loading time")
        project.loaded = True
        if project.loading_seconds is None:
            project.loading_seconds = seconds
        if project.info is None:
            project.info = checked_info(project.name, project.adapter.info())

    def _unload(self, project: _Project) -> None:
        # Marked first: an unload that fails must not be tried again in `finally`.
        project.loaded = False
        # A GPU reading does not carry over to the next process.
        project.gpu_mark_ns = None
        peak = project.adapter.unload()
        if peak is not None:
            project.wait4_peak_resident_bytes = max(project.wait4_peak_resident_bytes or 0, peak)

    def _unload_all(self) -> None:
        for project in self._projects:
            if project.loaded:
                self._unload(project)

    # --- Warm-up and the session mode ---------------------------------------

    def _warm_up_all(self) -> None:
        for project in self._projects:
            self._load(project)
            self._warm_up(project)
            self._memory_sum += project.warmup_memory_bytes
            if self._mode == MODE_ALL_LOADED and self._memory_sum > self._memory_limit:
                self._mode = MODE_LOAD_PER_ROUND
                self._unload_all()
            elif self._mode == MODE_LOAD_PER_ROUND:
                self._unload(project)

    def _warm_up(self, project: _Project) -> None:
        sampler = self._readers.start_system_gpu_sampler()
        try:
            result = project.adapter.run(self._requests)
        finally:
            project.system_samples = tuple(sampler.stop())
        met, outcomes = self._evaluate(project, result, self._requests)
        project.warmup = {"seconds": result.seconds, "token_rule_met": met, "requests": outcomes}
        memory = self._read_memory(project)
        project.warmup_memory_bytes = max(memory.peak_footprint_bytes, memory.resident_bytes)
        project.gpu_mark_ns = self._readers.gpu_time_ns(project.adapter.process_id())

    # --- The timed rounds ------------------------------------------------------

    def _rounds(self) -> None:
        for round_index in range(self._rounds_count):
            order = rotation(self._projects, round_index)
            for position, project in enumerate(order, start=1):
                if project.unable:
                    continue
                per_round = self._mode == MODE_LOAD_PER_ROUND
                if per_round:
                    self._load(project)
                    self._first_request_untimed(project)
                self._timed_run(project, round_index + 1, position)
                last = round_index == self._rounds_count - 1
                if per_round or last or project.unable:
                    self._close_gpu_interval(project)
                if per_round or project.unable:
                    self._unload(project)

    def _first_request_untimed(self, project: _Project) -> None:
        first = self._requests[:1]
        self._evaluate(project, project.adapter.run(first), first)

    def _timed_run(self, project: _Project, round_number: int, position: int) -> None:
        if self._run_once(project, round_number, position, repeat=False):
            return
        project.misses += 1
        if project.misses >= 2:
            project.unable = True
            return
        # The single repeat of a session.
        if not self._run_once(project, round_number, position, repeat=True):
            project.misses += 1
            project.unable = True

    def _run_once(self, project: _Project, round_number: int, position: int, repeat: bool) -> bool:
        """Take one run of the whole set and record it. Returns whether it counts."""
        # The GPU reading of the process the fresh start may replace is taken
        # while that process lives; the one that opens the run's interval
        # after it, so that the interval never spans two processes.
        if project.gpu_mark_ns is not None:
            self._close_gpu_interval(project)
        self._fresh_start(project)
        project.gpu_mark_ns = self._readers.gpu_time_ns(project.adapter.process_id())
        result = project.adapter.run(self._requests)
        met, outcomes = self._evaluate(project, result, self._requests)
        counted = met is not False
        project.runs.append(
            {
                "round": round_number,
                "position": position,
                "repeat": repeat,
                "seconds": result.seconds,
                "counted": counted,
                "token_rule_met": met,
                "requests": outcomes,
            }
        )
        project.gpu_wall_seconds += result.seconds
        self._read_memory(project)
        return counted

    def _fresh_start(self, project: _Project) -> None:
        """`Adapter.fresh_start`, outside every timed window. The project is
        marked unloaded while it runs: a start that fails half-way (Ollama's
        runner unloaded and not loaded again) leaves nothing for `finally` to
        unload a second time."""
        project.loaded = False
        project.adapter.fresh_start()
        project.loaded = True

    def _close_gpu_interval(self, project: _Project) -> None:
        reading = self._readers.gpu_time_ns(project.adapter.process_id())
        if project.gpu_mark_ns is None:
            raise ProtocolError(f"{project.name}: no GPU reading opens the interval")
        project.gpu_time_ns += reading - project.gpu_mark_ns
        project.gpu_mark_ns = None

    def _read_memory(self, project: _Project) -> ProcessMemory:
        memory = self._readers.memory(project.adapter.process_id())
        project.peak_footprint_bytes = max(project.peak_footprint_bytes, memory.peak_footprint_bytes)
        project.largest_resident_sample_bytes = max(
            project.largest_resident_sample_bytes, memory.resident_bytes
        )
        return memory

    # --- After the rounds --------------------------------------------------------

    def _passes_that_do_not_decide(self) -> None:
        for project in self._projects:
            if project.unable:
                continue
            per_round = self._mode == MODE_LOAD_PER_ROUND
            if per_round:
                self._load(project)
                self._first_request_untimed(project)
            self._fresh_start(project)
            if self._generation:
                times = project.adapter.first_piece_times(self._requests)
                project.first_piece_seconds = self._per_request(project, times, "first piece")
            else:
                times = project.adapter.single_text_times(self._requests)
                project.single_text_seconds = self._per_request(project, times, "single text")
            if per_round:
                self._unload(project)

    def _per_request(self, project: _Project, times: Sequence[float], what: str) -> list[float]:
        if len(times) != len(self._requests):
            raise AdapterContractError(
                f"{project.name}: {len(times)} {what} times for {len(self._requests)} requests"
            )
        return [_seconds(value, f"{project.name}: {what} time") for value in times]

    # --- What an adapter returned ---------------------------------------------

    def _evaluate(
        self, project: _Project, result: RunResult, requests: Sequence[Request]
    ) -> tuple[bool | None, list[dict]]:
        """Check a run against the interface and apply the token rule. Returns
        the run's `token_rule_met`, `None` for an encoder set, and the outcomes
        as the record carries them, empty for an encoder set."""
        _seconds(result.seconds, f"{project.name}: run time")
        given = [outcome.request_id for outcome in result.outcomes]
        if given != [request.id for request in requests]:
            raise AdapterContractError(
                f"{project.name}: the run does not report one outcome per request in order"
            )
        if not self._generation:
            return None, []
        outcomes = []
        for request, outcome in zip(requests, result.outcomes):
            for name in ("prompt_tokens", "generated_tokens"):
                value = getattr(outcome, name)
                if type(value) is not int or value < 0:
                    raise AdapterContractError(
                        f"{project.name}: request {request.id} reports no {name}"
                    )
            if outcome.stop_cause not in STOP_CAUSES:
                raise AdapterContractError(
                    f"{project.name}: request {request.id} reports the stop cause "
                    f"{outcome.stop_cause!r}, not one of {', '.join(STOP_CAUSES)}"
                )
            reference = None if self._reference is None else self._reference[request.id]
            outcomes.append(
                {
                    "id": request.id,
                    "max_tokens": request.max_tokens,
                    "prompt_tokens": outcome.prompt_tokens,
                    "reference_prompt_tokens": reference,
                    "prompt_token_difference": (
                        None if reference is None else outcome.prompt_tokens - reference
                    ),
                    "generated_tokens": outcome.generated_tokens,
                    "stop_cause": outcome.stop_cause,
                    "token_rule_met": (
                        outcome.generated_tokens == request.max_tokens
                        and outcome.stop_cause == STOP_LIMIT
                    ),
                    "details": dict(outcome.details),
                }
            )
        return all(outcome["token_rule_met"] for outcome in outcomes), outcomes

    # --- The record --------------------------------------------------------------

    def _record(self, project: _Project, report: machine.MachineReport) -> dict:
        if self._dry:
            status = records.STATUS_DRY
        elif project.unable:
            status = records.STATUS_CANNOT_MEET_TOKEN_RULE
        else:
            status = records.STATUS_TIMED
        assert project.info is not None and project.warmup is not None
        assert project.loading_seconds is not None

        samples = project.system_samples
        measured = not self._dry
        gpu = {
            "process_time_ns": project.gpu_time_ns if measured else None,
            "wall_seconds": project.gpu_wall_seconds if measured else None,
            "ratio": (
                project.gpu_time_ns / 1e9 / project.gpu_wall_seconds
                if measured and project.gpu_wall_seconds > 0
                else None
            ),
            "system_utilisation_mean_percent": sum(samples) / len(samples) if samples else None,
            "system_utilisation_max_percent": max(samples) if samples else None,
            "system_samples": len(samples),
        }
        if project.wait4_peak_resident_bytes is not None:
            resident = project.wait4_peak_resident_bytes
            source = records.RESIDENT_FROM_WAIT4
        else:
            resident = project.largest_resident_sample_bytes
            source = records.RESIDENT_FROM_SAMPLES
        return records.run_record(
            status=status,
            model=self._model,
            project=project.name,
            configuration=project.adapter.configuration,
            date=iso_date(self._started),
            request_set=self._request_set,
            session={
                "id": session_id(self._started),
                "mode": self._mode,
                "projects": [other.name for other in self._projects],
                "memory_limit_bytes": self._memory_limit,
                "warmup_memory_bytes": project.warmup_memory_bytes,
                "warmup_memory_sum_bytes": self._memory_sum,
            },
            machine=report.as_record(),
            project_version=project.info.version,
            settings=project.info.settings,
            model_files=[
                {"path": model_file.path, "sha256": model_file.sha256}
                for model_file in project.info.model_files
            ],
            project_details=project.info.details,
            loading_seconds=project.loading_seconds,
            warmup=project.warmup,
            runs=project.runs,
            single_text_seconds=project.single_text_seconds,
            first_piece_seconds=project.first_piece_seconds,
            gpu=gpu,
            memory={
                "peak_footprint_bytes": project.peak_footprint_bytes,
                "peak_resident_bytes": resident,
                "peak_resident_source": source,
            },
            token_rule_misses=project.misses,
        )


def checked_info(project: str, info: ProjectInfo) -> ProjectInfo:
    """Refuse at the first load what the record check would refuse at the end
    of the session, when the runs are already spent."""
    if not isinstance(info.version, str) or not info.version:
        raise AdapterContractError(f"{project}: info() names no version")
    if not info.model_files or not all(
        isinstance(model_file.path, str) and model_file.path and records.is_sha256(model_file.sha256)
        for model_file in info.model_files
    ):
        raise AdapterContractError(
            f"{project}: info() must name at least one model file, each with path and SHA-256"
        )
    try:
        json.dumps([dict(info.settings), dict(info.details)], allow_nan=False)
    except (TypeError, ValueError) as error:
        raise AdapterContractError(f"{project}: settings or details are not JSON data: {error}") from error
    return info


def _seconds(value: Any, what: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise AdapterContractError(f"{what} is {value!r}, not a number of seconds")
    return value


# --- Command line ----------------------------------------------------------------

AdapterFactory = Callable[[AdapterContext], Adapter]


def find_adapter_module(project: str, part: str) -> Any:
    """Find a project's adapter module, by the naming rule `adapters/base.py`
    states. The module exposes `create` and may expose `candidates`."""
    if not _PROJECT_NAME.fullmatch(project):
        raise ProtocolError(f"{project!r} is not a project name")
    for name in (f"{project}_{_ADAPTER_SUFFIX[part]}", project):
        module_name = f"bench.harness.adapters.{name}"
        if importlib.util.find_spec(module_name) is None:
            continue
        module = importlib.import_module(module_name)
        if getattr(module, "create", None) is None:
            raise ProtocolError(f"{module_name} has no function create")
        return module
    raise ProtocolError(f"no adapter module for the project {project} and the part {part}")


def find_adapter_factory(project: str, part: str) -> AdapterFactory:
    """The `create` function of a project's adapter module."""
    return find_adapter_module(project, part).create


def read_reference_prompt_tokens(path: Path, request_set: RequestSet) -> dict[str, int]:
    """Take the reference prompt size of every request from a facts file."""
    try:
        facts = json.loads(path.read_text(encoding="utf-8"))
    except OSError as error:
        raise ProtocolError(f"{path}: {error.strerror}") from error
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise ProtocolError(f"{path}: not a JSON file: {error}") from error
    entries = facts.get("requests") if isinstance(facts, dict) else None
    if not isinstance(entries, list):
        raise ProtocolError(f'{path}: no list under the key "requests"')
    tokens = {
        entry["id"]: entry["tokens"]
        for entry in entries
        if isinstance(entry, dict) and isinstance(entry.get("id"), str) and type(entry.get("tokens")) is int
    }
    missing = [request.id for request in request_set.requests if request.id not in tokens]
    if missing:
        raise ProtocolError(f'{path}: no integer "tokens" for the request(s) {", ".join(missing)}')
    return tokens


def read_request_set(requests_root: Path, model: Mapping[str, Any]) -> tuple[RequestSet, dict[str, int] | None]:
    """Read a model's request set and, for a generation set, the reference
    prompt sizes of its facts file."""
    request_path = requests_root / model["dir"] / "requests.jsonl"
    try:
        request_set = read_request_file(request_path)
    except OSError as error:
        raise ProtocolError(f"{request_path}: {error.strerror}") from error
    if request_set.kind != model["kind"]:
        raise ProtocolError(
            f"{request_path} holds requests of kind {request_set.kind}; "
            f"the manifest gives {model['name']} the kind {model['kind']}"
        )
    reference = None
    if request_set.kind == KIND_GENERATE:
        reference = read_reference_prompt_tokens(request_path.with_name("facts.json"), request_set)
    return request_set, reference


@dataclass(frozen=True)
class Selected:
    """What the newest selection record of a model and project says: the
    configuration names to time, in order, or the reason none is selected.
    `names` is `(None,)` for a project without a record."""

    names: tuple[str | None, ...]
    reason: str | None = None


def read_selected(selection_root: Path, model_dir: str, project: str, machine_id: str | None = None) -> Selected:
    """The selected configurations of a project for a model, from its newest
    selection record of the machine `machine_id` (of any machine where it is
    None); `(None,)` where no such record exists. A record written under an
    old name of the project counts as the project's
    (`records.PROJECT_ALIASES`); the file names begin with the session id, so
    sorting them by name orders them by session whatever the spelling."""
    directory = selection_root / model_dir
    files = (
        sorted(path for spelling in records.project_spellings(project) for path in directory.glob(f"*-{spelling}.json"))
        if directory.is_dir()
        else []
    )
    if not files:
        return Selected(names=(None,))
    # `configurations` imports this module for the screening session, so the
    # selection reader is imported here and not at the top.
    from bench.harness import configurations

    for path in reversed(files):
        record = configurations.read(path)
        if machine_id is None or records.machine_of(record) == machine_id:
            break
    else:
        return Selected(names=(None,))
    if not record["selected"]:
        return Selected(names=(), reason=record["reason"])
    return Selected(names=tuple(record["selected"]))


def run_model(
    *,
    model: Mapping[str, Any],
    models: manifest.Manifest,
    projects: Sequence[str],
    requests_root: Path,
    selection_root: Path | None,
    out: Path,
    dry: bool,
    now: Callable[[], datetime],
    find_factory: Callable[[str, str], AdapterFactory],
    readers: Readers | None,
    machine_check: Callable[[], machine.MachineReport],
    identify: Callable[[], machine.Identity],
) -> list[Path]:
    """Run one model's sessions over the named projects, one per selected
    position, and write their records. `selection_root` None means no
    selection record is read and every project receives no name. `identify`
    names the machine the records are written on (module header)."""
    request_set, reference = read_request_set(requests_root, model)
    part = manifest.part_of(model)
    started = _next_start(now(), None)
    identity = identify().as_record()

    selected = {
        project: (
            Selected(names=(None,))
            if selection_root is None
            else read_selected(selection_root, model["dir"], project, identity["id"])
        )
        for project in projects
    }
    not_run: list[dict] = []

    def record_not_run(project: str, status: str, reason: str) -> None:
        not_run.append(
            records.not_run_record(
                status=status,
                model=model["name"],
                project=project,
                session_id=session_id(started),
                date=iso_date(started),
                dry=dry,
                request_set=request_set,
                reason=reason,
                machine=identity,
            )
        )

    for project, choice in selected.items():
        if not choice.names:
            record_not_run(project, records.STATUS_CANNOT_RUN, choice.reason or "no configuration selected")

    positions = max((len(choice.names) for choice in selected.values()), default=0)
    sessions: list[tuple[datetime, list[Adapter]]] = []
    for position in range(positions):
        adapters: list[Adapter] = []
        for project, choice in selected.items():
            if position >= len(choice.names):
                continue
            name = choice.names[position]
            context = AdapterContext(
                model=model,
                manifest=models,
                request_set=request_set,
                repository_root=Path.cwd(),
                configuration=name,
            )
            try:
                adapter = find_factory(project, part)(context)
            except (DoesNotTakePart, CannotRun) as reason:
                if position > 0:
                    # The first position passed, so the project's part in the
                    # comparison is settled; a later refusal is a defect.
                    raise ProtocolError(
                        f"{project} refuses the configuration {name} after running another: {reason}"
                    ) from reason
                status = (
                    records.STATUS_DOES_NOT_TAKE_PART
                    if isinstance(reason, DoesNotTakePart)
                    else records.STATUS_CANNOT_RUN
                )
                record_not_run(project, status, str(reason))
                continue
            except NeedsConfiguration as reason:
                raise ProtocolError(
                    f"{project} has candidates for {model['name']} and no selection record names one; "
                    f"run make configurations PROJECT={project} MODEL={model['dir']} first ({reason})"
                ) from reason
            if adapter.project != project:
                raise AdapterContractError(f"the adapter for {project} names itself {adapter.project}")
            if name is not None and adapter.configuration != name:
                raise AdapterContractError(
                    f"the adapter for {project} runs in the configuration {adapter.configuration}, "
                    f"not in the selected {name}"
                )
            adapters.append(adapter)
        if adapters:
            sessions.append((started, adapters))
            started = _next_start(now(), started)

    run: list[dict] = []
    for session_started, adapters in sessions:
        run.extend(
            Session(
                model=model["name"],
                request_set=request_set,
                adapters=adapters,
                dry=dry,
                started=session_started,
                reference_prompt_tokens=reference,
                readers=readers,
                machine_check=machine_check,
            )
            .run()
            .records
        )
    # Written only now, so that a session that fails leaves no record behind.
    return [records.write(record, out / model["dir"]) for record in [*not_run, *run]]


def _next_start(now: datetime, previous: datetime | None) -> datetime:
    """A start time whose session identifier differs from the previous one:
    two sessions of one model within the same second would otherwise name
    the same record file."""
    if previous is not None and session_id(now) <= session_id(previous):
        return previous + timedelta(seconds=1)
    return now


def main(
    arguments: Sequence[str] | None = None,
    *,
    find_factory: Callable[[str, str], AdapterFactory] = find_adapter_factory,
    readers: Readers | None = None,
    machine_check: Callable[[], machine.MachineReport] | None = None,
    now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    identify: Callable[[], machine.Identity] | None = None,
) -> int:
    """The keyword parameters exist for the tests, which hand in a fake
    adapter, stand-in readers, a fixed clock and a stand-in machine; a
    stand-in machine check stands in for the machine's identity as well."""
    identify = machine.identity_reader(identify, machine_check)
    parser = argparse.ArgumentParser(
        prog="python3 -m bench.harness.protocol",
        description="Run the measurement protocol: one session per model over the named projects.",
    )
    parser.add_argument("--manifest", default="bench/models.toml", help="the model manifest")
    parser.add_argument("--requests", default="bench/requests", help="the directory of the request sets")
    parser.add_argument("--out", required=True, help="the directory the records go to, one subdirectory per model")
    parser.add_argument(
        "--project",
        action="append",
        help=f"a project to run; may be given several times; default: {', '.join(COMPARISON_PROJECTS)}",
    )
    chosen = parser.add_mutually_exclusive_group()
    chosen.add_argument("--model", help="one model, by its name or its directory name")
    chosen.add_argument("--part", choices=manifest.PARTS, help="every model of one part")
    parser.add_argument("--dry", action="store_true", help="load and warm up only; write records marked dry")
    parser.add_argument(
        "--selection",
        default=SELECTION_ROOT,
        help="the directory of the selection records, one subdirectory per model",
    )
    parser.add_argument(
        "--skip-machine-checks",
        action="store_true",
        help="record the machine state without checking it; the record says so",
    )
    options = parser.parse_args(arguments)

    if machine_check is None:
        machine_check = machine.read_unchecked if options.skip_machine_checks else machine.check
    projects = options.project or list(COMPARISON_PROJECTS)
    try:
        models = manifest.load(options.manifest)
        if options.model:
            chosen_models = [models.model(options.model)]
        else:
            chosen_models = [
                model
                for model in models.models
                if options.part in (None, manifest.part_of(model))
            ]
        for model in chosen_models:
            written = run_model(
                model=model,
                models=models,
                projects=projects,
                requests_root=Path(options.requests),
                selection_root=Path(options.selection),
                out=Path(options.out),
                dry=options.dry,
                now=now,
                find_factory=find_factory,
                readers=readers,
                machine_check=machine_check,
                identify=identify,
            )
            for path in written:
                print(f"{path}  {records.read(path)['status']}")
    except OSError as error:
        print(f"error: {error.filename}: {error.strerror}", file=sys.stderr)
        return 1
    except (
        ProtocolError,
        AdapterContractError,
        AdapterError,
        RequestFileError,
        manifest.ManifestError,
        records.RecordError,
        machine.MachineError,
        ReaderError,
    ) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
