"""The command behind `make configurations`: measure the closeness of every
candidate of a project for a model, discard, screen, and write the selection
record the protocol runner reads.

    python3 -m bench.harness.configurations --project llamacpp --model bge-m3
    python3 -m bench.harness.configurations --project ort --part encoders
    python3 -m bench.harness.configurations --check bench/results/selection

The design is the plan's `### Configurations, closeness and screening`.

What the command does per model and project
-------------------------------------------

1. The candidates: the names the adapter module's `candidates(context)`
   gives, or the single configuration `default` where the module has none.
   `--candidate` restricts the run to named candidates. A project whose
   `candidates` raises `CannotRun` gets a selection record that selects
   nothing, with the reason; one that raises `DoesNotTakePart` gets no record.
2. Closeness of every candidate: the adapter is built for the candidate's
   name, loaded, and runs the check set: an encoder kind through `results`,
   whose results are stored in `raw.py`'s format under `--raw`
   (`build/closeness-raw/`, which git ignores) and measured against the
   reference record `closeness.json`; generated text through
   `most_likely_tokens`, fed the prompt and continuation ids of the reference
   record `generation.json` (step 11, read by `closeness.read_generation_reference`),
   whose tokens are stored under `--raw` as `closeness.write_generation_tokens`
   lays them out and measured by `closeness.generation_measurement`. One
   closeness record per candidate goes to `--closeness`. A candidate whose
   results cannot be read, because the project cannot run it or its adapter
   returns none, gets a record with the status `not_measurable` and the reason.
   A candidate that stands in for another project gets its record under that
   project's name. The run names in `AdapterContext.token_limit` the limit
   it measures under, the reference record's `producer.token_limit`, so
   that a text the reference answered in full is answered in full by every
   candidate and not shortened to ax-k2-1's cap, which the reference never
   applied (issue `261113-1251-*`, reading (1), ruled 2026-11-13); the
   record's `settings` then carry that limit. The screening of point 4 and
   the protocol runner name none and hold a text to the cap, as before.
3. The choice, the same for every kind, since every kind has a verdict (the
   generated text's since plan step 54, against the model's bar in
   `closeness_generation`): a candidate drops out when the project cannot
   run it, when its verdict is `fail` or when its closeness could not be
   measured. The remaining candidates are screened, and the one with the
   lowest median is selected; a single remaining one is selected without a
   screening. A candidate that stands in for another project is listed and
   never selected. Selection records of generated text written before plan
   step 54 select every candidate the project could run; they are read as
   they stand.
4. The screening: a session of `protocol.Session` with one candidate, three
   rounds in place of ten and without the passes that do not decide, on the
   frozen request set. It writes no result record: the warm-up time, the three
   run times, their median and whether every run met the token rule go into
   the selection record. A candidate that cannot meet the token rule in the
   screening drops out.
5. The selection record, one per model and project with candidates, written to
   `--selection` as `<model directory>/<session id>-<project>.json`. A project
   without candidates gets none: the runner then passes no name, and the
   project runs in `default`.

The selection record
--------------------

    {
      "schema": 1, "model", "project", "kind", "project_version", "date",
      "session": {"id"}, "request_set": {"path", "sha256"},
      "machine": the report of the first screening, or the identity block
                 of the machine where nothing was screened (null in a record
                 written before plan step 30),
      "candidates": [
        {"name", "stands_in_for", "settings", "model_files",
         "closeness": {"path", "sha256", "status", "verdict"} or null,
         "dropped": bool, "reason": str or null,
         "screening": {"warmup_seconds", "run_seconds", "median_seconds",
                       "token_rule_met"} or null,
         "selected": bool}
      ],
      "selected": [names in order], "reason": str or null
    }

The newest record of a model and project is the one that holds, on each
machine: every closeness and selection record names the machine it was
written on (`machine.id`, plan
`261116-2028-plan-asirl-m2-floor-m3-machine-and-apple9-variants-v1.md`, step
30), because each measurement machine has its own (spec, measurement
protocol step 11), and a record without the id is the M2 Max's by the legacy
rule of `records.machine_of`.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence, Union

from bench.harness import closeness, closeness_generation, machine, manifest, protocol, raw, records, stats
from bench.harness.adapters.base import (
    DEFAULT_CONFIGURATION,
    Adapter,
    AdapterContext,
    AdapterContractError,
    AdapterError,
    Candidate,
    CannotRun,
    DoesNotTakePart,
    NeedsConfiguration,
    ProjectInfo,
)
from bench.harness.readers import ReaderError
from bench.harness.requests import (
    ENCODER_KINDS,
    KIND_GENERATE,
    RequestFileError,
    RequestSet,
    read_request_file,
)

SCHEMA = 1

SCREENING_ROUNDS = 3

# The projects whose configuration is taken as ax-k2-1 runs it whatever the
# figure: their closeness records carry the flag.
PROJECTS_TAKEN_AS_AX_K2_1_RUNS_THEM = ("ort", "ollama")

CLOSENESS_ROOT = "bench/results/closeness"
RAW_ROOT = "build/closeness-raw"
CHECKSETS_ROOT = "bench/checksets"
REFERENCE_ROOT = "bench/reference"

# The check-set directory and the reference file per kind. The directory is
# public: `baseline_check` joins a closeness record's check set on the model
# through it.
CHECKSET_DIRECTORY = {**{kind: "closeness" for kind in ENCODER_KINDS}, KIND_GENERATE: "generation"}
_REFERENCE_FILE = {**{kind: "closeness.json" for kind in ENCODER_KINDS}, KIND_GENERATE: "generation.json"}

# The reference of one model: the raw results of an encoder kind, or the
# check prompts of generated text.
Reference = Union[raw.RawResults, tuple[closeness.GenerationReference, ...]]

_PROJECT_NAME = re.compile(r"[a-z][a-z0-9_]*")


class SelectionRecordError(records.RecordError):
    """A selection record does not have the layout this module defines."""


class ConfigurationsError(RuntimeError):
    """The command cannot do what it was asked."""


@dataclass
class _Measured:
    """One candidate as the selection record lists it."""

    candidate: Candidate
    closeness_path: Path | None = None
    closeness_record: dict | None = None
    info: ProjectInfo | None = None
    cannot_run: str | None = None
    dropped: bool = False
    reason: str | None = None
    screening: dict | None = None
    selected: bool = False

    @property
    def verdict(self) -> str | None:
        return None if self.closeness_record is None else self.closeness_record["verdict"]

    @property
    def status(self) -> str | None:
        return None if self.closeness_record is None else self.closeness_record["status"]

    def as_record(self) -> dict:
        return {
            "name": self.candidate.name,
            "stands_in_for": self.candidate.stands_in_for,
            "settings": None if self.info is None else dict(self.info.settings),
            "model_files": (
                None
                if self.info is None
                else [{"path": file.path, "sha256": file.sha256} for file in self.info.model_files]
            ),
            "closeness": (
                None
                if self.closeness_path is None or self.closeness_record is None
                else {
                    "path": str(self.closeness_path),
                    "sha256": closeness.sha256_of(self.closeness_path),
                    "status": self.status,
                    "verdict": self.verdict,
                }
            ),
            "dropped": self.dropped,
            "reason": self.reason,
            "screening": self.screening,
            "selected": self.selected,
        }


@dataclass(frozen=True)
class Paths:
    """Where the command reads and writes."""

    requests: Path
    checksets: Path
    reference: Path
    raw: Path
    closeness: Path
    selection: Path


@dataclass
class Run:
    """One run of the command for one model and project."""

    model: Mapping[str, Any]
    models: manifest.Manifest
    project: str
    module: Any
    paths: Paths
    started: datetime
    readers: protocol.Readers | None
    machine_check: Callable[[], machine.MachineReport]
    restrict_to: Sequence[str] = ()
    # The machine every record of the run names; read once, without a check.
    identify: Callable[[], machine.Identity] = machine.identify
    written: list[Path] = field(default_factory=list)
    _request_set: tuple[RequestSet, dict[str, int] | None] | None = None
    _identity: machine.Identity | None = None

    @property
    def kind(self) -> str:
        return self.model["kind"]

    @property
    def session_id(self) -> str:
        return protocol.session_id(self.started)

    def identity(self) -> dict:
        """The identity block of the machine the run writes its records on."""
        if self._identity is None:
            self._identity = self.identify()
        return self._identity.as_record()

    def request_set(self) -> tuple[RequestSet, dict[str, int] | None]:
        """The frozen request set of the model, read once, with the reference
        prompt sizes of a generation set."""
        if self._request_set is None:
            self._request_set = protocol.read_request_set(self.paths.requests, self.model)
        return self._request_set

    def context(self, configuration: str | None, token_limit: int | None = None) -> AdapterContext:
        return AdapterContext(
            model=self.model,
            manifest=self.models,
            request_set=self.request_set()[0],
            repository_root=Path.cwd(),
            configuration=configuration,
            token_limit=token_limit,
        )

    # --- Candidates ------------------------------------------------------------

    def candidates(self) -> list[Candidate] | None:
        """The candidates to measure, or None for a project without any. Raises
        `CannotRun` and `DoesNotTakePart` as the module does."""
        candidates = getattr(self.module, "candidates", None)
        if candidates is None:
            if self.restrict_to and list(self.restrict_to) != [DEFAULT_CONFIGURATION]:
                raise ConfigurationsError(
                    f"{self.project} has no candidates for {self.model['name']}; "
                    f"its single configuration is {DEFAULT_CONFIGURATION}"
                )
            return None
        found = list(candidates(self.context(None)))
        names = [candidate.name for candidate in found]
        if not found or len(set(names)) != len(names):
            raise AdapterContractError(f"{self.project}: candidates() must name distinct candidates")
        for name in names:
            if not closeness.CONFIGURATION_NAME.fullmatch(name):
                raise AdapterContractError(f"{self.project}: {name!r} is not a configuration name")
        unknown = [name for name in self.restrict_to if name not in names]
        if unknown:
            raise ConfigurationsError(
                f"{self.project} offers no candidate named {', '.join(unknown)} for {self.model['name']}; "
                f"the candidates are {', '.join(names)}"
            )
        if self.restrict_to:
            found = [candidate for candidate in found if candidate.name in self.restrict_to]
        return found

    # --- Closeness ------------------------------------------------------------

    def check_set(self) -> RequestSet:
        path = self.paths.checksets / CHECKSET_DIRECTORY[self.kind] / f"{self.model['dir']}.jsonl"
        try:
            return read_request_file(path)
        except OSError as error:
            raise ConfigurationsError(f"{path}: {error.strerror}") from error

    def reference_path(self) -> Path:
        return self.paths.reference / self.model["dir"] / _REFERENCE_FILE[self.kind]

    def reference(self) -> Reference:
        """The reference record of the model: the raw results of an encoder
        kind, or the check prompts of generated text."""
        path = self.reference_path()
        try:
            if self.kind == KIND_GENERATE:
                return closeness.read_generation_reference(path)
            return raw.read(path)
        except OSError as error:
            raise ConfigurationsError(f"{path}: {error.strerror}") from error

    def closeness_limit(self, reference: Reference) -> int | None:
        """The limit the closeness run holds a text or pair to: the one the
        reference record's producer answered under (module header, point 2).
        Generated text has no limit to name."""
        if isinstance(reference, tuple):
            return None
        limit = reference.producer.get("token_limit")
        if type(limit) is not int or limit <= 0:
            raise ConfigurationsError(
                f"{self.reference_path()}: producer.token_limit is not a positive integer, "
                f"so the closeness run cannot name the limit it measures under"
            )
        return limit

    def measure(
        self, candidate: Candidate, check_set: RequestSet, reference: Reference, single: bool = False
    ) -> _Measured:
        """Measure one candidate's closeness and write its record. `single`
        marks the one configuration of a project without candidates, whose
        `create` receives no name."""
        measured = _Measured(candidate)
        speaks_for = candidate.stands_in_for or self.project
        flag = speaks_for in PROJECTS_TAKEN_AS_AX_K2_1_RUNS_THEM
        common = dict(
            model=self.model["name"],
            project=speaks_for,
            configuration=candidate.name if candidate.stands_in_for is None else DEFAULT_CONFIGURATION,
            measured_through_project=self.project,
            measured_through_candidate=candidate.name,
            kind=self.kind,
            session_id=self.session_id,
            date=protocol.iso_date(self.started),
            check_set={"path": check_set.source, "sha256": check_set.sha256},
            verdict_does_not_decide_participation=flag,
            machine=self.identity(),
        )

        def not_measurable(reason: str) -> _Measured:
            measured.closeness_record = closeness.closeness_record(**common, reason=reason)
            measured.closeness_path = self._write_closeness(measured.closeness_record)
            return measured

        # Built before the reference's results are looked at: whether the
        # project can run the candidate decides the choice for every kind,
        # with or without a reference to measure against. The reference's
        # limit is named to the adapter here, where it reads its settings.
        try:
            adapter = self.module.create(
                self.context(None if single else candidate.name, token_limit=self.closeness_limit(reference))
            )
        except CannotRun as reason:
            measured.cannot_run = str(reason)
            return not_measurable(f"the project cannot run the candidate: {reason}")
        except NeedsConfiguration as reason:
            raise AdapterContractError(
                f"{self.project} raised NeedsConfiguration although it was given {candidate.name}: {reason}"
            ) from reason
        if adapter.project != self.project:
            raise AdapterContractError(f"the adapter for {self.project} names itself {adapter.project}")
        if adapter.configuration != candidate.name:
            raise AdapterContractError(
                f"the adapter for {self.project} runs in the configuration {adapter.configuration}, "
                f"not in the candidate {candidate.name}"
            )
        if isinstance(reference, tuple):
            return self._measure_generation(measured, adapter, candidate, check_set, reference, common, not_measurable)

        results: list[raw.Result] | None = None
        no_results = "no reason given"
        adapter.load()
        try:
            measured.info = protocol.checked_info(self.project, adapter.info())
            try:
                results = list(adapter.results(check_set.requests))
            except NotImplementedError as reason:
                no_results = str(reason)
        finally:
            adapter.unload()
        if results is None:
            return not_measurable(f"the adapter returns no results: {no_results}")

        stored = raw.RawResults(
            kind=self.kind,
            model=self.model["name"],
            check_set_path=check_set.source,
            check_set_sha256=check_set.sha256,
            producer={
                "project": self.project,
                "configuration": candidate.name,
                "project_version": measured.info.version,
                "settings": dict(measured.info.settings),
            },
            results=tuple(results),
        )
        found = raw.check_against(stored, check_set)
        if found:
            raise AdapterContractError(f"{self.project}: the results do not fit the check set: " + "; ".join(found))
        raw_directory = self.paths.raw / self.model["dir"]
        raw_directory.mkdir(parents=True, exist_ok=True)
        raw_path = raw_directory / f"{self.session_id}-{self.project}-{candidate.name}.json"
        raw.write(raw_path, stored)

        measurement = closeness.measure(reference, stored, check_set)
        measured.closeness_record = closeness.closeness_record(
            **common,
            project_version=measured.info.version,
            settings=measured.info.settings,
            model_files=[{"path": file.path, "sha256": file.sha256} for file in measured.info.model_files],
            reference=closeness.file_reference(self.reference_path()),
            raw_results=closeness.file_reference(raw_path),
            measurement=measurement,
        )
        measured.closeness_path = self._write_closeness(measured.closeness_record)
        return measured

    def _measure_generation(
        self,
        measured: _Measured,
        adapter: Adapter,
        candidate: Candidate,
        check_set: RequestSet,
        reference: tuple[closeness.GenerationReference, ...],
        common: Mapping[str, Any],
        not_measurable: Callable[[str], _Measured],
    ) -> _Measured:
        """The agreement of generated text: the adapter is fed the prompt and
        continuation ids of every check prompt and returns its most likely
        token at every position."""
        expected = [prompt.prompt_id for prompt in reference]
        given = [request.id for request in check_set.requests]
        if expected != given:
            raise ConfigurationsError(
                f"{self.reference_path()} holds the prompts {', '.join(expected)}; the check set holds {', '.join(given)}"
            )
        tokens: list[list[int]] | None = None
        no_scores = "no reason given"
        adapter.load()
        try:
            measured.info = protocol.checked_info(self.project, adapter.info())
            try:
                tokens = [list(entry) for entry in adapter.most_likely_tokens([list(prompt.sequence) for prompt in reference])]
            except NotImplementedError as reason:
                no_scores = str(reason)
        finally:
            adapter.unload()
        if tokens is None:
            return not_measurable(f"the adapter returns no scores: {no_scores}")
        reference_file = closeness.file_reference(self.reference_path())
        try:
            stored = closeness.generation_tokens_record(
                model=self.model["name"],
                check_set={"path": check_set.source, "sha256": check_set.sha256},
                reference=reference_file,
                producer={
                    "project": self.project,
                    "configuration": candidate.name,
                    "project_version": measured.info.version,
                    "settings": dict(measured.info.settings),
                },
                prompts=reference,
                tokens=tokens,
            )
        except closeness.ClosenessError as error:
            raise AdapterContractError(f"{self.project}: the tokens do not fit the check prompts: {error}") from error
        raw_path = self.paths.raw / self.model["dir"] / f"{self.session_id}-{self.project}-{candidate.name}.json"
        closeness.write_generation_tokens(raw_path, stored)
        measurement = closeness.generation_measurement(reference, tokens, model=self.model["name"])
        measured.closeness_record = closeness.closeness_record(
            **common,
            project_version=measured.info.version,
            settings=measured.info.settings,
            model_files=[{"path": file.path, "sha256": file.sha256} for file in measured.info.model_files],
            reference=reference_file,
            raw_results=closeness.file_reference(raw_path),
            measurement=measurement,
        )
        measured.closeness_path = self._write_closeness(measured.closeness_record)
        return measured

    def _write_closeness(self, record: dict) -> Path:
        path = closeness.write(record, self.paths.closeness / self.model["dir"])
        self.written.append(path)
        return path

    # --- Choice and screening ----------------------------------------------------

    def choose(self, measured: list[_Measured]) -> tuple[list[str], str | None, dict | None]:
        """Drop, screen where needed, and return the selected names, the
        reason when none is, and the machine report of the first screening.
        Every kind has a verdict (`closeness.KINDS_WITH_VERDICT`)."""
        for entry in measured:
            if entry.candidate.stands_in_for is not None:
                entry.reason = f"stands in for {entry.candidate.stands_in_for} and is never timed"
            elif entry.cannot_run is not None:
                entry.dropped, entry.reason = True, f"the project cannot run it: {entry.cannot_run}"
            elif entry.status == closeness.STATUS_NOT_MEASURABLE:
                entry.dropped, entry.reason = True, f"its closeness could not be measured: {entry.closeness_record['reason']}"
            elif entry.verdict == closeness.VERDICT_FAIL:
                entry.dropped, entry.reason = True, "its closeness verdict is fail"
        remaining = [entry for entry in measured if not entry.dropped and entry.candidate.stands_in_for is None]

        machine_report = None
        if not remaining:
            reasons = "; ".join(f"{entry.candidate.name} ({entry.reason})" for entry in measured)
            return [], f"no candidate remains: {reasons}", None
        if len(remaining) == 1:
            remaining[0].selected = True
            remaining[0].reason = "the single candidate that remains; selected without a screening"
            return [remaining[0].candidate.name], None, None

        medians: list[tuple[float, _Measured]] = []
        for entry in remaining:
            report, entry.screening = self.screen(entry.candidate)
            if machine_report is None:
                machine_report = report
            if entry.screening["median_seconds"] is None:
                entry.dropped, entry.reason = True, "missed the token rule in the screening"
                continue
            medians.append((entry.screening["median_seconds"], entry))
        if not medians:
            return [], "every screened candidate missed the token rule", machine_report
        best = min(medians, key=lambda pair: pair[0])[1]
        best.selected = True
        best.reason = "the lowest screening median"
        return [best.candidate.name], None, machine_report

    def screen(self, candidate: Candidate) -> tuple[dict, dict]:
        """Screen one candidate: three rounds, no passes that do not decide.
        Returns the machine report and the screening figures."""
        request_set, reference = self.request_set()
        adapter = self.module.create(self.context(candidate.name))
        session = protocol.Session(
            model=self.model["name"],
            request_set=request_set,
            adapters=[adapter],
            started=self.started,
            reference_prompt_tokens=reference,
            readers=self.readers,
            machine_check=self.machine_check,
            rounds=SCREENING_ROUNDS,
            passes_that_do_not_decide=False,
        )
        result = session.run()
        record = result.records[0]
        run_seconds = record["run_seconds"]
        met = record["token_rule"]["met"]
        cannot = record["status"] == records.STATUS_CANNOT_MEET_TOKEN_RULE
        figures = {
            "warmup_seconds": record["warmup"]["seconds"],
            "run_seconds": run_seconds,
            "median_seconds": None if cannot or len(run_seconds) < SCREENING_ROUNDS else stats.median(run_seconds),
            "token_rule_met": met,
        }
        return record["machine"], figures

    # --- The whole run ---------------------------------------------------------------

    def run(self) -> list[Path]:
        """Measure, choose and write. Returns every file written."""
        try:
            candidates = self.candidates()
        except DoesNotTakePart as reason:
            print(f"{self.model['name']}: {self.project} does not take part: {reason}")
            return []
        except CannotRun as reason:
            self._write_selection([], [], f"the project cannot run the model: {reason}", None, None)
            return self.written

        if self.kind == KIND_GENERATE:
            # Before the first candidate is loaded: without a bar no record
            # of generated text can be written.
            try:
                closeness_generation.bar_of(self.model["name"])
            except closeness_generation.NoBarError as error:
                raise ConfigurationsError(str(error)) from error
        check_set = self.check_set()
        reference = self.reference()
        single = candidates is None
        if single:
            candidates = [Candidate(DEFAULT_CONFIGURATION)]
        try:
            measured = [self.measure(candidate, check_set, reference, single) for candidate in candidates]
        except DoesNotTakePart as reason:
            # A project without candidates says so in `create`, before any
            # record is written; one with candidates says so in `candidates`.
            if not single:
                raise AdapterContractError(
                    f"{self.project}: create raised DoesNotTakePart for a candidate its candidates() offered: {reason}"
                ) from reason
            print(f"{self.model['name']}: {self.project} does not take part: {reason}")
            return self.written
        if single:
            return self.written
        selected, reason, machine_report = self.choose(measured)
        version = next((entry.info.version for entry in measured if entry.info is not None), None)
        self._write_selection(measured, selected, reason, machine_report, version)
        return self.written

    def _write_selection(
        self,
        measured: list[_Measured],
        selected: list[str],
        reason: str | None,
        machine_report: dict | None,
        version: str | None,
    ) -> None:
        request_set, _ = self.request_set()
        record = {
            "schema": SCHEMA,
            "model": self.model["name"],
            "project": self.project,
            "kind": self.kind,
            "project_version": version,
            "date": protocol.iso_date(self.started),
            "session": {"id": self.session_id},
            "request_set": {"path": request_set.source, "sha256": request_set.sha256},
            "machine": machine_report if machine_report is not None else self.identity(),
            "candidates": [entry.as_record() for entry in measured],
            "selected": selected,
            "reason": reason,
        }
        self.written.append(write(record, self.paths.selection / self.model["dir"]))


# --- The selection record -------------------------------------------------------


def problems(record: Any) -> list[str]:
    """Name everything in which a selection record departs from the layout."""
    if not isinstance(record, dict):
        return ["the record is not a JSON object"]
    found: list[str] = []
    if record.get("schema") != SCHEMA:
        found.append(f"schema is not {SCHEMA}")
    for key in ("model", "project", "date"):
        if not isinstance(record.get(key), str) or not record[key]:
            found.append(f"{key} is not a non-empty string")
    if record.get("kind") not in closeness.KINDS:
        found.append(f"kind is {record.get('kind')!r}")
    if record.get("project_version") is not None and not isinstance(record["project_version"], str):
        found.append("project_version is neither a string nor null")
    session = record.get("session")
    if not isinstance(session, dict) or not isinstance(session.get("id"), str) or not session["id"]:
        found.append("session.id is missing")
    request_set = record.get("request_set")
    if (
        not isinstance(request_set, dict)
        or not isinstance(request_set.get("path"), str)
        or not records.is_sha256(request_set.get("sha256"))
    ):
        found.append("request_set is not an object with path and sha256")
    if record.get("machine") is not None and not isinstance(record["machine"], dict):
        found.append("machine is neither an object nor null")
    else:
        found.extend(records.machine_problems(record.get("machine")))
    candidates = record.get("candidates")
    if not isinstance(candidates, list):
        found.append("candidates is not a list")
        return found
    names = []
    selected_flags = []
    for index, entry in enumerate(candidates):
        where = f"candidates[{index}]"
        if not isinstance(entry, dict):
            found.append(f"{where} is not an object")
            continue
        name = entry.get("name")
        if not isinstance(name, str) or not closeness.CONFIGURATION_NAME.fullmatch(name):
            found.append(f"{where}.name is not a configuration name")
        names.append(name)
        for key in ("dropped", "selected"):
            if type(entry.get(key)) is not bool:
                found.append(f"{where}.{key} is not true or false")
        if entry.get("stands_in_for") is not None and not isinstance(entry["stands_in_for"], str):
            found.append(f"{where}.stands_in_for is neither a string nor null")
        if entry.get("reason") is not None and not isinstance(entry["reason"], str):
            found.append(f"{where}.reason is neither a string nor null")
        close = entry.get("closeness")
        if close is not None and (
            not isinstance(close, dict)
            or not isinstance(close.get("path"), str)
            or not records.is_sha256(close.get("sha256"))
            or close.get("status") not in closeness.STATUSES
            or (close.get("verdict") is not None and close["verdict"] not in closeness.VERDICTS)
        ):
            found.append(f"{where}.closeness is not an object with path, sha256, status and verdict")
        screening = entry.get("screening")
        if screening is not None and (
            not isinstance(screening, dict)
            or not isinstance(screening.get("run_seconds"), list)
            or "median_seconds" not in screening
            or "warmup_seconds" not in screening
            or "token_rule_met" not in screening
        ):
            found.append(f"{where}.screening is not an object with warmup_seconds, run_seconds, median_seconds and token_rule_met")
        if entry.get("selected") and (entry.get("dropped") or entry.get("stands_in_for") is not None):
            found.append(f"{where} is selected although it dropped out or stands in for another project")
        if entry.get("selected"):
            selected_flags.append(name)
    selected = record.get("selected")
    if not isinstance(selected, list) or selected != selected_flags:
        found.append("selected does not list exactly the candidates flagged as selected, in order")
    if isinstance(selected, list) and not selected and not (isinstance(record.get("reason"), str) and record["reason"]):
        found.append("an empty selection carries no reason")
    if isinstance(selected, list) and selected and record.get("reason") is not None:
        found.append("reason is not null although something is selected")
    return found


def check(record: Any) -> None:
    found = problems(record)
    if found:
        raise SelectionRecordError("; ".join(found))


def write(record: Mapping[str, Any], directory: str | Path) -> Path:
    """Check the record and write it as `<session id>-<project>.json`. An
    existing file is never overwritten."""
    check(record)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{record['session']['id']}-{record['project']}.json"
    text = json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    with open(path, "x", encoding="utf-8", newline="\n") as file:
        file.write(text)
    return path


def read(path: str | Path) -> dict:
    """Read one selection record and check it."""
    try:
        record = json.loads(Path(path).read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise SelectionRecordError(f"{path}: not a JSON file: {error}") from error
    found = problems(record)
    if found:
        raise SelectionRecordError(f"{path}: " + "; ".join(found))
    return record


# --- Command line ----------------------------------------------------------------


def main(
    arguments: Sequence[str] | None = None,
    *,
    find_module: Callable[[str, str], Any] = protocol.find_adapter_module,
    readers: protocol.Readers | None = None,
    machine_check: Callable[[], machine.MachineReport] | None = None,
    now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    identify: Callable[[], machine.Identity] | None = None,
) -> int:
    """The keyword parameters exist for the tests, which hand in fake adapter
    modules, stand-in readers, a fixed clock and a stand-in machine; a
    stand-in machine check stands in for the machine's identity as well."""
    identify = machine.identity_reader(identify, machine_check)
    parser = argparse.ArgumentParser(
        prog="python3 -m bench.harness.configurations",
        description="Measure the closeness of a project's candidates, screen them and write the selection.",
    )
    parser.add_argument("--check", nargs="+", metavar="PATH", help="selection records or directories to check")
    parser.add_argument("--project", help="the project whose candidates are measured")
    chosen = parser.add_mutually_exclusive_group()
    chosen.add_argument("--model", help="one model, by its name or its directory name")
    chosen.add_argument("--part", choices=manifest.PARTS, help="every model of one part")
    parser.add_argument("--candidate", action="append", default=[], help="restrict the run to this candidate; may be given several times")
    parser.add_argument("--manifest", default="bench/models.toml", help="the model manifest")
    parser.add_argument("--requests", default="bench/requests", help="the directory of the request sets")
    parser.add_argument("--checksets", default=CHECKSETS_ROOT, help="the directory of the check sets")
    parser.add_argument("--reference", default=REFERENCE_ROOT, help="the directory of the reference records")
    parser.add_argument("--raw", default=RAW_ROOT, help="where a configuration's raw results are stored")
    parser.add_argument("--closeness", default=CLOSENESS_ROOT, help="where the closeness records go")
    parser.add_argument("--selection", default=protocol.SELECTION_ROOT, help="where the selection records go")
    parser.add_argument(
        "--skip-machine-checks",
        action="store_true",
        help="record the machine state before a screening without checking it",
    )
    options = parser.parse_args(arguments)

    if options.check:
        if options.project:
            parser.error("--check takes no --project")
        return _check_files(options.check)
    if not options.project:
        parser.error("--project is required unless --check is given")
    if not _PROJECT_NAME.fullmatch(options.project):
        parser.error(f"{options.project!r} is not a project name")
    if machine_check is None:
        machine_check = machine.read_unchecked if options.skip_machine_checks else machine.check
    paths = Paths(
        requests=Path(options.requests),
        checksets=Path(options.checksets),
        reference=Path(options.reference),
        raw=Path(options.raw),
        closeness=Path(options.closeness),
        selection=Path(options.selection),
    )
    try:
        models = manifest.load(options.manifest)
        if options.model:
            chosen_models = [models.model(options.model)]
        else:
            chosen_models = [
                model for model in models.models if options.part in (None, manifest.part_of(model))
            ]
        for model in chosen_models:
            module = find_module(options.project, manifest.part_of(model))
            written = Run(
                model=model,
                models=models,
                project=options.project,
                module=module,
                paths=paths,
                started=now(),
                readers=readers,
                machine_check=machine_check,
                restrict_to=tuple(options.candidate),
                identify=identify,
            ).run()
            for path in written:
                print(path)
    except OSError as error:
        print(f"error: {error.filename}: {error.strerror}", file=sys.stderr)
        return 1
    except (
        ConfigurationsError,
        protocol.ProtocolError,
        AdapterContractError,
        AdapterError,
        RequestFileError,
        manifest.ManifestError,
        records.RecordError,
        closeness.ClosenessError,
        raw.RawResultsError,
        machine.MachineError,
        ReaderError,
    ) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


def _check_files(names: Sequence[str]) -> int:
    files: list[Path] = []
    for name in names:
        path = Path(name)
        if path.is_dir():
            files.extend(sorted(path.rglob("*.json")))
        else:
            files.append(path)
    if not files:
        print("no selection record found", file=sys.stderr)
        return 1
    failed = 0
    for path in files:
        try:
            record = read(path)
        except (SelectionRecordError, OSError) as error:
            failed += 1
            print(f"FAILED  {error}", file=sys.stderr)
        else:
            chosen = ", ".join(record["selected"]) if record["selected"] else "nothing"
            print(f"ok      {path}  selected {chosen}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
