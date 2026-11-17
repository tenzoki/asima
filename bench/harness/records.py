"""Result records: their layout, their check and their file.

One record is one JSON file per model, project and session. The plan's
`## Data Structures` lists what it carries. This module is the only place that
knows the layout: the protocol runner hands its figures to `run_record` or
`not_run_record`, and every reader of a record relies on `problems`.

A record has one of five statuses.

    timed                   ten timed runs with median and spread
    dry                     loaded and warmed up, no timed run
    cannot_meet_token_rule  missed the token rule twice in the session
    cannot_run              the project cannot run the model, with the reason
    does_not_take_part      the project does not take part for the model, with the reason

The first three are run records and carry the same fields, among them
`configuration`, the name of the configuration the project ran in (`default`
for a project with a single one); a field a status has no figure for is
`null` or empty. The two others name no configuration: nothing ran. A record
file is machine output: it is written once, never overwritten, and committed
as written.

The machine a record was measured on
------------------------------------

Every record the harness writes from plan step 30 on (plan
`261116-2028-plan-asirl-m2-floor-m3-machine-and-apple9-variants-v1.md`) names
its machine by `machine.id` (`bench/harness/machine.py`): result, not-run,
closeness, selection and memory records and the asirl-only sessions alike.
`machine_of` is the one reader of it. A record without an id was written on
the M2 Max with 64 GB, because no harness record was written on any other
machine before step 30: that is the legacy rule, `LEGACY_MACHINE_ID`. Where
such a record carries `machine.chip`, the chip has to read "Apple M2 Max",
and a record naming another chip without an id is a defect the record
checks report; no record is rewritten to add the id. Every reader that
joins records joins on the machine as well, and `lead_test` refuses two
records of different machines (spec, measurement protocol step 11: figures
from different machines are reported apart and never joined in a lead
test).

Check record files from the command line:

    python3 -m bench.harness.records --check <file or directory> ...
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

from bench.harness import stats
from bench.harness.requests import KIND_GENERATE, RequestSet

SCHEMA = 1

# The number of timed runs a project needs for a figure (spec, protocol step 6).
TIMED_RUNS = 10

STATUS_TIMED = "timed"
STATUS_DRY = "dry"
STATUS_CANNOT_MEET_TOKEN_RULE = "cannot_meet_token_rule"
STATUS_CANNOT_RUN = "cannot_run"
STATUS_DOES_NOT_TAKE_PART = "does_not_take_part"

RUN_STATUSES = (STATUS_TIMED, STATUS_DRY, STATUS_CANNOT_MEET_TOKEN_RULE)
NOT_RUN_STATUSES = (STATUS_CANNOT_RUN, STATUS_DOES_NOT_TAKE_PART)

MODE_ALL_LOADED = "all_loaded"
MODE_LOAD_PER_ROUND = "load_per_round"
MODES = (MODE_ALL_LOADED, MODE_LOAD_PER_ROUND)

# Where the peak resident size of a record comes from.
RESIDENT_FROM_WAIT4 = "ru_maxrss from wait4 at the end of the process"
RESIDENT_FROM_SAMPLES = "largest ri_resident_size read between runs"


# The project names a record may carry for a project that has since been
# renamed, mapped onto the name the project has now. The runtime was called
# asima until the rename to asirl (layer plan step 3); the records written
# before it name `asima` and are machine output, never edited, so they keep
# pairing with the new ones only through this table (spec `## The name`).
PROJECT_ALIASES = {"asima": "asirl"}


def project_name(name: str) -> str:
    """The name a project has now, for a name a record carries. Every reader
    that joins records on a project name compares the names this returns, so
    that a record written under an old name pairs with one written under the
    new."""
    return PROJECT_ALIASES.get(name, name)


def project_spellings(project: str) -> tuple[str, ...]:
    """Every name a record of `project` may carry in its file name: the name
    the project has now first, then its old names. A reader that finds records
    by file name globs each of these."""
    current = project_name(project)
    return (current, *sorted(old for old in PROJECT_ALIASES if project_name(old) == current))


class RecordError(ValueError):
    """A record does not have the layout this module defines."""


# --- The machine -------------------------------------------------------------

# The legacy rule (module header): a record without a machine id is the M2
# Max's, and where it names a chip the chip is this one.
LEGACY_MACHINE_ID = "apple-m2-max-64gb"
LEGACY_MACHINE_CHIP = "Apple M2 Max"

# `machine.machine_id`'s shape: lower-case words joined by hyphens, then the
# memory in GiB.
_MACHINE_ID = re.compile(r"[^\sA-Z]+-[0-9]+gb")


def machine_problems(block: Any, where: str = "machine") -> list[str]:
    """Name what is wrong with a record's machine block: an id that is not
    one, or a block without an id (a record written before step 30) whose
    chip is not the M2 Max's. A missing block is a legacy record's and
    passes; the layouts that require a block say so themselves."""
    if block is None:
        return []
    if not isinstance(block, dict):
        return [f"{where} is not an object"]
    if "id" in block:
        identifier = block["id"]
        if not isinstance(identifier, str) or not _MACHINE_ID.fullmatch(identifier):
            return [f"{where}.id is {identifier!r}, not a machine id of the form <cpu brand>-<GiB>gb"]
        return []
    chip = block.get("chip")
    if chip is not None and chip != LEGACY_MACHINE_CHIP:
        return [
            f"{where} names no id and the chip {chip!r}; a record without a machine id was written on the "
            f"{LEGACY_MACHINE_CHIP} ({LEGACY_MACHINE_ID}), so its chip has to read {LEGACY_MACHINE_CHIP!r}"
        ]
    return []


def machine_of(record: Mapping[str, Any]) -> str:
    """The id of the machine a record was measured on: its `machine.id`, or
    by the legacy rule `LEGACY_MACHINE_ID` for a record written before step
    30. Raises `RecordError` where the machine block breaks the rule."""
    found = machine_problems(record.get("machine"))
    if found:
        raise RecordError("; ".join(found))
    block = record.get("machine")
    if isinstance(block, dict) and "id" in block:
        return block["id"]
    return LEGACY_MACHINE_ID


def lead_test(candidate: Mapping[str, Any], competitor: Mapping[str, Any]) -> stats.LeadTest:
    """Protocol step 7 over two records with their `run_seconds`, refused
    where the two were measured on different machines (step 11). Each record
    is named in the refusal by its project, configuration and machine."""
    machines = (machine_of(candidate), machine_of(competitor))
    if machines[0] != machines[1]:
        raise RecordError(
            f"no lead test joins two machines: {_named(candidate)} was measured on {machines[0]}, "
            f"{_named(competitor)} on {machines[1]}"
        )
    for record in (candidate, competitor):
        seconds = record.get("run_seconds")
        if not isinstance(seconds, list) or not seconds or not all(_is_seconds(value) for value in seconds):
            raise RecordError(f"{_named(record)} carries no run_seconds for a lead test")
    return stats.lead_test(stats.summarise(candidate["run_seconds"]), stats.summarise(competitor["run_seconds"]))


def _named(record: Mapping[str, Any]) -> str:
    session = record.get("session")
    session_id = session.get("id") if isinstance(session, Mapping) else None
    return f"{record.get('project')} {record.get('configuration')} of session {session_id}"


def request_set_field(request_set: RequestSet) -> dict:
    return {
        "path": request_set.source,
        "sha256": request_set.sha256,
        "kind": request_set.kind,
        "requests": len(request_set.requests),
    }


def not_run_record(
    *,
    status: str,
    model: str,
    project: str,
    session_id: str,
    date: str,
    dry: bool,
    request_set: RequestSet,
    reason: str,
    machine: Mapping[str, Any] | None = None,
) -> dict:
    """A record for a project that ran nothing for this model. `machine` is
    the identity block of the machine the session ran on; the harness always
    passes it, and a record without one is read by the legacy rule."""
    record = {
        "schema": SCHEMA,
        "status": status,
        "dry": dry,
        "model": model,
        "project": project,
        "date": date,
        "session": {"id": session_id},
        "request_set": request_set_field(request_set),
        "reason": reason,
    }
    if machine is not None:
        record["machine"] = dict(machine)
    return record


def run_record(
    *,
    status: str,
    model: str,
    project: str,
    configuration: str,
    date: str,
    request_set: RequestSet,
    session: Mapping[str, Any],
    machine: Mapping[str, Any],
    project_version: str,
    settings: Mapping[str, Any],
    model_files: Sequence[Mapping[str, str]],
    project_details: Mapping[str, Any],
    loading_seconds: float,
    warmup: Mapping[str, Any],
    runs: Sequence[Mapping[str, Any]],
    single_text_seconds: Sequence[float] | None,
    first_piece_seconds: Sequence[float] | None,
    gpu: Mapping[str, Any],
    memory: Mapping[str, Any],
    token_rule_misses: int,
) -> dict:
    """A record for a project that was loaded and warmed up. `runs` holds
    every run of the timed rounds, counted or not; median and spread are taken
    here from the counted ones, and only for the status `timed`."""
    run_seconds = [run["seconds"] for run in runs if run["counted"]]
    timed = status == STATUS_TIMED
    applies = request_set.kind == KIND_GENERATE
    return {
        "schema": SCHEMA,
        "status": status,
        "dry": status == STATUS_DRY,
        "model": model,
        "project": project,
        "configuration": configuration,
        "date": date,
        "session": dict(session),
        "request_set": request_set_field(request_set),
        "machine": dict(machine),
        "project_version": project_version,
        "settings": dict(settings),
        "model_files": [dict(model_file) for model_file in model_files],
        "project_details": dict(project_details),
        "loading_seconds": loading_seconds,
        "warmup": dict(warmup),
        "runs": [dict(run) for run in runs],
        "run_seconds": run_seconds,
        "median_seconds": stats.median(run_seconds) if timed else None,
        "spread_seconds": stats.spread(run_seconds) if timed else None,
        "single_text_seconds": _per_request_times(single_text_seconds),
        "first_piece_seconds": _per_request_times(first_piece_seconds),
        "gpu": dict(gpu),
        "memory": dict(memory),
        "token_rule": {
            "applies": applies,
            # `None` where the rule does not apply or no timed run was taken.
            "met": _token_rule_met(status) if applies else None,
            "misses": token_rule_misses,
        },
    }


def _token_rule_met(status: str) -> bool | None:
    if status == STATUS_TIMED:
        return True
    if status == STATUS_CANNOT_MEET_TOKEN_RULE:
        return False
    return None


def _per_request_times(seconds: Sequence[float] | None) -> dict | None:
    if seconds is None:
        return None
    return {"median": stats.median(seconds), "per_request": list(seconds)}


# --- Check -------------------------------------------------------------------


def problems(record: Any) -> list[str]:
    """Name everything in which `record` departs from the layout. An empty
    list is a valid record."""
    if not isinstance(record, dict):
        return ["the record is not a JSON object"]
    found: list[str] = []
    check = _Check(record, found)

    check.equal("schema", SCHEMA)
    status = record.get("status")
    if status not in RUN_STATUSES + NOT_RUN_STATUSES:
        found.append(f"status is {status!r}, not one of {', '.join(RUN_STATUSES + NOT_RUN_STATUSES)}")
        return found
    check.typed("dry", bool)
    check.text("model")
    check.text("project")
    check.text("date")
    session = check.mapping("session")
    request_set = check.mapping("request_set")
    if session is not None:
        _Check(session, found, "session.").text("id")
    if request_set is not None:
        inner = _Check(request_set, found, "request_set.")
        inner.text("path")
        inner.sha256("sha256")
        inner.text("kind")
        inner.count("requests", minimum=1)

    # A run record requires the block (below); a not-run record carries it
    # from step 30 on and is read by the legacy rule without it.
    if isinstance(record.get("machine"), dict) or status in NOT_RUN_STATUSES:
        found.extend(machine_problems(record.get("machine")))
    if status in NOT_RUN_STATUSES:
        check.text("reason")
        return found
    if session is None or request_set is None:
        return found

    if record.get("dry") != (status == STATUS_DRY):
        found.append('"dry" is true exactly when the status is dry')
    check.text("configuration")
    inner = _Check(session, found, "session.")
    if session.get("mode") not in MODES:
        found.append(f"session.mode is {session.get('mode')!r}, not one of {', '.join(MODES)}")
    inner.count("memory_limit_bytes", minimum=1)
    inner.count("warmup_memory_bytes")
    inner.count("warmup_memory_sum_bytes")
    projects = session.get("projects")
    if not isinstance(projects, list) or record.get("project") not in projects:
        found.append("session.projects does not list the record's project")

    check.mapping("machine")
    check.text("project_version")
    check.mapping("settings")
    check.mapping("project_details")
    model_files = record.get("model_files")
    if not isinstance(model_files, list) or not model_files:
        found.append("model_files is not a non-empty list")
    else:
        for index, model_file in enumerate(model_files):
            if not isinstance(model_file, dict):
                found.append(f"model_files[{index}] is not an object")
                continue
            inner = _Check(model_file, found, f"model_files[{index}].")
            inner.text("path")
            inner.sha256("sha256")
    check.seconds("loading_seconds")

    generation = request_set.get("kind") == KIND_GENERATE
    requests = request_set.get("requests")
    warmup = check.mapping("warmup")
    if warmup is not None:
        _check_run(warmup, "warmup", generation, requests, found)

    runs = record.get("runs")
    if not isinstance(runs, list):
        found.append("runs is not a list")
        return found
    for index, run in enumerate(runs):
        if not isinstance(run, dict):
            found.append(f"runs[{index}] is not an object")
            return found
        inner = _Check(run, found, f"runs[{index}].")
        inner.count("round", minimum=1)
        inner.count("position", minimum=1)
        inner.typed("repeat", bool)
        inner.typed("counted", bool)
        _check_run(run, f"runs[{index}]", generation, requests, found)
        if generation and run.get("counted") != run.get("token_rule_met"):
            found.append(f"runs[{index}]: a run counts exactly when it met the token rule")
    counted = [run.get("seconds") for run in runs if run.get("counted")]
    if record.get("run_seconds") != counted:
        found.append("run_seconds is not the list of the counted runs' seconds")

    token_rule = check.mapping("token_rule")
    misses = sum(1 for run in runs if run.get("token_rule_met") is False)
    if token_rule is not None:
        if token_rule.get("applies") != generation:
            found.append("token_rule.applies is true exactly for a generation request set")
        if token_rule.get("misses") != misses:
            found.append("token_rule.misses is not the number of runs that missed the rule")
        expected = _token_rule_met(status) if generation else None
        if token_rule.get("met") != expected:
            found.append(f"token_rule.met must be {expected!r} for this status and kind")

    if status == STATUS_TIMED:
        if len(counted) != TIMED_RUNS:
            found.append(f"a timed record needs {TIMED_RUNS} counted runs, this one has {len(counted)}")
        elif all(_is_seconds(value) for value in counted):
            if not _close(record.get("median_seconds"), stats.median(counted)):
                found.append("median_seconds is not the median of run_seconds")
            if not _close(record.get("spread_seconds"), stats.spread(counted)):
                found.append("spread_seconds is not slowest minus fastest of run_seconds")
    else:
        if record.get("median_seconds") is not None or record.get("spread_seconds") is not None:
            found.append("median_seconds and spread_seconds are null unless the status is timed")
    if status == STATUS_DRY and runs:
        found.append("a dry record has no runs")
    if status == STATUS_CANNOT_MEET_TOKEN_RULE and (not generation or misses < 2):
        found.append("cannot_meet_token_rule needs a generation set and two runs that missed the rule")

    for key in ("single_text_seconds", "first_piece_seconds"):
        times = record.get(key, _MISSING)
        if times is _MISSING:
            found.append(f"{key} is missing")
        elif times is not None:
            if (
                not isinstance(times, dict)
                or not isinstance(times.get("per_request"), list)
                or not times["per_request"]
                or not all(_is_seconds(value) for value in times["per_request"])
                or not _close(times.get("median"), stats.median(times["per_request"]))
            ):
                found.append(f"{key} is not null and not a median with its per_request seconds")
    if status == STATUS_TIMED:
        wanted = "first_piece_seconds" if generation else "single_text_seconds"
        if record.get(wanted) is None:
            found.append(f"a timed record of this kind carries {wanted}")

    gpu = check.mapping("gpu")
    if gpu is not None:
        inner = _Check(gpu, found, "gpu.")
        measured = status != STATUS_DRY
        inner.count("process_time_ns", nullable=not measured)
        inner.seconds("wall_seconds", nullable=not measured)
        inner.number("ratio", nullable=True)
        inner.number("system_utilisation_mean_percent", nullable=True)
        inner.number("system_utilisation_max_percent", nullable=True)
        inner.count("system_samples")
    memory = check.mapping("memory")
    if memory is not None:
        inner = _Check(memory, found, "memory.")
        inner.count("peak_footprint_bytes")
        inner.count("peak_resident_bytes")
        if memory.get("peak_resident_source") not in (RESIDENT_FROM_WAIT4, RESIDENT_FROM_SAMPLES):
            found.append("memory.peak_resident_source names neither of the two sources")
    return found


def _check_run(run: Mapping, where: str, generation: bool, requests: Any, found: list[str]) -> None:
    """Check what the warm-up run and a timed run share."""
    inner = _Check(run, found, f"{where}.")
    inner.seconds("seconds")
    met = run.get("token_rule_met", _MISSING)
    outcomes = run.get("requests")
    if not isinstance(outcomes, list):
        found.append(f"{where}.requests is not a list")
        return
    if not generation:
        if met is not None:
            found.append(f"{where}.token_rule_met is null for an encoder request set")
        if outcomes:
            found.append(f"{where}.requests is empty for an encoder request set")
        return
    if not isinstance(met, bool):
        found.append(f"{where}.token_rule_met is not true or false")
    if len(outcomes) != requests:
        found.append(f"{where}.requests does not hold one entry per request")
    for index, outcome in enumerate(outcomes):
        if not isinstance(outcome, dict):
            found.append(f"{where}.requests[{index}] is not an object")
            continue
        inner = _Check(outcome, found, f"{where}.requests[{index}].")
        inner.text("id")
        inner.count("max_tokens", minimum=1)
        inner.count("prompt_tokens")
        inner.count("reference_prompt_tokens", nullable=True)
        inner.integer("prompt_token_difference", nullable=True)
        inner.count("generated_tokens")
        inner.text("stop_cause")
        inner.typed("token_rule_met", bool)
        inner.mapping("details")
    if isinstance(met, bool) and met != all(
        isinstance(outcome, dict) and outcome.get("token_rule_met") is True for outcome in outcomes
    ):
        found.append(f"{where}.token_rule_met is true exactly when every request met the rule")


_MISSING = object()


class _Check:
    """Type checks on the keys of one mapping; each failure is appended to `found`."""

    def __init__(self, mapping: Mapping, found: list[str], prefix: str = "") -> None:
        self._mapping = mapping
        self._found = found
        self._prefix = prefix

    def _get(self, key: str, nullable: bool = False) -> Any:
        value = self._mapping.get(key, _MISSING)
        if value is _MISSING:
            self._found.append(f"{self._prefix}{key} is missing")
            return _MISSING
        if value is None:
            if not nullable:
                self._found.append(f"{self._prefix}{key} is null")
            return _MISSING
        return value

    def _fail(self, key: str, what: str) -> None:
        self._found.append(f"{self._prefix}{key} is not {what}")

    def equal(self, key: str, expected: Any) -> None:
        value = self._get(key)
        if value is not _MISSING and value != expected:
            self._fail(key, repr(expected))

    def typed(self, key: str, kind: type) -> None:
        value = self._get(key)
        if value is not _MISSING and type(value) is not kind:
            self._fail(key, f"of type {kind.__name__}")

    def text(self, key: str) -> None:
        value = self._get(key)
        if value is not _MISSING and (not isinstance(value, str) or not value):
            self._fail(key, "a non-empty string")

    def sha256(self, key: str) -> None:
        value = self._get(key)
        if value is not _MISSING and not is_sha256(value):
            self._fail(key, "a SHA-256 in 64 lower-case hexadecimal digits")

    def mapping(self, key: str) -> Mapping | None:
        value = self._get(key)
        if value is _MISSING:
            return None
        if not isinstance(value, dict):
            self._fail(key, "an object")
            return None
        return value

    def integer(self, key: str, nullable: bool = False) -> None:
        value = self._get(key, nullable)
        if value is not _MISSING and type(value) is not int:
            self._fail(key, "an integer")

    def count(self, key: str, minimum: int = 0, nullable: bool = False) -> None:
        value = self._get(key, nullable)
        if value is not _MISSING and (type(value) is not int or value < minimum):
            self._fail(key, f"an integer of at least {minimum}")

    def number(self, key: str, nullable: bool = False) -> None:
        value = self._get(key, nullable)
        if value is not _MISSING and not _is_number(value):
            self._fail(key, "a finite number")

    def seconds(self, key: str, nullable: bool = False) -> None:
        value = self._get(key, nullable)
        if value is not _MISSING and not _is_seconds(value):
            self._fail(key, "a finite number of seconds, zero or more")


def is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _is_number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _is_seconds(value: Any) -> bool:
    return _is_number(value) and value >= 0


def _close(value: Any, expected: float) -> bool:
    return _is_number(value) and math.isclose(value, expected, rel_tol=1e-12, abs_tol=1e-12)


def check(record: Any) -> None:
    found = problems(record)
    if found:
        raise RecordError("; ".join(found))


# --- File --------------------------------------------------------------------


def write(record: Mapping[str, Any], directory: str | Path) -> Path:
    """Check the record and write it as `<session id>-<project>.json` into
    `directory`. An existing file is never overwritten: a record is written
    once, and a new session has a new identifier."""
    check(record)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{record['session']['id']}-{record['project']}.json"
    text = json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    with open(path, "x", encoding="utf-8", newline="\n") as file:
        file.write(text)
    return path


def read(path: str | Path) -> dict:
    """Read one record file and check it."""
    try:
        record = json.loads(Path(path).read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise RecordError(f"{path}: not a JSON file: {error}") from error
    found = problems(record)
    if found:
        raise RecordError(f"{path}: " + "; ".join(found))
    return record


def main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -m bench.harness.records",
        description="Check result records against the layout the harness writes.",
    )
    parser.add_argument(
        "--check",
        nargs="+",
        required=True,
        metavar="PATH",
        help="record files, or directories whose *.json files are checked recursively",
    )
    options = parser.parse_args(arguments)

    files: list[Path] = []
    for name in options.check:
        path = Path(name)
        if path.is_dir():
            files.extend(sorted(path.rglob("*.json")))
        else:
            files.append(path)
    if not files:
        print("no record file found", file=sys.stderr)
        return 1
    failed = 0
    for path in files:
        try:
            record = read(path)
        except (RecordError, OSError) as error:
            failed += 1
            print(f"FAILED  {error}", file=sys.stderr)
        else:
            print(f"ok      {path}  {record['status']}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
