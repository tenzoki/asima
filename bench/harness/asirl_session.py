"""The asirl-only session: two or more of asirl's configurations of one model
timed against each other under the protocol, and the record it writes.

    python3 -B -m bench.harness.asirl_session --model all-MiniLM-L6-v2 --configurations own-f16,mlx-f16
    python3 -B -m bench.harness.asirl_session --model all-MiniLM-L6-v2 --configurations own-f16,mlx-f16 --measure-closeness
    python3 -B -m bench.harness.asirl_session --check bench/results/asirl-sessions

The design is step 30 of the plan
`261116-2028-plan-asirl-m2-floor-m3-machine-and-apple9-variants-v1.md`. The
session answers the questions that compare asirl with itself: which backend
a chip class routes a model to (spec, measurement protocol step 9), and on
the M3 Max whether an Apple9 kernel variant leads the M2 variant on the
model's total time (step 11). The variant selection and the routing
sessions of steps 34 and 35 run it; the configuration names they time come
from the adapter (`bench/harness/adapters/asirl.py`).

The session
-----------

It is `protocol.Session` over asirl's adapter once per configuration: the
machine check, the warm-up of every configuration, the session mode that
follows from the warm-up (one mode for the whole session, protocol step
10), ten rounds in which the configurations alternate and the starting one
rotates, and the passes that do not decide. The protocol runner needs
distinct project names, so each configuration's adapter takes part under the
name `asirl/<configuration>`; the record names the project `asirl` and each
configuration by its own name.

What has to stand before it
---------------------------

Each configuration needs a closeness record in force on the machine the
session runs on: the newest record under `--closeness` of the model, of
asirl and of the configuration whose machine (`records.machine_of`) is this
machine. It has to be measured through asirl itself, carry the verdict
`pass` and not the flag that the verdict does not decide participation. Its
build has to be the one timed: when a configuration is first loaded, the
version the runtime reports (`asirl.Version()`, the crate and the commit)
and the model files have to equal the closeness record's, or the session
stops before its first timed run. A configuration without such a record
stops the session before anything is loaded, naming `make configurations
PROJECT=asirl MODEL=<model>` and `--measure-closeness`.

`--measure-closeness` (`make asirl-session MEASURE_CLOSENESS=1`) measures
that record first: the closeness of every configuration named, through
asirl's adapter on the model's check set, written under `--closeness` as
every closeness record is and without a selection record, so the selection
in force does not move. It is the route the variant selection and the
routing sessions take (`variant_selection.measure_closeness`), and the one
way to a closeness record of a configuration that is not the routed one,
which `make configurations` measures alone. Every configuration named is
measured, not only one without a record: a record of an earlier build does
not stand for the build timed. A configuration whose new record does not
pass stops the session as above.

The record
----------

One file per session, `bench/results/asirl-sessions/<model directory>/<session
id>.json`, written once and never overwritten:

    {
      "schema": 1, "kind": "asirl_session", "model", "project": "asirl", "date",
      "session": {"id", "mode", "rounds", "memory_limit_bytes", "warmup_memory_sum_bytes"},
      "request_set": {"path", "sha256", "kind", "requests"},
      "machine": the machine report with its id (bench/harness/machine.py),
      "configurations": [
        {"name", "status": "timed" | "cannot_meet_token_rule", "project_version", "settings",
         "model_files", "closeness": {"path", "sha256", "session", "verdict"},
         "loading_seconds", "warmup_seconds", "runs", "run_seconds",
         "median_seconds", "spread_seconds", "gpu", "memory", "token_rule"}
      ],
      "lead_tests": [
        {"candidate", "competitor", "leads", "gap_seconds", "larger_spread_seconds"}
      ]
    }

`lead_tests` holds protocol step 7's lead test in both directions for every
pair of timed configurations, through `records.lead_test`, which refuses two
machines; all configurations of one session share its machine and its mode.
`--check` holds a record to this layout and its arithmetic (median and
spread of the counted runs, the lead tests recomputed from them, one per
ordered pair) and compares the request set's hash with the frozen one.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from bench.harness import closeness, configurations, machine, manifest, protocol, records, stats
from bench.harness.adapters.base import (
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
from bench.harness.readers import ReaderError
from bench.harness.requests import Request, RequestFileError

SCHEMA = 1
KIND = "asirl_session"
PROJECT = "asirl"

SESSIONS_ROOT = "bench/results/asirl-sessions"
REQUESTS_FROZEN = "bench/requests/FROZEN.sha256"

# The statuses a configuration of a session may end with.
STATUSES = (records.STATUS_TIMED, records.STATUS_CANNOT_MEET_TOKEN_RULE)


class AsirlSessionError(AdapterError):
    """The session cannot run as asked: a configuration has no closeness
    record in force, or the build timed is not the one it measured. An
    `AdapterError`, so that the protocol runner unloads what it loaded."""


class AsirlSessionRecordError(records.RecordError):
    """A session record does not have the layout this module defines."""


# --- What has to stand before the session ------------------------------------------


def closeness_in_force(root: Path, model: Mapping[str, Any], configuration: str, machine_id: str) -> tuple[Path, dict]:
    """The closeness record a configuration rests on (module header, "What has
    to stand before it"), with its path. Raises `AsirlSessionError` naming
    what is missing."""
    directory = root / model["dir"]
    found: list[tuple[Path, dict]] = []
    for spelling in records.project_spellings(PROJECT):
        for path in sorted(directory.glob(f"*-{spelling}-{configuration}.json")) if directory.is_dir() else []:
            record = closeness.read(path)
            if (
                record["model"] == model["name"]
                and records.project_name(record["project"]) == PROJECT
                and record["configuration"] == configuration
                and records.machine_of(record) == machine_id
            ):
                found.append((path, record))
    if not found:
        raise AsirlSessionError(
            f"{model['name']}: {PROJECT} {configuration} has no closeness record on {machine_id} under {directory}; "
            f"run make configurations PROJECT={PROJECT} MODEL={model['dir']} in that configuration first, "
            f"or measure it with the session's --measure-closeness"
        )
    path, record = max(found, key=lambda entry: entry[1]["session"]["id"])
    problems = []
    if records.project_name(record["measured_through"]["project"]) != PROJECT:
        problems.append(f"it was measured through {record['measured_through']['project']}, not through {PROJECT} itself")
    if record["verdict"] != closeness.VERDICT_PASS:
        problems.append(f"its status is {record['status']} with the verdict {record['verdict']}, not pass")
    if record["verdict_does_not_decide_participation"]:
        problems.append("it carries the flag that the verdict does not decide participation")
    if problems:
        raise AsirlSessionError(f"{model['name']}: the closeness record {path} of {PROJECT} {configuration} on {machine_id}: " + "; ".join(problems))
    return path, record


def _files(model_files: Sequence[Mapping[str, str]]) -> list[tuple[str, str]]:
    return sorted((entry["path"], entry["sha256"]) for entry in model_files)


class _Configured(Adapter):
    """One configuration of asirl as a project of the session: the adapter
    under the name `asirl/<configuration>`, held at its first `info` to the
    build and the files of its closeness record."""

    def __init__(self, inner: Adapter, close: Mapping[str, Any]) -> None:
        self._inner = inner
        self._close = close
        self.project = f"{PROJECT}/{inner.configuration}"
        self.configuration = inner.configuration

    def load(self) -> float:
        return self._inner.load()

    def info(self) -> ProjectInfo:
        info = self._inner.info()
        problems = []
        if info.version != self._close["project_version"]:
            problems.append(f"the runtime reports the build {info.version}, the closeness record names {self._close['project_version']}")
        given = _files([{"path": entry.path, "sha256": entry.sha256} for entry in info.model_files])
        if given != _files(self._close["model_files"]):
            problems.append("the model files differ from the closeness record's")
        if problems:
            raise AsirlSessionError(
                f"{PROJECT} {self.configuration} is not the build its closeness record of session "
                f"{self._close['session']['id']} measured: " + "; ".join(problems)
            )
        return info

    def process_id(self) -> int:
        return self._inner.process_id()

    def fresh_start(self) -> None:
        self._inner.fresh_start()

    def run(self, requests: Sequence[Request]) -> RunResult:
        return self._inner.run(requests)

    def single_text_times(self, requests: Sequence[Request]) -> Sequence[float]:
        return self._inner.single_text_times(requests)

    def first_piece_times(self, requests: Sequence[Request]) -> Sequence[float]:
        return self._inner.first_piece_times(requests)

    def unload(self) -> int | None:
        return self._inner.unload()


def measure_closeness(
    *,
    model: Mapping[str, Any],
    models: manifest.Manifest,
    names: Sequence[str],
    module: Any,
    requests_root: Path,
    checksets_root: Path,
    reference_root: Path,
    raw_root: Path,
    closeness_root: Path,
    out: Path,
    now: Callable[[], datetime],
    readers: protocol.Readers | None,
    machine_check: Callable[[], machine.MachineReport],
    identify: Callable[[], machine.Identity],
) -> list[Path]:
    """`--measure-closeness` (module header): the closeness record of each
    named configuration, without a selection record. The paths written."""
    # Imported here: variant_selection runs sessions through this module.
    from bench.harness import variant_selection

    places = variant_selection.Places(
        requests=requests_root,
        checksets=checksets_root,
        reference=reference_root,
        raw=raw_root,
        closeness=closeness_root,
        sessions=out,
        records=Path(protocol.SELECTION_ROOT),
    )
    written = []
    for name in names:
        try:
            path, _ = variant_selection.measure_closeness(
                model=model, models=models, module=module, configuration=name, places=places,
                started=now(), identify=identify, readers=readers, machine_check=machine_check,
            )
        except variant_selection.VariantSelectionError as error:
            raise AsirlSessionError(str(error)) from error
        written.append(path)
    return written


# --- The session and its record --------------------------------------------------


def run_session(
    *,
    model: Mapping[str, Any],
    models: manifest.Manifest,
    names: Sequence[str],
    module: Any,
    requests_root: Path,
    closeness_root: Path,
    out: Path,
    started: datetime,
    readers: protocol.Readers | None,
    machine_check: Callable[[], machine.MachineReport],
    identify: Callable[[], machine.Identity],
) -> Path:
    """Run one session over the named configurations and write its record."""
    if len(names) < 2 or len(set(names)) != len(names):
        raise protocol.ProtocolError(f"a session of {PROJECT} needs two or more distinct configurations, not {', '.join(names) or 'none'}")
    for name in names:
        if not closeness.CONFIGURATION_NAME.fullmatch(name):
            raise protocol.ProtocolError(f"{name!r} is not a configuration name")
    request_set, reference = protocol.read_request_set(requests_root, model)
    machine_id = identify().id
    standing = {name: closeness_in_force(closeness_root, model, name, machine_id) for name in names}

    adapters: list[Adapter] = []
    for name in names:
        context = AdapterContext(
            model=model, manifest=models, request_set=request_set, repository_root=Path.cwd(), configuration=name
        )
        adapter = module.create(context)
        if adapter.project != PROJECT:
            raise AdapterContractError(f"the adapter for {PROJECT} names itself {adapter.project}")
        if adapter.configuration != name:
            raise AdapterContractError(f"the adapter for {PROJECT} runs in the configuration {adapter.configuration}, not in {name}")
        adapters.append(_Configured(adapter, standing[name][1]))

    result = protocol.Session(
        model=model["name"],
        request_set=request_set,
        adapters=adapters,
        started=started,
        reference_prompt_tokens=reference,
        readers=readers,
        machine_check=machine_check,
    ).run()
    if records.machine_of(result.records[0]) != machine_id:
        raise protocol.ProtocolError(
            f"the machine check names {records.machine_of(result.records[0])}, the closeness records were read for {machine_id}"
        )
    record = session_record(model=model, started=started, names=names, standing=standing, session_records=result.records)
    return write(record, out / model["dir"])


def session_record(
    *,
    model: Mapping[str, Any],
    started: datetime,
    names: Sequence[str],
    standing: Mapping[str, tuple[Path, Mapping[str, Any]]],
    session_records: Sequence[Mapping[str, Any]],
) -> dict:
    """The record of a session (module header, "The record") from the run
    records the protocol runner returned, one per configuration in order."""
    first = session_records[0]
    entries = []
    for name, run in zip(names, session_records):
        path, close = standing[name]
        entries.append(
            {
                "name": name,
                "status": run["status"],
                "project_version": run["project_version"],
                "settings": run["settings"],
                "model_files": run["model_files"],
                "closeness": {
                    "path": str(path),
                    "sha256": closeness.sha256_of(path),
                    "session": close["session"]["id"],
                    "verdict": close["verdict"],
                },
                "loading_seconds": run["loading_seconds"],
                "warmup_seconds": run["warmup"]["seconds"],
                "runs": run["runs"],
                "run_seconds": run["run_seconds"],
                "median_seconds": run["median_seconds"],
                "spread_seconds": run["spread_seconds"],
                "gpu": run["gpu"],
                "memory": run["memory"],
                "token_rule": run["token_rule"],
            }
        )
    record = {
        "schema": SCHEMA,
        "kind": KIND,
        "model": model["name"],
        "project": PROJECT,
        "date": protocol.iso_date(started),
        "session": {
            "id": first["session"]["id"],
            "mode": first["session"]["mode"],
            "rounds": records.TIMED_RUNS,
            "memory_limit_bytes": first["session"]["memory_limit_bytes"],
            "warmup_memory_sum_bytes": first["session"]["warmup_memory_sum_bytes"],
        },
        "request_set": first["request_set"],
        "machine": first["machine"],
        "configurations": entries,
    }
    record["lead_tests"] = lead_tests(record)
    return record


def _as_lead_record(record: Mapping[str, Any], entry: Mapping[str, Any]) -> dict:
    """One configuration of a session record in the shape `records.lead_test`
    reads: the session's machine, the configuration and its run seconds."""
    return {
        "project": PROJECT,
        "configuration": entry["name"],
        "session": record["session"],
        "machine": record["machine"],
        "run_seconds": entry["run_seconds"],
    }


def lead_tests(record: Mapping[str, Any]) -> list[dict]:
    """The lead test in both directions for every pair of timed configurations."""
    timed = [entry for entry in record["configurations"] if entry["status"] == records.STATUS_TIMED]
    tests = []
    for candidate in timed:
        for competitor in timed:
            if candidate is competitor:
                continue
            outcome = records.lead_test(_as_lead_record(record, candidate), _as_lead_record(record, competitor))
            tests.append(
                {
                    "candidate": candidate["name"],
                    "competitor": competitor["name"],
                    "leads": outcome.leads,
                    "gap_seconds": outcome.gap,
                    "larger_spread_seconds": outcome.larger_spread,
                }
            )
    return tests


# --- The check -----------------------------------------------------------------------


def problems(record: Any) -> list[str]:
    """Name everything in which a session record departs from the layout or
    its arithmetic. An empty list is a valid record."""
    if not isinstance(record, dict):
        return ["the record is not a JSON object"]
    found: list[str] = []
    check = records._Check(record, found)
    check.equal("schema", SCHEMA)
    check.equal("kind", KIND)
    check.equal("project", PROJECT)
    check.text("model")
    check.text("date")
    session = check.mapping("session")
    if session is not None:
        inner = records._Check(session, found, "session.")
        inner.text("id")
        inner.equal("rounds", records.TIMED_RUNS)
        inner.count("memory_limit_bytes", minimum=1)
        inner.count("warmup_memory_sum_bytes")
        if session.get("mode") not in records.MODES:
            found.append(f"session.mode is {session.get('mode')!r}, not one of {', '.join(records.MODES)}")
    request_set = check.mapping("request_set")
    if request_set is not None:
        inner = records._Check(request_set, found, "request_set.")
        inner.text("path")
        inner.sha256("sha256")
        inner.text("kind")
        inner.count("requests", minimum=1)
    block = check.mapping("machine")
    if block is not None:
        if "id" not in block:
            found.append("machine names no id; a session record is written from plan step 30 on and always names it")
        found.extend(records.machine_problems(block))
        if not block.get("checked") or block.get("failures"):
            found.append("the machine was not checked, or its check failed")
    entries = record.get("configurations")
    if not isinstance(entries, list) or len(entries) < 2:
        found.append("configurations is not a list of two or more")
        return found
    names = []
    for index, entry in enumerate(entries):
        where = f"configurations[{index}]"
        if not isinstance(entry, dict):
            found.append(f"{where} is not an object")
            return found
        found.extend(_entry_problems(entry, where))
        names.append(entry.get("name"))
    if len(set(map(str, names))) != len(names):
        found.append("a configuration is named twice")
    if found:
        return found
    try:
        expected = lead_tests(record)
    except records.RecordError as error:
        return [f"the lead tests cannot be recomputed: {error}"]
    given = record.get("lead_tests")
    if not isinstance(given, list):
        found.append("lead_tests is not a list")
    elif [(test.get("candidate"), test.get("competitor")) for test in given if isinstance(test, dict)] != [
        (test["candidate"], test["competitor"]) for test in expected
    ]:
        found.append("lead_tests does not hold one test per ordered pair of timed configurations, in order")
    else:
        for test, wanted in zip(given, expected):
            if test.get("leads") is not wanted["leads"] or not all(
                _close(test.get(key), wanted[key]) for key in ("gap_seconds", "larger_spread_seconds")
            ):
                found.append(f"the lead test of {wanted['candidate']} against {wanted['competitor']} is not the one its run seconds give")
    return found


def _entry_problems(entry: Mapping[str, Any], where: str) -> list[str]:
    found: list[str] = []
    check = records._Check(entry, found, f"{where}.")
    name = entry.get("name")
    if not isinstance(name, str) or not closeness.CONFIGURATION_NAME.fullmatch(name):
        found.append(f"{where}.name is not a configuration name")
    status = entry.get("status")
    if status not in STATUSES:
        found.append(f"{where}.status is {status!r}, not one of {', '.join(STATUSES)}")
    check.text("project_version")
    check.mapping("settings")
    model_files = entry.get("model_files")
    if not isinstance(model_files, list) or not model_files:
        found.append(f"{where}.model_files is not a non-empty list")
    close = check.mapping("closeness")
    if close is not None:
        inner = records._Check(close, found, f"{where}.closeness.")
        inner.text("path")
        inner.sha256("sha256")
        inner.text("session")
        if close.get("verdict") != closeness.VERDICT_PASS:
            found.append(f"{where}.closeness.verdict is {close.get('verdict')!r}, not pass")
    check.seconds("loading_seconds")
    check.seconds("warmup_seconds")
    for key in ("gpu", "memory", "token_rule"):
        check.mapping(key)
    runs = entry.get("runs")
    seconds = entry.get("run_seconds")
    if not isinstance(runs, list) or not isinstance(seconds, list):
        found.append(f"{where}.runs and run_seconds are not lists")
        return found
    if seconds != [run.get("seconds") for run in runs if isinstance(run, dict) and run.get("counted")]:
        found.append(f"{where}.run_seconds is not the list of the counted runs' seconds")
    if status == records.STATUS_TIMED:
        if len(seconds) != records.TIMED_RUNS or not all(records._is_seconds(value) for value in seconds):
            found.append(f"{where} is timed and needs {records.TIMED_RUNS} counted runs")
        else:
            if not _close(entry.get("median_seconds"), stats.median(seconds)):
                found.append(f"{where}.median_seconds is not the median of run_seconds")
            if not _close(entry.get("spread_seconds"), stats.spread(seconds)):
                found.append(f"{where}.spread_seconds is not slowest minus fastest of run_seconds")
    elif entry.get("median_seconds") is not None or entry.get("spread_seconds") is not None:
        found.append(f"{where}.median_seconds and spread_seconds are null unless the status is timed")
    return found


def _close(value: Any, expected: float) -> bool:
    return records._is_number(value) and math.isclose(value, expected, rel_tol=1e-12, abs_tol=1e-12)


def check(record: Any) -> None:
    found = problems(record)
    if found:
        raise AsirlSessionRecordError("; ".join(found))


def write(record: Mapping[str, Any], directory: str | Path) -> Path:
    """Check the record and write it as `<session id>.json`. An existing file
    is never overwritten."""
    check(record)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{record['session']['id']}.json"
    text = json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    with open(path, "x", encoding="utf-8", newline="\n") as file:
        file.write(text)
    return path


def read(path: str | Path) -> dict:
    """Read one session record and check it."""
    try:
        record = json.loads(Path(path).read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise AsirlSessionRecordError(f"{path}: not a JSON file: {error}") from error
    found = problems(record)
    if found:
        raise AsirlSessionRecordError(f"{path}: " + "; ".join(found))
    return record


def frozen_problems(record: Mapping[str, Any], frozen: Mapping[str, str]) -> list[str]:
    """The request set's hash against the frozen one for that file, which
    `FROZEN.sha256` names as `<model directory>/requests.jsonl`."""
    name = "/".join(Path(record["request_set"]["path"]).parts[-2:])
    if name not in frozen:
        return [f"the request set {record['request_set']['path']} is not named in FROZEN.sha256"]
    if frozen[name] != record["request_set"]["sha256"]:
        return [f"the request set's SHA-256 differs from the frozen one for {name}"]
    return []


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
    """The keyword parameters exist for the tests, which hand in a fake
    adapter module, stand-in readers, a stand-in machine and a fixed clock."""
    identify = machine.identity_reader(identify, machine_check)
    parser = argparse.ArgumentParser(
        prog="python3 -B -m bench.harness.asirl_session",
        description=f"Time two or more configurations of {PROJECT} against each other in one session, or check session records.",
    )
    parser.add_argument("--check", nargs="+", metavar="PATH", help="session records or directories to check")
    parser.add_argument("--model", help="the model, by its name or its directory name")
    parser.add_argument("--configurations", help="the configurations, separated by commas, for example own-f16,mlx-f16")
    parser.add_argument("--manifest", default="bench/models.toml", help="the model manifest")
    parser.add_argument("--requests", default="bench/requests", help="the directory of the request sets")
    parser.add_argument("--requests-frozen", default=REQUESTS_FROZEN, help="the frozen request sets, for --check")
    parser.add_argument("--closeness", default=configurations.CLOSENESS_ROOT, help="the directory of the closeness records")
    parser.add_argument("--out", default=SESSIONS_ROOT, help="the directory the records go to, one subdirectory per model")
    parser.add_argument(
        "--measure-closeness",
        action="store_true",
        help="measure the closeness of every configuration first and write its record, without a selection record",
    )
    parser.add_argument("--checksets", default=configurations.CHECKSETS_ROOT, help="the directory of the check sets, for --measure-closeness")
    parser.add_argument("--reference", default=configurations.REFERENCE_ROOT, help="the directory of the reference records, for --measure-closeness")
    parser.add_argument("--raw", default=configurations.RAW_ROOT, help="the directory of the raw results, for --measure-closeness")
    options = parser.parse_args(arguments)

    if options.check:
        if options.model or options.configurations or options.measure_closeness:
            parser.error("--check takes no --model, no --configurations and no --measure-closeness")
        return _check_files(options.check, options.requests_frozen)
    if not options.model or not options.configurations:
        parser.error("--model and --configurations are required unless --check is given")
    names = [name.strip() for name in options.configurations.split(",") if name.strip()]
    if machine_check is None:
        machine_check = machine.check
    try:
        models = manifest.load(options.manifest)
        model = models.model(options.model)
        module = find_module(PROJECT, manifest.part_of(model))
        if options.measure_closeness:
            measured = measure_closeness(
                model=model,
                models=models,
                names=names,
                module=module,
                requests_root=Path(options.requests),
                checksets_root=Path(options.checksets),
                reference_root=Path(options.reference),
                raw_root=Path(options.raw),
                closeness_root=Path(options.closeness),
                out=Path(options.out),
                now=now,
                readers=readers,
                machine_check=machine_check,
                identify=identify,
            )
            for written in measured:
                print(f"closeness {written}", flush=True)
        path = run_session(
            model=model,
            models=models,
            names=names,
            module=module,
            requests_root=Path(options.requests),
            closeness_root=Path(options.closeness),
            out=Path(options.out),
            started=now(),
            readers=readers,
            machine_check=machine_check,
            identify=identify,
        )
    except OSError as error:
        print(f"error: {error.filename}: {error.strerror}", file=sys.stderr)
        return 1
    except (CannotRun, DoesNotTakePart, NeedsConfiguration) as reason:
        print(f"error: {PROJECT} cannot run {options.model} as asked: {reason}", file=sys.stderr)
        return 1
    except (
        protocol.ProtocolError,
        AdapterContractError,
        AdapterError,
        RequestFileError,
        manifest.ManifestError,
        records.RecordError,
        closeness.ClosenessError,
        configurations.ConfigurationsError,
        machine.MachineError,
        ReaderError,
    ) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    record = read(path)
    print(path)
    for entry in record["configurations"]:
        figure = "" if entry["median_seconds"] is None else f"  median {entry['median_seconds']:.6f} s  spread {entry['spread_seconds']:.6f} s"
        print(f"  {entry['name']}  {entry['status']}{figure}")
    for test in record["lead_tests"]:
        print(f"  {test['candidate']} {'leads' if test['leads'] else 'does not lead'} {test['competitor']}")
    return 0


def _check_files(names: Sequence[str], frozen_file: str) -> int:
    files: list[Path] = []
    for name in names:
        path = Path(name)
        if path.is_dir():
            files.extend(sorted(path.rglob("*.json")))
        else:
            files.append(path)
    if not files:
        print("no session record found", file=sys.stderr)
        return 1
    try:
        frozen = closeness.frozen_hashes(frozen_file)
    except (OSError, closeness.ClosenessError) as error:
        print(f"FAILED  {error}", file=sys.stderr)
        return 1
    failed = 0
    for path in files:
        try:
            record = read(path)
            found = frozen_problems(record, frozen)
            if found:
                raise AsirlSessionRecordError(f"{path}: " + "; ".join(found))
        except (AsirlSessionRecordError, OSError) as error:
            failed += 1
            print(f"FAILED  {error}", file=sys.stderr)
        else:
            print(f"ok      {path}  {record['machine']['id']}  {', '.join(entry['name'] for entry in record['configurations'])}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
