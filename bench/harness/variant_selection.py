"""The variant selection of one model on the M3 Max: which of the own
path's Apple9 kernel variants ship for it, decided by the lead test on the
model's total time, one asirl-only session per candidate.

    python3 -B -m bench.harness.variant_selection --model all-MiniLM-L6-v2
    python3 -B -m bench.harness.variant_selection --check bench/results/variant-selection

The design is step 34 of the plan
`261116-2028-plan-asirl-m2-floor-m3-machine-and-apple9-variants-v1.md`
(`## Approach`, "The Apple9 variants, and the order in which a model's
variants are compared"); step 35 runs it for the eight own-capable encoders
(the user's ruling of 2026-11-16, answer 2, option 1). The candidates are the
Apple9 macro sets of `runtime/src/gpu/variants.rs`, each a finding of the M3
Max's sweep (the user's ruling of 2026-11-22, "2"); this command alone
decides which of them ship for a model (spec, measurement protocol step 11;
C8).

What it does
------------

1. It refuses to run unless the runner reports the chip class `m3`
   (`asirl-runner --chip-class`): on an Apple8 device an Apple9 variant
   never runs (C8), so nothing there could be compared.
2. The stage shares: one timed pass of the model's frozen request set over
   the own path with the M2 defaults everywhere, through the stage timers
   (`runtime/src/pipeline/timers.rs`, one command buffer per dispatch), by
   the ignored test `stage_shares_of_one_timed_pass` of
   `runtime/tests/variants.rs`, which prints the GPU seconds per stage, each
   kernel's share of the GPU total, the kernels the forward dispatches and
   the kernels that have an Apple9 set. An untimed pass runs before it.
3. The order: the kernels the forward dispatches that have an Apple9 set,
   the largest share first (ties by name). The current set starts empty.
4. The closeness of `own-f16`, the M2 defaults everywhere, measured through
   asirl's adapter on the model's check set and written as every closeness
   record is (`bench/harness/configurations.py`, `Run.measure`), without a
   selection record: the session needs a passing record of this build on
   this machine for each configuration it times. A failing record stops the
   selection.
5. For each candidate in the order: the extended set is the current set
   plus the candidate, named `own-f16-a9.<k>.<k>`
   (`bench/harness/adapters/asirl.py`). Its closeness is measured as in 4.
   Where it fails, the candidate is dropped without a session: a shipped
   variant has its own closeness proof (C8). Otherwise one asirl-only
   session (`bench/harness/asirl_session.py`: the machine check, the
   warm-up, ten rounds alternating) times the current set against the
   extended set, and the candidate joins the current set when the extended
   set leads the current one by the lead test of protocol step 7 on the
   model's total time, and is dropped otherwise. Every candidate ends kept
   or dropped after at most one session.
6. The record names the set that ships: the current set after the last
   candidate.

The record
----------

`bench/results/variant-selection/<model directory>/<session id>.json`,
written once and never overwritten:

    {
      "schema": 1, "kind": "variant_selection", "project": "asirl", "model", "date",
      "session": {"id"}, "chip_class": "m3",
      "machine": the identity block of the machine (bench/harness/machine.py),
      "stage_pass": {"command", "backend", "kernel_variants", "requests",
                     "gpu_total_seconds", "stage_seconds", "kernel_shares",
                     "head_share", "dispatched", "apple9_kernels"},
      "order": [kernel, ...],
      "base": {"configuration": "own-f16", "closeness": {"path", "sha256", "session", "verdict"}},
      "candidates": [
        {"kernel", "share", "current", "extended",
         "closeness": {"path", "sha256", "session", "verdict"},
         "session": {"id", "path", "sha256"} or null,
         "current_median_seconds", "current_spread_seconds",
         "extended_median_seconds", "extended_spread_seconds",
         "leads": true | false | null, "verdict": "kept" | "dropped", "reason"}
      ],
      "shipped": [kernel, ...] sorted, "shipped_configuration": "own-f16" or "own-f16-a9.<k>.<k>"
    }

`--check` holds a record to this layout and to the rule: the order is the
dispatched kernels with an Apple9 set by share, each candidate compares the
set kept so far with that set plus its kernel, kept exactly where the
extended set leads, and the shipped set is the kept candidates. Where the
session record a candidate names is on disk, its medians, spreads and lead
test are compared with the candidate's.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from bench.harness import asirl_session, closeness, configurations, machine, manifest, protocol, records
from bench.harness.adapters import asirl as asirl_adapter
from bench.harness.adapters.base import (
    AdapterContractError,
    AdapterError,
    Candidate,
    CannotRun,
    DoesNotTakePart,
    NeedsConfiguration,
)
from bench.harness.readers import ReaderError
from bench.harness.requests import RequestFileError

SCHEMA = 1
KIND = "variant_selection"
PROJECT = asirl_adapter.PROJECT
CHIP_CLASS = "m3"

RECORDS_ROOT = "bench/results/variant-selection"
KEPT = "kept"
DROPPED = "dropped"

# The stage pass (module header, point 2): the ignored test of
# runtime/tests/variants.rs, the variable that names its model, and the
# prefix of the line it prints.
STAGE_TEST = "stage_shares_of_one_timed_pass"
STAGE_COMMAND = (
    "cargo", "test", "--offline", "--release", "--test", "variants", "--",
    "--ignored", "--exact", "--nocapture", STAGE_TEST,
)
STAGE_MODEL_VARIABLE = "ASIRL_STAGE_MODEL"
STAGE_SHARES_LINE = "stage-shares "
STAGE_FIELDS = (
    "backend", "kernel_variants", "requests", "gpu_total_seconds", "stage_seconds",
    "kernel_shares", "head_share", "dispatched", "apple9_kernels",
)


class VariantSelectionError(RuntimeError):
    """The selection cannot run as asked."""


class VariantSelectionRecordError(records.RecordError):
    """A variant-selection record does not have the layout this module defines."""


# --- The chip class and the stage pass ---------------------------------------------


def refuse_below_apple9(chip_class: str) -> None:
    """Point 1 of the module header."""
    if chip_class != CHIP_CLASS:
        raise VariantSelectionError(
            f"the runner reports the chip class {chip_class}; the variant selection runs on the {CHIP_CLASS} class "
            "(GPU family Apple9 or later), because an Apple9 variant never runs on an Apple8 device (spec C8)"
        )


def parse_stage_shares(output: str) -> dict:
    """The stage pass's line of `output` as a mapping (module header, point 2)."""
    lines = [line[len(STAGE_SHARES_LINE):] for line in output.splitlines() if line.startswith(STAGE_SHARES_LINE)]
    if len(lines) != 1:
        raise VariantSelectionError(f"the stage pass printed {len(lines)} line(s) starting {STAGE_SHARES_LINE.strip()!r}, not one")
    try:
        shares = json.loads(lines[0])
    except ValueError as error:
        raise VariantSelectionError(f"the stage pass's line is not JSON: {error}") from error
    missing = [key for key in ("model", *STAGE_FIELDS) if key not in shares]
    if missing:
        raise VariantSelectionError(f"the stage pass's line names no {', '.join(missing)}")
    return shares


def run_stage_pass(root: Path, model: Mapping[str, Any]) -> dict:
    """Run the stage pass of `model` in the workspace at `root`."""
    environment = {**os.environ, STAGE_MODEL_VARIABLE: model["dir"], "ASIRL_MODELS": str(root / "models")}
    try:
        done = subprocess.run(list(STAGE_COMMAND), cwd=root, env=environment, capture_output=True, text=True, check=False)
    except OSError as error:
        raise VariantSelectionError(f"the stage pass could not be started: {error}") from error
    if done.returncode != 0:
        raise VariantSelectionError(f"the stage pass exited {done.returncode}: {(done.stderr or done.stdout).strip()[-2000:]}")
    return parse_stage_shares(done.stdout)


def stage_pass_block(shares: Mapping[str, Any]) -> dict:
    return {"command": f"{STAGE_MODEL_VARIABLE}={shares['model']} {' '.join(STAGE_COMMAND)}", **{key: shares[key] for key in STAGE_FIELDS}}


def order_of(stage_pass: Mapping[str, Any]) -> list[str]:
    """Point 3: the dispatched kernels with an Apple9 set, the largest share
    first, ties by name."""
    shares = stage_pass["kernel_shares"]
    candidates = [kernel for kernel in stage_pass["dispatched"] if kernel in stage_pass["apple9_kernels"]]
    return sorted(candidates, key=lambda kernel: (-float(shares.get(kernel, 0.0)), kernel))


# --- Closeness through the adapter ---------------------------------------------------


@dataclass(frozen=True)
class Places:
    """Where the selection and the routing sessions read and write."""

    requests: Path
    checksets: Path
    reference: Path
    raw: Path
    closeness: Path
    sessions: Path
    records: Path


def measure_closeness(
    *,
    model: Mapping[str, Any],
    models: manifest.Manifest,
    module: Any,
    configuration: str,
    places: Places,
    started: datetime,
    identify: Callable[[], machine.Identity],
    readers: protocol.Readers | None,
    machine_check: Callable[[], machine.MachineReport],
) -> tuple[Path, dict]:
    """Measure the closeness of one configuration of asirl and write its
    record, without a selection record (module header, point 4)."""
    run = configurations.Run(
        model=model,
        models=models,
        project=PROJECT,
        module=module,
        paths=configurations.Paths(
            requests=places.requests,
            checksets=places.checksets,
            reference=places.reference,
            raw=places.raw,
            closeness=places.closeness,
            selection=places.records,
        ),
        started=started,
        readers=readers,
        machine_check=machine_check,
        identify=identify,
    )
    measured = run.measure(Candidate(configuration), run.check_set(), run.reference())
    if measured.closeness_path is None or measured.closeness_record is None:
        raise VariantSelectionError(f"{model['name']}: no closeness record was written for {configuration}")
    return measured.closeness_path, measured.closeness_record


def closeness_block(path: Path, record: Mapping[str, Any]) -> dict:
    return {"path": str(path), "sha256": closeness.sha256_of(path), "session": record["session"]["id"], "verdict": record["verdict"]}


def session_figures(record: Mapping[str, Any], current: str, extended: str) -> dict:
    """The two configurations' figures of a session record and whether the
    extended set leads the current one."""
    entries = {entry["name"]: entry for entry in record["configurations"]}
    lead = next(
        (test for test in record["lead_tests"] if test["candidate"] == extended and test["competitor"] == current),
        None,
    )
    return {
        "current_median_seconds": entries[current]["median_seconds"],
        "current_spread_seconds": entries[current]["spread_seconds"],
        "extended_median_seconds": entries[extended]["median_seconds"],
        "extended_spread_seconds": entries[extended]["spread_seconds"],
        "leads": None if lead is None else lead["leads"],
    }


# --- The selection -------------------------------------------------------------------


def run_selection(
    *,
    model: Mapping[str, Any],
    models: manifest.Manifest,
    module: Any,
    places: Places,
    now: Callable[[], datetime],
    chip_class: Callable[[], str],
    stage_shares: Callable[[Mapping[str, Any]], Mapping[str, Any]],
    readers: protocol.Readers | None,
    machine_check: Callable[[], machine.MachineReport],
    identify: Callable[[], machine.Identity],
    report: Callable[[str], None] = print,
) -> Path:
    """Run the selection of the module header for one model and write its record."""
    refuse_below_apple9(chip_class())
    started = now()
    identity = identify()
    shares = stage_shares(model)
    if shares["backend"] != asirl_adapter.BACKEND_OWN or shares["model"] != model["dir"]:
        raise VariantSelectionError(f"{model['name']}: the stage pass ran {shares['model']} over {shares['backend']}, not {model['dir']} over the own path")
    stage_pass = stage_pass_block(shares)
    order = order_of(stage_pass)
    shares_text = ", ".join(f"{kernel} {stage_pass['kernel_shares'][kernel]:.4f}" for kernel in order)
    report(f"{model['name']}: the order by share: {shares_text or 'no candidate'}")

    def closeness_of(configuration: str) -> tuple[Path, dict]:
        path, record = measure_closeness(
            model=model, models=models, module=module, configuration=configuration, places=places,
            started=now(), identify=identify, readers=readers, machine_check=machine_check,
        )
        report(f"  closeness {configuration}: {record['verdict']} ({path})")
        return path, record

    base_path, base_record = closeness_of(asirl_adapter.OWN_CONFIGURATION)
    if base_record["verdict"] != closeness.VERDICT_PASS:
        raise VariantSelectionError(
            f"{model['name']}: the closeness of {asirl_adapter.OWN_CONFIGURATION} is {base_record['verdict']} ({base_path}); "
            "no Apple9 set can be compared with M2 defaults that do not pass"
        )

    kept: list[str] = []
    candidates = []
    for kernel in order:
        current = asirl_adapter.apple9_configuration(kept)
        extended = asirl_adapter.apple9_configuration([*kept, kernel])
        path, record = closeness_of(extended)
        entry: dict[str, Any] = {
            "kernel": kernel,
            "share": stage_pass["kernel_shares"][kernel],
            "current": current,
            "extended": extended,
            "closeness": closeness_block(path, record),
            "session": None,
            "current_median_seconds": None,
            "current_spread_seconds": None,
            "extended_median_seconds": None,
            "extended_spread_seconds": None,
            "leads": None,
        }
        if record["verdict"] != closeness.VERDICT_PASS:
            entry.update(verdict=DROPPED, reason=f"the closeness of {extended} is {record['verdict']}, so it has no closeness proof (C8)")
        else:
            session_path = asirl_session.run_session(
                model=model, models=models, names=[current, extended], module=module,
                requests_root=places.requests, closeness_root=places.closeness, out=places.sessions,
                started=now(), readers=readers, machine_check=machine_check, identify=identify,
            )
            session = asirl_session.read(session_path)
            entry["session"] = {"id": session["session"]["id"], "path": str(session_path), "sha256": closeness.sha256_of(session_path)}
            entry.update(session_figures(session, current, extended))
            if entry["leads"] is True:
                kept.append(kernel)
                entry.update(verdict=KEPT, reason=f"{extended} leads {current} beyond variation on the model's total time")
            elif entry["leads"] is None:
                entry.update(verdict=DROPPED, reason=f"{extended} was not timed against {current}: it could not meet the token rule")
            else:
                entry.update(verdict=DROPPED, reason=f"{extended} does not lead {current} beyond variation on the model's total time")
        report(f"  {kernel}: {entry['verdict']}; {entry['reason']}")
        candidates.append(entry)

    shipped = sorted(kept)
    record = {
        "schema": SCHEMA,
        "kind": KIND,
        "project": PROJECT,
        "model": model["name"],
        "date": protocol.iso_date(started),
        "session": {"id": protocol.session_id(started)},
        "chip_class": CHIP_CLASS,
        "machine": identity.as_record(),
        "stage_pass": stage_pass,
        "order": order,
        "base": {"configuration": asirl_adapter.OWN_CONFIGURATION, "closeness": closeness_block(base_path, base_record)},
        "candidates": candidates,
        "shipped": shipped,
        "shipped_configuration": asirl_adapter.apple9_configuration(shipped),
    }
    return write(record, places.records / model["dir"])


# --- The record ------------------------------------------------------------------------


def _close(value: Any, expected: Any) -> bool:
    if value is None or expected is None:
        return value is expected
    return records._is_number(value) and math.isclose(value, expected, rel_tol=1e-12, abs_tol=1e-12)


def problems(record: Any, *, read_session: Callable[[Path], dict] | None = asirl_session.read) -> list[str]:
    """Name everything in which a record departs from the layout and the rule
    of the module header. `read_session` reads a session record a candidate
    names where it is on disk; `None` skips that comparison."""
    if not isinstance(record, dict):
        return ["the record is not a JSON object"]
    found: list[str] = []
    check = records._Check(record, found)
    check.equal("schema", SCHEMA)
    check.equal("kind", KIND)
    check.equal("project", PROJECT)
    check.equal("chip_class", CHIP_CLASS)
    check.text("model")
    check.text("date")
    session = check.mapping("session")
    if session is not None:
        records._Check(session, found, "session.").text("id")
    block = check.mapping("machine")
    if block is not None:
        identifier = block.get("id")
        if not isinstance(identifier, str) or machine.chip_class_of(identifier) != CHIP_CLASS:
            found.append(f"machine.id is {identifier!r}, not a measurement machine of the {CHIP_CLASS} class")
    stage_pass = check.mapping("stage_pass")
    order = record.get("order")
    if stage_pass is not None:
        missing = [key for key in ("command", *STAGE_FIELDS) if key not in stage_pass]
        if missing:
            found.append(f"stage_pass names no {', '.join(missing)}")
        elif stage_pass.get("backend") != asirl_adapter.BACKEND_OWN:
            found.append("stage_pass did not run over the own path")
        elif order != order_of(stage_pass):
            found.append("order is not the dispatched kernels with an Apple9 set, the largest share first")
    if not isinstance(order, list):
        found.append("order is not a list")
        return found
    base = check.mapping("base")
    if base is not None:
        if base.get("configuration") != asirl_adapter.OWN_CONFIGURATION:
            found.append(f"base.configuration is not {asirl_adapter.OWN_CONFIGURATION}")
        if not isinstance(base.get("closeness"), dict) or base["closeness"].get("verdict") != closeness.VERDICT_PASS:
            found.append("base.closeness does not pass")
    candidates = record.get("candidates")
    if not isinstance(candidates, list) or [entry.get("kernel") if isinstance(entry, dict) else None for entry in candidates] != order:
        found.append("candidates do not follow the order, one per kernel")
        return found
    kept: list[str] = []
    for index, entry in enumerate(candidates):
        found.extend(_candidate_problems(entry, f"candidates[{index}]", kept, stage_pass or {}, read_session))
        if entry.get("verdict") == KEPT:
            kept.append(entry["kernel"])
    if record.get("shipped") != sorted(kept):
        found.append(f"shipped is {record.get('shipped')!r}, the kept candidates are {sorted(kept)!r}")
    if record.get("shipped_configuration") != asirl_adapter.apple9_configuration(kept):
        found.append(f"shipped_configuration is not {asirl_adapter.apple9_configuration(kept)}")
    return found


def _candidate_problems(
    entry: Mapping[str, Any],
    where: str,
    kept: Sequence[str],
    stage_pass: Mapping[str, Any],
    read_session: Callable[[Path], dict] | None,
) -> list[str]:
    found: list[str] = []
    kernel = entry["kernel"]
    current = asirl_adapter.apple9_configuration(kept)
    extended = asirl_adapter.apple9_configuration([*kept, kernel])
    if (entry.get("current"), entry.get("extended")) != (current, extended):
        found.append(f"{where} compares {entry.get('current')} with {entry.get('extended')}, not {current} with {extended}")
    if not _close(entry.get("share"), (stage_pass.get("kernel_shares") or {}).get(kernel)):
        found.append(f"{where}.share is not the stage pass's share of {kernel}")
    close = entry.get("closeness")
    if not isinstance(close, dict) or close.get("verdict") not in (closeness.VERDICT_PASS, closeness.VERDICT_FAIL, None):
        found.append(f"{where}.closeness is not a closeness reference")
        return found
    verdict = entry.get("verdict")
    if verdict not in (KEPT, DROPPED) or not isinstance(entry.get("reason"), str):
        found.append(f"{where}.verdict is {verdict!r}, not kept or dropped with a reason")
    session = entry.get("session")
    if session is None:
        if verdict == KEPT or entry.get("leads") is not None:
            found.append(f"{where} has no session and is kept or carries a lead test")
        if close.get("verdict") == closeness.VERDICT_PASS:
            found.append(f"{where} passes its closeness and has no session")
        return found
    if close.get("verdict") != closeness.VERDICT_PASS:
        found.append(f"{where} has a session although its closeness does not pass")
    if not isinstance(session, dict) or not all(isinstance(session.get(key), str) for key in ("id", "path", "sha256")):
        found.append(f"{where}.session names no id, path and sha256")
        return found
    if (verdict == KEPT) != (entry.get("leads") is True):
        found.append(f"{where} is {verdict} although the extended set's lead test is {entry.get('leads')!r}")
    path = Path(session["path"])
    if read_session is not None and path.is_file():
        try:
            figures = session_figures(read_session(path), current, extended)
        except (records.RecordError, KeyError) as error:
            found.append(f"{where}: the session record {path} cannot be read: {error}")
        else:
            if closeness.sha256_of(path) != session["sha256"]:
                found.append(f"{where}: the session record {path} differs from the one the candidate names")
            for key, value in figures.items():
                same = entry.get(key) is value if key == "leads" else _close(entry.get(key), value)
                if not same:
                    found.append(f"{where}.{key} is not the session record's")
    return found


def check(record: Any) -> None:
    found = problems(record)
    if found:
        raise VariantSelectionRecordError("; ".join(found))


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
    """Read one record and check it."""
    try:
        record = json.loads(Path(path).read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise VariantSelectionRecordError(f"{path}: not a JSON file: {error}") from error
    found = problems(record)
    if found:
        raise VariantSelectionRecordError(f"{path}: " + "; ".join(found))
    return record


def newest_for(root: Path, model: Mapping[str, Any], machine_id: str) -> tuple[Path, dict] | None:
    """The newest record of `model` written on `machine_id` under `root`, or
    None. The routing sessions take the own path's set from it."""
    directory = root / model["dir"]
    found = []
    for path in sorted(directory.glob("*.json")) if directory.is_dir() else []:
        record = read(path)
        if record["model"] == model["name"] and records.machine_of(record) == machine_id:
            found.append((path, record))
    return max(found, key=lambda entry: entry[1]["session"]["id"]) if found else None


# --- Command line ---------------------------------------------------------------------


def places_of(options: argparse.Namespace) -> Places:
    return Places(
        requests=Path(options.requests),
        checksets=Path(options.checksets),
        reference=Path(options.reference),
        raw=Path(options.raw),
        closeness=Path(options.closeness),
        sessions=Path(options.sessions),
        records=Path(options.out),
    )


def add_place_arguments(parser: argparse.ArgumentParser, out: str, out_help: str) -> None:
    """The places both commands read and write, with their defaults."""
    parser.add_argument("--manifest", default="bench/models.toml", help="the model manifest")
    parser.add_argument("--requests", default="bench/requests", help="the directory of the request sets")
    parser.add_argument("--checksets", default=configurations.CHECKSETS_ROOT, help="the directory of the check sets")
    parser.add_argument("--reference", default=configurations.REFERENCE_ROOT, help="the directory of the reference records")
    parser.add_argument("--raw", default=configurations.RAW_ROOT, help="the directory of the raw results")
    parser.add_argument("--closeness", default=configurations.CLOSENESS_ROOT, help="the directory of the closeness records")
    parser.add_argument("--sessions", default=asirl_session.SESSIONS_ROOT, help="the directory of the asirl-only session records")
    parser.add_argument("--out", default=out, help=out_help)


# The errors a run reports as one line and exit 1.
RUN_ERRORS = (
    VariantSelectionError,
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
)


def main(
    arguments: Sequence[str] | None = None,
    *,
    find_module: Callable[[str, str], Any] = protocol.find_adapter_module,
    readers: protocol.Readers | None = None,
    machine_check: Callable[[], machine.MachineReport] | None = None,
    now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    identify: Callable[[], machine.Identity] | None = None,
    chip_class: Callable[[], str] | None = None,
    stage_shares: Callable[[Mapping[str, Any]], Mapping[str, Any]] | None = None,
) -> int:
    """The keyword parameters exist for the tests, which hand in a fake
    adapter module, stand-in readers and machine, a clock, a chip class and
    the stage shares."""
    identify = machine.identity_reader(identify, machine_check)
    parser = argparse.ArgumentParser(
        prog="python3 -B -m bench.harness.variant_selection",
        description="Select the Apple9 kernel variants that ship for one model on the M3 Max, or check selection records.",
    )
    parser.add_argument("--check", nargs="+", metavar="PATH", help="variant-selection records or directories to check")
    parser.add_argument("--model", help="the model, by its name or its directory name")
    add_place_arguments(parser, RECORDS_ROOT, "the directory the records go to, one subdirectory per model")
    options = parser.parse_args(arguments)

    if options.check:
        if options.model:
            parser.error("--check takes no --model")
        return _check_files(options.check)
    if not options.model:
        parser.error("--model is required unless --check is given")
    root = Path.cwd()
    if machine_check is None:
        machine_check = machine.check
    if chip_class is None:
        chip_class = lambda: asirl_adapter.runner_chip_class(root)  # noqa: E731 - bound to this run's root
    if stage_shares is None:
        stage_shares = lambda chosen: run_stage_pass(root, chosen)  # noqa: E731
    try:
        models = manifest.load(options.manifest)
        model = models.model(options.model)
        path = run_selection(
            model=model,
            models=models,
            module=find_module(PROJECT, manifest.part_of(model)),
            places=places_of(options),
            now=now,
            chip_class=chip_class,
            stage_shares=stage_shares,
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
    except RUN_ERRORS as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    record = read(path)
    print(path)
    print(f"  shipped: {', '.join(record['shipped']) or 'none'} ({record['shipped_configuration']})")
    return 0


def _check_files(names: Sequence[str]) -> int:
    files: list[Path] = []
    for name in names:
        path = Path(name)
        files.extend(sorted(path.rglob("*.json")) if path.is_dir() else [path])
    if not files:
        print("no variant-selection record found", file=sys.stderr)
        return 1
    failed = 0
    for path in files:
        try:
            record = read(path)
        except (VariantSelectionRecordError, OSError) as error:
            failed += 1
            print(f"FAILED  {error}", file=sys.stderr)
        else:
            print(f"ok      {path}  {record['machine']['id']}  shipped {', '.join(record['shipped']) or 'none'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
