"""The check behind `make baseline-check`: every pair of model and project
has a deciding result record of an allowed status, in the configurations the
selection record names, and every timed figure rests on a checked machine,
the frozen request set and a closeness record that passes.

    python3 -m bench.harness.baseline_check
    python3 -m bench.harness.baseline_check --part encoders
    python3 -m bench.harness.baseline_check --results bench/results/compare-encoders --part encoders --project asirl --project ort --project ollama --project llamacpp --project mlx --must-be-timed asirl

The design is plan step 18, "The check behind `baseline-check`". The
directories, the project names and the projects that have to be timed are
arguments with defaults, so that the check of a comparison (plan step 32,
`compare-check`, `python3 -m bench.harness.compare --check --part <part>`)
calls the same module with the comparison directory and `asirl` among the
projects that have to be timed.

What is read
------------

The manifest, every result record under `--results` through the record
check of `records.py`, the selection records under `--selection` through
`configurations.py` and the closeness records under `--closeness` through
`closeness.py`. A file that fails its check is a failure that names the file.

Which record decides
--------------------

Per model and project:

- The selection record in force names the configurations the pair has to
  show, and for each the newest result record with that `configuration`
  decides. A selected configuration without a result record fails.
- A pair whose selection record in force selects nothing has to show
  `cannot_run`: the newest result record of the pair decides and has to
  carry that status.
- A pair without a selection record in force has one configuration: the
  newest result record of the pair decides.

The selection record in force is the newest one of the model and project
whose session id is not later than the session id of the pair's newest
result record: the selection the pair's last session ran under. It is the
rule the closeness record below follows, for the same reason: a selection
written after the session (a `make configurations` screening or an interim
`MODEL=` run, which write into the shared `bench/results/selection/` and
never into a part's directory) was not in force when the session ran, so it
decides nothing for it. One rule covers old and new records alike and needs
no field of its own. A selection record newer than every result record of
the pair is reported as a `note` line naming its configurations, which the
check prints and does not count or fail on; once a later session writes a
result record of the pair, that selection is in force and a configuration it
names without a result record fails.

The status of a deciding record has to be `timed`, which the record check
holds to ten counted runs with median and spread, `cannot_meet_token_rule`,
`cannot_run` or `does_not_take_part`; a `dry` record decides nothing. A pair
without a record fails and is named.

A project named by `--must-be-timed` (plan step 32: asirl in a comparison)
has to show `timed`, and its closeness record is held to more than the
others': it has to be measured through the project itself, never through a
stand-in, so that the build check below applies; its verdict has to be
`pass`, so a record whose closeness could not be measured fails whatever the
kind; and it must not carry the flag that the verdict does not decide
participation. Every other clause is the one below.

The two halves of a timed record
--------------------------------

A `timed` record also fails when its machine state was not checked or names
a failure, or when the SHA-256 of its request set is not the one
`--requests-frozen` (`bench/requests/FROZEN.sha256`) holds for that model's
file. The check joins on the model name and never on the hash: two models
have byte-identical request sets, so a hash alone names no model.

For every deciding record that is `timed` or `cannot_meet_token_rule` the
check takes the closeness record the session rested on: the newest one of
the same model, project and configuration whose session id is not later than
the result record's. A closeness record measured after the session was not
in force when it ran (`make compare MODEL=<m>` writes one into the shared
`bench/results/closeness/` beside an older part comparison's result), so it
decides nothing for that result, and a result record that only later
closeness records follow has none. The selection record follows the same
rule, paired with the pair's newest result record (above).

The check fails when no such closeness record exists; when the hash of its
check set is not the one `--checksets-frozen` (`bench/checksets/FROZEN.sha256`)
holds for that model's file, joined on the model name as above; when it was
measured through the project itself and names another project version or
other model files than the result record; when its verdict is `fail` and the
record does not carry the flag that the configuration is taken as ax-k2-1
runs it (ONNX Runtime and Ollama carry it, llama.cpp, MLX and asirl do not);
and when its status is `not_measurable` and the model is of an encoder kind.
A record of generated text passes with the verdict `none`, and with the
status `not_measurable`, whose reason the record check requires: the case
plan steps 17 and 19 report.

Every failure names the model, the project and the configuration.

Per machine
-----------

Each measurement machine has its own result, selection and closeness
records, and a model meets the criterion only when it meets it on each
machine (spec, measurement protocol step 11; plan
`261116-2028-plan-asirl-m2-floor-m3-machine-and-apple9-variants-v1.md`, step
30). So the check runs once per machine that has result records under
`--results`, each run reading only that machine's records: the result
records, the selection record in force and the closeness record in force
are all chosen among the records of the one machine (`records.machine_of`,
under which a record without a machine id is the M2 Max's). A machine with
no result records is not a failure of the others. The output is one block
per machine, headed `machine <id>`, with its count, and the total last.
`--machine <id>` checks that one machine alone, and a machine named there
without records fails on every pair. A directory without any result record
is checked as the machine the check runs on.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from bench.harness import closeness, configurations, machine, manifest, protocol, records
from bench.harness.requests import ENCODER_KINDS

# The statuses a deciding record may carry.
DECIDING_STATUSES = (
    records.STATUS_TIMED,
    records.STATUS_CANNOT_MEET_TOKEN_RULE,
    records.STATUS_CANNOT_RUN,
    records.STATUS_DOES_NOT_TAKE_PART,
)
# The statuses whose figure rests on a closeness record.
STATUSES_WITH_CLOSENESS = (records.STATUS_TIMED, records.STATUS_CANNOT_MEET_TOKEN_RULE)

RESULTS_ROOT = "bench/results/baseline"
REQUESTS_FROZEN = "bench/requests/FROZEN.sha256"
CHECKSETS_FROZEN = "bench/checksets/FROZEN.sha256"


@dataclass(frozen=True)
class Finding:
    """One line of the check: a pair in one configuration, and whether it
    passed. `configuration` is None where no configuration applies, for a
    pair that ran nothing or has no record at all."""

    model: str
    project: str
    configuration: str | None
    passed: bool
    text: str
    # A note is printed and neither passes nor fails: a selection record
    # written after every session of the pair.
    note: bool = False

    def line(self) -> str:
        where = f"{self.model}  {self.project}  {self.configuration or '-'}"
        if self.note:
            return f"note    {where}  {self.text}"
        return f"ok      {where}  {self.text}" if self.passed else f"FAILED  {where}: {self.text}"


@dataclass(frozen=True)
class Inputs:
    """Where the check reads, and what it holds the records to."""

    results: Path
    selection: Path
    closeness: Path
    requests_frozen: Mapping[str, str]
    checksets_frozen: Mapping[str, str]
    projects: Sequence[str]
    must_be_timed: Sequence[str]
    # The one machine to check, or None for every machine with result records.
    machine: str | None = None
    # The machine a directory without result records is checked as.
    this_machine: Callable[[], str] = lambda: machine.identify().id


@dataclass(frozen=True)
class Block:
    """The findings of one machine; `machine` is None for the files under
    `--results` that are no result record and so name no machine."""

    machine: str | None
    findings: list[Finding]


def check_by_machine(models: Sequence[Mapping[str, Any]], inputs: Inputs) -> list[Block]:
    """Every finding over the given models, one block per machine (module
    header, "Per machine")."""
    unreadable: list[Finding] = []
    by_machine = _read_results(inputs.results, unreadable)
    if inputs.machine is not None:
        machines = [inputs.machine]
    else:
        machines = sorted(by_machine) or [inputs.this_machine()]
    blocks = [Block(None, unreadable)] if unreadable else []
    for machine_id in machines:
        by_pair = by_machine.get(machine_id, {})
        findings: list[Finding] = []
        for model in models:
            for project in inputs.projects:
                found = by_pair.get((model["name"], records.project_name(project)), [])
                findings.extend(_check_pair(model, project, found, inputs, machine_id))
        blocks.append(Block(machine_id, findings))
    return blocks


def check(models: Sequence[Mapping[str, Any]], inputs: Inputs) -> list[Finding]:
    """Every finding over the given models, failures and passes alike, the
    blocks of all machines in one list."""
    return [finding for block in check_by_machine(models, inputs) for finding in block.findings]


# --- Reading ---------------------------------------------------------------------


def _read_results(results: Path, findings: list[Finding]) -> dict[str, dict[tuple[str, str], list[dict]]]:
    """Every result record below `results`, keyed by machine, then by model
    and project. A file that fails the record check, the legacy rule of its
    machine among them, is a failure naming the file."""
    by_machine: dict[str, dict[tuple[str, str], list[dict]]] = {}
    for path in sorted(results.rglob("*.json")) if results.is_dir() else []:
        try:
            record = records.read(path)
            machine_id = records.machine_of(record)
        except (records.RecordError, OSError) as error:
            findings.append(Finding(str(path), "-", None, False, f"not a result record: {error}"))
            continue
        pair = (record["model"], records.project_name(record["project"]))
        by_machine.setdefault(machine_id, {}).setdefault(pair, []).append(record)
    return by_machine


def _files_of(directory: Path, project: str, suffix: str) -> list[Path]:
    """The files in `directory` named `<session id>-<project><suffix>`
    under any name the project has carried, so that a record written before a
    rename is found beside the newer ones (`records.PROJECT_ALIASES`)."""
    if not directory.is_dir():
        return []
    found = {path for spelling in records.project_spellings(project) for path in directory.glob(f"*-{spelling}{suffix}")}
    return sorted(found)


def _newest(found: Sequence[dict]) -> dict:
    return max(found, key=lambda record: record["session"]["id"])


def _read_selection(
    root: Path, model: Mapping[str, Any], project: str, findings: list[Finding], *, not_after: str | None, machine_id: str
) -> dict | None:
    """The selection record in force on the machine `machine_id`: the newest
    one of the pair and the machine whose session id is not later than
    `not_after`, the session id of the pair's newest result record there, or
    None where none exists or the pair has no result record. A selection
    record of the machine later than `not_after` is a note naming its
    configurations; a record of another machine is not read; a file that
    fails its check is named whatever its session."""
    found = []
    directory = root / model["dir"]
    for path in _files_of(directory, project, ".json"):
        try:
            record = configurations.read(path)
        except (configurations.SelectionRecordError, OSError) as error:
            findings.append(Finding(model["name"], project, None, False, f"not a selection record: {error}"))
            continue
        if record["model"] != model["name"] or records.project_name(record["project"]) != records.project_name(project):
            continue
        if records.machine_of(record) != machine_id:
            continue
        if not_after is not None and record["session"]["id"] <= not_after:
            found.append(record)
        else:
            selected = ", ".join(record["selected"]) or "nothing"
            findings.append(
                Finding(
                    model["name"], project, None, True,
                    f"the selection record of session {record['session']['id']} selects {selected} and is later "
                    f"than every result record of the pair, so it is not in force",
                    note=True,
                )
            )
    return _newest(found) if found else None


def _read_closeness(
    root: Path,
    model: Mapping[str, Any],
    project: str,
    configuration: str,
    findings: list[Finding],
    *,
    not_after: str,
    machine_id: str,
) -> dict | None:
    """The newest closeness record of the model, project, configuration and
    machine whose session id is not later than `not_after`, the result
    record's, or None where none exists. A file that fails its check is
    named whatever its session and machine."""
    found = []
    directory = root / model["dir"]
    for path in _files_of(directory, project, f"-{configuration}.json"):
        try:
            record = closeness.read(path)
        except (closeness.ClosenessError, OSError) as error:
            findings.append(Finding(model["name"], project, configuration, False, f"not a closeness record: {error}"))
            continue
        if (
            record["model"] == model["name"]
            and records.project_name(record["project"]) == records.project_name(project)
            and record["configuration"] == configuration
            and record["session"]["id"] <= not_after
            and records.machine_of(record) == machine_id
        ):
            found.append(record)
    return _newest(found) if found else None


# --- One pair ----------------------------------------------------------------------


def _check_pair(
    model: Mapping[str, Any], project: str, found: Sequence[dict], inputs: Inputs, machine_id: str
) -> list[Finding]:
    """One pair on one machine: `found` holds the pair's result records of
    that machine."""
    findings: list[Finding] = []
    name = model["name"]
    newest_session = _newest(found)["session"]["id"] if found else None
    selection = _read_selection(
        inputs.selection, model, project, findings, not_after=newest_session, machine_id=machine_id
    )

    if selection is None:
        if not found:
            findings.append(Finding(name, project, None, False, "no result record"))
            return findings
        deciding: list[tuple[str | None, dict]] = [(None, _newest(found))]
    elif not selection["selected"]:
        if not found:
            findings.append(Finding(name, project, None, False, "the selection record selects nothing and no result record shows cannot_run"))
            return findings
        record = _newest(found)
        if record["status"] != records.STATUS_CANNOT_RUN:
            findings.append(
                Finding(
                    name, project, record.get("configuration"), False,
                    f"the selection record selects nothing, so the pair has to show cannot_run; the newest record is {record['status']}",
                )
            )
            return findings
        deciding = [(None, record)]
    else:
        deciding = []
        for configuration in selection["selected"]:
            in_configuration = [record for record in found if record.get("configuration") == configuration]
            if not in_configuration:
                findings.append(Finding(name, project, configuration, False, "the selected configuration has no result record"))
                continue
            deciding.append((configuration, _newest(in_configuration)))

    for configuration, record in deciding:
        findings.extend(_check_record(model, project, configuration, record, inputs, machine_id))
    return findings


def _check_record(
    model: Mapping[str, Any], project: str, configuration: str | None, record: dict, inputs: Inputs, machine_id: str
) -> list[Finding]:
    """The deciding record of one configuration: its status, and for a timed
    one its machine state, its request set and its closeness record."""
    name = model["name"]
    status = record["status"]
    configuration = record.get("configuration", configuration)
    problems: list[str] = []

    if status not in DECIDING_STATUSES:
        problems.append(f"the status {status} decides nothing; one of {', '.join(DECIDING_STATUSES)} is needed")
    elif project in inputs.must_be_timed and status != records.STATUS_TIMED:
        problems.append(f"{project} has to be timed; the record is {status}")

    if status == records.STATUS_TIMED:
        machine = record["machine"]
        if not machine.get("checked"):
            problems.append("the machine state was recorded without being checked")
        elif machine.get("failures"):
            problems.append("the machine check failed: " + "; ".join(machine["failures"]))
        frozen = inputs.requests_frozen.get(f"{model['dir']}/requests.jsonl")
        if frozen is None:
            problems.append(f"FROZEN.sha256 names no request set for {name}")
        elif record["request_set"]["sha256"] != frozen:
            problems.append("the request set's SHA-256 is not the frozen one for the model")

    text = status
    # Closeness files that fail their check are findings of their own, beside
    # the pair's.
    findings: list[Finding] = []
    if status in STATUSES_WITH_CLOSENESS:
        close = _read_closeness(
            inputs.closeness,
            model,
            project,
            configuration,
            findings,
            not_after=record["session"]["id"],
            machine_id=machine_id,
        )
        if close is None:
            problems.append(f"no closeness record of the session or before it on {machine_id}")
        else:
            problems.extend(
                _closeness_problems(
                    model, project, record, close, inputs.checksets_frozen, timed=project in inputs.must_be_timed
                )
            )
            text += f"  closeness {close['status']}" + (f" {close['verdict']}" if close["verdict"] else "")

    if problems:
        findings.append(Finding(name, project, configuration, False, "; ".join(problems)))
    else:
        findings.append(Finding(name, project, configuration, True, text))
    return findings


def _closeness_problems(
    model: Mapping[str, Any], project: str, record: dict, close: dict, frozen: Mapping[str, str], *, timed: bool
) -> list[str]:
    """`timed` marks a project whose deciding record has to be timed, whose
    closeness record is held to the stricter clauses of the module header."""
    problems = []
    kind = model["kind"]
    key = f"{configurations.CHECKSET_DIRECTORY[kind]}/{model['dir']}.jsonl"
    expected = frozen.get(key)
    if expected is None:
        problems.append(f"FROZEN.sha256 names no check set {key}")
    elif close["check_set"]["sha256"] != expected:
        problems.append("the closeness record's check set is not the frozen one for the model")
    through = close["measured_through"]["project"]
    through_itself = records.project_name(through) == records.project_name(project)
    if timed and not through_itself:
        problems.append(f"the closeness record was measured through {through}, not through {project} itself")
    if close["status"] == closeness.STATUS_MEASURED and through_itself:
        if close["project_version"] != record["project_version"]:
            problems.append(
                f"the closeness record names the project version {close['project_version']}, "
                f"the result record {record['project_version']}"
            )
        if _files(close["model_files"]) != _files(record["model_files"]):
            problems.append("the closeness record names other model files than the result record")
    if timed:
        if close["verdict"] != closeness.VERDICT_PASS:
            problems.append(
                f"{project} has to pass the closeness test; the record is {close['status']}"
                + (f" with the verdict {close['verdict']}" if close["verdict"] else "")
            )
        if close["verdict_does_not_decide_participation"]:
            problems.append(f"the closeness record of {project} carries the flag that the verdict does not decide participation")
    elif close["verdict"] == closeness.VERDICT_FAIL and not close["verdict_does_not_decide_participation"]:
        problems.append("the closeness verdict is fail")
    if close["status"] == closeness.STATUS_NOT_MEASURABLE and kind in ENCODER_KINDS:
        problems.append(f"the closeness of an encoder kind could not be measured: {close['reason']}")
    return problems


def _files(model_files: Sequence[Mapping[str, str]]) -> list[tuple[str, str]]:
    return sorted((file["path"], file["sha256"]) for file in model_files)


# --- Command line ----------------------------------------------------------------


def main(arguments: Sequence[str] | None = None, *, this_machine: Callable[[], str] | None = None) -> int:
    """`this_machine` exists for the tests; it names the machine a directory
    without result records is checked as."""
    parser = argparse.ArgumentParser(
        prog="python3 -m bench.harness.baseline_check",
        description="Check that every pair of model and project has its deciding result record, "
        "timed under the protocol or excused, in the selected configuration and with its closeness record.",
    )
    parser.add_argument("--manifest", default="bench/models.toml", help="the model manifest")
    parser.add_argument("--results", default=RESULTS_ROOT, help="the directory of the result records")
    parser.add_argument("--selection", default=protocol.SELECTION_ROOT, help="the directory of the selection records")
    parser.add_argument("--closeness", default=configurations.CLOSENESS_ROOT, help="the directory of the closeness records")
    parser.add_argument("--requests-frozen", default=REQUESTS_FROZEN, help="the frozen request sets")
    parser.add_argument("--checksets-frozen", default=CHECKSETS_FROZEN, help="the frozen check sets")
    parser.add_argument(
        "--project",
        action="append",
        help=f"a project every model has to show a record for; may be given several times; "
        f"default: {', '.join(protocol.COMPARISON_PROJECTS)}",
    )
    parser.add_argument(
        "--must-be-timed",
        action="append",
        default=[],
        metavar="PROJECT",
        help="a project whose deciding record has to be timed; may be given several times; default: none",
    )
    chosen = parser.add_mutually_exclusive_group()
    chosen.add_argument("--model", help="one model, by its name or its directory name")
    chosen.add_argument("--part", choices=manifest.PARTS, help="every model of one part")
    parser.add_argument(
        "--machine",
        metavar="ID",
        help="check this machine alone, by its id (python3 -B -m bench.harness.machine --id); "
        "default: every machine with result records, each in its own block",
    )
    options = parser.parse_args(arguments)

    projects = options.project or list(protocol.COMPARISON_PROJECTS)
    unknown = [project for project in options.must_be_timed if project not in projects]
    if unknown:
        parser.error(f"--must-be-timed names a project that is not checked: {', '.join(unknown)}")
    try:
        models = manifest.load(options.manifest)
        if options.model:
            chosen_models = [models.model(options.model)]
        else:
            chosen_models = [model for model in models.models if options.part in (None, manifest.part_of(model))]
        inputs = Inputs(
            results=Path(options.results),
            selection=Path(options.selection),
            closeness=Path(options.closeness),
            requests_frozen=closeness.frozen_hashes(options.requests_frozen),
            checksets_frozen=closeness.frozen_hashes(options.checksets_frozen),
            projects=projects,
            must_be_timed=options.must_be_timed,
            machine=options.machine,
            **({} if this_machine is None else {"this_machine": this_machine}),
        )
    except OSError as error:
        print(f"error: {error.filename}: {error.strerror}", file=sys.stderr)
        return 1
    except (manifest.ManifestError, closeness.ClosenessError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    try:
        blocks = check_by_machine(chosen_models, inputs)
    except machine.MachineError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    total_passed = total_failed = 0
    for block in blocks:
        print("files that are no result record" if block.machine is None else f"machine {block.machine}")
        passed = failed = 0
        for finding in block.findings:
            if finding.note or finding.passed:
                print(finding.line())
                passed += 0 if finding.note else 1
            else:
                failed += 1
                print(finding.line(), file=sys.stderr)
        if block.machine is not None:
            print(f"machine {block.machine}: {passed} passed, {failed} failed")
        total_passed += passed
        total_failed += failed
    print(f"{total_passed} passed, {total_failed} failed")
    return 1 if total_failed else 0


if __name__ == "__main__":
    sys.exit(main())
