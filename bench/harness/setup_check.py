"""The setup check every measurement machine passes before a session.

    python3 -B -m bench.harness.setup_check [--commit <sha>]
    python3 -B -m bench.harness.setup_check --check bench/results/setup-check

The design is step 31 of the plan
`261116-2028-plan-asirl-m2-floor-m3-machine-and-apple9-variants-v1.md`
(`## Approach`, "The second measurement machine"). Both measurement machines
run the same commit, toolchains, Python environment, models, frozen request
sets, comparison projects and foreign archives (spec, measurement protocol
step 11; C8). The check reads each of them, writes one record naming the
machine and a verdict, and every session at the M3 Max starts with it. It
changes nothing outside its own record.

The checks
----------

Each check is independent of the others; one that cannot run fails with the
reason as its finding. The verdict is `pass` when every check passes.

    git                  HEAD and the state of the tree (below)
    rust                 `rustc --version` names the channel of rust-toolchain.toml
    xcode                `xcrun --show-sdk-version` is the SDK the newest build
                         record of every listed foreign project names, and the
                         macOS version is at least the list's deployment target
    venv                 every package of bench/harness/requirements.lock is
                         installed in bench/.venv at its locked version, and
                         nothing else is
    models               `python3 -B -m bench.tools.fetch_models --verify`, the
                         check behind `make verify-models`: the model files, the
                         ax_models root read in place, the Ollama digests, the
                         source pages
    frozen               bench/harness/frozen.py over every directory under
                         bench/ that holds a FROZEN.sha256
    comparison_projects  MLX, mlx-embeddings and mlx-lm in the venv at the
                         adapters' pins; llama.cpp's comparison install at the
                         list's commit by its stamp `install/.commit`, and its
                         runner built; the ONNX Runtime library at the adapter's
                         SHA-256, and its runner built; `ollama --version` 0.40.0
    foreign_archives     every file of the newest bundle record
                         (bench/tools/foreign_bundle.py) equal by size and
                         SHA-256 on disk, and the list the bundle was made under
    chip_class           the class the runtime reports through the runner's
                         `info` (`asirl_model_chip_class`, which takes the
                         class `asirl_device_chip_class` computes) equals the
                         class bench/harness/machine.py assigns this machine id
    disk                 at least 30 GiB free on the repository's volume, the
                         bar of the generative ladder and of the 9B's cache
    load                 the one-minute load average of the machine block is
                         under the machine check's bar `load_max` (3.0 by
                         default, `LOAD_MAX=<bar>`), the bar every timed run
                         starts behind (from plan step 34 on)

The machine block is the checked machine reading every timed run starts
behind (`bench/harness/machine.py`, `check`): it waits, for at most ten
minutes, for three consecutive readings under the bars, and carries the bars
with `checked: true` and the failures it found. The `load` check holds its
load reading to its bar, so a setup record no longer passes on a machine too
loaded to measure (on 2026-11-20, seven other agent sessions held the M3
Max's load at about 12). The power source and the GPU reading stay in the
block as they were read and do not decide the verdict.

The toolchains that are not pinned
----------------------------------

`go version` and `uv --version` are recorded in `toolchains` beside the
toolchains the checks hold (rustc against rust-toolchain.toml, the SDK
against the build records). They are recorded and not held, as the plan's
risk table states for versions no file pins: a difference between the two
machines is reported by reading the two records, and does not fail the
verdict. A tool that cannot be run is recorded with the reason.

The state of the tree
---------------------

`git status --porcelain` sorts every path that differs from HEAD into one of
four groups, and the record lists each:

- **tool state**: paths under `fusion-workbench/` and `.claude/`. These are
  the agent tooling's own files (the workbench's records and event log, the
  local agent settings), which no build reads and no measurement depends on.
  They are counted and not judged.
- **new records**: files under `bench/results/` that HEAD does not hold
  (untracked, or added to the index). A record is
  machine output, committed as the harness wrote it, and a session adds
  records before they are committed. They are listed and admitted.
- **rewritten records**: tracked files under `bench/results/` that differ
  from HEAD or are gone. A record is never rewritten; the check fails.
- **uncommitted**: every other path, each with its git status and the
  SHA-256 of the file on disk, so that the record says exactly which tree
  was checked.

`--commit <sha>` (`make setup-check COMMIT=<sha>`) is the form for a session
of record: HEAD has to be that commit and nothing may be uncommitted. Every
session at the M3 Max runs it with the commit the orchestrator names.
Without it the check passes over uncommitted paths and lists them: that is
the form for the build machine while a change is in flight, whose record
then names HEAD and every path the tree adds to it.

The record
----------

`bench/results/setup-check/<session id>.json`, written once:

    {
      "schema": 1, "kind": "setup_check", "date", "session": {"id"},
      "machine": the checked machine reading with its bars (bench/harness/machine.py),
      "toolchains": {"go": {"version", "reason"}, "uv": {"version", "reason"}},
      "chip_class": the class the runtime reports, null when it could not be read,
      "commit": HEAD, "required_commit": the --commit given, or null,
      "bundle": {"name", "sha256", "record"} of the newest bundle record, or null,
      "checks": [{"name", "status": "pass" | "fail", "finding", "details"}],
      "verdict": "pass" | "fail"
    }

`--check <dir>` holds every record there to this layout: the eleven checks
named once each in this order, the verdict following from them, a reported
chip class equal to the machine's wherever the chip-class check passed, a
checked machine block, the `load` check's status following from its load
and its bar, and both toolchains recorded. A record written before plan step
34 has the first ten checks, no `load` check and no `toolchains`; it is
admitted as it was written, and the check names it as older.
"""

from __future__ import annotations

import argparse
import json
import platform
import re
import shutil
import subprocess
import sys
import tomllib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from bench.harness import frozen, machine as machines, manifest, protocol
from bench.harness.adapters import asirl, mlx_enc, mlx_gen, ort
from bench.harness.adapters.base import AdapterContext
from bench.tools import foreign_bundle

SCHEMA = 1
KIND = "setup_check"
RECORDS = Path("bench/results/setup-check")
PASS = "pass"
FAIL = "fail"

TOOL_STATE_ROOTS = ("fusion-workbench/", ".claude/")
RESULTS_ROOT = "bench/results/"

LIST = Path("runtime/foreign-libraries.json")
TOOLCHAIN_FILE = Path("rust-toolchain.toml")
LOCK_FILE = Path("bench/harness/requirements.lock")
VENV_PYTHON = Path("bench/.venv/bin/python")
MANIFEST = Path("bench/models.toml")
REQUESTS = Path("bench/requests")
# The directories under bench/ that hold no frozen set of the project.
NOT_SCANNED_FOR_FROZEN = ("vendor", ".venv", ".uv-cache", "results")

# The version ax-k2-1 runs Ollama at on the reference machine (bench/README.md,
# "Ollama server"; the comments of bench/models.toml).
OLLAMA_VERSION = "0.40.0"
LLAMACPP_INSTALL = "install"
LLAMACPP_COMMIT_STAMP = ".commit"
LLAMACPP_RUNNER = Path("build/llamacpp/llamacpp-runner")
# The packages whose version is the comparison project MLX, and their pins.
MLX_PINS = {"mlx": mlx_enc.VERSION, "mlx-embeddings": mlx_enc.EMBEDDINGS_VERSION, "mlx-lm": mlx_gen.LM_VERSION}

# The model the chip-class check loads: the smallest embedder of the set.
CHIP_CLASS_MODEL = "all-MiniLM-L6-v2"

MINIMUM_FREE_GIB = 30

CHECK_NAMES = (
    "git",
    "rust",
    "xcode",
    "venv",
    "models",
    "frozen",
    "comparison_projects",
    "foreign_archives",
    "chip_class",
    "disk",
    "load",
)
# The checks of a record written before plan step 34, which has no `load`
# check and no `toolchains` (module header, `--check`).
OLDER_CHECK_NAMES = CHECK_NAMES[:-1]
OLDER = "written before plan step 34: no Go or uv version and no load check"

# The toolchains recorded and not held (module header).
TOOLCHAINS = {"go": ("go", "version"), "uv": ("uv", "--version")}

_LOCK_LINE = re.compile(r"([A-Za-z0-9][A-Za-z0-9._-]*)==([^\s\\;]+)")
_OLLAMA_VERSION = re.compile(r"version is (\S+)")

# The program the venv's interpreter runs to name its installed distributions.
_INSTALLED_PROGRAM = (
    "import importlib.metadata as m, json, sys;"
    "json.dump({d.metadata['Name']: d.version for d in m.distributions()}, sys.stdout)"
)


class SetupCheckError(RuntimeError):
    """A check could not read what it checks."""


@dataclass(frozen=True)
class Completed:
    returncode: int
    stdout: str
    stderr: str


@dataclass(frozen=True)
class Check:
    name: str
    passed: bool
    finding: str
    details: Mapping[str, Any] = field(default_factory=dict)

    def as_record(self) -> dict:
        return {"name": self.name, "status": PASS if self.passed else FAIL, "finding": self.finding, "details": dict(self.details)}


def run_command(arguments: Sequence[str], cwd: Path) -> Completed:
    try:
        completed = subprocess.run(list(arguments), cwd=cwd, capture_output=True, text=True, timeout=1800)
    except FileNotFoundError as error:
        raise SetupCheckError(f"{arguments[0]} is not installed") from error
    except (OSError, subprocess.TimeoutExpired) as error:
        raise SetupCheckError(f"{arguments[0]} could not be run: {error}") from error
    return Completed(completed.returncode, completed.stdout, completed.stderr)


def read_runtime_chip_class(root: Path) -> str:
    """The class the runtime reports: one load of CHIP_CLASS_MODEL through
    asirl's adapter, its `info`, and the unload."""
    models = manifest.load(root / MANIFEST)
    model = models.model(CHIP_CLASS_MODEL)
    request_set, _ = protocol.read_request_set(root / REQUESTS, model)
    adapter = asirl.create(AdapterContext(model=model, manifest=models, request_set=request_set, repository_root=root))
    adapter.load()
    try:
        info = adapter.info()
    finally:
        adapter.unload()
    return info.settings["chip_class"]


@dataclass
class Environment:
    """What the checks read, each replaceable by a test."""

    root: Path
    run: Callable[[Sequence[str]], Completed]
    machine_record: Callable[[], dict]
    runtime_chip_class: Callable[[], str]
    free_bytes: Callable[[Path], int]
    os_version: Callable[[], str]
    python: str = sys.executable

    @classmethod
    def of_this_machine(cls, root: Path) -> "Environment":
        return cls(
            root=root,
            run=lambda arguments: run_command(arguments, root),
            machine_record=lambda: machines.check().as_record(),
            runtime_chip_class=lambda: read_runtime_chip_class(root),
            free_bytes=lambda path: shutil.disk_usage(path).free,
            os_version=lambda: platform.mac_ver()[0],
        )

    def output(self, *arguments: str) -> str:
        """The standard output of a command that has to succeed."""
        completed = self.run(arguments)
        if completed.returncode != 0:
            raise SetupCheckError(f"{' '.join(arguments)} exited {completed.returncode}: {completed.stderr.strip()[:500]}")
        return completed.stdout

    def read_json(self, relative: Path | str) -> Any:
        path = self.root / relative
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise SetupCheckError(f"{relative} cannot be read as JSON: {error}") from error


# --- The checks ----------------------------------------------------------------------------


def parse_porcelain(text: str) -> list[tuple[str, str]]:
    """The (status, path) pairs of `git status --porcelain=v1 -z`; a rename
    or copy names its new path, and its old one is dropped."""
    entries: list[tuple[str, str]] = []
    fields = text.split("\0")
    index = 0
    while index < len(fields):
        item = fields[index]
        index += 1
        if not item:
            continue
        status, path = item[:2], item[3:]
        if status[0] in "RC":
            index += 1
        entries.append((status, path))
    return entries


def tree_state(environment: Environment, entries: Sequence[tuple[str, str]]) -> dict[str, list]:
    """The four groups of the module header, "The state of the tree"."""
    groups: dict[str, list] = {"tool_state": [], "new_records": [], "rewritten_records": [], "uncommitted": []}
    for status, path in entries:
        if path.startswith(TOOL_STATE_ROOTS):
            groups["tool_state"].append(path)
        elif path.startswith(RESULTS_ROOT):
            # Untracked, or added to the index and absent from HEAD: a new record.
            groups["new_records" if status == "??" or status[0] == "A" else "rewritten_records"].append(path)
        else:
            on_disk = environment.root / path
            groups["uncommitted"].append(
                {"status": status, "path": path, "sha256": frozen.sha256_of(on_disk) if on_disk.is_file() else None}
            )
    return groups


def check_git(environment: Environment, required_commit: str | None) -> Check:
    head = environment.output("git", "rev-parse", "HEAD").strip()
    entries = parse_porcelain(environment.output("git", "status", "--porcelain=v1", "-z", "--untracked-files=all"))
    groups = tree_state(environment, entries)
    details: dict[str, Any] = {
        "head": head,
        "required_commit": required_commit,
        "tool_state": len(groups["tool_state"]),
        "new_records": groups["new_records"],
        "rewritten_records": groups["rewritten_records"],
        "uncommitted": groups["uncommitted"],
    }
    problems: list[str] = []
    if groups["rewritten_records"]:
        problems.append(f"{len(groups['rewritten_records'])} committed record(s) changed or removed, the first {groups['rewritten_records'][0]}")
    if required_commit is not None:
        resolved = environment.output("git", "rev-parse", "--verify", f"{required_commit}^{{commit}}").strip()
        details["required_commit"] = resolved
        if resolved != head:
            problems.append(f"HEAD is {head}, the session requires {resolved}")
        if groups["uncommitted"]:
            problems.append(f"{len(groups['uncommitted'])} uncommitted path(s), the first {groups['uncommitted'][0]['path']}")
    summary = (
        f"HEAD {head[:12]}; {len(groups['uncommitted'])} uncommitted path(s), "
        f"{len(groups['new_records'])} new record(s), {len(groups['tool_state'])} tool-state path(s) not judged"
    )
    if problems:
        return Check("git", False, f"{summary}: " + "; ".join(problems), details)
    if required_commit is None and groups["uncommitted"]:
        summary += "; no commit was required, so the uncommitted paths are listed and admitted"
    return Check("git", True, summary, details)


def check_rust(environment: Environment) -> Check:
    try:
        channel = tomllib.loads((environment.root / TOOLCHAIN_FILE).read_text(encoding="utf-8"))["toolchain"]["channel"]
    except (OSError, ValueError, KeyError) as error:
        raise SetupCheckError(f"{TOOLCHAIN_FILE} names no channel: {error}") from error
    version = environment.output("rustc", "--version").strip()
    found = version.split()[1] if len(version.split()) > 1 else ""
    return Check("rust", found == channel, f"{version}; {TOOLCHAIN_FILE} pins {channel}", {"rustc": version, "channel": channel})


def version_tuple(text: str) -> tuple[int, ...]:
    try:
        return tuple(int(part) for part in text.split("."))
    except ValueError as error:
        raise SetupCheckError(f"{text!r} is not a version") from error


def newest_build_records(environment: Environment) -> list[tuple[str, Path, dict]]:
    """The newest built record of every listed project, with its project's name."""
    found = []
    for project in environment.read_json(LIST)["projects"]:
        try:
            path, record = foreign_bundle.newest_built_record(environment.root / project["build_records"])
        except foreign_bundle.BundleError as error:
            raise SetupCheckError(str(error)) from error
        found.append((project["name"], path, record))
    return found


def check_xcode(environment: Environment) -> Check:
    sdk = environment.output("xcrun", "--show-sdk-version").strip()
    expected = {name: record.get("toolchain", {}).get("sdk") for name, _, record in newest_build_records(environment)}
    deployment_target = environment.read_json(LIST)["deployment_target"]
    macos = environment.os_version()
    problems = [f"the SDK is {sdk}, the build record of {name} names {value}" for name, value in expected.items() if value != sdk]
    if version_tuple(macos) < version_tuple(deployment_target):
        problems.append(f"macOS {macos} is below the deployment target {deployment_target}")
    finding = f"SDK {sdk}, macOS {macos}; the build records name SDK {', '.join(sorted({str(v) for v in expected.values()}))}, the list targets macOS {deployment_target}"
    if problems:
        finding += ": " + "; ".join(problems)
    return Check("xcode", not problems, finding, {"sdk": sdk, "macos": macos, "build_record_sdks": expected, "deployment_target": deployment_target})


def normalised(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def locked_packages(text: str) -> dict[str, str]:
    """The `name==version` lines of the lock file, by normalised name."""
    found = {}
    for line in text.splitlines():
        match = _LOCK_LINE.match(line)
        if match:
            found[normalised(match.group(1))] = match.group(2)
    return found


class _Installed:
    """The venv's installed distributions, read once per run."""

    def __init__(self) -> None:
        self._value: dict[str, str] | None = None

    def __call__(self, environment: Environment) -> dict[str, str]:
        if self._value is None:
            python = environment.root / VENV_PYTHON
            if not python.is_file():
                raise SetupCheckError(f"{VENV_PYTHON} is missing; build it with make venv")
            reply = environment.output(str(python), "-I", "-c", _INSTALLED_PROGRAM)
            try:
                self._value = {normalised(name): version for name, version in json.loads(reply).items()}
            except ValueError as error:
                raise SetupCheckError(f"{VENV_PYTHON} did not name its packages: {error}") from error
        return self._value


def check_venv(environment: Environment, installed: _Installed) -> Check:
    try:
        locked = locked_packages((environment.root / LOCK_FILE).read_text(encoding="utf-8"))
    except OSError as error:
        raise SetupCheckError(f"{LOCK_FILE} cannot be read: {error.strerror}") from error
    if not locked:
        raise SetupCheckError(f"{LOCK_FILE} names no package")
    present = installed(environment)
    missing = sorted(name for name in locked if name not in present)
    other = sorted(f"{name} {present[name]} (locked {locked[name]})" for name in locked if name in present and present[name] != locked[name])
    extra = sorted(name for name in present if name not in locked)
    problems = []
    if missing:
        problems.append(f"{len(missing)} locked package(s) missing: {', '.join(missing[:10])}")
    if other:
        problems.append(f"{len(other)} at another version: {', '.join(other[:10])}")
    if extra:
        problems.append(f"{len(extra)} not in the lock: {', '.join(extra[:10])}")
    finding = f"{len(locked)} locked package(s), {len(present)} installed"
    if problems:
        finding += ": " + "; ".join(problems)
    return Check("venv", not problems, finding, {"locked": len(locked), "installed": len(present), "missing": missing, "other_version": other, "not_locked": extra})


def check_models(environment: Environment) -> Check:
    completed = environment.run([environment.python, "-B", "-m", "bench.tools.fetch_models", "--verify"])
    lines = [line for line in completed.stdout.splitlines() if line.strip()]
    failures = [line for line in completed.stderr.splitlines() if line.strip()]
    finding = lines[-1] if lines else "no output"
    if completed.returncode != 0:
        finding = f"exit {completed.returncode}: " + (failures[0] if failures else finding)
    return Check("models", completed.returncode == 0, finding, {"exit": completed.returncode, "summary": finding, "failures": failures[:20]})


def frozen_directories(root: Path) -> list[Path]:
    bench = root / "bench"
    found = []
    for path in sorted(bench.rglob(frozen.FROZEN_FILE)):
        parts = path.relative_to(bench).parts
        if parts[0] not in NOT_SCANNED_FOR_FROZEN:
            found.append(path.parent)
    return found


def check_frozen(environment: Environment) -> Check:
    directories = frozen_directories(environment.root)
    if not directories:
        return Check("frozen", False, f"no {frozen.FROZEN_FILE} under bench/", {})
    results = {}
    problems: list[str] = []
    for directory in directories:
        passed, found = frozen.check_directory(directory)
        name = directory.relative_to(environment.root).as_posix()
        results[name] = {"passed": passed, "problems": found[:20]}
        problems.extend(found)
    finding = "; ".join(f"{name}: {value['passed']} frozen file(s) match" for name, value in results.items())
    if problems:
        finding += f"; {len(problems)} problem(s), the first: {problems[0]}"
    return Check("frozen", not problems, finding, results)


def check_comparison_projects(environment: Environment, installed: _Installed) -> Check:
    root = environment.root
    details: dict[str, Any] = {}
    problems: list[str] = []

    present = installed(environment)
    details["mlx"] = {name: present.get(name) for name in MLX_PINS}
    problems.extend(f"{name} is {present.get(name)} in the venv, pinned {pin}" for name, pin in MLX_PINS.items() if present.get(name) != pin)

    llamacpp = next(project for project in environment.read_json(LIST)["projects"] if project["name"] == "llama.cpp")
    stamp_path = root / llamacpp["checkout"] / LLAMACPP_INSTALL / LLAMACPP_COMMIT_STAMP
    stamp = stamp_path.read_text(encoding="utf-8").strip() if stamp_path.is_file() else None
    runner_built = (root / LLAMACPP_RUNNER).is_file()
    details["llamacpp"] = {"stamp": stamp, "commit": llamacpp["commit"], "runner": runner_built}
    if stamp != llamacpp["commit"]:
        problems.append(f"llama.cpp's comparison install names {stamp}, the list pins {llamacpp['commit']}")
    if not runner_built:
        problems.append(f"{LLAMACPP_RUNNER} is missing")

    library = root / ort.LIBRARY
    library_sha256 = frozen.sha256_of(library) if library.is_file() else None
    ort_runner = (root / ort.RUNNER).is_file()
    details["ort"] = {"library_sha256": library_sha256, "pinned": ort.LIBRARY_SHA256, "version": ort.LIBRARY_VERSION, "runner": ort_runner}
    if library_sha256 != ort.LIBRARY_SHA256:
        problems.append(f"{ort.LIBRARY} has the SHA-256 {library_sha256}, pinned {ort.LIBRARY_SHA256}")
    if not ort_runner:
        problems.append(f"{ort.RUNNER} is missing")

    completed = environment.run(["ollama", "--version"])
    versions = _OLLAMA_VERSION.findall(completed.stdout + completed.stderr)
    details["ollama"] = {"versions": versions, "pinned": OLLAMA_VERSION}
    if not versions or any(version != OLLAMA_VERSION for version in versions):
        problems.append(f"ollama --version names {', '.join(versions) or 'no version'}, pinned {OLLAMA_VERSION}")

    finding = (
        f"mlx {details['mlx']['mlx']}, mlx-embeddings {details['mlx']['mlx-embeddings']}, mlx-lm {details['mlx']['mlx-lm']}; "
        f"llama.cpp install at {str(stamp)[:12]}; ONNX Runtime {ort.LIBRARY_VERSION} library {str(library_sha256)[:12]}; "
        f"ollama {', '.join(sorted(set(versions))) or 'none'}"
    )
    if problems:
        finding += ": " + "; ".join(problems)
    return Check("comparison_projects", not problems, finding, details)


def check_foreign_archives(environment: Environment) -> tuple[Check, dict | None]:
    try:
        newest = foreign_bundle.newest_bundle_record(environment.root)
    except foreign_bundle.BundleError as error:
        raise SetupCheckError(str(error)) from error
    if newest is None:
        return Check("foreign_archives", False, f"no bundle record under {foreign_bundle.RECORDS}; make it with make foreign-bundle", {}), None
    path, record = newest
    reference = {"name": record["bundle"]["name"], "sha256": record["bundle"]["sha256"], "record": path.relative_to(environment.root).as_posix()}
    problems = foreign_bundle.tree_differences(environment.root, record)
    finding = f"{len(record['files'])} file(s) of {reference['name']} ({reference['record']})"
    finding += f": {len(problems)} differ, the first: {problems[0]}" if problems else " equal on disk"
    return Check("foreign_archives", not problems, finding, {**reference, "files": len(record["files"]), "problems": problems[:20]}), reference


def check_chip_class(environment: Environment, identifier: str) -> tuple[Check, str | None]:
    reported = environment.runtime_chip_class()
    expected = machines.chip_class_of(identifier)
    details = {"reported": reported, "machine": identifier, "expected": expected}
    if expected is None:
        return Check("chip_class", False, f"the runtime reports {reported}; {identifier} is not a measurement machine", details), reported
    return Check("chip_class", reported == expected, f"the runtime reports {reported}; {identifier} measures the class {expected}", details), reported


def check_disk(environment: Environment) -> Check:
    free = environment.free_bytes(environment.root)
    gib = free / machines.GIB
    return Check("disk", gib >= MINIMUM_FREE_GIB, f"{gib:.0f} GiB free, at least {MINIMUM_FREE_GIB} required", {"free_bytes": free, "minimum_gib": MINIMUM_FREE_GIB})


def check_load(machine_record: Mapping[str, Any]) -> Check:
    load = machine_record.get("load_average_1m")
    bar = machine_record.get("load_max")
    details = {
        "load_average_1m": load,
        "load_max": bar,
        "checked": machine_record.get("checked"),
        "machine_failures": list(machine_record.get("failures") or []),
    }
    if not isinstance(load, (int, float)) or not isinstance(bar, (int, float)):
        return Check("load", False, "the machine block carries no load reading and bar", details)
    # The machine check's own rule: a reading passes when it is under the bar.
    passed = load < bar
    finding = f"one-minute load average {load:.2f}, the machine check's bar {bar}"
    if not passed:
        finding += ": not under the bar; stop every other workload on the machine, agent sessions included, and run the check again"
    return Check("load", passed, finding, details)


def toolchain_versions(environment: Environment) -> dict[str, dict]:
    """The versions of the toolchains recorded and not held (module header)."""
    versions = {}
    for name, arguments in TOOLCHAINS.items():
        try:
            completed = environment.run(arguments)
        except SetupCheckError as error:
            versions[name] = {"version": None, "reason": str(error)}
            continue
        line = (completed.stdout.strip() or completed.stderr.strip()).splitlines()
        if completed.returncode != 0 or not line:
            versions[name] = {"version": None, "reason": f"{' '.join(arguments)} exited {completed.returncode}: {completed.stderr.strip()[:200]}"}
        else:
            versions[name] = {"version": line[0], "reason": None}
    return versions


def guarded(name: str, function: Callable[[], Any]) -> Any:
    """Run one check; a check that cannot read what it checks fails with the reason."""
    try:
        return function()
    except Exception as error:  # noqa: BLE001 - every failure of one check is that check's finding
        return Check(name, False, f"could not be checked: {error}", {"error": repr(error)})


def run_checks(environment: Environment, required_commit: str | None, started: datetime) -> dict:
    """Run every check and return the record."""
    machine_record = environment.machine_record()
    installed = _Installed()
    checks: list[Check] = [
        guarded("git", lambda: check_git(environment, required_commit)),
        guarded("rust", lambda: check_rust(environment)),
        guarded("xcode", lambda: check_xcode(environment)),
        guarded("venv", lambda: check_venv(environment, installed)),
        guarded("models", lambda: check_models(environment)),
        guarded("frozen", lambda: check_frozen(environment)),
        guarded("comparison_projects", lambda: check_comparison_projects(environment, installed)),
    ]
    foreign = guarded("foreign_archives", lambda: check_foreign_archives(environment))
    bundle = None
    if isinstance(foreign, tuple):
        foreign, bundle = foreign
    checks.append(foreign)
    chip = guarded("chip_class", lambda: check_chip_class(environment, machine_record["id"]))
    chip_class = None
    if isinstance(chip, tuple):
        chip, chip_class = chip
    checks.append(chip)
    checks.append(guarded("disk", lambda: check_disk(environment)))
    checks.append(guarded("load", lambda: check_load(machine_record)))
    git = next(check for check in checks if check.name == "git")
    return {
        "schema": SCHEMA,
        "kind": KIND,
        "date": protocol.iso_date(started),
        "session": {"id": protocol.session_id(started)},
        "machine": machine_record,
        "toolchains": toolchain_versions(environment),
        "chip_class": chip_class,
        "commit": git.details.get("head"),
        "required_commit": git.details.get("required_commit", required_commit),
        "bundle": bundle,
        "checks": [check.as_record() for check in checks],
        "verdict": PASS if all(check.passed for check in checks) else FAIL,
    }


def write_record(root: Path, record: Mapping[str, Any]) -> Path:
    path = root / RECORDS / f"{record['session']['id']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    return path


# --- Checking the records ------------------------------------------------------------------


def record_problems(record: Any) -> list[str]:
    """How a record departs from the layout of the module header."""
    if not isinstance(record, dict):
        return ["not a JSON object"]
    problems = []
    if record.get("schema") != SCHEMA or record.get("kind") != KIND:
        problems.append(f"schema {record.get('schema')!r} and kind {record.get('kind')!r}, not {SCHEMA} and {KIND}")
    machine = record.get("machine")
    if not isinstance(machine, dict) or not isinstance(machine.get("id"), str):
        problems.append("the machine block names no id")
        machine = {}
    checks = record.get("checks")
    names = [check.get("name") if isinstance(check, dict) else None for check in checks] if isinstance(checks, list) else None
    older = is_older(record)
    if names != list(CHECK_NAMES) and not older:
        problems.append(f"the checks are not {', '.join(CHECK_NAMES)}, once each in this order")
        return problems
    statuses = {check["name"]: check.get("status") for check in checks}
    if any(status not in (PASS, FAIL) for status in statuses.values()):
        problems.append("a check's status is neither pass nor fail")
    expected_verdict = PASS if all(status == PASS for status in statuses.values()) else FAIL
    if record.get("verdict") != expected_verdict:
        problems.append(f"the verdict is {record.get('verdict')!r}, the checks give {expected_verdict}")
    if statuses.get("chip_class") == PASS and record.get("chip_class") != machines.chip_class_of(machine.get("id", "")):
        problems.append(f"the chip class {record.get('chip_class')!r} is not the class of {machine.get('id')}")
    if statuses.get("foreign_archives") == PASS and not isinstance(record.get("bundle"), dict):
        problems.append("the foreign archives passed and the record names no bundle")
    if not older:
        problems.extend(current_layout_problems(record, machine, statuses))
    return problems


def is_older(record: Mapping[str, Any]) -> bool:
    """Whether a record has the layout of one written before plan step 34:
    the first ten checks, and no toolchains."""
    checks = record.get("checks")
    if not isinstance(checks, list) or "toolchains" in record:
        return False
    return [check.get("name") if isinstance(check, dict) else None for check in checks] == list(OLDER_CHECK_NAMES)


def current_layout_problems(record: Mapping[str, Any], machine: Mapping[str, Any], statuses: Mapping[str, Any]) -> list[str]:
    """What a record written from plan step 34 on carries beyond the older
    layout: the checked machine reading, the load check and the toolchains."""
    problems = []
    if machine.get("checked") is not True:
        problems.append("the machine block is not the checked machine reading")
    load, bar = machine.get("load_average_1m"), machine.get("load_max")
    if isinstance(load, (int, float)) and isinstance(bar, (int, float)):
        expected = PASS if load < bar else FAIL
        if statuses.get("load") != expected:
            problems.append(f"the load check is {statuses.get('load')!r}; a load of {load} against the bar {bar} gives {expected}")
    elif statuses.get("load") == PASS:
        problems.append("the load check passed without a load reading and a bar in the machine block")
    toolchains = record.get("toolchains")
    if not isinstance(toolchains, dict) or sorted(toolchains) != sorted(TOOLCHAINS):
        problems.append(f"toolchains does not record {', '.join(TOOLCHAINS)}")
    else:
        for name, entry in toolchains.items():
            if not isinstance(entry, dict) or not (isinstance(entry.get("version"), str) or isinstance(entry.get("reason"), str)):
                problems.append(f"toolchains.{name} names neither a version nor the reason it has none")
    return problems


def check_records(directory: Path, older: list[Path] | None = None) -> tuple[int, list[str]]:
    """Check every record in `directory`; the paths of the records of the
    older layout are appended to `older` where it is given."""
    paths = sorted(directory.glob("*.json"))
    if not paths:
        return 0, [f"{directory}: no setup-check record"]
    problems = []
    for path in paths:
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            problems.append(f"{path}: cannot be read: {error}")
            continue
        found = record_problems(record)
        problems.extend(f"{path}: {problem}" for problem in found)
        if not found and older is not None and is_older(record):
            older.append(path)
    return len(paths), problems


def main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -B -m bench.harness.setup_check",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--commit", metavar="SHA", help="the commit a session of record requires, with nothing uncommitted")
    group.add_argument("--check", metavar="DIRECTORY", type=Path, help="check the setup-check records in a directory")
    options = parser.parse_args(arguments)
    if options.check is not None:
        older: list[Path] = []
        count, problems = check_records(options.check, older)
        for problem in problems:
            print(f"FAILED  {problem}", file=sys.stderr)
        if problems:
            return 1
        for path in older:
            print(f"older   {path}: {OLDER}")
        print(f"{options.check}: ok, {count} setup-check record(s), {len(older)} of them older")
        return 0

    root = Path.cwd()
    record = run_checks(Environment.of_this_machine(root), options.commit, datetime.now(timezone.utc))
    path = write_record(root, record)
    for check in record["checks"]:
        print(f"{check['status']:4}  {check['name']}: {check['finding']}")
    for name, entry in record["toolchains"].items():
        print(f"      {name}: {entry['version'] or entry['reason']} (recorded, not held)")
    print(f"{record['verdict']}: {record['machine']['id']}, chip class {record['chip_class']}, record {path.relative_to(root)}")
    return 0 if record["verdict"] == PASS else 1


if __name__ == "__main__":
    sys.exit(main())
