"""The own-code audit of the runtime, run by `make audit-own-code`.

    python3 -B runtime/audit_own_code.py

CLAUDE.md rules that the shipped runtime contains code written in this project,
Apple's system libraries and frameworks, and the static archives of exactly the
foreign projects `runtime/foreign-libraries.json` lists at their pinned
commits, and that asirl's own code references none of the symbols that list
forbids. The audit checks the three places where something else could enter
the build:

1. The workspace holds no external package. `cargo tree` over every edge of the
   workspace names the workspace's own packages and nothing else, and
   `Cargo.lock` lists the same packages and no other.
2. The link line names only what is admitted. The audit links the one program
   the workspace builds (the mapped-buffer probe) with `--print link-args` and
   reads the linker's command: every `-framework` lies in the SDK's
   frameworks; every `-l` resolves, through the `-L` directories in order and
   then the SDK, to a library of the SDK, an archive the build wrote under
   `target/`, or an archive the list names, found in the list's build
   directory for its project; and every object, archive and search path lies
   under `target/`, the Rust toolchain, the SDK or a listed build directory.
   The `native-static-libs` line of the static library, which the C and Go
   consumers link, is held to the same rule, except that it carries no search
   path, so a listed archive is admitted there by its name.
3. asirl's own objects reference no forbidden symbol. `nm -u` over the
   archives of the link line that the workspace compiled (the runtime's rlib,
   which holds its Rust codegen units and the Objective-C host object, and any
   archive the build wrote under `target/`; never a foreign archive) names
   none of the list's `forbidden_symbols`.
4. The own build settings name the list's targets (spec C8). The
   `MACOSX_DEPLOYMENT_TARGET` of `.cargo/config.toml` and every
   `-mmacosx-version-min=` in the `Makefile` and in `go/asirl/*.go` equal the
   list's `deployment_target`, so the list stays the one value of the target.
   The `target-cpu` of `.cargo/config.toml`'s rustflags and the `CPU_TARGET`
   that `runtime/build.rs` passes to clang are equal and among the list's
   `cpu_targets`; and none of `.cargo/config.toml`, `runtime/build.rs`, the
   `Makefile` and `go/asirl/*.go` names the build machine as a CPU target
   (`-mcpu`, `-march`, `-mtune` or `target-cpu` set to `native`).
5. Every foreign build names an admitted CPU target (spec C8, C10.2). For each
   project of the list, the newest record with status `built` under its
   `build_records` (by the session id that names it) carries a `cpu_target`
   whose `target` is among the list's `cpu_targets`, which names `native` in
   none of its `flags` and, where it counts them, in none of its compile
   units (`native` 0), and a `deployment_target` equal to the list's. A
   project without such a record, and a record without `cpu_target`, fail,
   naming the record.

The list itself is read first. Each project and each of its components (what
the project's build fetches and compiles into the listed archives, header-only
code among it) must have its licence text at its `licence_file`, naming its
pin in the first line: the commit, or for a component fetched as a release
archive, which carries no commit, the archive's SHA-256; code vendored in
another component's tree is pinned by that tree's commit. A component without
archives of its own names in `compiled_into` the listed archives of its
project that hold its code.

Standard library only. Exit status 0 when every check passes, 1 otherwise, 2
when a command the audit needs could not be run or the list cannot be read.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FOREIGN_LIST = ROOT / "runtime" / "foreign-libraries.json"
# rustc prints the linker command only when it links, which a fresh artifact
# does not, so the audit links in a target directory of its own.
TARGET_DIR = ROOT / "target" / "audit"
EXAMPLE = "mapped_buffer_probe"
LINKED_EXTENSIONS = (".o", ".rlib", ".a", ".dylib", ".tbd")
# What `-lname` can resolve to, in the order ld64 prefers within a directory.
LIBRARY_FORMS = ("lib{}.tbd", "lib{}.dylib", "lib{}.a")
# Linker options whose next token is a value and never a file of the link.
OPTIONS_WITH_VALUE = {"-arch", "-o", "-target", "-isysroot"}


class AuditError(RuntimeError):
    """A command the audit needs did not run, or the list is unreadable."""


def run(*command: str) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=False)
    except OSError as error:
        raise AuditError(f"{command[0]} could not be run: {error}") from error


def run_or_fail(*command: str) -> str:
    completed = run(*command)
    if completed.returncode != 0:
        raise AuditError(f"{' '.join(command)} exited {completed.returncode}:\n{completed.stderr}")
    return completed.stdout


def fresh_link(*cargo_arguments: str, print_what: str) -> subprocess.CompletedProcess:
    """Runs `cargo rustc` in the audit's target directory after removing the
    package's artifacts there, so that rustc links and prints what is asked."""
    run_or_fail("cargo", "clean", "-p", "asirl", "--release", "--offline", "--target-dir", str(TARGET_DIR))
    completed = run("cargo", "rustc", "-p", "asirl", "--release", "--offline", "--target-dir", str(TARGET_DIR), *cargo_arguments, "--", "--print", print_what)
    if completed.returncode != 0:
        raise AuditError(f"cargo rustc --print {print_what} exited {completed.returncode}:\n{completed.stderr}")
    return completed


# --- The list of admitted foreign archives --------------------------------------------


@dataclass
class ForeignList:
    """What `runtime/foreign-libraries.json` admits, in the form the checks use."""

    # Archive file name (`libmlx.a`) to the resolved build directory it must
    # be found in, and to the project that ships it.
    archives: dict[str, Path] = field(default_factory=dict)
    projects_of: dict[str, str] = field(default_factory=dict)
    # Symbol name without the Mach-O underscore to the criterion it serves.
    forbidden: dict[str, str] = field(default_factory=dict)
    # The macOS version and the admitted CPU targets of the shipped build.
    deployment_target: str | None = None
    cpu_targets: list[str] = field(default_factory=list)
    # Project name to the resolved directory of its build records.
    build_records: dict[str, Path | None] = field(default_factory=dict)

    @property
    def build_dirs(self) -> list[Path]:
        return sorted(set(self.archives.values()))


def load_foreign_list(path: Path, root: Path, findings: list[str]) -> ForeignList:
    """Reads the list. A licence file that is missing or does not name its
    commit in its first line is a finding; a list that cannot be read is an
    error."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        listed = ForeignList()
        for project in data["projects"]:
            build_dir = (root / project["build_dir"]).resolve()
            # A project without `build_records` is the fifth check's finding.
            listed.build_records[project["name"]] = (root / project["build_records"]).resolve() if project.get("build_records") else None
            entries = [project, *project.get("components", [])]
            for entry in entries:
                check_licence(entry, root, findings)
                for archive in entry["archives"]:
                    if archive in listed.archives:
                        raise AuditError(f"{path.name} lists {archive} twice")
                    listed.archives[archive] = build_dir
                    listed.projects_of[archive] = entry["name"]
            check_compiled_into(entries, findings)
        for symbol, reason in data["forbidden_symbols"].items():
            listed.forbidden[symbol] = reason["criterion"]
        listed.deployment_target = data.get("deployment_target")
        listed.cpu_targets = list(data.get("cpu_targets", []))
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise AuditError(f"{path} cannot be read as the list of foreign libraries: {error!r}") from error
    return listed


def pin_of(entry: dict) -> tuple[str, str] | None:
    """The pin a licence's first line must name, with its kind: the commit of
    a git checkout, else the SHA-256 of the release archive the build
    fetched. None when the entry carries neither."""
    if entry.get("commit"):
        return "commit", entry["commit"]
    if entry.get("archive_sha256"):
        return "archive SHA-256", entry["archive_sha256"]
    return None


def check_licence(entry: dict, root: Path, findings: list[str]) -> None:
    pin = pin_of(entry)
    if pin is None:
        findings.append(f"{entry['name']}: the list names neither a commit nor an archive_sha256 to pin it")
        return
    licence = root / entry["licence_file"]
    if not licence.is_file():
        findings.append(f"{entry['name']}: the licence text {entry['licence_file']} is missing")
        return
    with licence.open(encoding="utf-8") as handle:
        first_line = handle.readline()
    kind, value = pin
    if value not in first_line:
        findings.append(f"{entry['name']}: the first line of {entry['licence_file']} does not name the pinned {kind} {value}")


def check_compiled_into(entries: list[dict], findings: list[str]) -> None:
    """A component without archives of its own (header-only code) must name
    the archives of its project its code is compiled into, so that every
    licensed entry reaches a linked archive."""
    archives = {archive for entry in entries for archive in entry["archives"]}
    for entry in entries:
        compiled_into = entry.get("compiled_into", [])
        if not entry["archives"] and not compiled_into:
            findings.append(f"{entry['name']}: the list names neither archives nor compiled_into for it")
        for archive in compiled_into:
            if archive not in archives:
                findings.append(f"{entry['name']}: compiled_into names {archive}, which its project does not list")


# --- Check 1: no external package ------------------------------------------------


def workspace_packages(tree_output: str) -> set[str]:
    """The package names `cargo tree --prefix none` prints, one per line."""
    return {line.split(" ", 1)[0] for line in tree_output.splitlines() if line.strip()}


def lock_packages(lock_text: str) -> set[str]:
    return set(re.findall(r'^name = "([^"]+)"', lock_text, flags=re.MULTILINE))


def check_packages(findings: list[str]) -> None:
    metadata = json.loads(run_or_fail("cargo", "metadata", "--no-deps", "--format-version", "1", "--offline"))
    members = {package["name"] for package in metadata["packages"]}
    tree = workspace_packages(run_or_fail("cargo", "tree", "--workspace", "--edges", "all", "--prefix", "none", "--offline"))
    external = tree - members
    if external:
        findings.append(f"packages outside the workspace in the dependency tree: {', '.join(sorted(external))}")
    lock_path = ROOT / "Cargo.lock"
    if lock_path.exists():
        locked = lock_packages(lock_path.read_text(encoding="utf-8")) - members
        if locked:
            findings.append(f"packages outside the workspace in Cargo.lock: {', '.join(sorted(locked))}")
    else:
        findings.append("Cargo.lock is missing; run `cargo build` first")
    print(f"workspace packages: {', '.join(sorted(members))}; dependency tree: {', '.join(sorted(tree))}")


# --- Check 2: the link line ----------------------------------------------------------


def linker_tokens(link_args_output: str) -> list[str]:
    """The tokens of the linker command rustc printed, without the environment
    rustc prefixes it with."""
    for line in link_args_output.splitlines():
        tokens = shlex.split(line)
        if not tokens or not any(token.endswith(LINKED_EXTENSIONS) for token in tokens):
            continue
        # `env -u VAR ... KEY=VALUE ... "cc" ...`: skip to the linker.
        index = 0
        if tokens[0] == "env":
            index = 1
            while index < len(tokens) and (tokens[index] == "-u" or "=" in tokens[index] or tokens[index - 1] == "-u"):
                index += 1
        return tokens[index:]
    raise AuditError("rustc printed no linker command")


def sdk_path() -> Path:
    return Path(run_or_fail("xcrun", "--sdk", "macosx", "--show-sdk-path").strip())


def is_under(path: Path, roots: list[Path]) -> bool:
    # Both sides resolved: the SDK path xcrun prints is a symbolic link to the
    # versioned SDK the files resolve into.
    resolved = path.resolve()
    return any(resolved == root or root in resolved.parents for root in (root.resolve() for root in roots))


def classify_listed(path: Path, listed: ForeignList) -> str | None:
    """None when `path` is a listed archive in its listed build directory,
    otherwise the reason it is not admitted."""
    expected = listed.archives.get(path.name)
    if expected is None:
        return f"{path} (not in {FOREIGN_LIST.name})"
    if path.resolve().parent != expected:
        return f"{path} ({listed.projects_of[path.name]}'s {path.name} outside its listed directory {expected})"
    return None


def classify_link(tokens: list[str], sdk: Path, own_roots: list[Path], toolchain_roots: list[Path], listed: ForeignList,
                  listed_by_name: bool = False) -> dict[str, list[str]]:
    """Sorts the link tokens into what the audit admits and what it does not.

    `listed_by_name` admits `-l` of a listed archive without resolving it, for
    the `native-static-libs` line, which names libraries without directories.
    `own_objects` holds the paths of the own objects and archives, the input
    of the third check."""
    report: dict[str, list[str]] = {"frameworks": [], "system_libraries": [], "own_archives": [], "own_objects": [],
                                    "toolchain_objects": [], "listed_archives": [], "foreign": []}
    search_paths: list[Path] = []
    for position, token in enumerate(tokens):
        if token == "-L" and position + 1 < len(tokens):
            search_paths.append(Path(tokens[position + 1]))
        elif token.startswith("-L"):
            search_paths.append(Path(token[2:]))
    admitted_search_roots = own_roots + toolchain_roots + [sdk] + listed.build_dirs

    index = 0
    while index < len(tokens):
        token = tokens[index]
        index += 1
        if token == "-framework":
            name = tokens[index]
            index += 1
            if (sdk / "System/Library/Frameworks" / f"{name}.framework").exists():
                report["frameworks"].append(name)
            else:
                report["foreign"].append(f"-framework {name}")
        elif token in OPTIONS_WITH_VALUE:
            index += 1
        elif token.startswith("-l"):
            classify_library(token[2:], search_paths, sdk, own_roots, toolchain_roots, listed, listed_by_name, report)
        elif token.startswith("-L"):
            path = Path(token[2:]) if len(token) > 2 else Path(tokens[index])
            if len(token) == 2:
                index += 1
            if not is_under(path, admitted_search_roots):
                report["foreign"].append(f"-L{path}")
        elif token.endswith(LINKED_EXTENSIONS):
            path = Path(token)
            if is_under(path, own_roots):
                report["own_objects"].append(str(path))
            elif is_under(path, toolchain_roots):
                report["toolchain_objects"].append(path.name)
            elif (reason := classify_listed(path, listed)) is None:
                report["listed_archives"].append(path.name)
            else:
                report["foreign"].append(reason)
        # Every other token is a linker flag or the linker itself.
    return report


def resolve_library(name: str, search_paths: list[Path], sdk: Path) -> Path | None:
    """The file `-lname` resolves to: the first `-L` directory holding one of
    its forms, then the SDK's `usr/lib`, as the linker searches."""
    for directory in [*search_paths, sdk / "usr/lib"]:
        for form in LIBRARY_FORMS:
            candidate = directory / form.format(name)
            if candidate.exists():
                return candidate
    return None


def classify_library(name: str, search_paths: list[Path], sdk: Path, own_roots: list[Path], toolchain_roots: list[Path],
                     listed: ForeignList, listed_by_name: bool, report: dict[str, list[str]]) -> None:
    archive_name = f"lib{name}.a"
    if listed_by_name and archive_name in listed.archives:
        report["listed_archives"].append(archive_name)
        return
    resolved = resolve_library(name, search_paths, sdk)
    if resolved is None:
        report["foreign"].append(f"-l{name} (found in no search directory and not in the SDK)")
    elif is_under(resolved, [sdk]):
        report["system_libraries"].append(name)
    elif is_under(resolved, own_roots):
        report["own_archives"].append(name)
        report["own_objects"].append(str(resolved))
    elif is_under(resolved, toolchain_roots):
        report["toolchain_objects"].append(resolved.name)
    elif (reason := classify_listed(resolved, listed)) is None:
        report["listed_archives"].append(resolved.name)
    else:
        report["foreign"].append(f"-l{name} resolves to {reason}")


def check_link_line(listed: ForeignList, findings: list[str]) -> None:
    """Runs the second check and, between its two links, the third: the
    second link removes the runtime's rlib the first one wrote."""
    sdk = sdk_path()
    sysroot = Path(run_or_fail("rustc", "--print", "sysroot").strip())
    own_roots = [ROOT / "target"]
    toolchain_roots = [sysroot]

    linked = fresh_link("--example", EXAMPLE, print_what="link-args")
    report = classify_link(linker_tokens(linked.stdout + linked.stderr), sdk, own_roots, toolchain_roots, listed)
    print(f"link line of {EXAMPLE}: frameworks {', '.join(report['frameworks'])}; system libraries {', '.join(report['system_libraries'])}; own archives {', '.join(report['own_archives'])}; listed archives {', '.join(report['listed_archives'])}; {len(report['own_objects'])} own objects; {len(report['toolchain_objects'])} toolchain objects")
    if report["foreign"]:
        findings.append(f"the link line of {EXAMPLE} names what is neither own code, a system library nor a listed archive: {', '.join(report['foreign'])}")
    check_forbidden_symbols(own_archives(report["own_objects"]), listed, findings)

    completed = fresh_link("--lib", print_what="native-static-libs")
    match = re.search(r"native-static-libs: (.*)$", completed.stdout + completed.stderr, flags=re.MULTILINE)
    if match is None:
        raise AuditError("rustc printed no native-static-libs line")
    static_report = classify_link(shlex.split(match.group(1)), sdk, own_roots, toolchain_roots, listed, listed_by_name=True)
    print(f"native-static-libs of the static library: {match.group(1).strip()}")
    if static_report["foreign"] or static_report["own_archives"]:
        findings.append(f"the static library asks its consumers for what is neither a system library nor a listed archive: {', '.join(static_report['foreign'] + static_report['own_archives'])}")


# --- Check 3: no forbidden symbol in the own objects ---------------------------------


def own_archives(own_objects: list[str]) -> list[str]:
    """The workspace's compiled archives among the own objects of the link
    line: the runtime's rlib, which holds its Rust codegen units and the
    Objective-C host object, and any own archive. The probe program's loose
    objects are rustc's temporaries, removed once it has linked, and are no
    runtime code."""
    return [path for path in own_objects if path.endswith((".rlib", ".a"))]


def forbidden_references(nm_output: str, forbidden: dict[str, str]) -> list[tuple[str, str]]:
    """The (object, symbol) pairs of `nm -u -A` output whose symbol the list
    forbids. A line reads `<file>[:<member>]: <symbol>`; Mach-O prefixes C
    symbols with one underscore."""
    found = []
    for line in nm_output.splitlines():
        where, separator, symbol = line.rpartition(": ")
        if not separator:
            continue
        symbol = symbol.strip()
        name = symbol[1:] if symbol.startswith("_") else symbol
        if name in forbidden:
            found.append((where, name))
    return found


def check_forbidden_symbols(objects: list[str], listed: ForeignList, findings: list[str]) -> None:
    if not objects:
        findings.append("the link line names no own archive, so the third check has nothing to read")
        return
    # nm prints "no symbols" for an rlib's metadata members on stderr and
    # still exits 0; any other failure is the audit's error.
    output = run_or_fail("nm", "-u", "-A", *objects)
    found = forbidden_references(output, listed.forbidden)
    print(f"undefined symbols of {len(objects)} own objects read; forbidden: {', '.join(sorted(listed.forbidden))}")
    for where, name in found:
        findings.append(f"{where} references {name}, which {FOREIGN_LIST.name} forbids ({listed.forbidden[name]})")


# --- Check 4: the own build settings name the list's targets -----------------------


# A CPU target that names the build machine, in any of the spellings of clang
# and rustc.
NATIVE_TARGET = re.compile(r"(-m(cpu|arch|tune)|target-cpu)=native\b")
VERSION_MIN = re.compile(r"-mmacosx-version-min=([0-9][0-9.]*)")


def target_files(root: Path) -> dict[str, Path]:
    """The own build settings the fourth check reads, by their names relative
    to `root`; a Go file of the package is read wherever it is."""
    files = {name: root / name for name in (".cargo/config.toml", "runtime/build.rs", "Makefile")}
    for go_file in sorted((root / "go" / "asirl").glob("*.go")):
        files[str(go_file.relative_to(root))] = go_file
    return files


def check_targets(root: Path, listed: ForeignList, findings: list[str]) -> None:
    """The fourth check (module header) over the tree at `root`."""
    texts: dict[str, str] = {}
    for name, path in target_files(root).items():
        try:
            texts[name] = path.read_text(encoding="utf-8")
        except OSError as error:
            findings.append(f"{name} cannot be read for the target check: {error}")
    target = listed.deployment_target
    if not target:
        findings.append(f"{FOREIGN_LIST.name} names no deployment_target")
    if not listed.cpu_targets:
        findings.append(f"{FOREIGN_LIST.name} names no cpu_targets")
    config = texts.get(".cargo/config.toml", "")
    deployment = re.findall(r'^\s*MACOSX_DEPLOYMENT_TARGET\s*=\s*"([^"]*)"', config, flags=re.MULTILINE)
    if deployment != [target]:
        findings.append(f".cargo/config.toml sets MACOSX_DEPLOYMENT_TARGET to {deployment or 'nothing'}, not the list's deployment target {target}")
    for name, text in texts.items():
        if name in ("Makefile",) or name.startswith("go/"):
            for version in VERSION_MIN.findall(text):
                if version != target:
                    findings.append(f"{name} passes -mmacosx-version-min={version}, not the list's deployment target {target}")
        for match in NATIVE_TARGET.finditer(text):
            findings.append(f"{name} names the build machine as a CPU target: {match.group(0)}")
    rust_targets = sorted(set(re.findall(r"target-cpu=([A-Za-z0-9_.+-]+)", "\n".join(line for line in config.splitlines() if not line.lstrip().startswith("#")))))
    clang_targets = re.findall(r'^const CPU_TARGET: &str = "([^"]*)";', texts.get("runtime/build.rs", ""), flags=re.MULTILINE)
    if len(rust_targets) != 1:
        findings.append(f".cargo/config.toml names {len(rust_targets)} CPU targets in its rustflags ({', '.join(rust_targets) or 'none'}), not one")
    if len(clang_targets) != 1:
        findings.append(f"runtime/build.rs declares {len(clang_targets)} CPU_TARGET constants, not one")
    if len(rust_targets) == 1 and len(clang_targets) == 1:
        if rust_targets != clang_targets:
            findings.append(f"the Rust objects are built for {rust_targets[0]} and the Objective-C object for {clang_targets[0]}")
        for where, cpu in ((".cargo/config.toml", rust_targets[0]), ("runtime/build.rs", clang_targets[0])):
            if cpu not in listed.cpu_targets:
                findings.append(f"{where} names the CPU target {cpu}, which is not among the list's cpu_targets {listed.cpu_targets}")
    print(f"targets: deployment target {target}, CPU target of the own objects {', '.join(rust_targets) or 'none'} (admitted: {', '.join(listed.cpu_targets)}); read {', '.join(texts)}")


# --- Check 5: the foreign build records name an admitted CPU target ---------------


def newest_built_record(directory: Path) -> tuple[Path, dict] | None:
    """The newest record with status `built` in a build record directory, by
    its file name, the session id YYYYMMDDTHHMMSSZ; None when there is none.
    A record that cannot be read is the audit's error."""
    for path in sorted(directory.glob("*.json"), reverse=True):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise AuditError(f"the build record {path} cannot be read: {error!r}") from error
        if record.get("status") == "built":
            return path, record
    return None


def check_build_records(root: Path, listed: ForeignList, findings: list[str]) -> None:
    """The fifth check (module header) over the record directories of `listed`."""
    stated = []
    for project, directory in sorted(listed.build_records.items()):
        if directory is None:
            findings.append(f"{project}: {FOREIGN_LIST.name} names no build_records directory for it")
            continue
        found = newest_built_record(directory) if directory.is_dir() else None
        if found is None:
            findings.append(f"{project}: no build record with status built under {directory.relative_to(root) if root in directory.parents else directory}")
            continue
        path, record = found
        name = path.relative_to(root) if root in path.parents else path
        if record.get("deployment_target") != listed.deployment_target:
            findings.append(f"{project}: the build record {name} names the deployment target {record.get('deployment_target')}, not the list's {listed.deployment_target}")
        cpu = record.get("cpu_target")
        if not isinstance(cpu, dict):
            findings.append(f"{project}: the build record {name} states no cpu_target")
            continue
        target = cpu.get("target")
        flags = [flag for flag in cpu.get("flags") or [] if isinstance(flag, str)]
        native_flags = [flag for flag in flags if NATIVE_TARGET.search(flag)]
        if target == "native" or native_flags or cpu.get("native", 0) != 0:
            findings.append(f"{project}: the build record {name} names the build machine as a CPU target (target {target}, native compile units {cpu.get('native', 0)}, flags {', '.join(native_flags) or 'none'})")
        elif target not in listed.cpu_targets:
            findings.append(f"{project}: the build record {name} names the CPU target {target}, which is not among the list's cpu_targets {listed.cpu_targets}")
        stated.append(f"{project} {target} ({name})")
    print(f"foreign build records: {'; '.join(stated) or 'none'}")


def main() -> int:
    findings: list[str] = []
    try:
        listed = load_foreign_list(FOREIGN_LIST, ROOT, findings)
        check_targets(ROOT, listed, findings)
        check_build_records(ROOT, listed, findings)
        check_packages(findings)
        check_link_line(listed, findings)
    except AuditError as error:
        print(f"audit-own-code: {error}", file=sys.stderr)
        return 2
    for finding in findings:
        print(f"audit-own-code: {finding}", file=sys.stderr)
    if findings:
        return 1
    print(f"audit-own-code: the workspace holds no external package, the link line names only system libraries, frameworks and archives {FOREIGN_LIST.name} lists, no own object references a forbidden symbol, the own build settings name the list's targets, and the newest build record of each listed project names an admitted CPU target")
    return 0


if __name__ == "__main__":
    os.environ.setdefault("CARGO_TERM_COLOR", "never")
    sys.exit(main())
