"""The own-code audit of the runtime, run by `make audit-own-code`.

    python3 -B runtime/audit_own_code.py

CLAUDE.md rules that the shipped runtime contains code written in this project
and calls into Apple's system libraries, nothing else. The audit checks the two
places where a third party could enter the build:

1. The workspace holds no external package. `cargo tree` over every edge of the
   workspace names the workspace's own packages and nothing else, and
   `Cargo.lock` lists the same packages and no other.
2. The link line names only system libraries and frameworks beside the
   workspace's own objects. The audit links the one program the workspace
   builds (the mapped-buffer probe) with `--print link-args` and reads the
   linker's command: every `-framework` lies in the SDK's frameworks, every
   `-l` is a library of the SDK or an archive the build wrote under `target/`,
   and every object, archive and search path lies under `target/`, the Rust
   toolchain or the SDK. The `native-static-libs` line of the static library,
   which the C and Go consumers link, is held to the same rule.

Standard library only. Exit status 0 when both checks pass, 1 otherwise, 2
when a command the audit needs could not be run.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# rustc prints the linker command only when it links, which a fresh artifact
# does not, so the audit links in a target directory of its own.
TARGET_DIR = ROOT / "target" / "audit"
EXAMPLE = "mapped_buffer_probe"
LINKED_EXTENSIONS = (".o", ".rlib", ".a", ".dylib", ".tbd")
# Linker options whose next token is a value and never a file of the link.
OPTIONS_WITH_VALUE = {"-arch", "-o", "-target", "-isysroot"}


class AuditError(RuntimeError):
    """A command the audit needs did not run."""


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
    resolved = path.resolve()
    return any(resolved == root or root in resolved.parents for root in roots)


def classify_link(tokens: list[str], sdk: Path, own_roots: list[Path], toolchain_roots: list[Path]) -> dict[str, list[str]]:
    """Sorts the link tokens into what the audit allows and what it does not."""
    report: dict[str, list[str]] = {"frameworks": [], "system_libraries": [], "own_archives": [], "own_objects": [],
                                    "toolchain_objects": [], "foreign": []}
    search_paths: list[Path] = []
    for position, token in enumerate(tokens):
        if token == "-L" and position + 1 < len(tokens):
            search_paths.append(Path(tokens[position + 1]))
        elif token.startswith("-L"):
            search_paths.append(Path(token[2:]))
    own_search = [path for path in search_paths if is_under(path, own_roots)]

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
            name = token[2:]
            if (sdk / "usr/lib" / f"lib{name}.tbd").exists() or (sdk / "usr/lib" / f"lib{name}.dylib").exists():
                report["system_libraries"].append(name)
            elif any((path / f"lib{name}.a").exists() for path in own_search):
                report["own_archives"].append(name)
            else:
                report["foreign"].append(token)
        elif token.startswith("-L"):
            path = Path(token[2:]) if len(token) > 2 else Path(tokens[index])
            if len(token) == 2:
                index += 1
            if not is_under(path, own_roots + toolchain_roots + [sdk]):
                report["foreign"].append(f"-L{path}")
        elif token.endswith(LINKED_EXTENSIONS):
            path = Path(token)
            if is_under(path, own_roots):
                report["own_objects"].append(path.name)
            elif is_under(path, toolchain_roots):
                report["toolchain_objects"].append(path.name)
            else:
                report["foreign"].append(token)
        # Every other token is a linker flag or the linker itself.
    return report


def check_link_line(findings: list[str]) -> None:
    sdk = sdk_path()
    sysroot = Path(run_or_fail("rustc", "--print", "sysroot").strip())
    target_dir = ROOT / "target"
    own_roots = [target_dir]
    toolchain_roots = [sysroot]

    linked = fresh_link("--example", EXAMPLE, print_what="link-args")
    report = classify_link(linker_tokens(linked.stdout + linked.stderr), sdk, own_roots, toolchain_roots)
    print(f"link line of {EXAMPLE}: frameworks {', '.join(report['frameworks'])}; system libraries {', '.join(report['system_libraries'])}; own archives {', '.join(report['own_archives'])}; {len(report['own_objects'])} own objects; {len(report['toolchain_objects'])} toolchain objects")
    if report["foreign"]:
        findings.append(f"the link line of {EXAMPLE} names what is neither own code nor a system library: {', '.join(report['foreign'])}")

    completed = fresh_link("--lib", print_what="native-static-libs")
    match = re.search(r"native-static-libs: (.*)$", completed.stdout + completed.stderr, flags=re.MULTILINE)
    if match is None:
        raise AuditError("rustc printed no native-static-libs line")
    static_report = classify_link(shlex.split(match.group(1)), sdk, own_roots, toolchain_roots)
    print(f"native-static-libs of the static library: {match.group(1).strip()}")
    if static_report["foreign"] or static_report["own_archives"]:
        findings.append(f"the static library asks its consumers for what is not a system library: {', '.join(static_report['foreign'] + static_report['own_archives'])}")


def main() -> int:
    findings: list[str] = []
    try:
        check_packages(findings)
        check_link_line(findings)
    except AuditError as error:
        print(f"audit-own-code: {error}", file=sys.stderr)
        return 2
    for finding in findings:
        print(f"audit-own-code: {finding}", file=sys.stderr)
    if findings:
        return 1
    print("audit-own-code: the workspace holds no external package and the link line names only system libraries and frameworks")
    return 0


if __name__ == "__main__":
    os.environ.setdefault("CARGO_TERM_COLOR", "never")
    sys.exit(main())
