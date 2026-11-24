"""The foreign archives, bundled once on the build machine and unpacked on
every other measurement machine.

    python3 -B -m bench.tools.foreign_bundle pack
    python3 -B -m bench.tools.foreign_bundle unpack --bundle build/asirl-foreign-<hex>.tar

The design is step 31 of the plan
`261116-2028-plan-asirl-m2-floor-m3-machine-and-apple9-variants-v1.md`. The
spec (C8) has both measurement machines run "the same shipped archives and
the same shipped `mlx.metallib`, built once". The M2 Max builds them (`make
mlxc`, `make llamacpp`); this tool carries them to the M3 Max unchanged, and
`bench/harness/setup_check.py` refuses a tree whose files differ from the
bundle, so a rebuild there cannot pass unnoticed. Standard library only.

What the bundle holds
---------------------

For every project of `runtime/foreign-libraries.json`, read from the
project's entry and from its newest build record with status `built` (the
record's file name is its session id, so the newest sorts last):

    archive    every archive the project and its components list, from the
               project's `build_dir`; each has to equal, by SHA-256, the
               entry of the build record it came from
    metallib   the shader library the build record's `metallib` names
               (mlx-c's `mlx.metallib`), equal to the record's SHA-256
    header     the headers the runtime declares against: those the build
               record lists (llama.cpp's installed headers), else the
               project's entry in HEADERS_WITHOUT_RECORD (mlx-c's
               `mlx/c/*.h`, which `runtime/tests/mlx_layout.rs` holds
               `runtime/src/mlx/ffi.rs` to); a header a record lists has to
               equal its SHA-256 there
    stamp      the build tree's `.build-stamp`, the nearest one at or above
               `build_dir` and inside the checkout (mlx-c's `build/`,
               llama.cpp's `install-lib/`), so that the build scripts on
               the other machine take the tree as built

A file that differs from its build record stops the pack: the tree changed
after it was recorded, and a bundle of it would carry archives no record
describes. Every path in the tar is the file's path relative to the
repository root, so it unpacks to where it came from.

The tar is deterministic: members sorted by path, regular files only, mode
0644, owner 0, time 0, USTAR. The same files give the same bytes and so the
same name, `build/asirl-foreign-<first 12 hex of the tar's SHA-256>.tar`.
`build/` is ignored by git; the tar never goes into git.

The record
----------

`bench/results/foreign-bundle/<session id>.json`, written once, never
overwritten. A pack whose tar equals the newest record's (same SHA-256) and
whose list equals the one that record was made under (same SHA-256) writes
no record, as a build script that built nothing writes none. A pack of the
same tar under a changed list writes a new record that carries the current
list's SHA-256 and the same tar name: the name is derived from the tar's
content alone, and the setup check and `unpack` hold the list to the newest
record's, so without that record no tree would pass after a list-only change.

    {
      "schema": 1, "kind": "foreign_bundle", "date", "session": {"id"},
      "machine": the machine's identity (bench/harness/machine.py),
      "bundle": {"name", "path", "bytes", "sha256", "files"},
      "list": {"path": "runtime/foreign-libraries.json", "sha256"},
      "build_records": [{"project", "path", "sha256", "date"}],
      "files": [{"path", "role", "project", "bytes", "sha256"}]
    }

Unpacking
---------

`unpack` reads the newest bundle record and refuses, before it writes
anything: a tar whose SHA-256 is not the record's; a tar holding a member
that is not a regular file, a path the record does not name, or a path
twice; a record file the tar lacks; a member whose size or SHA-256 differs
from the record's; a list whose SHA-256 is not the one the bundle was made
under; and a destination outside the `checkout` of a listed project. Then it
places each file at its path: a file already there with the same bytes is
left untouched, any other is written beside its destination under a
temporary name in the same directory and renamed over it. No path outside
the bundle's destinations is written, and no record is written.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sys
import tarfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Mapping, Sequence

from bench.harness import machine as machines
from bench.harness.frozen import sha256_of
from bench.harness.protocol import iso_date, session_id

SCHEMA = 1
KIND = "foreign_bundle"
LIST = Path("runtime/foreign-libraries.json")
RECORDS = Path("bench/results/foreign-bundle")
OUT_DIR = Path("build")
NAME_PREFIX = "asirl-foreign-"
NAME_SUFFIX = ".tar"
HASH_PREFIX_LENGTH = 12
STAMP = ".build-stamp"
PARTIAL_SUFFIX = ".foreign-unpack-partial"

ROLE_ARCHIVE = "archive"
ROLE_METALLIB = "metallib"
ROLE_HEADER = "header"
ROLE_STAMP = "stamp"
ROLES = (ROLE_ARCHIVE, ROLE_METALLIB, ROLE_HEADER, ROLE_STAMP)

# The headers of a project whose build record lists none, as a glob relative
# to the project's checkout (module header, "What the bundle holds").
HEADERS_WITHOUT_RECORD = {"mlx-c": "mlx/c/*.h"}

BLOCK = 1 << 20


class BundleError(RuntimeError):
    """The bundle cannot be made, or a tar is refused."""


@dataclass(frozen=True)
class Member:
    """One file of the bundle, by its path relative to the repository root."""

    path: str
    role: str
    project: str
    bytes: int
    sha256: str


# --- Reading the list and the build records ----------------------------------------


def read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except OSError as error:
        raise BundleError(f"{path} cannot be read: {error.strerror}") from error
    except ValueError as error:
        raise BundleError(f"{path} is not JSON: {error}") from error


def newest_built_record(directory: Path) -> tuple[Path, dict]:
    """The newest record with status `built` in a build record directory, by
    its file name, the session id."""
    for path in sorted(directory.glob("*.json"), reverse=True):
        record = read_json(path)
        if isinstance(record, dict) and record.get("status") == "built":
            return path, record
    raise BundleError(f"no build record with status built under {directory}")


def relative(path: Path, root: Path) -> str:
    """The path relative to the repository root, in POSIX form."""
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError as error:
        raise BundleError(f"{path} lies outside the repository {root}") from error


def listed_archives(project: Mapping[str, Any]) -> list[str]:
    """Every archive the project and its components list."""
    names: list[str] = []
    for entry in [project, *project.get("components", [])]:
        names.extend(entry["archives"])
    return names


def nearest_stamp(build_dir: Path, checkout: Path) -> Path:
    """The nearest `.build-stamp` at or above the build directory, inside the checkout."""
    directory = build_dir.resolve()
    top = checkout.resolve()
    while True:
        candidate = directory / STAMP
        if candidate.is_file():
            return candidate
        if directory == top or top not in directory.parents:
            raise BundleError(f"no {STAMP} at or above {build_dir} inside {checkout}")
        directory = directory.parent


def member_of(path: Path, root: Path, role: str, project: str, expected_sha256: str | None = None) -> Member:
    if not path.is_file():
        raise BundleError(f"{path} is missing ({role} of {project})")
    sha256 = sha256_of(path)
    if expected_sha256 is not None and sha256 != expected_sha256:
        raise BundleError(
            f"{path} has the SHA-256 {sha256}, its build record names {expected_sha256}: "
            f"the tree changed after it was recorded; build and record it again"
        )
    return Member(path=relative(path, root), role=role, project=project, bytes=path.stat().st_size, sha256=sha256)


def project_members(root: Path, project: Mapping[str, Any]) -> tuple[list[Member], dict]:
    """The files one project contributes, each checked against its newest
    build record, and that record's reference for the bundle record."""
    name = project["name"]
    record_path, record = newest_built_record(root / project["build_records"])
    build_dir = root / project["build_dir"]
    checkout = root / project["checkout"]
    recorded_archives = {entry["name"]: entry for entry in record.get("archives", [])}
    members: list[Member] = []
    for archive in listed_archives(project):
        entry = recorded_archives.get(archive)
        if entry is None:
            raise BundleError(f"{record_path} records no archive {archive}, which the list names for {name}")
        path = build_dir / archive
        if relative(path, root) != entry.get("path"):
            raise BundleError(f"{record_path} records {archive} at {entry.get('path')}, the list's build_dir names {relative(path, root)}")
        members.append(member_of(path, root, ROLE_ARCHIVE, name, entry["sha256"]))
    metallib = record.get("metallib")
    if metallib is not None:
        members.append(member_of(root / metallib["path"], root, ROLE_METALLIB, name, metallib["sha256"]))
    if "headers" in record:
        for header in record["headers"]:
            members.append(member_of(root / header["path"], root, ROLE_HEADER, name, header["sha256"]))
    elif name in HEADERS_WITHOUT_RECORD:
        paths = sorted(checkout.glob(HEADERS_WITHOUT_RECORD[name]))
        if not paths:
            raise BundleError(f"no header matches {HEADERS_WITHOUT_RECORD[name]} under {checkout}")
        members.extend(member_of(path, root, ROLE_HEADER, name) for path in paths)
    else:
        raise BundleError(f"{record_path} lists no headers, and no headers are named for {name}")
    members.append(member_of(nearest_stamp(build_dir, checkout), root, ROLE_STAMP, name))
    reference = {
        "project": name,
        "path": relative(record_path, root),
        "sha256": sha256_of(record_path),
        "date": record.get("date"),
    }
    return members, reference


def collect(root: Path) -> tuple[list[Member], list[dict], dict]:
    """Every file of the bundle sorted by path, the build records they came
    from, and the list's reference."""
    list_path = root / LIST
    data = read_json(list_path)
    members: list[Member] = []
    references: list[dict] = []
    for project in data["projects"]:
        found, reference = project_members(root, project)
        members.extend(found)
        references.append(reference)
    paths = [member.path for member in members]
    if len(set(paths)) != len(paths):
        raise BundleError("a file is named twice among the bundle's files")
    members.sort(key=lambda member: member.path)
    return members, references, {"path": LIST.as_posix(), "sha256": sha256_of(list_path)}


# --- The tar -------------------------------------------------------------------------


def write_tar(root: Path, members: Sequence[Member], destination: Path) -> None:
    """The deterministic tar of the members (module header)."""
    with tarfile.open(destination, "w", format=tarfile.USTAR_FORMAT) as archive:
        for member in members:
            info = tarfile.TarInfo(name=member.path)
            info.size = member.bytes
            info.mode = 0o644
            info.mtime = 0
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            with open(root / member.path, "rb") as source:
                archive.addfile(info, source)


def bundle_name(sha256: str) -> str:
    return f"{NAME_PREFIX}{sha256[:HASH_PREFIX_LENGTH]}{NAME_SUFFIX}"


def newest_bundle_record(root: Path) -> tuple[Path, dict] | None:
    directory = root / RECORDS
    paths = sorted(directory.glob("*.json")) if directory.is_dir() else []
    if not paths:
        return None
    record = read_json(paths[-1])
    if not isinstance(record, dict) or record.get("kind") != KIND:
        raise BundleError(f"{paths[-1]} is not a bundle record")
    return paths[-1], record


def pack(
    root: Path,
    *,
    identify: Callable[[], machines.Identity] | None = None,
    now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
) -> tuple[Path, Path | None]:
    """Make the bundle; return the tar and the record written, None when the
    newest record already describes this tar under this list."""
    members, references, list_reference = collect(root)
    out_dir = root / OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    partial = out_dir / f"{NAME_PREFIX}partial{NAME_SUFFIX}"
    write_tar(root, members, partial)
    sha256 = sha256_of(partial)
    tar_path = out_dir / bundle_name(sha256)
    os.replace(partial, tar_path)

    # The setup check and `unpack` hold the list to the newest record's list
    # hash, so a list-only change needs a new record even for the same tar.
    newest = newest_bundle_record(root)
    if newest is not None and newest[1]["bundle"]["sha256"] == sha256 and newest[1]["list"]["sha256"] == list_reference["sha256"]:
        return tar_path, None
    started = now()
    record = {
        "schema": SCHEMA,
        "kind": KIND,
        "date": iso_date(started),
        "session": {"id": session_id(started)},
        "machine": (identify or machines.identify)().as_record(),
        "bundle": {
            "name": tar_path.name,
            "path": relative(tar_path, root),
            "bytes": tar_path.stat().st_size,
            "sha256": sha256,
            "files": len(members),
        },
        "list": list_reference,
        "build_records": references,
        "files": [asdict(member) for member in members],
    }
    record_path = root / RECORDS / f"{record['session']['id']}.json"
    record_path.parent.mkdir(parents=True, exist_ok=True)
    with open(record_path, "x", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    return tar_path, record_path


# --- Checking a tree and a tar against the record ---------------------------------------


def tree_differences(root: Path, record: Mapping[str, Any]) -> list[str]:
    """Every way the files on disk differ from a bundle record: a missing
    file, another size or another SHA-256, and a list other than the one
    the bundle was made under. Empty when the tree runs the bundle's files."""
    problems: list[str] = []
    list_sha256 = sha256_of(root / LIST) if (root / LIST).is_file() else None
    if list_sha256 != record["list"]["sha256"]:
        problems.append(f"{LIST} has the SHA-256 {list_sha256}, the bundle was made under {record['list']['sha256']}")
    for entry in record["files"]:
        path = root / entry["path"]
        if not path.is_file():
            problems.append(f"{entry['path']} is missing")
            continue
        size = path.stat().st_size
        if size != entry["bytes"]:
            problems.append(f"{entry['path']} has {size} bytes, the bundle {entry['bytes']}")
            continue
        sha256 = sha256_of(path)
        if sha256 != entry["sha256"]:
            problems.append(f"{entry['path']} has the SHA-256 {sha256}, the bundle {entry['sha256']}")
    return problems


def allowed_roots(root: Path) -> list[Path]:
    """The directories a file may be placed in: the checkouts of the listed projects."""
    data = read_json(root / LIST)
    return [(root / project["checkout"]).resolve() for project in data["projects"]]


def safe_destination(root: Path, name: str, roots: Sequence[Path]) -> Path:
    pure = PurePosixPath(name)
    if pure.is_absolute() or ".." in pure.parts or not pure.parts:
        raise BundleError(f"the tar names the path {name!r}, which is not a relative path inside the repository")
    destination = (root / Path(*pure.parts)).resolve()
    if not any(destination != top and top in destination.parents for top in roots):
        raise BundleError(f"the tar names {name}, which lies outside the checkouts of the listed projects")
    return destination


def checked_members(tar_path: Path, record: Mapping[str, Any]) -> dict[str, tarfile.TarInfo]:
    """The tar's members by path, after every check of the module header
    that reads the tar."""
    expected = {entry["path"]: entry for entry in record["files"]}
    found: dict[str, tarfile.TarInfo] = {}
    with tarfile.open(tar_path, "r:") as archive:
        for info in archive.getmembers():
            if not info.isreg():
                raise BundleError(f"{tar_path}: {info.name} is not a regular file")
            if info.name in found:
                raise BundleError(f"{tar_path}: {info.name} is in the tar twice")
            entry = expected.get(info.name)
            if entry is None:
                raise BundleError(f"{tar_path}: {info.name} is not a file of the bundle record")
            if info.size != entry["bytes"]:
                raise BundleError(f"{tar_path}: {info.name} has {info.size} bytes, the record {entry['bytes']}")
            digest = hashlib.sha256()
            handle = archive.extractfile(info)
            assert handle is not None
            for block in iter(lambda: handle.read(BLOCK), b""):
                digest.update(block)
            if digest.hexdigest() != entry["sha256"]:
                raise BundleError(f"{tar_path}: {info.name} has the SHA-256 {digest.hexdigest()}, the record {entry['sha256']}")
            found[info.name] = info
    missing = sorted(set(expected) - set(found))
    if missing:
        raise BundleError(f"{tar_path} lacks {len(missing)} file(s) of the record, the first {missing[0]}")
    return found


def unpack(root: Path, tar_path: Path) -> tuple[Path, dict[str, int]]:
    """Place the bundle's files (module header, "Unpacking"); return the
    record it was checked against and the count per outcome."""
    newest = newest_bundle_record(root)
    if newest is None:
        raise BundleError(f"no bundle record under {root / RECORDS}")
    record_path, record = newest
    if not tar_path.is_file():
        raise BundleError(f"{tar_path} is not a file")
    sha256 = sha256_of(tar_path)
    if sha256 != record["bundle"]["sha256"]:
        raise BundleError(
            f"{tar_path} has the SHA-256 {sha256}; the newest bundle record {record_path} names "
            f"{record['bundle']['name']} with {record['bundle']['sha256']}"
        )
    list_sha256 = sha256_of(root / LIST)
    if list_sha256 != record["list"]["sha256"]:
        raise BundleError(f"{LIST} has the SHA-256 {list_sha256}; the bundle was made under {record['list']['sha256']}")
    roots = allowed_roots(root)
    destinations = {entry["path"]: safe_destination(root, entry["path"], roots) for entry in record["files"]}
    members = checked_members(tar_path, record)

    counts = {"placed": 0, "replaced": 0, "unchanged": 0}
    by_path = {entry["path"]: entry for entry in record["files"]}
    with tarfile.open(tar_path, "r:") as archive:
        for name in sorted(members):
            destination = destinations[name]
            if destination.is_file() and destination.stat().st_size == by_path[name]["bytes"] and sha256_of(destination) == by_path[name]["sha256"]:
                counts["unchanged"] += 1
                continue
            existed = destination.exists()
            destination.parent.mkdir(parents=True, exist_ok=True)
            partial = destination.with_name(destination.name + PARTIAL_SUFFIX)
            handle = archive.extractfile(members[name])
            assert handle is not None
            with open(partial, "wb") as output:
                for block in iter(lambda: handle.read(BLOCK), b""):
                    output.write(block)
            os.chmod(partial, 0o644)
            os.replace(partial, destination)
            counts["replaced" if existed else "placed"] += 1
    return record_path, counts


# --- The command -------------------------------------------------------------------------


def main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -B -m bench.tools.foreign_bundle",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="the repository root (default: the working directory)")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("pack", help="bundle the listed archives, the metallib, the headers and the stamps")
    unpack_parser = commands.add_parser("unpack", help="place a bundle's files at their build directories")
    unpack_parser.add_argument("--bundle", type=Path, required=True, help="the tar `pack` made")
    options = parser.parse_args(arguments)
    root = options.root.resolve()
    try:
        if options.command == "pack":
            tar_path, record_path = pack(root)
            record = read_json(record_path) if record_path is not None else newest_bundle_record(root)[1]
            print(f"{relative(tar_path, root)}: {record['bundle']['files']} files, SHA-256 {record['bundle']['sha256']}")
            if record_path is None:
                print("the newest bundle record already names this tar under this list; no record written")
            else:
                print(f"record {relative(record_path, root)}")
        else:
            record_path, counts = unpack(root, options.bundle)
            print(
                f"{options.bundle}: equal to the bundle record {relative(record_path, root)}; "
                f"{counts['placed']} placed, {counts['replaced']} replaced, {counts['unchanged']} unchanged"
            )
    except (BundleError, machines.MachineError, tarfile.TarError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
