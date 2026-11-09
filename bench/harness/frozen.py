"""Check of frozen files.

    python3 -m bench.harness.frozen --check bench/requests

A directory is frozen by a file `FROZEN.sha256` in it. The file holds one line
per frozen file, in the form `shasum -a 256` prints, with the path relative to
the directory that holds `FROZEN.sha256`:

    cd bench/requests && shasum -a 256 */requests.jsonl > FROZEN.sha256

The check fails when a named file is missing or its bytes no longer give the
recorded hash. Request sets get two checks more. A named file called
`requests.jsonl` is read with the request reader, so a frozen request file is
also a well-formed one. And every `requests.jsonl` under the directory has to
be named, so that no request set stays outside the freeze unnoticed.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
from pathlib import Path
from typing import Sequence

from bench.harness.requests import RequestFileError, read_request_file

FROZEN_FILE = "FROZEN.sha256"
REQUEST_FILE = "requests.jsonl"

# `shasum` separates hash and path by a space and a mode character: a second
# space in text mode, an asterisk in binary mode.
_LINE = re.compile(r"([0-9a-f]{64}) [ *](.+)")


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check_directory(directory: str | Path) -> tuple[int, list[str]]:
    """Check one frozen directory. Returns the number of files that passed and
    the list of problems; the directory is intact when the list is empty."""
    directory = Path(directory)
    frozen = directory / FROZEN_FILE
    try:
        text = frozen.read_text(encoding="utf-8")
    except OSError as error:
        return 0, [f"{frozen}: {error.strerror}"]
    except UnicodeDecodeError:
        return 0, [f"{frozen}: not UTF-8"]

    entries: dict[str, str] = {}
    problems: list[str] = []
    lines = text.split("\n")
    if lines[-1] == "":
        lines.pop()
    for number, line in enumerate(lines, start=1):
        match = _LINE.fullmatch(line)
        if match is None:
            problems.append(f"{frozen}:{number}: not a line of shasum -a 256")
            continue
        recorded, name = match.groups()
        parts = Path(name).parts
        if Path(name).is_absolute() or ".." in parts:
            problems.append(f"{frozen}:{number}: the path must be relative and stay inside the directory")
        elif name in entries:
            problems.append(f"{frozen}:{number}: {name} is named twice")
        else:
            entries[name] = recorded
    if not entries and not problems:
        problems.append(f"{frozen}: names no file")

    passed = 0
    for name, recorded in entries.items():
        path = directory / name
        try:
            actual = sha256_of(path)
        except OSError as error:
            problems.append(f"{path}: {error.strerror}")
            continue
        if actual != recorded:
            problems.append(f"{path}: changed after the freeze; SHA-256 is {actual}, recorded is {recorded}")
            continue
        if path.name == REQUEST_FILE:
            try:
                read_request_file(path)
            except RequestFileError as error:
                problems.append(str(error))
                continue
        passed += 1

    named = {(directory / name).resolve() for name in entries}
    for path in sorted(directory.rglob(REQUEST_FILE)):
        if path.resolve() not in named:
            problems.append(f"{path}: a request file that {FROZEN_FILE} does not name")
    return passed, problems


def main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -m bench.harness.frozen",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--check", required=True, metavar="DIRECTORY", help=f"a directory that holds {FROZEN_FILE}"
    )
    options = parser.parse_args(arguments)
    passed, problems = check_directory(options.check)
    for problem in problems:
        print(f"FAILED  {problem}", file=sys.stderr)
    if problems:
        return 1
    print(f"{options.check}: ok, {passed} frozen file(s) match")
    return 0


if __name__ == "__main__":
    sys.exit(main())
