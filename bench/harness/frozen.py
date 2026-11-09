"""Check of frozen files.

    python3 -m bench.harness.frozen --check bench/requests

A directory is frozen by a file `FROZEN.sha256` in it. The file holds one line
per frozen file, in the form `shasum -a 256` prints, with the path relative to
the directory that holds `FROZEN.sha256`:

    cd bench/requests && shasum -a 256 */requests.jsonl > FROZEN.sha256

The check fails when a named file is missing or its bytes no longer give the
recorded hash. Two checks more hold for the files the harness reads. A named
file is read with the reader its path selects, so a frozen file is also a
well-formed one:

    requests.jsonl, anywhere               the request reader
    closeness/<name>.jsonl                 the request reader
    generation/<name>.jsonl                the request reader
    tokenizer/texts.jsonl                  the tokenizer reader of `checksets`
    chat/conversations.jsonl               the chat reader of `checksets`
    any other named file                   hashed only

The directory component is the one directly above the file. And every
`*.jsonl` below the frozen directory has to be named, so that no request set
and no check set stays outside the freeze unnoticed.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
from pathlib import Path
from typing import Callable, Sequence

from bench.harness.checksets import (
    CHAT_FILE,
    TOKENIZER_FILE,
    CheckSetError,
    read_chat_file,
    read_tokenizer_file,
)
from bench.harness.requests import RequestFileError, read_request_file

FROZEN_FILE = "FROZEN.sha256"
REQUEST_FILE = "requests.jsonl"
JSONL_PATTERN = "*.jsonl"
# The directories whose files are request lines of a check set.
REQUEST_LINE_DIRECTORIES = ("closeness", "generation")
TOKENIZER_DIRECTORY = "tokenizer"
CHAT_DIRECTORY = "chat"


def reader_for(path: Path) -> Callable[[Path], object] | None:
    """The reader a named file's path selects, or None for a file that is
    hashed only."""
    if path.name == REQUEST_FILE or path.parent.name in REQUEST_LINE_DIRECTORIES:
        return read_request_file
    if path.parent.name == TOKENIZER_DIRECTORY and path.name == TOKENIZER_FILE:
        return read_tokenizer_file
    if path.parent.name == CHAT_DIRECTORY and path.name == CHAT_FILE:
        return read_chat_file
    return None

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
        reader = reader_for(Path(name))
        if reader is not None:
            try:
                reader(path)
            except (RequestFileError, CheckSetError) as error:
                problems.append(str(error))
                continue
        passed += 1

    named = {(directory / name).resolve() for name in entries}
    for path in sorted(directory.rglob(JSONL_PATTERN)):
        if path.resolve() not in named:
            problems.append(f"{path}: a request or check-set file that {FROZEN_FILE} does not name")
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
