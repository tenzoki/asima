"""Reader for request-set files.

A request set is one file `bench/requests/<model>/requests.jsonl`. Its format
is fixed by the report `261109-1831-request-sets-and-comparison-protocol.md`,
part (b), b.0 "File and fields". This reader is the only place in the harness
that knows the format, and the frozen check reads every request file with it.

File rules: UTF-8 without a byte order mark, LF line ends, a final newline, one
JSON object per line, non-ASCII characters written as themselves, keys in the
order shown below.

    embed         {"id", "kind": "embed", "role", "texts"}
    label_tokens  {"id", "kind": "label_tokens", "texts"}
    label_pairs   {"id", "kind": "label_pairs", "pairs"}
    generation    {"id", "messages", "template_vars", "max_tokens", "temperature"}

`role` is `query` or `passage`. It is required on `embed` lines and refused on
every other kind. A generation line carries no `kind` key. `max_tokens` is the
exact number of tokens every project generates, an integer of at least 1.

No line carries a field for a response schema: a key that is not listed above
is refused, so a schema cannot enter a request set unnoticed.

Two rules are this reader's reading where b.0 shows examples only. A file holds
requests of one kind, because a model returns one kind of result and the
protocol runner chooses its passes by that kind. A message's `role` is
`system`, `user` or `assistant`.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Mapping, Union

KIND_EMBED = "embed"
KIND_LABEL_TOKENS = "label_tokens"
KIND_LABEL_PAIRS = "label_pairs"
# A generation line has no `kind` key in the file. The name is the harness's own.
KIND_GENERATE = "generate"

ENCODER_KINDS = (KIND_EMBED, KIND_LABEL_TOKENS, KIND_LABEL_PAIRS)

EMBED_ROLES = ("query", "passage")
MESSAGE_ROLES = ("system", "user", "assistant")

_KEY_ORDER: Mapping[str, tuple[str, ...]] = {
    KIND_EMBED: ("id", "kind", "role", "texts"),
    KIND_LABEL_TOKENS: ("id", "kind", "texts"),
    KIND_LABEL_PAIRS: ("id", "kind", "pairs"),
    KIND_GENERATE: ("id", "messages", "template_vars", "max_tokens", "temperature"),
}
_MESSAGE_KEY_ORDER = ("role", "content")


class RequestFileError(ValueError):
    """A request file breaks a rule of b.0. The message names file and line."""

    def __init__(self, source: str, line: int | None, problem: str) -> None:
        self.source = source
        self.line = line
        self.problem = problem
        where = source if line is None else f"{source}:{line}"
        super().__init__(f"{where}: {problem}")


@dataclass(frozen=True)
class EmbedRequest:
    kind: ClassVar[str] = KIND_EMBED
    id: str
    role: str
    texts: tuple[str, ...]


@dataclass(frozen=True)
class LabelTokensRequest:
    kind: ClassVar[str] = KIND_LABEL_TOKENS
    id: str
    texts: tuple[str, ...]


@dataclass(frozen=True)
class LabelPairsRequest:
    kind: ClassVar[str] = KIND_LABEL_PAIRS
    id: str
    pairs: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class Message:
    role: str
    content: str


@dataclass(frozen=True)
class GenerateRequest:
    kind: ClassVar[str] = KIND_GENERATE
    id: str
    messages: tuple[Message, ...]
    template_vars: Mapping[str, Any]
    max_tokens: int
    temperature: float


Request = Union[EmbedRequest, LabelTokensRequest, LabelPairsRequest, GenerateRequest]


@dataclass(frozen=True)
class RequestSet:
    """The requests of one file, with the hash of the bytes they were read from."""

    source: str
    sha256: str
    kind: str
    requests: tuple[Request, ...]


def read_request_file(path: str | Path) -> RequestSet:
    """Read and check one request file. Raises `RequestFileError` or `OSError`."""
    return parse_request_bytes(Path(path).read_bytes(), str(path))


def parse_request_bytes(data: bytes, source: str) -> RequestSet:
    """Check the file rules of b.0 on `data` and parse every line."""
    if not data:
        raise RequestFileError(source, None, "the file is empty")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as error:
        line = data.count(b"\n", 0, error.start) + 1
        raise RequestFileError(source, line, f"not UTF-8 at byte {error.start}") from error
    if text.startswith("﻿"):
        raise RequestFileError(source, 1, "the file starts with a byte order mark")
    carriage_return = text.find("\r")
    if carriage_return != -1:
        # A raw carriage return is never legal inside a JSON string, so one in
        # the file is always part of a line end.
        line = text.count("\n", 0, carriage_return) + 1
        raise RequestFileError(source, line, "carriage return found; line ends must be LF")
    if not text.endswith("\n"):
        raise RequestFileError(source, text.count("\n") + 1, "no final newline")

    # Not `splitlines`: U+2028 and its kind may stand raw inside a JSON string.
    lines = text[:-1].split("\n")
    requests: list[Request] = []
    seen_ids: dict[str, int] = {}
    for number, line in enumerate(lines, start=1):
        request = _parse_line(line, source, number)
        first = seen_ids.setdefault(request.id, number)
        if first != number:
            raise RequestFileError(
                source, number, f'id "{request.id}" already stands on line {first}'
            )
        if requests and request.kind != requests[0].kind:
            raise RequestFileError(
                source,
                number,
                f"kind {request.kind} in a file of kind {requests[0].kind}; "
                "a file holds requests of one kind",
            )
        requests.append(request)

    return RequestSet(
        source=source,
        sha256=hashlib.sha256(data).hexdigest(),
        kind=requests[0].kind,
        requests=tuple(requests),
    )


def _parse_line(line: str, source: str, number: int) -> Request:
    def fail(problem: str) -> RequestFileError:
        return RequestFileError(source, number, problem)

    if not line.strip():
        raise fail("blank line; every line holds one JSON object")
    try:
        value = json.loads(
            line, object_pairs_hook=_object_without_duplicates, parse_constant=_refuse_constant
        )
    except _LineError as error:
        raise fail(str(error)) from error
    except json.JSONDecodeError as error:
        raise fail(f"not JSON: {error.msg} at column {error.colno}") from error
    if not isinstance(value, dict):
        raise fail("the line is not a JSON object")
    escaped = _first_escaped_non_ascii(line)
    if escaped is not None:
        raise fail(
            f"non-ASCII character written as the escape {escaped}; it must be written as itself"
        )

    kind = _kind_of(value, fail)
    _check_keys(value, _KEY_ORDER[kind], "the line", fail)

    request_id = value["id"]
    if not isinstance(request_id, str) or not request_id:
        raise fail('"id" must be a non-empty string')

    if kind == KIND_EMBED:
        if value["role"] not in EMBED_ROLES:
            raise fail(f'"role" must be one of {", ".join(EMBED_ROLES)}')
        return EmbedRequest(request_id, value["role"], _texts(value["texts"], fail))
    if kind == KIND_LABEL_TOKENS:
        return LabelTokensRequest(request_id, _texts(value["texts"], fail))
    if kind == KIND_LABEL_PAIRS:
        return LabelPairsRequest(request_id, _pairs(value["pairs"], fail))
    return GenerateRequest(
        id=request_id,
        messages=_messages(value["messages"], fail),
        template_vars=_template_vars(value["template_vars"], fail),
        max_tokens=_max_tokens(value["max_tokens"], fail),
        temperature=_temperature(value["temperature"], fail),
    )


def _kind_of(value: dict, fail) -> str:
    """Name the line's kind, and apply the rule on `role` before the key check
    so that its two cases get a message of their own."""
    if "kind" not in value:
        if "messages" not in value:
            raise fail('the line has neither "kind" nor "messages"')
        if "role" in value:
            raise fail('"role" stands on embed lines only; a generation line carries none')
        return KIND_GENERATE
    kind = value["kind"]
    if kind not in ENCODER_KINDS:
        raise fail(
            f'"kind" must be one of {", ".join(ENCODER_KINDS)}; a generation line has no "kind"'
        )
    if kind == KIND_EMBED and "role" not in value:
        raise fail('an embed line requires "role"')
    if kind != KIND_EMBED and "role" in value:
        raise fail(f'"role" stands on embed lines only; this line is of kind {kind}')
    return kind


def _check_keys(value: dict, expected: tuple[str, ...], what: str, fail) -> None:
    keys = tuple(value)
    unknown = [key for key in keys if key not in expected]
    if unknown:
        raise fail(f'{what} carries unknown key(s) {", ".join(unknown)}')
    missing = [key for key in expected if key not in value]
    if missing:
        raise fail(f'{what} lacks key(s) {", ".join(missing)}')
    if keys != expected:
        raise fail(f'{what} has its keys in the order {", ".join(keys)}; required is {", ".join(expected)}')


def _texts(value: Any, fail) -> tuple[str, ...]:
    if not isinstance(value, list) or not value:
        raise fail('"texts" must be a non-empty list')
    if not all(isinstance(text, str) for text in value):
        raise fail('"texts" must hold strings only')
    return tuple(value)


def _pairs(value: Any, fail) -> tuple[tuple[str, str], ...]:
    if not isinstance(value, list) or not value:
        raise fail('"pairs" must be a non-empty list')
    pairs = []
    for pair in value:
        if (
            not isinstance(pair, list)
            or len(pair) != 2
            or not all(isinstance(text, str) for text in pair)
        ):
            raise fail('every entry of "pairs" must be a list of two strings, premise and hypothesis')
        pairs.append((pair[0], pair[1]))
    return tuple(pairs)


def _messages(value: Any, fail) -> tuple[Message, ...]:
    if not isinstance(value, list) or not value:
        raise fail('"messages" must be a non-empty list')
    messages = []
    for message in value:
        if not isinstance(message, dict):
            raise fail('every entry of "messages" must be an object')
        _check_keys(message, _MESSAGE_KEY_ORDER, "a message", fail)
        if message["role"] not in MESSAGE_ROLES:
            raise fail(f'a message\'s "role" must be one of {", ".join(MESSAGE_ROLES)}')
        if not isinstance(message["content"], str):
            raise fail('a message\'s "content" must be a string')
        messages.append(Message(message["role"], message["content"]))
    return tuple(messages)


def _template_vars(value: Any, fail) -> Mapping[str, Any]:
    if not isinstance(value, dict):
        raise fail('"template_vars" must be an object')
    return value


def _max_tokens(value: Any, fail) -> int:
    # `type(...) is int` keeps out `true` and 857.0: the number is exact.
    if type(value) is not int or value < 1:
        raise fail('"max_tokens" must be an integer of at least 1')
    return value


def _temperature(value: Any, fail) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise fail('"temperature" must be a number of at least 0')
    return value


class _LineError(ValueError):
    """Raised from inside the JSON decoder's hooks."""


def _object_without_duplicates(pairs: list[tuple[str, Any]]) -> dict:
    result: dict = {}
    for key, value in pairs:
        if key in result:
            raise _LineError(f'key "{key}" stands twice in one object')
        result[key] = value
    return result


def _refuse_constant(name: str) -> None:
    raise _LineError(f"{name} is not a JSON value")


def _first_escaped_non_ascii(line: str) -> str | None:
    """Return the first `\\uXXXX` escape that encodes a non-ASCII character.

    The line is valid JSON when this runs, so a backslash can only stand inside
    a string and always starts an escape of two characters or, for `\\u`, six.
    """
    index = 0
    while index < len(line):
        if line[index] != "\\":
            index += 1
            continue
        if line[index + 1] == "u":
            if int(line[index + 2 : index + 6], 16) >= 0x80:
                return line[index : index + 6]
            index += 6
        else:
            index += 2
    return None
