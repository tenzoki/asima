"""Readers for the two check sets that are not files of request lines.

The closeness and generation check sets under `bench/checksets/` are read with
the request reader (`bench.harness.requests`). Two check sets have a shape of
their own, documented in `bench/checksets/SOURCES.md` and in the plan's
`## Data Structures`; this module is the one place in the harness that knows
them. The tokenizer runner and the chat runner of `bench/tools/reference/`
read the files through it, and the frozen check reads them with it as well.

Tokenizer check set, `bench/checksets/tokenizer/texts.jsonl`, one object per
line:

    {"id": "k-001", "group": "script:Latin", "source": "D5 EN paragraph 1", "text": "..."}

Chat conversations, `bench/checksets/chat/conversations.jsonl`:

    {"id": "c-001", "messages": [{"role": "...", "content": "..."}],
     "template_vars": {}, "add_generation_prompt": true, "note": "..."}

A message holds `role` and `content`; an assistant message may also hold
`reasoning_content`, between the two. `template_vars` is an object that is
passed to the template as it stands. `add_generation_prompt` is a boolean.

File rules, shared with the request reader: UTF-8 without a byte order mark,
LF line ends, a final newline, one JSON object per line, keys in the order
shown, ids unique and in file order. Control characters under U+0020 stand
as JSON escapes; every other character stands as itself, U+2028 and U+2029
included, so a reader splits on LF alone. A key the shape does not name, or a
missing one, is a `CheckSetError` that names file and line.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

TOKENIZER_FILE = "texts.jsonl"
CHAT_FILE = "conversations.jsonl"

MESSAGE_ROLES = ("system", "user", "assistant")

_TEXT_KEYS = ("id", "group", "source", "text")
_CONVERSATION_KEYS = ("id", "messages", "template_vars", "add_generation_prompt", "note")
_MESSAGE_KEYS = ("role", "content")
_MESSAGE_KEYS_WITH_REASONING = ("role", "reasoning_content", "content")


class CheckSetError(ValueError):
    """A check-set file breaks its shape. The message names file and line."""

    def __init__(self, source: str, line: int | None, problem: str) -> None:
        self.source = source
        self.line = line
        self.problem = problem
        where = source if line is None else f"{source}:{line}"
        super().__init__(f"{where}: {problem}")


@dataclass(frozen=True)
class TokenizerText:
    id: str
    group: str
    source: str
    text: str


@dataclass(frozen=True)
class ChatMessage:
    role: str
    content: str
    reasoning_content: str | None = None


@dataclass(frozen=True)
class Conversation:
    id: str
    messages: tuple[ChatMessage, ...]
    template_vars: Mapping[str, Any]
    add_generation_prompt: bool
    note: str


@dataclass(frozen=True)
class TokenizerCheckSet:
    source: str
    sha256: str
    texts: tuple[TokenizerText, ...]


@dataclass(frozen=True)
class ChatCheckSet:
    source: str
    sha256: str
    conversations: tuple[Conversation, ...]


def read_tokenizer_file(path: str | Path) -> TokenizerCheckSet:
    """Read and check the tokenizer check set. Raises `CheckSetError` or `OSError`."""
    return parse_tokenizer_bytes(Path(path).read_bytes(), str(path))


def read_chat_file(path: str | Path) -> ChatCheckSet:
    """Read and check the chat conversations. Raises `CheckSetError` or `OSError`."""
    return parse_chat_bytes(Path(path).read_bytes(), str(path))


def parse_tokenizer_bytes(data: bytes, source: str) -> TokenizerCheckSet:
    texts = tuple(_parse_text(value, source, number) for number, value in _objects(data, source))
    return TokenizerCheckSet(source, hashlib.sha256(data).hexdigest(), texts)


def parse_chat_bytes(data: bytes, source: str) -> ChatCheckSet:
    conversations = tuple(
        _parse_conversation(value, source, number) for number, value in _objects(data, source)
    )
    return ChatCheckSet(source, hashlib.sha256(data).hexdigest(), conversations)


def _objects(data: bytes, source: str) -> list[tuple[int, dict]]:
    """Apply the file rules and parse every line to an object; check that the
    ids are unique."""
    if not data:
        raise CheckSetError(source, None, "the file is empty")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as error:
        line = data.count(b"\n", 0, error.start) + 1
        raise CheckSetError(source, line, f"not UTF-8 at byte {error.start}") from error
    if text.startswith("﻿"):
        raise CheckSetError(source, 1, "the file starts with a byte order mark")
    carriage_return = text.find("\r")
    if carriage_return != -1:
        line = text.count("\n", 0, carriage_return) + 1
        raise CheckSetError(source, line, "carriage return found; line ends must be LF")
    if not text.endswith("\n"):
        raise CheckSetError(source, text.count("\n") + 1, "no final newline")

    objects: list[tuple[int, dict]] = []
    seen_ids: dict[str, int] = {}
    for number, line in enumerate(text[:-1].split("\n"), start=1):
        if not line.strip():
            raise CheckSetError(source, number, "blank line; every line holds one JSON object")
        try:
            value = json.loads(line, object_pairs_hook=_object_without_duplicates)
        except _LineError as error:
            raise CheckSetError(source, number, str(error)) from error
        except json.JSONDecodeError as error:
            raise CheckSetError(source, number, f"not JSON: {error.msg} at column {error.colno}") from error
        if not isinstance(value, dict):
            raise CheckSetError(source, number, "the line is not a JSON object")
        request_id = value.get("id")
        if not isinstance(request_id, str) or not request_id:
            raise CheckSetError(source, number, '"id" must be a non-empty string')
        first = seen_ids.setdefault(request_id, number)
        if first != number:
            raise CheckSetError(source, number, f'id "{request_id}" already stands on line {first}')
        objects.append((number, value))
    return objects


def _check_keys(value: dict, expected: tuple[str, ...], what: str, source: str, number: int) -> None:
    keys = tuple(value)
    unknown = [key for key in keys if key not in expected]
    if unknown:
        raise CheckSetError(source, number, f'{what} carries unknown key(s) {", ".join(unknown)}')
    missing = [key for key in expected if key not in value]
    if missing:
        raise CheckSetError(source, number, f'{what} lacks key(s) {", ".join(missing)}')
    if keys != expected:
        raise CheckSetError(
            source,
            number,
            f'{what} has its keys in the order {", ".join(keys)}; required is {", ".join(expected)}',
        )


def _parse_text(value: dict, source: str, number: int) -> TokenizerText:
    _check_keys(value, _TEXT_KEYS, "the line", source, number)
    for key in ("group", "source"):
        if not isinstance(value[key], str) or not value[key]:
            raise CheckSetError(source, number, f'"{key}" must be a non-empty string')
    if not isinstance(value["text"], str):
        raise CheckSetError(source, number, '"text" must be a string; the empty string is allowed')
    return TokenizerText(value["id"], value["group"], value["source"], value["text"])


def _parse_conversation(value: dict, source: str, number: int) -> Conversation:
    _check_keys(value, _CONVERSATION_KEYS, "the line", source, number)
    messages = value["messages"]
    if not isinstance(messages, list) or not messages:
        raise CheckSetError(source, number, '"messages" must be a non-empty list')
    parsed = []
    for message in messages:
        if not isinstance(message, dict):
            raise CheckSetError(source, number, 'every entry of "messages" must be an object')
        expected = _MESSAGE_KEYS_WITH_REASONING if "reasoning_content" in message else _MESSAGE_KEYS
        _check_keys(message, expected, "a message", source, number)
        if message["role"] not in MESSAGE_ROLES:
            raise CheckSetError(source, number, f'a message\'s "role" must be one of {", ".join(MESSAGE_ROLES)}')
        if "reasoning_content" in message and message["role"] != "assistant":
            raise CheckSetError(source, number, '"reasoning_content" stands on assistant messages only')
        for key in expected[1:]:
            if not isinstance(message[key], str):
                raise CheckSetError(source, number, f'a message\'s "{key}" must be a string')
        parsed.append(ChatMessage(message["role"], message["content"], message.get("reasoning_content")))
    if not isinstance(value["template_vars"], dict):
        raise CheckSetError(source, number, '"template_vars" must be an object')
    if type(value["add_generation_prompt"]) is not bool:
        raise CheckSetError(source, number, '"add_generation_prompt" must be true or false')
    if not isinstance(value["note"], str) or not value["note"]:
        raise CheckSetError(source, number, '"note" must be a non-empty string')
    return Conversation(
        id=value["id"],
        messages=tuple(parsed),
        template_vars=value["template_vars"],
        add_generation_prompt=value["add_generation_prompt"],
        note=value["note"],
    )


class _LineError(ValueError):
    """Raised from inside the JSON decoder's hook."""


def _object_without_duplicates(pairs: list[tuple[str, Any]]) -> dict:
    result: dict = {}
    for key, value in pairs:
        if key in result:
            raise _LineError(f'key "{key}" stands twice in one object')
        result[key] = value
    return result
