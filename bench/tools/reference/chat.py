"""Reference chat records: the rendered prompt of every check conversation
through the published `chat_template.jinja`, for the two generative models.

    bench/.venv/bin/python -B -m bench.tools.reference.chat [--model NAME] [--force]
    bench/.venv/bin/python -B -m bench.tools.reference.chat --check [--model NAME]

The template file the manifest names is rendered by transformers' own Jinja
environment (`apply_chat_template` with the file's text passed as the
template), so the reference is the engine the publishers' model cards run,
with the file asima reads. The special tokens the template refers to
(`bos_token`, `eos_token`) come from `tokenizer_config.json`.

Tokenizer. The tokenizer object is built from the manifest's `tokenizer.json`
through the `tokenizers` backend (`PreTrainedTokenizerFast(tokenizer_file=...)`),
the file and library step 10 recorded with. It is not taken from
`AutoTokenizer`: under transformers 5.22 that call gives the 14B model the
`MistralCommonBackend` class, which renders with mistral_common instead of the
Jinja file (no default system message, two conversations refused), and the
`LlamaTokenizerFast` class that `tokenizer_config.json` names replaces the
file's pre-tokenizer with Metaspace and splits the text differently (read on
2026-11-09: 14 624 tokens for a prompt that `tokenizer.json` and the
publisher's `tekken.json` both count at about 11 500). The record names the
class `AutoTokenizer` would have chosen and whether its ids agree.

Record, `bench/reference/<dir>/chat.json`:

    {
      "schema": 1,
      "model": "qwen3.5:9b",
      "check_set": {"path": "bench/checksets/chat/conversations.jsonl", "sha256": "..."},
      "template": {"path": "models/qwen3.5-9b/chat_template.jinja", "sha256": "..."},
      "tokenizer": {"path": "models/qwen3.5-9b/tokenizer.json", "sha256": "..."},
      "producer": {"library": "transformers", "version": "...", "tokenizer_class": "...",
                   "rendered_with": "...", "special_tokens": {...}},
      "templates": {                      # the two templates of the 9B model (plan step 11)
        "file": {"path": "...", "sha256": "..."},
        "tokenizer_config": {"present": true, "identical_to_file": true},
        "auto_tokenizer": {"class": "Qwen3_5Tokenizer", "chat_template_equals": "file and tokenizer_config"}
      },
      "default_system_message": {...} | null,   # what the template inserts when the first
                                                # message is no system message (14B)
      "system_prompt_file": {...},               # SYSTEM_PROMPT.txt against that text (14B)
      "conversations": [
        {"id": "c-001", "messages": [...], "template_vars": {}, "add_generation_prompt": true,
         "rendered": "...", "error": null},
        ...
      ]
    }

`conversations` stand in file order, one per line, each carrying its input
beside the output so that `template-check` (plan step 48) reads this one file
and parses no check set. `rendered` is the prompt as a string; where the
template itself raises, `rendered` is null and `error` carries the message,
which is then the reference's result for that conversation.

`default_system_message` holds, for a template that inserts one, the text
between the system markers of a rendering of one user message without a
system message, its SHA-256 and the ids of the check conversations whose
rendered prompt carries it. `system_prompt_file` records whether
`SYSTEM_PROMPT.txt` equals that text; the manifest does not list the file and
nothing is fetched, so the record states that the comparison was not made
when the file is absent.

Check. `--check` renders every conversation of a complete model again and
compares with the record character for character.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from bench.harness import manifest as manifests
from bench.harness.checksets import ChatCheckSet, Conversation, read_chat_file
from bench.tools import reference
from bench.tools.reference import (
    DEFAULT_CHECKSETS,
    DEFAULT_MANIFEST,
    DEFAULT_MODELS_ROOT,
    DEFAULT_REFERENCE,
    SCHEMA,
    Record,
    ReferenceError,
    sha256_of,
    write_entries_json,
)

RUNNER = "chat"
CHAT_RECORD = "chat.json"
EXPECTED_FILES = (CHAT_RECORD,)
CHAT_CHECK_SET = "chat/conversations.jsonl"
TEMPLATE_FILE = "chat_template.jinja"
TOKENIZER_CONFIG_FILE = "tokenizer_config.json"
SYSTEM_PROMPT_FILE = "SYSTEM_PROMPT.txt"
# The special tokens a template may refer to, read from tokenizer_config.json.
SPECIAL_TOKEN_KEYS = ("bos_token", "eos_token", "unk_token", "pad_token")
LIBRARIES = ("transformers", "tokenizers", "jinja2")


class ChatTemplate:
    """The tokenizer built from `tokenizer.json` and the template file, with
    what the record says about both."""

    def __init__(self, model: Mapping[str, Any], directory: Path) -> None:
        from transformers import PreTrainedTokenizerFast

        self.model = model
        self.directory = directory
        self.tokenizer_path = directory / model["tokenizer"]["file"]
        self.template_path = directory / TEMPLATE_FILE
        config_path = directory / TOKENIZER_CONFIG_FILE
        for path in (self.tokenizer_path, self.template_path, config_path):
            if not path.is_file():
                raise ReferenceError(f"{model['name']}: {path} is missing; run make fetch-models")
        self.template = self.template_path.read_text(encoding="utf-8")
        self.config = json.loads(config_path.read_text(encoding="utf-8"))
        self.special_tokens = {
            key: _token_string(self.config[key]) for key in SPECIAL_TOKEN_KEYS if self.config.get(key) is not None
        }
        self.tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(self.tokenizer_path), **self.special_tokens)
        self.tokenizer_class = type(self.tokenizer).__name__

    def render(self, messages: Sequence[Mapping[str, Any]], template_vars: Mapping[str, Any], add_generation_prompt: bool) -> str:
        return self.tokenizer.apply_chat_template(
            [dict(message) for message in messages],
            chat_template=self.template,
            add_generation_prompt=add_generation_prompt,
            tokenize=False,
            **dict(template_vars),
        )

    def encode(self, text: str) -> list[int]:
        """The ids of a rendered prompt: the template has already placed the
        special tokens, so none is added."""
        return list(self.tokenizer(text, add_special_tokens=False)["input_ids"])

    def templates_comparison(self) -> dict:
        """The template in the file against the one in tokenizer_config.json,
        and what AutoTokenizer's own object renders with."""
        from transformers import AutoTokenizer

        in_config = self.config.get("chat_template")
        comparison: dict[str, Any] = {
            "file": {"path": str(self.template_path), "sha256": sha256_of(self.template_path)},
            "tokenizer_config": {
                "present": in_config is not None,
                "identical_to_file": (in_config == self.template) if isinstance(in_config, str) else None,
            },
        }
        try:
            auto = AutoTokenizer.from_pretrained(str(self.directory))
        except Exception as error:  # the comparison is diagnostic; the reference renders with the file
            comparison["auto_tokenizer"] = {"class": None, "error": f"{type(error).__name__}: {str(error)[:200]}"}
            return comparison
        loaded = getattr(auto, "chat_template", None)
        equals = []
        if isinstance(loaded, str):
            if loaded == self.template:
                equals.append("file")
            if isinstance(in_config, str) and loaded == in_config:
                equals.append("tokenizer_config")
        comparison["auto_tokenizer"] = {
            "class": type(auto).__name__,
            "chat_template_equals": " and ".join(equals) if equals else ("none" if loaded is None else "neither"),
        }
        return comparison

    def default_system_message(self) -> dict | None:
        """The text the template inserts for a conversation without a system
        message, read from a rendering of one user message."""
        probe = "probe"
        with_default = self.render([{"role": "user", "content": probe}], {}, True)
        with_system = self.render([{"role": "system", "content": "s"}, {"role": "user", "content": probe}], {}, True)
        start, end = "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]"
        if start not in with_default or end not in with_default:
            return None
        text = with_default[with_default.index(start) + len(start): with_default.index(end)]
        if not text or text in with_system:
            return None
        return {
            "markers": [start, end],
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "text": text,
        }


def _token_string(value: Any) -> str:
    """A special token in tokenizer_config.json is a string or an object with
    `content`."""
    if isinstance(value, str):
        return value
    if isinstance(value, dict) and isinstance(value.get("content"), str):
        return value["content"]
    raise ReferenceError(f"a special token in {TOKENIZER_CONFIG_FILE} is neither a string nor an object with content: {value!r}")


def render_conversations(chat: ChatTemplate, check_set: ChatCheckSet) -> list[dict]:
    entries = []
    for conversation in check_set.conversations:
        entry = conversation_entry(conversation)
        try:
            entry["rendered"] = chat.render(entry["messages"], conversation.template_vars, conversation.add_generation_prompt)
            entry["error"] = None
        except Exception as error:  # the template's own error is the reference's result
            entry["rendered"] = None
            entry["error"] = f"{type(error).__name__}: {' '.join(str(error).split())[:500]}"
        entries.append(entry)
    return entries


def conversation_entry(conversation: Conversation) -> dict:
    messages = []
    for message in conversation.messages:
        entry = {"role": message.role}
        if message.reasoning_content is not None:
            entry["reasoning_content"] = message.reasoning_content
        entry["content"] = message.content
        messages.append(entry)
    return {
        "id": conversation.id,
        "messages": messages,
        "template_vars": dict(conversation.template_vars),
        "add_generation_prompt": conversation.add_generation_prompt,
    }


def system_prompt_comparison(directory: Path, default: dict | None) -> dict:
    path = directory / SYSTEM_PROMPT_FILE
    result: dict[str, Any] = {"path": str(path), "present": path.is_file()}
    if not path.is_file():
        result["agrees_with_template_default"] = None
        if default is None:
            result["note"] = f"the template inserts no default system message and no {SYSTEM_PROMPT_FILE} lies in the model directory; nothing to compare"
        else:
            result["note"] = (
                f"{SYSTEM_PROMPT_FILE} is not listed in the manifest and nothing is fetched, so the comparison "
                "with the template's default system message was not made"
            )
        return result
    text = path.read_text(encoding="utf-8")
    result["sha256"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
    if default is None:
        result["agrees_with_template_default"] = None
        result["note"] = "the template inserts no default system message"
    else:
        result["agrees_with_template_default"] = text == default["text"]
        result["agrees_after_stripping_whitespace"] = text.strip() == default["text"].strip()
    return result


def chat_record(chat: ChatTemplate, check_set: ChatCheckSet, entries: list[dict]) -> dict:
    from importlib.metadata import version

    default = chat.default_system_message()
    if default is not None:
        default["conversations_carrying_it"] = [
            entry["id"] for entry in entries if entry["rendered"] is not None and default["text"] in entry["rendered"]
        ]
    return {
        "schema": SCHEMA,
        "model": chat.model["name"],
        "check_set": {"path": check_set.source, "sha256": check_set.sha256},
        "template": {"path": str(chat.template_path), "sha256": sha256_of(chat.template_path)},
        "tokenizer": {"path": str(chat.tokenizer_path), "sha256": sha256_of(chat.tokenizer_path)},
        "producer": {
            "library": "transformers",
            "version": version("transformers"),
            "tokenizer_class": chat.tokenizer_class,
            "rendered_with": "apply_chat_template with the text of chat_template.jinja passed as the template",
            "special_tokens": chat.special_tokens,
        },
        "templates": chat.templates_comparison(),
        "default_system_message": default,
        "system_prompt_file": system_prompt_comparison(chat.directory, default),
        "conversations": entries,
    }


def run_model(manifest, model: Mapping[str, Any], check_set: ChatCheckSet, models_root: Path, out_root: Path) -> Record:
    started = time.monotonic()
    directory = out_root / model["dir"]
    model_dir = reference.model_directory(manifest, model, models_root)
    chat = ChatTemplate(model, model_dir)
    entries = render_conversations(chat, check_set)
    data = chat_record(chat, check_set, entries)
    write_entries_json(directory / CHAT_RECORD, data, "conversations")
    record = Record(
        model=model["name"],
        runner=RUNNER,
        producer={
            "libraries": reference.library_versions(LIBRARIES),
            "tokenizer_class": chat.tokenizer_class,
            "template": data["template"],
            "templates": data["templates"],
            "system_prompt_file": data["system_prompt_file"],
        },
    )
    record.add_file(directory, CHAT_RECORD)
    failed = [entry["id"] for entry in entries if entry["rendered"] is None]
    record.notes.append(
        f"{len(entries) - len(failed)} of {len(entries)} conversations rendered"
        + (f"; the template raised for {', '.join(failed)}" if failed else "")
    )
    templates = data["templates"]
    if templates["tokenizer_config"]["present"]:
        record.notes.append(
            "tokenizer_config.json carries a chat template "
            + ("identical to" if templates["tokenizer_config"]["identical_to_file"] else "different from")
            + " chat_template.jinja"
        )
    else:
        record.notes.append("tokenizer_config.json carries no chat template; chat_template.jinja is the one template")
    auto = templates["auto_tokenizer"]
    record.notes.append(f"AutoTokenizer gives {auto.get('class')}, whose chat_template equals: {auto.get('chat_template_equals', auto.get('error'))}")
    default = data["default_system_message"]
    if default is not None:
        record.notes.append(
            f"the template inserts a default system message of {len(default['text'])} characters; "
            f"carried by {', '.join(default['conversations_carrying_it'])}"
        )
    record.notes.append(data["system_prompt_file"].get("note") or f"SYSTEM_PROMPT.txt agrees with the template's default: {data['system_prompt_file']['agrees_with_template_default']}")
    record.timings["total_seconds"] = time.monotonic() - started
    reference.write_record(directory, record)
    return record


def check_model(manifest, model: Mapping[str, Any], check_set: ChatCheckSet, models_root: Path, out_root: Path) -> list[str]:
    """Render every conversation again and compare with the record."""
    name = model["name"]
    directory = out_root / model["dir"]
    if not reference.is_complete(directory, RUNNER, EXPECTED_FILES):
        return [f"{name}: the chat record is not complete; run make reference PART=generation"]
    recorded = json.loads((directory / CHAT_RECORD).read_text(encoding="utf-8"))
    if recorded["check_set"]["sha256"] != check_set.sha256:
        return [f"{name}: the check set changed since the record was written"]
    chat = ChatTemplate(model, reference.model_directory(manifest, model, models_root))
    if sha256_of(chat.template_path) != recorded["template"]["sha256"]:
        return [f"{name}: the template file changed since the record was written"]
    fresh = {entry["id"]: entry for entry in render_conversations(chat, check_set)}
    problems = []
    for old in recorded["conversations"]:
        new = fresh.get(old["id"])
        if new is None:
            problems.append(f"{name} {old['id']}: not in the check set any more")
        elif new["rendered"] != old["rendered"] or new["error"] != old["error"]:
            problems.append(f"{name} {old['id']}: the rendering differs from the record")
    return problems


def main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="bench/.venv/bin/python -B -m bench.tools.reference.chat",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--model", help="one model, by name or directory name; default: both generative models")
    parser.add_argument("--check", action="store_true", help="render every conversation of a complete model again and compare")
    parser.add_argument("--force", action="store_true", help="write a complete model's record again")
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST)
    parser.add_argument("--models-root", default=DEFAULT_MODELS_ROOT)
    parser.add_argument("--checksets", default=DEFAULT_CHECKSETS)
    parser.add_argument("--out", default=DEFAULT_REFERENCE, help="the reference directory")
    options = parser.parse_args(arguments)

    def log(message: str) -> None:
        print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)

    try:
        manifest = reference.load_manifest(options.manifest)
        models = reference.select_models(manifest, options.model, manifests.PART_GENERATION)
        check_set = read_chat_file(Path(options.checksets) / CHAT_CHECK_SET)
    except Exception as error:
        print(f"FAILED  {error}", file=sys.stderr)
        return 1
    models = [model for model in models if manifests.part_of(model) == manifests.PART_GENERATION]
    if not models:
        print("FAILED  no generative model selected", file=sys.stderr)
        return 1

    failures = 0
    for model in models:
        try:
            if options.check:
                problems = check_model(manifest, model, check_set, Path(options.models_root), Path(options.out))
                for problem in problems:
                    print(f"FAILED  {problem}", file=sys.stderr)
                failures += bool(problems)
                if not problems:
                    log(f"{model['name']}: chat check passed, {len(check_set.conversations)} conversations render as recorded")
                continue
            directory = Path(options.out) / model["dir"]
            if not options.force and reference.is_complete(directory, RUNNER, EXPECTED_FILES):
                log(f"{model['name']}: chat record complete, skipped")
                continue
            record = run_model(manifest, model, check_set, Path(options.models_root), Path(options.out))
            log(f"{model['name']}: chat record written in {record.timings['total_seconds']:.1f}s")
            for note in record.notes:
                log(f"  {note}")
        except ReferenceError as error:
            failures += 1
            print(f"FAILED  {error}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
