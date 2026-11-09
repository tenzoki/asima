"""Build the request sets of the measurement harness from a set description.

    bench/.venv/bin/python -m bench.tools.request_sets build [--model NAME]
    bench/.venv/bin/python -m bench.tools.request_sets units --model NAME --document D5 --language EN [--unit paragraph|title|article]

The tool implements b.0 of the report `261109-1831-request-sets-and-comparison-protocol.md`
once: the unit lists per document and language (`bench.tools.eurlex_units`),
token counting per kind with the tokenizer file the manifest names, the
packer and the stream, and the two fill rules of b.5 and b.6 for the
generative models. It runs with the environment of bench/.venv, because it
counts with `tokenizers` and renders chat templates through the same code as
the publishers' reference implementation (`transformers`).

`build` reads the set description, writes `<out>/<dir>/requests.jsonl` for
each model it describes and the facts file `<out>/<dir>/facts.json` beside it.
The same pages, tokenizer files and description give the same bytes. `units`
lists the units of one document in one language as JSON lines, each with its
token count under the model's counting rule, for the authors of the check sets.

Set description
---------------

A TOML file, by default `bench/requests/sets.toml`. A key this tool does not
name is refused.

    schema = 1

    [[sets]]
    model = "multilingual-e5-base"      # a name or directory name of the manifest
    languages = ["EN", "DE"]            # the requests of a block take these in
                                        # turn: the first request the first
                                        # language, the second the second, ...

    [[sets.blocks]]                     # blocks are numbered in order; the ids
    kind = "embed"                      # e-001, e-002, ... run on across them
    role = "passage"                    # embed only: query | passage
    texts_per_request = [4, 8, 8, 16]   # one entry per request of the block
    unit = "packed"                     # packed | paragraph | title
    documents = ["D1", "D2", "D3", "D4"]   # keys of the manifest's sources, in order
    pack = { target = 200, max = 256, min = 100 }   # unit = "packed" only

    [[sets.blocks]]
    kind = "embed"
    role = "passage"
    texts_per_request = [64, 64, 64, 64, 64, 64, 64, 64]
    unit = "paragraph"                  # one paragraph per text, in document order
    documents = ["D4"]
    length = { min = 8, max = 64 }      # paragraph and title: keep a unit whose
                                        # count lies in the range; either bound
                                        # may be left out

    [[sets.blocks]]
    kind = "embed"
    role = "query"
    texts_per_request = [11, 11]
    unit = "title"                      # one article title per text; an exact
    documents = ["D1", "D2", "D3", "D4"]   # duplicate within a language is dropped
    length = { max = 48 }

    [[sets.blocks]]
    kind = "label_tokens"               # as embed, without role
    texts_per_request = [24, 24]
    unit = "packed"
    documents = ["D1", "D2", "D3", "D4"]
    pack = { target = 510, max = 510, min = 384 }

    [[sets.blocks]]
    kind = "label_pairs"
    premises_per_request = [32, 32]     # every premise is paired with every hypothesis
    unit = "paragraph"
    documents = ["D1"]
    length = { min = 8, max = 64 }      # counted on the premise alone, without special tokens
    hypotheses = ["This sentence imposes an obligation on a contracting authority.", "..."]

    [[sets.blocks]]
    kind = "generate"
    fill = "briefing"                   # briefing (b.5) | report (b.6)
    system = "You fill briefing sheets from source excerpts. ..."
    user = "Briefing sheet {n}: {title}\\n\\n## Task\\n..."   # with the slots below
    requests = [{ document = "D1", language = "EN" }, { document = "D3", language = "DE" }]
    prompt_window = { min = 11382, max = 11612 }   # tokens of the rendered prompt
    template_vars = {}
    max_tokens = 857
    temperature = 0

Counting, as b.0 states it. `embed`: the model's prefix for the role followed
by the text, special tokens included. `label_tokens`: the text alone, without
special tokens. `label_pairs`: the pair as the model encodes it, special
tokens included. Generation: the messages rendered through the published
`chat_template.jinja` with `add_generation_prompt` true and the block's
`template_vars`, counted without further special tokens. Truncation and
padding are off.

Packing. `pack(target, max, min)` over the paragraphs of one document, joined
by a single line feed: append the next paragraph while the count stays at or
under `max`; close the text once the count has reached `target` or the next
paragraph would exceed `max`; a paragraph that alone exceeds `max` is skipped
and closes the open text; a closed text under `min` is discarded. No text
crosses a document boundary. A stream for a language is the sequence of units
a block's rule yields over its documents in the order given; the requests of
that language take consecutive units from it and never reuse one. A stream
that runs out stops the build with the block, the request and the shortfall
named.

Fill rules. The user message carries slots, written `{name}`; a brace pair
that is not a slot of the rule stays as it is.

- `briefing`: slots `{n}` (the request's number in the block, from 1),
  `{title}` (the document's title in the manifest), `{fields}`, `{excerpts}`
  and `{context}`. The fields are the first 24 articles whose body holds at
  least 60 words; a field's name is the article title, its excerpt the body's
  paragraphs joined by line feeds and cut after the last paragraph that keeps
  the excerpt at or under 380 tokens. `{fields}` is the numbered list of the
  names, `{excerpts}` one `### name` heading and excerpt per field. The
  preamble paragraphs are then appended to `{context}` one by one, joined by
  line feeds, until the rendered prompt lies in the window; a paragraph that
  would overshoot the window is skipped.
- `report`: slots `{n}`, `{title}` and `{notes}`. Notes are added article by
  article from the first article, one line `- **title**: first paragraph`
  each, until the rendered prompt lies in the window; an article whose line
  would overshoot the window is skipped, as is an article without a body.

Facts file. One JSON object: `model`, `kind`, `tokenizer` (path and SHA-256 of
the tokenizer file read), `chat_template` (the same, generation only),
`sources` (key, language, SHA-256 and fetch date of every page used, from
`bench/sources/pages.json`), `requests_count`, `texts_count` (pairs for
`label_pairs`, prompts for generation), `total_tokens`, `histogram` (counts of
texts, pairs or prompts per bin of 32 tokens) and `requests`: one object per
request in file order with `id`, `tokens` (the sum over the request's texts or
pairs, or the rendered prompt's size), `language`, `texts` (or `pairs`) and
`spans`, the ranges of unit indices used per document (`unit` is `paragraph`,
`title` or `article`; `first` and `last` are inclusive). The protocol runner
reads `id` and `tokens` of a generation set and nothing else.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

from bench.harness import manifest as manifests
from bench.harness.manifest import Manifest
from bench.harness.requests import (
    KIND_EMBED,
    KIND_GENERATE,
    KIND_LABEL_PAIRS,
    KIND_LABEL_TOKENS,
    RequestFileError,
    parse_request_bytes,
)
from bench.tools import eurlex_units
from bench.tools.eurlex_units import Document

SCHEMA = 1

DEFAULT_SETS = "bench/requests/sets.toml"
DEFAULT_OUT = "bench/requests"
DEFAULT_MANIFEST = "bench/models.toml"
DEFAULT_MODELS_ROOT = "models"
DEFAULT_PAGES_RECORD = "bench/sources/pages.json"
REQUEST_FILE = "requests.jsonl"
FACTS_FILE = "facts.json"
CHAT_TEMPLATE_FILE = "chat_template.jinja"

UNIT_PACKED = "packed"
UNIT_PARAGRAPH = "paragraph"
UNIT_TITLE = "title"
UNIT_ARTICLE = "article"
UNITS = (UNIT_PACKED, UNIT_PARAGRAPH, UNIT_TITLE)

FILL_BRIEFING = "briefing"
FILL_REPORT = "report"
FILLS = (FILL_BRIEFING, FILL_REPORT)
# The constants of the two fill rules, b.5 and b.6 of the report.
BRIEFING_FIELDS = 24
BRIEFING_MINIMUM_WORDS = 60
BRIEFING_EXCERPT_TOKENS = 380
_SLOTS = {
    FILL_BRIEFING: ("n", "title", "fields", "excerpts", "context"),
    FILL_REPORT: ("n", "title", "notes"),
}
_SLOT = re.compile(r"\{(n|title|fields|excerpts|context|notes)\}")

ID_PREFIX = {KIND_EMBED: "e", KIND_LABEL_TOKENS: "t", KIND_LABEL_PAIRS: "p", KIND_GENERATE: "g"}
HISTOGRAM_BIN = 32


class RequestSetError(Exception):
    """The description, the inputs or the supply do not allow the build. The
    message names the set, the block and the request where it applies."""


# --- Set description ---------------------------------------------------------


_SET_KEYS = ("model", "languages", "blocks")
_ENCODER_BLOCK_KEYS = (
    "kind",
    "role",
    "texts_per_request",
    "premises_per_request",
    "unit",
    "documents",
    "pack",
    "length",
    "hypotheses",
)
_GENERATE_BLOCK_KEYS = (
    "kind",
    "fill",
    "system",
    "user",
    "requests",
    "prompt_window",
    "template_vars",
    "max_tokens",
    "temperature",
)


def load_description(path: str | Path) -> Mapping[str, Any]:
    try:
        data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as error:
        raise RequestSetError(f"{path}: not a TOML file: {error}") from error
    found = description_problems(data)
    if found:
        raise RequestSetError(f"{path}: " + "; ".join(found))
    return data


def description_problems(data: Mapping[str, Any]) -> list[str]:
    """Name everything in which the description breaks the format above."""
    found: list[str] = []
    _unknown(data, ("schema", "sets"), "the description", found)
    if data.get("schema") != SCHEMA or type(data.get("schema")) is not int:
        found.append(f"schema must be {SCHEMA}")
    sets = data.get("sets")
    if not isinstance(sets, list) or not sets:
        found.append("sets must be a non-empty array of tables")
        return found
    models = [entry.get("model") for entry in sets if isinstance(entry, dict)]
    for model in sorted({model for model in models if isinstance(model, str)}):
        if models.count(model) > 1:
            found.append(f'the model "{model}" has more than one set')
    for index, entry in enumerate(sets):
        where = f'set "{entry.get("model")}"' if isinstance(entry, dict) and isinstance(entry.get("model"), str) else f"sets[{index}]"
        if not isinstance(entry, dict):
            found.append(f"{where} must be a table")
            continue
        _unknown(entry, _SET_KEYS, where, found)
        if not isinstance(entry.get("model"), str) or not entry["model"]:
            found.append(f"{where}: model must be a non-empty string")
        languages = entry.get("languages")
        if not _is_language_list(languages):
            found.append(f"{where}: languages must be a non-empty list of distinct two-letter upper-case codes")
            languages = []
        blocks = entry.get("blocks")
        if not isinstance(blocks, list) or not blocks:
            found.append(f"{where}: blocks must be a non-empty array of tables")
            continue
        kinds = set()
        for number, block in enumerate(blocks, start=1):
            here = f"{where}, block {number}"
            if not isinstance(block, dict):
                found.append(f"{here} must be a table")
                continue
            kinds.add(block.get("kind"))
            _block_problems(block, here, languages, found)
        if len(kinds) > 1:
            found.append(f"{where}: every block must be of one kind, found {', '.join(sorted(str(kind) for kind in kinds))}")
    return found


def _block_problems(block: Mapping, here: str, languages: Sequence[str], found: list[str]) -> None:
    kind = block.get("kind")
    if kind not in ID_PREFIX:
        found.append(f"{here}: kind must be one of {', '.join(ID_PREFIX)}")
        return
    if kind == KIND_GENERATE:
        _generate_block_problems(block, here, languages, found)
        return
    _unknown(block, _ENCODER_BLOCK_KEYS, here, found)
    if kind == KIND_EMBED:
        if block.get("role") not in ("query", "passage"):
            found.append(f"{here}: role must be query or passage")
    elif "role" in block:
        found.append(f"{here}: role stands on embed blocks only")
    counts_key = "premises_per_request" if kind == KIND_LABEL_PAIRS else "texts_per_request"
    other_key = "texts_per_request" if kind == KIND_LABEL_PAIRS else "premises_per_request"
    if other_key in block:
        found.append(f"{here}: {other_key} does not stand on a {kind} block; use {counts_key}")
    counts = block.get(counts_key)
    if not isinstance(counts, list) or not counts or not all(_is_count(count) for count in counts):
        found.append(f"{here}: {counts_key} must be a non-empty list of integers of at least 1, one per request")
    unit = block.get("unit")
    if unit not in UNITS:
        found.append(f"{here}: unit must be one of {', '.join(UNITS)}")
    documents = block.get("documents")
    if not isinstance(documents, list) or not documents or not all(isinstance(key, str) and key for key in documents):
        found.append(f"{here}: documents must be a non-empty list of source keys")
    if unit == UNIT_PACKED:
        pack = block.get("pack")
        if not isinstance(pack, dict) or set(pack) != {"target", "max", "min"} or not all(_is_count(pack[key]) for key in pack):
            found.append(f"{here}: pack must be a table with target, max and min, integers of at least 1")
        elif not pack["min"] <= pack["target"] <= pack["max"]:
            found.append(f"{here}: pack needs min <= target <= max")
        if "length" in block:
            found.append(f"{here}: length stands on paragraph and title blocks; a packed block takes pack")
    elif unit in (UNIT_PARAGRAPH, UNIT_TITLE):
        if "pack" in block:
            found.append(f"{here}: pack stands on packed blocks only")
        length = block.get("length", {})
        if (
            not isinstance(length, dict)
            or not set(length) <= {"min", "max"}
            or not all(_is_count(value) for value in length.values())
            or ("min" in length and "max" in length and length["min"] > length["max"])
        ):
            found.append(f"{here}: length must be a table of min and/or max, integers of at least 1, min <= max")
    if kind == KIND_LABEL_PAIRS:
        hypotheses = block.get("hypotheses")
        if not isinstance(hypotheses, list) or not hypotheses or not all(isinstance(text, str) and text for text in hypotheses):
            found.append(f"{here}: hypotheses must be a non-empty list of strings")
    elif "hypotheses" in block:
        found.append(f"{here}: hypotheses stand on label_pairs blocks only")


def _generate_block_problems(block: Mapping, here: str, languages: Sequence[str], found: list[str]) -> None:
    _unknown(block, _GENERATE_BLOCK_KEYS, here, found)
    if block.get("fill") not in FILLS:
        found.append(f"{here}: fill must be one of {', '.join(FILLS)}")
    for key in ("system", "user"):
        if not isinstance(block.get(key), str) or not block[key]:
            found.append(f"{here}: {key} must be a non-empty string")
    if isinstance(block.get("user"), str) and block.get("fill") in _SLOTS:
        unknown = sorted({slot for slot in _SLOT.findall(block["user"]) if slot not in _SLOTS[block["fill"]]})
        if unknown:
            found.append(f"{here}: the user message names the slot(s) {', '.join(unknown)}, which the rule {block['fill']} does not fill")
    requests = block.get("requests")
    if not isinstance(requests, list) or not requests:
        found.append(f"{here}: requests must be a non-empty list of tables with document and language")
    else:
        for number, request in enumerate(requests, start=1):
            if (
                not isinstance(request, dict)
                or set(request) != {"document", "language"}
                or not isinstance(request["document"], str)
                or not isinstance(request["language"], str)
            ):
                found.append(f"{here}, request {number}: needs document and language and nothing else")
            elif languages and request["language"] not in languages:
                found.append(f"{here}, request {number}: language {request['language']} is not among the set's languages")
    window = block.get("prompt_window")
    if (
        not isinstance(window, dict)
        or set(window) != {"min", "max"}
        or not all(_is_count(window[key]) for key in window)
        or window["min"] > window["max"]
    ):
        found.append(f"{here}: prompt_window must be a table with min and max, integers with min <= max")
    if not isinstance(block.get("template_vars"), dict):
        found.append(f"{here}: template_vars must be a table, {{}} for none")
    if not _is_count(block.get("max_tokens")):
        found.append(f"{here}: max_tokens must be an integer of at least 1")
    temperature = block.get("temperature")
    if type(temperature) not in (int, float) or temperature < 0:
        found.append(f"{here}: temperature must be a number of at least 0")


def _unknown(table: Mapping, allowed: Sequence[str], where: str, found: list[str]) -> None:
    unknown = [key for key in table if key not in allowed]
    if unknown:
        found.append(f"{where} carries unknown key(s) {', '.join(unknown)}")


def _is_count(value: Any) -> bool:
    return type(value) is int and value >= 1


def _is_language_list(value: Any) -> bool:
    return (
        isinstance(value, list)
        and bool(value)
        and all(isinstance(code, str) and re.fullmatch(r"[A-Z]{2}", code) for code in value)
        and len(set(value)) == len(value)
    )


# --- Counting ----------------------------------------------------------------


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class Counter:
    """Token counts under the rules of b.0 for one model."""

    def __init__(self, model: Mapping[str, Any], tokenizer_path: Path, template_path: Path | None) -> None:
        from tokenizers import Tokenizer

        self.model = model
        self.tokenizer_path = tokenizer_path
        self.template_path = template_path
        try:
            self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        except Exception as error:  # the library raises its own exception type
            raise RequestSetError(f"{tokenizer_path}: cannot load the tokenizer: {error}") from error
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        self._template: str | None = None
        self._render: Callable[..., Any] | None = None

    def _count(self, text: str, pair: str | None = None, *, special: bool) -> int:
        return len(self.tokenizer.encode(text, pair, add_special_tokens=special).ids)

    def embed(self, text: str, role: str) -> int:
        prefix = self.model[f"{role}_prefix"]
        return self._count(prefix + text, special=True)

    def label_tokens(self, text: str) -> int:
        return self._count(text, special=False)

    def label_pairs(self, premise: str, hypothesis: str) -> int:
        return self._count(premise, hypothesis, special=True)

    def plain(self, text: str) -> int:
        """The text alone, without special tokens: the count the fill rules
        use for an excerpt."""
        return self._count(text, special=False)

    def render(self, messages: Sequence[Mapping[str, str]], template_vars: Mapping[str, Any]) -> str:
        if self.template_path is None:
            raise RequestSetError(f"{self.model['name']}: no chat template; the manifest lists none")
        if self._render is None:
            from transformers.utils.chat_template_utils import render_jinja_template

            self._template = self.template_path.read_text(encoding="utf-8")
            self._render = render_jinja_template
        rendered, _ = self._render(
            conversations=[list(messages)],
            chat_template=self._template,
            add_generation_prompt=True,
            **dict(template_vars),
        )
        return rendered[0]

    def prompt(self, messages: Sequence[Mapping[str, str]], template_vars: Mapping[str, Any]) -> tuple[str, int]:
        rendered = self.render(messages, template_vars)
        return rendered, self._count(rendered, special=False)

    def by_kind(self, kind: str, role: str | None) -> Callable[[str], int]:
        """The count of one text under the kind's rule, for streams and listings."""
        if kind == KIND_EMBED:
            return lambda text: self.embed(text, role or "passage")
        if kind == KIND_LABEL_TOKENS:
            return self.label_tokens
        # A pair block filters its premises alone, without special tokens (b.4).
        return self.plain


def counter_for(model: Mapping[str, Any], loaded: Manifest, models_root: Path) -> Counter:
    tokenizer_path = loaded.location(manifests.tokenizer_entry(model), models_root)
    template_path = None
    for entry in manifests.file_entries(model):
        if entry.role == manifests.ROLE_MODEL and entry.path == CHAT_TEMPLATE_FILE:
            template_path = loaded.location(entry, models_root)
    if not tokenizer_path.is_file():
        raise RequestSetError(f"{model['name']}: tokenizer file {tokenizer_path} is missing; run make fetch-models")
    if template_path is not None and not template_path.is_file():
        raise RequestSetError(f"{model['name']}: chat template {template_path} is missing; run make fetch-models")
    return Counter(model, tokenizer_path, template_path)


# --- Pages -------------------------------------------------------------------


class Pages:
    """The fetched source pages, read through `bench/sources/pages.json` and
    checked against the hashes it records."""

    def __init__(self, record_path: Path) -> None:
        self.record_path = record_path
        try:
            data = json.loads(record_path.read_text(encoding="utf-8"))
        except OSError as error:
            raise RequestSetError(f"{record_path}: {error.strerror}; run make fetch-models") from error
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            raise RequestSetError(f"{record_path}: not a JSON file: {error}") from error
        pages = data.get("pages") if isinstance(data, dict) else None
        if not isinstance(pages, list):
            raise RequestSetError(f'{record_path}: no list under the key "pages"')
        self.records: dict[tuple[str, str], Mapping[str, Any]] = {
            (page["key"], page["language"]): page for page in pages
        }
        self._documents: dict[tuple[str, str], Document] = {}

    @classmethod
    def in_memory(
        cls, records: Mapping[tuple[str, str], Mapping[str, Any]], documents: Mapping[tuple[str, str], Document]
    ) -> "Pages":
        """Pages that were never fetched: for the tests."""
        pages = cls.__new__(cls)
        pages.record_path = Path("<in memory>")
        pages.records = dict(records)
        pages._documents = dict(documents)
        return pages

    def record(self, key: str, language: str) -> Mapping[str, Any]:
        try:
            return self.records[(key, language)]
        except KeyError:
            raise RequestSetError(f"{self.record_path}: no page for document {key} in {language}") from None

    def document(self, key: str, language: str) -> Document:
        if (key, language) not in self._documents:
            record = self.record(key, language)
            path = Path(record["path"])
            if not path.is_file():
                raise RequestSetError(f"{path}: the page of {key} in {language} is missing; run make fetch-models")
            actual = sha256_of(path)
            if actual != record["sha256"]:
                raise RequestSetError(
                    f"{path}: the page changed since it was fetched; SHA-256 is {actual}, recorded is {record['sha256']}"
                )
            self._documents[(key, language)] = eurlex_units.extract_file(str(path))
        return self._documents[(key, language)]

    def source_facts(self, used: Sequence[tuple[str, str]]) -> list[dict]:
        facts = []
        for key, language in used:
            record = self.record(key, language)
            facts.append(
                {"key": key, "language": language, "sha256": record["sha256"], "fetched": record["fetched"]}
            )
        return facts


# --- Units and streams -------------------------------------------------------


@dataclass(frozen=True)
class Unit:
    """One text a stream yields, with where it came from."""

    text: str
    document: str
    unit: str  # paragraph | title
    first: int
    last: int
    tokens: int


def pack(
    paragraphs: Sequence[str],
    count: Callable[[str], int],
    *,
    target: int,
    maximum: int,
    minimum: int,
    document: str,
) -> Iterator[Unit]:
    """The packer of b.0 over the paragraphs of one document."""
    open_paragraphs: list[str] = []
    open_first = 0
    open_count = 0

    def close() -> Iterator[Unit]:
        nonlocal open_paragraphs, open_count
        if open_paragraphs and open_count >= minimum:
            yield Unit(
                text="\n".join(open_paragraphs),
                document=document,
                unit=UNIT_PARAGRAPH,
                first=open_first,
                last=open_first + len(open_paragraphs) - 1,
                tokens=open_count,
            )
        open_paragraphs, open_count = [], 0

    for index, paragraph in enumerate(paragraphs):
        alone = count(paragraph)
        if alone > maximum:
            yield from close()
            continue
        if open_paragraphs:
            joined = "\n".join(open_paragraphs + [paragraph])
            together = count(joined)
            if together > maximum:
                yield from close()
                open_paragraphs, open_first, open_count = [paragraph], index, alone
            else:
                open_paragraphs.append(paragraph)
                open_count = together
        else:
            open_paragraphs, open_first, open_count = [paragraph], index, alone
        if open_count >= target:
            yield from close()
    yield from close()


def filtered(
    units: Iterator[tuple[int, str]],
    count: Callable[[str], int],
    *,
    unit: str,
    document: str,
    minimum: int | None,
    maximum: int | None,
) -> Iterator[Unit]:
    for index, text in units:
        tokens = count(text)
        if minimum is not None and tokens < minimum:
            continue
        if maximum is not None and tokens > maximum:
            continue
        yield Unit(text=text, document=document, unit=unit, first=index, last=index, tokens=tokens)


def stream(block: Mapping[str, Any], language: str, pages: Pages, count: Callable[[str], int]) -> Iterator[Unit]:
    """The stream of one block for one language over its documents in order."""
    length = block.get("length", {})
    seen_titles: set[str] = set()
    for key in block["documents"]:
        document = pages.document(key, language)
        if block["unit"] == UNIT_PACKED:
            yield from pack(
                document.paragraphs,
                count,
                target=block["pack"]["target"],
                maximum=block["pack"]["max"],
                minimum=block["pack"]["min"],
                document=key,
            )
        elif block["unit"] == UNIT_PARAGRAPH:
            yield from filtered(
                enumerate(document.paragraphs),
                count,
                unit=UNIT_PARAGRAPH,
                document=key,
                minimum=length.get("min"),
                maximum=length.get("max"),
            )
        else:
            titles = []
            for index, article in enumerate(document.articles):
                if article.title in seen_titles:
                    continue
                seen_titles.add(article.title)
                titles.append((index, article.title))
            yield from filtered(
                iter(titles), count, unit=UNIT_TITLE, document=key, minimum=length.get("min"), maximum=length.get("max")
            )


def spans_of(units: Sequence[tuple[str, str, int, int]]) -> list[dict]:
    """Merge (document, unit, first, last) tuples that follow on from each other."""
    spans: list[dict] = []
    for document, unit, first, last in units:
        if spans and spans[-1]["document"] == document and spans[-1]["unit"] == unit and spans[-1]["last"] + 1 >= first:
            spans[-1]["last"] = max(spans[-1]["last"], last)
        else:
            spans.append({"document": document, "unit": unit, "first": first, "last": last})
    return spans


# --- Building one set --------------------------------------------------------


@dataclass
class Built:
    model: Mapping[str, Any]
    kind: str
    lines: list[dict] = field(default_factory=list)
    facts: list[dict] = field(default_factory=list)
    lengths: list[int] = field(default_factory=list)  # per text, pair or prompt
    used_pages: list[tuple[str, str]] = field(default_factory=list)


def build_set(description: Mapping[str, Any], loaded: Manifest, pages: Pages, counter: Counter) -> Built:
    model = loaded.model(description["model"])
    kind = description["blocks"][0]["kind"]
    if kind != model["kind"]:
        raise RequestSetError(
            f'set "{description["model"]}": its blocks are of kind {kind}, the manifest gives the model the kind {model["kind"]}'
        )
    built = Built(model=model, kind=kind)
    number = 0
    for block_number, block in enumerate(description["blocks"], start=1):
        where = f'set "{description["model"]}", block {block_number}'
        if kind == KIND_GENERATE:
            number = _build_generate_block(block, where, built, number, pages, counter, loaded)
        else:
            number = _build_encoder_block(block, where, built, number, description["languages"], pages, counter)
    seen: set[tuple[str, str]] = set()
    built.used_pages = [page for page in built.used_pages if not (page in seen or seen.add(page))]
    return built


def _build_encoder_block(
    block: Mapping[str, Any],
    where: str,
    built: Built,
    number: int,
    languages: Sequence[str],
    pages: Pages,
    counter: Counter,
) -> int:
    kind = block["kind"]
    role = block.get("role")
    count = counter.by_kind(kind, role)
    streams = {language: stream(block, language, pages, count) for language in languages}
    taken: dict[str, int] = {language: 0 for language in languages}
    counts = block["premises_per_request" if kind == KIND_LABEL_PAIRS else "texts_per_request"]
    for position, wanted in enumerate(counts):
        language = languages[position % len(languages)]
        number += 1
        request_id = f"{ID_PREFIX[kind]}-{number:03d}"
        units: list[Unit] = []
        for unit in streams[language]:
            units.append(unit)
            if len(units) == wanted:
                break
        taken[language] += len(units)
        if len(units) < wanted:
            raise RequestSetError(
                f"{where}, request {request_id} ({language}): the stream ran out after {taken[language]} unit(s); "
                f"{wanted - len(units)} more needed for this request"
            )
        built.used_pages.extend((key, language) for key in block["documents"])
        spans = spans_of([(unit.document, unit.unit, unit.first, unit.last) for unit in units])
        if kind == KIND_EMBED:
            lengths = [unit.tokens for unit in units]
            built.lines.append({"id": request_id, "kind": kind, "role": role, "texts": [unit.text for unit in units]})
            built.facts.append(_request_facts(request_id, sum(lengths), language, "texts", len(units), spans))
        elif kind == KIND_LABEL_TOKENS:
            lengths = [unit.tokens for unit in units]
            built.lines.append({"id": request_id, "kind": kind, "texts": [unit.text for unit in units]})
            built.facts.append(_request_facts(request_id, sum(lengths), language, "texts", len(units), spans))
        else:
            pairs = [[unit.text, hypothesis] for unit in units for hypothesis in block["hypotheses"]]
            lengths = [counter.label_pairs(premise, hypothesis) for premise, hypothesis in pairs]
            built.lines.append({"id": request_id, "kind": kind, "pairs": pairs})
            built.facts.append(_request_facts(request_id, sum(lengths), language, "pairs", len(pairs), spans))
        built.lengths.extend(lengths)
    return number


def _request_facts(request_id: str, tokens: int, language: str, what: str, count: int, spans: list[dict]) -> dict:
    return {"id": request_id, "tokens": tokens, "language": language, what: count, "spans": spans}


def _build_generate_block(
    block: Mapping[str, Any],
    where: str,
    built: Built,
    number: int,
    pages: Pages,
    counter: Counter,
    loaded: Manifest,
) -> int:
    titles = {document["key"]: document["title"] for document in loaded.sources["documents"]}
    window = block["prompt_window"]
    for position, request in enumerate(block["requests"], start=1):
        number += 1
        request_id = f"{ID_PREFIX[KIND_GENERATE]}-{number:03d}"
        here = f"{where}, request {request_id}"
        key, language = request["document"], request["language"]
        if key not in titles:
            raise RequestSetError(f"{here}: the manifest names no source document {key}")
        document = pages.document(key, language)
        built.used_pages.append((key, language))

        def prompt_of(slots: Mapping[str, str]) -> tuple[list[dict], int]:
            user = _SLOT.sub(lambda match: slots[match.group(1)], block["user"])
            messages = [{"role": "system", "content": block["system"]}, {"role": "user", "content": user}]
            return messages, counter.prompt(messages, block["template_vars"])[1]

        base = {"n": str(position), "title": titles[key]}
        if block["fill"] == FILL_BRIEFING:
            messages, tokens, spans = _fill_briefing(document, key, base, prompt_of, counter, window, here)
        else:
            messages, tokens, spans = _fill_report(document, key, base, prompt_of, window, here)
        built.lines.append(
            {
                "id": request_id,
                "messages": messages,
                "template_vars": dict(block["template_vars"]),
                "max_tokens": block["max_tokens"],
                "temperature": block["temperature"],
            }
        )
        built.facts.append(_request_facts(request_id, tokens, language, "texts", 1, spans))
        built.lengths.append(tokens)
    return number


def _fill_briefing(document: Document, key: str, base: Mapping[str, str], prompt_of, counter: Counter, window, here: str):
    fields: list[tuple[int, str, str]] = []
    for index, article in enumerate(document.articles):
        body = article.body(document.paragraphs)
        if len(" ".join(body).split()) < BRIEFING_MINIMUM_WORDS:
            continue
        kept: list[str] = []
        for paragraph in body:
            if counter.plain("\n".join(kept + [paragraph])) > BRIEFING_EXCERPT_TOKENS:
                break
            kept.append(paragraph)
        fields.append((index, article.title, "\n".join(kept)))
        if len(fields) == BRIEFING_FIELDS:
            break
    if len(fields) < BRIEFING_FIELDS:
        raise RequestSetError(
            f"{here}: document {key} holds {len(fields)} article(s) with at least {BRIEFING_MINIMUM_WORDS} words; "
            f"{BRIEFING_FIELDS} are needed"
        )
    slots = dict(base)
    slots["fields"] = "\n".join(f"{position}. {title}" for position, (_, title, _) in enumerate(fields, start=1))
    slots["excerpts"] = "\n".join(f"### {title}\n{excerpt}" for _, title, excerpt in fields)

    context: list[int] = []
    slots["context"] = ""
    messages, tokens = prompt_of(slots)
    if tokens > window["max"]:
        raise RequestSetError(f"{here}: the prompt holds {tokens} tokens before any context; the window ends at {window['max']}")
    for index, paragraph in enumerate(document.preamble):
        if tokens >= window["min"]:
            break
        candidate = context + [index]
        slots["context"] = "\n".join(document.paragraphs[i] for i in candidate)
        candidate_messages, candidate_tokens = prompt_of(slots)
        if candidate_tokens > window["max"]:
            continue
        context, messages, tokens = candidate, candidate_messages, candidate_tokens
    slots["context"] = "\n".join(document.paragraphs[i] for i in context)
    _check_window(tokens, window, here, f"after {len(context)} of {len(document.preamble)} preamble paragraph(s)")
    spans = spans_of([(key, UNIT_ARTICLE, index, index) for index, _, _ in fields] + [(key, UNIT_PARAGRAPH, i, i) for i in context])
    return messages, tokens, spans


def _fill_report(document: Document, key: str, base: Mapping[str, str], prompt_of, window, here: str):
    notes: list[tuple[int, str]] = []
    slots = dict(base)
    slots["notes"] = ""
    messages, tokens = prompt_of(slots)
    if tokens > window["max"]:
        raise RequestSetError(f"{here}: the prompt holds {tokens} tokens before any note; the window ends at {window['max']}")
    for index, article in enumerate(document.articles):
        if tokens >= window["min"]:
            break
        body = article.body(document.paragraphs)
        if not body:
            continue
        candidate = notes + [(index, f"- **{article.title}**: {body[0]}")]
        slots["notes"] = "\n".join(line for _, line in candidate)
        candidate_messages, candidate_tokens = prompt_of(slots)
        if candidate_tokens > window["max"]:
            continue
        notes, messages, tokens = candidate, candidate_messages, candidate_tokens
    _check_window(tokens, window, here, f"after {len(notes)} note(s) from {len(document.articles)} article(s)")
    spans = spans_of([(key, UNIT_ARTICLE, index, index) for index, _ in notes])
    return messages, tokens, spans


def _check_window(tokens: int, window: Mapping[str, int], here: str, state: str) -> None:
    if not window["min"] <= tokens <= window["max"]:
        raise RequestSetError(
            f"{here}: the prompt holds {tokens} tokens {state}; the window is {window['min']} to {window['max']}"
        )


# --- Output ------------------------------------------------------------------


def request_bytes(lines: Sequence[Mapping]) -> bytes:
    return "".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines).encode("utf-8")


def facts_object(built: Built, counter: Counter, pages: Pages) -> dict:
    histogram: dict[int, int] = {}
    for length in built.lengths:
        histogram[length // HISTOGRAM_BIN] = histogram.get(length // HISTOGRAM_BIN, 0) + 1
    facts: dict[str, Any] = {
        "model": built.model["name"],
        "kind": built.kind,
        "tokenizer": {"path": str(counter.tokenizer_path), "sha256": sha256_of(counter.tokenizer_path)},
    }
    if counter.template_path is not None:
        facts["chat_template"] = {"path": str(counter.template_path), "sha256": sha256_of(counter.template_path)}
    facts["sources"] = pages.source_facts(built.used_pages)
    facts["requests_count"] = len(built.lines)
    facts["texts_count"] = len(built.lengths)
    facts["total_tokens"] = sum(built.lengths)
    facts["histogram"] = {
        "bin": HISTOGRAM_BIN,
        "counts": [
            {"from": bin_index * HISTOGRAM_BIN, "to": (bin_index + 1) * HISTOGRAM_BIN - 1, "count": histogram[bin_index]}
            for bin_index in sorted(histogram)
        ],
    }
    facts["requests"] = built.facts
    return facts


def facts_bytes(facts: Mapping) -> bytes:
    return (json.dumps(facts, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def write_set(built: Built, counter: Counter, pages: Pages, out: Path) -> tuple[Path, Path]:
    directory = out / built.model["dir"]
    directory.mkdir(parents=True, exist_ok=True)
    data = request_bytes(built.lines)
    # The harness reader is the authority on the file format; a file it
    # refuses is not written.
    try:
        parse_request_bytes(data, str(directory / REQUEST_FILE))
    except RequestFileError as error:
        raise RequestSetError(f"the built set breaks the file rules: {error}") from error
    request_path, facts_path = directory / REQUEST_FILE, directory / FACTS_FILE
    request_path.write_bytes(data)
    facts_path.write_bytes(facts_bytes(facts_object(built, counter, pages)))
    return request_path, facts_path


# --- Command line ------------------------------------------------------------


def build(options: argparse.Namespace, log: Callable[[str], None] = print) -> int:
    description = load_description(options.sets)
    loaded = manifests.load(options.manifest)
    pages = Pages(Path(options.pages_record))
    sets = description["sets"]
    if options.model:
        wanted = loaded.model(options.model)
        sets = [entry for entry in sets if entry["model"] in (wanted["name"], wanted["dir"])]
        if not sets:
            raise RequestSetError(f"{options.sets}: no set for the model {options.model}")
    for entry in sets:
        model = loaded.model(entry["model"])
        counter = counter_for(model, loaded, Path(options.models_root))
        built = build_set(entry, loaded, pages, counter)
        request_path, facts_path = write_set(built, counter, pages, Path(options.out))
        log(
            f"{model['name']}: {len(built.lines)} requests, {len(built.lengths)} "
            f"{'prompts' if built.kind == KIND_GENERATE else 'pairs' if built.kind == KIND_LABEL_PAIRS else 'texts'}, "
            f"{sum(built.lengths):,} tokens -> {request_path}, {facts_path}"
        )
    return 0


def units(options: argparse.Namespace, out=None) -> int:
    out = sys.stdout if out is None else out
    loaded = manifests.load(options.manifest)
    model = loaded.model(options.model)
    counter = counter_for(model, loaded, Path(options.models_root))
    pages = Pages(Path(options.pages_record))
    document = pages.document(options.document, options.language)
    count = counter.by_kind(model["kind"], options.role) if model["kind"] != KIND_GENERATE else counter.plain
    if options.unit == UNIT_PARAGRAPH:
        for index, text in enumerate(document.paragraphs):
            kind = "preamble" if index < document.preamble_end else "paragraph"
            _emit(out, {"unit": UNIT_PARAGRAPH, "index": index, "part": kind, "tokens": count(text), "text": text})
    elif options.unit == UNIT_TITLE:
        for index, article in enumerate(document.articles):
            _emit(out, {"unit": UNIT_TITLE, "index": index, "tokens": count(article.title), "text": article.title})
    else:
        for index, article in enumerate(document.articles):
            body = article.body(document.paragraphs)
            _emit(
                out,
                {
                    "unit": UNIT_ARTICLE,
                    "index": index,
                    "heading": article.heading,
                    "title": article.title,
                    "paragraphs": None if article.first is None else [article.first, article.last],
                    "tokens": count("\n".join(body)) if body else 0,
                },
            )
    return 0


def _emit(out, record: Mapping) -> None:
    out.write(json.dumps(record, ensure_ascii=False) + "\n")


def main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m bench.tools.request_sets",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST, metavar="FILE")
    parser.add_argument("--models-root", default=DEFAULT_MODELS_ROOT, metavar="DIR")
    parser.add_argument("--pages-record", default=DEFAULT_PAGES_RECORD, metavar="FILE")
    commands = parser.add_subparsers(dest="command", required=True)

    building = commands.add_parser("build", help="write the request files and facts files")
    building.add_argument("--sets", default=DEFAULT_SETS, metavar="FILE", help="the set description")
    building.add_argument("--out", default=DEFAULT_OUT, metavar="DIR")
    building.add_argument("--model", metavar="NAME", help="one model; default: every set of the description")

    listing = commands.add_parser("units", help="list the units of one document with token counts")
    listing.add_argument("--model", required=True, metavar="NAME", help="the model whose tokenizer counts")
    listing.add_argument("--document", required=True, metavar="KEY")
    listing.add_argument("--language", required=True, metavar="CODE")
    listing.add_argument("--unit", default=UNIT_PARAGRAPH, choices=(UNIT_PARAGRAPH, UNIT_TITLE, UNIT_ARTICLE))
    listing.add_argument("--role", default="passage", choices=("query", "passage"), help="the prefix an embedder counts with")

    options = parser.parse_args(arguments)
    try:
        if options.command == "build":
            return build(options)
        return units(options)
    except (RequestSetError, manifests.ManifestError) as error:
        print(f"FAILED  {error}", file=sys.stderr)
        return 1
    except OSError as error:
        print(f"FAILED  {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
