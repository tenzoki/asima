"""Cut an EUR-Lex page into units: paragraphs, articles and the preamble.

The rules are those of the report `261109-1831-request-sets-and-comparison-protocol.md`,
part (b), b.0 "Extraction", and this module is their one implementation. A
ruling for other text sources replaces this module and nothing else; the
request-set tool sees only the `Document` it returns.

- A **paragraph** is the text of one `<p>` element whose class is exactly
  `oj-normal`, in document order: tags removed, HTML entities decoded, every
  run of space, tab, carriage return and line feed replaced by one space, both
  ends trimmed, empty results dropped. No other character is changed; a
  no-break space stays.
- An **article** starts at a `<p class="oj-ti-art">`. Its title is the text of
  the next `<p class="oj-sti-art">`, cleaned the same way. Its body is the list
  of paragraphs up to the next `oj-ti-art`.
- The **preamble** is the list of paragraphs before the first article.

Indices are positions in the document's `paragraphs` list for paragraphs and
in its `articles` list for articles and their titles; an article's body is a
contiguous range of paragraph indices, `first` to `last` inclusive, and empty
when `first` is `None`.

Standard library only.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from html.parser import HTMLParser
from typing import Sequence

PARAGRAPH_CLASS = "oj-normal"
ARTICLE_CLASS = "oj-ti-art"
TITLE_CLASS = "oj-sti-art"

_WHITESPACE = re.compile(r"[ \t\r\n]+")


def clean(text: str) -> str:
    """Collapse runs of space, tab, carriage return and line feed to one space
    and trim both ends. Every other character stays, the no-break space too."""
    return _WHITESPACE.sub(" ", text).strip()


@dataclass(frozen=True)
class Article:
    heading: str  # the text of the `oj-ti-art` element, "Article 1"
    title: str  # the text of the following `oj-sti-art`, or "" when there is none
    first: int | None  # first paragraph index of the body
    last: int | None  # last paragraph index of the body, inclusive

    def body(self, paragraphs: Sequence[str]) -> list[str]:
        if self.first is None:
            return []
        return list(paragraphs[self.first : self.last + 1])


@dataclass(frozen=True)
class Document:
    paragraphs: tuple[str, ...]
    articles: tuple[Article, ...]
    preamble_end: int  # paragraphs[:preamble_end] is the preamble

    @property
    def preamble(self) -> tuple[str, ...]:
        return self.paragraphs[: self.preamble_end]


class _Collector(HTMLParser):
    """Walks the page once and collects the three kinds of element in order."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        # (kind, text) in document order; kind is one of the three classes.
        self.elements: list[tuple[str, str]] = []
        self._open: str | None = None
        self._pieces: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag != "p":
            return
        if self._open is not None:
            # A `<p>` inside a `<p>` is not HTML; the outer one ends here.
            self._close()
        css = dict(attrs).get("class")
        if css in (PARAGRAPH_CLASS, ARTICLE_CLASS, TITLE_CLASS):
            self._open = css
            self._pieces = []

    def handle_endtag(self, tag: str) -> None:
        if tag == "p" and self._open is not None:
            self._close()

    def handle_data(self, data: str) -> None:
        if self._open is not None:
            self._pieces.append(data)

    def _close(self) -> None:
        assert self._open is not None
        self.elements.append((self._open, clean("".join(self._pieces))))
        self._open = None
        self._pieces = []

    def close(self) -> None:
        super().close()
        if self._open is not None:
            self._close()


def extract(html: str) -> Document:
    """Cut one page into its units."""
    collector = _Collector()
    collector.feed(html)
    collector.close()

    paragraphs: list[str] = []
    articles: list[Article] = []
    preamble_end: int | None = None
    heading: str | None = None
    title: str | None = None
    first: int | None = None

    def close_article() -> None:
        nonlocal heading, title, first
        if heading is None:
            return
        last = len(paragraphs) - 1 if first is not None and first < len(paragraphs) else None
        articles.append(Article(heading=heading, title=title or "", first=first if last is not None else None, last=last))
        heading, title, first = None, None, None

    for kind, text in collector.elements:
        if kind == ARTICLE_CLASS:
            close_article()
            if preamble_end is None:
                preamble_end = len(paragraphs)
            heading, title, first = text, None, len(paragraphs)
        elif kind == TITLE_CLASS:
            if heading is not None and title is None:
                title = text
        elif text:
            paragraphs.append(text)
    close_article()
    if preamble_end is None:
        preamble_end = len(paragraphs)
    return Document(paragraphs=tuple(paragraphs), articles=tuple(articles), preamble_end=preamble_end)


def extract_file(path: str) -> Document:
    with open(path, "rb") as file:
        return extract(file.read().decode("utf-8"))
