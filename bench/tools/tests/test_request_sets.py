"""The request-set tool: extraction on a sample page, the packer, the
alternation of languages, the fill rules, identical bytes on a second run, a
facts file the protocol runner reads, and one fixed sentence counted with
every fetched tokenizer file."""

from __future__ import annotations

import contextlib
import copy
import hashlib
import io
import json
import tempfile
import tomllib
import unittest
from pathlib import Path

from bench.harness import manifest as manifests
from bench.harness import protocol
from bench.harness.requests import parse_request_bytes
from bench.tools import eurlex_units, request_sets

REPOSITORY = Path(__file__).resolve().parents[3]
MODELS_ROOT = REPOSITORY / "models"
MANIFEST = REPOSITORY / "bench" / "models.toml"
PAGES_RECORD = REPOSITORY / "bench" / "sources" / "pages.json"

SAMPLE_PAGE = """<?xml version="1.0" encoding="UTF-8"?>
<html><head><title>Sample</title></head><body>
<p class="oj-doc-ti">REGULATION (EU) 2099/1 OF THE EUROPEAN PARLIAMENT</p>
<p class="oj-normal">THE EUROPEAN PARLIAMENT AND THE COUNCIL,</p>
<p class="oj-normal">Having regard to Article&#160;16 thereof,
   and to the <a href="#n1">opinion</a> of the Committee&nbsp;(1),</p>
<p class="oj-normal">   </p>
<p class="oj-normal">Whereas:</p>
<table><tr><td class="oj-normal">(1)</td><td><p class="oj-normal">The first recital &amp; its text.</p></td></tr></table>
<p class="oj-normal">The second recital, which is longer and holds several words in a row so that it counts.</p>
<p class="oj-normal">HAVE ADOPTED THIS REGULATION:</p>
<div class="eli-subdivision" id="art_1">
  <p id="d1" class="oj-ti-art">Article 1</p>
  <div class="eli-title"><p class="oj-sti-art">Subject matter</p></div>
  <div><p class="oj-normal">1.   This Regulation lays down rules.</p></div>
  <div><p class="oj-normal">2.   It applies to <span class="oj-italic">everyone</span>.</p></div>
</div>
<div class="eli-subdivision" id="art_2">
  <p id="d2" class="oj-ti-art">Article 2</p>
  <div class="eli-title"><p class="oj-sti-art">Definitions</p></div>
  <div><p class="oj-normal">For the purposes of this Regulation:</p></div>
  <table><tr><td><p class="oj-normal">(a)</p></td><td><p class="oj-normal">‘operator’ means a natural or legal person;</p></td></tr></table>
</div>
<div class="eli-subdivision" id="art_3">
  <p id="d3" class="oj-ti-art">Article 3</p>
  <div class="eli-title"><p class="oj-sti-art">Entry into force</p></div>
  <div><p class="oj-normal">This Regulation shall enter into force on the twentieth day.</p></div>
</div>
<p class="oj-final">Done at Brussels.</p>
</body></html>
"""


class ExtractionTest(unittest.TestCase):
    def setUp(self):
        self.document = eurlex_units.extract(SAMPLE_PAGE)

    def test_paragraphs_are_cleaned_and_in_document_order(self):
        self.assertEqual(
            self.document.paragraphs[:6],
            (
                "THE EUROPEAN PARLIAMENT AND THE COUNCIL,",
                # Tags removed, entities decoded, whitespace runs collapsed, the no-break space kept.
                "Having regard to Article\xa016 thereof, and to the opinion of the Committee\xa0(1),",
                "Whereas:",
                "The first recital & its text.",
                "The second recital, which is longer and holds several words in a row so that it counts.",
                "HAVE ADOPTED THIS REGULATION:",
            ),
        )
        # The empty paragraph and the <td class="oj-normal"> are not paragraphs.
        self.assertEqual(len(self.document.paragraphs), 12)
        self.assertNotIn("(1)", self.document.paragraphs)

    def test_preamble_and_articles(self):
        self.assertEqual(self.document.preamble_end, 6)
        self.assertEqual(self.document.preamble[-1], "HAVE ADOPTED THIS REGULATION:")
        self.assertEqual([article.heading for article in self.document.articles], ["Article 1", "Article 2", "Article 3"])
        self.assertEqual([article.title for article in self.document.articles], ["Subject matter", "Definitions", "Entry into force"])
        first, second, third = self.document.articles
        # Runs of spaces collapse, here the three after the paragraph number.
        self.assertEqual(first.body(self.document.paragraphs), ["1. This Regulation lays down rules.", "2. It applies to everyone."])
        self.assertEqual((second.first, second.last), (8, 10))
        self.assertEqual(second.body(self.document.paragraphs)[1:], ["(a)", "‘operator’ means a natural or legal person;"])
        self.assertEqual(third.body(self.document.paragraphs), ["This Regulation shall enter into force on the twentieth day."])

    def test_a_page_without_articles_is_all_preamble(self):
        document = eurlex_units.extract('<p class="oj-normal">Only text.</p>')
        self.assertEqual((document.paragraphs, document.articles, document.preamble_end), (("Only text.",), (), 1))


def words(text: str) -> int:
    return len(text.split())


class PackerTest(unittest.TestCase):
    def test_the_packer_follows_the_four_rules(self):
        paragraphs = [
            "one two three",  # 3
            "four five six seven",  # 3 + 4 = 7, reaches the target of 6: closed
            "a " * 20,  # 20 words: alone over max 10, skipped
            "eight nine",  # 2
            "ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen",  # 2 + 9 > 10: closes the open text, which is under min 3 and discarded
            "x",  # the 9 words reached the target and closed; x opens a new text
            "y",  # x + y = 2, under min at the end of the document: discarded
        ]
        units = list(request_sets.pack(paragraphs, words, target=6, maximum=10, minimum=3, document="D"))
        self.assertEqual([(unit.first, unit.last, unit.tokens) for unit in units], [(0, 1, 7), (4, 4, 9)])
        self.assertEqual(units[0].text, "one two three\nfour five six seven")

    def test_a_single_paragraph_at_the_target_is_a_text_of_its_own(self):
        units = list(request_sets.pack(["a b c d e f", "g"], words, target=6, maximum=10, minimum=1, document="D"))
        self.assertEqual([(unit.first, unit.last) for unit in units], [(0, 0), (1, 1)])


class FakeCounter:
    """Counts words instead of tokens and renders a prompt as the concatenated
    messages, so that the rules can be tested without a tokenizer file."""

    def __init__(self, directory: Path) -> None:
        self.model = {"name": "fake", "query_prefix": "Q ", "passage_prefix": ""}
        self.tokenizer_path = directory / "tokenizer.json"
        self.tokenizer_path.write_text("{}", encoding="utf-8")
        self.template_path = directory / "chat_template.jinja"
        self.template_path.write_text("{{ messages }}", encoding="utf-8")

    def embed(self, text, role):
        return words(self.model[f"{role}_prefix"] + text) + 2

    def label_tokens(self, text):
        return words(text)

    def label_pairs(self, premise, hypothesis):
        return words(premise) + words(hypothesis) + 4

    def plain(self, text):
        return words(text)

    def render(self, messages, template_vars):
        return "\n".join(f"<{message['role']}>{message['content']}" for message in messages) + "\n<assistant>"

    def prompt(self, messages, template_vars):
        rendered = self.render(messages, template_vars)
        return rendered, words(rendered)

    def by_kind(self, kind, role):
        if kind == "embed":
            return lambda text: self.embed(text, role or "passage")
        if kind == "label_tokens":
            return self.label_tokens
        return self.plain


def document_from(paragraph_words: list[int], language: str, *, articles: int = 0) -> eurlex_units.Document:
    """A document of paragraphs with the given word counts, the last
    `articles` of them each an article of one paragraph."""
    paragraphs = tuple(" ".join(f"{language}{index}w{word}" for word in range(count)) for index, count in enumerate(paragraph_words))
    preamble_end = len(paragraphs) - articles
    article_list = tuple(
        eurlex_units.Article(heading=f"Article {number + 1}", title=f"{language} title {number + 1}", first=preamble_end + number, last=preamble_end + number)
        for number in range(articles)
    )
    return eurlex_units.Document(paragraphs=paragraphs, articles=article_list, preamble_end=preamble_end)


def in_memory_pages(documents: dict[tuple[str, str], eurlex_units.Document]) -> request_sets.Pages:
    records = {
        key: {"key": key[0], "language": key[1], "sha256": hashlib.sha256(repr(key).encode()).hexdigest(), "fetched": "2026-11-09", "path": "<memory>"}
        for key in documents
    }
    return request_sets.Pages.in_memory(records, documents)


class EncoderBlockTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.counter = FakeCounter(self.directory)
        self.pages = in_memory_pages(
            {
                ("D1", "EN"): document_from([5, 5, 5, 5, 5, 5, 5, 5], "EN", articles=2),
                ("D1", "DE"): document_from([5, 5, 5, 5, 5, 5, 5, 5], "DE", articles=2),
                ("D2", "EN"): document_from([5, 5, 5, 5], "EN"),
                ("D2", "DE"): document_from([5, 5, 5, 5], "DE"),
            }
        )
        self.manifest = manifests.Manifest(
            path="<test>",
            data={
                "schema": 1,
                "sources": {"url_pattern": "x{language}{celex}", "documents": [{"key": "D1", "celex": "1", "title": "Act One", "languages": ["EN", "DE"]}, {"key": "D2", "celex": "2", "title": "Act Two", "languages": ["EN", "DE"]}]},
                "models": [
                    {"name": "fake", "dir": "fake", "kind": "embed", "repository": "o/f", "revision": "0" * 40, "precision": "fp32", "architecture": "bert", "token_limit": 512, "pooling": "mean", "dimension": 8, "query_prefix": "Q ", "passage_prefix": "", "tokenizer": {"family": "wordpiece", "file": "tokenizer.json"}, "files": [{"path": "tokenizer.json", "size": 2, "git_oid": "0" * 40}]},
                    {"name": "fake-gen", "dir": "fake-gen", "kind": "generate", "repository": "o/g", "revision": "0" * 40, "precision": "bf16", "architecture": "d", "token_limit": 512, "tokenizer": {"family": "bpe", "file": "tokenizer.json"}, "files": [{"path": "tokenizer.json", "size": 2, "git_oid": "0" * 40}]},
                ],
            },
        )

    def description(self) -> dict:
        return {
            "model": "fake",
            "languages": ["EN", "DE"],
            "blocks": [
                {"kind": "embed", "role": "passage", "texts_per_request": [1, 1, 2, 1], "unit": "paragraph", "documents": ["D1", "D2"], "length": {"min": 1}},
                {"kind": "embed", "role": "query", "texts_per_request": [2, 1], "unit": "title", "documents": ["D1"]},
            ],
        }

    def test_languages_alternate_and_ids_run_on_across_blocks(self):
        built = request_sets.build_set(self.description(), self.manifest, self.pages, self.counter)
        self.assertEqual([line["id"] for line in built.lines], ["e-001", "e-002", "e-003", "e-004", "e-005", "e-006"])
        self.assertEqual([fact["language"] for fact in built.facts], ["EN", "DE", "EN", "DE", "EN", "DE"])
        # The English stream continues where the previous English request stopped, across documents.
        self.assertEqual(built.lines[0]["texts"][0][:3], "EN0")
        self.assertEqual(built.lines[2]["texts"], [self.pages.document("D1", "EN").paragraphs[1], self.pages.document("D1", "EN").paragraphs[2]])
        self.assertEqual(built.lines[1]["texts"][0][:3], "DE0")
        self.assertEqual(built.lines[4], {"id": "e-005", "kind": "embed", "role": "query", "texts": ["EN title 1", "EN title 2"]})
        self.assertEqual(built.facts[4]["spans"], [{"document": "D1", "unit": "title", "first": 0, "last": 1}])
        self.assertEqual(built.facts[2]["spans"], [{"document": "D1", "unit": "paragraph", "first": 1, "last": 2}])
        # An embed count is prefix plus text plus the two special tokens of the fake.
        self.assertEqual(built.facts[4]["tokens"], 2 * (1 + 3 + 2))
        self.assertEqual(built.used_pages, [("D1", "EN"), ("D2", "EN"), ("D1", "DE"), ("D2", "DE")])

    def test_a_stream_that_runs_out_names_block_request_and_shortfall(self):
        description = self.description()
        description["blocks"][0]["texts_per_request"] = [7, 1, 7]
        with self.assertRaises(request_sets.RequestSetError) as caught:
            request_sets.build_set(description, self.manifest, self.pages, self.counter)
        self.assertEqual(
            str(caught.exception),
            'set "fake", block 1, request e-003 (EN): the stream ran out after 12 unit(s); 2 more needed for this request',
        )

    def test_the_same_inputs_give_the_same_bytes(self):
        first = request_sets.build_set(self.description(), self.manifest, self.pages, self.counter)
        second = request_sets.build_set(self.description(), self.manifest, self.pages, self.counter)
        self.assertEqual(request_sets.request_bytes(first.lines), request_sets.request_bytes(second.lines))
        self.assertEqual(
            request_sets.facts_bytes(request_sets.facts_object(first, self.counter, self.pages)),
            request_sets.facts_bytes(request_sets.facts_object(second, self.counter, self.pages)),
        )
        parsed = parse_request_bytes(request_sets.request_bytes(first.lines), "x")
        self.assertEqual(parsed.kind, "embed")

    def test_pairs_meet_every_hypothesis_in_order(self):
        description = {
            "model": "fake",
            "languages": ["EN"],
            "blocks": [{"kind": "label_pairs", "premises_per_request": [2], "unit": "paragraph", "documents": ["D2"], "hypotheses": ["H1", "H2"]}],
        }
        self.manifest.data["models"][0]["kind"] = "label_pairs"
        built = request_sets.build_set(description, self.manifest, self.pages, self.counter)
        premises = self.pages.document("D2", "EN").paragraphs
        self.assertEqual(built.lines[0]["pairs"], [[premises[0], "H1"], [premises[0], "H2"], [premises[1], "H1"], [premises[1], "H2"]])
        self.assertEqual(built.facts[0]["pairs"], 4)
        self.assertEqual(built.facts[0]["tokens"], 4 * (5 + 1 + 4))
        self.assertEqual(built.lengths, [10, 10, 10, 10])

    def test_the_facts_file_is_read_by_the_protocol_runner(self):
        description = {
            "model": "fake-gen",
            "languages": ["EN"],
            "blocks": [
                {
                    "kind": "generate",
                    "fill": "report",
                    "system": "sys",
                    "user": "Report {n}: {title}\n{notes}",
                    "requests": [{"document": "D1", "language": "EN"}],
                    "prompt_window": {"min": 20, "max": 40},
                    "template_vars": {"enable_thinking": False},
                    "max_tokens": 7,
                    "temperature": 0,
                }
            ],
        }
        built = request_sets.build_set(description, self.manifest, self.pages, self.counter)
        facts = request_sets.facts_object(built, self.counter, self.pages)
        self.assertEqual(facts["chat_template"]["path"], str(self.counter.template_path))
        self.assertEqual(facts["requests"][0]["spans"], [{"document": "D1", "unit": "article", "first": 0, "last": 1}])
        request_set = parse_request_bytes(request_sets.request_bytes(built.lines), "x")
        self.assertEqual(request_set.requests[0].max_tokens, 7)
        self.assertEqual(request_set.requests[0].template_vars, {"enable_thinking": False})
        facts_path = self.directory / "facts.json"
        facts_path.write_bytes(request_sets.facts_bytes(facts))
        self.assertEqual(protocol.read_reference_prompt_tokens(facts_path, request_set), {"g-001": facts["requests"][0]["tokens"]})
        # The slots were filled from the manifest's title and the article's first paragraph.
        user = built.lines[0]["messages"][1]["content"]
        self.assertTrue(user.startswith("Report 1: Act One\n- **EN title 1**: EN6w0"), user)


class FillRuleTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.counter = FakeCounter(Path(temporary.name))
        self.window = {"min": 1, "max": 10**6}

    def prompt_of(self, user: str):
        def prompt(slots):
            filled = request_sets._SLOT.sub(lambda match: slots[match.group(1)], user)
            messages = [{"role": "system", "content": "s"}, {"role": "user", "content": filled}]
            return messages, self.counter.prompt(messages, {})[1]

        return prompt

    def test_briefing_takes_articles_with_enough_words_and_cuts_excerpts(self):
        paragraphs = ["p " * 5, "short article"] + ["w " * 70] * 23 + ["x " * 300, "y " * 100] + ["z " * 70]
        paragraphs = [text.strip() for text in paragraphs]
        articles = [eurlex_units.Article("Article 1", "Short", 1, 1)]
        articles += [eurlex_units.Article(f"Article {n + 2}", f"T{n + 2}", 2 + n, 2 + n) for n in range(23)]
        articles += [eurlex_units.Article("Article 25", "Long", 25, 26), eurlex_units.Article("Article 26", "Late", 27, 27)]
        document = eurlex_units.Document(tuple(paragraphs), tuple(articles), preamble_end=1)
        prompt_of = self.prompt_of("{n} {title}\n{fields}\n{excerpts}\n{context}")
        # First without context: a window any prompt lies in.
        _, base, spans = request_sets._fill_briefing(document, "D1", {"n": "1", "title": "Act"}, prompt_of, self.counter, {"min": 1, "max": 10**6}, "here")
        self.assertEqual(spans, [{"document": "D1", "unit": "article", "first": 1, "last": 24}])
        # Then a window just above it, which one preamble paragraph of five words reaches.
        window = {"min": base + 1, "max": base + 100}
        messages, tokens, spans = request_sets._fill_briefing(document, "D1", {"n": "1", "title": "Act"}, prompt_of, self.counter, window, "here")
        self.assertEqual(tokens, base + 5)
        user = messages[1]["content"]
        self.assertTrue(user.endswith("\np p p p p"), user[-40:])
        self.assertIn("1. T2\n", user)
        self.assertIn("24. Long", user)
        self.assertNotIn("Short", user)  # under 60 words
        self.assertNotIn("Late", user)  # the 25th candidate
        # The long article's excerpt keeps the paragraphs that fit 380 words: 300, not 300 + 100.
        self.assertIn("### Long\n" + "x " * 299 + "x\n", user)
        self.assertNotIn("y y y", user)
        self.assertEqual(spans, [{"document": "D1", "unit": "article", "first": 1, "last": 24}, {"document": "D1", "unit": "paragraph", "first": 0, "last": 0}])

    def test_briefing_fails_short_of_24_fields(self):
        document = eurlex_units.Document(("w " * 70,), (eurlex_units.Article("Article 1", "T", 0, 0),), preamble_end=0)
        with self.assertRaises(request_sets.RequestSetError) as caught:
            request_sets._fill_briefing(document, "D1", {"n": "1", "title": "A"}, self.prompt_of("{fields}"), self.counter, self.window, "here")
        self.assertIn("holds 1 article(s) with at least 60 words; 24 are needed", str(caught.exception))

    def test_report_adds_notes_until_the_window_and_skips_one_that_overshoots(self):
        paragraphs = ("a b c", "d e f g h i j k l m n o p q r s t u v w x y z", "A B", "C D")
        articles = tuple(eurlex_units.Article(f"Article {n + 1}", f"T{n + 1}", n, n) for n in range(4))
        document = eurlex_units.Document(paragraphs, articles, preamble_end=0)
        # The base prompt "<system>s\n<user>R\n\n<assistant>" is 3 words; every note adds 2 + its words.
        window = {"min": 14, "max": 16}
        messages, tokens, spans = request_sets._fill_report(document, "D1", {"n": "1", "title": "A"}, self.prompt_of("R\n{notes}"), window, "here")
        notes = messages[1]["content"].split("\n")[1:]
        self.assertEqual(notes, ["- **T1**: a b c", "- **T3**: A B", "- **T4**: C D"])
        self.assertEqual(tokens, 16)
        self.assertEqual(spans, [{"document": "D1", "unit": "article", "first": 0, "last": 0}, {"document": "D1", "unit": "article", "first": 2, "last": 3}])

    def test_report_fails_when_the_window_is_not_reached(self):
        document = eurlex_units.Document(("a b",), (eurlex_units.Article("Article 1", "T", 0, 0),), preamble_end=0)
        with self.assertRaises(request_sets.RequestSetError) as caught:
            request_sets._fill_report(document, "D1", {"n": "1", "title": "A"}, self.prompt_of("R\n{notes}"), {"min": 50, "max": 60}, "here")
        self.assertIn("after 1 note(s) from 1 article(s); the window is 50 to 60", str(caught.exception))


class DescriptionTest(unittest.TestCase):
    VALID = """\
schema = 1

[[sets]]
model = "m"
languages = ["EN", "DE"]

[[sets.blocks]]
kind = "embed"
role = "passage"
texts_per_request = [4, 8]
unit = "packed"
documents = ["D1"]
pack = { target = 200, max = 256, min = 100 }

[[sets.blocks]]
kind = "embed"
role = "query"
texts_per_request = [11]
unit = "title"
documents = ["D1"]
length = { max = 48 }

[[sets]]
model = "g"
languages = ["EN"]

[[sets.blocks]]
kind = "generate"
fill = "briefing"
system = "s"
user = "{n} {title} {fields} {excerpts} {context}"
requests = [{ document = "D1", language = "EN" }]
prompt_window = { min = 10, max = 20 }
template_vars = {}
max_tokens = 857
temperature = 0
"""

    def problems(self, change) -> list[str]:
        data = copy.deepcopy(tomllib.loads(self.VALID))
        change(data)
        return request_sets.description_problems(data)

    def test_the_valid_description_passes(self):
        self.assertEqual(request_sets.description_problems(tomllib.loads(self.VALID)), [])

    def test_departures_are_named(self):
        self.assertIn('set "m", block 1 carries unknown key(s) texts', self.problems(lambda data: data["sets"][0]["blocks"][0].update(texts=1))[0])
        self.assertIn("pack needs min <= target <= max", self.problems(lambda data: data["sets"][0]["blocks"][0]["pack"].update(target=300))[0])
        self.assertIn("role stands on embed blocks only", self.problems(lambda data: data["sets"][0]["blocks"][0].update(kind="label_tokens"))[0])
        self.assertIn("every block must be of one kind", self.problems(lambda data: data["sets"][0]["blocks"][1].update(kind="label_tokens", role=None) or data["sets"][0]["blocks"][1].pop("role"))[0])
        self.assertIn("names the slot(s) notes", self.problems(lambda data: data["sets"][1]["blocks"][0].update(user="{notes}"))[0])
        self.assertIn("language FR is not among the set's languages", self.problems(lambda data: data["sets"][1]["blocks"][0]["requests"][0].update(language="FR"))[0])
        self.assertIn('the model "m" has more than one set', self.problems(lambda data: data["sets"][1].update(model="m"))[0])
        self.assertIn("premises_per_request does not stand on a embed block", self.problems(lambda data: data["sets"][0]["blocks"][0].update(premises_per_request=[1]))[0])


# One fixed sentence, and its count under the embed rule (passage prefix and
# special tokens) or the plain rule for a generative model, with each model's
# fetched tokenizer file. The numbers pin the tokenizer files the manifest
# names; a changed file changes a count.
SENTENCE = "The contracting authority shall publish the notice within 30 days; die Vergabestelle veröffentlicht die Bekanntmachung."
EXPECTED_COUNTS = {
    "all-MiniLM-L6-v2": 33,
    "bge-small-en-v1.5": 33,
    "multilingual-e5-base": 26,
    "bge-m3": 24,
    "snowflake-arctic-embed-m-v2.0": 24,
    "Qwen3-Embedding-0.6B": 26,
    "sat-3l-sm": 22,
    "xlm-roberta-base-mapa_coarse-ner": 22,
    "bge-m3-zeroshot-v2.0-c": 22,
    "qwen3.5:9b": 22,
    "ministral-3:14b": 24,
}


class FetchedTokenizerTest(unittest.TestCase):
    """Needs the fetched files; skipped when models/ does not exist at all,
    and failing when it exists and a file is missing."""

    @classmethod
    def setUpClass(cls):
        if not MODELS_ROOT.is_dir():
            raise unittest.SkipTest(f"{MODELS_ROOT} does not exist; run make fetch-models")
        cls.manifest = manifests.load(MANIFEST)

    def test_one_sentence_counted_with_every_fetched_tokenizer(self):
        self.assertEqual(sorted(EXPECTED_COUNTS), sorted(model["name"] for model in self.manifest.models))
        for model in self.manifest.models:
            with self.subTest(model=model["name"]):
                counter = request_sets.counter_for(model, self.manifest, MODELS_ROOT)
                count = counter.by_kind(model["kind"], "passage") if model["kind"] != "generate" else counter.plain
                self.assertEqual(count(SENTENCE), EXPECTED_COUNTS[model["name"]])

    def test_the_fetched_pages_extract_to_the_reported_counts(self):
        if not PAGES_RECORD.is_file():
            self.fail(f"{PAGES_RECORD} is missing; run make fetch-models")
        pages = request_sets.Pages(PAGES_RECORD)
        english = sum(len(pages.document(key, "EN").paragraphs) for key in ("D1", "D2", "D3", "D4", "D5"))
        german = sum(len(pages.document(key, "DE").paragraphs) for key in ("D1", "D2", "D3", "D4", "D5"))
        titles = sum(len(pages.document(key, "EN").articles) for key in ("D1", "D2", "D3", "D4", "D5"))
        # The figures of b.0 of the report, measured there on 2026-11-09.
        self.assertEqual((english, german, titles), (10961, 10958, 416))

    def test_a_real_build_gives_the_same_bytes_twice(self):
        description = {
            "schema": 1,
            "sets": [
                {
                    "model": "all-MiniLM-L6-v2",
                    "languages": ["EN"],
                    "blocks": [
                        {"kind": "embed", "role": "passage", "texts_per_request": [2, 3], "unit": "packed", "documents": ["D5"], "pack": {"target": 200, "max": 256, "min": 100}},
                        {"kind": "embed", "role": "query", "texts_per_request": [5], "unit": "title", "documents": ["D5"], "length": {"max": 48}},
                    ],
                }
            ],
        }
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            sets = directory / "sets.toml"
            sets.write_text(_toml(description), encoding="utf-8")
            outputs = []
            for run in ("first", "second"):
                out = directory / run
                with contextlib.redirect_stdout(io.StringIO()):
                    code = request_sets.main(
                        ["--manifest", str(MANIFEST), "--models-root", str(MODELS_ROOT), "--pages-record", str(PAGES_RECORD), "build", "--sets", str(sets), "--out", str(out)]
                    )
                self.assertEqual(code, 0)
                outputs.append(((out / "all-MiniLM-L6-v2" / "requests.jsonl").read_bytes(), (out / "all-MiniLM-L6-v2" / "facts.json").read_bytes()))
            self.assertEqual(outputs[0], outputs[1])
            facts = json.loads(outputs[0][1])
            self.assertEqual(facts["requests_count"], 3)
            self.assertEqual([fact["id"] for fact in facts["requests"]], ["e-001", "e-002", "e-003"])
            # Five chunks of 100 to 256 tokens (bins from 96 up) and five titles of at most 48.
            self.assertEqual(sum(bin_["count"] for bin_ in facts["histogram"]["counts"]), 10)
            self.assertTrue(all(bin_["from"] >= 96 or bin_["to"] <= 63 for bin_ in facts["histogram"]["counts"]), facts["histogram"])
            self.assertLessEqual(max(bin_["to"] for bin_ in facts["histogram"]["counts"]), 287)

    def test_units_lists_a_document(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = request_sets.main(
                ["--manifest", str(MANIFEST), "--models-root", str(MODELS_ROOT), "--pages-record", str(PAGES_RECORD), "units", "--model", "sat-3l-sm", "--document", "D5", "--language", "EN", "--unit", "title"]
            )
        self.assertEqual(code, 0)
        lines = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual(len(lines), 46)
        self.assertEqual(lines[0]["index"], 0)
        self.assertIsInstance(lines[0]["tokens"], int)


def _toml(description: dict) -> str:
    """Write the small description above as TOML; the test needs no general writer."""
    lines = [f"schema = {description['schema']}"]
    for entry in description["sets"]:
        lines += ["", "[[sets]]", f'model = "{entry["model"]}"', f"languages = {json.dumps(entry['languages'])}"]
        for block in entry["blocks"]:
            lines += ["", "[[sets.blocks]]"]
            for key, value in block.items():
                if isinstance(value, dict):
                    inner = ", ".join(f"{k} = {v}" for k, v in value.items())
                    lines.append(f"{key} = {{ {inner} }}")
                else:
                    lines.append(f"{key} = {json.dumps(value)}")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    unittest.main()
