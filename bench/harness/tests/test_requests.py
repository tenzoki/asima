"""The request reader against the rules of the report's b.0."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from bench.harness import requests
from bench.harness.requests import RequestFileError, parse_request_bytes
from bench.harness.tests.fakes import EMBED_LINES, GENERATE_LINES, request_bytes

EMBED = '{"id": "e-001", "kind": "embed", "role": "passage", "texts": ["a", "b"]}'
TOKENS = '{"id": "t-001", "kind": "label_tokens", "texts": ["a", "b"]}'
PAIRS = '{"id": "p-001", "kind": "label_pairs", "pairs": [["premise", "hypothesis"]]}'
GENERATE = (
    '{"id": "g-001", "messages": [{"role": "system", "content": "s"}, '
    '{"role": "user", "content": "u"}], "template_vars": {}, "max_tokens": 857, "temperature": 0}'
)


def parse(*lines: str) -> requests.RequestSet:
    return parse_request_bytes(("\n".join(lines) + "\n").encode("utf-8"), "test.jsonl")


class LineKindsTest(unittest.TestCase):
    def test_an_embed_line(self):
        request_set = parse(EMBED)
        self.assertEqual(request_set.kind, "embed")
        self.assertEqual(
            request_set.requests, (requests.EmbedRequest("e-001", "passage", ("a", "b")),)
        )

    def test_a_token_label_line(self):
        request_set = parse(TOKENS)
        self.assertEqual(request_set.kind, "label_tokens")
        self.assertEqual(request_set.requests[0].texts, ("a", "b"))

    def test_a_pair_label_line(self):
        request_set = parse(PAIRS)
        self.assertEqual(request_set.kind, "label_pairs")
        self.assertEqual(request_set.requests[0].pairs, (("premise", "hypothesis"),))

    def test_a_generation_line(self):
        request = parse(GENERATE).requests[0]
        self.assertEqual(request.kind, "generate")
        self.assertEqual(request.messages[0], requests.Message("system", "s"))
        self.assertEqual(request.messages[1], requests.Message("user", "u"))
        self.assertEqual(request.template_vars, {})
        self.assertEqual(request.max_tokens, 857)
        self.assertEqual(request.temperature, 0)

    def test_template_vars_are_kept(self):
        line = GENERATE.replace('"template_vars": {}', '"template_vars": {"enable_thinking": false}')
        self.assertEqual(parse(line).requests[0].template_vars, {"enable_thinking": False})

    def test_the_hash_is_that_of_the_file_bytes(self):
        data = request_bytes(EMBED_LINES)
        request_set = parse_request_bytes(data, "x")
        self.assertEqual(request_set.sha256, hashlib.sha256(data).hexdigest())
        self.assertEqual(len(request_set.requests), 3)

    def test_a_file_is_read_from_disk(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "requests.jsonl"
            path.write_bytes(request_bytes(GENERATE_LINES))
            request_set = requests.read_request_file(path)
        self.assertEqual(request_set.source, str(path))
        self.assertEqual([request.max_tokens for request in request_set.requests], [5, 7])


class RefusalTest(unittest.TestCase):
    def refused(self, *lines: str) -> str:
        with self.assertRaises(RequestFileError) as raised:
            parse(*lines)
        return str(raised.exception)

    def refused_bytes(self, data: bytes) -> RequestFileError:
        with self.assertRaises(RequestFileError) as raised:
            parse_request_bytes(data, "test.jsonl")
        return raised.exception

    # --- role ---

    def test_role_is_required_on_embed_lines(self):
        message = self.refused('{"id": "e-001", "kind": "embed", "texts": ["a"]}')
        self.assertIn('an embed line requires "role"', message)

    def test_role_is_one_of_query_and_passage(self):
        self.assertIn("query, passage", self.refused(EMBED.replace("passage", "document")))

    def test_role_is_refused_on_token_label_lines(self):
        message = self.refused('{"id": "t-001", "kind": "label_tokens", "role": "passage", "texts": ["a"]}')
        self.assertIn("embed lines only", message)

    def test_role_is_refused_on_pair_label_lines(self):
        message = self.refused('{"id": "p-001", "kind": "label_pairs", "role": "query", "pairs": [["a", "b"]]}')
        self.assertIn("embed lines only", message)

    def test_role_is_refused_on_generation_lines(self):
        message = self.refused(GENERATE.replace('"messages"', '"role": "query", "messages"'))
        self.assertIn("embed lines only", message)

    # --- max_tokens ---

    def test_max_tokens_is_at_least_one(self):
        for value in ("0", "-1"):
            with self.subTest(value=value):
                message = self.refused(GENERATE.replace("857", value))
                self.assertIn("at least 1", message)

    def test_max_tokens_is_an_exact_integer(self):
        for value in ("857.0", "8.57e2", '"857"', "true", "null"):
            with self.subTest(value=value):
                self.assertIn('"max_tokens"', self.refused(GENERATE.replace("857", value)))

    def test_temperature_is_a_number_of_at_least_zero(self):
        for value in ("-0.1", '"0"', "false", "null"):
            with self.subTest(value=value):
                line = GENERATE.replace('"temperature": 0', f'"temperature": {value}')
                self.assertIn('"temperature"', self.refused(line))

    # --- no field for a response schema, no unknown key at all ---

    def test_a_response_schema_field_is_refused(self):
        line = GENERATE[:-1] + ', "response_schema": {"type": "object"}}'
        self.assertIn("unknown key(s) response_schema", self.refused(line))

    def test_an_unknown_key_is_refused_on_every_kind(self):
        for line in (EMBED, TOKENS, PAIRS):
            with self.subTest(line=line):
                self.assertIn("unknown key(s) extra", self.refused(line[:-1] + ', "extra": 1}'))

    def test_a_missing_key_is_named(self):
        self.assertIn("lacks key(s) template_vars", self.refused(GENERATE.replace('"template_vars": {}, ', "")))
        self.assertIn("lacks key(s) texts", self.refused('{"id": "t-001", "kind": "label_tokens"}'))

    def test_keys_stand_in_the_order_shown(self):
        swapped = '{"kind": "embed", "id": "e-001", "role": "passage", "texts": ["a"]}'
        self.assertIn("order", self.refused(swapped))
        message = self.refused(GENERATE.replace('{"role": "user", "content": "u"}', '{"content": "u", "role": "user"}'))
        self.assertIn("a message has its keys in the order", message)

    def test_a_key_stands_once(self):
        self.assertIn("stands twice", self.refused(TOKENS[:-1] + ', "texts": ["c"]}'))

    # --- kind ---

    def test_an_unknown_kind_is_refused(self):
        self.assertIn('"kind" must be one of', self.refused(TOKENS.replace("label_tokens", "classify")))

    def test_a_generation_line_carries_no_kind(self):
        line = GENERATE.replace('"messages"', '"kind": "generate", "messages"')
        self.assertIn('a generation line has no "kind"', self.refused(line))

    def test_a_line_without_kind_and_messages_is_refused(self):
        self.assertIn('neither "kind" nor "messages"', self.refused('{"id": "x-001", "texts": ["a"]}'))

    def test_a_file_holds_one_kind(self):
        self.assertIn("a file holds requests of one kind", self.refused(EMBED, TOKENS))

    # --- values ---

    def test_an_id_stands_once_in_a_file(self):
        message = self.refused(EMBED, EMBED)
        self.assertIn("test.jsonl:2", message)
        self.assertIn("already stands on line 1", message)

    def test_an_id_is_a_non_empty_string(self):
        for value in ('""', "7", "null"):
            with self.subTest(value=value):
                self.assertIn('"id"', self.refused(TOKENS.replace('"t-001"', value)))

    def test_texts_are_a_non_empty_list_of_strings(self):
        for value in ("[]", '"a"', '["a", 1]', "null"):
            with self.subTest(value=value):
                self.assertIn('"texts"', self.refused(TOKENS.replace('["a", "b"]', value)))

    def test_pairs_are_lists_of_two_strings(self):
        for value in ("[]", '[["a"]]', '[["a", "b", "c"]]', '[["a", 1]]', '["a", "b"]'):
            with self.subTest(value=value):
                self.assertIn('"pairs"', self.refused(PAIRS.replace('[["premise", "hypothesis"]]', value)))

    def test_messages_are_checked(self):
        cases = {
            '"messages": []': '"messages"',
            '"messages": ["u"]': "must be an object",
            '"messages": [{"role": "tool", "content": "u"}]': "system, user, assistant",
            '"messages": [{"role": "user", "content": 1}]': '"content"',
            '"messages": [{"role": "user"}]': "lacks key(s) content",
        }
        start, end = GENERATE.index('"messages"'), GENERATE.index(', "template_vars"')
        for replacement, expected in cases.items():
            with self.subTest(replacement=replacement):
                self.assertIn(expected, self.refused(GENERATE[:start] + replacement + GENERATE[end:]))

    def test_template_vars_is_an_object(self):
        self.assertIn('"template_vars"', self.refused(GENERATE.replace('"template_vars": {}', '"template_vars": []')))

    # --- file rules ---

    def test_an_empty_file_is_refused(self):
        self.assertIn("empty", str(self.refused_bytes(b"")))

    def test_the_file_is_utf_8(self):
        error = self.refused_bytes(EMBED.encode() + b"\n" + b'{"id": "\xff"}\n')
        self.assertEqual(error.line, 2)
        self.assertIn("not UTF-8", error.problem)

    def test_a_byte_order_mark_is_refused(self):
        self.assertIn("byte order mark", str(self.refused_bytes(b"\xef\xbb\xbf" + EMBED.encode() + b"\n")))

    def test_line_ends_are_lf(self):
        error = self.refused_bytes((EMBED + "\r\n").encode())
        self.assertEqual(error.line, 1)
        self.assertIn("LF", error.problem)
        second = self.refused_bytes((TOKENS + "\n" + TOKENS.replace("t-001", "t-002") + "\r\n").encode())
        self.assertEqual(second.line, 2)

    def test_the_file_ends_with_a_newline(self):
        self.assertIn("no final newline", str(self.refused_bytes(EMBED.encode())))

    def test_a_blank_line_is_refused(self):
        self.assertIn("blank line", self.refused(EMBED, "", EMBED.replace("e-001", "e-002")))
        self.assertIn("blank line", str(self.refused_bytes((EMBED + "\n\n").encode())))

    def test_every_line_is_one_json_object(self):
        self.assertIn("not JSON", self.refused('{"id": "e-001", '))
        self.assertIn("not a JSON object", self.refused('["e-001"]'))
        self.assertIn("NaN is not a JSON value", self.refused(GENERATE.replace('"temperature": 0', '"temperature": NaN')))

    def test_non_ascii_characters_are_written_as_themselves(self):
        message = self.refused(TOKENS.replace('"a"', '"Stra\\u00dfe"'))
        self.assertIn("\\u00df", message)

    def test_non_ascii_text_and_ascii_escapes_are_accepted(self):
        text = "Straße – “Zitat”  \U0001f600 line\nnext \"q\" back\\slash tab\t \\u00df"
        line = json.dumps({"id": "t-001", "kind": "label_tokens", "texts": [text]}, ensure_ascii=False)
        # `json.dumps` escapes the line feed, the quote, the backslash and the
        # tab, and writes every non-ASCII character as itself.
        self.assertIn("\\\\u00df", line)
        self.assertEqual(parse(line).requests[0].texts, (text,))

    def test_an_escaped_ascii_character_is_accepted(self):
        self.assertEqual(parse(TOKENS.replace('"a"', '"\\u0041"')).requests[0].texts, ("A", "b"))


if __name__ == "__main__":
    unittest.main()
