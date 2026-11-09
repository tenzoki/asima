"""The readers of the tokenizer check set and the chat conversations, on files
the tests write."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from bench.harness import checksets

TEXT_LINES = [
    {"id": "k-001", "group": "script:Latin", "source": "D5 EN paragraph 1", "text": "Having regard to"},
    {"id": "k-002", "group": "control", "source": "written for this project", "text": "a\tb\nc\u0000d"},
    {"id": "k-003", "group": "empty", "source": "written for this project", "text": ""},
    {"id": "k-004", "group": "control", "source": "written for this project", "text": "x y z"},
]
CHAT_LINES = [
    {
        "id": "c-001",
        "messages": [{"role": "user", "content": "What?"}],
        "template_vars": {},
        "add_generation_prompt": True,
        "note": "one turn",
    },
    {
        "id": "c-002",
        "messages": [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "u"},
            {"role": "assistant", "reasoning_content": "think", "content": "a"},
            {"role": "user", "content": "u2"},
        ],
        "template_vars": {"enable_thinking": True},
        "add_generation_prompt": False,
        "note": "reasoning content",
    },
]


def file_bytes(lines) -> bytes:
    return "".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines).encode("utf-8")


class TokenizerCheckSetTest(unittest.TestCase):
    def test_a_well_formed_file_is_read_in_order(self):
        check_set = checksets.parse_tokenizer_bytes(file_bytes(TEXT_LINES), "texts.jsonl")
        self.assertEqual([text.id for text in check_set.texts], ["k-001", "k-002", "k-003", "k-004"])
        self.assertEqual(check_set.texts[0].text, "Having regard to")
        self.assertEqual(check_set.texts[1].text, "a\tb\nc\u0000d")
        self.assertEqual(check_set.texts[2].text, "")
        self.assertEqual(check_set.texts[3].text, "x y z")
        self.assertEqual(check_set.texts[3].group, "control")
        self.assertEqual(len(check_set.sha256), 64)

    def test_the_file_is_read_from_disk(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "texts.jsonl"
            path.write_bytes(file_bytes(TEXT_LINES))
            self.assertEqual(len(checksets.read_tokenizer_file(path).texts), 4)

    def assert_refused(self, data: bytes, fragment: str, line: int | None = None):
        with self.assertRaises(checksets.CheckSetError) as caught:
            checksets.parse_tokenizer_bytes(data, "texts.jsonl")
        self.assertIn(fragment, str(caught.exception))
        if line is not None:
            self.assertEqual(caught.exception.line, line)

    def test_file_rules(self):
        self.assert_refused(b"", "empty")
        self.assert_refused(file_bytes(TEXT_LINES)[:-1], "no final newline")
        self.assert_refused(file_bytes(TEXT_LINES).replace(b"\n", b"\r\n"), "carriage return", 1)
        self.assert_refused(b"\xef\xbb\xbf" + file_bytes(TEXT_LINES), "byte order mark")
        self.assert_refused(b"\xff\n", "not UTF-8")
        self.assert_refused(file_bytes(TEXT_LINES[:1]) + b"\n", "blank line", 2)
        self.assert_refused(b"[1]\n", "not a JSON object")
        self.assert_refused(b"{\n", "not JSON")

    def test_keys(self):
        line = dict(TEXT_LINES[0])
        line["extra"] = 1
        self.assert_refused(file_bytes([line]), "unknown key(s) extra")
        line = dict(TEXT_LINES[0])
        del line["source"]
        self.assert_refused(file_bytes([line]), "lacks key(s) source")
        reordered = {"group": "g", "id": "k-001", "source": "s", "text": "t"}
        self.assert_refused(file_bytes([reordered]), "in the order group, id")
        self.assert_refused(b'{"id": "k-001", "id": "k-002", "group": "g", "source": "s", "text": "t"}\n', "stands twice")
        self.assert_refused(file_bytes([TEXT_LINES[0], TEXT_LINES[0]]), "already stands on line 1", 2)
        wrong = dict(TEXT_LINES[0])
        wrong["text"] = 3
        self.assert_refused(file_bytes([wrong]), '"text" must be a string')
        wrong = dict(TEXT_LINES[0])
        wrong["group"] = ""
        self.assert_refused(file_bytes([wrong]), '"group" must be a non-empty string')
        wrong = dict(TEXT_LINES[0])
        wrong["id"] = ""
        self.assert_refused(file_bytes([wrong]), '"id" must be a non-empty string')


class ChatCheckSetTest(unittest.TestCase):
    def test_a_well_formed_file_is_read(self):
        check_set = checksets.parse_chat_bytes(file_bytes(CHAT_LINES), "conversations.jsonl")
        self.assertEqual([c.id for c in check_set.conversations], ["c-001", "c-002"])
        first, second = check_set.conversations
        self.assertEqual(first.messages, (checksets.ChatMessage("user", "What?"),))
        self.assertTrue(first.add_generation_prompt)
        self.assertEqual(first.template_vars, {})
        self.assertEqual(second.messages[2], checksets.ChatMessage("assistant", "a", "think"))
        self.assertIsNone(second.messages[1].reasoning_content)
        self.assertFalse(second.add_generation_prompt)
        self.assertEqual(second.template_vars, {"enable_thinking": True})
        self.assertEqual(second.note, "reasoning content")

    def test_the_file_is_read_from_disk(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "conversations.jsonl"
            path.write_bytes(file_bytes(CHAT_LINES))
            self.assertEqual(len(checksets.read_chat_file(path).conversations), 2)

    def assert_refused(self, lines, fragment: str):
        with self.assertRaises(checksets.CheckSetError) as caught:
            checksets.parse_chat_bytes(file_bytes(lines), "conversations.jsonl")
        self.assertIn(fragment, str(caught.exception))

    def changed(self, **changes) -> dict:
        line = json.loads(json.dumps(CHAT_LINES[0]))
        line.update(changes)
        return line

    def test_keys_and_values(self):
        self.assert_refused([self.changed(extra=1)], "unknown key(s) extra")
        line = self.changed()
        del line["note"]
        self.assert_refused([line], "lacks key(s) note")
        self.assert_refused([self.changed(messages=[])], '"messages" must be a non-empty list')
        self.assert_refused([self.changed(messages=["u"])], "must be an object")
        self.assert_refused([self.changed(messages=[{"role": "tool", "content": "x"}])], '"role" must be one of')
        self.assert_refused([self.changed(messages=[{"content": "x", "role": "user"}])], "in the order content, role")
        self.assert_refused(
            [self.changed(messages=[{"role": "user", "reasoning_content": "r", "content": "x"}])],
            "assistant messages only",
        )
        self.assert_refused([self.changed(messages=[{"role": "user", "content": 1}])], '"content" must be a string')
        self.assert_refused([self.changed(template_vars=[])], '"template_vars" must be an object')
        self.assert_refused([self.changed(add_generation_prompt=1)], "true or false")
        self.assert_refused([self.changed(note="")], '"note" must be a non-empty string')
        self.assert_refused([CHAT_LINES[0], CHAT_LINES[0]], "already stands on line 1")


if __name__ == "__main__":
    unittest.main()
