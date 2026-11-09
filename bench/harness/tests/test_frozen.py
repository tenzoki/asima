"""The frozen-file check on a small frozen directory and on departures from it."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from bench.harness import frozen
from bench.harness.tests.fakes import EMBED_LINES, GENERATE_LINES, request_bytes


def line(directory: Path, name: str, mode: str = " ") -> str:
    return f"{hashlib.sha256((directory / name).read_bytes()).hexdigest()} {mode}{name}\n"


class FrozenDirectoryTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name) / "requests"
        for name, lines in (("model-a", EMBED_LINES), ("model-b", GENERATE_LINES)):
            (self.directory / name).mkdir(parents=True)
            (self.directory / name / "requests.jsonl").write_bytes(request_bytes(lines))
        (self.directory / "model-a" / "STATEMENT.md").write_text("statement\n", encoding="utf-8")
        self.names = ["model-a/requests.jsonl", "model-b/requests.jsonl"]
        self.freeze()

    def freeze(self, *extra: str) -> None:
        text = "".join(line(self.directory, name) for name in self.names) + "".join(extra)
        (self.directory / frozen.FROZEN_FILE).write_text(text, encoding="utf-8")

    def problems(self) -> list[str]:
        return frozen.check_directory(self.directory)[1]

    def test_an_untouched_directory_passes(self):
        self.assertEqual(frozen.check_directory(self.directory), (2, []))

    def test_the_binary_mode_of_shasum_is_read_too(self):
        text = "".join(line(self.directory, name, mode="*") for name in self.names)
        (self.directory / frozen.FROZEN_FILE).write_text(text, encoding="utf-8")
        self.assertEqual(frozen.check_directory(self.directory), (2, []))

    def test_a_changed_file_fails(self):
        path = self.directory / "model-a" / "requests.jsonl"
        path.write_bytes(path.read_bytes().replace(b"one", b"ONE"))
        passed, problems = frozen.check_directory(self.directory)
        self.assertEqual(passed, 1)
        self.assertEqual(len(problems), 1)
        self.assertIn("changed after the freeze", problems[0])
        self.assertIn("model-a", problems[0])

    def test_a_missing_file_fails(self):
        (self.directory / "model-b" / "requests.jsonl").unlink()
        (problem,) = self.problems()
        self.assertIn("No such file", problem)

    def test_a_request_file_outside_the_freeze_fails(self):
        (self.directory / "model-c").mkdir()
        (self.directory / "model-c" / "requests.jsonl").write_bytes(request_bytes(EMBED_LINES))
        (problem,) = self.problems()
        self.assertIn("model-c", problem)
        self.assertIn("does not name", problem)

    def test_a_frozen_request_file_is_read_with_the_request_reader(self):
        # The hash matches, and the file is still not a request file.
        path = self.directory / "model-a" / "requests.jsonl"
        path.write_bytes(path.read_bytes().replace(b'"role": "passage", ', b"", 1))
        self.freeze()
        passed, problems = frozen.check_directory(self.directory)
        self.assertEqual(passed, 1)
        self.assertEqual(len(problems), 1)
        self.assertIn('an embed line requires "role"', problems[0])
        self.assertIn("requests.jsonl:1", problems[0])

    def test_other_files_are_checked_by_hash_only(self):
        self.names.append("model-a/STATEMENT.md")
        self.freeze()
        self.assertEqual(frozen.check_directory(self.directory), (3, []))

    def test_the_reader_a_path_selects(self):
        self.assertIs(frozen.reader_for(Path("model-a/requests.jsonl")), frozen.read_request_file)
        self.assertIs(frozen.reader_for(Path("closeness/bge-m3.jsonl")), frozen.read_request_file)
        self.assertIs(frozen.reader_for(Path("generation/qwen3.5-9b.jsonl")), frozen.read_request_file)
        self.assertIs(frozen.reader_for(Path("tokenizer/texts.jsonl")), frozen.read_tokenizer_file)
        self.assertIs(frozen.reader_for(Path("chat/conversations.jsonl")), frozen.read_chat_file)
        self.assertIsNone(frozen.reader_for(Path("model-a/STATEMENT.md")))
        self.assertIsNone(frozen.reader_for(Path("tokenizer/other.jsonl")))
        self.assertIsNone(frozen.reader_for(Path("notes/texts.jsonl")))


class FrozenCheckSetsTest(unittest.TestCase):
    """A frozen directory of check sets: every named file is read with the
    reader its path selects, and every `*.jsonl` has to be named."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name) / "checksets"
        for name, data in (
            ("closeness/model-a.jsonl", request_bytes(EMBED_LINES)),
            ("generation/model-b.jsonl", request_bytes(GENERATE_LINES)),
            ("tokenizer/texts.jsonl", check_set_bytes(TEXT_LINES)),
            ("chat/conversations.jsonl", check_set_bytes(CHAT_LINES)),
        ):
            (self.directory / name).parent.mkdir(parents=True, exist_ok=True)
            (self.directory / name).write_bytes(data)
        (self.directory / "SOURCES.md").write_text("sources\n", encoding="utf-8")
        self.names = [
            "closeness/model-a.jsonl",
            "generation/model-b.jsonl",
            "tokenizer/texts.jsonl",
            "chat/conversations.jsonl",
        ]
        self.freeze()

    def freeze(self) -> None:
        text = "".join(line(self.directory, name) for name in self.names)
        (self.directory / frozen.FROZEN_FILE).write_text(text, encoding="utf-8")

    def test_an_untouched_directory_passes(self):
        self.assertEqual(frozen.check_directory(self.directory), (4, []))

    def test_every_named_file_is_read_with_its_reader(self):
        # Each file keeps its recorded hash and is still not well formed.
        for name, old, new, fragment in (
            ("closeness/model-a.jsonl", b'"role": "passage", ', b"", 'an embed line requires "role"'),
            ("generation/model-b.jsonl", b'"max_tokens": 5', b'"max_tokens": 0', '"max_tokens" must be'),
            ("tokenizer/texts.jsonl", b'"group"', b'"grp"', "unknown key(s) grp"),
            ("chat/conversations.jsonl", b'"add_generation_prompt": true', b'"add_generation_prompt": 1', "true or false"),
        ):
            with self.subTest(name=name):
                path = self.directory / name
                original = path.read_bytes()
                path.write_bytes(original.replace(old, new, 1))
                self.freeze()
                passed, problems = frozen.check_directory(self.directory)
                self.assertEqual((passed, len(problems)), (3, 1))
                self.assertIn(fragment, problems[0])
                self.assertIn(name, problems[0])
                path.write_bytes(original)
                self.freeze()

    def test_a_check_set_outside_the_freeze_fails_by_name(self):
        (self.directory / "closeness" / "model-c.jsonl").write_bytes(request_bytes(EMBED_LINES))
        passed, problems = frozen.check_directory(self.directory)
        self.assertEqual(passed, 4)
        (problem,) = problems
        self.assertIn("model-c.jsonl", problem)
        self.assertIn("does not name", problem)


TEXT_LINES = [
    {"id": "k-001", "group": "script:Latin", "source": "D5 EN paragraph 1", "text": "Having regard"},
    {"id": "k-002", "group": "empty", "source": "written for this project", "text": ""},
]
CHAT_LINES = [
    {
        "id": "c-001",
        "messages": [{"role": "user", "content": "What?"}],
        "template_vars": {},
        "add_generation_prompt": True,
        "note": "one turn",
    },
]


def check_set_bytes(lines) -> bytes:
    return "".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines).encode("utf-8")

    def test_a_line_that_shasum_does_not_print_fails(self):
        self.freeze("model-a/STATEMENT.md\n")
        (problem,) = self.problems()
        self.assertIn(f"{frozen.FROZEN_FILE}:3: not a line of shasum -a 256", problem)

    def test_a_path_out_of_the_directory_fails(self):
        self.freeze("0" * 64 + "  ../outside.jsonl\n", "0" * 64 + "  /etc/hosts\n")
        self.assertEqual(sum("must be relative" in problem for problem in self.problems()), 2)

    def test_a_file_named_twice_fails(self):
        self.freeze(line(self.directory, self.names[0]))
        (problem,) = self.problems()
        self.assertIn("named twice", problem)

    def test_an_empty_or_missing_freeze_fails(self):
        (self.directory / "model-a" / "requests.jsonl").unlink()
        (self.directory / "model-b" / "requests.jsonl").unlink()
        (self.directory / frozen.FROZEN_FILE).write_text("", encoding="utf-8")
        (problem,) = self.problems()
        self.assertIn("names no file", problem)
        (self.directory / frozen.FROZEN_FILE).unlink()
        passed, problems = frozen.check_directory(self.directory)
        self.assertEqual((passed, len(problems)), (0, 1))

    def run_check(self) -> tuple[int, str, str]:
        output, errors = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            code = frozen.main(["--check", str(self.directory)])
        return code, output.getvalue(), errors.getvalue()

    def test_the_command_line(self):
        code, output, errors = self.run_check()
        self.assertEqual((code, errors), (0, ""))
        self.assertIn("ok, 2 frozen file(s) match", output)
        (self.directory / "model-a" / "requests.jsonl").write_bytes(b"{}\n")
        code, output, errors = self.run_check()
        self.assertEqual((code, output), (1, ""))
        self.assertIn("FAILED", errors)


if __name__ == "__main__":
    unittest.main()
