"""The frozen-file check on a small frozen directory and on departures from it."""

from __future__ import annotations

import contextlib
import hashlib
import io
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
