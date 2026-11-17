"""The command behind `make compare` and `make compare-check` against
recorders in place of the three commands it calls: the directory it chooses,
the call sequence per model and what it hands each command."""

from __future__ import annotations

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from bench.harness import compare
from bench.harness.tests.fakes import VALID_MANIFEST

EMBEDDER_DIR = "tiny-embedder"
LABELS_DIR = "tiny-labels"
GENERATIVE_DIR = "tiny-1b"
PROJECT_ARGUMENTS = [argument for project in ("asirl", "ort", "ollama", "llamacpp", "mlx") for argument in ("--project", project)]


class OutputDirectoryTest(unittest.TestCase):
    def test_a_model_goes_to_the_interim_directory(self):
        self.assertEqual(compare.output_directory(part=None, dry=False), "bench/results/interim")

    def test_a_part_goes_to_its_comparison_directory(self):
        self.assertEqual(compare.output_directory(part="encoders", dry=False), "bench/results/compare-encoders")
        self.assertEqual(compare.output_directory(part="generation", dry=False), "bench/results/compare-generation")

    def test_a_dry_run_goes_to_the_dry_directory_whatever_was_chosen(self):
        self.assertEqual(compare.output_directory(part=None, dry=True), "bench/results/dry")
        self.assertEqual(compare.output_directory(part="encoders", dry=True), "bench/results/dry")

    def test_asirl_is_added_to_the_comparison_projects(self):
        self.assertEqual(compare.PROJECTS, ("asirl", "ort", "ollama", "llamacpp", "mlx"))


class CommandTest(unittest.TestCase):
    """Every call the command makes lands in `calls` as
    `(command, arguments)`; a command named in `failing` exits 1."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.manifest = Path(temporary.name) / "models.toml"
        self.manifest.write_text(VALID_MANIFEST, encoding="utf-8")
        self.calls: list[tuple[str, list[str]]] = []
        self.failing: set[str] = set()
        self.output = ""
        self.errors = ""

    def recorder(self, name):
        def command(arguments):
            self.calls.append((name, list(arguments)))
            return 1 if name in self.failing else 0

        return command

    def run_cli(self, *arguments) -> int:
        output, errors = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            code = compare.main(
                ["--manifest", str(self.manifest), *arguments],
                configurations_main=self.recorder("configurations"),
                protocol_main=self.recorder("protocol"),
                baseline_check_main=self.recorder("check"),
            )
        self.output, self.errors = output.getvalue(), errors.getvalue()
        return code

    def test_one_model_runs_asirls_closeness_then_one_session_into_the_interim_directory(self):
        self.assertEqual(self.run_cli("--model", "tiny-embedder"), 0)
        self.assertEqual(
            self.calls,
            [
                ("configurations", ["--manifest", str(self.manifest), "--project", "asirl", "--model", EMBEDDER_DIR]),
                (
                    "protocol",
                    ["--manifest", str(self.manifest), "--out", "bench/results/interim", "--model", EMBEDDER_DIR, *PROJECT_ARGUMENTS],
                ),
            ],
        )
        self.assertEqual(self.errors, "")

    def test_a_model_is_found_by_name_and_its_directory_is_handed_on(self):
        self.assertEqual(self.run_cli("--model", "tiny:1b"), 0)
        self.assertEqual(self.calls[0][1][-1], GENERATIVE_DIR)
        self.assertIn(GENERATIVE_DIR, self.calls[1][1])

    def test_a_part_runs_closeness_and_session_per_model_in_manifest_order(self):
        self.assertEqual(self.run_cli("--part", "encoders"), 0)
        self.assertEqual(
            [(name, arguments[arguments.index("--model") + 1]) for name, arguments in self.calls],
            [
                ("configurations", EMBEDDER_DIR),
                ("protocol", EMBEDDER_DIR),
                ("configurations", LABELS_DIR),
                ("protocol", LABELS_DIR),
            ],
        )
        for name, arguments in self.calls:
            if name == "protocol":
                self.assertEqual(arguments[arguments.index("--out") + 1], "bench/results/compare-encoders")
                self.assertNotIn("--dry", arguments)

    def test_a_dry_run_skips_asirls_closeness_and_takes_a_dry_session_into_the_dry_directory(self):
        self.assertEqual(self.run_cli("--model", "tiny-embedder", "--dry"), 0)
        self.assertEqual([name for name, _ in self.calls], ["protocol"])
        arguments = self.calls[0][1]
        self.assertIn("--dry", arguments)
        self.assertEqual(arguments[arguments.index("--out") + 1], "bench/results/dry")
        self.assertIn("asirl's closeness and selection are not measured", self.output)

    def test_a_failing_closeness_run_stops_before_the_session(self):
        self.failing = {"configurations"}
        self.assertEqual(self.run_cli("--part", "encoders"), 1)
        self.assertEqual([name for name, _ in self.calls], ["configurations"])
        self.assertIn("closeness and selection run of asirl for tiny-embedder exited 1", self.errors)

    def test_a_failing_session_stops_the_part(self):
        self.failing = {"protocol"}
        self.assertEqual(self.run_cli("--part", "encoders"), 1)
        self.assertEqual([name for name, _ in self.calls], ["configurations", "protocol"])
        self.assertIn("session of tiny-embedder exited 1", self.errors)

    def test_an_unknown_model_is_an_error_before_any_call(self):
        self.assertEqual(self.run_cli("--model", "no-such-model"), 1)
        self.assertEqual(self.calls, [])
        self.assertIn("no-such-model", self.errors)

    def test_a_model_or_a_part_is_required(self):
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                self.run_cli()
            with self.assertRaises(SystemExit):
                self.run_cli("--model", "tiny-embedder", "--part", "encoders")

    def test_check_calls_the_baseline_check_over_the_parts_directory_with_asirl_timed(self):
        self.assertEqual(self.run_cli("--check", "--part", "encoders"), 0)
        self.assertEqual(
            self.calls,
            [
                (
                    "check",
                    [
                        "--manifest", str(self.manifest), "--results", "bench/results/compare-encoders", "--part", "encoders",
                        *PROJECT_ARGUMENTS, "--must-be-timed", "asirl",
                    ],
                )
            ],
        )
        self.failing = {"check"}
        self.assertEqual(self.run_cli("--check", "--part", "encoders"), 1)

    def test_check_takes_a_part_and_no_dry(self):
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                self.run_cli("--check", "--model", "tiny-embedder")
            with self.assertRaises(SystemExit):
                self.run_cli("--check", "--part", "encoders", "--dry")
        self.assertEqual(self.calls, [])

    def test_check_restricts_the_baseline_check_to_one_machine(self):
        self.assertEqual(self.run_cli("--check", "--part", "encoders", "--machine", "apple-m3-max-128gb"), 0)
        self.assertEqual(self.calls[0][1][-2:], ["--machine", "apple-m3-max-128gb"])
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                self.run_cli("--part", "encoders", "--machine", "apple-m3-max-128gb")


if __name__ == "__main__":
    unittest.main()
