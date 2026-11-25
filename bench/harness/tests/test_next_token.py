"""The verdict of the next-token check of layer plan steps 21 and 22: both bars
met at their exact counts pass and one position fewer on either fails, the P54
bar read from `closeness_generation`, the tie positions counted apart, the
harness's run found as the newest record of the configuration on this
machine whose raw results are present with their hash, and that run the one
of the project the picks' backend names, mlx_lm's or llama.cpp's."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from bench.harness import closeness, closeness_generation, machine, next_token
from bench.harness.frozen import sha256_of

POSITIONS = 4096
MODEL = "qwen3.5:9b"
MODEL_DIR = "qwen3.5-9b"
WEIGHTS = "nvfp4mo_mxfp8"
THIS = machine.Identity(chip="Apple M2 Max", memory_bytes=64 * 2**30)
OTHER = machine.Identity(chip="Apple M3 Max", memory_bytes=128 * 2**30)
# The reference's tie positions of the fixture.
TIES = (0, 5, 4095)
CONTINUATION = list(range(10, 10 + POSITIONS))


def differing(tokens: list[int], equal: int, other: int) -> list[int]:
    """`tokens` with every position from `equal` on replaced by `other`."""
    return tokens[:equal] + [other] * (len(tokens) - equal)


class Fixture:
    """A reference of one prompt of one id and 4 096 continuation positions,
    the raw results of mlx_lm's run with a closeness record, and asirl's
    picks, laid out under a temporary directory."""

    def __init__(self, root: Path):
        self.root = root
        self.results = root / "results"
        self.reference_root = root / "reference"
        self.reference_path = self.reference_root / MODEL_DIR / "generation.json"
        self.reference_path.parent.mkdir(parents=True)
        stub = root / "stub.txt"
        stub.write_text("stub\n", encoding="utf-8")
        stub_reference = {"path": str(stub), "sha256": sha256_of(stub)}
        reference = {
            "schema": 1,
            "kind": "generate",
            "model": MODEL,
            "check_set": stub_reference,
            "template": stub_reference,
            "tokenizer": stub_reference,
            "prompts": [
                {
                    "id": "g-001",
                    "prompt_ids": [5],
                    "prompt_tokens": 1,
                    "continuation_ids": CONTINUATION,
                    "continuation_tokens": POSITIONS,
                    "top_ids": [[token, 1, 2, 3, 4] for token in CONTINUATION],
                    "top_scores": [[5.0, 4.0, 3.0, 2.0, 1.0] for _ in CONTINUATION],
                    "bf16_tie_positions": list(TIES),
                    "bf16_top_ties": len(TIES),
                }
            ],
        }
        self.reference_path.write_text(json.dumps(reference), encoding="utf-8")

    def picks(self, tokens: list[int], backend: str = "mlx", weights: str = WEIGHTS) -> Path:
        # The prompt's one id, then the continuation less its last: as many
        # picks as continuation positions, the first after the prompt.
        path = self.root / "picks.json"
        data = {"schema": 1, "model": MODEL_DIR, "backend": backend, "weights": weights, "prompts": [{"id": "g-001", "most_likely": tokens}]}
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    def mlx_lm_run(
        self,
        tokens: list[int],
        session: str,
        identity: machine.Identity = THIS,
        reference_sha: str | None = None,
        project: str = "mlx",
        weights: str = WEIGHTS,
    ) -> Path:
        """The harness's run of `project` (mlx_lm's by default) with its
        raw results and its closeness record."""
        raw_path = self.root / "raw" / f"{session}-{project}-{weights}.json"
        raw_path.parent.mkdir(exist_ok=True)
        raw = {
            "schema": 1,
            "kind": "generate",
            "model": MODEL,
            "check_set": {"path": "x", "sha256": "ab" * 32},
            "reference": {"path": str(self.reference_path), "sha256": reference_sha or sha256_of(self.reference_path)},
            "producer": {"project": project, "configuration": weights},
            # The token after every id of the prompt and the whole continuation.
            "prompts": [{"id": "g-001", "prompt_tokens": 1, "continuation_tokens": POSITIONS, "most_likely": tokens + [0]}],
        }
        raw_path.write_text(json.dumps(raw), encoding="utf-8")
        reference = closeness.read_generation_reference(self.reference_path)
        measurement = closeness.generation_measurement(reference, [tokens + [0]], model=MODEL)
        record = closeness.closeness_record(
            model=MODEL,
            project=project,
            configuration=weights,
            measured_through_project=project,
            measured_through_candidate=weights,
            kind="generate",
            session_id=session,
            date="2026-11-22T12:00:00Z",
            check_set={"path": "x", "sha256": "ab" * 32},
            verdict_does_not_decide_participation=False,
            project_version="0.32.4",
            settings={},
            model_files=[{"path": "models/x", "sha256": "cd" * 32}],
            reference={"path": str(self.reference_path), "sha256": sha256_of(self.reference_path)},
            raw_results={"path": str(raw_path), "sha256": sha256_of(raw_path)},
            measurement=measurement,
            machine=identity.as_record(),
        )
        return closeness.write(record, self.results / MODEL_DIR)

    def check(self, picks: Path) -> tuple[bool, list[str]]:
        lines: list[str] = []
        passed = next_token.check(
            picks, results=self.results, reference_root=self.reference_root, identify=lambda: THIS, out=lines.append
        )
        return passed, lines


class NextTokenTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.fixture = Fixture(Path(directory.name))

    def asirl_and_mlx_lm(self, original_equal: int, mlx_lm_equal: int) -> tuple[list[int], list[int]]:
        """asirl's tokens, equal to the original's at the first
        `original_equal` positions, and mlx_lm's, equal to asirl's at the
        first `mlx_lm_equal`."""
        asirl = differing(CONTINUATION, original_equal, 0)
        return asirl, differing(asirl, mlx_lm_equal, 1)

    def test_both_bars_met_at_their_exact_counts_pass(self):
        self.assertEqual(closeness_generation.bar_of(MODEL) * POSITIONS, 3886)
        asirl, mlx_lm = self.asirl_and_mlx_lm(3886, 4056)
        self.fixture.mlx_lm_run(mlx_lm, "20261122T170315Z")
        passed, lines = self.fixture.check(self.fixture.picks(asirl))
        self.assertTrue(passed, lines)
        self.assertIn("(a) against mlx_lm's run of nvfp4mo_mxfp8: 4056 of 4096 equal", lines[1])
        self.assertIn("bar 4056 of 4096: pass", lines[1])
        self.assertIn("(b) against the original: 3886 of 4096 equal", lines[2])
        self.assertIn("P54 bar 3886 of 4096: pass", lines[2])
        self.assertTrue(lines[-1].endswith("pass (a pass, b pass)"))

    def test_one_position_fewer_on_either_bar_fails(self):
        for original_equal, mlx_lm_equal, words in ((3885, 4056, "(a pass, b fail)"), (3886, 4055, "(a fail, b pass)")):
            with self.subTest(words=words):
                asirl, mlx_lm = self.asirl_and_mlx_lm(original_equal, mlx_lm_equal)
                record = self.fixture.mlx_lm_run(mlx_lm, "20261122T170315Z")
                passed, lines = self.fixture.check(self.fixture.picks(asirl))
                self.assertFalse(passed)
                self.assertTrue(lines[-1].endswith("fail " + words), lines[-1])
                record.unlink()

    def test_the_tie_positions_are_counted_apart_under_both_bars(self):
        # asirl differs from the original at the tie positions alone, and from
        # mlx_lm at the tie positions and one other.
        asirl = [0 if index in TIES else token for index, token in enumerate(CONTINUATION)]
        mlx_lm = [1 if index in TIES or index == 7 else token for index, token in enumerate(asirl)]
        self.fixture.mlx_lm_run(mlx_lm, "20261122T170315Z")
        passed, lines = self.fixture.check(self.fixture.picks(asirl))
        self.assertTrue(passed)
        self.assertIn("4092 of 4096 equal (99.90 %); tie positions 0 of 3, the others 4092 of 4093", lines[1])
        self.assertIn("4093 of 4096 equal (99.93 %); tie positions 0 of 3, the others 4093 of 4093", lines[2])

    def test_the_run_is_the_newest_of_this_machine_with_its_raw_results(self):
        asirl, mlx_lm = self.asirl_and_mlx_lm(4096, 4096)
        self.fixture.mlx_lm_run(mlx_lm, "20261122T170315Z")
        self.fixture.mlx_lm_run(differing(mlx_lm, 0, 1), "20261124T103459Z", identity=OTHER)
        changed = self.fixture.mlx_lm_run(differing(mlx_lm, 0, 1), "20261123T090000Z")
        raw = Path(json.loads(changed.read_text(encoding="utf-8"))["raw_results"]["path"])
        raw.write_text(raw.read_text(encoding="utf-8") + " ", encoding="utf-8")
        passed, lines = self.fixture.check(self.fixture.picks(asirl))
        self.assertTrue(passed, lines)
        self.assertIn("20261122T170315Z-mlx-nvfp4mo_mxfp8.json", lines[0])

    def test_without_a_run_on_this_machine_the_check_names_what_it_passed_over(self):
        asirl, mlx_lm = self.asirl_and_mlx_lm(4096, 4096)
        self.fixture.mlx_lm_run(mlx_lm, "20261124T103459Z", identity=OTHER)
        with self.assertRaisesRegex(next_token.NextTokenError, "measured on apple-m3-max-128gb"):
            self.fixture.check(self.fixture.picks(asirl))

    def test_a_run_against_another_reference_is_refused(self):
        asirl, mlx_lm = self.asirl_and_mlx_lm(4096, 4096)
        self.fixture.mlx_lm_run(mlx_lm, "20261122T170315Z", reference_sha="ef" * 32)
        with self.assertRaisesRegex(next_token.NextTokenError, "another state of"):
            self.fixture.check(self.fixture.picks(asirl))

    def test_the_picks_of_llama_cpp_are_held_to_llama_cpps_run_and_not_to_mlx_lms(self):
        # Layer step 22: the 14B on the M2 class, q8_0 over llama.cpp.
        asirl, harness = self.asirl_and_mlx_lm(3886, 4056)
        self.fixture.mlx_lm_run(harness, "20261122T155551Z", project="llamacpp", weights="q8_0")
        # mlx_lm's run of the same name would fail bar (a); it is not read.
        self.fixture.mlx_lm_run(differing(harness, 0, 1), "20261123T090000Z", weights="q8_0")
        passed, lines = self.fixture.check(self.fixture.picks(asirl, backend="llamacpp", weights="q8_0"))
        self.assertTrue(passed, lines)
        self.assertIn("asirl llamacpp q8_0 on apple-m2-max-64gb; llama.cpp's run", lines[0])
        self.assertIn("20261122T155551Z-llamacpp-q8_0.json", lines[0])
        self.assertIn("(a) against llama.cpp's run of q8_0: 4056 of 4096 equal", lines[1])
        self.assertIn("llama.cpp's run against the original, deciding nothing", lines[3])
        with self.assertRaisesRegex(next_token.NextTokenError, "no closeness record of llamacpp q5_k_m"):
            self.fixture.check(self.fixture.picks(asirl, backend="llamacpp", weights="q5_k_m"))

    def test_picks_of_another_backend_or_too_short_are_refused(self):
        asirl, mlx_lm = self.asirl_and_mlx_lm(4096, 4096)
        self.fixture.mlx_lm_run(mlx_lm, "20261122T170315Z")
        with self.assertRaisesRegex(next_token.NextTokenError, "backend own, which has no harness run"):
            self.fixture.check(self.fixture.picks(asirl, backend="own"))
        with self.assertRaisesRegex(next_token.NextTokenError, "cannot cover"):
            self.fixture.check(self.fixture.picks(asirl[:-1]))

    def test_the_command_exits_2_on_a_missing_input(self):
        with redirect_stderr(io.StringIO()) as error:
            self.assertEqual(next_token.main([str(self.fixture.root / "absent.json")]), 2)
        self.assertIn("absent.json", error.getvalue())

    def test_the_command_exits_by_the_verdict(self):
        for original_equal, status in ((3886, 0), (3885, 1)):
            with self.subTest(status=status):
                asirl, mlx_lm = self.asirl_and_mlx_lm(original_equal, 4096)
                record = self.fixture.mlx_lm_run(mlx_lm, "20261122T170315Z")
                picks = self.fixture.picks(asirl)
                with mock.patch.object(next_token, "REFERENCE", self.fixture.reference_root), mock.patch(
                    "bench.harness.machine.identify", lambda: THIS
                ), redirect_stdout(io.StringIO()):
                    self.assertEqual(next_token.main([str(picks), "--results", str(self.fixture.results)]), status)
                record.unlink()


if __name__ == "__main__":
    unittest.main()
