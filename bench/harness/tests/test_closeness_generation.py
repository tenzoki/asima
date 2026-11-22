"""The closeness verdict of generated text: the two bars as the exact binary
fractions of Ollama's files' shares, a share equal to the bar passing and one
position fewer failing, a model without a bar refused, and the record check
holding a record to its model's bar while reading the records written before
the verdict as they stand."""

from __future__ import annotations

import unittest
from unittest import mock
from fractions import Fraction

from bench.harness import closeness, closeness_generation

POSITIONS = 4096
# Ollama's files' equal positions of 4 096 (analysis 261112-1144, finding 3).
OLLAMA_EQUAL = {"qwen3.5:9b": 3886, "ministral-3:14b": 3865}


def prompts_and_tokens(equal: int, positions: int = POSITIONS):
    """One check prompt of one prompt id and `positions` continuation ids, and
    the configuration's tokens: equal to the reference at the first `equal`
    positions, different after."""
    continuation = tuple(range(10, 10 + positions))
    reference = [
        closeness.GenerationReference(
            "g-001",
            1,
            continuation,
            tuple((token, 1, 2, 3, 4) for token in continuation),
            prompt_ids=(5,),
            continuation_ids=continuation,
        )
    ]
    predicted = list(continuation[:equal]) + [0] * (positions - equal)
    return reference, [predicted + [0]]


class BarTest(unittest.TestCase):
    def test_the_bars_are_the_exact_binary_fractions_of_ollamas_files(self):
        self.assertEqual(set(closeness_generation.BARS), set(OLLAMA_EQUAL))
        for model, equal in OLLAMA_EQUAL.items():
            bar = closeness_generation.bar_of(model)
            self.assertEqual(Fraction(bar), Fraction(equal, POSITIONS))
        self.assertEqual(closeness_generation.bar_of("qwen3.5:9b"), 0.94873046875)
        self.assertEqual(closeness_generation.bar_of("ministral-3:14b"), 0.943603515625)

    def test_a_model_without_a_bar_is_refused(self):
        with self.assertRaises(closeness_generation.NoBarError):
            closeness_generation.bar_of("tiny:1b")
        reference, tokens = prompts_and_tokens(4)
        with self.assertRaises(closeness.ClosenessError):
            closeness.generation_measurement(reference, tokens, model="tiny:1b")

    def test_the_comparison_is_at_least(self):
        self.assertTrue(closeness_generation.passes(0.5, 0.5))
        self.assertTrue(closeness_generation.passes(0.75, 0.5))
        self.assertFalse(closeness_generation.passes(0.25, 0.5))


class VerdictTest(unittest.TestCase):
    def test_a_share_equal_to_the_bar_passes_and_one_position_fewer_fails(self):
        for model, equal in OLLAMA_EQUAL.items():
            with self.subTest(model=model):
                at_bar = closeness.generation_measurement(*prompts_and_tokens(equal), model=model)
                self.assertEqual(at_bar.figures["most_likely_equal_share"], closeness_generation.bar_of(model))
                self.assertEqual(at_bar.verdict, "pass")
                self.assertEqual(at_bar.thresholds, {"most_likely_equal_share_minimum": closeness_generation.bar_of(model)})
                below = closeness.generation_measurement(*prompts_and_tokens(equal - 1), model=model)
                self.assertEqual(below.verdict, "fail")
                above = closeness.generation_measurement(*prompts_and_tokens(equal + 1), model=model)
                self.assertEqual(above.verdict, "pass")

    def test_the_bar_is_read_with_the_tie_positions_in(self):
        # Ten positions differ, all at reference tie positions: the share with
        # ties in decides, though every position outside the ties is equal.
        reference, tokens = prompts_and_tokens(POSITIONS - 10)
        tied = tuple(range(POSITIONS - 10, POSITIONS))
        prompt = reference[0]
        reference = [
            closeness.GenerationReference(
                prompt.prompt_id, prompt.prompt_length, prompt.most_likely, prompt.top_five,
                prompt_ids=prompt.prompt_ids, continuation_ids=prompt.continuation_ids, tie_positions=tied,
            )
        ]
        with mock.patch.dict(closeness_generation.BARS, {"tiny:1b": 1.0}):
            measurement = closeness.generation_measurement(reference, tokens, model="tiny:1b")
        self.assertEqual(measurement.figures["most_likely_equal_share_outside_ties"], 1.0)
        self.assertEqual(measurement.verdict, "fail")


def generation_record(model: str, equal: int) -> dict:
    measurement = closeness.generation_measurement(*prompts_and_tokens(equal), model=model)
    return closeness.closeness_record(
        model=model,
        project="mlx",
        configuration="q8_g64",
        measured_through_project="mlx",
        measured_through_candidate="q8_g64",
        kind="generate",
        session_id="20261122T120000Z",
        date="2026-11-22T12:00:00Z",
        check_set={"path": "bench/checksets/generation/qwen3.5-9b.jsonl", "sha256": "ab" * 32},
        verdict_does_not_decide_participation=False,
        project_version="0.32.4",
        settings={},
        model_files=[{"path": "models/x", "sha256": "cd" * 32}],
        reference={"path": "bench/reference/qwen3.5-9b/generation.json", "sha256": "ef" * 32},
        raw_results={"path": "build/closeness-raw/x.json", "sha256": "01" * 32},
        measurement=measurement,
        machine={"id": "apple-m2-max-64gb", "chip": "Apple M2 Max", "memory_bytes": 64 * 2**30, "chip_class": "m2"},
    )


class RecordCheckTest(unittest.TestCase):
    def test_a_record_with_its_verdict_passes_the_check(self):
        for equal, verdict in ((3886, "pass"), (3885, "fail")):
            record = generation_record("qwen3.5:9b", equal)
            self.assertEqual(record["verdict"], verdict)
            self.assertEqual(closeness.problems(record), [])

    def test_a_verdict_the_figures_do_not_give_is_named(self):
        record = generation_record("qwen3.5:9b", 3885)
        record["verdict"] = "pass"
        self.assertEqual(closeness.problems(record), ["the verdict is pass, the figures give fail"])
        record["verdict"] = "none"
        self.assertTrue(any("does not fit the kind generate" in problem for problem in closeness.problems(record)))

    def test_a_record_carries_its_models_bar(self):
        record = generation_record("qwen3.5:9b", 3886)
        record["thresholds"] = {"most_likely_equal_share_minimum": 0.943603515625}
        self.assertIn("thresholds are not those of the kind generate for qwen3.5:9b", closeness.problems(record))
        record = generation_record("qwen3.5:9b", 3886)
        record["model"] = "tiny:1b"
        self.assertTrue(any("no closeness bar" in problem for problem in closeness.problems(record)))

    def test_a_record_written_before_the_verdict_is_read_as_it_stands(self):
        # The form of the records of plan steps 15 and 17: empty thresholds
        # and the verdict none, whatever the share.
        record = generation_record("qwen3.5:9b", 3886)
        record["thresholds"], record["verdict"] = {}, "none"
        self.assertEqual(closeness.problems(record), [])
        record["verdict"] = "pass"
        self.assertTrue(any("does not fit the kind generate" in problem for problem in closeness.problems(record)))


if __name__ == "__main__":
    unittest.main()
