"""The closeness figures of each kind on results a test writes, the record,
its check and the command line. No test runs a model."""

from __future__ import annotations

import contextlib
import copy
import io
import json
import math
import tempfile
import unittest
from pathlib import Path

from bench.harness import closeness, raw
from bench.harness.requests import parse_request_bytes
from bench.harness.tests.fakes import request_bytes

EMBED_CHECK = [
    {"id": "e-001", "kind": "embed", "role": "passage", "texts": ["a", "b", "c"]},
    {"id": "e-002", "kind": "embed", "role": "query", "texts": ["d", "over the limit"]},
]
TOKEN_CHECK = [
    {"id": "t-001", "kind": "label_tokens", "texts": ["a b c d", "e f"]},
    {"id": "t-002", "kind": "label_tokens", "texts": ["g h i", "over the limit"]},
]
PAIR_CHECK = [
    {"id": "p-001", "kind": "label_pairs", "pairs": [["a", "h"], ["b", "h"], ["c", "h"], ["d", "h"]]},
]


def check_set(lines, name):
    return parse_request_bytes(request_bytes(lines), f"bench/checksets/closeness/{name}.jsonl")


def unit(*values):
    norm = math.sqrt(sum(v * v for v in values))
    return tuple(raw.float32(v / norm) for v in values)


def rotated(vector, angle):
    """The vector turned by `angle` radians in the plane of its first two axes."""
    x, y, *rest = vector
    return unit(x * math.cos(angle) - y * math.sin(angle), x * math.sin(angle) + y * math.cos(angle), *rest)


def results_file(kind, model, check, entries, producer=None):
    return raw.RawResults(
        kind=kind,
        model=model,
        check_set_path=check.source,
        check_set_sha256=check.sha256,
        producer=producer or {"project": "test"},
        results=tuple(entries),
    )


class EmbedFiguresTest(unittest.TestCase):
    def setUp(self):
        self.check = check_set(EMBED_CHECK, "tiny-embedder")
        self.vectors = {
            ("e-001", 0): unit(1, 0, 0),
            ("e-001", 1): unit(0, 1, 0),
            ("e-001", 2): unit(1, 1, 0),
            ("e-002", 0): unit(1, 2, 3),
        }
        self.reference = results_file(
            "embed",
            "tiny-embedder",
            self.check,
            [raw.EmbedResult(r, i, "ok", vector=v) for (r, i), v in self.vectors.items()]
            + [raw.EmbedResult("e-002", 1, "shortened", note="583 tokens, cut to 256", vector=unit(3, 2, 1))],
        )

    def configuration(self, changes=None, over_limit=None):
        changes = changes or {}
        entries = []
        for (r, i), v in self.vectors.items():
            entries.append(changes.get((r, i)) or raw.EmbedResult(r, i, "ok", vector=v))
        entries.append(over_limit or raw.EmbedResult("e-002", 1, "refused", note="over the cap"))
        return results_file("embed", "tiny-embedder", self.check, entries)

    def test_identical_vectors_pass_and_the_text_over_the_limit_is_reported_apart(self):
        measurement = closeness.measure(self.reference, self.configuration(), self.check)
        self.assertEqual(measurement.verdict, "pass")
        figures = measurement.figures
        self.assertEqual(figures["texts_compared"], 4)
        self.assertEqual(figures["texts_unanswered"], 0)
        self.assertAlmostEqual(figures["cosine_minimum"], 1.0, places=6)
        self.assertAlmostEqual(figures["cosine_mean"], 1.0, places=6)
        self.assertTrue(figures["every_text_reaches_threshold"])
        self.assertEqual(len(measurement.excluded), 1)
        excluded = measurement.excluded[0]
        self.assertEqual((excluded["request"], excluded["index"]), ("e-002", 1))
        self.assertEqual((excluded["reference_state"], excluded["configuration_state"]), ("shortened", "refused"))
        self.assertEqual(excluded["configuration_note"], "over the cap")
        self.assertEqual(measurement.thresholds, {"cosine_minimum": 0.999})

    def test_a_vector_below_the_bar_fails(self):
        # cos(0.1) is about 0.995, under 0.999; cos(0.01) about 0.99995, over it.
        far = raw.EmbedResult("e-001", 2, "ok", vector=rotated(unit(1, 1, 0), 0.1))
        near = raw.EmbedResult("e-001", 0, "ok", vector=rotated(unit(1, 0, 0), 0.01))
        measurement = closeness.measure(self.reference, self.configuration({("e-001", 2): far, ("e-001", 0): near}), self.check)
        self.assertEqual(measurement.verdict, "fail")
        figures = measurement.figures
        self.assertEqual(figures["texts_below_threshold"], 1)
        self.assertAlmostEqual(figures["cosine_minimum"], math.cos(0.1), places=5)
        self.assertEqual(figures["cosine_first_percentile"], figures["cosine_minimum"])
        self.assertFalse(figures["every_text_reaches_threshold"])

    def test_a_text_the_reference_answered_and_the_configuration_refused_fails(self):
        refused = raw.EmbedResult("e-002", 0, "refused", note="over the cap of 4")
        measurement = closeness.measure(self.reference, self.configuration({("e-002", 0): refused}), self.check)
        self.assertEqual(measurement.verdict, "fail")
        self.assertEqual(measurement.figures["texts_compared"], 3)
        self.assertEqual(measurement.figures["texts_unanswered"], 1)
        self.assertEqual(measurement.unanswered[0]["request"], "e-002")
        self.assertEqual(measurement.unanswered[0]["configuration_note"], "over the cap of 4")
        # The over-limit text stays excluded, whatever the configuration did with it.
        self.assertEqual(len(measurement.excluded), 1)

    def test_a_shortened_answer_of_the_configuration_counts_as_an_answer(self):
        shortened = raw.EmbedResult("e-002", 0, "shortened", note="cut", vector=unit(1, 2, 3))
        measurement = closeness.measure(self.reference, self.configuration({("e-002", 0): shortened}), self.check)
        self.assertEqual(measurement.verdict, "pass")
        self.assertEqual(measurement.figures["texts_compared"], 4)

    def test_results_that_do_not_fit_the_check_set_are_refused(self):
        other = check_set(EMBED_CHECK[:1], "tiny-embedder")
        with self.assertRaises(closeness.ClosenessError):
            closeness.measure(self.reference, self.configuration(), other)

    def test_the_first_percentile_is_the_value_at_ceil_n_over_100(self):
        values = [1.0 - 0.001 * index for index in range(224)]
        self.assertEqual(closeness.first_percentile(values), sorted(values)[2])
        self.assertEqual(closeness.first_percentile([0.5, 0.7]), 0.5)


class TokenLabelFiguresTest(unittest.TestCase):
    def setUp(self):
        self.check = check_set(TOKEN_CHECK, "tiny-labels")
        self.ids = {("t-001", 0): (1, 2, 3, 4), ("t-001", 1): (5, 6), ("t-002", 0): (7, 8, 9)}
        self.labels = {("t-001", 0): (0, 1, 0, 0), ("t-001", 1): (1, 1), ("t-002", 0): (0, 0, 1)}
        self.reference = results_file(
            "label_tokens",
            "tiny-labels",
            self.check,
            [raw.TokenLabelsResult(r, i, "ok", ids=self.ids[(r, i)], labels=self.labels[(r, i)]) for (r, i) in self.ids]
            + [raw.TokenLabelsResult("t-002", 1, "shortened", note="cut to 512", ids=(1, 2), labels=(0, 0))],
        )

    def configuration(self, changes=None):
        changes = changes or {}
        entries = [
            changes.get((r, i)) or raw.TokenLabelsResult(r, i, "ok", ids=self.ids[(r, i)], labels=self.labels[(r, i)])
            for (r, i) in self.ids
        ]
        entries.append(raw.TokenLabelsResult("t-002", 1, "ok", ids=(1, 2, 3), labels=(0, 0, 0)))
        return results_file("label_tokens", "tiny-labels", self.check, entries)

    def test_identical_labels_pass(self):
        measurement = closeness.measure(self.reference, self.configuration(), self.check)
        self.assertEqual(measurement.verdict, "pass")
        self.assertEqual(measurement.figures["tokens_total"], 9)
        self.assertEqual(measurement.figures["tokens_identical"], 9)
        self.assertEqual(measurement.figures["identical_share"], 1.0)
        self.assertEqual(measurement.figures["ids_differ"], [])
        # The over-limit text is excluded even though the configuration answered it in full.
        self.assertEqual(measurement.excluded[0]["configuration_state"], "ok")

    def test_a_differing_label_counts_and_one_in_nine_fails(self):
        changed = raw.TokenLabelsResult("t-001", 1, "ok", ids=(5, 6), labels=(1, 0))
        measurement = closeness.measure(self.reference, self.configuration({("t-001", 1): changed}), self.check)
        self.assertEqual(measurement.figures["tokens_identical"], 8)
        self.assertAlmostEqual(measurement.figures["identical_share"], 8 / 9)
        self.assertEqual(measurement.verdict, "fail")

    def test_a_text_whose_ids_differ_counts_with_all_its_tokens_and_is_listed(self):
        changed = raw.TokenLabelsResult("t-001", 0, "ok", ids=(1, 2, 3, 4, 5), labels=(0, 1, 0, 0, 0))
        measurement = closeness.measure(self.reference, self.configuration({("t-001", 0): changed}), self.check)
        self.assertEqual(measurement.figures["tokens_total"], 9)
        self.assertEqual(measurement.figures["tokens_identical"], 5)
        self.assertEqual(
            measurement.figures["ids_differ"],
            [{"request": "t-001", "index": 0, "reference_tokens": 4, "configuration_tokens": 5}],
        )
        self.assertEqual(measurement.verdict, "fail")

    def test_a_refused_text_counts_with_all_its_tokens_as_differing(self):
        refused = raw.TokenLabelsResult("t-002", 0, "refused", note="no")
        measurement = closeness.measure(self.reference, self.configuration({("t-002", 0): refused}), self.check)
        self.assertEqual(measurement.figures["tokens_total"], 9)
        self.assertEqual(measurement.figures["tokens_identical"], 6)
        self.assertEqual(measurement.unanswered[0]["reference_tokens"], 3)
        self.assertEqual(measurement.verdict, "fail")


class PairLabelFiguresTest(unittest.TestCase):
    def setUp(self):
        self.check = check_set(PAIR_CHECK, "tiny-pairs")
        self.probabilities = [(0.9, 0.1), (0.2, 0.8), (0.55, 0.45), (0.3, 0.7)]
        self.reference = results_file(
            "label_pairs",
            "tiny-pairs",
            self.check,
            [raw.PairLabelsResult("p-001", i, "ok", label=int(p[1] > p[0]), probabilities=p) for i, p in enumerate(self.probabilities)],
        )

    def configuration(self, changes=None):
        changes = changes or {}
        entries = [
            changes.get(i) or raw.PairLabelsResult("p-001", i, "ok", label=int(p[1] > p[0]), probabilities=p)
            for i, p in enumerate(self.probabilities)
        ]
        return results_file("label_pairs", "tiny-pairs", self.check, entries)

    def test_identical_pairs_pass(self):
        measurement = closeness.measure(self.reference, self.configuration(), self.check)
        self.assertEqual(measurement.verdict, "pass")
        self.assertEqual(measurement.figures["pairs_identical"], 4)
        self.assertEqual(measurement.figures["identical_share"], 1.0)
        self.assertEqual(measurement.figures["mean_absolute_probability_difference"], 0.0)

    def test_a_flipped_label_fails_the_share(self):
        flipped = raw.PairLabelsResult("p-001", 2, "ok", label=1, probabilities=(0.45, 0.55))
        measurement = closeness.measure(self.reference, self.configuration({2: flipped}), self.check)
        self.assertEqual(measurement.figures["pairs_identical"], 3)
        self.assertEqual(measurement.figures["identical_share"], 0.75)
        self.assertAlmostEqual(measurement.figures["mean_absolute_probability_difference"], 0.2 / 8)
        self.assertEqual(measurement.verdict, "fail")

    def test_a_probability_shift_alone_fails_the_mean_difference(self):
        shifted = raw.PairLabelsResult("p-001", 0, "ok", label=0, probabilities=(0.8, 0.2))
        measurement = closeness.measure(self.reference, self.configuration({0: shifted}), self.check)
        self.assertEqual(measurement.figures["identical_share"], 1.0)
        self.assertAlmostEqual(measurement.figures["mean_absolute_probability_difference"], 0.2 / 8)
        self.assertEqual(measurement.verdict, "fail")

    def test_an_unanswered_pair_fails(self):
        refused = raw.PairLabelsResult("p-001", 3, "refused", note="over 512 tokens")
        measurement = closeness.measure(self.reference, self.configuration({3: refused}), self.check)
        self.assertEqual(measurement.figures["pairs_unanswered"], 1)
        self.assertEqual(measurement.figures["identical_share"], 0.75)
        self.assertEqual(measurement.verdict, "fail")


class GenerationFiguresTest(unittest.TestCase):
    def test_the_three_figures_and_the_verdict_against_the_models_bar(self):
        reference = [
            closeness.GenerationReference("g-001", 3, (10, 11, 12, 13), ((10, 1, 2, 3, 4), (11, 1, 2, 3, 4), (12, 1, 2, 3, 4), (13, 1, 2, 3, 4))),
            closeness.GenerationReference("g-002", 2, (20, 21), ((20, 5, 6, 7, 8), (21, 5, 6, 7, 8))),
        ]
        # Positions 2 and 3 of the sequence (after the three prompt ids) ... stand for the continuation.
        tokens = [
            [0, 0, 10, 11, 4, 99, 0],  # positions 2..5: 10, 11 equal; 4 in top five; 99 outside
            [0, 20, 21],  # both equal
        ]
        measurement = closeness.generation_measurement(reference, tokens, model="qwen3.5:9b")
        # 4 of 6 lies below the 9B's bar.
        self.assertEqual(measurement.verdict, "fail")
        self.assertEqual(measurement.kind, "generate")
        self.assertEqual(measurement.figures["positions"], 6)
        self.assertAlmostEqual(measurement.figures["most_likely_equal_share"], 4 / 6)
        self.assertAlmostEqual(measurement.figures["most_likely_in_top_five_share"], 5 / 6)
        self.assertEqual(
            measurement.figures["prompts"],
            [
                {"id": "g-001", "positions": 4, "first_differing_position": 2, "tie_positions": 0, "tie_positions_differing": 0},
                {"id": "g-002", "positions": 2, "first_differing_position": None, "tie_positions": 0, "tie_positions_differing": 0},
            ],
        )
        self.assertEqual(measurement.figures["tie_positions"], 0)
        self.assertEqual(measurement.figures["tie_treatment"], closeness.TIE_TREATMENT)
        self.assertAlmostEqual(measurement.figures["most_likely_equal_share_outside_ties"], 4 / 6)
        self.assertEqual(measurement.thresholds, {"most_likely_equal_share_minimum": 0.94873046875})

    def test_a_reference_tie_position_counts_like_every_other_and_is_counted_apart(self):
        # Positions 2 and 3 of the continuation are ties; the configuration differs at 1 and 3.
        reference = [
            closeness.GenerationReference(
                "g-001", 2, (10, 11, 12, 13), ((10, 1, 2, 3, 4),) * 4, prompt_ids=(5, 6), continuation_ids=(10, 11, 12, 13), tie_positions=(2, 3)
            )
        ]
        measurement = closeness.generation_measurement(reference, [[0, 10, 99, 12, 98]], model="qwen3.5:9b")
        figures = measurement.figures
        self.assertEqual(figures["positions"], 4)
        self.assertAlmostEqual(figures["most_likely_equal_share"], 2 / 4)
        self.assertEqual(figures["tie_positions"], 2)
        self.assertEqual(figures["tie_positions_differing"], 1)
        # Outside the ties: positions 0 and 1, one of them equal.
        self.assertAlmostEqual(figures["most_likely_equal_share_outside_ties"], 1 / 2)
        self.assertEqual(figures["prompts"][0]["first_differing_position"], 1)
        self.assertEqual(figures["prompts"][0]["tie_positions_differing"], 1)
        self.assertEqual(reference[0].sequence, (5, 6, 10, 11, 12, 13))

    def test_a_sequence_too_short_for_its_continuation_is_refused(self):
        reference = [closeness.GenerationReference("g-001", 3, (10, 11), ((10,), (11,)))]
        with self.assertRaises(closeness.ClosenessError):
            closeness.generation_measurement(reference, [[0, 0, 10]], model="qwen3.5:9b")


def reference_record(prompts) -> dict:
    """A record in the layout of bench/tools/reference/generation.py."""
    return {
        "schema": 1,
        "kind": "generate",
        "model": "tiny:1b",
        "check_set": {"path": "bench/checksets/generation/tiny-1b.jsonl", "sha256": "ab" * 32},
        "template": {"path": "models/tiny-1b/chat_template.jinja", "sha256": "cd" * 32},
        "tokenizer": {"path": "models/tiny-1b/tokenizer.json", "sha256": "ef" * 32},
        "producer": {"library": "transformers"},
        "prompts": prompts,
    }


def reference_prompt(prompt_id, prompt_ids, continuation, ties=()) -> dict:
    return {
        "id": prompt_id,
        "prompt_tokens": len(prompt_ids),
        "continuation_tokens": len(continuation),
        "end_token_positions": [],
        "bf16_top_ties": len(ties),
        "bf16_tie_positions": list(ties),
        "prompt_ids": list(prompt_ids),
        "continuation_ids": list(continuation),
        "top_ids": [[token, 1, 2, 3, 4] for token in continuation],
        "top_scores": [[9.5, 8.0, 7.0, 6.0, 5.0] for _ in continuation],
        "text": "x" * len(continuation),
    }


class GenerationReferenceReaderTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / "generation.json"

    def write(self, record) -> Path:
        self.path.write_text(json.dumps(record), encoding="utf-8")
        return self.path

    def test_the_record_a_test_writes_is_read_back_prompt_by_prompt(self):
        record = reference_record(
            [reference_prompt("g-001", [7, 8, 9], [10, 11, 12, 13], ties=(1, 3)), reference_prompt("g-002", [5], [20, 21])]
        )
        prompts = closeness.read_generation_reference(self.write(record))
        self.assertEqual([p.prompt_id for p in prompts], ["g-001", "g-002"])
        first = prompts[0]
        self.assertEqual(first.prompt_length, 3)
        self.assertEqual(first.prompt_ids, (7, 8, 9))
        self.assertEqual(first.continuation_ids, (10, 11, 12, 13))
        self.assertEqual(first.most_likely, (10, 11, 12, 13))
        self.assertEqual(first.top_five, ((10, 1, 2, 3, 4), (11, 1, 2, 3, 4), (12, 1, 2, 3, 4), (13, 1, 2, 3, 4)))
        self.assertEqual(first.tie_positions, (1, 3))
        self.assertEqual(first.sequence, (7, 8, 9, 10, 11, 12, 13))
        self.assertEqual(prompts[1].sequence, (5, 20, 21))
        # The figures over the read record, against the reference's own continuation.
        measurement = closeness.generation_measurement(prompts, [list(p.sequence[1:]) + [0] for p in prompts], model="qwen3.5:9b")
        self.assertEqual(measurement.figures["most_likely_equal_share"], 1.0)
        self.assertEqual(measurement.figures["tie_positions"], 2)

    def test_a_broken_record_is_refused_with_the_problem_named(self):
        good = reference_prompt("g-001", [7, 8], [10, 11])
        cases = {
            "schema": {**reference_record([good]), "schema": 2},
            "kind": {**reference_record([good]), "kind": "embed"},
            "no prompts": reference_record([]),
            "continuation_tokens": reference_record([{**good, "continuation_tokens": 3}]),
            "top_ids": reference_record([{**good, "top_ids": [[1, 2, 3, 4, 5], [11, 1, 2, 3, 4]]}]),
            "top_ids rows": reference_record([{**good, "top_ids": [[10, 1, 2]]}]),
            "tie position": reference_record([{**good, "bf16_tie_positions": [7], "bf16_top_ties": 1}]),
            "tie count": reference_record([{**good, "bf16_tie_positions": [1], "bf16_top_ties": 2}]),
            "duplicate id": reference_record([good, good]),
            "prompt_ids": reference_record([{**good, "prompt_ids": []}]),
        }
        for name, record in cases.items():
            with self.subTest(case=name):
                with self.assertRaises(closeness.ClosenessError):
                    closeness.read_generation_reference(self.write(record))
        self.path.write_text("{", encoding="utf-8")
        with self.assertRaises(closeness.ClosenessError):
            closeness.read_generation_reference(self.path)


class GenerationTokensTest(unittest.TestCase):
    def test_the_tokens_file_round_trips_and_refuses_a_mismatch(self):
        reference = (
            closeness.GenerationReference("g-001", 2, (10, 11), ((10, 1, 2, 3, 4), (11, 1, 2, 3, 4)), prompt_ids=(7, 8), continuation_ids=(10, 11)),
        )
        record = closeness.generation_tokens_record(
            model="tiny:1b",
            check_set={"path": "c.jsonl", "sha256": "ab" * 32},
            reference={"path": "generation.json", "sha256": "cd" * 32},
            producer={"project": "fake", "configuration": "q8"},
            prompts=reference,
            tokens=[[1, 10, 11, 0]],
        )
        self.assertEqual(record["prompts"], [{"id": "g-001", "prompt_tokens": 2, "continuation_tokens": 2, "most_likely": [1, 10, 11, 0]}])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "raw" / "tokens.json"
            closeness.write_generation_tokens(path, record)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), record)
        with self.assertRaises(closeness.ClosenessError):
            closeness.generation_tokens_record(
                model="tiny:1b", check_set={}, reference={}, producer={}, prompts=reference, tokens=[[1, 10, 11]]
            )
        with self.assertRaises(closeness.ClosenessError):
            closeness.generation_tokens_record(
                model="tiny:1b", check_set={}, reference={}, producer={}, prompts=reference, tokens=[[1, 10], [1, 10]]
            )


def measured_record(**changes) -> dict:
    check = check_set(EMBED_CHECK, "tiny-embedder")
    vectors = {("e-001", 0): unit(1, 0), ("e-001", 1): unit(0, 1), ("e-001", 2): unit(1, 1), ("e-002", 0): unit(1, 2), ("e-002", 1): unit(2, 1)}
    reference = results_file("embed", "tiny-embedder", check, [raw.EmbedResult(r, i, "ok", vector=v) for (r, i), v in vectors.items()])
    measurement = closeness.measure(reference, reference, check)
    fields = dict(
        model="tiny-embedder",
        project="ort",
        configuration="default",
        measured_through_project="ort",
        measured_through_candidate="default",
        kind="embed",
        session_id="20261109T201500Z",
        date="2026-11-09T20:15:00Z",
        check_set={"path": check.source, "sha256": check.sha256},
        verdict_does_not_decide_participation=True,
        project_version="1.25.0",
        settings={"threads": "default"},
        model_files=[{"path": "x.onnx", "sha256": "ab" * 32}],
        reference={"path": "bench/reference/tiny-embedder/closeness.json", "sha256": "cd" * 32},
        raw_results={"path": "build/closeness-raw/tiny-embedder/x.json", "sha256": "ef" * 32},
        measurement=measurement,
    )
    fields.update(changes)
    return closeness.closeness_record(**fields)


class RecordTest(unittest.TestCase):
    def test_a_measured_record_passes_its_check_and_carries_the_flag(self):
        record = measured_record()
        self.assertEqual(closeness.problems(record), [])
        self.assertEqual(record["status"], "measured")
        self.assertEqual(record["verdict"], "pass")
        self.assertTrue(record["verdict_does_not_decide_participation"])
        self.assertEqual(record["note"], closeness.PARTICIPATION_NOTE)
        self.assertEqual(record["thresholds"], {"cosine_minimum": 0.999})
        self.assertEqual(closeness.problems(json.loads(json.dumps(record))), [])

    def test_a_record_without_the_flag_carries_no_note(self):
        record = measured_record(verdict_does_not_decide_participation=False)
        self.assertEqual(closeness.problems(record), [])
        self.assertIsNone(record["note"])

    def test_a_not_measurable_record_carries_its_reason_and_no_figures(self):
        record = closeness.closeness_record(
            model="tiny-embedder",
            project="llamacpp",
            configuration="f16",
            measured_through_project="llamacpp",
            measured_through_candidate="f16",
            kind="embed",
            session_id="20261109T201500Z",
            date="2026-11-09T20:15:00Z",
            check_set={"path": "bench/checksets/closeness/tiny-embedder.jsonl", "sha256": "ab" * 32},
            verdict_does_not_decide_participation=False,
            reason="no route for the architecture",
        )
        self.assertEqual(closeness.problems(record), [])
        self.assertEqual(record["status"], "not_measurable")
        self.assertIsNone(record["figures"])
        self.assertIsNone(record["verdict"])

    def test_a_record_needs_a_measurement_or_a_reason(self):
        with self.assertRaises(closeness.ClosenessError):
            measured_record(reason="also a reason")

    def test_a_changed_verdict_fails_the_check(self):
        record = measured_record()
        record["verdict"] = "fail"
        found = closeness.problems(record)
        self.assertEqual(found, ["the verdict is fail, the figures give pass"])

    def test_a_missing_key_and_a_wrong_threshold_are_named(self):
        record = measured_record()
        del record["raw_results"]
        self.assertTrue(any("raw_results" in problem for problem in closeness.problems(record)))
        record = measured_record()
        record["thresholds"] = {"cosine_minimum": 0.9}
        self.assertIn("thresholds are not those of the kind embed", closeness.problems(record))

    def test_the_configuration_name_is_restricted(self):
        record = measured_record(configuration="Q4_K_M")
        self.assertTrue(any("configuration" in problem for problem in closeness.problems(record)))
        self.assertEqual(closeness.problems(measured_record(configuration="q4_k-m.1")), [])

    def test_the_verdict_fits_the_kind(self):
        record = measured_record()
        record["verdict"] = "none"
        self.assertTrue(any("does not fit the kind" in problem for problem in closeness.problems(record)))


class FileTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.record = measured_record()
        self.frozen = self.directory / "FROZEN.sha256"
        self.frozen.write_text(
            f"{self.record['check_set']['sha256']}  closeness/tiny-embedder.jsonl\n", encoding="utf-8"
        )

    def run_check(self, *paths):
        output, errors = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            code = closeness.main(["--check", *map(str, paths), "--frozen", str(self.frozen)])
        return code, output.getvalue(), errors.getvalue()

    def test_the_file_is_named_by_session_project_and_configuration(self):
        path = closeness.write(self.record, self.directory / "tiny-embedder")
        self.assertEqual(path.name, "20261109T201500Z-ort-default.json")
        self.assertEqual(closeness.read(path), self.record)
        with self.assertRaises(FileExistsError):
            closeness.write(self.record, self.directory / "tiny-embedder")

    def test_an_invalid_record_is_not_written(self):
        self.record["verdict"] = "fail"
        with self.assertRaises(closeness.ClosenessError):
            closeness.write(self.record, self.directory / "tiny-embedder")
        self.assertFalse((self.directory / "tiny-embedder").exists())

    def test_the_command_line_checks_the_record_and_the_frozen_hash(self):
        closeness.write(self.record, self.directory / "tiny-embedder")
        code, output, errors = self.run_check(self.directory / "tiny-embedder")
        self.assertEqual((code, errors), (0, ""))
        self.assertIn("measured  pass", output)

    def test_a_check_set_that_is_not_frozen_or_changed_fails(self):
        closeness.write(self.record, self.directory / "tiny-embedder")
        self.frozen.write_text("00" * 32 + "  closeness/tiny-embedder.jsonl\n", encoding="utf-8")
        code, _, errors = self.run_check(self.directory / "tiny-embedder")
        self.assertEqual(code, 1)
        self.assertIn("differs from the frozen one", errors)
        self.frozen.write_text("", encoding="utf-8")
        code, _, errors = self.run_check(self.directory / "tiny-embedder")
        self.assertEqual(code, 1)
        self.assertIn("not named in FROZEN.sha256", errors)

    def test_the_command_line_fails_on_a_changed_record(self):
        path = closeness.write(self.record, self.directory)
        changed = copy.deepcopy(self.record)
        changed["figures"]["every_text_reaches_threshold"] = False
        path.write_text(json.dumps(changed), encoding="utf-8")
        code, _, errors = self.run_check(path)
        self.assertEqual(code, 1)
        self.assertIn("verdict", errors)
        self.assertEqual(self.run_check(self.directory / "nothing")[0], 1)


if __name__ == "__main__":
    unittest.main()
