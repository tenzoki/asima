"""The llama.cpp adapter without a model: the candidate names and their
order, the `create` paths (no configuration, a model the project cannot
run, the generative part, a missing runner or file, an unknown name), the
runner's flags, the request objects and the result parsing."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from bench.harness import raw
from bench.harness.adapters import llamacpp
from bench.harness.adapters.base import (
    AdapterError,
    CannotRun,
    NeedsConfiguration,
)
from bench.harness.requests import parse_request_bytes
from bench.harness.tests.fakes import request_bytes

EMBEDDER = {
    "name": "tiny-embedder",
    "dir": "tiny-embedder",
    "kind": "embed",
    "pooling": "mean",
    "dimension": 4,
    "token_limit": 256,
    "query_prefix": "query: ",
    "passage_prefix": "",
}
CAPPED_EMBEDDER = {**EMBEDDER, "name": "capped", "dir": "capped", "pooling": "last_token", "token_limit": 32768, "token_cap": 512}
CLASSIFIER = {"name": "tiny-nli", "dir": "tiny-nli", "kind": "label_pairs", "token_limit": 512}
GENERATIVE = {"name": "tiny:1b", "dir": "tiny-1b", "kind": "generate", "token_limit": 4096}


def context(model, configuration=None, root=Path("/nowhere")):
    """An `AdapterContext` with the fields `create` and `candidates` read."""
    from bench.harness.adapters.base import AdapterContext

    return AdapterContext(model=model, manifest=None, request_set=None, repository_root=root, configuration=configuration)


class CandidateTest(unittest.TestCase):
    def test_the_eight_names_stand_in_a_fixed_order_f16_first(self):
        names = [candidate.name for candidate in llamacpp.candidates(context(EMBEDDER))]
        self.assertEqual(
            names,
            [
                "f16-whole", "f16-sorted-s1", "f16-sorted-s4", "f16-sorted-s16",
                "f32-whole", "f32-sorted-s1", "f32-sorted-s4", "f32-sorted-s16",
            ],
        )
        self.assertTrue(all(candidate.stands_in_for is None for candidate in llamacpp.candidates(context(CLASSIFIER))))

    def test_a_name_parses_into_outtype_layout_and_sequences(self):
        self.assertEqual(llamacpp.parse_candidate("f16-whole"), ("f16", "whole", 0))
        self.assertEqual(llamacpp.parse_candidate("f32-sorted-s16"), ("f32", "sorted", 16))
        with self.assertRaises(ValueError):
            llamacpp.parse_candidate("f16-sorted-s3")
        with self.assertRaises(ValueError):
            llamacpp.parse_candidate("q8_0-whole")

    def test_a_model_the_project_cannot_run_is_refused_with_its_reason(self):
        for name in llamacpp.CANNOT_RUN:
            model = {"name": name, "dir": name, "kind": "label_tokens", "token_limit": 512}
            with self.subTest(model=name):
                with self.assertRaises(CannotRun) as caught:
                    llamacpp.candidates(context(model))
                self.assertIn("not supported", str(caught.exception))
                with self.assertRaises(CannotRun):
                    llamacpp.create(context(model, "f16-whole"))

    def test_the_generative_part_is_refused_until_step_15(self):
        with self.assertRaises(CannotRun):
            llamacpp.candidates(context(GENERATIVE))
        with self.assertRaises(CannotRun):
            llamacpp.create(context(GENERATIVE, "f16-whole"))


class CreateTest(unittest.TestCase):
    def test_no_configuration_raises_needs_configuration_before_any_file_is_read(self):
        with self.assertRaises(NeedsConfiguration):
            llamacpp.create(context(EMBEDDER))

    def test_an_unknown_name_is_an_adapter_error(self):
        with self.assertRaises(AdapterError):
            llamacpp.create(context(EMBEDDER, "f16-sorted-s2"))

    def test_a_missing_runner_or_file_names_the_build_target(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(AdapterError) as caught:
                llamacpp.create(context(EMBEDDER, "f16-whole", root))
            self.assertIn(llamacpp.BUILD_TARGET, str(caught.exception))
            runner = root / llamacpp.RUNNER
            runner.parent.mkdir(parents=True)
            runner.write_text("", encoding="utf-8")
            with self.assertRaises(AdapterError) as caught:
                llamacpp.create(context(EMBEDDER, "f16-whole", root))
            self.assertIn("tiny-embedder-f16.gguf", str(caught.exception))

    def test_an_adapter_names_its_configuration_and_its_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runner = root / llamacpp.RUNNER
            runner.parent.mkdir(parents=True)
            runner.write_text("", encoding="utf-8")
            gguf = root / llamacpp.GGUF_ROOT / "tiny-embedder-f32.gguf"
            gguf.parent.mkdir(parents=True)
            gguf.write_bytes(b"GGUF")
            adapter = llamacpp.create(context(EMBEDDER, "f32-sorted-s4", root))
            self.assertEqual(adapter.project, "llamacpp")
            self.assertEqual(adapter.configuration, "f32-sorted-s4")
            self.assertEqual(adapter._model_file.path, str(gguf))
            self.assertEqual(len(adapter._model_file.sha256), 64)


class ArgumentTest(unittest.TestCase):
    def flags(self, model, layout, sequences):
        arguments = llamacpp._arguments(model, layout, sequences)
        return dict(zip(arguments[::2], arguments[1::2]))

    def test_an_embedder_passes_pooling_limit_budget_and_prefixes(self):
        flags = self.flags(EMBEDDER, "sorted", 4)
        self.assertEqual(flags["--kind"], "embed")
        self.assertEqual(flags["--pooling"], "mean")
        self.assertEqual(flags["--limit"], "256")
        self.assertEqual(flags["--budget"], str(llamacpp.MINIMUM_BUDGET))
        self.assertEqual(flags["--layout"], "sorted")
        self.assertEqual(flags["--seqs"], "4")
        self.assertEqual(flags["--dimension"], "4")
        self.assertEqual(flags["--query-prefix"], "query: ")
        self.assertEqual(flags["--passage-prefix"], "")

    def test_the_cap_of_ax_k2_1_is_the_limit_and_the_budget_grows_with_a_large_limit(self):
        flags = self.flags(CAPPED_EMBEDDER, "whole", 0)
        self.assertEqual(flags["--limit"], "512")
        self.assertEqual(flags["--pooling"], "last")
        self.assertEqual(flags["--seqs"], "0")
        big = self.flags({**EMBEDDER, "token_limit": 32768}, "whole", 0)
        self.assertEqual(big["--limit"], "32768")
        self.assertEqual(big["--budget"], "32768")

    def test_the_classifier_passes_no_pooling(self):
        flags = self.flags(CLASSIFIER, "sorted", 16)
        self.assertEqual(flags["--kind"], "label_pairs")
        self.assertNotIn("--pooling", flags)
        self.assertEqual(flags["--limit"], "512")


class WireTest(unittest.TestCase):
    def test_request_objects_carry_what_the_runner_reads(self):
        embed = parse_request_bytes(
            request_bytes([{"id": "e-001", "kind": "embed", "role": "query", "texts": ["a", "b"]}]), "embed.jsonl"
        ).requests[0]
        pairs = parse_request_bytes(
            request_bytes([{"id": "p-001", "kind": "label_pairs", "pairs": [["p", "h"]]}]), "pairs.jsonl"
        ).requests[0]
        self.assertEqual(llamacpp.request_object(embed), {"id": "e-001", "role": "query", "texts": ["a", "b"]})
        self.assertEqual(llamacpp.request_object(pairs), {"id": "p-001", "pairs": [["p", "h"]]})

    def test_results_parse_into_the_raw_types_with_states_and_notes(self):
        embed = llamacpp.parse_results(
            "embed",
            [
                {"request": "e-001", "index": 0, "state": "ok", "tokens": 3, "vector": [0.6, 0.8]},
                {"request": "e-001", "index": 1, "state": "shortened", "tokens": 256, "note": "cut", "vector": [1.0, 0.0]},
            ],
        )
        self.assertEqual(embed[0], raw.EmbedResult("e-001", 0, "ok", tokens=3, vector=(0.6, 0.8)))
        self.assertEqual(embed[1].state, "shortened")
        self.assertEqual(embed[1].note, "cut")
        pairs = llamacpp.parse_results(
            "label_pairs",
            [
                {"request": "p-001", "index": 0, "state": "ok", "tokens": 9, "label": 1, "probabilities": [0.25, 0.75]},
                {"request": "p-001", "index": 1, "state": "refused", "tokens": 600, "note": "over the limit"},
            ],
        )
        self.assertEqual(pairs[0], raw.PairLabelsResult("p-001", 0, "ok", tokens=9, label=1, probabilities=(0.25, 0.75)))
        self.assertEqual(pairs[1], raw.PairLabelsResult("p-001", 1, "refused", note="over the limit", tokens=600))


if __name__ == "__main__":
    unittest.main()
