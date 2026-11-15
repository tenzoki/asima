"""The llama.cpp adapter without a model: the candidate names and their
order, the generative ladder with its stand-in, the `create` paths (no
configuration, a model the project cannot run, a missing runner, file or
blob, an unknown name), the runner's flags, the request objects, the result
and outcome parsing and the template summary."""

from __future__ import annotations

import collections
import hashlib
import tempfile
import unittest
from unittest import mock
from pathlib import Path

from bench.harness import raw
from bench.harness.adapters import llamacpp
from bench.harness.adapters.base import (
    AdapterError,
    CannotRun,
    NeedsConfiguration,
    capped_token_limit,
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
BLOB_DIGEST = "sha256:" + "0123456789abcdef" * 4
GENERATIVE_WITH_BLOB = {
    **GENERATIVE,
    "ollama": {
        "tag": "tiny:1b",
        "id": "01234567",
        "runner": "llamacpp",
        "quantisation": "Q4_K_M",
        "model_blob_digest": BLOB_DIGEST,
        "model_blob_size": 4,
    },
}


def context(model, configuration=None, root=Path("/nowhere"), limit=None):
    """An `AdapterContext` with the fields `create` and `candidates` read."""
    from bench.harness.adapters.base import AdapterContext

    return AdapterContext(
        model=model, manifest=None, request_set=None, repository_root=root, configuration=configuration, token_limit=limit
    )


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

    def test_a_generative_model_offers_the_rungs_smallest_first_and_a_stand_in_where_ollama_has_a_blob(self):
        plain = llamacpp.candidates(context(GENERATIVE))
        self.assertEqual([candidate.name for candidate in plain], ["q4_k_m", "q8_0", "bf16"])
        self.assertTrue(all(candidate.stands_in_for is None for candidate in plain))
        with_blob = llamacpp.candidates(context(GENERATIVE_WITH_BLOB))
        self.assertEqual([candidate.name for candidate in with_blob], ["q4_k_m", "q5_k_m", "q8_0", "bf16", "ollama-q4_k_m"])
        self.assertEqual(with_blob[-1].stands_in_for, "ollama")
        self.assertIsNone(llamacpp.stand_in_name(GENERATIVE))
        # A tag without a blob (the 9B model, which Ollama runs from safetensors blobs) has no stand-in.
        self.assertIsNone(llamacpp.stand_in_name({**GENERATIVE, "ollama": {"tag": "tiny:1b", "quantisation": "nvfp4"}}))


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

    def test_a_rung_names_its_file_and_the_stand_in_loads_the_checked_blob(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runner = root / llamacpp.RUNNER
            runner.parent.mkdir(parents=True)
            runner.write_text("", encoding="utf-8")
            with self.assertRaises(AdapterError) as caught:
                llamacpp.create(context(GENERATIVE, "q8_0", root))
            self.assertIn("tiny-1b-q8_0.gguf", str(caught.exception))
            gguf = root / llamacpp.GGUF_ROOT / "tiny-1b-q8_0.gguf"
            gguf.parent.mkdir(parents=True)
            gguf.write_bytes(b"GGUF")
            adapter = llamacpp.create(context(GENERATIVE, "q8_0", root))
            self.assertEqual(adapter.configuration, "q8_0")
            self.assertEqual(adapter._model_file.path, str(gguf))
            self.assertEqual(adapter._kind, "generate")
            flags = dict(zip(adapter._arguments[::2], adapter._arguments[1::2]))
            self.assertEqual(flags["--kind"], "generate")
            self.assertEqual(flags["--ctx"], str(llamacpp.CONTEXT_SIZE))
            self.assertEqual(flags["--batch"], str(llamacpp.PROMPT_BATCH))
            self.assertEqual(flags["--score-batch"], str(llamacpp.SCORE_BATCH))
            with self.assertRaises(AdapterError):
                llamacpp.create(context(GENERATIVE, "f16-whole", root))
            # The stand-in: the blob is found in the store, its size and hash checked.
            store = root / "ollama-store"
            table = GENERATIVE_WITH_BLOB["ollama"]
            blob = llamacpp.ollama_blob_path(table, store)
            self.assertEqual(blob, store / "blobs" / ("sha256-" + "0123456789abcdef" * 4))
            with self.assertRaises(AdapterError) as caught:
                llamacpp.ollama_blob(table, store)
            self.assertIn("missing", str(caught.exception))
            blob.parent.mkdir(parents=True)
            blob.write_bytes(b"12345")
            with self.assertRaises(AdapterError) as caught:
                llamacpp.ollama_blob(table, store)
            self.assertIn("5 bytes", str(caught.exception))
            blob.write_bytes(b"1234")
            with self.assertRaises(AdapterError) as caught:
                llamacpp.ollama_blob(table, store)
            self.assertIn("hashes to", str(caught.exception))
            real = hashlib.sha256(b"1234").hexdigest()
            table = {**table, "model_blob_digest": "sha256:" + real}
            real_blob = store / "blobs" / f"sha256-{real}"
            real_blob.write_bytes(b"1234")
            self.assertEqual(llamacpp.ollama_blob(table, store).sha256, real)
            self.assertEqual(llamacpp.ollama_models_root(), llamacpp.ollama_models_root().expanduser())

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
            # A timed run holds to the limit; a run that names one, to that.
            self.assertEqual(adapter._arguments[adapter._arguments.index("--limit") + 1], "256")
            named = llamacpp.create(context(EMBEDDER, "f32-sorted-s4", root, limit=1024))
            self.assertEqual(named._arguments[named._arguments.index("--limit") + 1], "1024")


def shutil_usage(free: int):
    """What shutil.disk_usage returns, with `free` bytes free."""
    return collections.namedtuple("usage", "total used free")(free, 0, free)


# A stand-in for llama-quantize: copies the source to the output and records its arguments.
FAKE_QUANTIZER = '#!/bin/sh\necho "$@" >> "$(dirname "$0")/calls"\ncp "$1" "$2"\n'


class AdapterBuiltRungTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        runner = self.root / llamacpp.RUNNER
        runner.parent.mkdir(parents=True)
        runner.write_text("", encoding="utf-8")
        self.quantizer = self.root / llamacpp.QUANTIZE
        self.quantizer.parent.mkdir(parents=True)
        self.quantizer.write_text(FAKE_QUANTIZER, encoding="utf-8")
        self.quantizer.chmod(0o755)
        self.source = llamacpp.rung_path(self.root, GENERATIVE_WITH_BLOB, "bf16")
        self.source.parent.mkdir(parents=True)
        self.source.write_bytes(b"GGUF-bf16")

    def tearDown(self):
        self.directory.cleanup()

    def calls(self):
        path = self.quantizer.parent / "calls"
        return path.read_text(encoding="utf-8").splitlines() if path.is_file() else []

    def test_q5_k_m_is_offered_only_beside_ollamas_blob(self):
        self.assertEqual(llamacpp.rungs_of(GENERATIVE), ["q4_k_m", "q8_0", "bf16"])
        self.assertEqual(llamacpp.rungs_of(GENERATIVE_WITH_BLOB), ["q4_k_m", "q5_k_m", "q8_0", "bf16"])
        with self.assertRaises(AdapterError) as caught:
            llamacpp.create(context(GENERATIVE, "q5_k_m", self.root))
        self.assertIn("is not a candidate", str(caught.exception))
        self.assertEqual(self.calls(), [])

    def test_a_missing_q5_k_m_is_quantised_once_from_the_bf16_file_and_a_script_rung_never(self):
        # The free space of the machine running the tests does not decide the test.
        plenty = mock.patch.object(llamacpp.shutil, "disk_usage", lambda _: shutil_usage(100 * llamacpp.GIB))
        self.enterContext(plenty)
        adapter = llamacpp.create(context(GENERATIVE_WITH_BLOB, "q5_k_m", self.root))
        target = llamacpp.rung_path(self.root, GENERATIVE_WITH_BLOB, "q5_k_m")
        self.assertEqual(adapter._model_file.path, str(target))
        self.assertEqual(target.read_bytes(), b"GGUF-bf16")
        self.assertFalse(target.with_name(target.name + ".partial").exists())
        self.assertEqual(self.calls(), [f"{self.source} {target}.partial Q5_K_M"])
        llamacpp.create(context(GENERATIVE_WITH_BLOB, "q5_k_m", self.root))
        self.assertEqual(len(self.calls()), 1)
        with self.assertRaises(AdapterError) as caught:
            llamacpp.create(context(GENERATIVE_WITH_BLOB, "q8_0", self.root))
        self.assertIn(llamacpp.BUILD_TARGET, str(caught.exception))
        self.assertEqual(len(self.calls()), 1)

    def test_the_build_stops_below_the_free_space_and_without_its_source(self):
        with self.assertRaises(AdapterError) as caught:
            llamacpp.build_rung(self.root, GENERATIVE_WITH_BLOB, "q5_k_m", free_bytes=lambda _: 29 * llamacpp.GIB)
        self.assertIn("below the 30 GiB", str(caught.exception))
        self.source.unlink()
        with self.assertRaises(AdapterError) as caught:
            llamacpp.build_rung(self.root, GENERATIVE_WITH_BLOB, "q5_k_m", free_bytes=lambda _: 100 * llamacpp.GIB)
        self.assertIn("tiny-1b-bf16.gguf is missing", str(caught.exception))
        self.assertEqual(self.calls(), [])


class ArgumentTest(unittest.TestCase):
    def flags(self, model, layout, sequences, limit=None):
        """The flags under `limit`, or under what a timed run holds to."""
        arguments = llamacpp._arguments(model, capped_token_limit(model) if limit is None else limit, layout, sequences)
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

    def test_a_limit_the_run_names_replaces_the_cap_and_sets_the_budget(self):
        # The closeness run of a capped model names the reference's limit.
        flags = self.flags(CAPPED_EMBEDDER, "whole", 0, limit=32768)
        self.assertEqual(flags["--limit"], "32768")
        self.assertEqual(flags["--budget"], "32768")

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
        generate = parse_request_bytes(
            request_bytes(
                [{"id": "g-001", "messages": [{"role": "user", "content": "u"}], "template_vars": {"enable_thinking": False}, "max_tokens": 5, "temperature": 0}]
            ),
            "generate.jsonl",
        ).requests[0]
        self.assertEqual(
            llamacpp.request_object(generate),
            {"id": "g-001", "messages": [{"role": "user", "content": "u"}], "template_vars": {"enable_thinking": False}, "max_tokens": 5, "temperature": 0},
        )

    def test_outcomes_parse_into_the_token_fields_of_a_generation_request(self):
        outcome = llamacpp.parse_outcome(
            {"id": "g-001", "prompt_tokens": 87, "generated_tokens": 5, "stop_cause": "limit", "details": {"generated_bytes": 20}}
        )
        self.assertEqual((outcome.request_id, outcome.prompt_tokens, outcome.generated_tokens, outcome.stop_cause), ("g-001", 87, 5, "limit"))
        self.assertEqual(outcome.details, {"generated_bytes": 20})
        plain = llamacpp.parse_outcome({"id": "e-001"})
        self.assertEqual((plain.request_id, plain.prompt_tokens, plain.generated_tokens, plain.stop_cause), ("e-001", None, None, None))

    def test_the_template_summary_hashes_the_source_and_compares_it_with_the_published_file(self):
        with tempfile.TemporaryDirectory() as directory:
            published = Path(directory) / "chat_template.jinja"
            published.write_text("{{ bos_token }}", encoding="utf-8")
            summary = llamacpp.template_summary("{{ bos_token }}", published)
            self.assertTrue(summary["present"])
            self.assertTrue(summary["equals_published_file"])
            self.assertEqual(summary["characters"], 15)
            self.assertFalse(llamacpp.template_summary("{{ eos_token }}", published)["equals_published_file"])
            self.assertIsNone(llamacpp.template_summary("{{ eos_token }}", None)["equals_published_file"])
            self.assertEqual(llamacpp.template_summary(None, published), {"present": False})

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
