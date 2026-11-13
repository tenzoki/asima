"""The MLX encoder adapter without a model: the candidate names per published
precision and their order, the `create` paths (no configuration, a model the
project cannot run, a missing harness environment, a missing or differing
weight file, an unknown name), the runner's flags with the token-label
settings mirrored from the ONNX Runtime adapter, the request objects and the
result parsing."""

from __future__ import annotations

import hashlib
import tempfile
import tomllib
import unittest
from pathlib import Path

from bench.harness import manifest, raw
from bench.harness.adapters import mlx_enc, ort
from bench.harness.adapters.base import (
    AdapterContext,
    AdapterError,
    CannotRun,
    NeedsConfiguration,
    capped_token_limit,
)
from bench.harness.requests import parse_request_bytes
from bench.harness.tests.fakes import VALID_MANIFEST, request_bytes

EMBEDDER = {
    "name": "tiny-embedder",
    "dir": "tiny-embedder",
    "kind": "embed",
    "precision": "fp32",
    "pooling": "mean",
    "dimension": 4,
    "token_limit": 256,
    "query_prefix": "query: ",
    "passage_prefix": "",
    "files": [{"path": "model.safetensors", "size": 4, "sha256": hashlib.sha256(b"GGUF").hexdigest()}, {"path": "tokenizer.json", "size": 2, "sha256": hashlib.sha256(b"{}").hexdigest()}],
    "tokenizer": {"family": "wordpiece", "file": "tokenizer.json"},
}
BF16_EMBEDDER = {**EMBEDDER, "name": "tiny-qwen", "dir": "tiny-qwen", "precision": "bf16", "pooling": "last_token", "token_limit": 32768, "token_cap": 512}
FP16_CLASSIFIER = {"name": "tiny-nli", "dir": "tiny-nli", "kind": "label_pairs", "precision": "fp16", "token_limit": 512, "files": EMBEDDER["files"], "tokenizer": EMBEDDER["tokenizer"]}
SAT = {"name": "sat-3l-sm", "dir": "sat-3l-sm", "kind": "label_tokens", "precision": "fp32", "token_limit": 512}
NER = {"name": "xlm-roberta-base-mapa_coarse-ner", "dir": "xlm-roberta-base-mapa_coarse-ner", "kind": "label_tokens", "precision": "bf16", "token_limit": 512}
GENERATIVE = {"name": "tiny:1b", "dir": "tiny-1b", "kind": "generate", "precision": "bf16", "token_limit": 4096}


def context(model, configuration=None, root=Path("/nowhere"), models=None, limit=None):
    return AdapterContext(
        model=model, manifest=models, request_set=None, repository_root=root, configuration=configuration, token_limit=limit
    )


class CandidateTest(unittest.TestCase):
    def test_an_fp32_model_offers_f16_then_f32_in_the_llamacpp_naming(self):
        names = [candidate.name for candidate in mlx_enc.candidates(context(EMBEDDER))]
        self.assertEqual(
            names,
            [
                "f16-whole", "f16-sorted-s1", "f16-sorted-s4", "f16-sorted-s16",
                "f32-whole", "f32-sorted-s1", "f32-sorted-s4", "f32-sorted-s16",
            ],
        )
        self.assertTrue(all(candidate.stands_in_for is None for candidate in mlx_enc.candidates(context(EMBEDDER))))

    def test_a_bf16_model_offers_f16_then_bf16_and_an_fp16_model_f16_alone(self):
        self.assertEqual(mlx_enc.precisions(BF16_EMBEDDER), ["f16", "bf16"])
        self.assertEqual([c.name for c in mlx_enc.candidates(context(BF16_EMBEDDER))][4:], ["bf16-whole", "bf16-sorted-s1", "bf16-sorted-s4", "bf16-sorted-s16"])
        self.assertEqual(mlx_enc.precisions(FP16_CLASSIFIER), ["f16"])
        self.assertEqual([c.name for c in mlx_enc.candidates(context(FP16_CLASSIFIER))], ["f16-whole", "f16-sorted-s1", "f16-sorted-s4", "f16-sorted-s16"])

    def test_a_name_parses_into_precision_layout_and_sequences(self):
        self.assertEqual(mlx_enc.parse_candidate(EMBEDDER, "f16-whole"), ("f16", "whole", 0))
        self.assertEqual(mlx_enc.parse_candidate(EMBEDDER, "f32-sorted-s16"), ("f32", "sorted", 16))
        with self.assertRaises(ValueError):
            mlx_enc.parse_candidate(EMBEDDER, "f16-sorted-s3")
        with self.assertRaises(ValueError):
            mlx_enc.parse_candidate(EMBEDDER, "bf16-whole")
        with self.assertRaises(ValueError):
            mlx_enc.parse_candidate(FP16_CLASSIFIER, "f32-whole")

    def test_a_model_the_project_cannot_run_is_refused_with_its_reason(self):
        for name in mlx_enc.CANNOT_RUN:
            model = {"name": name, "dir": name, "kind": "embed", "precision": "fp32", "token_limit": 512}
            with self.subTest(model=name):
                with self.assertRaises(CannotRun) as caught:
                    mlx_enc.candidates(context(model))
                self.assertIn("not supported", str(caught.exception))
                with self.assertRaises(CannotRun):
                    mlx_enc.create(context(model, "f16-whole"))

    def test_a_generative_model_and_an_unknown_token_label_model_are_refused(self):
        with self.assertRaises(CannotRun):
            mlx_enc.candidates(context(GENERATIVE))
        with self.assertRaises(CannotRun) as caught:
            mlx_enc.candidates(context({**SAT, "name": "other-labels"}))
        self.assertIn("no window settings", str(caught.exception))


class CreateTest(unittest.TestCase):
    def test_no_configuration_raises_needs_configuration_before_any_file_is_read(self):
        with self.assertRaises(NeedsConfiguration):
            mlx_enc.create(context(EMBEDDER))

    def test_an_unknown_name_is_an_adapter_error(self):
        with self.assertRaises(AdapterError):
            mlx_enc.create(context(EMBEDDER, "f16-sorted-s2"))

    def test_a_missing_environment_names_the_venv_target(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(AdapterError) as caught:
                mlx_enc.create(context(EMBEDDER, "f16-whole", Path(directory)))
            self.assertIn(mlx_enc.VENV_TARGET, str(caught.exception))

    def test_the_weight_file_is_checked_against_the_manifest_and_the_adapter_names_its_command(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            python = root / mlx_enc.PYTHON
            python.parent.mkdir(parents=True)
            python.write_text("", encoding="utf-8")
            models = manifest.Manifest(path="models.toml", data=tomllib.loads(VALID_MANIFEST))
            model = models.model("tiny-embedder")
            with self.assertRaises(AdapterError) as caught:
                mlx_enc.create(context(model, "f16-whole", root, models))
            self.assertIn(mlx_enc.FETCH_TARGET, str(caught.exception))
            model_dir = root / "models" / "tiny-embedder"
            model_dir.mkdir(parents=True)
            (model_dir / "model.safetensors").write_bytes(b"x" * 1000)
            (model_dir / "tokenizer.json").write_bytes(b"0123456789")
            with self.assertRaises(AdapterError) as caught:
                mlx_enc.create(context(model, "f16-whole", root, models))
            self.assertIn("SHA-256", str(caught.exception))
            # A manifest whose hashes match the written bytes.
            weights_sha = hashlib.sha256(b"x" * 1000).hexdigest()
            data = tomllib.loads(VALID_MANIFEST.replace("a" * 64, weights_sha))
            models = manifest.Manifest(path="models.toml", data=data)
            model = models.model("tiny-embedder")
            adapter = mlx_enc.create(context(model, "f32-sorted-s4", root, models))
            self.assertEqual(adapter.project, "mlx")
            self.assertEqual(adapter.configuration, "f32-sorted-s4")
            command = adapter.command()
            self.assertEqual(command[:4], [str(python), "-B", "-m", "bench.mlx.enc"])
            flags = dict(zip(command[4::2], command[5::2]))
            self.assertEqual(flags["--model-dir"], str(model_dir))
            self.assertEqual(flags["--weights"], str(model_dir / "model.safetensors"))
            self.assertEqual(flags["--vendor-dir"], str(root / mlx_enc.VENDOR_ROOT / "tiny-embedder"))
            self.assertEqual(flags["--source-sha256"], weights_sha)
            self.assertEqual(flags["--precision"], "f32")
            self.assertEqual(flags["--layout"], "sorted")
            self.assertEqual(flags["--seqs"], "4")
            # ax-k2-1's cap of 256 is the limit, not the published 512, in a
            # timed run; the closeness run names the reference's 512.
            self.assertEqual(flags["--limit"], "256")
            named = mlx_enc.create(context(model, "f32-sorted-s4", root, models, limit=512))
            self.assertEqual(named.command()[named.command().index("--limit") + 1], "512")

    def test_a_model_with_two_or_no_weight_files_is_refused(self):
        with self.assertRaises(AdapterError):
            mlx_enc.weights_entry({**EMBEDDER, "files": [{"path": "config.json"}]})
        with self.assertRaises(AdapterError):
            mlx_enc.weights_entry({**EMBEDDER, "files": [{"path": "model.safetensors"}, {"path": "pytorch_model.bin"}]})
        self.assertEqual(mlx_enc.weights_entry({**EMBEDDER, "files": [{"path": "pytorch_model.bin"}]}).path, "pytorch_model.bin")


class ArgumentTest(unittest.TestCase):
    def flags(self, model, precision, layout, sequences, limit=None):
        """The flags under `limit`, or under what a timed run holds to."""
        arguments = mlx_enc._arguments(model, capped_token_limit(model) if limit is None else limit, precision, layout, sequences)
        return dict(zip(arguments[::2], arguments[1::2]))

    def test_an_embedder_passes_pooling_limit_and_prefixes(self):
        flags = self.flags(EMBEDDER, "f16", "sorted", 4)
        self.assertEqual(flags["--kind"], "embed")
        self.assertEqual(flags["--precision"], "f16")
        self.assertEqual(flags["--pooling"], "mean")
        self.assertEqual(flags["--limit"], "256")
        self.assertEqual(flags["--dimension"], "4")
        self.assertEqual(flags["--query-prefix"], "query: ")
        self.assertEqual(flags["--passage-prefix"], "")
        capped = self.flags(BF16_EMBEDDER, "bf16", "whole", 0)
        self.assertEqual(capped["--limit"], "512")
        self.assertEqual(capped["--pooling"], "last_token")
        self.assertEqual(capped["--seqs"], "0")
        # The closeness run of a capped model names the reference's limit.
        self.assertEqual(self.flags(BF16_EMBEDDER, "bf16", "whole", 0, limit=32768)["--limit"], "32768")

    def test_the_token_label_settings_are_those_of_the_onnx_runtime_adapter(self):
        for model in (SAT, NER):
            flags = self.flags(model, "f16", "whole", 0)
            expected = ort.TOKEN_LABEL_SETTINGS[model["name"]]
            for key, value in expected.items():
                self.assertEqual(flags[f"--{key}"], str(value), key)
        self.assertEqual(self.flags(SAT, "f16", "whole", 0)["--special-positions"], "drop")
        self.assertEqual(self.flags(SAT, "f16", "whole", 0)["--last-window"], "full")
        self.assertEqual(self.flags(NER, "f16", "whole", 0)["--special-positions"], "keep")
        self.assertEqual(self.flags(NER, "f16", "whole", 0)["--last-window"], "remainder")
        self.assertNotIn("--threshold", self.flags(NER, "f16", "whole", 0))

    def test_the_classifier_passes_the_limit_and_no_pooling(self):
        flags = self.flags(FP16_CLASSIFIER, "f16", "sorted", 16)
        self.assertEqual(flags["--kind"], "label_pairs")
        self.assertNotIn("--pooling", flags)
        self.assertEqual(flags["--limit"], "512")


class WireTest(unittest.TestCase):
    def test_request_objects_carry_what_the_runner_reads(self):
        embed = parse_request_bytes(request_bytes([{"id": "e-001", "kind": "embed", "role": "query", "texts": ["a", "b"]}]), "embed.jsonl").requests[0]
        tokens = parse_request_bytes(request_bytes([{"id": "t-001", "kind": "label_tokens", "texts": ["a b"]}]), "tokens.jsonl").requests[0]
        pairs = parse_request_bytes(request_bytes([{"id": "p-001", "kind": "label_pairs", "pairs": [["p", "h"]]}]), "pairs.jsonl").requests[0]
        self.assertEqual(mlx_enc.request_object(embed), {"id": "e-001", "role": "query", "texts": ["a", "b"]})
        self.assertEqual(mlx_enc.request_object(tokens), {"id": "t-001", "texts": ["a b"]})
        self.assertEqual(mlx_enc.request_object(pairs), {"id": "p-001", "pairs": [["p", "h"]]})

    def test_results_parse_into_the_raw_types_with_states_and_notes(self):
        embed = mlx_enc.parse_results(
            "embed",
            [
                {"request": "e-001", "index": 0, "state": "ok", "tokens": 3, "vector": [0.6, 0.8]},
                {"request": "e-001", "index": 1, "state": "shortened", "tokens": 256, "note": "cut", "vector": [1.0, 0.0]},
            ],
        )
        self.assertEqual(embed[0], raw.EmbedResult("e-001", 0, "ok", tokens=3, vector=(0.6, 0.8)))
        self.assertEqual(embed[1].state, "shortened")
        tokens = mlx_enc.parse_results("label_tokens", [{"request": "t-001", "index": 0, "state": "ok", "tokens": 4, "ids": [0, 5, 6, 2], "labels": [0, 1, 0, 0]}])
        self.assertEqual(tokens[0], raw.TokenLabelsResult("t-001", 0, "ok", tokens=4, ids=(0, 5, 6, 2), labels=(0, 1, 0, 0)))
        pairs = mlx_enc.parse_results(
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
