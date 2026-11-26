"""The memory run against a fake adapter: the record it writes, the ruled
reading and the budget verdicts, the file term by the opening rule of the
weight readers, the transcription of the budget estimate pinned to the
figures of `budget.rs`, the check of a record and of its frozen hash, and
the two ways a run writes nothing. No test runs a model or reads the
machine."""

from __future__ import annotations

import contextlib
import copy
import io
import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

from bench.harness import memory, records
from bench.harness.adapters.base import Candidate, CannotRun, ModelFile, ProjectInfo
from bench.harness.tests.fakes import (
    EMBED_LINES,
    GIB,
    VALID_MANIFEST,
    FakeAdapter,
    FakeReaders,
    busy_machine,
    fake_module,
    ready_machine,
    request_bytes,
)

STARTED = datetime(2026, 11, 13, 18, 0, 0, tzinfo=timezone.utc)
SESSION = "20261113T180000Z"

# The BERT configuration of `budget.rs`'s own test, and the figures that
# test asserts for it with 1 000 bytes of weights.
BERT = {
    "architectures": ["BertModel"], "model_type": "bert", "hidden_size": 384, "num_hidden_layers": 6,
    "num_attention_heads": 12, "intermediate_size": 1536, "vocab_size": 30522, "max_position_embeddings": 512,
}
BERT_COPIES = 6 * (4 * 384 * 384 + 2 * 384 * 1536) * 2
BERT_TABLES = 30522 * 1024 + (32 << 20)
# The largest batch the pipeline packs: BATCH_TOKENS rows (plan step 44),
# which sixteen sequences of 512 tokens fill exactly.
BERT_ACTIVATIONS = 8192 * (8 * 384 + 1536 + 1) * 4
GTE = {**BERT, "model_type": "gte", "hidden_size": 768, "num_hidden_layers": 12, "intermediate_size": 3072,
       "vocab_size": 250048, "max_position_embeddings": 8192}
QWEN3 = {
    "model_type": "qwen3", "hidden_size": 1024, "num_hidden_layers": 28, "num_attention_heads": 16,
    "num_key_value_heads": 8, "head_dim": 128, "intermediate_size": 3072, "vocab_size": 151669,
    "max_position_embeddings": 32768,
}

WEIGHT_BYTES = 1000

# The Ministral 3 configuration of `budget.rs`'s test
# `the_generative_llama_estimate_holds_the_file_its_context_and_the_output_rows`.
MISTRAL = {
    "model_type": "mistral3",
    "text_config": {"hidden_size": 5120, "num_hidden_layers": 40, "num_attention_heads": 32, "num_key_value_heads": 8,
                    "head_dim": 128, "intermediate_size": 16384, "vocab_size": 131072, "max_position_embeddings": 262144},
}
# A small qwen3_5 model: three linear-attention layers and one full one.
QWEN35 = {
    "model_type": "qwen3_5",
    "text_config": {"hidden_size": 64, "num_hidden_layers": 4, "num_attention_heads": 4, "num_key_value_heads": 2,
                    "head_dim": 16, "intermediate_size": 128, "vocab_size": 1000, "max_position_embeddings": 4096,
                    "layer_types": ["linear_attention"] * 3 + ["full_attention"], "linear_conv_kernel_dim": 4,
                    "linear_key_head_dim": 8, "linear_num_key_heads": 2, "linear_num_value_heads": 4,
                    "linear_value_head_dim": 8},
}
# Its activation term by the formula of `budget.rs`, `# The generative MLX
# path`: the key-value cache of its one full layer and one more at 4 096
# positions, the recurrent state of three linear layers, one chunk of 2 048
# working rows over 6 H + 3 I + 2 * 128 columns, two blocks of head scores.
QWEN35_ACTIVATIONS = 2 * (2 * 4096 * 2 * 16 * 2) + 3 * (4 * 8 * 8 * 4 + 3 * 64 * 2) + 2048 * 4 * (6 * 64 + 3 * 128 + 2 * 128) + 2 * 256 * 1000 * 4


def safetensors_bytes(tensors: dict[str, tuple[str, int]]) -> bytes:
    """A safetensors file of `tensors`, each a type and a byte length."""
    header, offset = {}, 0
    for name, (dtype, length) in tensors.items():
        header[name] = {"dtype": dtype, "shape": [length], "data_offsets": [offset, offset + length]}
        offset += length
    text = json.dumps(header).encode("utf-8")
    text += b" " * (-len(text) % 8)
    return len(text).to_bytes(8, "little") + text + b"\0" * offset


# The quantised MLX file of the small model and the published tensors its
# build read: an nvfp4 tensor, an mxfp8 one and a bf16 one.
NVFP4 = "model.language_model.layers.0.mlp.down_proj"
CACHED_TENSORS = {
    f"{NVFP4}.weight": ("U32", 64), f"{NVFP4}.global_scale": ("F32", 4), f"{NVFP4}.scales": ("U8", 16),
    "lm_head.weight": ("U32", 128), "lm_head.scales": ("U8", 32), "model.language_model.norm.weight": ("BF16", 96),
}
SOURCE_TENSORS = {f"{NVFP4}.weight": ("BF16", 512), "lm_head.weight": ("BF16", 1024), "model.language_model.norm.weight": ("BF16", 96)}
# The 14B's affine `mlx-q8_g64` file of the M3 class and its published
# tensors: affine tensors with scales and biases and a kept one, no nvfp4
# tensor, so the build wraps nothing (issue 261126-1634).
AFFINE = "language_model.model.layers.0.mlp.down_proj"
AFFINE_CACHED_TENSORS = {
    f"{AFFINE}.weight": ("U32", 256), f"{AFFINE}.scales": ("BF16", 32), f"{AFFINE}.biases": ("BF16", 32),
    "language_model.model.norm.weight": ("BF16", 96),
}
AFFINE_SOURCE_TENSORS = {f"{AFFINE}.weight": ("BF16", 1024), "language_model.model.norm.weight": ("BF16", 96)}


class MemoryFakeAdapter(FakeAdapter):
    """The fake adapter with the model files of the temporary tree, as
    asirl's adapter records them from the manifest."""

    def __init__(self, *arguments, files=(), **options):
        super().__init__(*arguments, **options)
        self.files = tuple(files)

    def info(self) -> ProjectInfo:
        info = super().info()
        return ProjectInfo(version=info.version, settings=info.settings, model_files=self.files, details=info.details)


class CachingFakeAdapter(MemoryFakeAdapter):
    """The fake adapter of a configuration that runs from a cached file: the
    first load into the cache directory `use_cache_dir` named writes the
    file and reports `built`, every later one `hit`, as the runner reports
    them under `details.cache`."""

    GGUF_BYTES = 4096
    CACHED_NAME = "tiny-embedder-f16-0123456789ab.gguf"

    def __init__(self, *arguments, build_footprint=2 * GIB, **options):
        super().__init__(*arguments, **options)
        self.cache_dir = None
        self.build_footprint = build_footprint
        self.state = None

    def use_cache_dir(self, path):
        self.cache_dir = Path(path)

    def load(self) -> float:
        seconds = super().load()
        file = self.cache_dir / self.CACHED_NAME
        self.state = "hit" if file.is_file() else "built"
        if self.state == "built":
            file.write_bytes(self.cached_bytes())
        return seconds

    def cached_bytes(self) -> bytes:
        return b"g" * self.GGUF_BYTES

    def info(self) -> ProjectInfo:
        info = super().info()
        cache = {"dir": str(self.cache_dir), "state": self.state, "build_seconds": 1.25 if self.state == "built" else None}
        return ProjectInfo(version=info.version, settings=info.settings, model_files=self.files, details={**info.details, "cache": cache})


class GenerativeCachingFakeAdapter(CachingFakeAdapter):
    """The caching fake of the 9B's configuration: the build writes the
    small model's quantised safetensors file."""

    CACHED_NAME = "tiny-embedder-nvfp4mo_mxfp8-0123456789ab.safetensors"

    def cached_bytes(self) -> bytes:
        return safetensors_bytes(CACHED_TENSORS)


class AffineCachingFakeAdapter(CachingFakeAdapter):
    """The caching fake of the 14B's MLX configuration of the M3 class: the
    build writes an affine quantised safetensors file without an nvfp4
    tensor."""

    CACHED_NAME = "tiny-embedder-q8_g64-0123456789ab.safetensors"

    def cached_bytes(self) -> bytes:
        return safetensors_bytes(AFFINE_CACHED_TENSORS)


class EstimateTest(unittest.TestCase):
    def test_the_generative_transcriptions_give_the_figures_of_the_budget_tests(self):
        # `budget.rs`'s test
        # `the_generative_llama_estimate_holds_the_file_its_context_and_the_output_rows`.
        need = memory.llama_generate_estimate(MISTRAL, 14_359_314_944)
        kv = 40 * 2 * 16_384 * 8 * 128 * 2
        output = 2048 * 131_072 * 4
        columns = 4 * 5120 + 32 * 128 + 2 * 8 * 128 + 32 * 128 + 16384
        # The decoder's compute bound: the graph's scores over the
        # vocabulary in place of the embedder's cell term.
        compute = 2048 * (columns + 4 * 5120) * 4 + 2048 * 16_384 * 4 + 2048 * 131_072 * 4 + (160 << 20)
        self.assertEqual(compute, 1_929_379_840)
        self.assertEqual((need["backend"], need["weight_bytes"], need["copy_bytes"]), ("llamacpp", 14_359_314_944, 0))
        self.assertEqual(need["activation_bytes"], kv + compute + output)
        self.assertEqual((need["max_length"], need["sequences"], need["batch_tokens"]), (16_384, 1, 16_384))
        self.assertEqual(need["bytes"], sum(need[key] for key in memory.ESTIMATE_TERMS_LLAMA))
        build = memory.quantise_build_estimate(MISTRAL, threads=16)
        self.assertEqual(build["activation_bytes"], (8 << 20) + (1 << 16) * 4 + (96 << 20))
        self.assertEqual(build["table_bytes"], 2 * 131_072 * 1024 + (32 << 20))
        self.assertEqual(memory.generate_context({**MISTRAL, "text_config": {**MISTRAL["text_config"], "max_position_embeddings": 4000}}), 4000)
        with self.assertRaises(memory.MemoryRunError) as caught:
            memory.llama_generate_estimate(QWEN35, 1)
        self.assertIn("qwen3_5", str(caught.exception))

        need = memory.mlx_generate_estimate(QWEN35, 5000, 128)
        self.assertEqual((need["backend"], need["cache_rule"], need["weight_bytes"]), ("mlx", "1x", 0))
        self.assertEqual((need["copy_bytes"], need["staging_bytes"]), (5000, 128))
        self.assertEqual(need["activation_bytes"], QWEN35_ACTIVATIONS)
        self.assertEqual(need["cache_bytes"], QWEN35_ACTIVATIONS)
        self.assertEqual(need["table_bytes"], 1000 * 1024 + (32 << 20))
        self.assertEqual((need["max_length"], need["sequences"], need["batch_tokens"]), (4096, 1, 2048))
        self.assertEqual(need["bytes"], sum(need[key] for key in memory.ESTIMATE_TERMS_MLX_STAGED))
        with self.assertRaises(memory.MemoryRunError):
            memory.mlx_generate_estimate({**QWEN35, "text_config": {**QWEN35["text_config"], "layer_types": ["full_attention"]}}, 1, 1)

    def test_the_mlx_build_terms_are_read_back_from_the_file_and_the_published_headers(self):
        cached = {name: {"dtype": dtype, "bytes": length} for name, (dtype, length) in CACHED_TENSORS.items()}
        sources = {name: {"dtype": dtype, "bytes": length} for name, (dtype, length) in SOURCE_TENSORS.items()}
        terms = memory.mlx_build_terms(cached, sources, 16384, 1000)
        self.assertEqual((terms["wrapped"], terms["wrapped_tensor"]), (512 + 2 * 16384, f"{NVFP4}.weight"))
        self.assertEqual((terms["nvfp4_output"], terms["mlx_input"], terms["mlx_output"], terms["converted"]), (84, 1024, 160, 96))
        build = memory.mlx_build_estimate(terms)
        self.assertEqual(build["weight_bytes"], 512 + 2 * 16384)
        self.assertEqual(build["copy_bytes"], max(2 * 84, 1024 + 160))
        self.assertEqual((build["staging_bytes"], build["runtime_bytes"]), (96, memory.MLX_RUNTIME_BYTES))
        self.assertEqual(build["bytes"], sum(build[key] for key in memory.BUILD_ESTIMATE_TERMS_MLX))
        del sources["lm_head.weight"]
        with self.assertRaises(memory.MemoryRunError) as caught:
            memory.mlx_build_terms(cached, sources, 16384, 1000)
        self.assertIn("lm_head.weight", str(caught.exception))

    def test_the_llama_transcription_gives_the_figures_of_the_budget_tests(self):
        # `budget.rs`'s test
        # `the_llama_estimate_holds_the_file_the_cache_and_the_compute_buffers_pinned_to_the_harness`.
        need = memory.llama_estimate(QWEN3, 1000, 2048)
        self.assertEqual((need["backend"], need["weight_bytes"], need["copy_bytes"]), ("llamacpp", 1000, 0))
        self.assertEqual(need["table_bytes"], 151669 * 1024 + (32 << 20))
        self.assertEqual(need["activation_bytes"], 3_758_096_384 + 2_994_733_056)
        self.assertEqual(need["runtime_bytes"], 536_870_912)
        self.assertEqual(need["bytes"], sum(need[key] for key in memory.ESTIMATE_TERMS_LLAMA))
        self.assertEqual((need["max_length"], need["sequences"], need["batch_tokens"]), (32768, 16, 32768))
        self.assertEqual(memory.llama_estimate(QWEN3, 1000, None)["activation_bytes"], 3_758_096_384 + 9_160_359_936)
        self.assertEqual(memory.llama_estimate(QWEN3, 1000, 1 << 20)["activation_bytes"], 3_758_096_384 + 9_160_359_936)
        build = memory.build_estimate(QWEN3)
        self.assertEqual(build["table_bytes"], 2 * 151669 * 1024 + (32 << 20))
        self.assertEqual(build["activation_bytes"], (8 << 20) + (1 << 16) * 4)
        self.assertEqual(build["bytes"], build["table_bytes"] + build["activation_bytes"])
        settings = {"backend": "llamacpp"}
        self.assertEqual(memory.configuration_estimate(QWEN3, 1000, settings), memory.llama_estimate(QWEN3, 1000))
        for function in (lambda: memory.llama_estimate(BERT, 1000), lambda: memory.build_estimate(BERT)):
            with self.assertRaises(memory.MemoryRunError) as caught:
                function()
            self.assertIn("bert", str(caught.exception))

    def test_the_transcription_gives_the_figures_of_the_budget_tests(self):
        need = memory.estimate(BERT, WEIGHT_BYTES)
        self.assertEqual(need["weight_bytes"], WEIGHT_BYTES)
        self.assertEqual(need["copy_bytes"], BERT_COPIES)
        self.assertEqual(need["table_bytes"], BERT_TABLES)
        self.assertEqual(need["activation_bytes"], BERT_ACTIVATIONS)
        self.assertEqual(need["bytes"], WEIGHT_BYTES + BERT_COPIES + BERT_TABLES + BERT_ACTIVATIONS)
        self.assertEqual((need["max_length"], need["sequences"], need["batch_tokens"]), (512, 16, 8192))

        need = memory.estimate(GTE, 0)
        self.assertEqual(need["copy_bytes"], 12 * (4 * 768 * 768 + 3 * 768 * 3072) * 2)
        self.assertEqual(need["activation_bytes"], 8192 * (8 * 768 + 2 * 3072 + 1) * 4)

        # Qwen3: a sequence of 32 768 tokens stands alone above the bound;
        # the split attention's partials are the larger of that sequence's
        # and of sixteen sequences of 8 192 tokens, which meet at this bound.
        need = memory.estimate(QWEN3, 0)
        self.assertEqual(need["copy_bytes"], 28 * (1024 * 4096 + 1024 * 2048 + 3 * 1024 * 3072) * 2)
        rows = 32768 * (4 * 1024 + 2 * 2048 + 2 * 1024 + 3072 + 1) * 4
        alone = (32768 // 32) * (32768 // 4096) * 32 * (128 + 2) * 4
        self.assertEqual(alone, 16 * (8192 // 32) * (8192 // 4096) * 32 * (128 + 2) * 4)
        self.assertEqual(need["activation_bytes"], rows + alone)
        self.assertEqual(need["batch_tokens"], 32768)
        short = memory.estimate({**QWEN3, "max_position_embeddings": 4096}, 0)
        self.assertEqual(short["activation_bytes"], 8192 * (4 * 1024 + 2 * 2048 + 2 * 1024 + 3072 + 1) * 4)
        middle = memory.estimate({**QWEN3, "max_position_embeddings": 6000}, 0)
        middle_scratch = 16 * -(-6000 // 32) * -(-6000 // 4096) * 32 * (128 + 2) * 4
        self.assertEqual(middle["activation_bytes"], 8192 * (4 * 1024 + 2 * 2048 + 2 * 1024 + 3072 + 1) * 4 + middle_scratch)

    def test_the_reference_models_figures_as_the_runtime_printed_them(self):
        # `runtime/tests/weights_models.rs` on 2026-11-13: all-MiniLM-L6-v2 and
        # Qwen3-Embedding-0.6B, bytes of the files and the total; the second
        # figure is the step-44 estimate under the token bound (3.86 GiB,
        # against 30.14 GiB for the unbounded batch of step 43).
        minilm = {**BERT, "vocab_size": 30522}
        self.assertEqual(memory.estimate(minilm, 90868376)["bytes"], 327938712)
        self.assertEqual(memory.estimate(QWEN3, 1191586416)["bytes"], 4142530160)

    def test_the_mlx_transcription_gives_the_figures_of_the_budget_tests(self):
        # multilingual-e5-base, the figures `budget.rs`'s test
        # `the_mlx_estimate_counts_every_parameter_and_its_own_terms_pinned_to_the_harness_for_e5` asserts.
        e5 = {"model_type": "xlm-roberta", "hidden_size": 768, "num_hidden_layers": 12, "intermediate_size": 3072,
              "vocab_size": 250002, "max_position_embeddings": 514, "type_vocab_size": 1}
        need = memory.mlx_estimate(e5, 2, 64 * GIB)
        self.assertEqual((need["backend"], need["cache_rule"]), ("mlx", "2x"))
        self.assertEqual(need["weight_bytes"], 0)
        self.assertEqual(need["copy_bytes"], 554_906_112)
        # The host staging of the copies, as many bytes again (issue
        # 261122-1600).
        self.assertEqual(need["staging_bytes"], 554_906_112)
        self.assertEqual(need["table_bytes"], 250_002 * 1024 + (32 << 20))
        self.assertEqual(need["activation_bytes"], 151_027_712)
        self.assertEqual(need["runtime_bytes"], memory.MLX_RUNTIME_BYTES)
        self.assertEqual(need["cache_bytes"], 2 * 151_027_712)
        self.assertEqual(need["bytes"], sum(need[key] for key in memory.ESTIMATE_TERMS_MLX_STAGED))
        self.assertEqual((need["max_length"], need["sequences"], need["batch_tokens"]), (514, 16, 8192))
        # The label heads on top, the figures of `budget.rs`'s test
        # `the_mlx_copies_count_the_label_head_on_top_of_the_encoder`.
        tokens = {**e5, "architectures": ["XLMRobertaForTokenClassification"], "id2label": {str(i): f"L{i}" for i in range(13)}}
        self.assertEqual(memory.mlx_estimate(tokens, 2, 64 * GIB)["copy_bytes"], 554_906_112 + 13 * (768 + 1) * 2)
        pairs = {**e5, "architectures": ["XLMRobertaForSequenceClassification"], "id2label": {"0": "a", "1": "b"}}
        self.assertEqual(memory.mlx_estimate(pairs, 2, 64 * GIB)["copy_bytes"], 554_906_112 + (768 * 768 + 768 + 2 * 769) * 2)
        self.assertEqual(memory.mlx_estimate(pairs, 2, 64 * GIB)["staging_bytes"], 554_906_112 + (768 * 768 + 768 + 2 * 769) * 2)
        self.assertEqual(memory.mlx_estimate(e5, 0, 64 * GIB)["cache_bytes"], 0)
        # No cache limit of its own: the cache takes what the memory limit leaves.
        unlimited = memory.mlx_estimate(e5, None, 12 * GIB)
        self.assertEqual((unlimited["cache_rule"], unlimited["bytes"]), ("none", 12 * GIB))
        # The two measured figures of `budget.rs`, which its test
        # `the_cache_rule_parses_a_multiple_or_the_word_none` pins as well.
        self.assertEqual((memory.MLX_CACHE_RULE, memory.MLX_RUNTIME_BYTES), (1, 1_610_612_736))
        with self.assertRaises(memory.MemoryRunError) as caught:
            memory.mlx_estimate(GTE, 1, 64 * GIB)
        self.assertIn("gte", str(caught.exception))

    def test_the_configuration_names_its_estimate_by_its_backend(self):
        own = memory.configuration_estimate(BERT, WEIGHT_BYTES, {"configuration": "default"})
        self.assertEqual(own, memory.estimate(BERT, WEIGHT_BYTES))
        # The experiment's MLX records carry no backend in their estimate.
        self.assertNotIn("backend", own)
        settings = {"backend": "mlx", "cache_multiple": 4, "memory_limit_bytes": 64 * GIB}
        self.assertEqual(memory.configuration_estimate(BERT, WEIGHT_BYTES, settings), memory.mlx_estimate(BERT, 4, 64 * GIB))
        settings = {"backend": "mlx", "cache_multiple": None, "memory_limit_bytes": 64 * GIB}
        self.assertEqual(memory.configuration_estimate(BERT, WEIGHT_BYTES, settings)["bytes"], 64 * GIB)
        for broken in ({"backend": "mlx", "cache_multiple": "2x", "memory_limit_bytes": GIB}, {"backend": "mlx", "cache_multiple": 2}):
            with self.assertRaises(memory.MemoryRunError):
                memory.configuration_estimate(BERT, WEIGHT_BYTES, broken)

    def test_a_family_without_a_transcription_is_refused_by_name(self):
        with self.assertRaises(memory.MemoryRunError) as caught:
            memory.estimate({**BERT, "model_type": "mistral3"}, 0)
        self.assertIn("mistral3", str(caught.exception))
        with self.assertRaises(memory.MemoryRunError):
            memory.estimate({**BERT, "hidden_size": "wide"}, 0)


class WeightFilesTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.dir = Path(temporary.name)

    def test_the_single_file_comes_first_then_the_index_then_the_archive(self):
        with self.assertRaises(memory.MemoryRunError):
            memory.weight_files(self.dir)
        (self.dir / "pytorch_model.bin").write_bytes(b"t")
        self.assertEqual(memory.weight_files(self.dir), [self.dir / "pytorch_model.bin"])
        (self.dir / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"a": "shard-2.safetensors", "b": "shard-1.safetensors", "c": "shard-2.safetensors"}}),
            encoding="utf-8",
        )
        self.assertEqual(
            memory.weight_files(self.dir), [self.dir / "shard-1.safetensors", self.dir / "shard-2.safetensors"]
        )
        (self.dir / "model.safetensors").write_bytes(b"s")
        self.assertEqual(memory.weight_files(self.dir), [self.dir / "model.safetensors"])

    def test_the_file_term_sums_the_sizes_of_files_the_adapter_recorded(self):
        weights = self.dir / "model.safetensors"
        weights.write_bytes(b"x" * WEIGHT_BYTES)
        files = memory.mapped_weight_files(self.dir, [{"path": str(weights)}, {"path": str(self.dir / "config.json")}])
        self.assertEqual(files, [{"path": str(weights), "bytes": WEIGHT_BYTES}])
        term = memory.file_term(files, wraps_weight_files=True)
        self.assertEqual((term["rule"], term["bytes"], term["files"]), (memory.FILE_TERM_RULE, WEIGHT_BYTES, files))
        self.assertFalse(memory.copies_weights(term))
        with self.assertRaises(memory.MemoryRunError):
            memory.mapped_weight_files(self.dir, [{"path": str(self.dir / "config.json")}])

    def test_a_configuration_that_copies_its_weights_has_the_zero_term(self):
        files = [{"path": str(self.dir / "model.safetensors"), "bytes": WEIGHT_BYTES}]
        term = memory.file_term(files, wraps_weight_files=False)
        self.assertEqual((term["rule"], term["bytes"], term["files"]), (memory.FILE_TERM_RULE_COPIED, 0, []))
        self.assertTrue(memory.copies_weights(term))


class CommandTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root / "models.toml").write_text(VALID_MANIFEST, encoding="utf-8")
        (self.root / "requests" / "tiny-embedder").mkdir(parents=True)
        self.request_path = self.root / "requests" / "tiny-embedder" / "requests.jsonl"
        self.request_path.write_bytes(request_bytes(EMBED_LINES))
        self.model_dir = self.root / "models" / "tiny-embedder"
        self.model_dir.mkdir(parents=True)
        self.weights = self.model_dir / "model.safetensors"
        self.weights.write_bytes(b"w" * WEIGHT_BYTES)
        (self.model_dir / "config.json").write_text(json.dumps(BERT), encoding="utf-8")
        self.frozen = self.root / "FROZEN.sha256"
        request_set = memory.protocol.read_request_set(self.root / "requests", {"dir": "tiny-embedder", "kind": "embed"})[0]
        self.frozen.write_text(f"{request_set.sha256}  tiny-embedder/requests.jsonl\n", encoding="utf-8")
        self.out = self.root / "results"
        self.log = []
        self.readers = FakeReaders()
        self.output = ""
        self.errors = ""

    def module(self, memory_bytes=GIB, refuse=None, candidates=None, wraps=lambda configuration: True, settings=None, caching=False, caching_class=None):
        """The fake asirl module: without `candidates` the single
        configuration `default`; with them, one adapter per name, each
        reporting `settings`. `wraps` answers `wraps_weight_files`; with
        `caching` every configuration runs from a cached file
        (`builds_cached_file`), through `CachingFakeAdapter`."""

        def create(context):
            if refuse is not None:
                raise refuse
            if candidates is None:
                self.assertIsNone(context.configuration)
            else:
                self.assertIn(context.configuration, candidates)
            adapter = ((caching_class or CachingFakeAdapter) if caching else MemoryFakeAdapter)(
                "asirl",
                self.log,
                memory_bytes=memory_bytes,
                configuration=context.configuration or "default",
                settings=settings,
                files=(ModelFile(path=str(self.weights), sha256="ab" * 32), ModelFile(path=str(self.model_dir / "config.json"), sha256="cd" * 32)),
            )
            self.readers.adapters.append(adapter)
            return adapter

        names = None if candidates is None else (lambda context: [Candidate(name) for name in candidates])
        module = fake_module(create, candidates=names, wraps_weight_files=wraps)
        if caching:
            module.builds_cached_file = lambda configuration: True
        return module

    def run_cli(self, module, *arguments, machine_check=ready_machine):
        output, errors = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            code = memory.main(
                [
                    "--manifest", str(self.root / "models.toml"),
                    "--requests", str(self.root / "requests"),
                    "--models", str(self.root / "models"),
                    "--out", str(self.out),
                    *arguments,
                ],
                find_module=lambda project, part: module,
                readers=self.readers,
                machine_check=machine_check,
                now=lambda: STARTED,
            )
        self.output, self.errors = output.getvalue(), errors.getvalue()
        return code

    def check_cli(self, *arguments):
        output, errors = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            code = memory.main(["--check", *arguments, "--frozen", str(self.frozen)])
        self.output, self.errors = output.getvalue(), errors.getvalue()
        return code

    def test_a_run_writes_the_record_with_the_ruled_reading_and_the_verdicts(self):
        self.assertEqual(self.run_cli(self.module(), "--model", "tiny-embedder"), 0, self.errors)
        path = self.out / "tiny-embedder" / f"{SESSION}-asirl-default.json"
        self.assertTrue(path.is_file())
        self.assertIn(str(path), self.output)
        record = memory.read(path)
        self.assertEqual(record["model"], "tiny-embedder")
        self.assertEqual((record["project"], record["configuration"]), ("asirl", "default"))
        self.assertEqual(record["session"]["id"], SESSION)
        self.assertEqual(record["request_set"]["path"], str(self.request_path))
        self.assertEqual(record["machine"]["checked"], True)
        self.assertEqual((record["machine"]["id"], record["machine"]["chip_class"]), ("apple-m2-max-64gb", "m2"))
        # A record without the id is read by the legacy rule; one naming
        # another chip without it fails.
        legacy = copy.deepcopy(record)
        del legacy["machine"]["id"]
        self.assertEqual(memory.problems(legacy), [])
        legacy["machine"]["chip"] = "Apple M3 Max"
        self.assertTrue(any("Apple M3 Max" in problem for problem in memory.problems(legacy)))
        # Load, warm-up, the timed pass, unload; nothing else is asked of the adapter.
        self.assertEqual([event for _, event, _ in self.log], ["load", "run", "run", "unload"])
        self.assertEqual(record["readings"]["peak_footprint_bytes"], GIB)
        self.assertEqual(record["readings"]["peak_resident_bytes"], GIB + 4096)
        self.assertEqual(record["readings"]["peak_resident_source"], records.RESIDENT_FROM_WAIT4)
        self.assertEqual(record["file_term"]["bytes"], WEIGHT_BYTES)
        self.assertEqual(record["file_term"]["files"], [{"path": str(self.weights), "bytes": WEIGHT_BYTES}])
        self.assertEqual(record["reading"]["bytes"], GIB + WEIGHT_BYTES)
        self.assertEqual(
            record["budgets"],
            [
                {"tier": "16 GB", "budget_bytes": 12 * GIB, "verdict": "within"},
                {"tier": "8 GB", "budget_bytes": 5 * GIB, "verdict": "within"},
            ],
        )
        estimate = record["estimate"]
        self.assertEqual(estimate["weight_bytes"], WEIGHT_BYTES)
        self.assertEqual(estimate["bytes"], WEIGHT_BYTES + BERT_COPIES + BERT_TABLES + BERT_ACTIVATIONS)
        self.assertEqual(estimate["difference_bytes"], estimate["bytes"] - record["reading"]["bytes"])
        self.assertFalse(estimate["above_reading"])
        self.assertEqual(self.check_cli(str(self.out)), 0, self.errors)
        self.assertIn("estimate BELOW the reading", self.output)

    def test_named_configurations_replace_the_candidates_for_a_measurement(self):
        # Issue 261117-2122: the cache-limit configurations are no candidate
        # of the adapter, and a measurement reaches them by naming them.
        module = self.module(
            candidates=["mlx-f16", "mlx-f16-nocache"],
            wraps=lambda configuration: False,
            settings={"cache_limit_bytes": 11011252152},
        )
        module.candidates = lambda context: [Candidate("mlx-f16")]
        self.assertEqual(self.run_cli(module, "--model", "tiny-embedder"), 0, self.errors)
        self.assertEqual(sorted(path.name for path in (self.out / "tiny-embedder").glob("*.json")), [f"{SESSION}-asirl-mlx-f16.json"])
        for path in (self.out / "tiny-embedder").glob("*.json"):
            path.unlink()
        self.assertEqual(self.run_cli(module, "--model", "tiny-embedder", "--configurations", "mlx-f16-nocache"), 0, self.errors)
        self.assertEqual(
            sorted(path.name for path in (self.out / "tiny-embedder").glob("*.json")), [f"{SESSION}-asirl-mlx-f16-nocache.json"]
        )

    def test_a_copying_configuration_has_the_zero_file_term_and_the_footprint_as_its_reading(self):
        # The MLX configurations of the experiment beside `default`, whose
        # settings name no backend and whose estimate is the own path's: one
        # record each under one session, the file term zero for the two that
        # copy their weights and the files' bytes for the one that wraps them,
        # the estimate's weight term the files' bytes in every record.
        module = self.module(
            candidates=["default", "mlx-f16", "mlx-f16-cache"],
            wraps=lambda configuration: configuration == "default",
            settings={"cache_limit_bytes": 11011252152},
        )
        self.assertEqual(self.run_cli(module, "--model", "tiny-embedder"), 0, self.errors)
        names = sorted(path.name for path in (self.out / "tiny-embedder").glob("*.json"))
        self.assertEqual(
            names, [f"{SESSION}-asirl-default.json", f"{SESSION}-asirl-mlx-f16-cache.json", f"{SESSION}-asirl-mlx-f16.json"]
        )
        # Three adapters, each loaded, run twice and unloaded, one after the other.
        self.assertEqual([event for _, event, _ in self.log], ["load", "run", "run", "unload"] * 3)
        default = memory.read(self.out / "tiny-embedder" / f"{SESSION}-asirl-default.json")
        self.assertEqual(default["file_term"]["bytes"], WEIGHT_BYTES)
        self.assertEqual(default["reading"], {"rule": memory.READING_RULE, "bytes": GIB + WEIGHT_BYTES})
        for name in ("mlx-f16", "mlx-f16-cache"):
            record = memory.read(self.out / "tiny-embedder" / f"{SESSION}-asirl-{name}.json")
            self.assertEqual(record["configuration"], name)
            self.assertEqual(record["file_term"], {"rule": memory.FILE_TERM_RULE_COPIED, "files": [], "bytes": 0})
            self.assertEqual(record["reading"], {"rule": memory.READING_RULE_COPIED, "bytes": GIB})
            self.assertEqual(record["estimate"]["weight_bytes"], WEIGHT_BYTES)
            self.assertEqual(record["estimate"]["bytes"], default["estimate"]["bytes"])
            self.assertEqual(record["estimate"]["difference_bytes"], record["estimate"]["bytes"] - GIB)
            self.assertEqual(record["settings"]["cache_limit_bytes"], 11011252152)
        self.assertEqual(self.check_cli(str(self.out)), 0, self.errors)
        self.assertEqual(self.output.count("ok      "), 3)

        # The check holds a copying record to its own rules.
        record = memory.read(self.out / "tiny-embedder" / f"{SESSION}-asirl-mlx-f16.json")

        def broken(**changes):
            copy = json.loads(json.dumps(record))
            for key, value in changes.items():
                section, field = key.split("__")
                copy[section][field] = value
            return copy

        self.assertIn("file_term.bytes is not 0", memory.problems(broken(file_term__bytes=WEIGHT_BYTES, reading__bytes=GIB + WEIGHT_BYTES)))
        self.assertIn(
            "file_term.files is not empty under the rule of a configuration that copies its weights",
            memory.problems(broken(file_term__files=[{"path": "x", "bytes": 1}])),
        )
        self.assertIn(
            "reading.rule does not follow from file_term.rule: the footprint alone goes with the zero file term",
            memory.problems(broken(reading__rule=memory.READING_RULE)),
        )
        self.assertIn("settings.cache_limit_bytes is not an integer of at least 0", memory.problems(broken(settings__cache_limit_bytes="budget")))
        self.assertEqual(memory.problems(broken(settings__cache_limit_bytes=None)), [])
        # A wrapping record with the copying reading rule is refused too.
        wrapping = memory.read(self.out / "tiny-embedder" / f"{SESSION}-asirl-default.json")
        wrapping["reading"]["rule"] = memory.READING_RULE_COPIED
        self.assertIn("reading.rule does not follow from file_term.rule", "; ".join(memory.problems(wrapping)))

    def test_an_mlx_configuration_carries_the_mlx_estimate_with_its_seven_terms(self):
        # The candidates of layer plan step 8: the runtime's limits in the
        # settings, the estimate the MLX path's, the weight term zero.
        settings = {
            "backend": "mlx", "cache_rule": "2x", "cache_multiple": 2,
            "cache_limit_bytes": 2 * memory.mlx_activation_bytes(BERT), "memory_limit_bytes": 64 * GIB,
        }
        module = self.module(candidates=["mlx-f16-cache2x"], wraps=lambda configuration: False, settings=settings)
        self.assertEqual(self.run_cli(module, "--model", "tiny-embedder"), 0, self.errors)
        record = memory.read(self.out / "tiny-embedder" / f"{SESSION}-asirl-mlx-f16-cache2x.json")
        estimate = record["estimate"]
        terms = memory.ESTIMATE_TERMS_MLX_STAGED + ("bytes",)
        self.assertEqual({key: estimate[key] for key in terms},
                         {key: value for key, value in memory.mlx_estimate(BERT, 2, 64 * GIB).items() if key in terms})
        self.assertEqual(estimate["staging_bytes"], estimate["copy_bytes"])
        self.assertEqual((estimate["backend"], estimate["cache_rule"], estimate["weight_bytes"]), ("mlx", "2x", 0))
        self.assertEqual(estimate["difference_bytes"], estimate["bytes"] - GIB)
        self.assertEqual(self.check_cli(str(self.out)), 0, self.errors)

        def broken(**changes):
            copy = json.loads(json.dumps(record))
            for key, value in changes.items():
                section, field = key.split("__")
                copy[section][field] = value
            return copy

        self.assertIn("estimate.weight_bytes is not 0", memory.problems(broken(estimate__weight_bytes=7, estimate__bytes=estimate["bytes"] + 7, estimate__difference_bytes=estimate["difference_bytes"] + 7)))
        self.assertIn("estimate.bytes is not the sum of its seven terms", memory.problems(broken(estimate__bytes=7)))
        # A record written before the staging term carries six, and is read
        # as written.
        earlier = json.loads(json.dumps(record))
        staging = earlier["estimate"].pop("staging_bytes")
        earlier["estimate"]["bytes"] -= staging
        earlier["estimate"]["difference_bytes"] -= staging
        earlier["estimate"]["above_reading"] = earlier["estimate"]["difference_bytes"] >= 0
        self.assertEqual(memory.problems(earlier), [])
        earlier["estimate"]["bytes"] = 7
        self.assertIn("estimate.bytes is not the sum of its six terms", memory.problems(earlier))
        self.assertIn("estimate.backend is 'own'; only 'mlx' and 'llamacpp' are written", memory.problems(broken(estimate__backend="own")))
        self.assertIn("estimate.cache_rule is not a non-empty string", memory.problems(broken(estimate__cache_rule="")))
        wrapping = broken(file_term__rule=memory.FILE_TERM_RULE)
        self.assertTrue(any("estimate.backend names the MLX path" in problem for problem in memory.problems(wrapping)))

    def test_a_cached_configuration_records_the_build_reading_beside_the_load_that_hits(self):
        # The llama.cpp configuration of layer plan step 11: a load into an
        # empty cache directory under the run's own temporary directory
        # builds, the ordinary run's load hits, the file term is the cached
        # file and the estimate the llama.cpp path's.
        (self.model_dir / "config.json").write_text(json.dumps(QWEN3), encoding="utf-8")
        module = self.module(candidates=["llamacpp-f16"], settings={"backend": "llamacpp"}, caching=True)
        self.assertEqual(self.run_cli(module, "--model", "tiny-embedder"), 0, self.errors)
        record = memory.read(self.out / "tiny-embedder" / f"{SESSION}-asirl-llamacpp-f16.json")
        # The build's load and unload, then the ordinary run.
        self.assertEqual([event for _, event, _ in self.log], ["load", "unload", "load", "run", "run", "unload"])
        adapter = self.readers.adapters[0]
        self.assertFalse(adapter.cache_dir.exists(), "the run's temporary cache directory is removed")
        self.assertNotIn(str(self.root), str(adapter.cache_dir))
        gguf = CachingFakeAdapter.GGUF_BYTES
        self.assertEqual(record["file_term"]["rule"], memory.FILE_TERM_RULE_CACHED)
        self.assertEqual(record["file_term"]["bytes"], gguf)
        self.assertEqual(record["reading"], {"rule": memory.READING_RULE, "bytes": GIB + gguf})
        self.assertEqual(record["estimate"]["backend"], "llamacpp")
        self.assertEqual(record["estimate"]["bytes"], memory.llama_estimate(QWEN3, gguf)["bytes"])
        build = record["build"]
        self.assertEqual((build["cache_state"], build["build_seconds"]), ("built", 1.25))
        self.assertEqual(build["readings"], {"peak_footprint_bytes": GIB})
        self.assertEqual(build["file_term"], {"rule": memory.BUILD_FILE_TERM_RULE, "files": [], "bytes": 0})
        self.assertEqual(build["reading"], {"rule": memory.BUILD_READING_RULE, "bytes": GIB})
        self.assertEqual(build["hit_load_footprint_bytes"], GIB)
        # The estimate of what the build reading measures, the load that
        # built: the load's estimate beside the build term (issue
        # 261122-1600).
        load = memory.llama_estimate(QWEN3, gguf)["bytes"]
        term = memory.build_estimate(QWEN3)
        self.assertEqual(build["estimate"]["load_bytes"], load)
        self.assertEqual(build["estimate"]["load_bytes"], record["estimate"]["bytes"])
        self.assertEqual((build["estimate"]["table_bytes"], build["estimate"]["activation_bytes"]), (term["table_bytes"], term["activation_bytes"]))
        self.assertEqual(build["estimate"]["bytes"], load + term["bytes"])
        self.assertEqual(build["estimate"]["difference_bytes"], load + term["bytes"] - GIB)
        self.assertTrue(build["estimate"]["above_reading"])
        self.assertEqual([entry["verdict"] for entry in build["budgets"]], ["within", "within"])
        self.assertEqual(self.check_cli(str(self.out)), 0, self.errors)

        def broken(**changes):
            copy = json.loads(json.dumps(record))
            for key, value in changes.items():
                section, field = key.split("__")
                copy["build"][section][field] = value
            return copy

        self.assertIn("build.reading.bytes is not the build's peak footprint plus its file term", memory.problems(broken(reading__bytes=GIB + 1)))
        self.assertIn("build.file_term.bytes is not 0", memory.problems(broken(file_term__bytes=7)))
        self.assertIn("build.estimate.bytes is not the sum of its three terms", memory.problems(broken(estimate__bytes=7)))
        self.assertIn("build.estimate.difference_bytes is not the estimate minus the build reading", memory.problems(broken(estimate__difference_bytes=7)))
        self.assertIn("build.estimate.above_reading does not follow from difference_bytes", memory.problems(broken(estimate__above_reading=False)))
        # A record written before carries the build term alone, and is read
        # as written.
        earlier = json.loads(json.dumps(record))
        earlier["build"]["estimate"] = memory.build_estimate(QWEN3)
        self.assertEqual(memory.problems(earlier), [])
        earlier["build"]["estimate"]["bytes"] = 7
        self.assertIn("build.estimate.bytes is not the sum of its two terms", memory.problems(earlier))
        state = json.loads(json.dumps(record))
        state["build"]["cache_state"] = "hit"
        self.assertIn("build.cache_state is not 'built'", "; ".join(memory.problems(state)))
        wrapping = json.loads(json.dumps(record))
        wrapping["file_term"]["rule"] = memory.FILE_TERM_RULE
        self.assertIn("estimate.backend names the llama.cpp path, and the file term is not the cached file's", memory.problems(wrapping))

    def test_a_generative_mlx_configuration_reads_the_footprint_and_its_build_the_wrapped_range(self):
        # The 9B's configuration (plan step 55): the build into the run's
        # empty directory writes the quantised safetensors file; the ordinary
        # run copies it, so its reading is the footprint alone; the build's
        # file term is the largest nvfp4 range it wrapped.
        (self.model_dir / "config.json").write_text(json.dumps(QWEN35), encoding="utf-8")
        self.weights.write_bytes(safetensors_bytes(SOURCE_TENSORS))
        settings = {"backend": "mlx", "memory_limit_bytes": 64 * GIB, "cache_limit_bytes": QWEN35_ACTIVATIONS}
        module = self.module(
            candidates=["mlx-nvfp4mo_mxfp8"], wraps=lambda configuration: False, settings=settings, caching=True,
            caching_class=GenerativeCachingFakeAdapter,
        )
        self.assertEqual(self.run_cli(module, "--model", "tiny-embedder"), 0, self.errors)
        record = memory.read(self.out / "tiny-embedder" / f"{SESSION}-asirl-mlx-nvfp4mo_mxfp8.json")
        self.assertEqual([event for _, event, _ in self.log], ["load", "unload", "load", "run", "run", "unload"])
        self.assertEqual((record["file_term"]["rule"], record["file_term"]["bytes"]), (memory.FILE_TERM_RULE_COPIED, 0))
        self.assertEqual(record["reading"], {"rule": memory.READING_RULE_COPIED, "bytes": GIB})
        file_bytes = len(safetensors_bytes(CACHED_TENSORS))
        self.assertEqual(record["estimate"]["bytes"], memory.mlx_generate_estimate(QWEN35, file_bytes, 128)["bytes"])
        self.assertEqual(record["estimate"]["source"], memory.ESTIMATE_SOURCE_MLX_GENERATE)
        build = record["build"]
        wrapped = 512 + 2 * memory.page_bytes()
        self.assertEqual(build["file_term"], {"rule": memory.BUILD_FILE_TERM_RULE_WRAPPED, "tensor": f"{NVFP4}.weight", "files": [], "bytes": wrapped})
        self.assertEqual(build["reading"], {"rule": memory.BUILD_READING_RULE, "bytes": GIB + wrapped})
        self.assertEqual(build["estimate"]["load_bytes"], record["estimate"]["bytes"])
        self.assertEqual(build["estimate"]["weight_bytes"], wrapped)
        self.assertEqual(build["estimate"]["source"], memory.BUILDING_LOAD_ESTIMATE_SOURCE_GENERATE)
        self.assertEqual(self.check_cli(str(self.out)), 0, self.errors)
        changed = json.loads(json.dumps(record))
        changed["build"]["estimate"]["weight_bytes"] += 1
        self.assertIn("build.estimate.weight_bytes is not the build's file term", memory.problems(changed))
        changed = json.loads(json.dumps(record))
        changed["build"]["file_term"]["rule"] = "a rule of its own"
        self.assertIn("build.file_term.rule is none of the build's rules", memory.problems(changed))

    def test_a_generative_mlx_build_without_an_nvfp4_tensor_has_the_zero_build_file_term(self):
        # Issue 261126-1634: on the M3 class the 14B routes to `mlx-q8_g64`,
        # whose build wraps nothing; the run into the empty cache directory
        # writes a valid record with the zero build file term and the build
        # estimate's weight term zero, as `Need::estimate_mlx_build` gives.
        (self.model_dir / "config.json").write_text(json.dumps(MISTRAL), encoding="utf-8")
        self.weights.write_bytes(safetensors_bytes(AFFINE_SOURCE_TENSORS))
        file_bytes = len(safetensors_bytes(AFFINE_CACHED_TENSORS))
        load = memory.mlx_generate_estimate(MISTRAL, file_bytes, 256)
        settings = {"backend": "mlx", "memory_limit_bytes": 128 * GIB, "cache_limit_bytes": load["cache_bytes"]}
        module = self.module(
            candidates=["mlx-q8_g64"], wraps=lambda configuration: False, settings=settings, caching=True,
            caching_class=AffineCachingFakeAdapter,
        )
        self.assertEqual(self.run_cli(module, "--model", "tiny-embedder"), 0, self.errors)
        record = memory.read(self.out / "tiny-embedder" / f"{SESSION}-asirl-mlx-q8_g64.json")
        self.assertEqual((record["file_term"]["rule"], record["file_term"]["bytes"]), (memory.FILE_TERM_RULE_COPIED, 0))
        self.assertEqual(record["estimate"]["bytes"], load["bytes"])
        build = record["build"]
        self.assertEqual(build["file_term"], {"rule": memory.BUILD_FILE_TERM_RULE_UNWRAPPED, "files": [], "bytes": 0})
        self.assertEqual(build["reading"], {"rule": memory.BUILD_READING_RULE, "bytes": GIB})
        self.assertEqual(build["estimate"]["weight_bytes"], 0)
        self.assertEqual(build["estimate"]["copy_bytes"], 1024 + 256 + 32 + 32)
        self.assertEqual(build["estimate"]["staging_bytes"], 96)
        self.assertEqual(build["estimate"]["load_bytes"], load["bytes"])
        self.assertEqual(self.check_cli(str(self.out)), 0, self.errors)
        # The zero rule takes no wrapped range and no other build's estimate.
        changed = json.loads(json.dumps(record))
        changed["build"]["file_term"]["bytes"] = 7
        self.assertIn("build.file_term.bytes is not 0", memory.problems(changed))
        changed = json.loads(json.dumps(record))
        changed["build"]["estimate"]["weight_bytes"] = -1
        self.assertIn("build.estimate.weight_bytes is not an integer of at least 0", memory.problems(changed))
        changed = json.loads(json.dumps(record))
        changed["build"]["file_term"]["rule"] = memory.BUILD_FILE_TERM_RULE_QUANTISED
        self.assertIn("build.file_term.rule is not a rule of the MLX build", memory.problems(changed))

    def test_a_refused_record_leaves_no_file_behind(self):
        # The record is checked before its file is opened (`write`): a run
        # that refuses its own record writes nothing.
        (self.model_dir / "config.json").write_text(json.dumps(QWEN35), encoding="utf-8")
        self.weights.write_bytes(safetensors_bytes(SOURCE_TENSORS))
        settings = {"backend": "mlx", "memory_limit_bytes": 64 * GIB, "cache_limit_bytes": QWEN35_ACTIVATIONS}
        module = self.module(
            candidates=["mlx-nvfp4mo_mxfp8"], wraps=lambda configuration: False, settings=settings, caching=True,
            caching_class=GenerativeCachingFakeAdapter,
        )
        with mock.patch.object(memory, "build_problems", return_value=["build.refused for the test"]):
            self.assertEqual(self.run_cli(module, "--model", "tiny-embedder"), 1)
        self.assertIn("build.refused for the test", self.errors)
        self.assertEqual(list((self.out / "tiny-embedder").glob("*.json")) if (self.out / "tiny-embedder").exists() else [], [])

    def test_a_generative_mlx_record_is_refused_where_the_runtime_applied_another_cache_limit(self):
        (self.model_dir / "config.json").write_text(json.dumps(QWEN35), encoding="utf-8")
        self.weights.write_bytes(safetensors_bytes(SOURCE_TENSORS))
        settings = {"backend": "mlx", "memory_limit_bytes": 64 * GIB, "cache_limit_bytes": QWEN35_ACTIVATIONS + 1}
        module = self.module(
            candidates=["mlx-nvfp4mo_mxfp8"], wraps=lambda configuration: False, settings=settings, caching=True,
            caching_class=GenerativeCachingFakeAdapter,
        )
        self.assertEqual(self.run_cli(module, "--model", "tiny-embedder"), 1)
        self.assertIn("disagree", self.errors)
        self.assertFalse((self.out / "tiny-embedder").exists())

    def test_a_generative_llamacpp_configuration_reads_the_cached_gguf_and_the_quantising_build(self):
        # The 14B's configurations: the cached GGUF is the file term, the
        # quantised build wraps nothing.
        (self.model_dir / "config.json").write_text(json.dumps(MISTRAL), encoding="utf-8")
        module = self.module(candidates=["llamacpp-q8_0", "llamacpp-q5_k_m"], settings={"backend": "llamacpp"}, caching=True)
        self.assertEqual(self.run_cli(module, "--model", "tiny-embedder"), 0, self.errors)
        gguf = CachingFakeAdapter.GGUF_BYTES
        for configuration in ("llamacpp-q8_0", "llamacpp-q5_k_m"):
            record = memory.read(self.out / "tiny-embedder" / f"{SESSION}-asirl-{configuration}.json")
            self.assertEqual((record["file_term"]["rule"], record["file_term"]["bytes"]), (memory.FILE_TERM_RULE_CACHED, gguf))
            self.assertEqual(record["reading"]["bytes"], GIB + gguf)
            self.assertEqual(record["estimate"], {**memory.llama_generate_estimate(MISTRAL, gguf), "difference_bytes": record["estimate"]["bytes"] - GIB - gguf, "above_reading": True})
            build = record["build"]
            self.assertEqual(build["file_term"], {"rule": memory.BUILD_FILE_TERM_RULE_QUANTISED, "files": [], "bytes": 0})
            term = memory.quantise_build_estimate(MISTRAL)
            self.assertEqual(build["estimate"]["bytes"], record["estimate"]["bytes"] + term["bytes"])
        self.assertEqual(self.check_cli(str(self.out)), 0, self.errors)
        record["build"]["file_term"]["rule"] = memory.BUILD_FILE_TERM_RULE_UNWRAPPED
        self.assertIn("build.file_term.rule is a rule of the MLX build, and the estimate is not the MLX build's", memory.problems(record))

    def test_a_cached_configuration_whose_first_load_does_not_build_is_refused(self):
        (self.model_dir / "config.json").write_text(json.dumps(QWEN3), encoding="utf-8")
        module = self.module(candidates=["llamacpp-f16"], settings={"backend": "llamacpp"}, caching=True)
        original = CachingFakeAdapter.use_cache_dir

        def prefilled(adapter, path):
            original(adapter, path)
            (Path(path) / "tiny-embedder-f16-0123456789ab.gguf").write_bytes(b"g")

        with mock.patch.object(CachingFakeAdapter, "use_cache_dir", prefilled):
            self.assertEqual(self.run_cli(module, "--model", "tiny-embedder"), 1)
        self.assertIn("not 'built'", self.errors)
        self.assertFalse((self.out / "tiny-embedder").exists())

    def test_a_module_without_the_wrapping_answer_is_refused_before_any_load(self):
        module = self.module()
        del module.wraps_weight_files
        self.assertEqual(self.run_cli(module, "--model", "tiny-embedder"), 1)
        self.assertIn("wraps_weight_files", self.errors)
        self.assertEqual(self.log, [])

    def test_a_reading_over_a_budget_is_a_verdict_over_and_a_second_run_is_a_second_file(self):
        self.assertEqual(self.run_cli(self.module(memory_bytes=6 * GIB), "--model", "tiny-embedder"), 0, self.errors)
        files = sorted((self.out / "tiny-embedder").glob("*.json"))
        self.assertEqual([file.name for file in files], [f"{SESSION}-asirl-default.json"])
        record = memory.read(files[0])
        self.assertEqual([entry["verdict"] for entry in record["budgets"]], ["within", "over"])
        with self.assertRaises(FileExistsError):
            memory.write(record, self.out / "tiny-embedder")

    def test_the_machine_check_refuses_the_run_before_any_load(self):
        self.assertEqual(self.run_cli(self.module(), "--model", "tiny-embedder", machine_check=busy_machine), 1)
        self.assertIn("the machine is not ready", self.errors)
        self.assertEqual(self.log, [])
        self.assertFalse(self.out.exists())

    def test_a_model_asirl_cannot_run_gets_no_record(self):
        module = self.module(refuse=CannotRun("asirl serves the kind generate from step 53 on"))
        self.assertEqual(self.run_cli(module, "--model", "tiny-embedder"), 0, self.errors)
        self.assertIn("cannot run it", self.output)
        self.assertFalse(self.out.exists())

    def test_the_check_refuses_broken_arithmetic_and_a_hash_outside_the_freeze(self):
        self.assertEqual(self.run_cli(self.module(), "--model", "tiny-embedder"), 0, self.errors)
        path = self.out / "tiny-embedder" / f"{SESSION}-asirl-default.json"
        record = memory.read(path)

        def broken(**changes):
            copy = json.loads(json.dumps(record))
            for key, value in changes.items():
                section, field = key.split("__")
                copy[section][field] = value
            return copy

        self.assertIn("reading.bytes is not the peak footprint plus the file term", memory.problems(broken(reading__bytes=1)))
        over = broken()
        over["budgets"][0]["verdict"] = "over"
        self.assertIn("budgets[16 GB].verdict does not follow from the reading and the budget", memory.problems(over))
        self.assertIn("estimate.bytes is not the sum of its four terms", memory.problems(broken(estimate__bytes=7)))
        self.assertIn("estimate.weight_bytes is not the file term", memory.problems(broken(estimate__weight_bytes=7)))
        self.assertIn("file_term.bytes is not the sum of its files", memory.problems(broken(file_term__bytes=7)))
        self.assertIn("estimate.difference_bytes is not the estimate minus the reading", memory.problems(broken(estimate__difference_bytes=0)))
        self.assertEqual(memory.problems(record), [])

        self.frozen.write_text(f"{'0' * 64}  tiny-embedder/requests.jsonl\n", encoding="utf-8")
        self.assertEqual(self.check_cli(str(path)), 1)
        self.assertIn("differs from the frozen one", self.errors)
        self.frozen.write_text(f"{'0' * 64}  other/requests.jsonl\n", encoding="utf-8")
        self.assertEqual(self.check_cli(str(path)), 1)
        self.assertIn("not named in FROZEN.sha256", self.errors)

    def test_a_record_written_under_asima_passes_the_check_beside_an_asirl_one(self):
        # The memory records of 2026-11-13 and 2026-11-14 name the project's
        # old name; the check holds them to the layout through the alias table
        # and refuses a record of another project.
        self.assertEqual(self.run_cli(self.module(), "--model", "tiny-embedder"), 0, self.errors)
        record = memory.read(self.out / "tiny-embedder" / f"{SESSION}-asirl-default.json")
        old = json.loads(json.dumps(record))
        old["project"] = "asima"
        old["session"]["id"] = "20261113T170553Z"
        self.assertEqual(memory.problems(old), [])
        path = memory.write(old, self.out / "tiny-embedder")
        self.assertEqual(path.name, "20261113T170553Z-asima-default.json")
        self.assertEqual(self.check_cli(str(self.out)), 0, self.errors)
        self.assertEqual(self.output.count("ok      "), 2)
        old["project"] = "ort"
        self.assertIn("project is not 'asirl'", memory.problems(old))
        with mock.patch.dict(records.PROJECT_ALIASES, clear=True):
            self.assertIn("project is not 'asirl'", memory.problems(json.loads(path.read_text(encoding="utf-8"))))

    def test_a_copying_record_written_under_asima_keeps_its_reading_rule_text(self):
        # The MLX records of 2026-11-14 carry the copying reading rule with the
        # old name in its text; the check reads it as the copying rule.
        module = self.module(candidates=["mlx-f16"], wraps=lambda configuration: False, settings={"cache_limit_bytes": None})
        self.assertEqual(self.run_cli(module, "--model", "tiny-embedder"), 0, self.errors)
        old = memory.read(self.out / "tiny-embedder" / f"{SESSION}-asirl-mlx-f16.json")
        old["project"] = "asima"
        old["reading"]["rule"] = memory.READING_RULE_COPIED.replace("asirl", "asima")
        self.assertNotEqual(old["reading"]["rule"], memory.READING_RULE_COPIED)
        self.assertEqual(memory.problems(old), [])
        with mock.patch.dict(records.PROJECT_ALIASES, clear=True):
            self.assertIn("reading.rule does not follow from file_term.rule", "; ".join(memory.problems(old)))

    def test_check_and_run_exclude_each_other(self):
        with self.assertRaises(SystemExit):
            self.run_cli(self.module(), "--check", "x", "--model", "tiny-embedder")
        with self.assertRaises(SystemExit):
            self.run_cli(self.module())


if __name__ == "__main__":
    unittest.main()
