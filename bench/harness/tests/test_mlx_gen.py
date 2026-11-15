"""The MLX generation adapter without a model: the rungs and their order,
the stand-in rule, the `create` paths (no configuration, a model of another
part, a missing harness environment, an unknown name), the rung check
against the manifest with a stub builder, the checks over Ollama's store
with a fake store, the runner's flags and the version checks; and the
runner's searched nvfp4 block scales on a small tensor, in the harness
environment's Python where it is built."""

from __future__ import annotations

import hashlib
import json
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

from bench.harness.adapters import mlx_gen
from bench.harness.adapters.base import (
    AdapterContext,
    AdapterError,
    CannotRun,
    NeedsConfiguration,
)

SHARD = b"GGUF"
GENERATIVE = {
    "name": "tiny:1b",
    "dir": "tiny-1b",
    "kind": "generate",
    "precision": "bf16",
    "token_limit": 4096,
    "files": [
        {"path": "model-00001-of-00002.safetensors", "size": 4, "sha256": hashlib.sha256(SHARD).hexdigest()},
        {"path": "model-00002-of-00002.safetensors", "size": 4, "sha256": hashlib.sha256(SHARD).hexdigest()},
        {"path": "config.json", "size": 2, "git_oid": "ab" * 20},
    ],
    "tokenizer": {"family": "bpe", "file": "tokenizer.json"},
}
WITH_MLX_RUNNER = {**GENERATIVE, "ollama": {"tag": "tiny:1b", "id": "0123456789ab", "runner": "mlx", "quantisation": "nvfp4"}}
WITH_LLAMACPP_RUNNER = {**GENERATIVE, "ollama": {"tag": "tiny:1b", "id": "0123456789ab", "runner": "llamacpp", "quantisation": "Q4_K_M", "model_blob_digest": "sha256:" + "0" * 64, "model_blob_size": 4}}
EMBEDDER = {"name": "tiny-embedder", "dir": "tiny-embedder", "kind": "embed", "precision": "fp32", "token_limit": 256}


def context(model, configuration=None, root=Path("/nowhere")):
    return AdapterContext(model=model, manifest=None, request_set=None, repository_root=root, configuration=configuration)


def write_rung(root: Path, model: dict, rung: str, sources=None) -> Path:
    directory = mlx_gen.rung_directory(root, model, rung)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "model.safetensors").write_bytes(b"MLX!")
    if sources is None:
        sources = [
            {"path": f"models/{model['dir']}/{entry['path']}", "size": entry["size"], "sha256": entry["sha256"]}
            for entry in model["files"]
            if "sha256" in entry
        ]
    (directory / mlx_gen.CONVERSION_FILE).write_text(json.dumps({"schema": 1, "rung": rung, "source": sources}), encoding="utf-8")
    return directory


def write_published(root: Path, model: dict) -> None:
    directory = root / "models" / model["dir"]
    directory.mkdir(parents=True, exist_ok=True)
    for entry in model["files"]:
        if "sha256" in entry:
            (directory / entry["path"]).write_bytes(SHARD)


class CandidateTest(unittest.TestCase):
    def test_the_rungs_stand_smallest_first_and_the_stand_in_follows_where_ollama_runs_the_model_on_mlx(self):
        plain = mlx_gen.candidates(context(GENERATIVE))
        self.assertEqual([candidate.name for candidate in plain], ["q4_g64", "q8_g64", "bf16"])
        self.assertTrue(all(candidate.stands_in_for is None for candidate in plain))
        with_stand_in = mlx_gen.candidates(context(WITH_MLX_RUNNER))
        self.assertEqual(
            [candidate.name for candidate in with_stand_in], ["q4_g64", "nvfp4_mxfp8", "nvfp4s_mxfp8", "nvfp4mo_mxfp8", "nvfp4_g16", "q8_g64", "bf16", "ollama-nvfp4"]
        )
        self.assertEqual(with_stand_in[-1].stands_in_for, "ollama")
        self.assertIsNone(mlx_gen.stand_in_name(GENERATIVE))
        self.assertIsNone(mlx_gen.stand_in_name(WITH_LLAMACPP_RUNNER))
        self.assertEqual([candidate.name for candidate in mlx_gen.candidates(context(WITH_LLAMACPP_RUNNER))], ["q4_g64", "q8_g64", "bf16"])

    def test_every_rung_names_its_quantisation(self):
        self.assertEqual(set(mlx_gen.RUNGS), set(mlx_gen.RUNG_TYPES))
        self.assertTrue(set(mlx_gen.OLLAMA_SCHEME_RUNGS) <= set(mlx_gen.RUNGS))

    def test_the_nvfp4_rungs_are_offered_only_where_ollama_runs_the_model_on_mlx(self):
        for model in (GENERATIVE, WITH_LLAMACPP_RUNNER):
            with self.subTest(model=model.get("ollama", {}).get("runner")):
                self.assertEqual(mlx_gen.rungs_of(model), ["q4_g64", "q8_g64", "bf16"])
        self.assertEqual(mlx_gen.rungs_of(WITH_MLX_RUNNER), list(mlx_gen.RUNGS))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / mlx_gen.PYTHON).parent.mkdir(parents=True)
            (root / mlx_gen.PYTHON).write_text("")
            with self.assertRaises(AdapterError) as caught:
                mlx_gen.create(context(GENERATIVE, "nvfp4_g16", root))
            self.assertIn("is not a candidate", str(caught.exception))

    def test_a_model_of_the_encoder_part_is_refused(self):
        with self.assertRaises(CannotRun):
            mlx_gen.candidates(context(EMBEDDER))
        with self.assertRaises(CannotRun):
            mlx_gen.create(context(EMBEDDER, "q4_g64"))


class CreateTest(unittest.TestCase):
    def test_no_configuration_raises_needs_configuration_before_any_file_is_read(self):
        with self.assertRaises(NeedsConfiguration):
            mlx_gen.create(context(GENERATIVE))

    def test_a_missing_environment_names_the_venv_target(self):
        with self.assertRaises(AdapterError) as caught:
            mlx_gen.create(context(GENERATIVE, "q4_g64"))
        self.assertIn("make venv", str(caught.exception))

    def test_an_unknown_name_is_an_adapter_error_that_lists_the_candidates(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / mlx_gen.PYTHON).parent.mkdir(parents=True)
            (root / mlx_gen.PYTHON).write_text("")
            with self.assertRaises(AdapterError) as caught:
                mlx_gen.create(context(WITH_MLX_RUNNER, "q4_k_m", root))
            self.assertIn("q4_g64, nvfp4_mxfp8, nvfp4s_mxfp8, nvfp4mo_mxfp8, nvfp4_g16, q8_g64, bf16, ollama-nvfp4", str(caught.exception))

    def test_a_built_rung_names_its_files_and_the_runner_flags(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / mlx_gen.PYTHON).parent.mkdir(parents=True)
            (root / mlx_gen.PYTHON).write_text("")
            write_published(root, GENERATIVE)
            rung = write_rung(root, GENERATIVE, "q8_g64")
            adapter = mlx_gen.create(context(GENERATIVE, "q8_g64", root))
            self.assertEqual(adapter.configuration, "q8_g64")
            self.assertEqual([model_file.path for model_file in adapter._model_files], [str(rung / "model.safetensors")])
            self.assertEqual(adapter._model_files[0].sha256, hashlib.sha256(b"MLX!").hexdigest())
            command = adapter.command()
            self.assertEqual(command[:4], [str(root / mlx_gen.PYTHON), "-B", "-m", "bench.mlx.gen"])
            flags = dict(zip(command[4::2], command[5::2]))
            self.assertEqual(flags["--rung-dir"], str(rung))
            self.assertEqual(flags["--rung"], "q8_g64")
            self.assertEqual(flags["--ctx"], str(mlx_gen.CONTEXT_SIZE))
            self.assertEqual(flags["--prefill"], str(mlx_gen.PREFILL))
            self.assertEqual(flags["--score-batch"], str(mlx_gen.SCORE_BATCH))
            self.assertIsNone(adapter._published_template)


class EnsureRungTest(unittest.TestCase):
    def test_a_missing_rung_is_built_once_and_then_held_to_the_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_published(root, GENERATIVE)
            builds = []

            def build(root_, model, rung, python):
                builds.append(rung)
                write_rung(root_, model, rung)

            record = mlx_gen.ensure_rung(root, GENERATIVE, "q4_g64", Path("python"), build)
            self.assertEqual(record["rung"], "q4_g64")
            mlx_gen.ensure_rung(root, GENERATIVE, "q4_g64", Path("python"), build)
            self.assertEqual(builds, ["q4_g64"])

    def test_a_rung_from_other_sources_or_without_its_record_is_refused_and_never_removed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_published(root, GENERATIVE)
            stale = [{"path": "models/tiny-1b/model-00001-of-00002.safetensors", "size": 9, "sha256": "00" * 32}]
            rung = write_rung(root, GENERATIVE, "bf16", sources=stale)
            with self.assertRaises(AdapterError) as caught:
                mlx_gen.ensure_rung(root, GENERATIVE, "bf16", Path("python"), lambda *_: None)
            self.assertIn("other files", str(caught.exception))
            self.assertTrue((rung / "model.safetensors").is_file())
            (rung / mlx_gen.CONVERSION_FILE).unlink()
            with self.assertRaises(AdapterError) as caught:
                mlx_gen.ensure_rung(root, GENERATIVE, "bf16", Path("python"), lambda *_: None)
            self.assertIn("without conversion.json", str(caught.exception))

    def test_a_build_that_leaves_no_record_and_a_missing_published_file_are_errors(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_published(root, GENERATIVE)
            with self.assertRaises(AdapterError) as caught:
                mlx_gen.ensure_rung(root, GENERATIVE, "q8_g64", Path("python"), lambda *_: None)
            self.assertIn("left no", str(caught.exception))
            write_rung(root, GENERATIVE, "q8_g64")
            (root / "models" / "tiny-1b" / "model-00002-of-00002.safetensors").unlink()
            with self.assertRaises(AdapterError) as caught:
                mlx_gen.ensure_rung(root, GENERATIVE, "q8_g64", Path("python"), lambda *_: None)
            self.assertIn("make fetch-models", str(caught.exception))


class OllamaStoreTest(unittest.TestCase):
    def write_store(self, store: Path, runner: str = "mlx", tensor_size: int = 4) -> tuple[Path, str]:
        variant = b'{"schemaVersion": 2}'
        digest = hashlib.sha256(variant).hexdigest()
        tensor = b"MLX!"
        tensor_digest = hashlib.sha256(tensor).hexdigest()
        (store / "blobs").mkdir(parents=True)
        (store / "blobs" / f"sha256-{digest}").write_bytes(variant)
        (store / "blobs" / f"sha256-{tensor_digest}").write_bytes(tensor)
        manifest = store / mlx_gen.OLLAMA_MANIFESTS / "tiny" / "1b"
        manifest.parent.mkdir(parents=True)
        manifest.write_text(json.dumps({
            "runner": runner,
            "layers": [
                {"mediaType": mlx_gen.OLLAMA_TENSOR, "digest": f"sha256:{tensor_digest}", "size": tensor_size, "name": "lm_head.weight"},
                {"mediaType": "application/vnd.docker.distribution.manifest.v2+json", "digest": f"sha256:{digest}", "size": len(variant)},
            ],
        }), encoding="utf-8")
        return manifest, digest

    def test_the_variant_is_the_layer_whose_digest_starts_with_the_manifests_id(self):
        with tempfile.TemporaryDirectory() as directory:
            store = Path(directory)
            manifest, digest = self.write_store(store)
            table = {"tag": "tiny:1b", "id": digest[:12], "runner": "mlx", "quantisation": "nvfp4"}
            self.assertEqual(mlx_gen.ollama_manifest_path(table, store), manifest)
            found = mlx_gen.ollama_variant(table, store)
            self.assertEqual(found.sha256, digest)
            self.assertEqual(found.path, str(store / "blobs" / f"sha256-{digest}"))

    def test_a_missing_manifest_another_runner_an_unknown_id_and_a_short_tensor_are_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            store = Path(directory)
            table = {"tag": "tiny:1b", "id": "0123456789ab", "runner": "mlx", "quantisation": "nvfp4"}
            with self.assertRaises(AdapterError):
                mlx_gen.ollama_variant(table, store)
            manifest, digest = self.write_store(store, runner="llamacpp")
            with self.assertRaises(AdapterError) as caught:
                mlx_gen.ollama_variant(table, store)
            self.assertIn("runner", str(caught.exception))
        with tempfile.TemporaryDirectory() as directory:
            store = Path(directory)
            manifest, digest = self.write_store(store)
            with self.assertRaises(AdapterError) as caught:
                mlx_gen.ollama_variant({"tag": "tiny:1b", "id": "ffffffffffff", "runner": "mlx", "quantisation": "nvfp4"}, store)
            self.assertIn("0 layer(s)", str(caught.exception))
        with tempfile.TemporaryDirectory() as directory:
            store = Path(directory)
            manifest, digest = self.write_store(store, tensor_size=9)
            with self.assertRaises(AdapterError) as caught:
                mlx_gen.ollama_variant({"tag": "tiny:1b", "id": digest[:12], "runner": "mlx", "quantisation": "nvfp4"}, store)
            self.assertIn("manifest records 9", str(caught.exception))

    def test_the_stand_in_adapter_names_the_manifest_and_the_variant(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / mlx_gen.PYTHON).parent.mkdir(parents=True)
            (root / mlx_gen.PYTHON).write_text("")
            store = root / "store"
            manifest, digest = self.write_store(store)
            model = {**WITH_MLX_RUNNER, "ollama": {**WITH_MLX_RUNNER["ollama"], "id": digest[:12]}}
            import os

            previous = os.environ.get("OLLAMA_MODELS")
            os.environ["OLLAMA_MODELS"] = str(store)
            try:
                adapter = mlx_gen.create(context(model, "ollama-nvfp4", root))
            finally:
                if previous is None:
                    del os.environ["OLLAMA_MODELS"]
                else:
                    os.environ["OLLAMA_MODELS"] = previous
            self.assertEqual(adapter.configuration, "ollama-nvfp4")
            self.assertTrue(adapter._stand_in)
            self.assertEqual(adapter._model_files[0].sha256, digest)
            flags = dict(zip(adapter.command()[4::2], adapter.command()[5::2]))
            self.assertEqual(flags["--ollama-manifest"], str(manifest))


class InfoTest(unittest.TestCase):
    def adapter(self, replies: list[dict]) -> mlx_gen.MlxGeneratorAdapter:
        adapter = mlx_gen.MlxGeneratorAdapter(
            root=Path("/nowhere"),
            python=Path("python"),
            configuration="q4_g64",
            arguments=[],
            model_files=(mlx_gen.ModelFile(path="/nowhere/model.safetensors", sha256="ab" * 32),),
            published_template=None,
        )
        adapter._call = lambda command: replies.pop(0)  # type: ignore[method-assign]
        return adapter

    def test_the_versions_are_held_to_the_pins_and_the_template_is_summarised(self):
        reply = {
            "version": mlx_gen.VERSION,
            "settings": {"kind": "generate"},
            "details": {"mlx_lm": mlx_gen.LM_VERSION, "chat_template_source": "{{ bos_token }}"},
            "model_files": ["/nowhere/model.safetensors"],
        }
        info = self.adapter([json.loads(json.dumps(reply))]).info()
        self.assertEqual(info.settings["configuration"], "q4_g64")
        self.assertEqual(info.settings["rung_type"], "affine, 4 bits, group size 64")
        self.assertTrue(info.details["chat_template"]["present"])
        self.assertNotIn("chat_template_source", info.details)
        with self.assertRaises(AdapterError):
            self.adapter([{**reply, "version": "0.0.1"}]).info()
        with self.assertRaises(AdapterError):
            self.adapter([{**reply, "details": {"mlx_lm": "0.0.1"}}]).info()
        with self.assertRaises(Exception):
            self.adapter([{**reply, "model_files": ["/elsewhere/model.safetensors"]}]).info()

    def test_most_likely_tokens_holds_the_runner_to_one_token_per_id(self):
        adapter = self.adapter([{"tokens": [[1, 2, 3]]}, {"tokens": [[1, 2]]}])
        self.assertEqual(adapter.most_likely_tokens([[7, 8, 9]]), [[1, 2, 3]])
        with self.assertRaises(Exception):
            adapter.most_likely_tokens([[7, 8, 9]])


REPOSITORY = Path(__file__).resolve().parents[3]

# The searched nvfp4 block scales (`bench/mlx/gen.py`, `nvfp4_searched`):
# two rows of two blocks. Row 0 block 0 holds the tensor's amax; row 0
# block 1 is one large value and fifteen at 0.8 of it, whose best scale lies
# two e4m3 steps above blockamax / 6 (the case `mx.quantize` cannot reach);
# row 1 block 0 is all zeros, where every candidate's error is zero and the
# lowest positive scale wins the tie; row 1 block 1 is a plain block.
SEARCH_WEIGHT = [
    [2.625] + [0.3 * (-1) ** i * (1 + i / 37) for i in range(15)] + [1.0] + [-0.8] * 15,
    [0.0] * 16 + [0.5, -0.35, 0.36, 0.34, -0.33, 0.35, 0.36, -0.34, 0.35, 0.33, 0.36, -0.35, 0.34, 0.35, -0.36, 0.34],
]
SEARCH_PROGRAM = """
import json, sys
import mlx.core as mx
from bench.mlx import gen
w = mx.array(json.loads(sys.argv[1]), dtype=mx.float32)
packed, scales, global_scale = gen.nvfp4_searched(w)
dequantised = mx.dequantize(packed, scales, group_size=16, bits=4, mode="nvfp4") * global_scale
print(json.dumps({"packed": packed.tolist(), "packed_dtype": str(packed.dtype), "scales": scales.tolist(), "scales_dtype": str(scales.dtype),
                  "global_scale": global_scale.item(), "dequantised": dequantised.tolist()}))
"""


def f32(value: float) -> float:
    """`value` rounded to float32; one float64 operation on float32 inputs
    rounded so is the correctly rounded float32 operation."""
    return struct.unpack("<f", struct.pack("<f", value))[0]


def e4m3(index: int) -> float:
    exponent, mantissa = index >> 3, index & 7
    return mantissa / 8 * 2.0**-6 if exponent == 0 else (1 + mantissa / 8) * 2.0 ** (exponent - 7)


def e4m3_nearest_even(value: float) -> int:
    best = min(range(0x7F), key=lambda index: (abs(e4m3(index) - value), index & 1))
    return best


def fp4_code(value: float) -> int:
    magnitude = abs(value)
    bounds = ((0.25, False), (0.75, True), (1.25, False), (1.75, True), (2.5, False), (3.5, True), (5.0, False))
    code = sum(1 for bound, inclusive in bounds if (magnitude >= bound if inclusive else magnitude > bound))
    return code | (0x8 if value < 0 else 0)


def fp4_value(code: int) -> float:
    magnitude = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)[code & 7]
    return -magnitude if code & 0x8 else magnitude


def searched_block(block: list[float], global_scale: float, candidates) -> tuple[int, list[int]]:
    """The scale index and codes of the smallest error over `candidates`, the
    lowest index on a tie, in float32 arithmetic."""
    best = None
    for index in candidates:
        if not 1 <= index <= 0x7E:
            continue
        block_scale = f32(e4m3(index) * global_scale)
        codes = [fp4_code(f32(w / block_scale)) for w in block]
        error = sum(f32(f32(fp4_value(code) * block_scale) - w) ** 2 for code, w in zip(codes, block))
        if best is None or error < best[0]:
            best = (error, index, codes)
    return best[1], best[2]


@unittest.skipUnless((REPOSITORY / mlx_gen.PYTHON).is_file(), "needs the harness environment of make venv, which holds mlx")
class SearchedBlockScaleTest(unittest.TestCase):
    """`nvfp4_searched` against a float32 search written here in plain
    Python, run in the harness environment's Python, because the harness
    itself imports no MLX."""

    def test_the_search_picks_the_scale_of_the_smallest_error_within_eight_steps_and_writes_mx_quantizes_layout(self):
        completed = subprocess.run(
            [str(REPOSITORY / mlx_gen.PYTHON), "-B", "-c", SEARCH_PROGRAM, json.dumps(SEARCH_WEIGHT)],
            cwd=REPOSITORY, capture_output=True, text=True, timeout=300,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        found = json.loads(completed.stdout)
        self.assertEqual((found["packed_dtype"], found["scales_dtype"]), ("mlx.core.uint32", "mlx.core.uint8"))
        weight = [[f32(value) for value in row] for row in SEARCH_WEIGHT]
        amax = max(abs(value) for row in weight for value in row)
        global_scale = f32(amax * f32(1 / 2688))
        self.assertEqual(found["global_scale"], global_scale)
        centres = []
        for row, (packed, scales, dequantised) in enumerate(zip(found["packed"], found["scales"], found["dequantised"])):
            codes = [(word >> (4 * nibble)) & 0xF for word in packed for nibble in range(8)]
            for block in range(len(weight[row]) // 16):
                values = weight[row][16 * block : 16 * block + 16]
                centre = e4m3_nearest_even(f32(f32(max(abs(value) for value in values) / 6) / global_scale))
                centres.append(centre)
                index, expected = searched_block(values, global_scale, range(centre - 8, centre + 9))
                with self.subTest(row=row, block=block):
                    self.assertEqual(scales[block], index)
                    self.assertEqual(codes[16 * block : 16 * block + 16], expected)
                    self.assertEqual(
                        dequantised[16 * block : 16 * block + 16],
                        [f32(f32(fp4_value(code) * e4m3(index)) * global_scale) for code in expected],
                    )
                    # The window holds the best scale of all 126 for these blocks.
                    self.assertEqual(searched_block(values, global_scale, range(1, 0x7F))[0], index)
        self.assertEqual(found["scales"][0][1], centres[1] + 2, "the best scale of row 0 block 1 lies above blockamax / 6")
        self.assertEqual(found["scales"][1][0], 1, "an all-zero block ties on every candidate and takes the lowest positive scale")


# The ModelOpt rung (analysis `261115-1928-…`): a pair whose global amaxes
# stand at 7 : 8, as layer 30's in_proj_qkv and in_proj_z of the 9B model do.
# Each tie block holds fp4 values exactly at the e4m3 scale 48 or 96 of the
# smaller amax, so the search picks that scale and the export cast lands on
# 42 or 84, the exact midpoints of 40 and 44 and of 80 and 88; the other two
# blocks are a plain one and an all-zero one.
MODELOPT_OWN, MODELOPT_SHARED = 0.328125, 0.375
_FP4_MULTIPLES = (6, 4, 3, 2, 1.5, 1, 0.5, -6, -4, -3, -2, -1.5, -1, -0.5, 0, 6)
MODELOPT_PROGRAM = """
import json, sys
import mlx.core as mx
from bench.mlx import gen
weight, own, shared = json.loads(sys.argv[1])
w = mx.array(weight, dtype=mx.float32)
found = {}
for label, sweep, export in (("export", own, shared), ("same", own, own)):
    packed, scales, global_scale = gen.nvfp4_modelopt(w, mx.array(sweep, dtype=mx.float32), mx.array(export, dtype=mx.float32))
    found[label] = {"packed": packed.tolist(), "scales": scales.tolist(), "global_scale": global_scale.item()}
a = lambda value: mx.array(value, dtype=mx.float32)
paths = {"m.layers.0.mlp.gate_proj": a(0.5), "m.layers.0.mlp.up_proj": a(0.75), "m.layers.0.mlp.down_proj": a(0.25),
         "m.layers.0.linear_attn.in_proj_qkv": a(own), "m.layers.0.linear_attn.in_proj_z": a(shared), "m.layers.0.linear_attn.out_proj": a(0.125)}
found["amaxes"] = {path: [sweep.item(), export.item()] for path, (sweep, export) in gen.modelopt_amaxes(paths).items()}
try:
    gen.modelopt_amaxes({"m.layers.1.mlp.gate_proj": a(0.5)})
    found["lonely"] = None
except gen.RunnerError as error:
    found["lonely"] = str(error)
print(json.dumps(found))
"""


def modelopt_block(block: list[float], sweep_amax: float, export_amax: float) -> tuple[int, list[int], bool]:
    """The analysis's rule in float32: the search over all 126 scales at the
    sweep amax, the export cast against the export amax rounded half up, the
    codes at the export scale. Also returns whether the cast hit a midpoint."""
    sweep_scale, export_scale = f32(sweep_amax * f32(1 / 2688)), f32(export_amax * f32(1 / 2688))
    searched, _ = searched_block(block, sweep_scale, range(1, 0x7F))
    x = f32(f32(f32(f32(sweep_amax * f32(e4m3(searched) / 448)) / 6) * 448) / f32(export_amax / 6))
    x = min(max(x, 2.0**-9), 448.0)
    index = min(range(0x7F), key=lambda i: (abs(e4m3(i) - x), -i))
    tie = any(abs(e4m3(i) - x) == abs(e4m3(index) - x) for i in range(0x7F) if i != index)
    return index, [fp4_code(f32(w / f32(e4m3(index) * export_scale))) for w in block], tie


@unittest.skipUnless((REPOSITORY / mlx_gen.PYTHON).is_file(), "needs the harness environment of make venv, which holds mlx")
class ModelOptBlockScaleTest(unittest.TestCase):
    """`nvfp4_modelopt` and `modelopt_amaxes` against the analysis's rule
    written here in plain Python, run in the harness environment's Python."""

    def test_the_export_cast_rounds_half_up_and_requantises_at_the_shared_scale(self):
        sweep_scale = f32(MODELOPT_OWN * f32(1 / 2688))
        tie_48 = [f32(k * f32(48 * sweep_scale)) for k in _FP4_MULTIPLES]
        tie_96 = [f32(k * f32(96 * sweep_scale)) for k in _FP4_MULTIPLES]
        weight = [tie_48 + SEARCH_WEIGHT[0][16:], tie_96 + [0.0] * 16]
        weight = [[f32(value) for value in row] for row in weight]
        completed = subprocess.run(
            [str(REPOSITORY / mlx_gen.PYTHON), "-B", "-c", MODELOPT_PROGRAM, json.dumps([weight, MODELOPT_OWN, MODELOPT_SHARED])],
            cwd=REPOSITORY, capture_output=True, text=True, timeout=300,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        found = json.loads(completed.stdout)
        ties = 0
        for label, export in (("export", MODELOPT_SHARED), ("same", MODELOPT_OWN)):
            result = found[label]
            self.assertEqual(result["global_scale"], f32(export * f32(1 / 2688)))
            for row, (packed, scales) in enumerate(zip(result["packed"], result["scales"])):
                codes = [(word >> (4 * nibble)) & 0xF for word in packed for nibble in range(8)]
                for block in range(2):
                    index, expected, tie = modelopt_block(weight[row][16 * block : 16 * block + 16], MODELOPT_OWN, export)
                    ties += tie
                    with self.subTest(label=label, row=row, block=block):
                        self.assertEqual(scales[block], index)
                        self.assertEqual(codes[16 * block : 16 * block + 16], expected)
                        if label == "same":
                            self.assertEqual(index, searched_block(weight[row][16 * block : 16 * block + 16], f32(MODELOPT_OWN * f32(1 / 2688)), range(1, 0x7F))[0])
        self.assertEqual(ties, 2, "the two tie blocks hit an exact midpoint at the shared amax")
        self.assertEqual([e4m3(found["export"]["scales"][0][0]), e4m3(found["export"]["scales"][1][0])], [44.0, 88.0], "half up, not to even (40, 80)")

    def test_gate_and_up_share_before_the_search_and_qkv_and_z_only_at_export(self):
        completed = subprocess.run(
            [str(REPOSITORY / mlx_gen.PYTHON), "-B", "-c", MODELOPT_PROGRAM, json.dumps([[[0.0] * 16], MODELOPT_OWN, MODELOPT_SHARED])],
            cwd=REPOSITORY, capture_output=True, text=True, timeout=300,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        found = json.loads(completed.stdout)
        self.assertEqual(found["amaxes"], {
            "m.layers.0.mlp.gate_proj": [0.75, 0.75],
            "m.layers.0.mlp.up_proj": [0.75, 0.75],
            "m.layers.0.mlp.down_proj": [0.25, 0.25],
            "m.layers.0.linear_attn.in_proj_qkv": [MODELOPT_OWN, MODELOPT_SHARED],
            "m.layers.0.linear_attn.in_proj_z": [MODELOPT_SHARED, MODELOPT_SHARED],
            "m.layers.0.linear_attn.out_proj": [0.125, 0.125],
        })
        self.assertIn("m.layers.1.mlp.up_proj", found["lonely"])


if __name__ == "__main__":
    unittest.main()
