"""The nvfp4 check over small synthetic files: asirl's cached file and an
Ollama store laid out as Ollama lays out the reference (one blob per tensor,
named by its SHA-256, listed in a manifest). The figures, the floor, the
global scale bit for bit, the names and shapes the other side lacks, the
mxfp8 report without a verdict, the blob checked against its digest, the
cache layout and the record."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import struct
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from bench.harness import machine as machines
from bench.tools import nvfp4_check as check

IDENTITY = machines.Identity(chip="Apple M2 Max", memory_bytes=64 * machines.GIB)
STARTED = datetime(2026, 11, 24, 12, 0, 0, tzinfo=timezone.utc)
MODEL = "tiny-model"

# Two nvfp4 tensors of 10 000 and 64 blocks, one mxfp8 tensor, one bf16 tensor.
GATE = "model.layers.0.mlp.gate_proj"
DOWN = "model.layers.0.mlp.down_proj"
HEAD = "lm_head"
NORM = "model.norm.weight"
GATE_SHAPE = (100, 1600)  # 100 blocks of 16 per row
DOWN_SHAPE = (8, 128)
HEAD_SHAPE = (4, 64)  # mxfp8, groups of 32


def safetensors_bytes(tensors: dict[str, tuple[str, list[int], bytes]], metadata: dict | None = None) -> bytes:
    header: dict = {"__metadata__": metadata} if metadata else {}
    offset = 0
    for name, (dtype, shape, data) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + len(data)]}
        offset += len(data)
    encoded = json.dumps(header).encode("utf-8")
    encoded += b" " * (-len(encoded) % 8)
    return struct.pack("<Q", len(encoded)) + encoded + b"".join(data for _, _, data in tensors.values())


def nvfp4(rng: np.random.Generator, shape: tuple[int, int], global_scale: float) -> dict[str, tuple[str, list[int], bytes]]:
    rows, cols = shape
    return {
        "weight": ("U32", [rows, cols // 8], rng.integers(0, 256, rows * cols // 2, dtype=np.uint8).tobytes()),
        "scales": ("U8", [rows, cols // 16], rng.integers(1, 127, rows * cols // 16, dtype=np.uint8).tobytes()),
        "global_scale": ("F32", [], np.float32(global_scale).tobytes()),
    }


def mxfp8(rng: np.random.Generator, shape: tuple[int, int]) -> dict[str, tuple[str, list[int], bytes]]:
    rows, cols = shape
    return {
        "weight": ("U32", [rows, cols // 4], rng.integers(0, 256, rows * cols, dtype=np.uint8).tobytes()),
        "scales": ("U8", [rows, cols // 32], rng.integers(100, 130, rows * cols // 32, dtype=np.uint8).tobytes()),
    }


def model_tensors(seed: int = 7) -> dict[str, dict]:
    rng = np.random.default_rng(seed)
    return {
        GATE: nvfp4(rng, GATE_SHAPE, 0.000123),
        DOWN: nvfp4(rng, DOWN_SHAPE, 0.000456),
        HEAD: mxfp8(rng, HEAD_SHAPE),
        NORM: ("BF16", [64], rng.integers(0, 256, 128, dtype=np.uint8).tobytes()),
    }


def own_file(tensors: dict[str, dict]) -> bytes:
    """asirl's layout: `X.weight`, `X.scales`, `X.global_scale`."""
    flat = {}
    for name, value in tensors.items():
        if isinstance(value, dict):
            for part, tensor in value.items():
                flat[f"{name}.{part}"] = tensor
        else:
            flat[name] = value
    return safetensors_bytes(dict(sorted(flat.items())), {"format": "mlx", "asirl.weights": check.WEIGHTS})


REFERENCE_PARTS = {"weight": "", "scales": ".scale", "global_scale": ".global_scale"}


def reference_blobs(tensors: dict[str, dict]) -> dict[str, bytes]:
    """The reference's layout: one blob per tensor `X.weight`, holding
    `X.weight`, `X.weight.scale` and `X.weight.global_scale`."""
    blobs = {}
    for name, value in tensors.items():
        if isinstance(value, dict):
            blob_name = f"{name}.weight"
            parts = {blob_name + REFERENCE_PARTS[part]: tensor for part, tensor in value.items()}
            quant = "nvfp4" if "global_scale" in value else "mxfp8"
            blobs[blob_name] = safetensors_bytes(parts, {"quant_type": quant})
        else:
            blobs[name] = safetensors_bytes({name: value})
    return blobs


def write_store(store: Path, blobs: dict[str, bytes]) -> Path:
    """An Ollama store holding `blobs`; returns the manifest's path."""
    (store / "blobs").mkdir(parents=True, exist_ok=True)
    layers = []
    config = b'{"architectures": ["Tiny"]}'
    for name, data in [*blobs.items(), ("config.json", config)]:
        digest = hashlib.sha256(data).hexdigest()
        (store / "blobs" / f"sha256-{digest}").write_bytes(data)
        media = "application/vnd.ollama.image.json" if name == "config.json" else "application/vnd.ollama.image.tensor"
        layers.append({"mediaType": media, "digest": f"sha256:{digest}", "size": len(data), "name": name})
    manifest = store / "manifests" / "registry.ollama.ai" / "library" / "tiny" / "1b"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps({"schemaVersion": 2, "layers": layers}), encoding="utf-8")
    return manifest


def flip(data: bytes, index: int) -> bytes:
    changed = bytearray(data)
    changed[index] ^= 0x01
    return bytes(changed)


class Case(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)

    def tearDown(self) -> None:
        self.directory.cleanup()

    def run_check(self, own: dict[str, dict], reference: dict[str, dict] | dict[str, bytes], *, raw_blobs: bool = False):
        cache = self.root / "build" / "asirl-cache" / f"{MODEL}-{check.WEIGHTS}-0123456789ab.safetensors"
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(own_file(own))
        manifest = write_store(self.root / "ollama", reference if raw_blobs else reference_blobs(reference))
        return check.check(self.root, MODEL, manifest_path=manifest, started=STARTED, identify=lambda: IDENTITY, log=lambda line: None)


class Figures(Case):
    def test_identical_files_pass(self) -> None:
        path, record = self.run_check(model_tensors(), model_tensors())
        self.assertEqual(record["verdict"], "pass")
        self.assertEqual(record["failures"], [])
        self.assertEqual(record["tensor_count"], 2)
        self.assertEqual((record["minimum"], record["mean"], record["tensor_mean"]), (1.0, 1.0, 1.0))
        self.assertEqual(record["global_scales_equal"], 2)
        gate = next(t for t in record["tensors"] if t["name"] == f"{GATE}.weight")
        self.assertEqual(gate["blocks"], 10_000)
        self.assertEqual(gate["global_scale"], f"0x{np.float32(0.000123).view(np.uint32):08x}")
        self.assertEqual(record["mxfp8"], {"tensors": [{"name": f"{HEAD}.weight", "codes_equal": True, "scales_equal": True}], "count": 1, "byte_equal": 1})

    def test_shares_of_identical_blocks_and_scales(self) -> None:
        own = model_tensors()
        weight = own[GATE]["weight"]
        # One code byte in block 0 and the scale of block 5: two of 10 000
        # blocks differ, one of 10 000 scales. The floor holds.
        own[GATE]["weight"] = (weight[0], weight[1], flip(weight[2], 3))
        scales = own[GATE]["scales"]
        own[GATE]["scales"] = (scales[0], scales[1], flip(scales[2], 5))
        _, record = self.run_check(own, model_tensors())
        gate = next(t for t in record["tensors"] if t["name"] == f"{GATE}.weight")
        self.assertEqual(gate["identical_blocks"], 9_998)
        self.assertAlmostEqual(gate["block_identical"], 0.9998)
        self.assertAlmostEqual(gate["scale_identical"], 0.9999)
        self.assertAlmostEqual(record["minimum"], 0.9998)
        self.assertAlmostEqual(record["mean"], 10_062 / 10_064)
        self.assertAlmostEqual(record["tensor_mean"], (0.9998 + 1.0) / 2)
        self.assertEqual(record["verdict"], "pass")

    def test_a_block_differing_in_its_last_code_counts(self) -> None:
        own = model_tensors()
        weight = own[DOWN]["weight"]
        own[DOWN]["weight"] = (weight[0], weight[1], flip(weight[2], 7))
        _, record = self.run_check(own, model_tensors())
        down = next(t for t in record["tensors"] if t["name"] == f"{DOWN}.weight")
        self.assertEqual(down["identical_blocks"], 63)
        self.assertEqual(record["verdict"], "fail")
        self.assertEqual(len(record["failures"]), 1)
        self.assertIn(f"{DOWN}.weight: 0.984375 of its blocks identical, below the floor 0.9997", record["failures"][0])

    def test_a_global_scale_one_bit_off_fails(self) -> None:
        own = model_tensors()
        gs = own[GATE]["global_scale"]
        own[GATE]["global_scale"] = (gs[0], gs[1], flip(gs[2], 0))
        _, record = self.run_check(own, model_tensors())
        self.assertEqual(record["verdict"], "fail")
        self.assertEqual(record["global_scales_equal"], 1)
        self.assertEqual(record["minimum"], 1.0)
        self.assertIn(f"{GATE}.weight: global scale", record["failures"][0])

    def test_mxfp8_differences_carry_no_verdict(self) -> None:
        own = model_tensors()
        weight = own[HEAD]["weight"]
        own[HEAD]["weight"] = (weight[0], weight[1], flip(weight[2], 0))
        _, record = self.run_check(own, model_tensors())
        self.assertEqual(record["verdict"], "pass")
        self.assertEqual(record["mxfp8"]["byte_equal"], 0)
        self.assertEqual(record["mxfp8"]["tensors"][0], {"name": f"{HEAD}.weight", "codes_equal": False, "scales_equal": True})


class NamesAndShapes(Case):
    def test_a_name_the_reference_lacks_fails_naming_it(self) -> None:
        reference = model_tensors()
        del reference[DOWN]
        _, record = self.run_check(model_tensors(), reference)
        self.assertEqual(record["verdict"], "fail")
        self.assertEqual(record["failures"], [f"{DOWN}.weight: the reference has no tensor of this name"])
        self.assertEqual(record["tensor_count"], 1)

    def test_a_shape_that_differs_fails_naming_it(self) -> None:
        rng = np.random.default_rng(1)
        reference = model_tensors()
        reference[DOWN] = nvfp4(rng, (16, 64), 0.000456)
        _, record = self.run_check(model_tensors(), reference)
        self.assertEqual(record["verdict"], "fail")
        self.assertTrue(record["failures"][0].startswith(f"{DOWN}.weight: U32 [8, 16] against the reference's U32 [16, 8]"))
        self.assertNotIn(f"{DOWN}.weight", [t["name"] for t in record["tensors"]])

    def test_an_nvfp4_tensor_of_the_reference_missing_from_asirl_fails(self) -> None:
        own = model_tensors()
        del own[DOWN]
        _, record = self.run_check(own, model_tensors())
        self.assertEqual(record["verdict"], "fail")
        self.assertEqual(record["failures"], [f"{DOWN}.weight: an nvfp4 tensor of the reference that asirl's file does not quantise"])

    def test_an_nvfp4_tensor_held_as_mxfp8_by_asirl_fails(self) -> None:
        own = model_tensors()
        del own[DOWN]["global_scale"]
        _, record = self.run_check(own, model_tensors())
        self.assertEqual(record["verdict"], "fail")
        self.assertIn(f"{DOWN}.weight: nvfp4 in the reference, without a global scale in asirl's file", record["failures"])

    def test_no_nvfp4_tensor_at_all_fails(self) -> None:
        own = {NORM: model_tensors()[NORM]}
        _, record = self.run_check(own, {NORM: model_tensors()[NORM]})
        self.assertEqual(record["verdict"], "fail")
        self.assertEqual(record["failures"], ["no nvfp4 tensor was compared"])
        self.assertIsNone(record["minimum"])


class Files(Case):
    def test_a_blob_that_does_not_hash_to_its_digest_stops_the_check(self) -> None:
        cache = self.root / "build" / "asirl-cache" / f"{MODEL}-{check.WEIGHTS}-0123456789ab.safetensors"
        cache.parent.mkdir(parents=True)
        cache.write_bytes(own_file(model_tensors()))
        manifest = write_store(self.root / "ollama", reference_blobs(model_tensors()))
        blob = next(p for p in (self.root / "ollama" / "blobs").iterdir() if f"{GATE}.weight".encode() in p.read_bytes()[:400])
        blob.write_bytes(flip(blob.read_bytes(), blob.stat().st_size - 1))
        with self.assertRaisesRegex(check.CheckError, "does not hash to its digest"):
            check.check(self.root, MODEL, manifest_path=manifest, started=STARTED, identify=lambda: IDENTITY, log=lambda line: None)
        self.assertFalse((self.root / check.RESULTS).exists())

    def test_the_reference_store_is_not_written(self) -> None:
        self.run_check(model_tensors(), model_tensors())
        before = {p: p.read_bytes() for p in (self.root / "ollama").rglob("*") if p.is_file()}
        self.run_check_again()
        after = {p: p.read_bytes() for p in (self.root / "ollama").rglob("*") if p.is_file()}
        self.assertEqual(before, after)

    def run_check_again(self) -> None:
        manifest = self.root / "ollama" / "manifests" / "registry.ollama.ai" / "library" / "tiny" / "1b"
        later = datetime(2026, 11, 24, 12, 0, 1, tzinfo=timezone.utc)
        check.check(self.root, MODEL, manifest_path=manifest, started=later, identify=lambda: IDENTITY, log=lambda line: None)

    def test_the_cache_layout_names_one_file(self) -> None:
        directory = self.root / "cache"
        directory.mkdir()
        with self.assertRaisesRegex(check.CheckError, "holds no file"):
            check.cache_file(directory, MODEL, check.WEIGHTS)
        first = directory / f"{MODEL}-{check.WEIGHTS}-0123456789ab.safetensors"
        first.write_bytes(b"")
        (directory / f"{MODEL}-{check.WEIGHTS}-0123456789ab.safetensors.lock").write_bytes(b"")
        (directory / f"{MODEL}-q8_g64-0123456789ab.safetensors").write_bytes(b"")
        self.assertEqual(check.cache_file(directory, MODEL, check.WEIGHTS), first)
        (directory / f"{MODEL}-{check.WEIGHTS}-ba9876543210.safetensors").write_bytes(b"")
        with self.assertRaisesRegex(check.CheckError, "holds 2 files"):
            check.cache_file(directory, MODEL, check.WEIGHTS)


class Record(Case):
    def test_the_record_names_the_machine_the_files_and_their_hashes(self) -> None:
        path, record = self.run_check(model_tensors(), model_tensors())
        self.assertEqual(path, self.root / check.RESULTS / MODEL / "20261124T120000Z.json")
        self.assertEqual(json.loads(path.read_text(encoding="utf-8")), record)
        self.assertEqual((record["schema"], record["kind"], record["date"]), (1, "nvfp4_check", "2026-11-24T12:00:00Z"))
        self.assertEqual(record["session"], {"id": "20261124T120000Z"})
        self.assertEqual(record["machine"]["id"], "apple-m2-max-64gb")
        self.assertEqual((record["model"], record["weights"], record["floor"]), (MODEL, "nvfp4mo_mxfp8", 0.9997))
        cache = record["files"]["cache"]
        self.assertEqual(cache["path"], f"build/asirl-cache/{MODEL}-{check.WEIGHTS}-0123456789ab.safetensors")
        self.assertEqual(cache["sha256"], hashlib.sha256((self.root / cache["path"]).read_bytes()).hexdigest())
        self.assertEqual(cache["stamp"]["asirl.weights"], check.WEIGHTS)
        blobs = record["files"]["reference"]["blobs"]
        self.assertEqual([blob["name"] for blob in blobs], sorted([f"{GATE}.weight", f"{DOWN}.weight", f"{HEAD}.weight"]))
        for blob in blobs:
            self.assertEqual(blob["sha256"], hashlib.sha256(Path(blob["path"]).read_bytes()).hexdigest())

    def test_a_record_is_never_overwritten(self) -> None:
        self.run_check(model_tensors(), model_tensors())
        with self.assertRaisesRegex(check.CheckError, "never overwritten"):
            self.run_check(model_tensors(), model_tensors())

    def test_main_exits_one_on_fail_and_two_when_it_cannot_compare(self) -> None:
        own = model_tensors()
        gs = own[GATE]["global_scale"]
        own[GATE]["global_scale"] = (gs[0], gs[1], flip(gs[2], 0))
        cache = self.root / "own.safetensors"
        cache.write_bytes(own_file(own))
        manifest = write_store(self.root / "ollama", reference_blobs(model_tensors()))
        arguments = ["--model", MODEL, "--root", str(self.root), "--cache-file", str(cache), "--ollama-manifest", str(manifest)]
        original = check.machines.identify
        check.machines.identify = lambda: IDENTITY
        try:
            with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(check.main(arguments), 1)
            self.assertIn("fail: 2 nvfp4 tensors", out.getvalue())
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(check.main([*arguments[:-1], str(self.root / "missing")]), 2)
            self.assertIn("is missing", err.getvalue())
        finally:
            check.machines.identify = original


if __name__ == "__main__":
    unittest.main()
