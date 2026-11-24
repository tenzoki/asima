"""The CPU check of spec C5.8: asirl's nvfp4 tensors of a model against the
reference file, block for block.

    bench/.venv/bin/python -B -m bench.tools.nvfp4_check --model qwen3.5-9b
    make nvfp4-check MODEL=qwen3.5-9b

The design is step 26 of the companion plan
`261116-1028-plan-asirl-quantisation-cache-and-caller-gguf-v1.md`. Spec C5.8:
"in each tensor at least 99.97 percent of the blocks of 16 carry the
reference's block scale and all 16 of its codes, and every global scale is
bit-equal to the reference's. The reference file is read by the check only,
never by the shipped runtime." This tool is that check, and nothing of the
runtime reads what it reads or writes. It runs on the CPU with numpy over the
two files and needs no GPU and no model run.

The two files
-------------

asirl's file is the quantised MLX file the runtime built into its cache
(`runtime/src/cache.rs`): `<cache dir>/<model>-<weights>-<12 hex>.safetensors`,
the 12 hex the start of the SHA-256 of the published shards. The tool takes
the one file of that pattern in `build/asirl-cache/` (`--cache-dir`), and
refuses none or several; `--cache-file` names one directly. Building it is
the runtime's business (`asirl::model::mlx_cached_file`), never this tool's.

The reference file is the one Ollama runs for the model's tag
(`[models.ollama]` of `bench/models.toml`), NVIDIA ModelOpt output that
Ollama stores as one safetensors blob per tensor, read in place through its
manifest in `$OLLAMA_MODELS` or `~/.ollama/models` with `bench/mlx/gen.py`'s
lookup (`ollama_layers`, `checked_blob`: every blob compared is checked
against its digest before it is read). `--ollama-manifest` names a manifest
directly. Nothing is fetched and nothing in Ollama's store is written.

The names line up: asirl's tensor `X.weight` (uint32, eight 4-bit codes per
word, first element lowest), `X.scales` (one e4m3 byte per block of 16) and
`X.global_scale` (float32) are the reference blob `X.weight`'s tensors
`X.weight`, `X.weight.scale` and `X.weight.global_scale`, in the same layout
(`mx.quantize`'s). An nvfp4 tensor is one that carries a global scale, on
either side.

What is compared
----------------

For every nvfp4 tensor: per block of 16, the scale byte and the 8 code bytes.
A block is identical when its scale and all 16 codes are, byte for byte (so
a code of -0 against +0 counts as different). The global scale is compared
bit for bit. The tensor's figures: `blocks`, `block_identical` (the share of
identical blocks), `scale_identical` (the share of identical scale bytes) and
`global_scale_equal`, with both global scales as float32 bit patterns.

The summary: `minimum`, the smallest `block_identical` of any tensor; `mean`,
the share of identical blocks over all blocks of all nvfp4 tensors (the
weighting of `de439e7`'s 0.999949); `tensor_mean`, the unweighted mean of the
tensors' shares; and `global_scales_equal` against `tensors`. The verdict is
`pass` when every tensor reaches the floor 0.9997 and every global scale is
equal, else `fail`. A tensor whose name the other file lacks, or whose shape
or type differs, is a `fail` that names it, and its figures are not computed.

The mxfp8 tensors (scales without a global scale) are compared too, the codes
and the scales byte for byte, and reported without a verdict: whether they
are byte-equal is the open question of analysis `261115-1928-…`, not a
criterion of C5.8. A name or shape of theirs the reference lacks is still a
`fail` that names it, and so is a tensor the reference holds as nvfp4 that
asirl's file does not (found from the blobs' headers, which are read without
hashing the blobs, since their data is not compared).

The record
----------

`bench/results/nvfp4-check/<model>/<session id>.json`, one per run, never
overwritten:

    {
      "schema": 1, "kind": "nvfp4_check", "date", "session": {"id"},
      "machine": the machine's identity (bench/harness/machine.py),
      "model", "weights", "floor": 0.9997,
      "files": {
        "cache": {"path", "bytes", "sha256", "stamp"},
        "reference": {"manifest", "manifest_sha256", "tag",
                      "blobs": [{"name", "path", "sha256"}]}
      },
      "tensors": [{"name", "blocks", "identical_blocks", "block_identical", "scale_identical",
                   "global_scale_equal", "global_scale", "reference_global_scale"}],
      "tensor_count", "minimum", "mean", "tensor_mean", "global_scales_equal",
      "mxfp8": {"tensors": [{"name", "codes_equal", "scales_equal"}],
                "byte_equal", "count"},
      "failures": ["..."],
      "verdict": "pass" | "fail"
    }

The tool exits 0 on `pass`, 1 on `fail` (the record is written either way)
and 2 when it could not compare at all (a file missing, a blob that does not
hash to its digest), which writes no record.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from bench.harness import machine as machines
from bench.harness import manifest as manifests
from bench.harness.adapters.mlx_gen import ollama_manifest_path
from bench.harness.frozen import sha256_of
from bench.harness.protocol import iso_date, session_id
from bench.mlx.gen import RunnerError, blob_path, checked_blob, ollama_layers

SCHEMA = 1
KIND = "nvfp4_check"
# Spec C5.8 and its `## Decisions made`: the share of identical blocks every
# tensor reaches.
FLOOR = 0.9997
# The weights whose nvfp4 tensors C5.8 concerns: ModelOpt's rule as the
# harness rung `nvfp4mo_mxfp8` reproduces it, the 9B's MLX routing entry.
WEIGHTS = "nvfp4mo_mxfp8"
DEFAULT_MANIFEST = Path("bench/models.toml")
DEFAULT_CACHE_DIR = Path("build/asirl-cache")
RESULTS = Path("bench/results/nvfp4-check")

# An nvfp4 block is 16 elements: one scale byte and 8 code bytes.
NVFP4_BLOCK_CODE_BYTES = 8
# asirl's suffixes and the reference's for the same tensor `X`.
OWN_WEIGHT, OWN_SCALES, OWN_GLOBAL = ".weight", ".scales", ".global_scale"
REF_SCALE, REF_GLOBAL = ".scale", ".global_scale"


class CheckError(RuntimeError):
    """The check could not compare: a file is missing, unreadable or not what it claims."""


# --- safetensors, read in place --------------------------------------------------


@dataclass(frozen=True)
class Tensor:
    dtype: str
    shape: tuple[int, ...]
    start: int
    end: int


class SafeTensors:
    """The header of a safetensors file and its tensors' bytes, read on demand."""

    def __init__(self, path: Path) -> None:
        self.path = path
        try:
            with open(path, "rb") as file:
                raw = file.read(8)
                if len(raw) != 8:
                    raise CheckError(f"{path} is shorter than a safetensors header")
                (length,) = struct.unpack("<Q", raw)
                header = json.loads(file.read(length))
        except (OSError, json.JSONDecodeError, UnicodeDecodeError) as error:
            raise CheckError(f"{path} is not a readable safetensors file: {error}") from error
        self.metadata: dict[str, str] = header.pop("__metadata__", {}) or {}
        self.data_start = 8 + length
        self.tensors = {
            name: Tensor(entry["dtype"], tuple(entry["shape"]), entry["data_offsets"][0], entry["data_offsets"][1])
            for name, entry in header.items()
        }

    def bytes_of(self, name: str) -> np.ndarray:
        tensor = self.tensors[name]
        with open(self.path, "rb") as file:
            file.seek(self.data_start + tensor.start)
            data = file.read(tensor.end - tensor.start)
        if len(data) != tensor.end - tensor.start:
            raise CheckError(f"{self.path}: {name} is cut short")
        return np.frombuffer(data, np.uint8)


# --- the comparison ----------------------------------------------------------------


def global_scale_bits(data: np.ndarray) -> str:
    """A float32 global scale as its bit pattern, `0x` and eight hex digits."""
    return f"0x{int(data.view('<u4')[0]):08x}"


def mismatch(own: Tensor, reference: Tensor) -> str | None:
    if own.dtype != reference.dtype or own.shape != reference.shape:
        return f"{own.dtype} {list(own.shape)} against the reference's {reference.dtype} {list(reference.shape)}"
    return None


def compare_nvfp4(name: str, own: SafeTensors, reference: SafeTensors) -> tuple[dict | None, list[str]]:
    """The figures of the nvfp4 tensor `name` (without `.weight`), or None
    and the failures that kept them from being computed."""
    pairs = (
        (name + OWN_WEIGHT, name + OWN_WEIGHT),
        (name + OWN_SCALES, name + OWN_WEIGHT + REF_SCALE),
        (name + OWN_GLOBAL, name + OWN_WEIGHT + REF_GLOBAL),
    )
    failures = []
    for own_name, ref_name in pairs:
        if own_name not in own.tensors:
            failures.append(f"{own_name}: asirl's file lacks it")
        elif ref_name not in reference.tensors:
            failures.append(f"{own_name}: the reference lacks {ref_name}")
        else:
            different = mismatch(own.tensors[own_name], reference.tensors[ref_name])
            if different:
                failures.append(f"{own_name}: {different}")
    if failures:
        return None, failures
    (weight, ref_weight), (scales, ref_scales), (gs, ref_gs) = pairs
    scale_count = int(np.prod(own.tensors[scales].shape))
    codes = own.bytes_of(weight).reshape(scale_count, NVFP4_BLOCK_CODE_BYTES)
    ref_codes = reference.bytes_of(ref_weight).reshape(scale_count, NVFP4_BLOCK_CODE_BYTES)
    scale_equal = own.bytes_of(scales) == reference.bytes_of(ref_scales)
    block_equal = scale_equal & np.all(codes == ref_codes, axis=-1)
    own_gs, reference_gs = own.bytes_of(gs), reference.bytes_of(ref_gs)
    figures = {
        "name": name + OWN_WEIGHT,
        "blocks": scale_count,
        "identical_blocks": int(np.count_nonzero(block_equal)),
        "block_identical": float(np.mean(block_equal)) if scale_count else 1.0,
        "scale_identical": float(np.mean(scale_equal)) if scale_count else 1.0,
        "global_scale_equal": bool(np.array_equal(own_gs, reference_gs)),
        "global_scale": global_scale_bits(own_gs),
        "reference_global_scale": global_scale_bits(reference_gs),
    }
    return figures, []


def compare_mxfp8(name: str, own: SafeTensors, reference: SafeTensors) -> tuple[dict | None, list[str]]:
    """Byte equality of the mxfp8 tensor `name` (without `.weight`), reported
    without a verdict; a name or shape the reference lacks is still named."""
    pairs = ((name + OWN_WEIGHT, name + OWN_WEIGHT), (name + OWN_SCALES, name + OWN_WEIGHT + REF_SCALE))
    for own_name, ref_name in pairs:
        if own_name not in own.tensors:
            return None, [f"{own_name}: asirl's file lacks it"]
        if ref_name not in reference.tensors:
            return None, [f"{own_name}: the reference lacks {ref_name}"]
        different = mismatch(own.tensors[own_name], reference.tensors[ref_name])
        if different:
            return None, [f"{own_name}: {different}"]
    (weight, ref_weight), (scales, ref_scales) = pairs
    return {
        "name": name + OWN_WEIGHT,
        "codes_equal": bool(np.array_equal(own.bytes_of(weight), reference.bytes_of(ref_weight))),
        "scales_equal": bool(np.array_equal(own.bytes_of(scales), reference.bytes_of(ref_scales))),
    }, []


def base_names(own: SafeTensors) -> tuple[list[str], list[str]]:
    """asirl's nvfp4 and mxfp8 tensors, by the name before `.weight`: a
    quantised tensor has `.scales`, an nvfp4 one also `.global_scale`."""
    quantised = sorted(name[: -len(OWN_SCALES)] for name in own.tensors if name.endswith(OWN_SCALES))
    nvfp4 = [name for name in quantised if name + OWN_GLOBAL in own.tensors]
    mxfp8 = [name for name in quantised if name + OWN_GLOBAL not in own.tensors]
    return nvfp4, mxfp8


def compare(own: SafeTensors, references: Mapping[str, SafeTensors], other_nvfp4: Sequence[str] = ()) -> dict:
    """The record's figures: asirl's file against the reference blobs, by
    tensor name (`references` maps a blob's tensor name, `X.weight`, to it;
    `other_nvfp4` names the reference's nvfp4 tensors outside it)."""
    nvfp4, mxfp8 = base_names(own)
    failures: list[str] = [
        f"{name}: an nvfp4 tensor of the reference that asirl's file does not quantise" for name in other_nvfp4
    ]
    tensors: list[dict] = []
    for name in nvfp4:
        reference = references.get(name + OWN_WEIGHT)
        if reference is None:
            failures.append(f"{name + OWN_WEIGHT}: the reference has no tensor of this name")
            continue
        figures, found = compare_nvfp4(name, own, reference)
        failures.extend(found)
        if figures is not None:
            tensors.append(figures)
    for name in mxfp8:
        reference = references.get(name + OWN_WEIGHT)
        if reference is not None and name + OWN_WEIGHT + REF_GLOBAL in reference.tensors:
            failures.append(f"{name + OWN_WEIGHT}: nvfp4 in the reference, without a global scale in asirl's file")
    for figures in tensors:
        if figures["block_identical"] < FLOOR:
            failures.append(f"{figures['name']}: {figures['block_identical']:.6f} of its blocks identical, below the floor {FLOOR}")
        if not figures["global_scale_equal"]:
            failures.append(
                f"{figures['name']}: global scale {figures['global_scale']} against the reference's {figures['reference_global_scale']}"
            )
    mxfp8_tensors: list[dict] = []
    for name in mxfp8:
        reference = references.get(name + OWN_WEIGHT)
        if reference is None:
            failures.append(f"{name + OWN_WEIGHT}: the reference has no tensor of this name")
            continue
        figures, found = compare_mxfp8(name, own, reference)
        failures.extend(found)
        if figures is not None:
            mxfp8_tensors.append(figures)
    blocks = sum(figures["blocks"] for figures in tensors)
    identical = sum(figures["identical_blocks"] for figures in tensors)
    if not tensors:
        failures.append("no nvfp4 tensor was compared")
    return {
        "tensors": tensors,
        "tensor_count": len(tensors),
        "minimum": min((figures["block_identical"] for figures in tensors), default=None),
        "mean": identical / blocks if blocks else None,
        "tensor_mean": sum(figures["block_identical"] for figures in tensors) / len(tensors) if tensors else None,
        "global_scales_equal": sum(1 for figures in tensors if figures["global_scale_equal"]),
        "mxfp8": {
            "tensors": mxfp8_tensors,
            "count": len(mxfp8_tensors),
            "byte_equal": sum(1 for figures in mxfp8_tensors if figures["codes_equal"] and figures["scales_equal"]),
        },
        "failures": failures,
        "verdict": "fail" if failures else "pass",
    }


# --- the two files -----------------------------------------------------------------


def cache_file(cache_dir: Path, model: str, weights: str) -> Path:
    """The one cached file of the model and weights in the cache directory
    (`runtime/src/cache.rs`: `<model>-<weights>-<12 hex>.safetensors`)."""
    pattern = f"{model}-{weights}-*.safetensors"
    found = sorted(path for path in cache_dir.glob(pattern) if path.is_file())
    if not found:
        raise CheckError(
            f"{cache_dir} holds no file {pattern}; build it through the runtime (asirl::model::mlx_cached_file) first"
        )
    if len(found) > 1:
        raise CheckError(f"{cache_dir} holds {len(found)} files {pattern} ({', '.join(p.name for p in found)}); name one with --cache-file")
    return found[0]


@dataclass(frozen=True)
class Reference:
    """The reference blobs of the tensors asirl's file quantises, by tensor
    name, each checked against its digest; what the record lists of them;
    and the reference's nvfp4 tensors asirl's file does not quantise."""

    blobs: dict[str, SafeTensors]
    listed: list[dict]
    other_nvfp4: list[str]


def reference_blobs(manifest_path: Path, own: SafeTensors) -> Reference:
    try:
        blobs, layers, _ = ollama_layers(manifest_path)
    except (OSError, json.JSONDecodeError, KeyError, RunnerError) as error:
        raise CheckError(f"{manifest_path}: {error}") from error
    nvfp4, mxfp8 = base_names(own)
    wanted = {name + OWN_WEIGHT for name in nvfp4 + mxfp8}
    references: dict[str, SafeTensors] = {}
    listed: list[dict] = []
    other_nvfp4: list[str] = []
    for name in sorted(layers):
        try:
            if name not in wanted:
                # Only the header is read, to find an nvfp4 tensor asirl's
                # file misses; its data is not compared, so it is not hashed.
                path = blob_path_of(blobs, layers[name])
                if name + REF_GLOBAL in SafeTensors(path).tensors:
                    other_nvfp4.append(name)
                continue
            path = checked_blob(blobs, layers[name])
        except (OSError, RunnerError) as error:
            raise CheckError(str(error)) from error
        blob = SafeTensors(path)
        if name not in blob.tensors:
            raise CheckError(f"{path}: the blob of {name} holds no tensor of that name")
        references[name] = blob
        listed.append({"name": name, "path": str(path), "sha256": path.name[len("sha256-"):]})
    return Reference(references, listed, other_nvfp4)


def blob_path_of(blobs: Path, layer: Mapping[str, Any]) -> Path:
    path = blob_path(blobs, layer)
    if not path.is_file():
        raise CheckError(f"{path} is missing from Ollama's store")
    return path


# --- the run -----------------------------------------------------------------------


def check(
    root: Path,
    model: str,
    *,
    manifest_path: Path | None = None,
    cache_path: Path | None = None,
    weights: str = WEIGHTS,
    started: datetime | None = None,
    identify: Callable[[], machines.Identity] | None = None,
    log: Callable[[str], None] = lambda line: print(line, file=sys.stderr, flush=True),
) -> tuple[Path, dict]:
    """Compare, write the record under `root`, and return its path and content."""
    started = started or datetime.now(timezone.utc)
    if manifest_path is None:
        try:
            entry = manifests.load(root / DEFAULT_MANIFEST).model(model)
        except manifests.ManifestError as error:
            raise CheckError(str(error)) from error
        if "ollama" not in entry:
            raise CheckError(f"{model} has no [models.ollama] table in {DEFAULT_MANIFEST}; it has no reference file")
        tag = entry["ollama"]["tag"]
        manifest_path = ollama_manifest_path(entry["ollama"])
    else:
        tag = None
    if not manifest_path.is_file():
        raise CheckError(f"{manifest_path} is missing; Ollama's store holds no manifest for {tag or 'the reference'}")
    cache_path = cache_path or cache_file(root / DEFAULT_CACHE_DIR, model, weights)
    log(f"asirl's file {cache_path}")
    own = SafeTensors(cache_path)
    log(f"reference {manifest_path}: checking the blobs against their digests")
    reference = reference_blobs(manifest_path, own)
    log(f"comparing {len(reference.blobs)} tensors")
    figures = compare(own, reference.blobs, reference.other_nvfp4)
    log(f"hashing {cache_path.name}")
    record = {
        "schema": SCHEMA,
        "kind": KIND,
        "date": iso_date(started),
        "session": {"id": session_id(started)},
        "machine": (identify or machines.identify)().as_record(),
        "model": model,
        "weights": weights,
        "floor": FLOOR,
        "files": {
            "cache": {
                "path": relative(cache_path, root),
                "bytes": cache_path.stat().st_size,
                "sha256": sha256_of(cache_path),
                "stamp": own.metadata,
            },
            "reference": {
                "manifest": str(manifest_path),
                "manifest_sha256": sha256_of(manifest_path),
                "tag": tag,
                "blobs": reference.listed,
            },
        },
        **figures,
    }
    directory = root / RESULTS / model
    directory.mkdir(parents=True, exist_ok=True)
    record_path = directory / f"{record['session']['id']}.json"
    if record_path.exists():
        raise CheckError(f"{record_path} exists; a record is never overwritten")
    record_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record_path, record


def relative(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path)


def main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -B -m bench.tools.nvfp4_check",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--model", required=True, help="the model of bench/models.toml, for example qwen3.5-9b")
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="the repository root (default: the working directory)")
    parser.add_argument("--cache-file", type=Path, help="asirl's cached file (default: the one of the cache layout in build/asirl-cache/)")
    parser.add_argument("--ollama-manifest", type=Path, help="the reference's Ollama manifest (default: the model's tag in Ollama's store)")
    parser.add_argument("--weights", default=WEIGHTS, help=f"the weights of the cached file (default: {WEIGHTS})")
    options = parser.parse_args(arguments)
    root = options.root.resolve()
    try:
        record_path, record = check(
            root, options.model, manifest_path=options.ollama_manifest, cache_path=options.cache_file, weights=options.weights
        )
    except (CheckError, machines.MachineError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(
        f"{record['verdict']}: {record['tensor_count']} nvfp4 tensors, minimum {record['minimum']}, mean {record['mean']}, "
        f"{record['global_scales_equal']} of {record['tensor_count']} global scales equal; "
        f"mxfp8 byte-equal {record['mxfp8']['byte_equal']} of {record['mxfp8']['count']}"
    )
    for failure in record["failures"]:
        print(f"  {failure}")
    print(f"record {relative(record_path, root)}")
    return 0 if record["verdict"] == "pass" else 1


if __name__ == "__main__":
    sys.exit(main())
