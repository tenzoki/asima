"""MLX runner for the generation part (plan step 17): one generative model
through mlx-lm, in process on the GPU, for the measurement harness.

    bench/.venv/bin/python -B -m bench.mlx.gen --rung-dir bench/vendor/mlx/<dir>-<rung> --rung <rung> --published-dir models/<dir> ...
    bench/.venv/bin/python -B -m bench.mlx.gen --ollama-manifest ~/.ollama/models/manifests/registry.ollama.ai/library/<name>/<tag> ...
    bench/.venv/bin/python -B -m bench.mlx.gen --prepare --rung <rung> --source-dir models/<dir> --rung-dir bench/vendor/mlx/<dir>-<rung> --staging-dir bench/vendor/mlx/staging/<dir>

The harness adapter `bench/harness/adapters/mlx_gen.py` starts this program
as its child, one process per model and configuration, with the model loaded
once, and drives it over standard input and output with one JSON object per
line, the wire shape of `bench/ort-go`, `bench/llamacpp` and `bench/mlx/enc.py`:

    {"op": "load"}                           -> {"ok": true, "seconds": s}
    {"op": "info"}                           -> {"ok": true, "version": "<mlx>", "settings": {...}, "details": {...}, "model_files": [path, ...]}
    {"op": "run", "requests": [...]}         -> {"ok": true, "seconds": s, "outcomes": [{"id", "prompt_tokens", "generated_tokens", "stop_cause", "details"}, ...]}
    {"op": "first_piece", "requests": [...]} -> {"ok": true, "seconds": [s, ...]}
    {"op": "render", "requests": [...]}      -> {"ok": true, "prompts": [{"id", "tokens", "ids", "text"}, ...]}
    {"op": "scores", "sequences": [[id, ...], ...]} -> {"ok": true, "tokens": [[id, ...], ...]}
    {"op": "exit"}                           -> the process ends

A request is {"id", "messages": [{"role", "content"}, ...], "template_vars":
{...}, "max_tokens", "temperature"}. "run" takes every request in turn and
times the loop in this process from the first request to the last token.
A failure reports {"ok": false, "error": "..."} for the whole operation.

The ladder (`--prepare`). A rung is a directory `mlx_lm.convert` writes from
the published files under `--source-dir`, named `<dir>-<rung>` under
`bench/vendor/mlx/` (git-ignored), the smallest weights first:

    q4_g64   affine quantisation, 4 bits, group size 64, of every linear and
             embedding layer (the package's default scheme; about 4.5 bits
             per weight with the bf16 scale and bias of each group)
    (nvfp4_mxfp8, nvfp4s_mxfp8, nvfp4mo_mxfp8 and nvfp4_g16, about 5.6,
             5.6, 5.6 and 5.8 bits per weight on the 9B model: below)
    q8_g64   affine quantisation, 8 bits, group size 64 (about 8.5 bits per weight)
    bf16     the published 16-bit precision, every weight as the publisher
             stored it, in the package's own file layout

so that the rungs stand beside llama.cpp's q4_k_m, q8_0 and bf16. Every
other parameter (norms, the convolution of the 9B model's linear attention)
stays in bf16. Two more rungs reproduce the scheme of the file Ollama runs
for the 9B model (layer plan `261115-1524-…`, step 1; discussion
`261114-2125-…`, C2), with the per-tensor global scale of nvfp4 that the
package's quantiser does not write:

    nvfp4_g16    every linear layer in nvfp4 (group size 16, e4m3 scales,
                 one float32 global scale per tensor); the embeddings stay
                 bf16, because they are not a linear layer
    nvfp4_mxfp8  Ollama's mixed recipe as its file of the 9B model holds it
                 (read on 2026-11-15): mxfp8 (group size 32) on the head,
                 the embeddings and the four projections of every
                 full-attention layer; nvfp4 with a global scale on the
                 three MLP projections of every layer and on in_proj_qkv,
                 in_proj_z and out_proj of every linear-attention layer;
                 in_proj_a and in_proj_b of the linear attention in bf16
    nvfp4s_mxfp8 the layers and schemes of nvfp4_mxfp8, with each nvfp4
                 block scale chosen by an error search instead of from the
                 block's amax (below)
    nvfp4mo_mxfp8 the layers and schemes of nvfp4_mxfp8, with every nvfp4
                 tensor quantised as NVIDIA ModelOpt quantised the
                 reference file's, the global scale shared across the
                 fused pairs included (below)

Such a rung is built from the package's load of the published files cast to
bf16, quantised through `quantize_model` with a per-layer predicate that
returns each layer's parameters, after which every nvfp4 layer is quantised
again from its bf16 weight W through `mx.quantize(W, mode="nvfp4",
global_scale=amax)` with amax = max |W| in float32, the convention of MLX
0.32.4's kernels (`fp_quantized.h`: the dequantised group scale is
multiplied by amax / (448 * 6)). The arrays are written beside the weights
as `<layer>.global_scale`, holding that factor amax / 2688 as one float32,
the form and the name Ollama's file carries after this program's renaming,
so one loading path serves both: `ScaledQuantizedLinear` multiplies the
layer's output by it. The package's `load` refuses such a rung (the extra
arrays fail its strict load), so `load_scaled_rung` builds it as the
package builds a quantised model and wraps the scaled layers.

The searched block scales (`nvfp4_searched`; discussion `261115-1705-…`,
C20, C21, C24). Ollama's 9B file is NVIDIA ModelOpt output, whose nvfp4
block scales were picked by a per-block error search; `mx.quantize` always
maps a block's amax to the top fp4 code and cannot reach a scale above
amax / 6. The rung nvfp4s_mxfp8 therefore computes its nvfp4 tensors itself
with MLX's element-wise operations: with the global scale gs = amax / 2688,
each block of 16 tries the e4m3 scales from eight steps below to eight
steps above the round-to-nearest-even e4m3 of blockamax / 6 / gs, rounds
w / (s * gs) to fp4 with the bounds of MLX's `fp4_e2m1`, and keeps the
scale of the smallest squared error, the lowest on a tie; the float32
order of that arithmetic is the reference file's (`nvfp4_searched`). The
codes and scales are written in `mx.quantize`'s layout with the global
scale, so the rung loads as the other nvfp4 rungs do.

ModelOpt's realisation (`nvfp4_modelopt`, `modelopt_amaxes`; analysis
`261115-1928-…`). The reference file's global scale is not each tensor's
own for the smaller member of every fused pair: ModelOpt at fbcdc16c2
shares the larger global amax G of gate_proj and up_proj of a layer before
its block-scale search, and that of in_proj_qkv and in_proj_z of a
linear-attention layer only at export. The rung nvfp4mo_mxfp8 does the
same: every nvfp4 block scale is searched over all 126 positive finite
e4m3 values (ModelOpt's candidate set, the error and the tie rule above)
at gs = G_search * float32(1 / 2688), G_search the pair's G for gate/up and
the tensor's own otherwise; the export then casts each scale against the
written G, s' = e4m3 of clamp(((G_search * (s / 448)) / 6 * 448) / (G / 6),
2^-9, 448) in float32 rounded half up (the file takes the upper value on
an exact midpoint), and requantises the codes as fp4 of w / (s' * gs);
where G_search equals G the cast returns s. A fused member whose partner
is no nvfp4 layer stops the build. A layer the
mixed recipe does not name, or a layer with a bias under a global scale,
stops the build rather than being quantised by a guess.

A rung is written to `<rung-dir>.partial` and renamed when
complete, so an interrupted build leaves no half rung under the final name;
a built rung is never rebuilt, and `conversion.json` beside the weights
names the source files with size and SHA-256, the quantisation and the
package versions. The build checks the free space first and stops below
`MINIMUM_FREE_GIB`. A source directory that holds `tekken.json` beside
`tokenizer.json` (the 14B model) is staged under `--staging-dir` with every
file linked but `tekken.json`, for the reason `bench/tools/build_llamacpp.sh`
states: with it present, transformers 5 answers `AutoTokenizer` with its
mistral-common backend, whose ids differ from `tokenizer.json`'s on every
prompt (step 11's finding); without it the package reads `tokenizer.json`,
the manifest's and the reference's tokenizer file.

The file Ollama runs for the 9B model (`--ollama-manifest`), established on
2026-11-11 against mlx 0.32.4 and mlx-lm 0.32.2. Ollama stores the model as
one safetensors blob per tensor under `~/.ollama/models/blobs/`, named in
its manifest, in the layout its own MLX runner reads: the quantised tensors
are MLX's packed arrays (`weight` as uint32, `weight.scale` as uint8;
`mxfp8` with groups of 32 for `lm_head`, the embeddings and the attention
projections of the eight full-attention layers, `nvfp4` with groups of 16
and one float32 `weight.global_scale` per tensor for the other 168 linear
layers, as `hf_quant_config.json` of NVIDIA's ModelOpt names them), and the
rest is bf16 under the publisher's tensor names. `mlx_lm.load` refuses the
set as it lies (its ModelOpt branch accepts the algorithm `NVFP4` alone,
not `MIXED_PRECISION`, and the tensors lie in 788 files under names the
loader does not glob), so this program loads it itself: every tensor blob
is checked against its digest and read in place with `mx.load`, nothing is
copied; `weight.scale` is renamed to `scales` and `weight.global_scale` to
`global_scale`; the model is built from the package's own `qwen3_5` class
and sanitised as the package sanitises the published checkpoint; each
quantised layer becomes the package's quantised layer with the mode, bits
and group size `mlx_lm.utils.infer_quant_config` reads off the arrays, and a
layer with a global scale multiplies its output by it, because the package's
quantised matmul carries no per-tensor scale (`ScaledQuantizedLinear`).
Dequantising a tensor this way reproduces the published bf16 weight within
the quantisation error (down_proj of layer 0: relative RMS error 0.081 at
nvfp4; q_proj of layer 3 and the embeddings: 0.027 at mxfp8; read on
2026-11-11), which fixes the convention of the global scale. The stand-in
serves "scores" and refuses "run", "first_piece" and "render": it is
measured, never timed.

The prompt is rendered as the reference rendered it (`bench/tools/reference/
generation.py`): the chat template the package's tokenizer holds, which is
the publisher's `chat_template.jinja` (the record states whether it equals
the published file), applied with `add_generation_prompt` and the request's
`template_vars`, and the text tokenised without added special tokens,
because the template places them. The decode loop is `mlx_lm.generate.
generate_step` with `max_tokens`, which yields tokens without testing for an
end token, a greedy sampler (the token with the highest score, the lowest id
on an exact tie) and a logits processor that puts -infinity on every end
token of the model (the tokenizer's end-of-sequence ids, those of
`config.json` and of `generation_config.json`); the loop therefore yields
exactly `max_tokens` tokens, the stop cause is always the limit, and the
count is this program's own (the report's token rule, part (c)). A request
whose prompt plus `max_tokens` exceeds `--ctx` is refused, never shortened.
The prompt is fed in chunks of `--prefill` tokens, as the package's
`prefill_step_size`, with a new cache per request. "run" times the loop
over every request from the first rendering to the last token, the
rendering inside the clock, because prompt construction is part of the
work (the report, part (c)). "first_piece" repeats the loop per request
only until the first token whose streamed piece is a non-empty string and
reports the seconds from the start of the request, the rendering included.

"scores" serves the agreement measurement: each sequence is the token ids of
a reference prompt followed by the reference continuation; the model is run
over it in chunks of `--score-batch` tokens with its own cache, the scores
of every position of every chunk are read, and the most likely token after
every position (argmax over the whole vocabulary in the model's output type,
the lowest id on an exact tie, nothing excluded) is returned. The package's
models return the scores of every position of the input they are given, so
the figures of every rung are measured (plan step 17 asked whether they do).
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import platform
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

PROGRAM = "bench/mlx/gen.py"

KIND_GENERATE = "generate"
STOP_LIMIT = "limit"

# The rungs: the package's quantisation arguments, or none for the published
# precision. The keys are the configuration names of the adapter.
RUNGS: dict[str, dict[str, Any]] = {
    "q4_g64": {"quantize": True, "bits": 4, "group_size": 64, "mode": "affine"},
    "nvfp4_mxfp8": {"quantize": True, "recipe": "ollama-mixed", "global_scale": True},
    "nvfp4s_mxfp8": {"quantize": True, "recipe": "ollama-mixed", "global_scale": True, "block_scales": "searched"},
    "nvfp4mo_mxfp8": {"quantize": True, "recipe": "ollama-mixed", "global_scale": True, "block_scales": "modelopt"},
    "nvfp4_g16": {"quantize": True, "recipe": "nvfp4-uniform", "global_scale": True},
    "q8_g64": {"quantize": True, "bits": 8, "group_size": 64, "mode": "affine"},
    "bf16": {"quantize": False},
}

# The two schemes of the recipes (module header) and the encoder constant of
# nvfp4's global scale in MLX's kernels: F8E4M3_MAX * F4E2M1_MAX.
NVFP4 = {"group_size": 16, "bits": 4, "mode": "nvfp4"}
MXFP8 = {"group_size": 32, "bits": 8, "mode": "mxfp8"}
NVFP4_SCALE_RANGE = 448.0 * 6.0
GLOBAL_SCALE_KEY = "global_scale"

# The searched block scales of nvfp4 (module header): the largest finite
# positive e4m3 bit pattern (448), the fp4 (e2m1) magnitudes by code and the
# rounding bounds of MLX's `fp4_e2m1` (`fp4.h:16-31`) as (bound, inclusive),
# and how many e4m3 steps the search tries on either side of amax / 6.
E4M3_LARGEST_CODE = 0x7E
FP4_MAGNITUDES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
FP4_BOUNDS = ((0.25, False), (0.75, True), (1.25, False), (1.75, True), (2.5, False), (3.5, True), (5.0, False))
FP4_SIGN = 0x8
SEARCH_STEPS = 8
BLOCK_SCALES_AMAX = "amax"
BLOCK_SCALES_SEARCHED = "searched"
BLOCK_SCALES_MODELOPT = "modelopt"

# ModelOpt's fused groups of the 9B file (module header, analysis `261115-1928-…`):
# the pair whose global amax is shared before the block-scale search, and the
# pair whose global amax is shared only at export, each by the last two parts
# of a module's path; the lower clamp of the export's e4m3 cast (the smallest
# positive e4m3 value).
SHARED_BEFORE_SEARCH = ("mlp.gate_proj", "mlp.up_proj")
SHARED_AT_EXPORT = ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z")
E4M3_SMALLEST = 2.0**-9
E4M3_LARGEST = 448.0

# Ollama's mixed recipe by the last two parts of a module's path (module header).
MIXED_NVFP4 = ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj", "linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj")
MIXED_FULL_ATTENTION = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj")
MIXED_BF16 = ("linear_attn.in_proj_a", "linear_attn.in_proj_b")
FULL_ATTENTION = "full_attention"
RUNG_DTYPE = "bfloat16"
CONVERSION_FILE = "conversion.json"
PARTIAL_SUFFIX = ".partial"
MINIMUM_FREE_GIB = 30
GIB = 1 << 30
WEIGHT_GLOB = "model*.safetensors"
TEMPLATE_FILE = "chat_template.jinja"
TEKKEN_FILE = "tekken.json"
TOKENIZER_FILE = "tokenizer.json"

# Ollama's store: the media types of the manifest layers this program reads.
OLLAMA_TENSOR = "application/vnd.ollama.image.tensor"
OLLAMA_JSON = "application/vnd.ollama.image.json"
OLLAMA_CONFIG = "config.json"
OLLAMA_QUANT_CONFIG = "hf_quant_config.json"
SCALE_SUFFIX = ".weight.scale"
GLOBAL_SCALE_SUFFIX = ".weight.global_scale"


class RunnerError(RuntimeError):
    """What the runner reports as {"ok": false, "error": ...}."""


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def log(message: str) -> None:
    """Progress for a human, on stderr; stdout carries the protocol alone."""
    print(f"{PROGRAM}: {message}", file=sys.stderr, flush=True)


# --- The ladder ------------------------------------------------------------------


def stage(source_dir: Path, staging_dir: Path) -> Path:
    """The directory the package converts from: the original, or a linked
    copy without tekken.json (module header)."""
    if not ((source_dir / TEKKEN_FILE).is_file() and (source_dir / TOKENIZER_FILE).is_file()):
        return source_dir
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True)
    for entry in sorted(source_dir.iterdir()):
        if entry.name == TEKKEN_FILE:
            continue
        os.symlink(entry.resolve(), staging_dir / entry.name)
    log(f"{source_dir.name}: staged under {staging_dir} without {TEKKEN_FILE}, so that the package reads {TOKENIZER_FILE}")
    return staging_dir


def source_files(source_dir: Path) -> list[dict]:
    """The published weight files with size and SHA-256."""
    found = []
    for path in sorted(source_dir.glob(WEIGHT_GLOB)):
        log(f"hashing {path.name}")
        found.append({"path": str(path), "size": path.stat().st_size, "sha256": sha256_of(path)})
    if not found:
        raise RunnerError(f"{source_dir} holds no {WEIGHT_GLOB}")
    return found


def require_free_space(directory: Path) -> int:
    directory.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(directory).free
    if free < MINIMUM_FREE_GIB * GIB:
        raise RunnerError(f"{free / GIB:.1f} GiB free under {directory}, below the {MINIMUM_FREE_GIB} GiB the build keeps")
    return free


def prepare(rung: str, source_dir: Path, rung_dir: Path, staging_dir: Path) -> dict:
    """Build the rung where it is missing and return its conversion record."""
    record_path = rung_dir / CONVERSION_FILE
    if record_path.is_file():
        return json.loads(record_path.read_text(encoding="utf-8"))
    if rung_dir.exists():
        raise RunnerError(f"{rung_dir} exists without {CONVERSION_FILE}; remove it to build the rung again")
    scheme = RUNGS[rung]
    partial = rung_dir.with_name(rung_dir.name + PARTIAL_SUFFIX)
    if partial.exists():
        shutil.rmtree(partial)
    free = require_free_space(rung_dir.parent)
    sources = source_files(source_dir)
    converted_from = stage(source_dir, staging_dir)
    import mlx_lm
    from mlx_lm.convert import convert

    started = time.perf_counter()
    log(f"building {rung_dir.name} ({free / GIB:.0f} GiB free)")
    # The package prints its progress on stdout, which carries the protocol.
    with contextlib.redirect_stdout(sys.stderr):
        if "recipe" in scheme:
            quantisation = quantise_with_global_scales(converted_from, partial, scheme["recipe"], scheme.get("block_scales", BLOCK_SCALES_AMAX))
        else:
            convert(
                hf_path=str(converted_from),
                mlx_path=str(partial),
                quantize=bool(scheme["quantize"]),
                q_group_size=scheme.get("group_size"),
                q_bits=scheme.get("bits"),
                q_mode=scheme.get("mode", "affine"),
                dtype=RUNG_DTYPE,
            )
            quantisation = {k: v for k, v in scheme.items() if k != "quantize"} if scheme["quantize"] else None
    seconds = time.perf_counter() - started
    weights = sorted(partial.glob(WEIGHT_GLOB))
    record = {
        "schema": 1,
        "rung": rung,
        "quantisation": quantisation,
        "dtype": RUNG_DTYPE,
        "source": sources,
        "converted_from": str(converted_from),
        "staged_without": TEKKEN_FILE if converted_from != source_dir else None,
        "weight_files": [path.name for path in weights],
        "bytes": sum(path.stat().st_size for path in weights),
        "mlx": mx.__version__,
        "mlx_lm": mlx_lm.__version__,
        "build_seconds": seconds,
        "written": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (partial / CONVERSION_FILE).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    os.rename(partial, rung_dir)
    log(f"built {rung_dir.name}: {record['bytes'] / GIB:.1f} GiB in {seconds:.0f} s")
    return record


# --- The rungs with a global scale ----------------------------------------------------


def layer_types(config: dict) -> list[str]:
    types = config.get("text_config", {}).get("layer_types") or config.get("layer_types")
    if not isinstance(types, list):
        raise RunnerError("config.json names no layer_types; the mixed recipe needs them to find the full-attention layers")
    return types


def recipe_parameters(recipe: str, config: dict):
    """The predicate of a recipe: a module's path and the module to the
    quantisation parameters of that layer, or False for a layer that stays
    bf16 (module header). Raises `RunnerError` for a module the recipe does
    not name."""
    if recipe == "nvfp4-uniform":
        def uniform(path: str, module: nn.Module):
            return dict(NVFP4) if isinstance(module, nn.Linear) else False

        return uniform
    if recipe != "ollama-mixed":
        raise RunnerError(f"unknown recipe {recipe!r}")
    types = layer_types(config)

    def mixed(path: str, module: nn.Module):
        if path.endswith("embed_tokens") or path.endswith("lm_head"):
            return dict(MXFP8)
        parts = path.split(".")
        tail = ".".join(parts[-2:])
        index = next((int(parts[i + 1]) for i, part in enumerate(parts[:-1]) if part == "layers" and parts[i + 1].isdigit()), None)
        if index is not None and tail in MIXED_FULL_ATTENTION and types[index] == FULL_ATTENTION:
            return dict(MXFP8)
        if index is not None and tail in MIXED_NVFP4:
            return dict(NVFP4)
        if index is not None and tail in MIXED_BF16:
            return False
        raise RunnerError(f"the mixed recipe names no scheme for {path} ({type(module).__name__})")

    return mixed


def module_at(model: nn.Module, path: str) -> tuple[Any, str]:
    """The parent of the module at `path` and the module's own name."""
    parent: Any = model
    parts = path.split(".")
    for part in parts[:-1]:
        parent = parent[int(part)] if isinstance(parent, list) else parent[part]
    return parent, parts[-1]


def fp4_codes(scaled: mx.array) -> tuple[mx.array, mx.array]:
    """The fp4 (e2m1) code of every element, round to nearest with the bounds
    of MLX's `fp4_e2m1`, and its value: (codes as uint8 with the sign in bit
    3, values as float32)."""
    magnitude = mx.abs(scaled)
    code = mx.zeros(scaled.shape, dtype=mx.uint8)
    for bound, inclusive in FP4_BOUNDS:
        code = code + ((magnitude >= bound) if inclusive else (magnitude > bound)).astype(mx.uint8)
    value = mx.take(mx.array(FP4_MAGNITUDES, dtype=mx.float32), code)
    negative = scaled < 0
    return mx.where(negative, code + FP4_SIGN, code), mx.where(negative, -value, value)


def nvfp4_searched(weight: mx.array) -> tuple[mx.array, mx.array, mx.array]:
    """nvfp4 of a 2-D weight with each block scale chosen by an error search
    (module header, discussion `261115-1705-…`, C24): returns the packed codes
    (uint32, eight nibbles each, the first element in the lowest nibble), the
    block scales as e4m3 bit patterns (uint8) and the float32 global scale
    amax / 2688, the layout `mx.quantize` writes plus the global scale.

    Per block of 16 the candidates are the e4m3 values from SEARCH_STEPS
    steps below to SEARCH_STEPS steps above the round-to-nearest-even e4m3
    of blockamax / 6 / gs, gs = amax / 2688 the global scale, positive and
    at most 448; the codes at a candidate s are fp4 of w / (s * gs), its
    error sum((q * s * gs - w)^2), and the candidate of the smallest error
    wins, on an exact tie the lowest (the first tried).

    The float32 arithmetic is the reference file's, as measured against
    Ollama's blobs: gs = amax * float32(1 / 2688), which equals the global
    scale of every one of its nvfp4 tensors whose global scale follows the
    bf16 amax, and the codes from w / (s * gs), which reproduce its codes
    at its own scales; the algebraically equal w * (2688 / amax) / s flips
    elements that lie on a rounding bound (layer 20 gate_proj: 1.4 % of
    the blocks)."""
    w = nvfp4_blocks(weight)
    amax = weight_amax(weight)
    global_scale = nvfp4_global_scale(amax)
    centre = mx.to_fp8(mx.max(mx.abs(w), axis=-1) / 6 / global_scale).astype(mx.int32)
    mx.eval(global_scale, centre)
    scale_index, codes = search_block_scales(w, global_scale, (centre + step for step in range(-SEARCH_STEPS, SEARCH_STEPS + 1)))
    packed, scales = pack_nvfp4(codes, scale_index)
    return packed, scales, global_scale


def nvfp4_blocks(weight: mx.array) -> mx.array:
    """A 2-D weight as float32 blocks of the nvfp4 group size: (rows, blocks, 16)."""
    if weight.ndim != 2 or weight.shape[-1] % NVFP4["group_size"] != 0:
        raise RunnerError(f"a weight of shape {tuple(weight.shape)} is no matrix of whole nvfp4 groups of {NVFP4['group_size']}")
    rows, columns = weight.shape
    return weight.astype(mx.float32).reshape(rows, columns // NVFP4["group_size"], NVFP4["group_size"])


def weight_amax(weight: mx.array) -> mx.array:
    """max |W| of a weight in float32; an all-zero weight has none."""
    amax = mx.max(mx.abs(weight.astype(mx.float32)))
    if amax.item() == 0:
        raise RunnerError("an all-zero weight has no global scale")
    return amax


def nvfp4_global_scale(amax: mx.array) -> mx.array:
    """The global scale of a global amax in the reference file's float32
    order: amax * float32(1 / 2688)."""
    return amax * mx.array(1 / NVFP4_SCALE_RANGE, dtype=mx.float32)


def e4m3_table() -> mx.array:
    """The non-negative finite e4m3 values by code, 0 to 448, as float32."""
    return mx.from_fp8(mx.arange(E4M3_LARGEST_CODE + 1).astype(mx.uint8), dtype=mx.float32)


def search_block_scales(w: mx.array, global_scale: mx.array, candidates) -> tuple[mx.array, mx.array]:
    """The block scale of the smallest squared error per block of `w`
    (rows, blocks, 16) at `global_scale`, among the e4m3 codes `candidates`
    yields in turn (each an int or an int32 array of the blocks' shape; a
    code outside 1 to 126 is skipped for that block). The codes at a
    candidate s are fp4 of w / (s * gs), its error sum((q * s * gs - w)^2)
    in float32; a later candidate wins only by a strictly smaller error, so
    on an exact tie the first tried stays. Returns the chosen code per block
    (int32) and the fp4 codes at it (uint8, the sign in bit 3)."""
    e4m3 = e4m3_table()
    blocks = w.shape[:-1]
    best_error = mx.full(blocks, mx.inf, dtype=mx.float32)
    best_scale = mx.zeros(blocks, dtype=mx.int32)
    best_codes = mx.zeros(w.shape, dtype=mx.uint8)
    for candidate in candidates:
        code = candidate.astype(mx.int32) if isinstance(candidate, mx.array) else mx.array(candidate, dtype=mx.int32)
        index = mx.broadcast_to(code, blocks)
        valid = (index >= 1) & (index <= E4M3_LARGEST_CODE)
        block_scale = mx.take(e4m3, mx.clip(index, 1, E4M3_LARGEST_CODE))[..., None] * global_scale
        codes, values = fp4_codes(w / block_scale)
        error = mx.sum(mx.square(values * block_scale - w), axis=-1)
        better = valid & (error < best_error)
        best_error = mx.where(better, error, best_error)
        best_scale = mx.where(better, index, best_scale)
        best_codes = mx.where(better[..., None], codes, best_codes)
        mx.eval(best_error, best_scale, best_codes)
    return best_scale, best_codes


def pack_nvfp4(codes: mx.array, scale_index: mx.array) -> tuple[mx.array, mx.array]:
    """fp4 codes (rows, blocks, 16) and block scale codes (rows, blocks) in
    `mx.quantize`'s layout: uint32 of eight nibbles, the first element in
    the lowest, and the scales as uint8 e4m3 bit patterns."""
    rows = codes.shape[0]
    nibbles = codes.reshape(rows, -1, 8).astype(mx.uint32)
    packed = mx.sum(mx.left_shift(nibbles, mx.arange(0, 32, 4).astype(mx.uint32)), axis=-1).astype(mx.uint32)
    scales = scale_index.astype(mx.uint8)
    mx.eval(packed, scales)
    return packed, scales


def e4m3_round_half_up(x: mx.array) -> mx.array:
    """The e4m3 code of the value nearest x, the upper on an exact midpoint,
    for 0 <= x <= 448 in float32 (the midpoints of e4m3 values are exact in
    float32, so the comparison is exact)."""
    e4m3 = e4m3_table()
    midpoints = (e4m3[:-1] + e4m3[1:]) / 2
    mx.eval(midpoints)
    index = mx.zeros(x.shape, dtype=mx.int32)
    for k in range(midpoints.shape[0]):
        index = index + (x >= midpoints[k]).astype(mx.int32)
    return index


def nvfp4_modelopt(weight: mx.array, sweep_amax: mx.array, export_amax: mx.array) -> tuple[mx.array, mx.array, mx.array]:
    """nvfp4 of a 2-D weight as NVIDIA ModelOpt at fbcdc16c2 writes it
    (module header; analysis `261115-1928-…`): the block scales searched
    over all 126 positive finite e4m3 values against the global scale of
    `sweep_amax`, then cast at export against `export_amax`,
    s' = e4m3 (round half up) of clamp(((G_sweep * (s / 448)) / 6 * 448) /
    (G_export / 6), 2^-9, 448) in float32, and the codes requantised as
    fp4 of w / (s' * gs_export). Where the two amaxes are equal the cast
    returns s. Returns the packed codes, the block scales and the float32
    global scale of `export_amax`, the layout of `nvfp4_searched`."""
    w = nvfp4_blocks(weight)
    sweep_scale = nvfp4_global_scale(sweep_amax)
    export_scale = nvfp4_global_scale(export_amax)
    mx.eval(sweep_scale, export_scale)
    searched, _ = search_block_scales(w, sweep_scale, range(1, E4M3_LARGEST_CODE + 1))
    f32 = lambda value: mx.array(value, dtype=mx.float32)  # noqa: E731
    block_amax = sweep_amax * (mx.take(e4m3_table(), searched) / f32(E4M3_LARGEST))
    x = ((block_amax / f32(6)) * f32(E4M3_LARGEST)) / (export_amax / f32(6))
    scale_index = e4m3_round_half_up(mx.clip(x, f32(E4M3_SMALLEST), f32(E4M3_LARGEST)))
    codes, _ = fp4_codes(w / (mx.take(e4m3_table(), scale_index)[..., None] * export_scale))
    packed, scales = pack_nvfp4(codes, scale_index)
    return packed, scales, export_scale


def modelopt_amaxes(amaxes: dict[str, mx.array]) -> dict[str, tuple[mx.array, mx.array]]:
    """Per nvfp4 layer path, the global amax its block scales are searched
    against and the one it is exported with (analysis `261115-1928-…`):
    a member of SHARED_BEFORE_SEARCH takes the larger amax of its pair for
    both; a member of SHARED_AT_EXPORT searches at its own amax and is
    exported with the larger of its pair; every other layer takes its own
    for both. A fused member whose partner is not among `amaxes` stops the
    build."""
    chosen: dict[str, tuple[mx.array, mx.array]] = {}
    for path, own in amaxes.items():
        prefix, _, name = path.rpartition(".")
        parent, _, owner = prefix.rpartition(".")
        tail = f"{owner}.{name}"
        group = next((g for g in (SHARED_BEFORE_SEARCH, SHARED_AT_EXPORT) if tail in g), None)
        if group is None:
            chosen[path] = (own, own)
            continue
        partner = f"{parent}.{group[1] if tail == group[0] else group[0]}"
        if partner not in amaxes:
            raise RunnerError(f"{path}: its fused partner {partner} is no nvfp4 layer of the rung")
        shared = mx.maximum(own, amaxes[partner])
        chosen[path] = (shared, shared) if group is SHARED_BEFORE_SEARCH else (own, shared)
    return chosen


def quantise_with_global_scales(source: Path, destination: Path, recipe: str, block_scales: str = BLOCK_SCALES_AMAX) -> dict:
    """Write a rung of the recipe to `destination` (module header) and return
    what its conversion record states about the quantisation. `block_scales`
    is BLOCK_SCALES_AMAX (each nvfp4 block scale from the block's amax,
    `mx.quantize`) or BLOCK_SCALES_SEARCHED (`nvfp4_searched`)."""
    if block_scales not in (BLOCK_SCALES_AMAX, BLOCK_SCALES_SEARCHED, BLOCK_SCALES_MODELOPT):
        raise RunnerError(f"unknown block scale choice {block_scales!r}")
    from mlx.utils import tree_map_with_path
    from mlx_lm.utils import load, quantize_model, save

    model, tokenizer, config = load(str(source), return_config=True, lazy=True)
    dtype = getattr(mx, RUNG_DTYPE)
    cast = getattr(model, "cast_predicate", lambda _: True)
    model.update(tree_map_with_path(lambda k, v: v.astype(dtype) if cast(k) and mx.issubdtype(v.dtype, mx.floating) else v, model.parameters()))
    choose = recipe_parameters(recipe, config)
    scaled: dict[str, mx.array] = {}
    layers: dict[str, int] = {}
    bf16_layers: list[str] = []

    def predicate(path: str, module: nn.Module):
        params = choose(path, module)
        if not params:
            bf16_layers.append(path)
            return False
        if module.weight.shape[-1] % params["group_size"] != 0:
            raise RunnerError(f"{path}: {module.weight.shape[-1]} input features are no multiple of the group size {params['group_size']}")
        if params["mode"] == NVFP4["mode"]:
            if not isinstance(module, nn.Linear) or "bias" in module:
                raise RunnerError(f"{path}: a global scale is applied to a linear layer without a bias only")
            scaled[path] = module.weight
        label = f"{params['mode']} g{params['group_size']}" + (" with a global scale" if params["mode"] == NVFP4["mode"] else "")
        layers[label] = layers.get(label, 0) + 1
        return params

    model, config = quantize_model(model, config, NVFP4["group_size"], NVFP4["bits"], mode=NVFP4["mode"], quant_predicate=predicate)
    started = time.perf_counter()
    if block_scales == BLOCK_SCALES_MODELOPT:
        amaxes = modelopt_amaxes({path: weight_amax(weight) for path, weight in scaled.items()})
    for number, (path, weight) in enumerate(scaled.items(), start=1):
        if block_scales in (BLOCK_SCALES_SEARCHED, BLOCK_SCALES_MODELOPT):
            if block_scales == BLOCK_SCALES_SEARCHED:
                packed, scales, global_scale = nvfp4_searched(weight)
            else:
                packed, scales, global_scale = nvfp4_modelopt(weight, *amaxes[path])
            if number % 24 == 0:
                log(f"searched the block scales of {number} of {len(scaled)} nvfp4 tensors in {time.perf_counter() - started:.0f} s")
        else:
            amax = mx.max(mx.abs(weight.astype(mx.float32)))
            packed, scales = mx.quantize(weight, NVFP4["group_size"], NVFP4["bits"], mode=NVFP4["mode"], global_scale=amax)
            global_scale = (amax / NVFP4_SCALE_RANGE).astype(mx.float32)
        parent, name = module_at(model, path)
        layer = parent[name]
        layer.weight, layer.scales = packed, scales
        setattr(parent, name, ScaledQuantizedLinear(layer, global_scale))
    nvfp4_seconds = time.perf_counter() - started
    save(destination, source, model, tokenizer, config)
    quantisation = {
        "recipe": recipe,
        "layers": layers,
        "bf16_layers": len(bf16_layers),
        "global_scale": (
            "per nvfp4 tensor amax = max |W| of the bf16 weight in float32"
            + (", passed to mx.quantize as global_scale" if block_scales == BLOCK_SCALES_AMAX else "")
            + f"; written as <layer>.{GLOBAL_SCALE_KEY} = "
            + (f"amax / {NVFP4_SCALE_RANGE:g}" if block_scales == BLOCK_SCALES_AMAX else f"amax * float32(1 / {NVFP4_SCALE_RANGE:g})")
            + " in float32, the factor the layer's output is multiplied by"
        ),
        "source_dtype": RUNG_DTYPE,
    }
    if block_scales == BLOCK_SCALES_SEARCHED:
        quantisation["block_scales"] = (
            f"searched per block of {NVFP4['group_size']}: gs = amax * float32(1 / {NVFP4_SCALE_RANGE:g}), the written global scale; the e4m3 values "
            f"from {SEARCH_STEPS} steps below to {SEARCH_STEPS} steps above the round-to-nearest-even e4m3 of blockamax / 6 / gs, positive and at "
            "most 448; codes fp4 (e2m1) round to nearest of w / (s * gs) with the bounds of MLX's fp4_e2m1; the s of the smallest "
            "sum((q * s * gs - w)^2) in float32, on an exact tie the lowest; the mxfp8 layers through mx.quantize (discussion 261115-1705, C24)"
        )
        quantisation["block_scale_search_seconds"] = nvfp4_seconds
    if block_scales == BLOCK_SCALES_MODELOPT:
        quantisation["global_scale"] = (
            f"per nvfp4 tensor G = max |W| of the bf16 weight in float32; for {' and '.join(SHARED_BEFORE_SEARCH)} of a layer, and for "
            f"{' and '.join(SHARED_AT_EXPORT)} of a layer, the larger G of the pair; written as <layer>.{GLOBAL_SCALE_KEY} = "
            f"G * float32(1 / {NVFP4_SCALE_RANGE:g}) in float32, the factor the layer's output is multiplied by"
        )
        quantisation["block_scales"] = (
            f"NVIDIA ModelOpt fbcdc16c2 reproduced (analysis 261115-1928): per block of {NVFP4['group_size']} all {E4M3_LARGEST_CODE} positive "
            "finite e4m3 values s, codes fp4 (e2m1) round to nearest of w / (s * gs) with the bounds of MLX's fp4_e2m1, the s of the smallest "
            "sum((q * s * gs - w)^2) in float32, on an exact tie the lowest; the search runs at gs = G_search * float32(1 / 2688) with "
            f"G_search the shared G for {' and '.join(SHARED_BEFORE_SEARCH)} and the tensor's own G otherwise; then the export cast against "
            "the written G: s' = e4m3 round half up of clamp(((G_search * (s / 448)) / 6 * 448) / (G / 6), 2^-9, 448) in float32, and the "
            "codes requantised as fp4 of w / (s' * gs); the mxfp8 layers through mx.quantize"
        )
        quantisation["block_scale_search_seconds"] = nvfp4_seconds
    return quantisation


def load_scaled_rung(directory: Path) -> tuple[nn.Module, Any, dict]:
    """A rung with global scales, built as the package builds a quantised
    model, with every layer that carries a global scale wrapped (module
    header). Returns the model, the tokenizer and the config."""
    from mlx_lm.utils import _get_classes, load_config, load_tokenizer

    config = load_config(directory)
    weights: dict[str, mx.array] = {}
    for path in sorted(directory.glob(WEIGHT_GLOB)):
        weights.update(mx.load(str(path)))
    model_class, args_class = _get_classes(config)
    model = model_class(args_class.from_dict(config))
    weights = model.sanitize(weights)
    per_layer = config.get("quantization")
    if not isinstance(per_layer, dict):
        raise RunnerError(f"{directory}/config.json names no quantization")
    quantised: list[str] = []

    def predicate(path: str, module: nn.Module):
        params = per_layer.get(path)
        if not isinstance(params, dict) or f"{path}.scales" not in weights:
            return False
        quantised.append(path)
        return params

    nn.quantize(model, class_predicate=predicate)
    scaled = wrap_scaled_layers(model, quantised, weights)
    if scaled == 0:
        raise RunnerError(f"{directory} holds no {GLOBAL_SCALE_KEY}; it is not a rung with global scales")
    model.load_weights(list(weights.items()), strict=True)
    tokenizer = load_tokenizer(directory, eos_token_ids=config.get("eos_token_id", None))
    return model, tokenizer, config


# --- Ollama's store --------------------------------------------------------------


class ScaledQuantizedLinear(nn.QuantizedLinear):
    """A quantised linear layer whose output is multiplied by the tensor's
    float32 global scale, which the nvfp4 tensors of Ollama's file carry and
    the package's quantised matmul does not take."""

    def __init__(self, source: nn.QuantizedLinear, global_scale: mx.array) -> None:
        nn.Module.__init__(self)
        self.group_size, self.bits, self.mode = source.group_size, source.bits, source.mode
        self.weight, self.scales = source.weight, source.scales
        self.global_scale = global_scale
        self.freeze()

    def __call__(self, x: mx.array) -> mx.array:
        return super().__call__(x) * self.global_scale


def wrap_scaled_layers(model: nn.Module, quantised, weights: dict[str, mx.array]) -> int:
    """Replace every quantised layer whose global scale `weights` holds by a
    `ScaledQuantizedLinear`; returns how many were replaced."""
    scaled = 0
    for path in quantised:
        key = f"{path}.{GLOBAL_SCALE_KEY}"
        if key not in weights:
            continue
        parent, name = module_at(model, path)
        setattr(parent, name, ScaledQuantizedLinear(parent[name], weights[key]))
        scaled += 1
    return scaled


def ollama_layers(manifest_path: Path) -> tuple[Path, dict[str, dict], dict[str, dict]]:
    """The blob directory, the tensor layers by name and the JSON layers by name."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    blobs = manifest_path.parents[4] / "blobs"
    tensors, jsons = {}, {}
    for layer in manifest.get("layers", []):
        if layer.get("mediaType") == OLLAMA_TENSOR:
            tensors[layer["name"]] = layer
        elif layer.get("mediaType") == OLLAMA_JSON:
            jsons[layer["name"]] = layer
    if not tensors or OLLAMA_CONFIG not in jsons:
        raise RunnerError(f"{manifest_path} names {len(tensors)} tensor layers and no {OLLAMA_CONFIG}")
    return blobs, tensors, jsons


def blob_path(blobs: Path, layer: dict) -> Path:
    digest = str(layer["digest"])
    return blobs / f"sha256-{digest[len('sha256:'):] if digest.startswith('sha256:') else digest}"


def checked_blob(blobs: Path, layer: dict) -> Path:
    path = blob_path(blobs, layer)
    if not path.is_file():
        raise RunnerError(f"{path} is missing from Ollama's store")
    if path.stat().st_size != layer["size"]:
        raise RunnerError(f"{path} has {path.stat().st_size} bytes; the manifest records {layer['size']}")
    if sha256_of(path) != path.name[len("sha256-"):]:
        raise RunnerError(f"{path} does not hash to its digest")
    return path


def load_ollama_store(manifest_path: Path) -> tuple[nn.Module, dict, dict]:
    """Build the model from Ollama's blobs, read in place (module header).
    Returns the model, the config and what the record says about the load."""
    from mlx_lm.utils import _get_classes, infer_quant_config

    blobs, tensors, jsons = ollama_layers(manifest_path)
    config = json.loads(checked_blob(blobs, jsons[OLLAMA_CONFIG]).read_text(encoding="utf-8"))
    quant_config = None
    if OLLAMA_QUANT_CONFIG in jsons:
        quant_config = json.loads(checked_blob(blobs, jsons[OLLAMA_QUANT_CONFIG]).read_text(encoding="utf-8"))
    weights: dict[str, mx.array] = {}
    tensor_bytes = 0
    log(f"checking and mapping {len(tensors)} tensor blobs")
    for name in sorted(tensors):
        layer = tensors[name]
        path = checked_blob(blobs, layer)
        tensor_bytes += layer["size"]
        for key, value in mx.load(str(path), format="safetensors").items():
            if key.endswith(SCALE_SUFFIX):
                key = key[: -len(SCALE_SUFFIX)] + ".scales"
            elif key.endswith(GLOBAL_SCALE_SUFFIX):
                key = key[: -len(GLOBAL_SCALE_SUFFIX)] + ".global_scale"
            weights[key] = value
    model_class, args_class = _get_classes(config)
    model = model_class(args_class.from_dict(config))
    weights = model.sanitize(weights)
    quantised: dict[str, dict] = {}

    def predicate(path: str, module: nn.Module):
        if not hasattr(module, "to_quantized") or f"{path}.scales" not in weights:
            return False
        params = infer_quant_config(path, module, weights)
        quantised[path] = dict(params)
        return params

    nn.quantize(model, class_predicate=predicate)
    scaled = wrap_scaled_layers(model, quantised, weights)
    for path in quantised:
        if f"{path}.{GLOBAL_SCALE_KEY}" in weights:
            quantised[path]["global_scale"] = True
    model.load_weights(list(weights.items()), strict=True)
    modes: dict[str, int] = {}
    for params in quantised.values():
        label = f"{params['mode']} g{params['group_size']}" + (" with a global scale" if params.get("global_scale") else "")
        modes[label] = modes.get(label, 0) + 1
    details = {
        "manifest": str(manifest_path),
        "tensor_blobs": len(tensors),
        "tensor_bytes": tensor_bytes,
        "json_blobs": sorted(jsons),
        "blobs_checked": "every tensor blob by size against the manifest and by SHA-256 against its digest, before it is read in place",
        "quantised_layers": modes,
        "layers_with_global_scale": scaled,
        "quant_config": None if quant_config is None else {
            "quant_algo": (quant_config.get("quantization") or quant_config).get("quant_algo"),
            "producer": quant_config.get("producer"),
        },
        "loaded_through": "this program; mlx_lm.load refuses the set as it lies (module header)",
    }
    return model, config, details


# --- The engine --------------------------------------------------------------------


def end_token_ids(tokenizer: Any, config: dict, directory: Path | None) -> list[int]:
    """Every end token of the model: the tokenizer's, config.json's and
    generation_config.json's."""
    ids = set(tokenizer.eos_token_ids)
    sources: list[Any] = [config.get("eos_token_id"), config.get("text_config", {}).get("eos_token_id")]
    if directory is not None and (directory / "generation_config.json").is_file():
        sources.append(json.loads((directory / "generation_config.json").read_text(encoding="utf-8")).get("eos_token_id"))
    for value in sources:
        if isinstance(value, int):
            ids.add(value)
        elif isinstance(value, list):
            ids.update(int(v) for v in value)
    return sorted(ids)


class Engine:
    def __init__(self, options: argparse.Namespace) -> None:
        self.o = options
        self.stand_in = options.ollama_manifest is not None
        self.tokenizer = None
        self.conversion = None
        started = time.perf_counter()
        if self.stand_in:
            self.model, self.config, self.store = load_ollama_store(Path(options.ollama_manifest))
            self.directory = None
            self.model_files = [str(Path(options.ollama_manifest))]
        else:
            from mlx_lm.utils import load

            self.directory = Path(options.rung_dir)
            self.conversion = json.loads((self.directory / CONVERSION_FILE).read_text(encoding="utf-8"))
            if RUNGS[options.rung].get("global_scale"):
                self.model, self.tokenizer, self.config = load_scaled_rung(self.directory)
            else:
                self.model, self.tokenizer, self.config = load(str(self.directory), return_config=True)
            self.store = None
            self.model_files = [str(path) for path in sorted(self.directory.glob(WEIGHT_GLOB))]
        mx.eval(self.model.parameters())
        self.load_seconds = time.perf_counter() - started

        self.end_ids: list[int] = []
        self.bias: mx.array | None = None
        if self.tokenizer is not None:
            self.hf = self.tokenizer._tokenizer
            self.end_ids = end_token_ids(self.tokenizer, self.config, self.directory)
            if not self.end_ids:
                raise RunnerError("the model names no end token to exclude")
            self.template = self.hf.chat_template if isinstance(self.hf.chat_template, str) else None
            if self.template is None:
                raise RunnerError("the tokenizer holds no chat template")

    # --- Prompts ----------------------------------------------------------------

    def render(self, request: dict) -> tuple[str, list[int]]:
        if self.tokenizer is None:
            raise RunnerError("the stand-in for Ollama's file is measured, never timed: it renders no prompt")
        text = self.tokenizer.apply_chat_template(
            [dict(message) for message in request["messages"]],
            add_generation_prompt=True,
            tokenize=False,
            **dict(request.get("template_vars", {})),
        )
        ids = list(self.hf.encode(text, add_special_tokens=False))
        if len(ids) + int(request["max_tokens"]) > self.o.ctx:
            raise RunnerError(
                f"{request['id']}: {len(ids)} prompt tokens plus {request['max_tokens']} generated exceed the context of {self.o.ctx}; refused, not shortened"
            )
        return text, ids

    def _processor(self, tokens: mx.array, logits: mx.array) -> mx.array:
        if self.bias is None:
            bias = mx.zeros((logits.shape[-1],), dtype=logits.dtype)
            for token in self.end_ids:
                bias[token] = -mx.inf
            self.bias = bias
        return logits + self.bias

    def _generate(self, ids: list[int], max_tokens: int):
        from mlx_lm.generate import generate_step

        return generate_step(
            mx.array(ids, dtype=mx.int32),
            self.model,
            max_tokens=max_tokens,
            logits_processors=[self._processor],
            prefill_step_size=self.o.prefill,
        )

    # --- The operations ----------------------------------------------------------

    def run(self, requests: Sequence[dict]) -> dict:
        # Prompt construction is part of the work (the report, part (c)), so
        # the template is rendered inside the clock, as llama.cpp's runner does.
        outcomes = []
        started = time.perf_counter()
        for request in requests:
            text, ids = self.render(request)
            generated = [token for token, _ in self._generate(ids, int(request["max_tokens"]))]
            outcomes.append((request, text, ids, generated))
        seconds = time.perf_counter() - started
        entries = []
        for request, text, ids, generated in outcomes:
            if len(generated) != int(request["max_tokens"]):
                raise RunnerError(f"{request['id']}: {len(generated)} tokens yielded for max_tokens {request['max_tokens']}")
            entries.append({
                "id": request["id"],
                "prompt_tokens": len(ids),
                "generated_tokens": len(generated),
                "stop_cause": STOP_LIMIT,
                "details": {
                    "generated_bytes": len(self.hf.decode(generated).encode("utf-8")),
                    "prompt_characters": len(text),
                    "end_tokens_in_output": sum(1 for token in generated if token in self.end_ids),
                },
            })
        return {"seconds": seconds, "outcomes": entries}

    def first_piece(self, requests: Sequence[dict]) -> dict:
        seconds = []
        detokenizer = self.tokenizer.detokenizer
        for request in requests:
            detokenizer.reset()
            started = time.perf_counter()
            _, ids = self.render(request)
            elapsed = None
            for token, _ in self._generate(ids, int(request["max_tokens"])):
                detokenizer.add_token(token)
                if detokenizer.last_segment:
                    elapsed = time.perf_counter() - started
                    break
            if elapsed is None:
                raise RunnerError(f"{request['id']}: no token of the generation decoded to a non-empty piece")
            seconds.append(elapsed)
            mx.clear_cache()
        return {"seconds": seconds}

    def rendered(self, requests: Sequence[dict]) -> dict:
        prompts = []
        for request in requests:
            text, ids = self.render(request)
            prompts.append({"id": request["id"], "tokens": len(ids), "ids": ids, "text": text})
        return {"prompts": prompts}

    def scores(self, sequences: Sequence[Sequence[int]]) -> dict:
        from mlx_lm.models.cache import make_prompt_cache

        tokens = []
        for sequence in sequences:
            if len(sequence) > self.o.ctx:
                raise RunnerError(f"a sequence of {len(sequence)} ids exceeds the context of {self.o.ctx}")
            cache = make_prompt_cache(self.model)
            ids = mx.array(list(sequence), dtype=mx.int32)
            found: list[int] = []
            for start in range(0, len(sequence), self.o.score_batch):
                logits = self.model(ids[start : start + self.o.score_batch][None], cache=cache)
                found.extend(int(token) for token in mx.argmax(logits[0], axis=-1).tolist())
            tokens.append(found)
            mx.clear_cache()
        return {"tokens": tokens}

    # --- What the record keeps -----------------------------------------------------

    def info(self) -> dict:
        import mlx_lm
        import tokenizers
        import transformers

        o = self.o
        settings: dict[str, Any] = {
            "kind": KIND_GENERATE,
            "device": str(mx.default_device()),
            "context": o.ctx,
            "context_rule": "the smallest power of two above the longest prompt plus max_tokens of either request set and the longest scored sequence; a request over it is refused, never shortened",
            "prefill_step_size": o.prefill,
            "prompt_feed": "the prompt in chunks of prefill_step_size tokens through mlx_lm.generate.generate_step, a new cache per request",
            "memory": "a new KV cache per request and per scored sequence; nothing is kept between them",
            "scores": {
                "chunk": o.score_batch,
                "read": "the model's output at every position of prompt and continuation, fed in chunks with the model's cache",
                "rule": "argmax over the whole vocabulary in the model's output type, the lowest id on an exact tie, no token excluded",
            },
        }
        details: dict[str, Any] = {
            "program": PROGRAM,
            "mlx_lm": mlx_lm.__version__,
            "transformers": transformers.__version__,
            "tokenizers": tokenizers.__version__,
            "python": platform.python_version(),
            "device_info": {key: value for key, value in mx.device_info().items() if isinstance(value, (str, int, float))},
            "parameters": sum(int(value.size) for _, value in tree_flatten(self.model.parameters())),
            "model_class": f"{type(self.model).__module__}.{type(self.model).__name__}",
        }
        if self.stand_in:
            settings.update({
                "rung": None,
                "quantisation": "Ollama's file as its store holds it: nvfp4 (group 16, e4m3 scales, one float32 scale per tensor applied to the layer's output) and mxfp8 (group 32, e8m0 scales) per tensor as hf_quant_config.json names them",
                "sampling": None,
                "token_rule": "the stand-in is measured, never timed",
                "template": None,
                "tokenizer": None,
            })
            details["ollama_store"] = self.store
            details["chat_template"] = None
        else:
            conversion = self.conversion or {}
            settings.update({
                "rung": conversion.get("rung"),
                "quantisation": conversion.get("quantisation") or f"none: the published precision, {conversion.get('dtype')}",
                "dtype": conversion.get("dtype"),
                "sampling": {
                    "rule": "greedy: the token with the highest score in the model's output type, the lowest id on an exact tie (mx.argmax)",
                    "temperature": 0,
                    "end_token_exclusion": "a logits processor puts -infinity on every end token of the model before the choice",
                    "end_tokens_excluded": [{"id": token, "piece": self.hf.convert_ids_to_tokens(token)} for token in self.end_ids],
                },
                "token_rule": "generate_step with max_tokens yields exactly max_tokens tokens and never tests for an end token; the stop cause is the limit, the count is this program's own",
                "template": {
                    "add_generation_prompt": True,
                    "chat_template_kwargs": "the request's template_vars",
                    "source": "the chat template the package's tokenizer holds, the publisher's chat_template.jinja copied into the rung by mlx_lm.convert, rendered by the tokenizer's own jinja engine (transformers)",
                    "special_tokens": "the rendered text is tokenised without added special tokens, because the template places them",
                },
                "tokenizer": f"{type(self.hf).__name__} from the rung's tokenizer.json; streaming pieces through {type(self.tokenizer.detokenizer).__name__}",
            })
            details["conversion"] = conversion
            details["chat_template_source"] = self.template
        return {"version": mx.__version__, "settings": settings, "details": details, "model_files": self.model_files}


# --- The command line and the loop ----------------------------------------------------


def parse_arguments(arguments: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="bench/.venv/bin/python -B -m bench.mlx.gen", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prepare", action="store_true", help="build the rung and exit")
    parser.add_argument("--rung", default=None, choices=tuple(RUNGS), help="the rung to build or serve")
    parser.add_argument("--source-dir", default=None, help="the published model directory (--prepare)")
    parser.add_argument("--staging-dir", default=None, help="where a linked copy without tekken.json is written (--prepare)")
    parser.add_argument("--rung-dir", default=None, help="the rung directory to build or serve")
    parser.add_argument("--ollama-manifest", default=None, help="serve Ollama's file: the manifest in its store")
    parser.add_argument("--ctx", type=int, default=16384, help="prompt plus generated tokens a request may take")
    parser.add_argument("--prefill", type=int, default=2048, help="prompt tokens per chunk")
    parser.add_argument("--score-batch", type=int, default=2048, help="tokens per chunk of a scored sequence")
    options = parser.parse_args(arguments)
    if options.prepare:
        if None in (options.rung, options.source_dir, options.rung_dir, options.staging_dir):
            parser.error("--prepare needs --rung, --source-dir, --rung-dir and --staging-dir")
    elif options.ollama_manifest is None and (options.rung_dir is None or options.rung is None):
        parser.error("serving needs --rung-dir with --rung, or --ollama-manifest")
    return options


def serve(options: argparse.Namespace, stdin=sys.stdin, stdout=sys.stdout) -> int:
    engine: Engine | None = None
    for line in stdin:
        line = line.strip()
        if not line:
            continue
        try:
            command = json.loads(line)
            op = command.get("op")
            if op == "exit":
                return 0
            if op == "load":
                if engine is not None:
                    raise RunnerError("load called twice")
                engine = Engine(options)
                reply: dict[str, Any] = {"seconds": engine.load_seconds}
            elif engine is None:
                raise RunnerError(f"{op} called before load")
            elif op == "info":
                reply = engine.info()
            elif op == "run":
                reply = engine.run(command["requests"])
            elif op == "first_piece":
                reply = engine.first_piece(command["requests"])
            elif op == "render":
                reply = engine.rendered(command["requests"])
            elif op == "scores":
                reply = engine.scores(command["sequences"])
            else:
                raise RunnerError(f"unknown op {op!r}")
            reply["ok"] = True
        except Exception as error:  # the adapter reads the message; nothing else may reach stdout
            reply = {"ok": False, "error": f"{type(error).__name__}: {' '.join(str(error).split())[:1000]}"}
        stdout.write(json.dumps(reply, ensure_ascii=False, allow_nan=False) + "\n")
        stdout.flush()
    return 0


def main(arguments: Sequence[str] | None = None) -> int:
    for key, value in (
        ("HF_HUB_OFFLINE", "1"),
        ("TRANSFORMERS_OFFLINE", "1"),
        ("HF_HUB_DISABLE_TELEMETRY", "1"),
        ("HF_HUB_DISABLE_PROGRESS_BARS", "1"),
        ("TOKENIZERS_PARALLELISM", "false"),
        ("TRANSFORMERS_VERBOSITY", "error"),
    ):
        os.environ.setdefault(key, value)
    os.environ.setdefault("HF_HOME", str(Path("bench/vendor/hf-home").resolve()))
    options = parse_arguments(arguments)
    if options.prepare:
        try:
            prepare(options.rung, Path(options.source_dir), Path(options.rung_dir), Path(options.staging_dir))
        except RunnerError as error:
            log(str(error))
            return 1
        return 0
    return serve(options)


if __name__ == "__main__":
    sys.exit(main())
