# Analysis: how ModelOpt chose the nvfp4 global scale of the 56 Qwen3.5-9B tensors that do not follow their own amax

**Date:** 2026-11-15 19:28
**Type:** Failure Investigation (forensic reconstruction of a quantiser's rule from its output), with a Feasibility finding for the next rung
**Status:** Complete
**Requested by:** orchestrator
**Cross-references:** `261115-1705-own-quantisation-library-routines-or-rust-reimplementation.md` (C20, C21, C24, C25), commit `3e390f9` (rung `nvfp4s_mxfp8`, `bench/mlx/gen.py` `nvfp4_searched`, `quantise_with_global_scales`), `bench/results/closeness/qwen3.5-9b/20261115T174231Z-*.json`, `261109-1521-spec-apple-silicon-inference-runtime-v1.md` (C5), `261109-1644-plan-apple-silicon-inference-runtime-v1.md`

## Question

In Ollama's Qwen3.5-9B MLX file (NVIDIA ModelOpt output), 112 of the 168 nvfp4 tensors store a global scale equal to amax(bf16 W) · float32(1/2688). The other 56 differ by thousands to millions of ULPs. Which tensors are they? What rule produced their global scale, block scales and codes? Does reproducing that rule move the weights closer to bf16? Can the next rung reproduce it from the published weights alone?

## Scope

- The 168 nvfp4 tensors of the Ollama blobs, read in place through manifest `~/.ollama/models/manifests/registry.ollama.ai/library/qwen3.5/9b`, against the bf16 source `models/qwen3.5-9b/`. Two mxfp8 tensors were checked as a control.
- ModelOpt public source at the producer's commit `fbcdc16c2d67ca6db3f33b2848e923600f7012c7` (2026-08-18). That is the `gfbcdc16c2` in `hf_quant_config.json` `producer.version` `0.47.0.dev75+gfbcdc16c2.d20260818`. Main at `9047bbd4` (2026-11-15) was read only for comparison.
- CPU-only numpy, `bench/.venv/bin/python -I`. No GPU, no benchmark, no `make` target. Scripts: `/Users/kai/.fusion-tmp/c73c0e62/modelopt/{lib,fns,survey,timing,codes,ties,l30,l30b,l30c,mx8}.py`. Outputs: `survey.json` and `timing-384-12.json` in the same directory.
- Project tree: HEAD `3e390f9290ebda5252a462d551f877fbd4488264` (2026-11-15T18:50:07+01:00), branch `main`. The tracking state against the remote was not read, because the brief forbids whole-tree git commands. Every claim about gen.py is as of this commit.

## Findings

### 1. The 56 tensors are the smaller member of every fused pair

All 56 tensors belong to a pair that a TensorRT-LLM style runtime fuses into one GEMM because both members read the same input:

| Fused group | Groups | Differing member is the one with the smaller amax |
|---|---|---|
| `mlp.gate_proj` + `mlp.up_proj` (all 32 layers) | 32 | `up_proj` 26×, `gate_proj` 6× |
| `linear_attn.in_proj_qkv` + `linear_attn.in_proj_z` (the 24 linear-attention / gated-delta layers) | 24 | `in_proj_z` 15×, `in_proj_qkv` 9× |
| `down_proj`, `out_proj` (single members) | n/a | 0 differ |

- **Rule, verified exactly:** in all 56 groups both members store gs = max(amax_a, amax_b) · float32(1/2688), bit-equal. There are no ties of amax inside a group, so each group has exactly one differing member. 56 = 32 + 24.
- **Ratio of shared to own amax:** min 1.0041, median 1.284, max 2.612 (layer 25 `up_proj`).
- **Share:** the 56 tensors hold 2 164 260 864 of 6 442 450 944 nvfp4 weight elements (33.6 %).
- **Why C20/C24 missed it:** the two check tensors (layer 0 `down_proj`, layer 20 `gate_proj`) are a single member and a group owner.
- The full attention projections (q/k/v/o of the 8 full-attention layers) are mxfp8 and carry no global scale.

Survey: `survey.py` → `survey.json`.

### 2. ModelOpt shares the global amax at two different points, and that changes the block scales

ModelOpt at `fbcdc16c2` unifies the weight global amax of a fused group in two places:

```mermaid
flowchart TD
  W[bf16 weight W] --> MC[max_calibrate: per-block and global amax per tensor]
  MC --> SH{name in SHARED_PATTERNS?<br/>q/k/v, gate/up, w1/w3}
  SH -- "yes: gate_proj, up_proj" --> U1[SharedWeightGlobalAmaxState.populate:<br/>G = max over group, before the sweep]
  SH -- "no: in_proj_qkv, in_proj_z" --> G0[G = own amax]
  U1 --> SW[NVFP4MSECalibrator: 126 e4m3 candidates per block of 16,<br/>smallest squared error, against G]
  G0 --> SW
  SW --> EX[export: _fuse_shared_input_modules groups linears by shared input tensor]
  EX --> U2[preprocess_linear_fusion: global_amax := max over group, after the sweep]
  U2 --> SC["static scale: s = fp8(((block_amax/6)·448)/(G_shared/6)), clamp 2^-9..448"]
  SC --> CD["codes = fp4_rne(w / (s · G_shared/2688))"]
```

Coherence check: every edge is a call at the producer commit. Both paths end in the same export cast. The two branches differ only in which G the sweep saw.

**Source evidence at `fbcdc16c2`:**

- `modelopt/torch/quantization/utils/shared_input.py:58-62`: `SHARED_PATTERNS` = q/k/v, gate/up, w1/w3. There is no `in_proj_*` pattern. Lines 316-326: the shared value is `torch.max(stack(child amaxes))`.
- `model_calib.py:117-156`: `_check_grouped_weight_global_amax_synced` and `_finalize_with_shared_state` run from `max_calibrate` (`:380`, `:498`). The docstring says the sharing happens "before the MSE per-block search — computed against `global_amax`".
- `model_calib.py:665-716`: with `fp8_scale_sweep`, a static NVFP4 weight gets `NVFP4MSECalibrator(global_amax=weight_quantizer.global_amax)`. `mse_calibrate` calls `max_calibrate` first (`:767`).
- `calib/mse.py:175-226` and `kernels/quantization/gemm/_fp8_scale_candidates.py`: the 126 positive finite e4m3 values / 448. `nvfp4_fp8_sweep.py:92-106`: block scale `c·G/6`, plain squared error, strict `<` (the first, smallest candidate wins a tie), `best_amax = G·c`.
- `export/unified_export_hf.py:351-409`: the export groups linears by the identity of their input tensor (forward hooks) and calls `preprocess_linear_fusion(modules)`. `export/quant_utils.py:1527-1535`: for `NVFP4StaticQuantizer`, `global_amax := max` over the group, after calibration.
- `qtensor/nvfp4_tensor.py:30-46, 140-165`: the static block scale = fp8(clamp((block_amax/6)·448/(G/6))). Lines 325-335: codes = RNE-fp4 of `w / (s·gs)`.
- On main `9047bbd4` the linear-attention QKVZ/BA groups have their own grouping (`_shared_input_fusion_groups`, `_linear_attn_qkvz_group_key`). The producer commit predates that.

**Numerical verification** (`timing.py`, 384 seeded rows per tensor, ±12-step window around RNE-e4m3(blockamax/6/gs); share of blocks whose scale and all 16 codes equal the file):

| Group, member | Count | A: sweep at shared G | B: sweep at own G, then re-express against shared G |
|---|---|---|---|
| gate/up, smaller member | 32 | **0.99996** (min 0.99973) | 0.689 |
| gate/up, owner | 32 | 0.99995 | 0.99995 (A = B) |
| qkv/z, smaller member | 24 | 0.683 | **0.99447** (0.99994 with the tie rule below) |
| qkv/z, owner | 24 | 0.99996 | 0.99996 (A = B) |

- **Codes are requantised** at the final scale, not kept from the own-scale quantisation (`codes.py`, layers 0, 2, 14, 30, 1 024 rows). Codes equal fp4(w/(s_stored·gs_stored)) in 100.0000 % of elements. They equal the own-scale codes in only 96–97 % of elements and 57–68 % of blocks. ModelOpt's "compressed" path (`unified_export_hf.py:~743`, codes kept, scale re-rounded) is therefore not the path taken.
- **Tie rule:** one tensor, layer 30 `in_proj_qkv`, has the ratio 0.375/0.328125 = 8/7 exactly. Here 13.06 % of its blocks hit an exact midpoint between two e4m3 values (for example 48·7/8 = 42 between 40 and 44). The file always takes the upper value. Round-half-to-even gives 0.8692 block agreement. Ties-up gives 0.99974 (`ties.py`). In the other 23 tensors no exact tie occurs and both rules agree. Over all 24, ties-up gives a mean of 0.99994. Whether the producer's cast rounds half up or x lands one ulp above the midpoint on the GPU is not decidable from the file. No float32 ordering tried on the CPU produced x > 42.

### 3. The reference's realisation is no closer to bf16 in these tensors, and is worse in the linear-attention half

Relative RMS of the dequantised weight against bf16, as a mean over the sampled rows (`timing-384-12.json`):

| Member set | Reference file | Own rung of `3e390f9` (sweep at own G) | Own rung vs reference, relative RMS of the difference | Blocks differing |
|---|---|---|---|---|
| gate/up, smaller (32) | 0.08127 | 0.08127 | 0.066 (max 0.078) | 99.0 % |
| qkv/z, smaller (24) | 0.08404 | 0.08127 | 0.051 (max 0.068) | 98.9 % |
| owners and single members (112) | 0.08128 | 0.08128 | 0.0006 | ~0 % |

- **gate/up:** the shared G costs nothing measurable, within ±0.07 % per tensor. The two quantisations still differ in 99 % of blocks, by about 0.8× the quantisation error itself. They are two different, equally good roundings.
- **qkv/z:** the second e4m3 rounding after the sweep adds 0.09 % to 6.98 % relative RMS per tensor, 3.4 % on average (layer 9 `in_proj_qkv` +6.98 %, layer 14 +5.06 %, layer 18 +5.11 %). The reference is the worse of the two here.
- **Mxfp8 control:** for the layers outside these 56, the reference's mxfp8 layers follow e8m0 = ceil(log2(blockamax/448)) with RNE-e4m3 codes in 100 % of scales and codes (`mx8.py`: layer 3 `q_proj`, layer 31 `o_proj`).

### 4. The rule can be derived from the published weights alone

The recipe needs no calibration data. W4A16 has no input quantiser. The sweep is plain squared error of the weight (Triton plain path, `mse.py:258-282`), not the Hessian-weighted `local_hessian` path, which would need activations. The match rates of finding 2 (99.99 % of blocks with the unweighted error) confirm this. No transformed weight is involved: there is no smoothing, no AWQ pre-scale and no norm folding. Every stored code is fp4 of the published bf16 weight at the stored scale.

## Implications

- The 3-position shortfall of `nvfp4s_mxfp8` cannot be traced to worse nvfp4 weights. Per tensor, the own rung is as close to bf16 as the reference, or closer. The 56 tensors are where the own rung's realisation departs from the reference's: one third of the nvfp4 elements, 99 % of their blocks. That is a plausible carrier of a few positions either way. A 3-in-4 096 gap with 24 vs 20 differing tie positions sits at that noise scale (record figures).
- Reproducing ModelOpt's rule makes the rung's nvfp4 tensors equal to the reference in ≥ 99.97 % of blocks. The expected closeness is then the reference's own share, 0.94873046875, which is the bar itself. It is not expected to exceed the bar. The rung would pass by matching the reference's rounding, and for 24 tensors that rounding is worse.
- Whether "at the bar by being the reference's rounding" satisfies the criterion is a reading of the spec's bar (≥ vs >, and its intent). It is not a data question.

## Recommendations

**Recipe change for the next rung** (implementation-planner, then code-implementer; own code, data-free, inputs = the published bf16 weights only):

1. **gate/up groups:** G = max(amax(gate_proj), amax(up_proj)) in float32 per layer. gs = G · float32(1/2688) for both members. Run the existing block search of `nvfp4_searched` against this gs.
2. **in_proj_qkv / in_proj_z groups:** run the existing block search per member at its own G_own. Then re-express each block scale:
   - s' = e4m3_round_ties_up(clamp(((G_own·(s/448))/6·448)/(G_sh/6), 2^-9, 448)), all in float32, with G_sh = max of the pair.
   - codes = fp4_rne(w / (s'·gs_sh)), gs_sh = G_sh · float32(1/2688).
3. **Everything else unchanged:** `down_proj`, `out_proj`, mxfp8 and bf16 layers.
4. **Optional fidelity step:** widen the search from ±8 steps to all 126 candidates, as ModelOpt does. ±12 already reaches 99.99 %+.

**Measurable before any GPU run (CPU, numpy, as in `timing.py`):** the rung's 168 nvfp4 tensors against the blobs. Expected block agreement ≥ 0.9997 per tensor, and relative RMS 0.08404 (qkv/z members) and 0.08127 (gate/up members) as above.

**A cheaper variant to weigh:** step 1 alone is accuracy-neutral. Step 2 costs the measured 3.4 % relative RMS on 24 tensors and exists only to match the reference. The integral choice is "reproduce the producer's recipe" (steps 1–3). Taking step 1 only is a different, defensible recipe, but does not converge on the reference.

## Filed Issues

None. The finding refines the open discussion's C20/C24 and is input to the next rung, not a defect.

## Sources

- Blobs via `~/.ollama/models/manifests/registry.ollama.ai/library/qwen3.5/9b`, `hf_quant_config.json` and `config.json` layers (producer, `MIXED_PRECISION`, the `W4A16_NVFP4` g16 and `MXFP8` g32 targets).
- `models/qwen3.5-9b/model.safetensors*`, `config.json` (`layer_types`: full attention every 4th layer, 3, 7, …, 31).
- `bench/mlx/gen.py:217-219` (recipe sets), `:415-465` (`nvfp4_searched`), `:610-628` (blob lookup).
- ModelOpt `fbcdc16c2`: `modelopt/torch/quantization/utils/shared_input.py:58-62, 316-326`; `quantization/model_calib.py:117-156, 380, 498, 665-716, 767`; `quantization/calib/mse.py:175-282`; `kernels/quantization/gemm/_fp8_scale_candidates.py`; `kernels/quantization/gemm/nvfp4_fp8_sweep.py:82-107`; `export/unified_export_hf.py:351-409, ~730-760`; `export/quant_utils.py:1475-1545`; `quantization/qtensor/nvfp4_tensor.py:30-46, 98-175, 315-335`. Copies under `/Users/kai/.fusion-tmp/c73c0e62/modelopt/src_fbc/`.
- Discussion `261115-1705-…` C20, C21, C24. Implementer scripts `/Users/kai/.fusion-tmp/c73c0e62/l1b/gscheck{,2}.py`, consultant `scripts/scales.py`.

## Open Questions

- [ ] **Tie rounding of the export cast:** half-up, or a one-ulp offset on the producer's GPU? It bears only on exact midpoints (layer 30 `in_proj_qkv`, 13 % of its blocks). Ties-up reproduces the file either way. It could be decided by running ModelOpt's `_cast_per_block_scale_to_fp8` on CUDA with x = 42.0, which is outside this project's constraints and not needed.
- [ ] **Byte identity of the own rung's mxfp8 layers (`mx.quantize`) with the reference:** the reference follows ceil/RNE (2 tensors checked). The rung's own files were not located and not compared. A CPU byte comparison of the rung directory against the blobs decides it, and it bears on whether "identical nvfp4" implies "closeness = reference figure".
- [ ] **Does the faithful rung land at 0.94873?** Only a closeness measurement decides.
- [ ] **Does a rung at exactly the bar pass?** The user's reading of the spec's bar decides.
