# Analysis: 9B closeness, M2 Max against M3 Max

**Date:** 2026-11-28 05:30
**Type:** Failure Investigation (with a comparative part)
**Status:** Complete
**Requested by:** orchestrator, work item 261109-1629-apple-silicon-inference-runtime-v1

## Question

asirl's 9B configuration `mlx-nvfp4mo_mxfp8` reaches 3887 of 4096 most-likely-token matches on the M2 Max and 3883 on the M3 Max. The bar is 3886. Why do the two machines differ? This report ranks the candidate causes with their evidence and names the input or experiment that would decide between them. It decides nothing about routing, the spec or the plan.

## Scope

- Git tree read: `/System/Volumes/Data/Projects/productive/F11-asima/asima`, HEAD `d5c6526` (2026-11-28 05:04:57 +0100), branch `main`, `git status -sb`: `## main...origin/main`, up to date with its remote. The worktree's only changes are tool state (`fusion-workbench/orchestrator-events.jsonl`, untracked tool directories). This machine is the M2 Max (Darwin 27.2.0).
- Closeness records of `bench/results/closeness/qwen3.5-9b/`: asirl's four `*-asirl-mlx-nvfp4mo_mxfp8.json`, and the comparison projects' records of the M2 Max session `20261122T170315Z`/`20261122T151319Z` and the M3 Max session `20261124T103459Z`/`20261124T091611Z`.
- Raw token files under `build/closeness-raw/qwen3.5-9b/` that exist on this machine: asirl's three M2 runs, MLX's M2 runs. **The M3 raw files do not exist on this machine.** Both M3 runs were made in the checkout `/Users/kai/Probing/asirl/asima` (the records' `model_files` paths), and `build/` is not in git. Position-level claims about the M3 runs are therefore limited to what the records' per-prompt figures show.
- Reference `bench/reference/qwen3.5-9b/generation.json` (top-five ids and float32 scores per position, the bf16 tie positions).
- Harness: `bench/harness/closeness.py` (`generation_measurement`), `bench/harness/closeness_generation.py` (the bar).
- Runtime: `runtime/src/mlx/decoder.rs`, `runtime/src/mlx/decoder_qwen35.rs`, `runtime/src/mlx/quantized_linear.rs`, `runtime/src/pipeline/generate.rs` (`score`).
- MLX v0.32.4 source at `36969c09` in `bench/vendor/mlx-c/build/_deps/mlx-src/mlx/backend/metal/` (`quantized.cpp`, `matmul.cpp`, `scaled_dot_product_attention.cpp`, `device.cpp`, `kernels/CMakeLists.txt`).
- Provenance: `bench/results/setup-check/`, `bench/results/foreign-bundle/20261124T060936Z.json`, `bench/results/mlxc-build/20261116T220054Z.json`, `bench/results/nvfp4-check/qwen3.5-9b/`, the `os_version` fields of the machine blocks across `bench/results/`.
- The bar's derivation: analysis `261112-1144-is-a-lead-reachable.md` `### 3` and its addendum; layer plan `261115-1524-plan-asirl-three-backend-layer-v1.md` step 21 and its fifth revision.
- Nothing was run on a GPU, nothing was built or loaded. The arithmetic over the records was done by two read-only stdlib scripts, `/Users/kai/.fusion-tmp/c73c0e62/misses.py` and `/Users/kai/.fusion-tmp/c73c0e62/cmp.py`.

## Findings

### 1. How the check feeds tokens: teacher-forced, one pass, no cascade

`score` (`runtime/src/pipeline/generate.rs:516`) calls `DecoderMlx::prompt` (`runtime/src/mlx/decoder.rs:417-441`). That function runs the reference's own ids, prompt and continuation together, in chunks of 2048 rows, and returns the argmax at each position. The harness reads the entries from `prompt_length - 1` onward (`bench/harness/closeness.py`, `generation_measurement`). The sequences are 343 to 1454 tokens long, so each runs in one chunk.

What follows from that:

- Each of the 4096 positions is an independent comparison. A miss at one position does not cause a miss at the next. A different `first_differing_position` means only that the first miss is somewhere else. It does not shift what comes after.
- Every quantised linear layer runs at M = 343 to 1454 rows. This matters for finding 5.

### 2. What is equal between the two runs

| Input | M2 Max (`20261125T151728Z`) | M3 Max (`20261127T220312Z`) | Equal |
|---|---|---|---|
| Published model files (9 SHA-256 in `model_files`) | same hashes | same hashes | yes |
| asirl's cached quantised file | `a60e9126…` (nvfp4-check `20261124T203331Z`) | `a60e9126…` (nvfp4-check `20261128T040338Z`) | yes, bit for bit; both checks show minimum 0.999730110168457 and 168 equal global scales |
| Reference, check set | `8807f93a…`, `8e1b5956…` | same | yes |
| `libmlx.a`, `libmlxc.a`, `mlx.metallib` | built on the M2, metallib `35038e2f…` (`mlxc-build/20261116T220054Z`) | the same bundle `asirl-foreign-8a64f8f2dd74.tar`, 62 files equal on disk (setup check `20261127T214325Z`, `foreign_archives pass`) | yes, bit for bit |
| Routing entry | `mlx` / `nvfp4mo_mxfp8`, mlx-c 0.8.0 `a26f2d58` (`[models.routing.m2]`) | the same (`[models.routing.m3]`, `bench/models.toml:100-109`) | yes |
| Kernel variants | `""` | `""` | yes. The MLX path has no own Apple9 variants. |
| asirl build | `e0b04b6` | `f7b80ab` | no. `git diff --stat e0b04b6 f7b80ab -- runtime/` touches only `runtime/src/weights/budget.rs` (the llama.cpp compute bound). |
| CPU target | `apple-m1` | `apple-m1` | yes. It does not matter here: the arithmetic in question runs on the GPU. |
| Memory limit | 68 719 476 736 | 137 438 953 472 | no (the machine's own figure). `cache_limit_bytes` is 1 801 584 640 on both. |
| GPU | Apple8, `applegpu_g14s` | Apple9, `applegpu_g15s` | no |
| macOS | 27.2 (every M2 record) | 27.2.1 (every M3 record from 2026-11-20 on) | no |

So everything that is a file is bit-identical, apart from asirl's own Rust build, which differs by one file that has nothing to do with arithmetic. Three things do differ: the GPU generation, the macOS minor version, and the memory limit.

### 3. asirl is bit-deterministic on the M2 Max, across builds

The three M2 runs, made by three different builds, return the same argmax at all 4096 positions: 209 misses each, and the miss sets are identical.

| Run | Build | Equal |
|---|---|---|
| `20261125T080642Z` | `268b879` (dirty) | 3887 |
| `20261125T125938Z` | `77319e0` | 3887 |
| `20261125T151728Z` | `e0b04b6` | 3887 |

Run-to-run noise on one machine is zero for asirl on the M2. Build-to-build noise among asirl's own builds is zero too. On the M3 there is only one asirl run, so its run-to-run behaviour is not measured.

### 4. Where the M3 run differs from the M2 runs

The per-prompt figures of the two records differ in exactly two prompts:

| Prompt | First differing position, M2 | First differing position, M3 | What it shows |
|---|---|---|---|
| g-015 | 0 | 4 | M3 gets position 0 right. M2 missed it, picking the reference's second token where the reference's top-1 to top-2 margin is 0.454. |
| g-016 | 27 | 145 | M3 gets position 27 right (M2 picked the reference's second token, margin 0.772), and every position from 28 to 144. M2 also missed 145. |

The other per-figure facts:

- The totals: 209 misses on the M2, 213 on the M3. The M3 gained at least 2 positions (g-015/0 and g-016/27), so it lost at least 6 positions elsewhere.
- **All of the net loss lies outside the reference's tie positions.** `tie_positions_differing` is 21 on both machines and equal prompt by prompt. The share outside ties moves from 0.9536 ((3887 − 20) / 4055) to 0.9527 ((3883 − 20) / 4055).
- Top five: 4095 on the M2 (the one miss outside the reference's top five is g-015/244), 4094 on the M3. So at one more position the M3's pick lies outside the reference's top five.
- The M2's misses are spread across the reference's margin distribution. 21 of the 38 positions with a reference margin below 0.05 are missed, and 41 of 76 below 0.1. But 133 of the 209 misses lie at reference margins above 0.2, and 18 above 1.0. A miss is not a near-tie of the *reference*. It is a near-tie of the *configuration's own* logits, which the raw files do not carry: `Score` returns argmax ids only.

**On the M3, asirl now has the same first-differing pattern as MLX-the-project.** Across all 16 prompts, MLX's own `nvfp4mo_mxfp8` run has the pattern `[13, 0, 35, 51, 74, 7, 36, 22, 16, 62, 6, 11, 1, 23, 4, 145]`. It is identical in the M2 runs (`20261115T213652Z`, `20261115T214314Z`, `20261122T170315Z`) and in the M3 run (`20261124T103459Z`), and Ollama's file through MLX has the same pattern on both machines. asirl's M2 pattern differs from it only at g-015 (0) and g-016 (27). Those are exactly two of the positions where, on the M2, asirl misses and MLX does not.

### 5. Which kernels the 9B runs, M2 against M3

asirl's MLX path never branches on the chip class. `runtime/src/mlx/` has no reference to `chip_class`, the GPU family or the architecture. The only place where a chip difference can enter is MLX's own dispatch and the device's arithmetic.

What MLX 0.32.4 chooses per GPU generation, and whether it reaches the Score pass:

| MLX decision | Depends on | Different between g14s and g15s? | Reached by the Score pass (M = 343 to 1454)? |
|---|---|---|---|
| `get_qmv_batch_limit` (`quantized.cpp:89-125`): when a quantised product counts as a matrix | gen and size letter: g14s gives 14/10/6, g15s gives 13/15/13 | yes | no. M ≥ 343 lies above every limit, so both take the matrix path, `qmm_splitk` → `qmm` (`quantized.cpp:1906-1931`). The split-K factor depends only on M, N, K and the group size (`quantized.cpp:1166-1200`). |
| `use_qmv_wide` (`quantized.cpp:546-548`) | gen ≥ 15 for affine; nvfp4/mxfp8 on every gen | not for fp modes | no. It is a vector path (M < limit). |
| `gemv_wide_config` (`matmul.cpp:1416`): the bf16 GEMV stream kernel | gen ≥ 15 | yes | no. A GEMV needs M = 1 or N = 1, and the prompt pass has neither. It is reached on the decode step, which the closeness check does not run. |
| Steel GEMM tiles (`matmul.cpp:92-112`, `211-217`, `968`), SDPA tiles (`scaled_dot_product_attention.cpp:507-511`, `774-790`, `1576-1577`) | the size letter only (`g`/`p`, `s`/`c`, `d`) | no. Both are `s` (Max). | yes, but the same on both |
| NAX kernels (`device.cpp:978-995`; gated delta, SDPA, qmm) | gen ≥ 17 | no. Off on both. | — |

**Inference from the MLX source, not from a trace:** in the Score pass the M2 Max and the M3 Max run the same Metal kernels from the same `mlx.metallib`, with the same tiles and the same split-K factors. MLX's generation-gated choices only matter for products with fewer rows than the batch limit. The metallib is compiled with `-fno-fast-math` (`kernels/CMakeLists.txt:18`). What still differs is below the kernel source:

- The OS's Metal compiler turns the AIR into each GPU's own instruction set, at pipeline creation.
- Hardware details are not fixed by the IEEE standard: the internal accumulation of `simdgroup_matrix` multiply-accumulate on bf16, and the implementations of `exp`, `rsqrt`, `exp`-based `sigmoid`/`softplus`/`silu` within their ULP bounds.
- The Qwen3.5 stack uses all of these: rms norm, the gated delta decay, `exp(A_log)`, silu after the convolution, the SDPA softmax.

### 6. Device-to-device movement in the comparison projects

The same files and the same comparison code, measured on both machines (M2 session `20261122T…`, M3 session `20261124T…`):

| Configuration | M2 Max | M3 Max | Δ |
|---|---|---|---|
| llama.cpp bf16 | 4083 | 4078 | −5 |
| llama.cpp q8_0 | 4065 | 4066 | +1 |
| llama.cpp q4_k_m | 3866 | 3866 | 0 |
| MLX bf16 | 4070 | 4069 | −1 |
| MLX q8_g64 | 4051 | 4054 | +3 |
| MLX q4_g64 | 3778 | 3774 | −4 |
| MLX nvfp4_g16 | 3828 | 3828 | 0 |
| MLX nvfp4_mxfp8 | 3873 | 3873 | 0 |
| MLX nvfp4s_mxfp8 | 3883 | 3883 | 0 |
| MLX nvfp4mo_mxfp8 | 3886 | 3886 | 0 |
| **Ollama's file through MLX (the bar's source)** | **3886** | **3885** | **−1** |
| **asirl mlx-nvfp4mo_mxfp8** | **3887** | **3883** | **−4** |

- Six of the eleven comparison configurations move between the machines, by −5 to +3. asirl's −4 lies inside that range.
- Ollama's file is the source of the bar 3886. On the M3 Max it reads 3885 and would fail its own bar.
- On the M2, Ollama's file and MLX's `nvfp4mo_mxfp8` miss exactly the same 210 positions (one shared miss picks a different wrong token, g-016/145). On the M3 their counts part, 3885 against 3886. The same weights and the same MLX code are therefore device-sensitive by at least one position.
- MLX's `nvfp4mo_mxfp8` holds its count and its first-differing pattern on the M3. Whether its miss set is the same is not decidable here: its M3 raw file (`20261124T103459Z-mlx-nvfp4mo_mxfp8.json`, `fc1300ae…`) is not on this machine either.

### 7. asirl against MLX on the M2

asirl and MLX's own run of the same weights (`20261122T170315Z-mlx-nvfp4mo_mxfp8`) disagree with the reference at 7 + 8 positions on the M2. Seven are missed only by asirl: g-005/130, g-006/162, g-006/170, g-007/119, g-011/153, g-015/0, g-016/27. Eight are missed only by MLX: g-001/20, g-004/94, g-009/198, g-011/102, g-011/174, g-011/190, g-011/253, g-015/184. No position is missed by both with different wrong tokens. These 15 match step 21's "asirl equal to mlx_lm's picks at 4081 of 4096". The two graphs (asirl's Rust over mlx-c against mlx_lm's Python model) are different arithmetic over the same weights. Each has its own set of near-tie positions in its own logits, and a device perturbation hits each set separately. That is why one project can keep its count while the other loses 4.

### 8. Did the bar's design anticipate this?

No. The bar 3886 is one measurement, Ollama's file on the M2 Max (`closeness_generation.py:16-30`). It is written as an exact binary fraction, a share equal to the bar passes, and there is no tolerance. Analysis `261112-1144` `### 3` offered a tolerance of 20 positions (bar 2) and recommended against it, because "a tolerance … changes the figure to beat in no case while weakening the statement". That argument is about which rungs it admits, not about measurement noise. At that point asirl was deterministic on one machine and no second machine existed. The second companion plan pairs each closeness record with its machine (protocol step 11), but still holds both machines to the same M2-derived number. Step 21's fifth revision set the two-part rule on M2 evidence alone: asirl at 3887, one position of headroom. No record under the work item discusses device-to-device noise for the closeness bar.

## Root cause, ranked

| Rank | Candidate | For | Against | Verdict |
|---|---|---|---|---|
| 1 | **The same MLX kernels compute slightly different bits on the M3 Max (Apple9, g15s, macOS 27.2.1) than on the M2 Max (Apple8, g14s, macOS 27.2).** Possible mechanisms: device-specific lowering of AIR, bf16 `simdgroup_matrix` accumulation, transcendental implementations. These differences flip asirl's own near-ties at about 8 positions, net −4. | Every input is bit-equal (finding 2). asirl is deterministic on the M2 (finding 3). The same weights through MLX move between machines, and so do six of eleven comparison configurations, by −5 to +3, with the bar's own source down by 1 (finding 6). The changes run in both directions: 2 gained, at least 6 lost. The net loss is outside the reference's ties, which fits flips at asirl's own near-ties, not at the reference's. | Not observed at position level, because the M3 raw file is missing. Chip and OS are confounded: every M3 record is on 27.2.1, every M2 record on 27.2. | **Primary, most probable.** It splits into 1a (GPU generation) and 1b (macOS 27.2 → 27.2.1 Metal compiler/driver). The records cannot separate the two. |
| 2 | MLX picks different kernels on the M3 through its generation-gated dispatch (`get_qmv_batch_limit`, `use_qmv_wide`, `gemv_wide_config`) | These gates exist and they differ between g14s and g15s (finding 5). | Each needs M below about 15 or a GEMV. The Score pass runs M = 343 to 1454, so every quantised linear takes `qmm_splitk`/`qmm` on both. The size-letter gates (tiles) are equal, both `s`. | **Unlikely for the closeness check.** It does apply to the decode step (`Generate`), which this check does not exercise. |
| 3 | M3 run-to-run nondeterminism | The M3 has only one asirl run, so it is not excluded. | asirl is bit-stable across three M2 runs. MLX's `nvfp4mo_mxfp8` and its first-differing pattern are stable across four runs on two machines. Nothing in the path uses an atomic reduction that the source shows. | Low, but open until a second M3 run exists. |
| 4 | asirl build `f7b80ab` against `e0b04b6` | The builds differ. | The diff is `runtime/src/weights/budget.rs` only (the llama.cpp compute bound). Three different asirl builds are bit-identical on the M2. | Very low. |
| 5 | Different memory limit (128 GiB against 64 GiB) | The figure differs. | A memory limit changes when buffers are freed, not the arithmetic. `cache_limit_bytes` is equal. | Very low. |
| — | Different weights, cache, reference, tokens or MLX binaries | — | All are bit-equal (finding 2). | Ruled out. |

The derail point, in the terms of `## Failure Investigation`, is not a single position. It is a handful of near-tie flips of asirl's own logits, about 8 by the bounds of finding 4. They come from one device-level perturbation of an arithmetic that is otherwise deterministic. The verdict flips because the M2 run stood one position above a bar that carries no allowance for that perturbation.

## Implications

- asirl's M3 failure does not show that asirl's arithmetic is worse on the M3 than MLX's, or than Ollama's file. On the M3, the bar's own source reads 3885, below the 3886 it defines. The evidence fits a device-level reshuffle of near-ties that hits every configuration measured on both machines.
- Holding both machines to one point value measured on one of them, with no tolerance, makes a pass within about ±5 positions of the bar depend on the machine. That holds for asirl and for every comparison configuration near the bar. This is an observation about the rule, not a recommendation to change it: the routing, the spec and the plan are the user's.
- Rank 2 is unlikely for scoring. But the decode step does take different kernels on the M3 (`gemv_wide`, the qmv batch limits). The generated texts of the timed sessions can therefore differ between machines even where the closeness figure would not.

## Recommendations

These are routed for the orchestrator and decide nothing:

1. **The deciding input, no GPU needed:** copy the M3's raw file `build/closeness-raw/qwen3.5-9b/20261127T220312Z-asirl-mlx-nvfp4mo_mxfp8.json` (SHA-256 `383d6948…`) from the M3 checkout `/Users/kai/Probing/asirl/asima`. If possible, also copy MLX's `20261124T103459Z-mlx-nvfp4mo_mxfp8.json` (`fc1300ae…`) and `20261124T103459Z-mlx-ollama-nvfp4.json` from the same session. With them, `cmp.py` gives, read-only, the exact gained and lost positions. It shows whether the M3 changes fall on the positions where asirl and mlx_lm already disagree on the M2, which would confirm "own near-tie flips" (rank 1), and whether MLX's own miss set also moved on the M3 at an unchanged count.
2. **The deciding experiment (one session on the M3 Max, for the analyst or the executor of the M3 steps):** run asirl's 9B closeness twice in a row on the M3 Max, once at `f7b80ab` and once at `e0b04b6`, the M2's build of record. The three expected outcomes:
   - Both runs are bit-equal to `20261127T220312Z`: ranks 3 to 5 are ruled out and rank 1 stands.
   - The two runs differ from each other: rank 3 holds.
   - Only the `e0b04b6` run differs: rank 4 holds.
3. **Splitting rank 1 into chip and OS** takes one more run: either the M2 Max on macOS 27.2.1, or the M3 Max on 27.2 if that can be had. If the M2 at 27.2.1 still returns the 209 misses of record, the cause is the GPU generation. If it moves, the OS's Metal compiler is part of it.
4. If the user wants the size of the noise rather than its cause: the per-position top-two margin of asirl's own logits on the M2 would show how many positions lie close enough to flip. Score returns only argmax ids, so this needs a new read-out, which is code-implementer's work.

## Filed Issues

None. The caller asked for analysis only, and every next step above touches the measurement plan or the M3 machine, which are the orchestrator's to route.

## Sources

- `bench/results/closeness/qwen3.5-9b/20261127T220312Z-asirl-mlx-nvfp4mo_mxfp8.json`, `20261125T151728Z-…`, `20261125T125938Z-…`, `20261125T080642Z-asirl-mlx-nvfp4mo_mxfp8.json`
- `bench/results/closeness/qwen3.5-9b/20261122T170315Z-*.json`, `20261122T151319Z-*.json`, `20261124T103459Z-*.json`, `20261124T091611Z-*.json`, `20261124T091604Z-ollama-default.json`, `20261111T073431Z-ollama-default.json`, `20261115T213652Z-*`, `20261115T214314Z-*`
- `build/closeness-raw/qwen3.5-9b/20261125T{080642,125938,151728}Z-asirl-mlx-nvfp4mo_mxfp8.json`, `20261122T170315Z-mlx-{nvfp4mo_mxfp8,ollama-nvfp4}.json`, `20261111T073431Z-mlx-ollama-nvfp4.json`, `20261115T21{3652,4314}Z-mlx-nvfp4mo_mxfp8.json`
- `bench/reference/qwen3.5-9b/generation.json`
- `bench/results/compare-generation/qwen3.5-9b/20261127T220404Z-asirl.json` (`cannot_run`: closeness fail)
- `bench/results/nvfp4-check/qwen3.5-9b/20261124T203331Z.json`, `20261128T040338Z.json`
- `bench/results/setup-check/20261127T214325Z.json`; `bench/results/foreign-bundle/20261124T060936Z.json`; `bench/results/mlxc-build/20261116T220054Z.json`
- `bench/models.toml:80-109`; `runtime/foreign-libraries.json`
- `bench/harness/closeness.py` (`generation_measurement`); `bench/harness/closeness_generation.py:1-80`; `bench/harness/tests/test_closeness_generation.py:17`
- `runtime/src/pipeline/generate.rs:513-525`; `runtime/src/mlx/decoder.rs:1-70`, `417-441`; `runtime/src/mlx/decoder_qwen35.rs:183`, `270-386`; `runtime/src/mlx/quantized_linear.rs:146-170`; `bench/mlx/gen.py:742-753`
- MLX v0.32.4 (`36969c09`): `backend/metal/quantized.cpp:89-125`, `492-493`, `546-548`, `1166-1200`, `1850-1931`, `2140`, `2257`; `matmul.cpp:92-112`, `211-217`, `968`, `1416`; `scaled_dot_product_attention.cpp:507-511`, `774-790`, `1576-1577`; `device.cpp:978-995`; `kernels/CMakeLists.txt:18`
- `261112-1144-is-a-lead-reachable.md` `### 3` and its addendum; `261115-1524-plan-asirl-three-backend-layer-v1.md` (header, step 21, revision record lines 651-652); `261116-2028-plan-asirl-m2-floor-m3-machine-and-apple9-variants-v1.md` (`**Decidability:**`, machine identity, step 30)

## Open Questions

- [ ] Do the M3's gained and lost positions coincide with the 15 positions where asirl and mlx_lm disagree on the M2? This needs the M3 raw file.
- [ ] Is asirl bit-deterministic on the M3 Max from run to run?
- [ ] GPU generation or macOS 27.2.1: which half of rank 1 carries the shift?
- [ ] Should a machine-to-machine movement of a few positions bear on how the closeness bar is applied per machine? This is for the user. This report does not propose it.
