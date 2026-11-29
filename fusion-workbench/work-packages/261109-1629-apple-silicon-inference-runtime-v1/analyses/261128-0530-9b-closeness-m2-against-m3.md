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

## Position-level comparison

Added 2026-11-29 10:46, after the user copied the three M3 raw files into this checkout. This section supersedes the root-cause ranking above. The sections above stay as they were written.

### The copied files and their machines

Each raw file in `build/closeness-raw/qwen3.5-9b/` was hashed and matched against the `raw_results.sha256` of the committed closeness records. **No M2 file was overwritten.** Every file matches the record of its own session, and the M3 session ids are distinct from every M2 one.

| Raw file | SHA-256 (prefix) | Record that names it | Machine |
|---|---|---|---|
| `20261127T220312Z-asirl-mlx-nvfp4mo_mxfp8.json` | `383d69481682a43c` | `20261127T220312Z-asirl-mlx-nvfp4mo_mxfp8.json` | M3 Max |
| `20261124T103459Z-mlx-nvfp4mo_mxfp8.json` | `fc1300ae194fce33` | `20261124T103459Z-mlx-nvfp4mo_mxfp8.json` | M3 Max |
| `20261124T103459Z-mlx-ollama-nvfp4.json` | `07e7a55b95fa449d` | `20261124T103459Z-ollama-default.json` | M3 Max |
| `20261125T151728Z-asirl-…`, `…125938Z-…`, `…080642Z-…` | `803bfe8c…`, `c5590acf…`, `bbd0a88d…` | their own records | M2 Max |
| `20261122T170315Z-mlx-nvfp4mo_mxfp8.json` (also `20261115T21…`) | `eef9908b05de8e44` | `20261122T170315Z-…`, `20261115T213652Z-…`, `20261115T214314Z-…` | M2 Max |
| `20261122T170315Z-mlx-ollama-nvfp4.json` (and the earlier five) | `ebcdb0d4235fbbd2` | the six M2 `ollama-default` records | M2 Max |

The script is `/Users/kai/.fusion-tmp/c73c0e62/m3pos.py` (stdlib, read-only).

### What changed, M2 to M3, per configuration

| Configuration (same quantised weights) | M2 equal | M3 equal | Positions whose pick changed |
|---|---|---|---|
| asirl `mlx-nvfp4mo_mxfp8` | 3887 | 3883 | **18**: 7 gained, 11 lost |
| MLX (mlx_lm) `nvfp4mo_mxfp8` | 3886 | 3886 | **0**. Bit-identical picks at all 4096 positions. |
| Ollama's file through mlx_lm | 3886 | 3885 | **1**: lost g-011/86 |

**asirl's 18 changed positions.** For each: the reference's top-1 to top-2 score margin, and whether the position is one of the 15 where asirl and mlx_lm already disagreed on the M2.

| Change | Position | asirl's pick (as reference rank) | Reference margin | Among the M2 asirl/mlx_lm disagreements |
|---|---|---|---|---|
| gained | g-006/162 | was rank 2 | 0.000 (bf16 tie) | yes |
| gained | g-006/170 | was rank 2 | 1.252 | yes |
| gained | g-010/181 | was rank 1 | 0.956 | no |
| gained | g-011/153 | was rank 1 | 0.330 | yes |
| gained | g-012/109 | was rank 1 | 0.603 | no |
| gained | g-015/0 | was rank 1 | 0.454 | yes |
| gained | g-016/27 | was rank 1 | 0.772 | yes |
| lost | g-004/94 | rank 1 | 0.202 | yes |
| lost | g-006/130 | rank 1 | 0.026 (bf16 tie) | no |
| lost | g-008/130 | rank 1 | 0.407 | no |
| lost | g-008/131 | rank 1 | 0.069 | no |
| lost | g-008/235 | rank 1 | 1.136 | no |
| lost | g-009/198 | rank 1 | 1.297 | yes |
| lost | g-011/86 | outside the top five ("institution" for "K") | 1.737 | no |
| lost | g-015/145 | rank 1 | 0.144 | no |
| lost | g-015/184 | rank 1 | 0.457 | yes |
| lost | g-016/177 | rank 1 | 0.591 | no |
| lost | g-016/189 | rank 1 | 1.363 | no |

What the table shows:

- **8 of the 18 changes lie on the 15 positions where asirl and mlx_lm disagreed on the M2.**
  - At 5 of the 7 positions only asirl missed on the M2, it now matches the reference and mlx_lm.
  - At 3 of the 8 positions only mlx_lm missed, asirl now misses as well, with mlx_lm's token.
  - mlx_lm is unchanged, so on these 8 positions asirl moved *towards* mlx_lm.
- The other 10 changes are new disagreements. asirl and mlx_lm now differ at 17 positions on the M3 (15 − 8 + 10), all of which still pass step 21's part (a): 4079 of 4096 against at least 4056.
- The two bf16 ties among the changes cancel (one gained, one lost). This is why `tie_positions_differing` stays at 21.
- The reference margins at the changed positions run from 0.000 to 1.737, median about 0.5. They are not concentrated at the reference's near-ties. The flips happen at near-ties of the *quantised model's own* logits, which no record carries.
- **g-011/86 is the one change asirl shares with another configuration.** On the M3, asirl and Ollama's file through mlx_lm both pick "institution" (id 78506), which is not in the reference's top five. On the M2 both picked the reference's "K" (id 42), and mlx_lm's `nvfp4mo_mxfp8` picks "K" on both machines. It is the only position where Ollama's file moved. It is a near-tie of the quantised model, shared by the two implementations, that the M3 tips.

### What the position data does to the ranking

The finding that decides it: **mlx_lm, over the same quantised weights and through the same `libmlx` kernels for every quantised linear layer, the SDPA, the rms norms and the elementwise ops, returns bit-identical picks on both machines. asirl changes 18.** So the GPU generation does not perturb every kernel equally. The device sensitivity has to sit in something asirl runs and mlx_lm does not.

The two paths differ in one kernel of substance, the linear-attention recurrence:

| | asirl | mlx_lm 0.32.2 |
|---|---|---|
| Call | MLX core `mlx_fast_gated_delta_update` (`runtime/src/mlx/decoder_qwen35.rs:341`) | its own `mx.fast.metal_kernel`, `gated_delta_kernel` (`bench/.venv/lib/python3.11/site-packages/mlx_lm/models/gated_delta.py:545-655`) |
| Algorithm in the prompt pass | **chunked**: chunk C = 8 for T > 8 without NAX (`backend/metal/gated_delta_update.cpp:18-20`) | **sequential** over T inside the kernel |
| Arithmetic | float32 `simdgroup_multiply_accumulate` on 8×8 tiles, a triangular inverse by repeated `simdgroup_multiply`, `simd_prefix_inclusive_sum`, and **`metal::fast::log` / `metal::fast::exp`** on the decay (`kernels/gated_delta_update.h:70-165`) | an explicitly written butterfly reduction (`simd_shuffle_xor` 1, 2, 4, 8, 16). Its source states this is "bitwise-identical by construction" and independent "of how simd_sum lowers" (`gated_delta.py:10-14`, `153-160`, `247-266`). The decay is precomputed with ordinary `mx.exp`/`softplus`. |

Three properties of that kernel do not hold across GPU generations:

- `metal::fast::exp` and `metal::fast::log` are the fast-math variants whatever `-fno-fast-math` says, and their precision is implementation-defined.
- The internal accumulation of float32 `simdgroup_matrix` products is defined by the hardware.
- So is the order of the prefix scan.

mlx_lm's kernel avoids all three. asirl runs this recurrence in 24 of the 9B's linear-attention layers, and every position after the first chunk carries the chunk state forward. That fits a small, consistent perturbation that tips own-logit near-ties anywhere in the sequence.

**Revised ranking.** It replaces `## Root cause, ranked` above.

| Rank | Candidate | Evidence now | Verdict |
|---|---|---|---|
| 1 | **MLX core's chunked `fast_gated_delta_update` prefill kernel computes different bits on Apple9 than on Apple8**, through its fast-math `exp`/`log`, its float32 simdgroup MMA and its prefix scan. Possibly together with the macOS 27.2.1 compiler lowering of exactly these instructions. | mlx_lm, which shares every other kernel class with asirl, has 0 changed picks. asirl has 18. The gated-delta kernel is the one substantive kernel asirl runs and mlx_lm does not, and its arithmetic is the device-defined kind. 8 of asirl's 18 changes fall on the positions where asirl and mlx_lm already disagreed on the M2; that set is the visible footprint of the different recurrence. | **Primary.** This is an inference from the kernel source and the position data; no trace confirms it. |
| 2 | Residual device sensitivity of the shared kernels | One position (g-011/86) moves for Ollama's file through mlx_lm, and the same position moves for asirl. It is a near-tie of the quantised model that both paths tip the same way. | Real, but it accounts for 1 of asirl's 18 changes. |
| 3 | M3 run-to-run nondeterminism | mlx_lm is bit-identical between two machines, so the shared kernels are deterministic. The chunked kernel holds no atomic in the lines read. | Low; open until a second M3 run of asirl exists. |
| 4 | MLX's generation-gated dispatch (qmv batch limit, `gemv_wide`) | Unreached in the prompt pass (finding 5), and mlx_lm would show it too. | Ruled out for the closeness check. |
| 5 | asirl build or memory limit | Unchanged reasoning (findings 2 and 3). | Very low. |

**The deciding experiment, narrowed.** MLX core reads the chunk size from the environment (`env::get_var("GATED_DELTA_CHUNK", …)`, `gated_delta_update.cpp:19`). With `GATED_DELTA_CHUNK=1`, asirl's prompt pass takes MLX core's sequential gated-delta path, the `gated_delta_seq` kernel with its two `simd_sum` reductions (`kernels/gated_delta_update.h:271-365`, dispatched at `gated_delta_update.cpp:182-208`; the chunked `gated_delta_fused_chunk` is `kernels/gated_delta_update.h:72-260`, dispatched for C = 8 at `gated_delta_update.cpp:158-180`). That path has no fast-math exp, no MMA and no scan, and mlx_lm's comments say it lowers to the same butterfly on current GPUs. Run asirl's 9B closeness with `GATED_DELTA_CHUNK=1` once on each machine. **If the two runs are bit-identical, rank 1 is confirmed.** Their count against the original, and their agreement with mlx_lm, then also show what removing the chunked path does to the bar question. This is a measurement for the orchestrator to route. It changes no code, but its count is not a figure of record for the shipped build.

The decision proposal on how the bar treats device variation is filed separately: `261129-1046-how-does-the-generative-closeness-bar-treat-the-difference-between-devices.md`.

## Sequential-kernel run and the remaining device effect

Added 2026-11-30 00:40, companion plan `261116-2028-plan-asirl-m2-floor-m3-machine-and-apple9-variants-v1.md` step 37, after the user chose this investigation ("1", 2026-11-30). This section supersedes the ranking and the deciding experiment of `## Position-level comparison`. The sections above stay as they were written.

**Scope of this section.** Git tree `/System/Volumes/Data/Projects/productive/F11-asima/asima`, HEAD `d66171d` (2026-11-29 10:49:32 +0100), branch `main`, `git status -sb`: `## main...origin/main [ahead 2]`. The worktree's changes are tool state. The M3 checkout was not read. Its run is known from the raw file copied to `build/gdn-seq-m3/`. One read-only measurement ran on this M2 Max (below), at a one-minute load of 1.44, with no code change and with every output outside the repository.

### The new evidence

asirl's 9B `mlx-nvfp4mo_mxfp8` closeness was re-run with `GATED_DELTA_CHUNK=1`. That makes MLX core's prompt pass take the sequential `gated_delta_seq` kernel (`kernels/gated_delta_update.h:271-365`, dispatched at `gated_delta_update.cpp:182-208`) in place of the chunked `gated_delta_fused_chunk` with C = 8 (`gated_delta_update.cpp:17-21`). The command was `GATED_DELTA_CHUNK=1 python3 -B -m bench.harness.configurations --project asirl --model qwen3.5-9b --candidate mlx-nvfp4mo_mxfp8 --raw … --closeness … --selection …`.

| Run | Machine | Build (from the raw file's `producer`) | Raw file | SHA-256 | Equal | Misses | Outside top five | Tie misses |
|---|---|---|---|---|---|---|---|---|
| seq M2 | M2 Max | `e0b04b6` | `/private/tmp/claude-501/-System-Volumes-Data-Projects-productive-F11-asima-asima/d9736664-5caf-4a0d-ba90-592ab4cddc8e/scratchpad/gdn-seq/raw/qwen3.5-9b/20261129T220936Z-asirl-mlx-nvfp4mo_mxfp8.json` (volatile; a byte-identical copy is the pip-metallib run below) | `582f7177731e4878a8eb3516021efb9aca8849f6576f542e38413765e8aa65c0` | 3887 | 209 | 2 | 21 |
| seq M3 | M3 Max | `f7b80ab` | `build/gdn-seq-m3/20261129T225943Z-asirl-mlx-nvfp4mo_mxfp8.json` | `c28b02ad2fc851aa27cd94a374cc0e8a1dd9687b1e64b7cf4bdb2c1749aa8601` | 3887 | 209 | 2 | 21 |
| seq M2, pip metallib | M2 Max | `e0b04b6` | `/Users/kai/.fusion-tmp/c73c0e62/pipmetal-out/seq/raw/qwen3.5-9b/20261129T233236Z-asirl-mlx-nvfp4mo_mxfp8.json` | `582f7177…`, byte-identical to seq M2 | 3887 | 209 | 2 | 21 |

- The M3 run's build is `f7b80ab`, the M3's build of record, not `e0b04b6`. The two differ only in `runtime/src/weights/budget.rs` (finding 2).
- A raw file carries the chip class, the memory limit and the build. So two machines' files never hash alike. The machine-independent fingerprint is the SHA-256 of the JSON of `[(id, most_likely)]` over the 16 prompts, first 16 hex digits:

| Run | Picks digest |
|---|---|
| asirl chunked, M2 (`20261125T151728Z`) | `ff5bdef5d4702ed9` |
| asirl chunked, M3 (`20261127T220312Z`) | `d1a8920017f72103` |
| asirl seq, M2 | `3e9a665f2b190adf` |
| asirl seq, M3 | `8d2d51ec56b30073` |

### Positions whose picks differ, run against run

Scripts: `/Users/kai/.fusion-tmp/c73c0e62/gdnseq_cmp.py` and `/Users/kai/.fusion-tmp/c73c0e62/seqseq_cmp.py` (stdlib, read-only).

| Pair | Positions that differ |
|---|---|
| asirl chunked M2 ↔ chunked M3 | 18 |
| **asirl seq M2 ↔ seq M3** | **18**: 8 gained on the M3, 8 lost |
| the two 18-position sets, overlap | 4 (g-009/198, g-010/181, g-011/153, g-016/189) |
| asirl seq ↔ chunked, M2 | 16 |
| asirl seq ↔ chunked, M3 | 18 |
| asirl seq M2 ↔ mlx_lm | 19 (chunked: 15) |
| asirl seq M3 ↔ mlx_lm | 21 (chunked: 17) |
| mlx_lm M2 ↔ mlx_lm M3 | 0 |
| asirl seq M2, own metallib ↔ pip metallib | 0 (byte-identical file) |

The 18 seq positions that move from M2 to M3: g-003/57, g-003/168, g-004/143, g-004/147, g-007/58, g-007/111, g-007/119, g-007/213, g-008/28, g-009/198, g-010/181, g-011/153, g-011/190, g-011/246, g-012/77, g-015/249, g-016/145, g-016/189. Their reference margins run from 0.041 to 1.363. At three of the four shared positions (g-009/198, g-010/181, g-016/189), the seq and the chunked run pick the same token on each machine. These three move with the device whichever recurrence kernel runs.

### The refutation

- If the chunked kernel were the device-sensitive operation, the sequential runs would agree across the machines. They differ at 18 positions, as many as the chunked runs. **Rank 1 of `## Position-level comparison` is refuted as the source of the device effect.**
- Switching the kernel is itself a change of arithmetic of the same size (16 positions on the M2, 18 on the M3). It does not touch the device effect.
- The equal counts 3887 and 3887 are 8 gains against 8 losses. They are no sign that the device effect is gone.
- The sequential path does not bring asirl closer to mlx_lm: 19 and 21 differing positions against 15 and 17 with the chunked path. Only the per-prompt first-differing pattern now matches mlx_lm's, and that is a coarse figure.

### What mlx_lm's graph computes in

That earlier section said asirl and mlx_lm run the same kernels apart from the recurrence. That is wrong in one respect that matters: **they do not run them in the same type.**

- The harness's MLX rung wraps each of the 168 nvfp4 layers in `ScaledQuantizedLinear` (`bench/mlx/gen.py:128-130`, `740-753`, `756-767`). Its call is `super().__call__(x) * self.global_scale`, and the global scale is a float32 array.
- MLX promotes `bfloat16 × float32 array` to float32. Measured on this machine with the venv's mlx 0.32.4, without a model: the product is float32, `bf16 + product` is float32, and `mx.fast.rms_norm` of it is float32.
- So from layer 0's first scaled projection on, mlx_lm's forward runs in float32:
  - the residual stream (`mlx_lm/models/qwen3_5.py:238-239`) and every RMS norm;
  - the mxfp8 projections, rotary positions and SDPA of the eight full-attention layers;
  - the gated delta kernel (`InT = q.dtype`, `mlx_lm/models/gated_delta.py:442`, `483-486`);
  - the gated norm, since `precise_swiglu` returns `h.dtype` (`qwen3_next.py:64-71`, `models/activations.py:14-18`).
- asirl casts each scaled product back to the input's type (`runtime/src/mlx/quantized_linear.rs:160-168`). Its input is bf16, so its residual stream, norms, projections, attention and MLP all run in bf16. asirl casts the recurrence output and the gated norm to bf16 as well (`runtime/src/mlx/decoder_qwen35.rs:346`, `350`).
- asirl's module header says this cast back is what "the harness's MLX configuration did" (`quantized_linear.rs:24-27`). The harness does not cast back.

| Stage, layers ≥ 1 | asirl | mlx_lm `nvfp4mo_mxfp8` |
|---|---|---|
| Residual stream, input and post norms | bf16 | float32 |
| nvfp4 projections (x) | bf16 → product × scale in float32 → **bf16** | float32 → product × scale → float32 |
| mxfp8 attention projections, RMS q/k norms, rope, SDPA | bf16 | float32 |
| Conv and `silu` over `qkv` | bf16 | float32 |
| q, k, v, β, decay into the recurrence | float32 (cast) | float32 |
| Recurrence output | float32 → **bf16** (`decoder_qwen35.rs:346`) | float32 |
| Gated norm output | **bf16** (`decoder_qwen35.rs:350`) | float32 |
| Head input, scores | float32 (cast, `decoder.rs:209`) | float32 |

So the recurrence, asirl's only kernel of its own choosing, is the one stage where asirl and mlx_lm share the type. That fits it not being the device-sensitive stage.

### The type pattern across every MLX rung measured on both machines

From the committed records of the sessions `20261122T170315Z` (M2) and `20261124T103459Z` (M3). Activation type as read from the code above. The prompts column counts prompts whose `first_differing_position` or `tie_positions_differing` changed between the machines, a lower bound on moved positions.

| Rung | Activations | M2 → M3 equal | Prompts with changed figures | Raw file byte-equal |
|---|---|---|---|---|
| MLX `bf16` | bf16 | 4070 → 4069 | 7 | no |
| MLX `q8_g64` (affine, no global scale) | bf16 | 4051 → 4054 | 10 | no |
| MLX `q4_g64` | bf16 | 3778 → 3774 | 3 | no |
| MLX `nvfp4_g16` (global scale) | float32 | 3828 → 3828 | 0 | yes |
| MLX `nvfp4_mxfp8` | float32 | 3873 → 3873 | 0 | yes |
| MLX `nvfp4s_mxfp8` | float32 | 3883 → 3883 | 0 | no; picks not checked, the M3 raw file is not here |
| MLX `nvfp4mo_mxfp8` | float32 | 3886 → 3886 | 0 | no; picks identical at all 4096 positions |
| Ollama's file through mlx_lm | float32 after layer 0 | 3886 → 3885 | 1 | no; 1 pick moved |
| asirl `mlx-nvfp4mo_mxfp8`, chunked | **bf16** | 3887 → 3883 | 2 | 18 picks moved |
| asirl, sequential | **bf16** | 3887 → 3887 | — | 18 picks moved |

The 14B's MLX rungs carry no global scale and run bf16. All three move: `q8_g64` +6, `q4_g64` −6, `bf16` −1 (decision 261129-1046, table).

**Every MLX graph whose activations are bf16 moves between the machines. Every one whose activations are float32 holds at the pick level, Ollama's file apart by one pick.** asirl is on the bf16 side. This is a pattern over ten MLX graphs of two models, not a trace. The kernel that carries it is not identified.

### What the dispatch and the metallib rule out

- **Generation-gated dispatch, re-checked.** The only gates on the GPU generation in MLX 0.32.4's Metal backend are:
  - `quantized.cpp:89-125` (the qmv batch limit), `:492-493` (generation 17) and `:546-548` (`qmv_wide` for affine);
  - `matmul.cpp:1401-1440` (`gemv_wide`, generation ≥ 15);
  - the NAX gates (`device.cpp:978-995`, generation ≥ 17).

  The size-letter gates are equal on both machines (`s`). In the prompt pass, every product has M ≥ 343. Each head block has 256 rows, and the last block of a sequence has at least 53 (g-009: 565 rows), above every batch limit (at most 15). `in_proj_a` and `in_proj_b` are dense with N = 32, not a GEMV. The convolution takes `depthwise_conv_1D_gpu` (`conv.cpp:1561-1563`). None of the gates is reached, by either graph. **So the device effect is not a different kernel choice. It is the same kernel computing different bits on Apple9, and by the pattern above it does so only in its bfloat16 instantiations.**
- **The metallib build, on the M2.** asirl's `mlx.metallib` and the venv's are two builds of the same MLX 0.32.4. Both hold the same 10 887 kernel names, and both sequential kernels carry `llvm.fmuladd.f32` and `air.simd_sum.f32`.

  | | asirl's own (`35038e2f4c6f9b4d…`) | the venv's (`c6d7a3facb835688…`) |
  |---|---|---|
  | Metal frontend | `32023.922.4` | `32023.883` |
  | AIR | `air64_v29-apple-macosx27.0.0` | `air64_v28-apple-macosx26.2.0` |
  | Size | 215 960 800 bytes | 214 156 448 bytes |

  The measurement ran the venv's metallib beside a byte-identical copy of the runner (`643ea06095847317…`). It used a shadow root of links into the checkout, `/Users/kai/.fusion-tmp/c73c0e62/pipmetal-root`. The result is byte-identical to the own-metallib run (`582f7177…`).
  - A dangling link in its place made the load fail, naming the shadow path. So the copied runner reads the library beside itself.
  - On Apple8, the two builds therefore compute the same picks.
  - The two seq runs on the M2, 1 h 23 min apart, also show asirl's sequential path to be bit-deterministic on the M2.

  Whether Apple9 lowers AIR v29 and v28 alike is not measured.
- **The float32 head** (`decoder.rs:209`) is no asymmetry: mlx_lm's head input is float32 as well. And a head-only perturbation of float32 rounding size would tip far fewer than one position. Near zero, the reference holds about 760 positions per unit of margin (38 below 0.05). A logit change of about 3e-5 therefore tips about 0.02 positions.

### Root cause, ranked (third revision)

| Rank | Candidate | For | Against | Decided by |
|---|---|---|---|---|
| 1 | **asirl runs MLX's kernels in bf16, and one or more of their bfloat16 instantiations computes different bits on Apple9 than on Apple8.** macOS 27.2.1 is still confounded with the chip. The bf16 kernels asirl runs at every layer that mlx_lm's float32 rungs never run in bf16: `sdpa` (`fast_scaled_dot_product_attention`, `decoder_qwen35.rs:386`), `rope` (380-381), `rms_norm` at layers ≥ 1 (274, 285, 347, 376-377), the mxfp8 `qmm` with bf16 x (367, 371-372, 389), the nvfp4 `qmm` with bf16 x at layers ≥ 1, the depthwise conv and the bf16 elementwise kernels (`silu`, `sigmoid`, `multiply`, `add`). | The type pattern holds over ten MLX graphs of two models. The recurrence, the one stage where asirl already shares mlx_lm's type, was swapped without touching the effect. Three of the moved positions move identically under both recurrence kernels. Every file input is bit-equal (finding 2). | No M3 raw file of a bf16 mlx_lm rung is here, so their movement is known per prompt only. mlx_lm's float32 rungs run layer 0's input norm and its nvfp4 `qkv`/`z` products with bf16 x and stay invariant, so those two are the less likely members. The mechanism is not shown. | Experiment E2; E3 names the kernel |
| 2 | asirl is not deterministic run to run on the M3 | There is one asirl run per recurrence path on the M3. | asirl is bit-stable across five M2 runs on two paths. mlx_lm is bit-identical between the machines. | E1, first run |
| 3 | asirl's metallib build (AIR v29, macOS 27.0 target) lowers differently on Apple9 from the venv's (AIR v28) | The builds differ in frontend, AIR version and target. | They compute byte-identical results on the M2. | E1, second run |
| 4 | macOS 27.2 against 27.2.1 as a cause of its own | It is confounded with the chip on every record. | It can act only through some kernel, and the pattern localises that to bf16 ones. | Unchanged: an OS-matched pair of runs (recommendation 3 above) |
| — | The recurrence kernel (chunked or sequential), generation-gated dispatch, the float32 head, the build or the memory limit | — | Refuted or ruled out above, or by findings 2, 3 and 5. | — |

### The deciding experiments

**E1. No code change and no rebuild, on the M3 Max.** It needs about 3 minutes of GPU time and decides ranks 2 and 3. It repeats asirl's sequential run with asirl's own metallib, then runs it with the venv's metallib beside a copy of the same runner, in a shadow root outside the checkout. It waits for a one-minute load below 3.0 before each run. Outputs go to `/Users/kai/Probing/asirl/m3-gdn-metallib`, nothing under `bench/results/` or `build/closeness-raw/`. The command prints the metallib's and the runner's SHA-256 and each new file's picks digest.

```
R=/Users/kai/Probing/asirl/asima; X=/Users/kai/Probing/asirl/m3-gdn-metallib; S=$X/root; PIP=$R/bench/.venv/lib/python3.11/site-packages/mlx/lib/mlx.metallib; w(){ until sysctl -n vm.loadavg | awk '{gsub(",",".",$2); exit !($2 < 3.0)}'; do sleep 30; done; }; mkdir -p $S/build/asirl-go $X/own-repeat $X/pip && cd $R && git rev-parse --short HEAD && shasum -a 256 $PIP build/asirl-go/asirl-runner && for e in $(ls -A | grep -vx -e build -e .git -e .claude -e fusion-workbench -e target -e tmp); do ln -sfn $R/$e $S/$e; done && for e in $(ls -A build | grep -vx asirl-go); do ln -sfn $R/build/$e $S/build/$e; done && cp -p build/asirl-go/asirl-runner $S/build/asirl-go/asirl-runner && ln -sfn $PIP $S/build/asirl-go/mlx.metallib && w && GATED_DELTA_CHUNK=1 python3 -B -m bench.harness.configurations --project asirl --model qwen3.5-9b --candidate mlx-nvfp4mo_mxfp8 --raw $X/own-repeat/raw --closeness $X/own-repeat/closeness --selection $X/own-repeat/selection > $X/own-repeat/run.log 2>&1; w; cd $S && GATED_DELTA_CHUNK=1 python3 -B -m bench.harness.configurations --project asirl --model qwen3.5-9b --candidate mlx-nvfp4mo_mxfp8 --raw $X/pip/raw --closeness $X/pip/closeness --selection $X/pip/selection > $X/pip/run.log 2>&1; cd $R && python3 -c "import json,hashlib,sys; [print(hashlib.sha256(json.dumps([(p['id'],p['most_likely']) for p in json.load(open(f))['prompts']]).encode()).hexdigest()[:16], f) for f in sys.argv[1:]]" $X/own-repeat/raw/qwen3.5-9b/*.json $X/pip/raw/qwen3.5-9b/*.json
```

| Own-metallib repeat | Venv-metallib run | Reading |
|---|---|---|
| ≠ `8d2d51ec56b30073` | — | Rank 2: asirl is nondeterministic on the M3. The device comparison is then noise, and the nondeterminism is the finding. |
| = `8d2d51ec56b30073` | = `3e9a665f2b190adf` (the M2's) | Rank 3: asirl's metallib build carries the device effect. |
| = `8d2d51ec56b30073` | = `8d2d51ec56b30073` | Ranks 2 and 3 are ruled out, and rank 1 stands. Go to E2. |
| = `8d2d51ec56b30073` | a third digest | Both builds are device-sensitive in different ways. Rank 1 still stands. |

If the venv's metallib on the M3 has another SHA-256 than `c6d7a3fa…`, the second run reads a different build, and the reading must say so.

**E2. A code change, for code-implementer; not implemented here.** It runs asirl in mlx_lm's types and decides rank 1. The switch is read once from the environment, for example `ASIRL_MLX_F32_ACTIVATIONS=1`. Unset, nothing changes, so the shipped path and its records stay as built. The edits:

1. `runtime/src/mlx/quantized_linear.rs:160-168`: with a global scale, return the float32 `scaled` whatever `x`'s type. This drops the cast back at line 167.
2. `runtime/src/mlx/decoder_qwen35.rs:346`: keep the recurrence output float32. `fast_rms_norm` with the bf16 weight then yields float32, as in mlx_lm.
3. `runtime/src/mlx/decoder_qwen35.rs:350`: keep `gated` float32. This is mlx_lm's `precise_swiglu`, which returns `h.dtype`.
4. Nothing else. MLX's promotion then carries float32 through as it does in mlx_lm:
   - the residual add at layer 0;
   - the dense `in_proj_a`/`in_proj_b`, float32 x against bf16 weights;
   - the concatenation and depthwise conv over a float32 `qkv`;
   - the mxfp8 attention projections, norms, rope and SDPA.

   The embedding stays bf16, as in mlx_lm (mxfp8, no global scale).

Rebuild on both machines. Run the 9B closeness with the switch, once chunked and once with `GATED_DELTA_CHUNK=1`, on each machine.

| Outcome | Reading |
|---|---|
| Picks are identical between M2 and M3 on both recurrence paths | Rank 1 is confirmed: the device effect lives in MLX's bf16 kernels. |
| As above, and asirl with `GATED_DELTA_CHUNK=1` equals mlx_lm at (nearly) every position | The remaining asirl–mlx_lm difference was the type as well. The recurrences then differ only by `simd_sum` against mlx_lm's written butterfly and its packed layout, which mlx_lm states are bit-identical on current GPUs (`gated_delta.py:153-160`, `247-266`). |
| M2 and M3 still differ | Rank 1 is refuted. Go to E3. |

Cost, unmeasured: float32 activations double the bytes of every norm and elementwise kernel. Every product then takes the float32-input `qmm` and steel instantiations. The speed claim needs new timing records.

**E3. A debug dump, for code-implementer; only if E2 does not settle the question.** It names the kernel either way.

- **Trigger and output.** One environment variable naming an output file, read once, for example `ASIRL_MLX_TAPS=<path>`. Unset, nothing is evaluated early. Set, `DecoderQwen35::hidden` evaluates each tap below for the first `prompt` call only. It writes one JSON line per tap: `{layer, tap, dtype, shape, sha256}`, the SHA-256 (`crate::sha256`) over the array's bytes. A bf16 array is digested as its exact float32 copy.
- **Taps.**
  - the embedding;
  - per layer: `input_norm`;
  - linear-attention layers: `qkv`, `z`, `b`, `a`, `conv_silu`, `q_norm`, `k_norm`, `beta`, `decay`, `gdn_out`, `gdn_state`, `gated_norm`, `out_proj`;
  - full-attention layers: `q_proj`, `k`, `v`, `q_norm`, `k_norm`, `q_rope`, `k_rope`, `sdpa`, `gated`, `o_proj`;
  - per layer again: `h`, `post_norm`, `mlp_gate`, `mlp_up`, `mlp_down`, `layer_out`;
  - the final norm, and the first head block's scores.
- **Run.** One prompt, g-007 (452 rows, 4 of the 18 moved positions), on both machines, at the shipped types.
- **Reading.** The first tap whose digest differs between the machines, while its inputs' taps agree, is the device-sensitive kernel.
- **Check.** asirl uses no `mlx::compile`, so evaluating intermediates schedules the same kernels. To confirm it, compare the dump run's picks with a run without the dump on the same machine.

Order: E1 first, because it is cheap and guards both later experiments. Then E2, which may also be the fix. E3 only if E2 does not settle the question.

### What this means for decision 261129-1046

The decision record is not edited here. The following should change in it:

- **Option 6 loses its premise.** Its text names the chunked `fast_gated_delta_update` as the main source and says the sequential path "addresses the reason the two machines differ". That is refuted. Its line "If the cause is right, the M2 and M3 counts would then agree" has now been met, at 3887 and 3887, while 18 picks still differ. Equal counts are not evidence of a fix.
- **As a workaround, `GATED_DELTA_CHUNK=1` would pass on both machines**, at 3887 with one position of headroom. That pass on the M3 is luck of the same size as the failure it replaces (8 gained, 8 lost). The figures are not of record.
- **If E2 confirms rank 1, an option 6′ replaces option 6:** float32 activations as the harness's MLX rungs run them. That is then the option the evidence supports as "fix the cause". It needs a runtime change, new closeness, nvfp4 and timing records on both machines, and a speed cost that is unmeasured. It probably also raises part (a), the agreement with mlx_lm.
- **Options 2 to 5 read the comparison rungs' movements as device noise in general.** The pattern confines that noise to bf16-activation graphs. Option 3's t = 6 comes from the 14B's bf16 MLX rungs, so it measures the noise of bf16 graphs.
- **The Recommendation's first sentence** ("mostly a property of one kernel asirl calls") should name the activation type instead, pending E2. Its second ("mlx_lm … shows that this movement is avoidable") stands. The reason is now known: that rung runs in float32.
- **The 9B figure table** could carry asirl's sequential runs, 3887 on both machines, as a measurement that is not of record.

### Recommendation

This is the analyst's own recommendation, not a finding:

1. Run E1 on the M3 Max now. It needs no code and no rebuild.
2. Route E2 to code-implementer behind an environment switch that leaves the shipped path unchanged. Keep decision 261129-1046 open until E2 has a result on both machines.
3. Do not take `GATED_DELTA_CHUNK=1` into the routing on the strength of the 3887/3887 pair.
4. The header of `runtime/src/mlx/quantized_linear.rs:24-27` misstates what the harness's MLX rung does. That is worth an issue for code-implementer whatever E2 shows. It is not filed here, because the caller asked for analysis only.

### Sources of this section

- The three raw files of the table above, and `build/closeness-raw/qwen3.5-9b/20261125T151728Z-…`, `20261127T220312Z-…`, `20261122T170315Z-mlx-nvfp4mo_mxfp8.json`, `20261124T103459Z-mlx-nvfp4mo_mxfp8.json`, `20261122T170315Z-mlx-ollama-nvfp4.json`, `20261124T103459Z-mlx-ollama-nvfp4.json`
- `bench/results/closeness/qwen3.5-9b/20261122T170315Z-mlx-*.json`, `20261124T103459Z-mlx-*.json`
- `runtime/src/mlx/decoder_qwen35.rs:270-390`, `runtime/src/mlx/decoder.rs:198-213`, `415-440`, `runtime/src/mlx/quantized_linear.rs:21-32`, `145-172`, `runtime/src/mlx/mod.rs:61-85`, `206-251`
- `bench/mlx/gen.py:120-145`, `170-180`, `740-767`; `bench/.venv/lib/python3.11/site-packages/mlx_lm/models/qwen3_5.py:95-240`, `qwen3_next.py:58-71`, `gated_delta.py:1-60`, `140-280`, `436-486`, `600-647`, `models/activations.py:10-18`
- MLX v0.32.4 (`36969c09`): `backend/metal/gated_delta_update.cpp:15-30`, `180-210`; `kernels/gated_delta_update.h:70-95`, `265-365`; `conv.cpp:205-320`, `1493-1600`; `matmul.cpp:1401-1440`; `quantized.cpp:89-125`, `492-493`, `546-548`; `device.cpp:110-232`, `978-995`; `kernels/CMakeLists.txt:1-60`
- `bench/results/mlxc-build/20261116T220054Z.json`; `bench/harness/adapters/asirl.py:80-100`, `230`, `367`, `483-496`; `bench/asirl-go/main.go:845-846`
- The two metallibs (`bench/vendor/mlx-c/build/mlx.metallib`, `bench/.venv/lib/python3.11/site-packages/mlx/lib/mlx.metallib`), read with `strings` for kernel names and AIR triples
- The measurement's outputs under `/Users/kai/.fusion-tmp/c73c0e62/pipmetal-out/`

### Open questions of this section

- [ ] Is asirl deterministic on the M3 Max, and do the two metallib builds agree there? (E1)
- [ ] Does running asirl in mlx_lm's float32 types remove the M2/M3 difference? (E2)
- [ ] Which bf16 kernel computes differently on Apple9, and is it the chip or macOS 27.2.1? (E3, then an OS-matched run)
- [ ] How many picks do mlx_lm's bf16 rungs move between the machines? This needs their M3 raw files, `20261124T103459Z-mlx-{bf16,q8_g64,q4_g64}.json`, copied from the M3 checkout. No GPU is needed.
