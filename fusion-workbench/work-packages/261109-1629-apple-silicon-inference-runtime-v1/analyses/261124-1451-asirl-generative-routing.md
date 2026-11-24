# Analysis: the generative routing of both chip classes (layer plan step 19)

**Date:** 2026-11-24 14:51
**Type:** Document Study (records read against a stated rule), with a Gap finding on the M3 class's Ollama figure
**Status:** Complete
**Requested by:** orchestrator
**Cross-references:** `261115-1524-plan-asirl-three-backend-layer-v1.md` (step 19), `261109-1644-plan-apple-silicon-inference-runtime-v1.md` (step 54), `261116-2028-plan-asirl-m2-floor-m3-machine-and-apple9-variants-v1.md` (steps 35, 37), `261115-1226-spec-asirl-three-backend-layer-v1.md` (`## Model set of version 1`, `## Measurement protocol` steps 7 to 11, C3, C7.3, C8, `## Stops when`), `261115-1928-modelopt-nvfp4-global-scale-of-fused-groups.md`, `261114-2043-phase-f-scope-under-asirl.md` (C4, C5, C10 to C12), `261114-2125-item-8-four-answers-cost-and-support.md` (C4, C9), `261115-1705-own-quantisation-library-routines-or-rust-reimplementation.md` (`## Recommendation`), `261112-0706-baseline-of-the-comparison-projects.md`, commits `6158bef` (the M2 Max's screenings under the verdict) and `f208239` (the M3 Max's)

## Question

Which backend and which quantisation scheme does step 19's rule name for qwen3.5:9b and ministral-3:14b on each chip class, read from each machine's records alone? Which session or screening measured each choice? Which configuration is each model's 16 GB evidence? Does the step's approval condition hold?

The approval condition has two clauses. Clause (a): the rule names, for the 9B on either class, anything other than MLX in the recipe `nvfp4mo_mxfp8`. Clause (b): the two classes name different backends for one generative model.

## Scope

Records read, all under `bench/results/`, every figure taken from the files:

| Class | Machine id | Selection records (the screenings under `P54`'s verdict) | Closeness records |
|---|---|---|---|
| M2 | `apple-m2-max-64gb` | `selection/qwen3.5-9b/20261122T151319Z-llamacpp.json`, `…/20261122T170315Z-mlx.json`; `selection/ministral-3-14b/20261122T155551Z-llamacpp.json`, `…/20261122T180025Z-mlx.json` (commit `6158bef`) | `closeness/<model>/<the same session ids>-*.json` |
| M3 | `apple-m3-max-128gb` | `selection/qwen3.5-9b/20261124T091611Z-llamacpp.json`, `…/20261124T103459Z-mlx.json`; `selection/ministral-3-14b/20261124T094757Z-llamacpp.json`, `…/20261124T112649Z-mlx.json` (commit `f208239`) | `closeness/<model>/<the same session ids>-*.json`; Ollama's own adapter: `closeness/qwen3.5-9b/20261124T091604Z-ollama-default.json`, `closeness/ministral-3-14b/20261124T091606Z-ollama-default.json` |

Also read: the M2 Max's baseline records `baseline/qwen3.5-9b/20261111T1306{44,49,59}Z-*.json` and `…/20261112T190949Z-ollama.json`, `baseline/ministral-3-14b/20261111T18{1959,2007,2021}Z-*.json` and `…/20261112T194400Z-ollama.json`. These are legacy records: no `machine.id`, `machine.chip` "Apple M2 Max", read as the M2 Max's by the legacy rule. Also read: `kernel-bounds/generation.json` (`kv_cache_bytes`), `bench/harness/closeness_generation.py` (`BARS`, `passes`), `bench/harness/stats.py` (`lead_test`), and `bench/harness/baseline_check.py` (how the participation flag is read). File sizes were summed from the files that the M2 records name on this checkout. The M3 records name the same files: their SHA-256 sets are identical for every rung sized below.

Every id the dispatch named was confirmed against the directory listings. None was wrong.

Tree: HEAD `84f3f91c575d70cdb87e83deb241092d58932ed2` (2026-11-24 14:46:31 +0100), branch `main`, `git status -sb`: `main...origin/main [ahead 1]`. The working tree changes lie only under `fusion-workbench/`, and `bench/results/` is clean. The M3 records were last changed in `f208239` and the M2 selection records in `6158bef`, both contained in HEAD.

Bars (`closeness_generation.py` `BARS`): 9B 0.94873046875 = 3 886 of 4 096 positions; 14B 0.943603515625 = 3 865 of 4 096. A share equal to the bar passes (`passes`: `share >= bar`). Position counts below are share × 4 096. They are exact, because every share is a multiple of 1/4 096.

## Findings

### 1. The rungs per model and class

Screening = three timed runs after a warm-up, in the project's own `make configurations` session. Median in seconds, with the range (slowest minus fastest) in parentheses. "never timed" is the selection record's own reason for the Ollama stand-in.

**qwen3.5:9b**

| Project | Rung | M2: positions, verdict | M2 screening | M3: positions, verdict | M3 screening | Weight files |
|---|---|---|---|---|---|---|
| MLX | `nvfp4mo_mxfp8` | 3 886, pass (the bar) | **187.419 (1.472)**, selected | 3 886, pass (the bar) | **131.722 (0.532)**, selected | 5.794 GiB |
| MLX | `q8_g64` | 4 051, pass | 207.957 (1.657) | 4 054, pass | 159.626 (0.509) | 8.861 GiB |
| MLX | `bf16` | 4 070, pass | 338.330 (5.808) | 4 069, pass | 285.108 (0.081) | 16.678 GiB |
| MLX | `nvfp4s_mxfp8` | 3 883, fail | dropped | 3 883, fail | dropped | 5.794 GiB |
| MLX | `nvfp4_mxfp8` | 3 873, fail | dropped | 3 873, fail | dropped | 5.794 GiB |
| MLX | `nvfp4_g16` | 3 828, fail | dropped | 3 828, fail | dropped | 6.054 GiB |
| MLX | `q4_g64` | 3 778, fail | dropped | 3 774, fail | dropped | 4.692 GiB |
| MLX (stand-in) | `ollama-nvfp4` (Ollama's file) | 3 886, pass | never timed | **3 885, fail** | never timed | n/a |
| llama.cpp | `q8_0` | 4 065, pass | 244.749 (1.450), selected | 4 066, pass | 171.233 (0.520), selected | 9.114 GiB |
| llama.cpp | `bf16` | 4 083, pass | 358.144 (0.220) | 4 078, pass | 284.765 (0.114) | 17.143 GiB |
| llama.cpp | `q4_k_m` | 3 866, fail | dropped | 3 866, fail | dropped | 5.383 GiB |

**ministral-3:14b**

| Project | Rung | M2: positions, verdict | M2 screening | M3: positions, verdict | M3 screening | Weight files |
|---|---|---|---|---|---|---|
| llama.cpp | `q8_0` | 4 067, pass | **202.600 (0.711)**, selected | 4 067, pass | 142.894 (0.847), selected | 13.373 GiB |
| llama.cpp | `q5_k_m` | 3 973, pass | 223.389 (4.115) | 3 973, pass | 150.378 (2.265) | 8.960 GiB |
| llama.cpp | `bf16` | 4 086, pass | 260.304 (3.872) | 4 085, pass | 183.457 (0.696) | 25.165 GiB |
| llama.cpp | `q4_k_m` | 3 864, fail | dropped | 3 863, fail | dropped | 7.673 GiB |
| llama.cpp (stand-in) | `ollama-q4_k_m` (Ollama's file) | 3 865, pass | never timed | **3 863, fail** | never timed | 7.671 GiB |
| MLX | `q8_g64` | 4 051, pass | 205.977 (1.267), selected | 4 057, pass | **134.911 (0.128)**, selected | 13.365 GiB |
| MLX | `bf16` | 4 064, pass | 237.519 (0.712) | 4 063, pass | 178.346 (0.111) | 25.157 GiB |
| MLX | `q4_g64` | 3 758, fail | dropped | 3 752, fail | dropped | 7.076 GiB |

The verdicts agree rung for rung across the two machines, with one exception: Ollama's own files. The shares do not agree. The same file on the same project version reads up to six positions apart between the machines (14B MLX `q8_g64`: 4 051 against 4 057). Only `nvfp4mo_mxfp8`, `nvfp4s_mxfp8`, `nvfp4_mxfp8`, `nvfp4_g16`, 9B llama.cpp `q4_k_m` and 14B llama.cpp `q8_0`/`q5_k_m` read identically on both machines.

### 2. Ollama's figure of record, and its participation per machine

**M2 Max.** The figures of record are the repeated, cache-defeated baseline sessions, each with Ollama alone in the session. For the 9B: `baseline/qwen3.5-9b/20261112T190949Z-ollama.json`, 169.718 s (spread 13.499), runner `mlx` on Ollama's nvfp4 file. For the 14B: `baseline/ministral-3-14b/20261112T194400Z-ollama.json`, 203.333 s (spread 30.344), runner `llamacpp` on Ollama's Q4_K_M file. The runner is read from `project_details.runner` in both records. Ollama's files pass their own bars at equality in this checkout's M2 screenings: `closeness/qwen3.5-9b/20261122T170315Z-ollama-default.json` reads 3 886 (pass), and `closeness/ministral-3-14b/20261122T155551Z-ollama-default.json` reads 3 865 (pass). On the M2 Max, Ollama is therefore an admitted competitor for both models, as step 19 states.

**M3 Max.** Four records exist, and none of them is a timing:

- Ollama's own adapter: `20261124T091604Z-ollama-default.json` (9B) and `20261124T091606Z-ollama-default.json` (14B), `status: not_measurable`, reason "the adapter returns no scores: OllamaAdapter returns no scores", `verdict_does_not_decide_participation: true`. These are the output of step 35's `make configurations PROJECT=ollama PART=generation`.
- The stand-ins through the libraries, over the same Ollama blobs (identical SHA-256 to the M2's): `qwen3.5-9b/20261124T103459Z-ollama-default.json` reads 0.948486328125 = 3 885, **fail, one position short**. `ministral-3-14b/20261124T094757Z-ollama-default.json` reads 0.943115234375 = 3 863, **fail, two positions short**. Both carry `verdict_does_not_decide_participation: true` and the note "the configuration is taken as ax-k2-1 runs it whatever the figure".
- No Ollama timing of either generative model on the M3 Max exists anywhere under `bench/results/`. Every M3 file naming Ollama is one of the four closeness records above. Step 35 ran no Ollama timing, and the M3 Max's generation compare sessions with Ollama are step 37 of the companion plan.

**How the rule treats this.** The verdict does not decide Ollama's participation. The flag says so, `baseline_check.py` exempts a flagged record from the fail check, and spec C3's fifth criterion names Ollama as a competitor "as ax-k2-1 runs it" on each machine, apart from "every other admitted comparison configuration". So Ollama remains a competitor on the M3 Max, and the one-position and two-position shortfalls do not remove it. Whether it counts as *admitted* in step 19's routing rule is a separate question. Protocol step 8 says a configuration that fails the bar "does not count, whatever its speed". Step 19's sentence "Ollama's own file passes its own bar at equality and is therefore an admitted competitor" rests on a premise that holds on the M2 Max and does not hold on the M3 Max. The records settle neither reading. For the routing the gap matters in one cell only, and Finding 3 states which.

### 3. The rule applied, once per machine

The rule is: the backend of the fastest admitted foreign configuration over llama.cpp and MLX, with Ollama's backend counted as its runner's (MLX for the 9B, llama.cpp's engine for the 14B). The scheme is the rung's, named as the rung is named.

| Model | Class | Fastest admitted rung of llama.cpp and MLX | Runner-up | Ollama | Backend named | Scheme | Measured by |
|---|---|---|---|---|---|---|---|
| qwen3.5:9b | M2 | MLX `nvfp4mo_mxfp8` 187.419 | MLX `q8_g64` 207.957; llama.cpp `q8_0` 244.749 | 169.718 (13.499), runner MLX, admitted | **MLX** | **`nvfp4mo_mxfp8`** | screening of selection `20261122T170315Z` (MLX) |
| qwen3.5:9b | M3 | MLX `nvfp4mo_mxfp8` 131.722 | MLX `q8_g64` 159.626; llama.cpp `q8_0` 171.233 | no timing; stand-in 3 885, fail | **MLX** | **`nvfp4mo_mxfp8`** | screening of selection `20261124T103459Z` (MLX) |
| ministral-3:14b | M2 | llama.cpp `q8_0` 202.600 | MLX `q8_g64` 205.977 | 203.333 (30.344), runner llama.cpp, admitted | **llama.cpp** | **`q8_0`** | screening of selection `20261122T155551Z` (llama.cpp) |
| ministral-3:14b | M3 | MLX `q8_g64` 134.911 | llama.cpp `q8_0` 142.894 | no timing; stand-in 3 863, fail | **MLX** (on the timed records) | **`q8_g64`** | screening of selection `20261124T112649Z` (MLX) |

**9B, both classes.** On the M2 Max, Ollama's figure is lower than every library rung. Its runner is MLX, so it names the backend the fastest library rung names. The scheme is the same either way. The spec rules that Ollama's pre-quantised file is a comparison configuration and not a model file of asirl (C3, `### Decisions made`). The rung reproducing that file's recipe from the published weights is `nvfp4mo_mxfp8`: the analysis `261115-1928-…` reports 0.999949 of blocks equal and all 168 global scales equal. Its share matches the stand-in's to the position on the M2 Max: 3 886, and 0.9531442663378545 outside the tie positions, for both. On the M3 Max, Ollama has no figure. It cannot change the backend for the 9B, because its runner is MLX. The routing is MLX `nvfp4mo_mxfp8` on both classes, and the margin is wide: the runner-up `q8_g64` is 20.5 s slower on the M2 Max and 27.9 s slower on the M3 Max, against screening ranges under 1.7 s.

**14B, M2.** llama.cpp `q8_0` is the fastest admitted rung, 3.377 s (1.67 percent) ahead of MLX `q8_g64`. The larger of the two screening ranges is 1.267 s. Ollama, at 203.333 s, is slower than `q8_0` by median, and its runner is llama.cpp in any case. The same order holds in the M2 Max's one same-session timing of the two rungs, baseline `20261111T182007Z` (all loaded, llama.cpp and MLX alternating, ten runs each): llama.cpp `q8_0` 202.868 (1.188), MLX `q8_g64` 206.299 (1.785). The gap there is 3.430 s, which exceeds 1.785, so llama.cpp leads by `stats.py` `lead_test`.

**14B, M3.** MLX `q8_g64` is the fastest admitted rung, 7.983 s ahead of llama.cpp `q8_0`. That is 5.59 percent of llama.cpp's median. The screening ranges are 0.128 s (MLX) and 0.847 s (llama.cpp), and the runs do not overlap: MLX 134.857 to 134.985 s, llama.cpp 142.491 to 143.338 s. The order is the reverse of the M2 Max's. On each machine the gap exceeds the larger screening range: 3.377 s against 1.267 s on the M2 Max, and 7.983 s against 0.847 s on the M3 Max.

Neither the rule nor the records say how variation is judged between two screenings. Step 19's rule names the fastest rung by median and has no variation clause. The selection's own reason is "the lowest screening median". The protocol's "beyond variation" (step 7) is defined over the ten timed runs of one session with the projects alternating. The two projects' screenings are separate sessions of three runs each, about two hours apart on each machine (M2: `T155551Z` and `T180025Z`; M3: `T094757Z` and `T112649Z`). The lead-test arithmetic applied to the screening runs is therefore an indicator and not the protocol's test. The M3 Max has no same-session timing of the two 14B rungs. On the M2 Max one exists, and it agrees with the screening.

**Ollama on the M3 class.** The M3 reading of the 14B rests on the llama.cpp and MLX rungs alone. Ollama's 14B runner is llama.cpp's engine. If an M3 Ollama figure existed, counted as admitted under Finding 2, and fell below 134.911 s, the rule would name llama.cpp for the M3 class and clause (b) would not fire. No such figure exists, so step 19's reading of "Ollama's figure there" is empty on the M3 Max. Speculation, labelled as such: on the M2 Max, Ollama's 14B figure (203.333 s) sat beside llama.cpp `q8_0` (202.600 to 202.868 s) and 1.3 percent below MLX `q8_g64`. On the M3 Max the library ordering itself reversed. The M2 relation therefore says nothing reliable about where Ollama would fall against 134.911 s.

### 4. The baseline medians of the rungs the baseline timed (M2 Max only, legacy records)

Ten timed runs each; sessions as named. These figures predate the verdict and the screenings, and they decide nothing here.

| Model | Rung | Session | Median (spread) |
|---|---|---|---|
| 9B | llama.cpp `q4_k_m` | `20261111T130644Z` | 202.329 (12.019) |
| 9B | MLX `q4_g64` | `20261111T130644Z` | 141.235 (5.261) |
| 9B | llama.cpp `q8_0` | `20261111T130649Z` | 265.449 (29.969) |
| 9B | MLX `q8_g64` | `20261111T130649Z` | 222.425 (18.502) |
| 9B | llama.cpp `bf16` | `20261111T130659Z` | 358.473 (5.388) |
| 9B | MLX `bf16` | `20261111T130659Z` | 333.884 (33.036) |
| 9B | Ollama default (nvfp4, MLX runner) | `20261112T190949Z` (figure of record; `20261111T130644Z` 156.016 superseded) | 169.718 (13.499) |
| 14B | llama.cpp `q4_k_m` | `20261111T181959Z` | 192.217 (2.110) |
| 14B | MLX `q4_g64` | `20261111T181959Z` | 175.571 (6.703) |
| 14B | llama.cpp `q8_0` | `20261111T182007Z` | 202.868 (1.188) |
| 14B | MLX `q8_g64` | `20261111T182007Z` | 206.299 (1.785) |
| 14B | llama.cpp `bf16` | `20261111T182021Z` | 265.593 (24.316) |
| 14B | MLX `bf16` | `20261111T182021Z` | 241.942 (50.256) |
| 14B | Ollama default (Q4_K_M, llama.cpp runner) | `20261112T194400Z` (figure of record; `20261111T181959Z` 142.762 superseded) | 203.333 (30.344) |

The 9B baseline's `q8_0` and `q8_g64` (265.449 and 222.425) are 20.7 and 14.5 s slower than their screenings on the same machine (244.749 and 207.957). The screenings are the figures the rule reads.

### 5. The 16 GB evidence per model

Rule of the step: the passing rung with the lowest weight size within 12 GiB, by the files' sizes plus the cache. The cache is `kernel-bounds/generation.json` `kv_cache_bytes`: 0.036 GiB for the 9B (1 186 tokens) and 1.748 GiB for the 14B (11 456 tokens). The passing set is the same on both machines (Finding 1) and the files are identical, so the evidence is the same on both classes.

| Model | 16 GB evidence | Files + cache | Same as the routed configuration? |
|---|---|---|---|
| qwen3.5:9b | MLX `nvfp4mo_mxfp8` | 5.794 + 0.036 = 5.830 GiB | yes, on both classes |
| ministral-3:14b | llama.cpp `q5_k_m` (3 973 positions, pass on both machines) | 8.960 + 1.748 = 10.708 GiB | no, on either class: the routed `q8_0` reads 15.121 GiB and `q8_g64` 15.113 GiB |

Every other passing 14B rung exceeds 12 GiB. No passing MLX rung of the 14B lies within 12 GiB: the MLX ladder has only `q4_g64` (fail), `q8_g64` and `bf16`. So on the M3 class, where the 14B routes to MLX, its 16 GB evidence is a llama.cpp configuration. Neither model falls under the stop clause on 16 GB evidence. This is a file-size reading. The ruled memory readings of the generation part do not exist yet: there is no `bench/results/memory/{qwen3.5-9b,ministral-3-14b}/`, which is `P55`'s and the companion's step 37's work.

### 6. The 9B's own configuration and the bar

asirl's configuration of `nvfp4mo_mxfp8` reproduces the reference file's rounding by ModelOpt's rule. It is expected to land on the bar rather than above it, so its verdict can go either way by a few positions. That case is the stop clause "The own nvfp4 kernel matches the reference but misses the bar". The M3 Max's records sharpen it. On the M3 Max, the reference file itself reads 3 885, one position under the bar, while the harness's `nvfp4mo_mxfp8` reads exactly 3 886 on both machines. C7 holds asirl's record to the bar on each measurement machine. A configuration that reproduces the reference file more closely than `nvfp4mo_mxfp8` does could therefore fail on the M3 Max by the margin the reference file itself fails by.

## Implications

The approval condition holds through clause (b) alone. Clause (a) does not fire: the 9B routes to MLX `nvfp4mo_mxfp8` on both classes, by margins far outside the screening ranges. Clause (b) fires for ministral-3:14b. The M2 class names llama.cpp `q8_0` (202.600 s against MLX `q8_g64` 205.977 s). The M3 class names MLX `q8_g64` (134.911 s against llama.cpp `q8_0` 142.894 s).

Under clause (b), steps 21 and 22 build 14B model code over both backends. The 14B's 16 GB evidence is llama.cpp `q5_k_m` on both classes, so the llama.cpp path for the 14B is needed whichever way the M3 class is ruled. The doubling clause (b) guards against is the 14B over MLX.

The M3 reading rests on cross-session screenings of three runs and on no Ollama figure. On the M2 Max a same-session timing confirmed the screening order. On the M3 Max nothing yet does. Step 37's compare session is the first M3 timing with Ollama in it, and it comes after step 20 writes the entries.

## Recommendations

1. **Put clause (b) to the user before step 20** (orchestrator), with these figures: M2 llama.cpp `q8_0` 202.600 (0.711) against MLX `q8_g64` 205.977 (1.267), corroborated by the same-session baseline 202.868 (1.188) against 206.299 (1.785); M3 MLX `q8_g64` 134.911 (0.128) against llama.cpp `q8_0` 142.894 (0.847), with no same-session timing. We recommend asking two things together. The first is whether the M3 class takes the rule's reading, MLX `q8_g64`, which commits step 21 to 14B model code over MLX. The second is whether Ollama on the M3 Max counts as an admitted competitor for routing despite its stand-in shortfall (3 863 against 3 865). That question matters only if an M3 Ollama figure is taken before step 20.
2. **If the user wants the M3 14B reading confirmed before it is fixed**, the measurement is one same-session timing on the M3 Max of llama.cpp `q8_0`, MLX `q8_g64` and Ollama, with the projects alternating. That is the shape step 37 already runs, brought forward for this model (code-implementer, with the user at the M3 Max). The records do not require it, because the rule as written reads the screenings.
3. **Step 20** (data-implementer), once the user has ruled: 9B `m2` and `m3` both MLX `nvfp4mo_mxfp8`, sessions `20261122T170315Z` and `20261124T103459Z`, 16 GB evidence the same configuration. 14B `m2` llama.cpp `q8_0`, session `20261122T155551Z`. 14B `m3` per the ruling: MLX `q8_g64`, session `20261124T112649Z`, on the rule's reading. 16 GB evidence for the 14B on both classes: llama.cpp `q5_k_m`.

## Filed Issues

None. The cross-session judgement and Ollama's M3 participation are questions for the user under the step's own approval, and no defect was found.

## Sources

- `bench/results/selection/qwen3.5-9b/20261122T151319Z-llamacpp.json`, `…/20261122T170315Z-mlx.json`, `…/20261124T091611Z-llamacpp.json`, `…/20261124T103459Z-mlx.json`
- `bench/results/selection/ministral-3-14b/20261122T155551Z-llamacpp.json`, `…/20261122T180025Z-mlx.json`, `…/20261124T094757Z-llamacpp.json`, `…/20261124T112649Z-mlx.json`
- `bench/results/closeness/qwen3.5-9b/{20261122T151319Z,20261122T170315Z,20261124T091604Z,20261124T091611Z,20261124T103459Z}-*.json`
- `bench/results/closeness/ministral-3-14b/{20261122T155551Z,20261122T180025Z,20261124T091606Z,20261124T094757Z,20261124T112649Z}-*.json`
- `bench/results/baseline/qwen3.5-9b/*.json`, `bench/results/baseline/ministral-3-14b/*.json`
- `bench/results/kernel-bounds/generation.json` (`models[*].sizes[0].kv_cache_bytes`)
- `bench/harness/closeness_generation.py` (`BARS`, `passes`), `bench/harness/closeness.py` (module header, the participation flag), `bench/harness/baseline_check.py` (the flag exempts a failing verdict), `bench/harness/stats.py` (`lead_test`)
- `261115-1524-plan-asirl-three-backend-layer-v1.md` step 19; `261109-1644-plan-apple-silicon-inference-runtime-v1.md` step 54; `261116-2028-plan-asirl-m2-floor-m3-machine-and-apple9-variants-v1.md` steps 35 and 37
- `261115-1226-spec-asirl-three-backend-layer-v1.md` `## Model set of version 1`, `## Measurement protocol`, C3, C7, C8, `## Stops when`
- `261114-2043-phase-f-scope-under-asirl.md` C4, C5, C10, C11, C12; `261114-2125-item-8-four-answers-cost-and-support.md` C4, C9; `261115-1705-own-quantisation-library-routines-or-rust-reimplementation.md` `## Recommendation`; `261115-1928-modelopt-nvfp4-global-scale-of-fused-groups.md` `## Findings`; `261112-0706-baseline-of-the-comparison-projects.md` (Ollama's figures of record)
- `git log` for the record files: `f208239` (M3), `6158bef` (M2 selections)

## Open Questions

- [ ] The M3 class's backend for ministral-3:14b: MLX `q8_g64` on the rule's reading of the screenings, against the M2 class's llama.cpp `q8_0` (approval clause (b)). The user's to rule before step 20.
- [ ] Does Ollama count as an admitted competitor in the M3 class's routing rule when its file falls one position (9B) and two positions (14B) short of the bar on the M3 Max? The verdict does not decide its participation as a competitor (the flag, C3's fifth criterion). For routing it matters only for the 14B, and only if an M3 Ollama figure is taken before step 20.

---
User ruling, 2026-11-24 ("1"): ministral-3:14b is routed per class as the rule names it, M2 llama.cpp q8_0 and M3 MLX q8_g64; layer steps 21 and 22 build model code for both backends.
