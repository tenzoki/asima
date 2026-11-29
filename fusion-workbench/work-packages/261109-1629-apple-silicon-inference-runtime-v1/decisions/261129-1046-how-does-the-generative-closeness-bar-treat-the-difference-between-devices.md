# How does the generative closeness bar treat the difference between devices?

---
**Domain:** code
**Filed by:** analyst, Kai Stalmann <ks@qantr.com>
**Cross-references:** 261128-0530-9b-closeness-m2-against-m3.md, 261112-1144-is-a-lead-reachable.md, 261115-1226-spec-asirl-three-backend-layer-v1.md, 261115-1524-plan-asirl-three-backend-layer-v1.md, 261116-2028-plan-asirl-m2-floor-m3-machine-and-apple9-variants-v1.md, 261124-1451-asirl-generative-routing.md, work package 261109-1629-apple-silicon-inference-runtime-v1

---

## Question

The generative next-token bar is the equal count of Ollama's file, measured once on the M2 Max. It stands at 3886 of 4096 for qwen3.5:9b and 3865 for ministral-3:14b (`bench/harness/closeness_generation.py`, `BARS`; analysis 261112-1144 `### 3`, ruling 3.1). It is exact, and a count equal to the bar passes. Step 21's fifth revision of the layer plan holds a quantised configuration of asirl to it as part (b) of the two-part rule. Part (a) is at least 99 percent agreement with mlx_lm's run of the same configuration.

The bar was set on one machine. Each measurement machine writes its own closeness records (spec protocol step 11) and is held to the same number. On the M3 Max:

- asirl's 9B `mlx-nvfp4mo_mxfp8` reaches 3883 and fails. On the M2 it reached 3887.
- Ollama's own file reads 3885 for the 9B and 3863 for the 14B. It would fail the bar it defines on both models.
- MLX's run of the same 9B weights stays at 3886.
- Six of the eleven 9B comparison configurations measured on both machines move by −5 to +3. Five of the eight 14B ones move by −6 to +6.

The position-level comparison (analysis 261128-0530, `## Position-level comparison`) traces asirl's movement mainly to one MLX core kernel whose arithmetic depends on the device. The bar's treatment of that movement now decides two things:

- whether asirl has a passing 9B configuration on the M3 class;
- whether the M3 compare session of the generation part can run. `bench/results/compare-generation/qwen3.5-9b/20261127T220404Z-asirl.json` is `cannot_run` for this reason.

## The figures every option is read against

Equal positions of 4096. The records are those of `bench/results/closeness/<model>/`: M2 Max sessions `20261122T170315Z`/`20261122T151319Z` (9B) and `20261122T155551Z`/`20261122T180025Z` (14B); M3 Max sessions `20261124T103459Z`/`20261124T091611Z` (9B) and `20261124T094757Z`/`20261124T112649Z` (14B); asirl's records `20261125T*`/`20261127T*`.

**qwen3.5:9b**

| Configuration | M2 Max | M3 Max | Δ |
|---|---|---|---|
| Ollama's file (the bar's source) | 3886 | 3885 | −1 |
| asirl `mlx-nvfp4mo_mxfp8` (routed on both classes) | 3887 | 3883 | −4 |
| MLX `nvfp4mo_mxfp8` | 3886 | 3886 | 0 |
| MLX `nvfp4s_mxfp8` | 3883 | 3883 | 0 |
| MLX `nvfp4_mxfp8` | 3873 | 3873 | 0 |
| llama.cpp `q4_k_m` | 3866 | 3866 | 0 |
| MLX `nvfp4_g16` | 3828 | 3828 | 0 |
| MLX `q4_g64` | 3778 | 3774 | −4 |
| MLX `q8_g64`, llama.cpp `q8_0`, MLX `bf16`, llama.cpp `bf16` | 4051, 4065, 4070, 4083 | 4054, 4066, 4069, 4078 | +3, +1, −1, −5 |

**ministral-3:14b**

| Configuration | M2 Max | M3 Max | Δ |
|---|---|---|---|
| Ollama's file (the bar's source) | 3865 | 3863 | −2 |
| llama.cpp `q4_k_m` | 3864 | 3863 | −1 |
| MLX `q4_g64` | 3758 | 3752 | −6 |
| llama.cpp `q5_k_m`; asirl `llamacpp-q5_k_m` | 3973; 3973 | 3973; 3973 | 0 |
| asirl `llamacpp-q8_0` (M2), asirl `mlx-q8_g64` (M3) | 4067 | 4062 | — |
| MLX `q8_g64`, llama.cpp `q8_0`, MLX `bf16`, llama.cpp `bf16` | 4051, 4067, 4064, 4086 | 4057, 4067, 4063, 4085 | +6, 0, −1, −1 |

Every configuration at or above 3973 passes under every option below. Only the rows near the bars are affected.

Part (a) of the two-part rule (asirl against mlx_lm over the same weights on the same machine, at least 4056 of 4096) is met on both machines: 4081 on the M2 and 4079 on the M3, from the raw files. None of the options below touches part (a).

## Options

1. **Keep the single M2 bar as it is.** One number per model for every machine: 3886 and 3865.
   - 9B, M2: asirl, MLX `nvfp4mo` and Ollama's file pass; `nvfp4s` (3883) fails.
   - 9B, M3: asirl (3883), `nvfp4s` and Ollama's file (3885) fail; MLX `nvfp4mo` passes.
   - 14B, M2: Ollama's file passes; llama.cpp `q4_k_m` (3864) fails.
   - 14B, M3: Ollama's file (3863) and `q4_k_m` (3863) fail.
   - Part (b) is unchanged.
   - What happens next: the 9B on the M3 class has no passing asirl configuration. The stop clause "the own nvfp4 kernel matches the reference but misses the bar" of the layer plan (`## Stops when`) is met on the M3. The nvfp4-check of 2026-11-28 passes, and the share is below 0.94873046875. So the 9B's M3 routing stops, and its figures and candidate causes go to the user. Ollama still takes part in the timing whatever its closeness (protocol step 4).
   - Needs: nothing.
   - Rigour: the strictest reading. It also makes a verdict within about ±6 positions of the bar depend on which machine measured it. Ollama's file fails its own bar on the M3 for both models, so "at least as close as what ax-k2-1 ships" is not what a pass or a fail means on that machine.
2. **A bar per machine, from Ollama's file measured on that machine.** M2: 3886 and 3865, as now. M3: 3885 and 3863.
   - 9B, M3: asirl (3883) still fails; MLX `nvfp4mo` and Ollama's file pass; `nvfp4s` fails.
   - 14B, M3: Ollama's file and llama.cpp `q4_k_m` (3863, equal) pass. That admits a 4-bit rung on the M3 and not on the M2, so the two machines' figures to beat are drawn from different rung sets.
   - Part (b) becomes "that model's bar on this machine".
   - Needs:
     - code: `closeness_generation.BARS` keyed by model and machine, or read from the machine's `ollama-default` record, and its tests (`OLLAMA_EQUAL`);
     - a spec amendment to C3/C7 and to ruling 3.1's wording, and a plan amendment to step 21's clause;
     - new closeness runs to write new verdicts, since a result file is committed as the harness wrote it; whether the harness can re-verdict without a run was not checked.
     - The M3's Ollama figure for the 9B comes from one session; on the M2, six sessions returned bit-identical picks.
   - Rigour: keeps the claim "no further from the original than Ollama's file, on the same machine". But the bar then moves with the device by the same noise it is meant to absorb, and it does not rescue the case that raised the question.
3. **A fixed device tolerance from the observed spread.** The bar is Ollama's M2 figure minus t, with t the largest |Δ| of any configuration measured on both machines: t = 6 (the 14B's MLX `q4_g64` at −6 and `q8_g64` at +6; the largest 9B move is −5). That gives 3880 and 3859 on both machines.
   - 9B: asirl passes on both (3887, 3883). MLX `nvfp4s` (3883) is newly admitted on both. `nvfp4_mxfp8` (3873) and llama.cpp `q4_k_m` (3866) still fail.
   - 14B: llama.cpp `q4_k_m` (3864, 3863) is newly admitted on both machines. Ruling 3.1 admitted "no 4-bit rung" on that model.
   - Every admitted rung can change a figure to beat. On the M2 the 14B's lowest admitted median could fall from llama.cpp `q8_0` 202.868 s to `q4_k_m` 192.217 s (the medians of analysis 261112-1144's addendum). The M3's figure needs re-screening.
   - Part (b) becomes "the bar minus t", unless part (b) keeps the exact bar and only the C7 verdict takes the tolerance. That variant still fails asirl's M3 engineering check.
   - Needs:
     - code: one constant and `passes`, plus its tests;
     - a spec amendment, with the derivation of t written down;
     - a rule for when t is re-derived (a third machine, a new MLX pin);
     - a re-screen of the selection records for the newly admitted rungs.
   - Rigour: weakens the statement by 6 positions (0.15 percentage points). t rests on 19 pairs of measurements, one session per machine. Analysis 261112-1144 rejected a 20-position tolerance (bar 2) on admission grounds, before any device spread was known.
4. **A bar relative to the same machine's comparison run of the same configuration.** asirl's configuration must reach at least the count that the comparison project's own run of the same quantised weights reaches on the same machine. The comparison projects themselves keep a bar from option 1 or 2.
   - 9B, M2: 3887 against MLX's 3886, pass. 9B, M3: 3883 against 3886, fail.
   - 14B: `llamacpp-q5_k_m` 3973 against 3973, pass on both. `mlx-q8_g64` on the M3 4062 against 4057, pass. `llamacpp-q8_0` on the M2 4067 against 4067, pass.
   - Part (b) is replaced by a same-machine comparison, so the two parts read the same comparison run: part (a) at 99 percent of picks, part (b) on the count against the original.
   - Needs: code to pair asirl's closeness record with the comparison record of the same machine and configuration; a spec amendment to C7; a plan amendment to step 21.
   - Rigour: cancels whatever device effect the two implementations share. It does not cancel an effect only one of them has, and on the 9B that is the case: mlx_lm moved by 0 picks, asirl by 18. It is stricter than option 1 wherever the comparison run beats Ollama's file, and it fails asirl on the M3.
   - The literal reading, "the same machine's best comparison configuration" (the highest count among passing comparison rungs), would put bf16 or 8-bit figures (4051 to 4086) against 4-bit ones. No quantised asirl configuration on record would pass it.
5. **Decide closeness on the floor machine only.** The M2 class's records decide pass or fail. The M3 class's closeness records are written and reported beside them without gating.
   - 9B: asirl passes, from the M2 figure, on both classes. 14B: unchanged.
   - Part (b) is read on the M2 Max only.
   - Needs: amendments to spec protocol step 11, to C7.1 (closeness paired by machine), and to the second companion plan's decidability item (5) ("each with a passing closeness record of that machine"); a change to `compare-check` and the session gate.
   - Rigour: an M3-class user then runs a configuration whose closeness on their class was measured as failing. The device effect is not bounded, only no longer looked at.
6. **Leave the bar alone and remove the device sensitivity at its source.** This option suggests itself from the evidence, though it is not a bar treatment. Analysis 261128-0530 `## Position-level comparison` traces asirl's M2-to-M3 change mainly to MLX core's chunked `fast_gated_delta_update` (C = 8: fast-math `exp`/`log`, float32 simdgroup MMA, a prefix scan). mlx_lm's sequential kernel moved by 0 picks over the same weights. asirl could take the sequential path (`GATED_DELTA_CHUNK=1`, or its own kernel of mlx_lm's shape), with the bar kept as in option 1.
   - Pass or fail: unknown until measured. The M2 count would change as well and could land above or below 3886. If the cause is right, the M2 and M3 counts would then agree.
   - Part (b): unchanged.
   - Needs:
     - the one-run test of the analysis (`GATED_DELTA_CHUNK=1` on both machines);
     - then a runtime change in `runtime/src/mlx/decoder_qwen35.rs`, with new closeness, nvfp4 and timing records on both machines;
     - a prompt-pass speed cost, which is unmeasured.
   - Rigour: keeps the bar's statement whole and addresses the reason the two machines differ. It leaves the 14B's and the comparison projects' device movement where it is, including Ollama's file failing its own bar on the M3.

## Constraints

- Ruling 3.1 (2026-11-12) defines the bar as Ollama's file's equal share. The user's "1 1" of 2026-11-15 makes an equal share pass. Any option other than 1 and 6 amends that ruling or how it is applied, and is the user's.
- A frozen request set and a committed result file are never edited. A new verdict needs a new record.
- Figures of different machines are never joined in a lead test (protocol step 11). Options 2 to 5 change only the closeness gate, never the timing comparison.
- The bar is read by `closeness_generation.passes` alone. Every option except 6 changes it there and in its tests.
- This record decides nothing about the 9B's routing on either class.

## Recommendation

This section is the analyst's own reading, kept apart from the facts above.

The evidence first. asirl's M3 movement is mostly a property of one kernel asirl calls, not of the bar's arithmetic. mlx_lm over the same weights shows that this movement is avoidable. So option 6's one-run test is the cheapest step that tells the user whether a bar change is needed at all for the 9B. If the two runs agree under the sequential path at or above 3886, options 1 to 5 no longer decide anything for asirl on this model.

On the bar as a rule, separately from asirl: Ollama's file fails its own bar on the M3 for both models. Option 1 therefore does not mean on the M3 what ruling 3.1 meant on the M2. Of the bar options, 2 is the one that keeps ruling 3.1's sentence true on each machine, at the cost of admitting the 14B's llama.cpp `q4_k_m` on the M3 alone.

No option is recommended over the user's ruling. The choice between holding the claim per machine (2), widening it (3), tying asirl to its comparison run (4) and gating on the floor only (5) is a choice about what the closeness claim should say, and that is the user's.
