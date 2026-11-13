# Does bge-m3 run with fp16 activations on the closeness bar alone, and what does the layer test's fp16 criterion measure

---
**Domain:** data
**Partners:** orchestrator and consultant
**Rounds:** 4
**Ceiling:** 8
**Outcome:** converged
**Cross-references:** `261113-1030-does-bge-m3-run-with-fp16-activations-on-the-closeness-bar-alone-or-in-fp32-where-the-layer-test-passes.md`, `261113-1030-the-fp16-weight-copy-leaves-the-fp32-paths-hidden-states-bit-identical-to-the-uncopied-path.md`, `261112-1144-is-a-lead-reachable.md`, `261109-1521-spec-apple-silicon-inference-runtime-v1.md`

---

## Question

Step 36 (commit `f997e4d`) brought bge-m3 up and recorded its interim comparison: asima 24.183 s against llama.cpp 19.439 s and MLX 19.440 s, no lead. The executor measured the model under fp16 activations at about 20.05 s with a closeness minimum of 0.99996 against the bar of 0.999, but the layer test against the recorded hidden states deviates by 0.85 after layer 20 on the 127-token text e-011, which the test cannot tell from a wrong weight; it therefore committed fp32 activations for width 1024 and filed decision `261113-1030-does-bge-m3-run-with-fp16-activations-…`. The user invoked the discussion on that point, after the orchestrator's report of step 36 on 2026-11-13. Beside it stands issue `261113-1030-the-fp16-weight-copy-…`: with fp32 activations the fp16 weight copy leaves the hidden states bit-identical to the uncopied path, undiagnosed.

The consultant ran every check on a clean extraction of `f997e4d` under `~/.fusion-tmp/c73c0e62/consult-head-f997e4d`, because the working tree was mid-step-37 and did not compile; its probe test, its perturbation hook and its logs live there and nowhere in the project.

## What held up

### C1 — Under fp16 activations bge-m3 passes the spec's closeness criterion C7 with a wide margin: minimum cosine 0.99996 against the bar 0.999 on the 254-text check set.

- **Advanced by:** first partner
- **Entered:** round 1
- **Last moved:** round 1
- **Evidence:** Reproduced on `f997e4d` with `ASIMA_MODELS=models ASIMA_MODEL=bge-m3 ASIMA_PATH=f16,copy-f16,fuse cargo test --offline --release --test closeness -- --ignored --nocapture every_text`: 254 texts, cosine minimum 0.999957673, first percentile 0.999978843, mean 0.999998515, 0 below 0.999; the shortened text e-046 at 0.999994879. The figure stands in no committed record: `bench/results/closeness/bge-m3/20261113T093026Z-asima-default.json` is the fp32 path's (0.9999999962); the fp16 figure is in the decision record, the doc comment of `PathOptions::measured` (`runtime/src/model/encoder_bert.rs:237`) and the commit message, and is reproducible by the command above in 20 s.

### C2 — The growth of the layer-test deviation with depth on text e-011 is the model's own numerical sensitivity, not a kernel defect: the fp32 path shows the same profile, and a float64 run of the publisher's model differs from the recorded fp32 reference by 1.4e-3 at layer 20.

- **Advanced by:** first partner
- **Entered:** round 1
- **Last moved:** round 1
- **Evidence:** fp32 path on `f997e4d`, e-011 maxima 9.92e-5 at layer 12 to 9.92e-4 at layer 20, short texts ≤ 2.5e-5 at every level; fp16 path 8.34e-2 at layer 12 to 8.48e-1 at layer 20, short texts ≤ 1.9e-2. The ratio fp16/fp32 is ≈ 840 at layer 12 and ≈ 855 at layer 20, one constant factor over the whole growth, which is what one amplification acting on two input roundings gives; both paths peak at the same token (120) and the same dimensions (404, 297, 386) at every level from 12 on (C8). The float64 run is the executor's script `~/.fusion-tmp/c73c0e62/fp64_reference.py` (`XLMRobertaModel` in float64, eager, offline; 40 lines, not in the tree), rerun under `bench/.venv` in 4 s: |fp32 record − fp64| on e-011 1.26e-4 at layer 12 to 1.42e-3 at layer 20, short texts ≤ 3.5e-5. Reproducible from the session directory, not from the tree.

### C4 — The decision changes no verdict of the encoder comparison: under fp16 bge-m3 would run at about 20.05 s against the fastest comparison project's 19.44 s today and MLX's baseline 16.39 s, so neither option leads, and the fp32 kernel bound of step 23 (24.6 s) already lies above MLX's time.

- **Advanced by:** first partner
- **Entered:** round 1
- **Last moved:** round 1
- **Evidence:** `bench/results/interim/bge-m3/20261113T093059Z-llamacpp.json` median 19.4389 s (spread 1.139), `-mlx.json` 19.4400 s (6.254), `-asima.json` 24.1826 s (2.053); `bench/results/baseline/bge-m3/20261111T114516Z-mlx.json` 16.3902 s; `bench/results/kernel-bounds/encoders.json` `models[bge-m3].bound.median_seconds` 24.5989, `bound_over_baseline` 1.50; step-25 report finding 1. The fp16 wall time 20.053 s is the Rust `wall_time` test's figure (`encoder_bert.rs:236`, executor log), not a protocol run; the fp32 Rust figure 24.161 s sat 0.02 s under the protocol's 24.183 s. Under the lead rule (spec `## Measurement protocol` item 7) 20.05 s is above both medians.

### C6 — The spec's criterion for a result's correctness is C7 (cosine ≥ 0.999 on the check set); the layer test is the plan's bring-up instrument and no spec criterion, so running bge-m3 in fp16 on C7 alone is consistent with the spec, and the question is only what the layer test should then mean for fp16 paths.

- **Advanced by:** first partner
- **Entered:** round 1
- **Last moved:** round 1
- **Evidence:** Citation corrected by the consultant: the spec has no `## Closeness` heading (`closeness.rs:10` cites it the same wrong way); the criterion is `### C7: Results close to the uncompressed original`, spec line 216, acceptance at line 221, pending decision item 2 at line 295. Plan line 269 inside `### GPU routines`: "Activations start in fp32; fp16 is switched on per model only where the C7 test still passes (step 32)"; step 30, line 804: the layer test names the first deviating layer; risk table line 1266: "the record the harness writes through asima's adapter is the figure that counts (C7.5, `compare-check`); the Rust test is a bring-up check." One practical constraint stands, as the decision record's line 35 says: `Makefile:141–143` runs `layers_exact` before the check set, so option 2 cannot pass `make closeness MODEL=bge-m3` without a change to the test or the rule.

### C7 — The fp16 weight copy is lossless for bge-m3 and bge-small-en-v1.5: every product weight, and bge-m3's word table, is exactly representable in binary16, so the copy changes no value and issue 261113-1030 describes no defect.

- **Advanced by:** consultant
- **Entered:** round 1
- **Last moved:** round 1
- **Evidence:** numpy under `bench/.venv`, round-to-nearest `astype(float16)` and back: bge-m3 `pytorch_model.bin`, 145 product-weight tensors, 303 038 464 elements, all fp16-exact, max |w − f16(w)| = 0.0 (only 12.6 % bf16-exact, so the file is an fp16-trained model upcast to fp32); bge-small-en-v1.5 `model.safetensors`, 21 381 120 product-weight elements, all fp16-exact. Corollary: on bge-m3 the whole fp16-path deviation comes from the activations and the half-staged attention, none from the weights. multilingual-e5-base is fp16-exact as well, all-MiniLM-L6-v2 is not (C12).

### C8 — The fp16 deviation of bge-m3 on e-011 is concentrated in one token and the same elements the fp32 path deviates on; the other 126 tokens and the other two texts stay within the fp16 rounding of width-1024 states.

- **Advanced by:** consultant
- **Entered:** round 1
- **Last moved:** round 1
- **Evidence:** Probe on `f997e4d`, fp16 path, e-011 (127 × 1024 per level): the maximum sits at token 120 at every level from 12 to 24 (dims 404 → 297 → 386), exactly where the fp32 path's maximum sits. Layer 20: 138 elements > 0.1, 115 beyond the fp16 tolerance, ‖Δ‖_F/‖ref‖_F 7.3e-3, minimum per-token cosine 0.99678, one token below 0.999; layers 19–22 are the only levels with a token below 0.999, always one; layers 0–11: zero elements > 0.1, relative norm ≤ 8.8e-4. e-008 (32 tokens): max 1.9e-2, relative norm ≤ 9.2e-4, minimum token cosine 0.999999 at every level; e-001 likewise. Below layer 12 the maxima on all texts sit at dimension 386 with |ref| 16–23, one half-ulp (7.8e-3 to 1.6e-2) on the model's outlier dimension, ordinary fp16 rounding. The first level the test names under fp16 is 16 (token 120, dim 297, 0.175 against 0.117), not 20.

### C9a — A per-token cosine at C7's bar would also fail the fp16 path on bge-m3 (one token at layers 19–22), whereas a per-level relative-norm criterion of order 1e-2 would pass it with margin.

- **Advanced by:** consultant
- **Entered:** round 1
- **Last moved:** round 1
- **Evidence:** the figures of C8: minimum token cosine 0.99678 at layer 20; relative norm at most 7.3e-3 on e-011 and ≤ 9.2e-4 on the short texts; the fp32 path ≤ 8.8e-6 everywhere.

### C9b — A per-level relative norm at 1e-2 and a per-token count separate the fp16 path's deviation on bge-m3 from a wrong bias and from a wrong stage order.

- **Advanced by:** consultant
- **Entered:** round 1 (as the undecided half of C9; decided in round 2)
- **Last moved:** round 2
- **Evidence:** Perturbation runs in the scratch copy, fp16 path, three texts (4, 32, 127 tokens), unperturbed baseline relative norm ≤ 7.3e-3 and at most one token below cosine 0.999 (C8). P1, bias of `encoder.layer.10.attention.output.dense` scaled 1.5: relative norm 3.3e-2 / 4.5e-2 / 4.5e-2 at level 11 growing to 2.5e-1, tokens below 0.999 at level 11 0 / 15 / 53 — the norm separates on every text, the token count misses the 4-token text. P4, the two norms of layer 10 swapped: relative norm 0.75–0.81 from level 11, every token below 0.999 — separated by every rule. Logs `perturb-P1-*.log`, `dist-P4-*.log` under the scratch directory.

### C11 — Under option 2 with a criterion the fp16 path passes, `make closeness MODEL=bge-m3` passes with fp16 activations without changing the Makefile's order (layer test first, then the check set), and the three other brought-up encoders keep passing.

- **Advanced by:** first partner
- **Entered:** round 2
- **Last moved:** round 2
- **Evidence:** Checked as mechanics, with one correction and one dependency. Correction: three other brought-up encoders, not four — `Makefile:156` `CLOSENESS_ENCODERS = all-MiniLM-L6-v2 bge-small-en-v1.5 multilingual-e5-base bge-m3`, and the unfiltered layer-test run on `f997e4d` loads exactly these four. Dependency: with C10 fallen, the criterion that makes this pass must be another than C10's; C14 names one that needs no new tolerance. `Makefile:141–143`; the check-set side: bge-m3 fp16 0.999957673 (C1), the three others' committed `default` records and the step-32/35 figures (`encoder_bert.rs:215–225`).

### C13 — The fp16 path's deviation on bge-m3 and the three kinds of fault leave three distinguishable footprints at the level after the fault: the fp16 sensitivity is one token across many dimensions; a wrong weight row is one dimension across many tokens; a wrong bias or stage order is many tokens across many dimensions.

- **Advanced by:** consultant
- **Entered:** round 2
- **Last moved:** round 2
- **Evidence:** elements beyond the current fp16 tolerance, counted as (distinct tokens, distinct dimensions): unperturbed fp16, e-011 level 20: (1 token, 115 dims); P2 (row 0 of `encoder.layer.10.attention.output.dense.weight` zeroed) level 11: (5 tokens, 1 dim {0}) on 32 tokens, (81 tokens, 1 dim {0}) on 127; P5 (row 0 of `encoder.layer.23.output.dense.weight` zeroed) level 24: (2, {0}) on 4 tokens, (22, {0}) on 32, (59, {0, 297, 386}) on 127; P1 level 11: (3, 6) / (30, 289) / (123, 518); P4: every token. A rule that names a level when the violations span more than one token would separate every perturbation run here from the unperturbed path, which never exceeds one token before level 24 and two tokens at level 24. Offered as an observation, not a designed criterion. Logs `dist-*.log`.

### C14 — The fp32 path's layer test already answers the bring-up question for bge-m3's fp16 path: both paths read the identical weight bytes (C7), so a wrong weight, offset or stage order shows in fp32 at the layer after the fault on every text, down to a 0.1 % weight scale; what the fp32 test does not exercise is the half instantiation of the kernels, which `kernel_f16.rs` covers on random shapes and the three other models' passing fp16 layer tests cover at widths 384 and 768.

- **Advanced by:** consultant
- **Entered:** round 2
- **Last moved:** round 2
- **Evidence:** C7 (fp16-exact weights, so `f32,copy-f16,fuse` and `step30` are bit-identical and the fp16 path reads the same copy); the fp32 runs of the perturbations under the fp32 rule 3e-3 + 1e-4·|ref|: P1, P2, P3 (weight ×1.01), P5 named at level 11 or 24 on all three texts (P2 max |Δ| 5.9e-2 / 1.46e-1 / 3.4e-1 at level 11; P3 9.7e-3 / 2.1e-2 / 4.2e-2; P5 0.446 / 0.295 / 0.324 at level 24), and even P6 (weight ×1.001) named at level 11 on e-011 (3.9e-3 against a tolerance of 3.4e-3), where no fp16 rule sees P6 at all; `runtime/tests/kernel_f16.rs` header; the fp16 layer-test passes of all-MiniLM, bge-small and e5-base (`layers_exact.rs:47–67`). This is the second alternative inside option 2 of the decision record (line 26: "or runs the fp32 path for the bring-up question and leaves the fp16 kernels to the closeness test"); it needs no new tolerance and loses no sensitivity, at the price of the fp16 width-1024 kernels being checked only by C7 and by random-shape kernel tests. Not checked: whether every tile shape the fp16 path dispatches for bge-m3 (`Tile::for_shape` over its product shapes) is among `kernel_f16.rs`'s shapes — the input that closes that gap is a listing of those tiles against the shapes that test exercises (C16, round 3).

### C15 — The issue 261113-1030 carries a wrong premise that is now diagnosed: the fp16 copy halves what the products read and is lossless on bge-m3, bge-small-en-v1.5 and multilingual-e5-base; only all-MiniLM-L6-v2's copy rounds any weight.

- **Advanced by:** consultant
- **Entered:** round 2
- **Last moved:** round 2
- **Evidence:** C7 and C12's counts; the issue's sentence "an fp16 copy that is read must show" is false for fp16-exact weights; `encoder_bert.rs:46–50` describes the copy correctly and claims no rounding. The issue's acceptance (a finding in a header stating why the two paths agree bit for bit) is satisfiable by stating the fp16-exactness and citing the count; the edit is code-implementer's.

### C17 — Running the layer test on the fp32 path for every model while the measured path is fp16 is a change of `runtime/tests/layers_exact.rs` alone, leaves `Makefile:141–143` and `runtime/tests/closeness.rs` untouched, keeps `make closeness MODEL=<m>` passing for all four brought-up encoders with their measured fp16 paths, and keeps the fp16 layer-test figures of the three other models as a reported, non-gating line.

- **Advanced by:** first partner
- **Entered:** round 3
- **Last moved:** round 3
- **Evidence:** Checked, with one condition the claim does not state: the fp32 path the test loads must leave the product weights where they lie (`STEP_30`, `f32,fuse` or `f32,aligned,fuse`), not the measured options with fp32 activations (`f32,copy-f16,fuse`), which fail the fp32 rule on all-MiniLM-L6-v2 (C18). Path selection today: `layers_exact.rs:116–118, 260` and `closeness.rs:192–198` both load `ASIMA_PATH` or else `PathOptions::measured` (`encoder_bert.rs:560`), so `closeness.rs` tests C7 on what ships and need not change; `LoadOptions.path` is public (`model/mod.rs:41–49`), `PathOptions`'s fields and `STEP_30` are public (`encoder_bert.rs:195–208`), so the test can load the fp32 options and, for the non-gating line, the measured path a second time; `Makefile:141–143` only sets the variables and runs the two tests. The four models under the fp32 path with weights where they lie pass the fp32 rule: all-MiniLM `step30` 5.0e-6, `f32,fuse` 5.0e-6, `f32,aligned,fuse` 5.0e-6; bge-small `step30` 1.26e-5; e5-base `step30` 1.13e-4; bge-m3 `step30` 9.92e-4. `f32,fuse` is the better choice than `step30`: it also exercises the fused projection's copy and the 3w × w layout, and passes all-MiniLM's closeness at 1.000000000.

### C18 — For all-MiniLM-L6-v2 the fp16 weight copy alone (fp32 activations, `f32,copy-f16,fuse`) moves the layer test from 5.0e-6 to 3.37e-3 and over the fp32 rule, so any fp32 bring-up path for the fp16 models must load the weights where they lie; `f32,fuse` does so, passes at 5.0e-6, exercises the fused copy, and passes closeness at 1.000000000.

- **Advanced by:** consultant
- **Entered:** round 3
- **Last moved:** round 3
- **Evidence:** this round's runs on `f997e4d`: `f32,copy-f16,fuse` on all-MiniLM, maximum 3.37e-3 at layer 5 (e-013, token 3, dim 319: 2.0667 against 2.0700, tolerance 3.21e-3); the same options on bge-small, e5-base and bge-m3 give the `step30` figures to every digit (C7). The 3.37e-3 is the model's weight rounding (C12), not a kernel effect.

### C19 — With one row added to `pooling_in_half_writes_unit_vectors_in_float` in `kernel_f16.rs`, the half pool at width 1024 passes against the float reference, and no half instantiation bge-m3's fp16 path dispatches remains untested apart from C7.

- **Advanced by:** first partner
- **Entered:** round 4
- **Last moved:** round 4
- **Evidence:** Row `(&[1, 5, 127][..], 1024, 1024)` appended at `kernel_f16.rs:462` in the scratch copy; `cargo test --offline --release --test kernel_f16`: 6 passed, 0 failed. The new row against `reference::pool_normalise` on half inputs, output in float: Mean 1.49e-8, First 3.73e-9, Last 3.73e-9 largest difference, every row within 1e-5 of unit length — the same order as the existing rows at 384 and 768, no width effect; `Pooling::ALL` covers First, bge-m3's CLS pooling. With this row every half instantiation on C16's list has a kernel test on random inputs apart from C7. The row belongs in the project's `kernel_f16.rs`; that edit is code-implementer's.

### C20 — `f32,fuse` as the bring-up path passes the fp32 rule of the layer test on all four brought-up encoders, because the fused projection's copy under `fuse` without `copy-f16` is a byte copy in the file's dtype, so the path is otherwise `step30` for every fp32 file.

- **Advanced by:** first partner
- **Entered:** round 4
- **Last moved:** round 4
- **Evidence:** `ASIMA_PATH=f32,fuse` layer tests on `f997e4d`, tolerance 3e-3 + 1e-4·|ref|, all passed with per-level maxima equal to `step30`'s to every printed digit: bge-small-en-v1.5 1.26e-5 (layer 8), multilingual-e5-base 1.13e-4 (layer 11), bge-m3 9.92e-4 (layer 20), and all-MiniLM-L6-v2 5.0e-6 from round 3. The reason is stronger than fp16-exactness: `Binder::fused` (`encoder_bert.rs:511–521`) copies with `copy_dtype = product_dtype(F32) = F32` (`:313–318`), a byte copy for every fp32 file, which is why all-MiniLM passes too (C18). Cost note: the fp32 projection copy is 302 284 800 bytes on bge-m3 (executor log `bge-m3-options.log`), a test-time cost only, since the shipped path is the measured one.

## What fell

### C3 — The layer test as written (absolute term 1e-1 plus 1e-2·|ref| for fp16) is not a criterion for fp16 paths at width 1024: a deviation of 0.85 on a hidden state of magnitude ~30 cannot be told from a wrong weight by that rule, so the test either passes nothing informative or fails everything at that width.

- **Advanced by:** first partner
- **Entered:** round 1
- **Last moved:** round 1
- **Evidence:** Refuted as stated; the narrower core holds. The core: at the failing element (token 120, dim 386, ref 12.04, got 12.89) the rule allows 0.22 and sees 0.85, and the header's wrong-weight example gave deviations of 1.0 at layer 1 (`layers_exact.rs:55–56`), so the max-abs rule alone does not separate the two. What does not hold: "fails everything at that width": the fp16 path passes two of bge-m3's three texts with a 5× margin and fails one text from layer 16 on; "cannot be told": the deviation is concentrated in one token (C8) while the wrong-bias example affected every row, so the data distinguish the two and only the rule as written does not look at the distribution.
- **Conceded:** first partner, round 1 — C8's probe figures: 138 of 130 048 elements over 0.1 at layer 20, all at token 120; 126 of 127 tokens at cosine ≥ 0.999.

### C5 — The fp16 weight copy is not read by the fp32 activation path's products: with fp32 activations the hidden states are bit-identical with and without `WeightCopy::F16` on bge-m3 and bge-small, which a half-rounded F32 weight set cannot produce; the wall-time gain attributed to the copy on the fp32 path therefore comes from the fused projection or from the aligned copy.

- **Advanced by:** first partner
- **Entered:** round 1
- **Last moved:** round 1
- **Evidence:** Refuted. The copy is read: `encoder_bert.rs:486` (`WeightCopy::F16 => true`, the weight bound into the copy buffer), `:313–318` (`product_dtype` → `F16`), `:651` (`Linear::with_precision(…, product_dtype, …)` builds the fp32-activation pipeline with the F16 weight constant), `linear_common.metal:61–66` (`load_weights4` reads `half4` under `DTYPE_F16`), and `runtime/tests/kernel_linear.rs:323–334` tests the float kernel with F16 weights against a CPU reference that reads halves. The bit-identity has the explanation C7 gives: the weights are fp16-exact, so a float kernel that widens halves exactly produces bit-identical states, and the wall-time gain 24.855 → 24.161 s is consistent with reading half the weight bytes. The issue's premise ("rounding changes a product by 2e-4, checked with a random product in numpy") holds for random weights, not for these.
- **Conceded:** first partner, round 1 — C7's count: 303 038 464 of 303 038 464 elements fp16-exact, max |w − f16(w)| = 0.0.

### C16 — Every tile shape and function-constant combination the fp16 path dispatches for bge-m3 (the fused qkv product n = 3072, the output projection n = 1024, the intermediate n = 4096 with fused GELU, the down projection k = 4096, each at the batch's packed token counts; the half-staged attention at head dimension 64 with 16 heads; the norm at width 1024) is exercised by `runtime/tests/kernel_f16.rs` or by the fp16 layer-test passes of the three other models, so C14's gap is closed and the width-1024 half instantiation is tested apart from C7.

- **Advanced by:** first partner
- **Entered:** round 3
- **Last moved:** round 3
- **Evidence:** Refuted on one named item, every other item checked. The untested combination is the pooling kernel's half instantiation at width 1024 (`pool_normalise_w1024_f16`, CLS pooling, unit length): `kernel_f16.rs:461–463` runs the half pool at (384, 384) and (768, 256) only, the fp32 pool test reaches 1024 (`kernel_encoder.rs:1018`), and no other model's fp16 path pools at 1024; the kernel holds four columns per thread (`pool.metal:46–64`), at 768 three of them are live and at 1024 all four, so the full-register case of the half instantiation is exercised only through bge-m3's fp16 closeness run, that is through C7. Test to add: a row `(&[1, 5, 127][..], 1024, 1024)` in `pooling_in_half_writes_unit_vectors_in_float`, `kernel_f16.rs:461`. Checked: linear — `Tile::for_shape` (`linear.rs:235–238`) selects `DEFAULT` (64×64, 4×2) when ⌈m/64⌉·⌈n/64⌉ ≥ 96 and `T32X32` below, so bge-m3's four products dispatch only these two tiles, both in `Tile::ALL`, and `kernel_f16.rs:133–190` runs every tile × F32/F16 weights × None/Gelu × bias over six shapes including the column-range output the fused qkv writes and the vector-load and scalar paths; on real states e5-base's intermediate (128 × 3072 = 96 tiles) exercises the half `DEFAULT` tile; K = 4096 and n = 4096 are not kernel paths (size-generic loops) and the fp32 test runs k = 4096. Attention — head dimension 64 streaming, `kernel_f16.rs:221–226` over lengths 31, 32, 33, 1, 65; the head count is a grid dimension. Norm — `norm_residual_w1024_f16` at (9, 1024) in half. Embed — half output at width 1024; dtype and width are independent code paths.
- **Conceded:** first partner, round 3 — the pool test's shape list at `kernel_f16.rs:461–463`, which stops at width 768.

### C9c — A per-level relative norm at 1e-2 and a per-token count separate the fp16 path's deviation on bge-m3 from a wrong weight row or a small weight scale.

- **Advanced by:** consultant
- **Entered:** round 1 (as the undecided half of C9; decided in round 2)
- **Last moved:** round 2
- **Evidence:** Refuted by the perturbation runs. P2, row 0 of `encoder.layer.10.attention.output.dense.weight` zeroed: relative norm 1.2e-3 / 2.9e-3 / 5.4e-3 at level 11, never above 5.6e-3, 0 tokens below 0.999 at any level — both rules pass it, while the current max-abs fp16 rule catches it at level 11 on the 32- and 127-token texts (5 and 81 elements, all in dimension 0) and misses the 4-token text. P5, row 0 of `encoder.layer.23.output.dense.weight` zeroed: relative norm 8.3e-3 / 5.7e-3 / 6.3e-3 at level 24, 0 tokens below — both rules pass it; the current rule catches it on two texts. P3, `encoder.layer.10.intermediate.dense.weight` scaled 1.01: relative norm ≤ 8.9e-3 through level 18, above 1e-2 only at levels 19–22 and 24 on the 127-token text (1.5e-2 at 20, 3 tokens below); the short texts never exceed 3.4e-3 — named nine layers after the fault on one text, where the current rule names level 12 on that text. P6, scaled 1.001: invisible to every fp16 rule (6.7e-3 ≈ baseline). Logs `dist-P2-f16.log`, `dist-P3-f16.log`, `dist-P5-f16.log`, `dist-P6-f16.log`.

### C10 — A layer-test criterion for paths with fp16 activations keeps the test's bring-up meaning if it reads the distribution rather than the maximum: per level, relative Frobenius norm ‖Δ‖/‖ref‖ ≤ 1e-2 and at most one token below cosine 0.999, naming the first level that violates either; the max-abs rule stays for fp32 paths unchanged.

- **Advanced by:** first partner
- **Entered:** round 2
- **Last moved:** round 2
- **Evidence:** Refuted as a criterion that keeps the bring-up meaning; the first half, that it passes every brought-up model, is checked: bge-m3 fp16 7.3e-3 and 1 token (margin 1.4× on the norm, none on the token clause, whose limit of one is bge-m3's own figure); multilingual-e5-base 4.3e-3 and 0; bge-small 9.1e-4 and 0; all-MiniLM 1.1e-3 and 0 (`probe-<model>-f16.log`). It fails the bring-up meaning (plan step 30, line 804; `layers_exact.rs:38–39`): per C9c it passes a zeroed weight row at layer 10 and at layer 23 outright, names a 1 % weight scale nine layers late on one text, and misses a 1.5× bias on the 4-token text by the token clause. Less sensitive to a wrong weight than the rule it would replace, while being the first rule the unperturbed bge-m3 fp16 path passes.
- **Conceded:** first partner, round 2 — C9c's P2 and P5 figures: a zeroed weight row leaves the relative norm at or under 8.3e-3 and no token below 0.999.

### C12 — all-MiniLM-L6-v2 and multilingual-e5-base are not fp16-exact in their product weights, so on those two models the fp16 weight copy does change values, and their fp16 closeness figures already include that rounding.

- **Advanced by:** first partner
- **Entered:** round 2
- **Last moved:** round 2
- **Evidence:** Refuted as stated; true for all-MiniLM-L6-v2 only. numpy over `models/multilingual-e5-base/model.safetensors`, 73 product-weight tensors, 85 524 480 elements, all fp16-exact, max |w − f16(w)| = 0.0, so e5-base's 0.999983723 is the activations' rounding alone. `models/all-MiniLM-L6-v2/model.safetensors`, 37 tensors, 10 764 288 elements, 148 786 fp16-exact (1.4 %), max |w − f16(w)| 9.8e-4, max relative error 1.0 (values below fp16's subnormal floor are lost); only this model's 0.999999140 includes weight rounding. Pattern: the three XLM-RoBERTa/BAAI-lineage files are fp16-trained models upcast to fp32; MiniLM is a genuine fp32 file.
- **Conceded:** first partner, round 2 — the e5-base count, 85 524 480 of 85 524 480 fp16-exact.

## What could not be decided

## Recommendation

This recommendation is the discussion's reading of its register and binds nothing: the decision it bears on is the user's, recorded in `261113-1030-does-bge-m3-run-with-fp16-activations-on-the-closeness-bar-alone-or-in-fp32-where-the-layer-test-passes.md`, and a later discussion may take the subject up again by citing this one.

The register converged after four rounds under condition A, with sixteen claims checked, six refuted and none undecidable. What the checked claims establish, taken together: the spec's criterion for a result's correctness is C7, the cosine bar on the check set, which bge-m3 passes under fp16 activations with a wide margin (C1, C6); the 0.85 deviation of the layer test after layer 20 is the model's own numerical sensitivity concentrated in one token of one text, on the same elements the fp32 path deviates on, and not a kernel defect (C2, C8, C13); the layer test's fp16 rule as written is not a criterion for fp16 paths at width 1024 (C3, refuted as a criterion), while the fp32 path's layer test already answers the bring-up question for the fp16 path, because both read the identical weight bytes (C14, C20); and the fp16 weight copy is lossless on bge-m3, bge-small-en-v1.5 and multilingual-e5-base, so the issue beside this decision describes no defect (C7, C15, with C12 and C5 refining what the copy is and which path reads it).

On that reading the recommendation is option 2 of the decision in its second variant: bge-m3's measured path runs fp16 on the closeness bar alone; `runtime/tests/layers_exact.rs` gates on the `f32,fuse` path for every model, where the fp32 rule passes on every brought-up encoder (C17, C18, C20), and reports the measured path's maxima under the fp16 tolerance as a non-gating line, so the bring-up instrument keeps its meaning without deciding a path it was not built to judge; `kernel_f16.rs`'s pool test gains the width-1024 row (C19); and issue `261113-1030-the-fp16-weight-copy-…` closes with the fp16-exactness note in the encoder's header. What this does not do is produce a lead: under fp16 bge-m3 runs at about 20.05 s against 19.44 s, so the decision changes no verdict of the encoder comparison (C4), and the throughput work on the width-1024 products remains where the time is. The per-level distribution criterion for fp16 paths (C9a, C9b, C10) was explored and found separable from some faults and not from others (C9c); it is not recommended as a gate, and the fp32-path gate is preferred because it needs no new criterion.

The user ruled on this decision on 2026-11-13, after the discussion converged and before it closed, in the sense of this recommendation ("2:2", work item `## The user's words`); the ruling rests on the decision record and not on this text.
