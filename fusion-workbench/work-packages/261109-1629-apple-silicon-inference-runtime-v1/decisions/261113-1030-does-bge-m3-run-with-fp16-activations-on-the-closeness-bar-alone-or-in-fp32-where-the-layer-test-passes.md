# Does bge-m3 run with fp16 activations on the closeness bar alone, or in fp32, where the layer test passes as well?

---
**Domain:** code
**Filed by:** code-implementer, Kai Stalmann <ks@qantr.com>
**Cross-references:** 261109-1521-spec-apple-silicon-inference-runtime-v1.md, 261109-1644-plan-apple-silicon-inference-runtime-v1.md

---

## Question

Step 32 settled the path options per model by two gates: the closeness test of C7 (every cosine at least 0.999) and the layer test of step 30 (`runtime/tests/layers_exact.rs`), whose fp16 tolerance of 1e-1 + 1e-2 · |reference| was set so that the fp16 path of the models then built passed it. bge-m3 (step 36) is the first model where the two gates disagree. Measured on 2026-11-13 on the reference machine over the frozen request set (40 requests, 1 456 texts, 176 085 tokens) and the check set (254 compared texts):

| Path | Median wall time | Minimum cosine | Layer test |
|---|---|---|---|
| fp16 activations, fp16 weight copy, fused projection (the step-32 choice of the other three encoders) | 20.053 s (1.22 × MLX's 16.390 s) | 0.999957673 | fails: 8.5e-1 after layer 20 on the 127-token text |
| fp32 activations, fp16 weight copy, fused projection (what `PathOptions::measured` chooses for width 1 024 now) | 24.161 s (1.47 × MLX) | 0.999999996 | passes: 9.9e-4 after layer 20 |

The fp16 path's layer deviation is not a defect of asima: the recorded float32 reference itself lies 1.4e-3 from a float64 run of the publisher's model at that level and text (`layers_exact.rs`, `# bge-m3`), and asima's fp32 path lies 9.9e-4 from the record, so the text's deep layers amplify every rounding about a hundredfold; the half's rounding of 2^-11 becomes a deviation of the order a wrong weight would produce, and the layer test cannot tell the two apart for this model. The CLS vector that leaves the model is nevertheless within 4.2e-5 of the reference in cosine, two orders inside C7's bar. The dispatch of step 36 said "keep fp16 only if the minimum cosine is at least 0.999", a necessary condition; the plan's verification line runs the layer test before the check set, so the fp16 path cannot pass `make closeness MODEL=bge-m3` as the test stands.

## Options

1. **fp32 activations for bge-m3, as committed.** Both gates pass unchanged; the layer test keeps its meaning for the fp16 kernels on the models where it has one.
   - Pros: No test is loosened; the hidden states are within 1e-3 of the reference at every level.
   - Cons: 4.1 s slower over the request set; the gap to MLX widens from 1.22 × to 1.47 ×, and asima's own fp32 kernel bound for this model (24.599 s, step 23) already lies above MLX's time, so fp32 cannot lead on this model.
2. **fp16 activations for bge-m3 on C7 alone.** `PathOptions::measured` returns fp16 for width 1 024 as for the others, and the layer test, for a path with fp16 activations, either takes a looser criterion for this width (a per-level cosine, or an absolute term of the order of 1.0, which no longer catches a wrong bias) or runs the fp32 path for the bring-up question and leaves the fp16 kernels to the closeness test.
   - Pros: 20.053 s against 24.161 s; C7 holds with a margin of two orders.
   - Cons: The layer test's fp16 check is given up or weakened for this model; what the test would catch there, a wrong weight in the fp16 kernels alone, is caught only by the cosine.
3. **Defer until the generative part**, where the fp16 kernels are exercised again, and keep fp32 for the encoder part's interim comparison.

## Constraints

- C7: every cosine at least 0.999 against the uncompressed original; both paths meet it.
- The success criterion of version 1 is speed against the fastest comparison project for every model; on bge-m3 neither path leads MLX today.
- `make closeness MODEL=<m>` runs the layer test before the check set (Makefile, `closeness`).

## Recommendation

Option 2, once the layer test has a stated criterion for fp16 paths of this width that does not amount to switching it off: the layer test's question is whether the weights, offsets and stage order are right, which the fp32 path answers to 1e-3 for bge-m3, and the fp16 kernels' correctness is already established on three models; the 4.1 s are a fifth of the request set. Option 1 is what step 36 commits, so that the plan's verification line passes as written; the interim comparison of bge-m3 was recorded under it.

---
Answered: 261109-1629-apple-silicon-inference-runtime-v1.md, `## The user's words`, 2026-11-13 "2:2 3:1" — option 2 in the discussion's second variant (261113-1110-bge-m3-fp16-closeness-bar-alone.md): bge-m3's measured path runs fp16 on the closeness bar alone; the layer test gates on the f32,fuse path for every model and reports the fp16 maxima as a non-gating line; realised by the conditional sub-step of plan step 44; ruled by user, Kai Stalmann <ks@qantr.com>
Implemented: commit `9df3b6d` (plan step 44, 2026-11-13) — `PathOptions::measured` in `runtime/src/model/encoder_bert.rs` loses its width rule and bge-m3 takes the fp16 copy; the layer test gates on the `f32,fuse` path and reports the fp16 maxima without gating; the pool test gains the width-1024 row; bge-m3's closeness record passes at min cos 0.999957673 (`bench/results/closeness/bge-m3/`); issue `261113-1030-the-fp16-weight-copy-…` closed fixed in the same commit.
