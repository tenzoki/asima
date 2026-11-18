The kernel-variant sweep runs the M2 defaults first in every kernel, so its ratios may carry an order effect rather than a kernel difference
---
Companion step 32 (`261116-2028-plan-asirl-m2-floor-m3-machine-and-apple9-variants-v1.md`) added `make kernel-bench PART=variants` and wrote the M2 Max's sweep record `bench/results/kernel-variants/apple-m2-max-64gb/20261118T162105Z.json`. Two of its best-candidate ratios are larger than a change of one tunable makes plausible: attention with `ATTENTION_BK=16` at 0.30 of the defaults (2.006 ms against 6.651 ms) and pool with 512 threads at 0.65. The executor reported that the M2 defaults always run first in each kernel's sweep, so the defaults absorb whatever a first run costs (pipeline compile, clock ramp, cache warm-up beyond the two warm-up passes). The sweep also simplifies some shapes, as its record states: the GTE attention runs without rotary, the embed word table is capped at 4096 rows, and every linear product carries a bias. Step 35 chooses the Apple9 variants from the M3 Max's sweep read beside this one, so an order effect would choose a variant for the wrong reason on both machines.
---
**Filed by:** orchestrator, Kai Stalmann <ks@qantr.com>

Evidence: step 32's report, 2026-11-18; the record above; `tools/kernel-bench/src/variants.rs`.

Acceptance: the sweep runs the candidates of a kernel in an order that does not favour any one (rotated or interleaved across passes, the defaults included as a candidate like any other), the record states the order, and a repeat of the M2 Max's sweep shows whether the attention and pool ratios survive; a ratio that does not survive is named in the record as not a finding. To be taken up before step 33, whose M3 Max sweep is read beside this one.
