The asirl adapter offers the cache-limit measurement candidates to selection, so noise can pick the 41 GiB no-limit one
---
Layer step 8 (`261115-1524-plan-asirl-three-backend-layer-v1.md`) fixed the MLX cache-limit rule at 1x the model's MLX activation term by screening `mlx-f16` against `mlx-f16-cache0x`, `-cache2x`, `-cache4x` and `-nocache`. Its executor reported that under `ASIRL_BACKEND=mlx` the adapter keeps offering all five as asirl candidates, and the selection takes the lowest screening median. The medians lay within 0.15 s of each other (4.508 s for the rule, 4.629 s for no limit), so a noisy session can select `mlx-f16-nocache`, whose memory reading was 41.15 GiB, above both budgets. The candidates exist for the rule's measurement and are not routing configurations.
---
**Filed by:** orchestrator, Kai Stalmann <ks@qantr.com>

Evidence: step 8's report, 2026-11-17; `bench/results/selection/multilingual-e5-base/20261117T200846Z-asirl.json`; `bench/results/memory/multilingual-e5-base/20261117T200636Z-asirl-mlx-f16-nocache.json`; `bench/harness/adapters/asirl.py`.

Acceptance: an ordinary `make configurations PROJECT=asirl` or `make compare` offers only routing configurations; the cache-limit candidates are reachable only by naming them for a measurement, with a test in `bench/harness/tests/test_asirl.py`. To be taken up no later than layer step 14 (asirl's candidates named by backend) or 16 (the encoders' records), whichever reaches the adapter first.

Resolved: layer step 14, 2026-11-18 — `candidates` returns only the routed configuration; the cache-limit configurations are accepted by name only (`make mem CONFIGURATIONS=…`, `make asirl-session`); tests `CandidateTest.test_selection_is_never_offered_a_measurement_configuration` (test_asirl.py) and `test_named_configurations_replace_the_candidates_for_a_measurement` (test_memory.py).
