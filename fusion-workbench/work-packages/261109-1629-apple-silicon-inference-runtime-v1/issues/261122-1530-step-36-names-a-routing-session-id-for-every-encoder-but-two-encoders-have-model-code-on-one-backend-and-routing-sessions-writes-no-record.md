Step 36 names a routing session's id for every encoder, but two encoders have model code on one backend only, and the routing-session tool writes no record of its own
---
Companion step 34 (`261116-2028-plan-asirl-m2-floor-m3-machine-and-apple9-variants-v1.md`) added `bench/harness/routing_sessions.py` (`make routing-sessions PART=encoders`). Per encoder it takes the configurations `manifest.BACKEND_CAPABILITIES` admits, measures closeness for each, runs one asirl session over the passing ones and prints the lowest median as the candidate entry. With one passing configuration it runs no session. snowflake-arctic-embed-m-v2.0 (`gte`, own path only) and Qwen3-Embedding-0.6B (`qwen3`, llama.cpp only) have model code on one backend, so no routing session can exist for them, while step 36 writes the M3 class's `session` as "that routing session's id". The tool also writes no record of its own (the plan names none): the candidate entry is printed and can be recomputed from the asirl-session record, but nothing durable names it.

The executor also reported, as small staleness: `KERNELS` in `bench/harness/adapters/asirl.py` is commented as the kernels with an Apple9 set but still lists linear and gate, so the adapter accepts `own-f16-a9.linear`, which the runtime refuses at load; and `bench/README.md`'s `results/` table lists neither `variant-selection/` nor `asirl-sessions/`.
---
**Filed by:** orchestrator, Kai Stalmann <ks@qantr.com>

Evidence: step 34's report, 2026-11-22; `bench/harness/routing_sessions.py`; `bench/harness/adapters/asirl.py`; `bench/README.md`.

Acceptance: the plan says what the M3 class's `session` holds for an encoder with one admitted configuration (for example the closeness record's id, or the M2 class's practice for the same model), and whether `make routing-sessions` writes a durable record; the adapter's `KERNELS` is the set of kernels with an Apple9 set, or the adapter refuses a configuration naming a kernel without one; the README's `results/` table lists both directories. To be taken up before step 35, whose session at the M3 Max runs `make routing-sessions`.
