The asirl adapter refuses `default` under `ASIRL_BACKEND=mlx` and `mlx-f16` without it, so an asirl-only session over both stops at create
---
Companion step 30 (`261116-2028-plan-asirl-m2-floor-m3-machine-and-apple9-variants-v1.md`) added `make asirl-session MODEL=<m> CONFIGURATIONS=a,b[,…]` (`bench/harness/asirl_session.py`), which times several asirl configurations in one session. Its executor reported that `bench/harness/adapters/asirl.py` `create` still keys the admissible configuration on the process environment: it refuses `default` while `ASIRL_BACKEND=mlx` is set, and refuses `mlx-f16` while it is unset. A real `make asirl-session CONFIGURATIONS=default,mlx-f16` therefore stops at create with `CannotRun` before its rounds. The tool's tests pass over the fake adapter, so nothing in `make bench-selftest` shows it. Since layer step 7 (`d6b408b`) the load options carry `backend`, so the adapter could select the backend per configuration instead of per process; doing that now would contradict tests the experiment plan pinned. The executor placed the change with the reworking of configuration names in step 32 or 34.
---
**Filed by:** orchestrator, Kai Stalmann <ks@qantr.com>

Evidence: step 30's report, 2026-11-17; `bench/harness/adapters/asirl.py` `create`; layer step 7's `asirl_load_options.backend`.

Acceptance: `make asirl-session MODEL=multilingual-e5-base CONFIGURATIONS=default,mlx-f16` runs both configurations in one process on the M2 Max and writes a record under `bench/results/asirl-sessions/`, with a test in `bench/harness/tests/test_asirl.py` holding that the configuration, not the environment, picks the backend. To be taken up no later than companion step 35, whose variant comparison runs asirl-only sessions.

Progress: layer step 14, 2026-11-18 — the configuration picks the backend through `--backend`, held by `ConfigurationTest.test_the_configuration_and_not_the_environment_picks_the_backend`; `default` is retired, so the acceptance command reads `make asirl-session MODEL=multilingual-e5-base CONFIGURATIONS=own-f16,mlx-f16`. Open: that live run, which needs closeness records in force under the new names (steps 16/17).
