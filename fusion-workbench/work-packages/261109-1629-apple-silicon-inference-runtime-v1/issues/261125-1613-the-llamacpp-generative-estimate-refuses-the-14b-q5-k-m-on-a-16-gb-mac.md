The llama.cpp generative estimate refuses the 14B's q5_k_m on a 16 GB Mac although its reading is within 12 GiB
---
Main plan step 55's memory records (M2 Max) show the llama.cpp path's load estimate far above its reading for the 14B: q5_k_m, the 16 GB evidence configuration, reads 11.95 GiB (footprint 2.99 plus the mapped 8.96 GiB GGUF) against an estimate of 19.54 GiB; q8_0 reads 16.36 GiB against 23.95 GiB. Almost all of the 7.59 GiB surplus is the compute bound's `R·18H` cell term in `runtime/src/weights/budget.rs`, which was fitted on the embedder and gives 5.63 GiB at the generative context of 16 384 cells. Because 19.54 GiB exceeds a 16 GB machine's memory, the first budget check would refuse the 14B's 16 GB evidence configuration at load on a real 16 GB Mac, although the measured reading lies within 12 GiB. Step 55 fixes only an estimate below its reading, so it left the bound unchanged and documented it in `budget.rs` and `docs/hardware.md`.
---
**Filed by:** orchestrator, Kai Stalmann <ks@qantr.com>

Evidence: `bench/results/memory/ministral-3-14b/20261125T144143Z-asirl-llamacpp-q5_k_m.json` and `…-q8_0.json`; step 55's report, 2026-11-25.

Acceptance: the llama.cpp generative compute term is fitted on the generative path's own readings (or derived from llama.cpp's reported buffers) so that the estimate stays at or above every generative reading and the 14B q5_k_m estimate lies within 16 GiB; `runtime/tests/budget_harness.rs` and `bench/harness/memory.py`'s copy agree; `python3 -B -m bench.harness.memory --check bench/results/memory`, `make test` and `make lint` exit 0. To be taken up before the 16 GB evidence is reported in step 57.

Resolved: 2026-11-26 by orchestrator. The llama.cpp generative compute term is derived from llama.cpp's reported compute buffers for the decoder (u(C+4H)·4 + u·R·4 + u·V·4 + 160 MiB, llama_generate_compute_bytes in runtime/src/weights/budget.rs; the embedder bound is unchanged). 14B q5_k_m estimate 14.91 GiB against its 11.95 GiB reading, q8_0 19.33 GiB against 16.36 GiB; memory.py's copy agrees (budget_harness). Memory --check, make test, make lint, make bench-selftest exit 0.
