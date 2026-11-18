The MLX shader-library test asserts the M2 Max's absolute compiled-in metallib path, which the bundle does not carry, so `make test` on the M3 Max is expected to fail there
---
Companion step 31 (`261116-2028-plan-asirl-m2-floor-m3-machine-and-apple9-variants-v1.md`) added `make foreign-bundle` and `make foreign-unpack`, which carry the archives, `mlx.metallib`, headers and build stamps to the second measurement machine. Its executor reported that `runtime/tests/mlx_shader_library.rs` (layer step 7, `d6b408b`) asserts that the compiled-in metallib path named by the mlx-c build record exists. That path is absolute and points into the M2 Max's `_deps/mlx-build/...` tree, which the bundle does not carry. On the M3 Max, after `make foreign-unpack`, that file is absent, so the test is expected to fail and `make test` with it. Spec C8 asks for the GPU self-test and the model walk on the M3 Max with the same shipped archives and `mlx.metallib`, and step 33's first session runs `make test` there.
---
**Filed by:** orchestrator, Kai Stalmann <ks@qantr.com>

Evidence: step 31's report, 2026-11-17; `runtime/tests/mlx_shader_library.rs`; `bench/results/mlxc-build/20261116T220054Z.json`; `bench/results/foreign-bundle/20261117T132644Z.json`.

Acceptance: on a tree holding only the unpacked bundle (no `_deps/mlx-build/`), `runtime/tests/mlx_shader_library.rs` either finds the metallib the bundle places or skips the compiled-in-path case by name, and `make test` exits 0 on the M2 Max as before. To be taken up before companion step 33.

Resolved: 2026-11-18 — the test always requires the shipped `bench/vendor/mlx-c/build/mlx.metallib`; the compiled-in path case is checked when present, skipped by name when absent and the build tree has no `_deps/`, and still fails when `_deps/` exists without it. Shown on a scratch tree holding only the unpacked bundle (`make foreign-unpack`, reads of the live `_deps` denied by sandbox-exec): `make test` exit 0, the skip line printed, cases (i)-(v) pass.
