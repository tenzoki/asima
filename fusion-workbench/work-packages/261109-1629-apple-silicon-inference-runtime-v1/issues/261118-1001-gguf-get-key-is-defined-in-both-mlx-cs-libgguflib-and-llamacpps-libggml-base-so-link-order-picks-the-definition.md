`gguf_get_key` is defined in both mlx-c's `libgguflib.a` and llama.cpp's `libggml-base.a`, so link order picks which definition the shipped runtime binds
---
Layer step 11 (`261115-1524-plan-asirl-three-backend-layer-v1.md`) put llama.cpp's archives on the runtime's link line beside mlx-c's. Its executor reported that `gguf_get_key` is defined in mlx-c's `libgguflib.a` (MLX's vendored gguflib) and in llama.cpp's `libggml-base.a`. The link succeeds because static archives resolve a symbol at its first use, so which definition every caller binds is decided by archive order on the link line and not by anything the runtime states. The two are different libraries with different structures behind the same name; a caller of one bound to the other's definition is undefined behaviour that no closeness run need show. `make audit-own-code` does not check for symbols two listed archives both define.
---
**Filed by:** orchestrator, Kai Stalmann <ks@qantr.com>

Evidence: step 11's report, 2026-11-18; `runtime/build.rs` link order; `runtime/foreign-libraries.json`.

Acceptance: the runtime's link either has no symbol defined by two listed archives, or each such symbol is named in `runtime/foreign-libraries.json` with the definition each caller binds shown (for example by `nm` over the linked objects), and `make audit-own-code` fails on an unnamed duplicate. To be taken up before layer step 21, which runs MLX's GGUF-adjacent code beside llama.cpp's.
