# What do the records say about the open items of round 3: the embedder's GGUF type, the language of the MLX model code, ONNX Runtime as a backend, llama.cpp's common library, and how the metallib ships?

---
**Domain:** data
**Partners:** orchestrator and consultant
**Rounds:** 3
**Ceiling:** 8
**Outcome:** converged
**Cross-references:** 261114-2043-phase-f-scope-under-asirl.md; 261114-2125-item-8-four-answers-cost-and-support.md; 261114-1033-plan-asirl-experiment-multilingual-e5-base-over-mlx-c.md (step 8); 261114-0922-asirl-three-backend-forecast.md (finding 2, finding 6 items 2, 4, 10, 12); 261114-1749-asirl-experiment-multilingual-e5-base.md (findings 6, 7); 261109-1521-spec-apple-silicon-inference-runtime-v1.md; 261109-1644-plan-apple-silicon-inference-runtime-v1.md (steps 46 to 48, 53); 261109-1629-apple-silicon-inference-runtime-v1.md (`## The user's words`); the decision on the runtime's language of 2026-11-12

---

## Question

The third clarification round of the spec revision (experiment plan step 8, 2026-11-15) put items 4, 10, 11 and 12 of the forecast's finding 6 and three sub-questions to the user. The user ruled items 4 (own converter, option 1) and 11 (everything renamed to asirl, option 1) and confirmed the reading of 7b, and sent the rest to a bounded discussion: 4b (the converter's output type for Qwen3-Embedding-0.6B: f16 as measured, bf16 as the source, or both), 10 (the language of the MLX model code: Rust against mlx-c's C header, C++ against MLX's own API without mlx-c, or C++ against mlx-c), 12 (ONNX Runtime as a fourth backend or expressly none), 2c (whether llama.cpp's `common` library joins the link list for its jinja template engine, or steps 46 to 48 stay own code for both generative models), and 2a (how a shipped build delivers `mlx.metallib`: beside the caller's binary, a path asirl sets through `mlx_metal_set_metallib_path`, or a JIT build). The discussion checks the facts each option rests on, so that the user rules with the facts that held.

## What held up

### C2 — The f16 GGUF of Qwen3-Embedding-0.6B carries 896 704 product weights below fp16's normal range after the bf16→f16 cast, and its closeness record passes at a cosine minimum of 0.9999987, so the cast's precision loss is measured as harmless for this model.

- **Advanced by:** orchestrator
- **Entered:** round 1
- **Last moved:** round 1
- **Evidence:** `runtime/src/model/encoder_bert.rs:66–68` and plan line 105 (product weights, not every weight); `bench/results/closeness/Qwen3-Embedding-0.6B/20261110T160923Z-llamacpp-f16-sorted-s16.json` cosine minimum 0.9999986612, pass; the f32 file of the same session 0.9999986752, so the cast costs 1.4e-8 against the uncast file.

### C3 — The runtime's language is a ruled decision record (Rust, standard library, one Objective-C module; 2026-11-12); options 2 and 3 of item 10 add a C++ compilation unit and depart from that ruling, option 1 does not.

- **Advanced by:** orchestrator
- **Entered:** round 1
- **Last moved:** round 1
- **Evidence:** `…/decisions/261109-1644-which-language-is-the-runtime-written-in-now-that-third-party-packages-are-excluded.md` (option 1 ruled, "a1 b1", commit `6111d87`); `runtime/Cargo.toml:17–18`; `runtime/build.rs:61–63, 165–184`. The ruling's "standard library only" is already departed from by the mlx-c link under the asirl ruling — item 2's revision, not item 10's.

### C4 — mlx-c 0.8.0 exports every operation a generative decoder over MLX needs beyond what the experiment used; nothing a decoder needs exists only in MLX's C++ API.

- **Advanced by:** orchestrator
- **Entered:** round 1
- **Last moved:** round 1
- **Evidence:** `bench/vendor/mlx-c/mlx/c/ops.h:925–935` `mlx_quantized_matmul` with mode; `fast.h:185–194` rope, `:179–184` rms_norm, `:205–215` SDPA with `mask_mode` "causal"; KV cache by `mlx_concatenate` (`ops.h:218`, as `mlx_lm/models/cache.py:213–214`); `random.h:60–65` categorical; `ops.h:113` argmax. The 9B's linear-attention layers (`mlx_lm/models/qwen3_5.py`, `gated_delta.py`) use a custom Metal kernel, which mlx-c exposes (`fast.h:161–177` `mlx_fast_metal_kernel_*`) beside MLX's built-in `mlx_fast_gated_delta_update` (`fast.h:99–108`); the causal convolution is `mlx_conv1d` (`ops.h:228`). ministral3 needs nothing beyond rope, SDPA and the cache.

### C5 — mlx-c lags MLX: about ten tags since February 2025 against MLX's more frequent ones, each pinned to one MLX version, so under option 1 or 3 an MLX bump waits for an mlx-c tag by default.

- **Advanced by:** orchestrator
- **Entered:** round 1
- **Last moved:** round 1
- **Evidence:** mlx-c tags v0.1.1 (2025-02-21) to v0.8.0 (2026-10-26), ten; MLX tags v0.22.1 (2025-02-06) to v0.32.4 (2026-10-14), thirty-six; `bench/vendor/mlx-c/CMakeLists.txt:38` `GIT_TAG v0.32.4`, twenty pin bumps in its history. Qualification: `MLX_C_USE_SYSTEM_MLX` (`CMakeLists.txt:16, 32–33`) builds mlx-c against an installed MLX of the caller's choosing, so the wait is the default path, not a necessity; whether a mismatched pair compiles is not decidable here.

### C6 — Option 2 of item 10 removes only libmlxc (1.4 MB) from the link list; libmlx is C++ and already pulls `-lc++`, so the saving is one archive and one tag cadence, not the C++ runtime.

- **Advanced by:** orchestrator
- **Entered:** round 1
- **Last moved:** round 1
- **Evidence:** `bench/results/mlxc-build/20261114T140400Z.json` `archives[3]` 1 418 016 bytes; `runtime/build.rs:148–152`; `nm -g -u libmlx.a` 2 637 undefined C++-runtime symbols against libmlxc's 361; MLX's public headers include neither fmt nor json.

### C8 — On every encoder model where ORT and another backend both ran, ORT's median is a multiple of the fastest other project's, so by the lead rule no model of the set would route to ORT; on snowflake, ORT's sole-competitor model, asima's own path runs 7.639 s against ORT's 32.464 s.

- **Advanced by:** orchestrator
- **Entered:** round 1
- **Last moved:** round 1
- **Evidence:** `bench/results/compare-encoders/*/20261113T*-ort.json` beside the others: MiniLM 7.078 vs 1.042/1.880; bge-small 10.186 vs 1.797/2.835; e5 24.392 vs 5.079/5.952; zeroshot 26.783 vs 5.091/5.340; sat 7.946 vs 1.662; NER 26.789 vs 4.922 — factors 4.8 to 6.8; ORT does not take part on bge-m3 and Qwen3; snowflake `…/20261113T214435Z-asima.json` 7.639 vs ORT 32.464, llama.cpp and MLX cannot run GTE. `261113-2347-encoder-part-comparison.md` lines 35–47.

### C9 — Linking llama.cpp's `common` for its jinja engine brings `libllama-common.a`, `libllama-common-base.a` and `libcpp-httplib.a` onto the link list, plus whatever `common` links.

- **Advanced by:** orchestrator
- **Entered:** round 1
- **Last moved:** round 1
- **Evidence:** `bench/llamacpp/CMakeLists.txt:33–36` (8 953 232, 4 472 and 1 539 568 bytes); `common/CMakeLists.txt:139, 153–154, 188` (nlohmann and sheredom vendored, cpp-httplib PRIVATE, llguidance OFF); curl is a deprecated option, OpenSSL OFF in the vendored build (`build_llamacpp.sh:86`); `nm -g -u libllama-common.a` shows no curl, SSL or CRYPTO symbol; the runner's `otool -L` lists system frameworks and libc++ only. The jinja engine is six objects of the archive, beside 57 others (download, hf-cache, subproc, chat parsers). Qualification: which objects a static link of `chat.cpp` pulls, and whether the chain reaches httplib, is not decidable without a link test.

### C10 — The two generative models' templates use jinja features beyond a fixed string, and plan steps 47 and 48 scope the own interpreter to exactly those constructs, so option 1 of 2c is bounded, planned work.

- **Advanced by:** orchestrator
- **Entered:** round 1
- **Last moved:** round 1
- **Evidence:** `models/qwen3.5-9b/chat_template.jinja` (`enable_thinking`, tools, `messages[::-1]`, `namespace`, a macro, string methods, filters, `loop.previtem`/`nextitem`); `models/ministral-3-14b/chat_template.jinja` (`namespace`, macro with keyword arguments, `tojson`, `join`, dict literals, `raise_exception`, tools); the plan's `### Text handling without third-party code` (line 330) lists exactly that set; steps 47 (lines 1043–1048) and 48 (1051–1056) are scoped to it and verified by `template-check` against step 11's renders.

### C11 — A static library has no run-time location of its own, so option 2's default "beside the library" cannot be resolved by asirl at run time; the resolvable defaults are beside the caller's executable or a path the caller names at load.

- **Advanced by:** orchestrator
- **Entered:** round 1
- **Last moved:** round 1
- **Evidence:** `Makefile:71–72, 113`, `runtime/Cargo.toml:15` `staticlib`, `go/asima/asima.go:34`; `asima.h:137–142` `asima_load_options` holds `memory_limit` alone. MLX's colocated lookup uses `dladdr` on a function inside libmlx (`mlx/backend/common/utils.cpp:10–19`), which in a static link lives in the caller's executable, so it lands beside the executable; the setter `mlx_metal_set_metallib_path` (`mlx/c/metal.h:33` → `metal.cpp:55`) is consulted before every automatic lookup (`device.cpp:197–208`), then the colocated file (`:212–215`).

### C12 — Under a JIT build the 3.5 MB metallib covers the kernels outside the JIT guard, every other kernel is compiled from embedded source at first use through Metal's run-time compiler, which needs no Metal Toolchain, and MLX caches the compiled library in-process only.

- **Advanced by:** orchestrator
- **Entered:** round 1
- **Last moved:** round 1
- **Evidence:** `mlxc-build` record `metallib_jit.bytes` 3 517 576 against 215 960 800; `mlx/backend/metal/kernels/CMakeLists.txt:49–63` (unconditional: arg_reduce, conv, dot, gather_mm_offsets, layer_norm, random, rms_norm, rope, SDPA, gated_delta_update, fence) and `:130–191` (under the guard: unary, binary, copy, reduce, softmax, sort, quantized, gemv, steel GEMM and attention — the decoder's hot kernels); `jit_kernels.cpp` 49 getters; `device.cpp:826–845, 694` `newLibrary` from source, cache `library_map_` in-process, no `MTLBinaryArchive`. Run-time compilation without the toolchain is what `runtime/gpu/host/metal_host.m:213–215` does today. Qualification: whether macOS's shader cache spares a second process the compile is not decidable here.

### C13 — The compiled-in metallib path of the present build is an absolute path of the reference checkout, so the option ruled 2a:2 in round 1 resolves on another machine only if that directory exists there.

- **Advanced by:** consultant
- **Entered:** round 1
- **Last moved:** round 1
- **Evidence:** `mlxc-build` record `configure.release` `-DMLX_METAL_PATH=/System/Volumes/Data/…/bench/vendor/mlx-c/build`; `mlx/backend/metal/CMakeLists.txt:160–167`; `device.cpp:35, 252–253` (the last lookup); `runtime/build.rs:73–76`.

### C14 — Item 10's option 3 (C++ against mlx-c) is the user's own wording of 2026-11-14, and option 1 (Rust against mlx-c) is the measured state of the experiment; the ruling chooses between the earlier words and what was built, not between two untried designs.

- **Advanced by:** consultant
- **Entered:** round 1
- **Last moved:** round 1
- **Evidence:** work item `## The user's words` line 36 ("Wir schreiben die Modelle in C++ gegen mlx-c neu"); experiment plan step 2, commits `a65bc45`, `135a9a7`, `23aa5e2`, `7a76712`; `runtime/tests/mlx_layout.rs`.

### C15 — With ax-k2-1's int8 files ONNX Runtime fails asirl's own closeness condition on six of seven models, so under the rulings already made (5:1, i:Nein) it could not be a routed backend on those files whatever its speed; only an fp32 ONNX run, which no record holds, could change that.

- **Advanced by:** consultant
- **Entered:** round 1
- **Last moved:** round 1
- **Evidence:** the verdicts of C7's records; work item lines 40–41 (item 5 option 1; "i:Nein"); `bench/models.toml` `[models.ort]` tables name ax-k2-1's files; no fp32 ONNX record under `bench/results/`.

### C16 — On 4b the records bound the cast's cost from above and the speed question from one side: the f32 GGUF is the uncast reference for the f16 file, and the f16 file was the faster at screening; a bf16 file's speed is unmeasured.

- **Advanced by:** consultant
- **Entered:** round 1
- **Last moved:** round 1
- **Evidence:** selection record `20261110T160923Z-llamacpp.json`: f16-sorted-s16 23.723 s, f32-sorted-s16 25.540 s; closeness minima 0.9999986612 and 0.9999986752. A bf16 output beats f16 only if llama.cpp's bf16 Metal path is faster than its f16 path on this model, which nothing measures (C1).

### C18 — The mlx-c archives of the experiment build are built for macOS 27.2, not the ruled macOS 15; this is a fact of the build that 2a and the shipped-build design rest on, and it separates none of item 10's options.

- **Advanced by:** consultant
- **Entered:** round 2
- **Last moved:** round 2
- **Evidence:** `otool -l` on `bench/vendor/mlx-c/build/libmlx.a` shows `minos 27.2` on all 126 members, `libmlxc.a` 27.2 on all 26; `compile_commands.json` `-mmacosx-version-min=27.2`; `bench/tools/build_mlxc.sh` sets no `CMAKE_OSX_DEPLOYMENT_TARGET`, so CMake took the host's version. asima targets macOS 15 (`.cargo/config.toml` `MACOSX_DEPLOYMENT_TARGET = "15.0"`, `runtime/build.rs:104, 177`; `libasima.a` members read 11.0 and 15.0). Not decidable here: whether MLX v0.32.4 and metal-cpp build with `CMAKE_OSX_DEPLOYMENT_TARGET=15.0` (`CMakeLists.txt:203` requires SDK ≥ 14.0, which says nothing about the deployment target); a rebuild with the flag decides it.

## What fell

### C1 — The vendored llama.cpp build runs bf16 GGUF weights on Metal through native bf16 kernels only if the build enabled them; the build script passes no bf16 option, so a bf16 file's speed against the measured f16 figure is unmeasured and may be slower.

- **Advanced by:** orchestrator
- **Entered:** round 1
- **Last moved:** round 1
- **Evidence:** llama.cpp v0.9.0 has no build-time bf16 option for Metal (`ggml/src/ggml-metal/CMakeLists.txt:24, 78` offer `GGML_METAL_NDEBUG` and `GGML_METAL_EMBED_LIBRARY` only; the `GGML_*_BF16` options are AVX512/AMX, CPU); bf16 is detected at run time from the GPU family (`ggml-metal-device.m:1141–1144`, Apple6 or Metal3, off only by `GGML_METAL_BF16_DISABLE`), and with the embedded library (`build_llamacpp.sh:86`) the kernels are compiled at run time with `GGML_METAL_HAS_BF16` set (`ggml-metal-device.m:456–460, 487–493`). The figure quoted, 5.952 s, is e5-base's llama.cpp median; Qwen3-Embedding-0.6B's is 23.656 s. What holds: no bf16 GGUF of the embedder was ever screened (the converter writes f16 and f32 for encoders, `build_llamacpp.sh:209`; the selection record lists four f16 and four f32 candidates), so its speed is unmeasured.
- **Conceded:** orchestrator, round 1 — `ggml-metal-device.m:1141–1144`: bf16 kernels are present on the reference machine without any build option; the mechanism and the figure were wrong.

### C7 — The ONNX Runtime int8 files ax-k2-1 runs have no closeness record against the uncompressed original.

- **Advanced by:** orchestrator
- **Entered:** round 1
- **Last moved:** round 1
- **Evidence:** the opposite holds: `bench/results/closeness/<model>/20261110T0926*-ort-default.json` exist for all seven models ORT runs, measured against the fp32 reference (`bench/reference/<model>/closeness.json`, transformers 5.22.2, float32, CPU): MiniLM 0.9707 fail, bge-small 0.9221 fail, e5 0.9383 fail, snowflake 0.9425 fail, zeroshot identical share 0.933 fail, NER 0.9973 fail, sat 0.99968 pass; each carries `verdict_does_not_decide_participation: true` (`bench/README.md:84`). The int8 files' agreement is measured and six of seven fail the bar; the flag only keeps ORT in the timing.
- **Conceded:** orchestrator, round 1 — the seven records; what survives is C15's consequence, that ORT on those files fails asirl's own closeness condition.

### C17 — Under option 2 of item 10 the runtime would compile C++ with the system clang++ in `build.rs` the way it compiles the Objective-C module today; MLX's public headers require C++17 and metal-cpp only inside MLX's own build, so a C++ module would include `mlx/mlx.h` alone, and the link line would change only by dropping libmlxc.

- **Advanced by:** orchestrator
- **Entered:** round 2
- **Last moved:** round 2
- **Evidence:** what falls: MLX requires **C++20** and exports it to every consumer (`mlx-src/CMakeLists.txt:25–26, 155` `target_compile_features(mlx INTERFACE cxx_std_20)`; `mlx/device.h:29` `operator== … = default`; `clang++ -std=c++17 -Werror -fsyntax-only` exits 1, `-std=c++20` exits 0), and under `build.rs`'s `-Wall -Wextra -Werror` (`runtime/build.rs:174–176`) the include fails with `-I` (`mlx/allocator.h:50` unused parameter) and passes with `-isystem`; `-DMLX_STATIC` is not a condition for the compile but matches how all 126 members of `libmlx.a` were built (round 3). Sharpened in round 3: under `-std=c++17` clang accepts the headers with three `-Wc++20-extensions` warnings, which `-isystem` suppresses, so `-std=c++20` has to be set deliberately in `build.rs`; the INTERFACE feature reaches CMake consumers only. What holds: `clang++ -E -M` on `mlx/mlx.h` lists 35 headers under `mlx/` and SDK headers, none under `_deps/metal_cpp-src`, `fmt-src` or `json-src`; `nm -g -u libmlx.a` holds no `_mlx_*` C symbol, so the link line loses `-lmlxc` alone (`go/asima/link_mlx.go:19` likewise); `-lc++` stays; the audit's verdict does not move (`runtime/audit_own_code.py:131–169, 202` marks libmlx, libjaccl and libgguflib foreign under either option). The headers live only in the FetchContent checkout `bench/vendor/mlx-c/build/_deps/mlx-src/`.
- **Conceded:** orchestrator, round 2 — `CMakeLists.txt:155` and the compile test: C++20, `-isystem`; the corrected shape (C++20 via the system clang++, `mlx/mlx.h` alone, link line minus libmlxc) the consultant would record as checked.

## What could not be decided

## Recommendation

Written at `--close`, after convergence in round 3 and on the user's word. **This recommendation binds nothing**: the five items are the user's to rule in the spec revision.

4b. The records favour f16 as the converter's output for Qwen3-Embedding-0.6B: it is the measured, faster file (C16) and the cast's cost is 1.4e-8 of cosine minimum (C2). bf16 is unmeasured on the llama.cpp Metal path, whose bf16 kernels are present at run time without a build option (C1 corrected); measuring a bf16 GGUF costs one conversion and one screening, so "both, the faster passing one" is cheap if the user wants the question closed by a figure rather than by the measured default.

10. The records favour Rust against mlx-c's C header (option 1): it is the measured state (C14), stays inside the language ruling of 2026-11-12 (C3), and mlx-c covers every operation a decoder needs, the 9B's linear attention included (C4). What option 2 would buy is one archive of 1.4 MB and freedom from mlx-c's slower tag cadence (C5, C6), which `MLX_C_USE_SYSTEM_MLX` also gives; what it would cost is a C++20 module compiled under `-isystem` beside the Objective-C one (C17 corrected) and a departure from the ruling. Option 3 is the user's own earlier wording and adds the C++ module without the saving.

12. The records support stating ONNX Runtime as not a backend (option 1): no model would route to it by speed (C8), and on ax-k2-1's int8 files it fails asirl's own closeness condition on six of seven models (C15), so under 5:1 and "i:Nein" it could not be routed on those files whatever its speed; an fp32 ONNX run, which no record holds, is the only thing that could reopen it.

2c. The records favour own template code for both generative models (option 1): the interpreter is scoped and planned (C10), `libllama` alone cannot render the 9B's template (closed discussion 261114-2125, C1), and `common` brings three archives whose static-link reach is unmeasured (C9). Option 2 reverses the 2026-11-09 answer that this project writes the chat templates.

2a. The records rule out the compiled-in path as the shipping mechanism (C13) and the phrase "beside the library" (C11). What remains is MLX's own first and second lookup: a path asirl sets through `mlx_metal_set_metallib_path` from a location the caller names at load, falling back to beside the caller's executable, with the error of 7:1 when the file is missing (option 2 with option 1 as its default); the JIT build halves nothing but the file size and moves the decoder's hot kernels into a per-process run-time compile whose system-cache behaviour is unmeasured (C12). Whichever is chosen, C18 stands in front of the shipped build: the archives carry a macOS 27.2 minimum against asima's macOS 15 target, and a rebuild with `CMAKE_OSX_DEPLOYMENT_TARGET=15.0` has to be run and recorded before the tier claim or the deployment target of the spec is restated.
