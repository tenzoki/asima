# Which language is the asima runtime written in, now that third-party packages are excluded?

---
**Domain:** code
**Filed by:** implementation-planner, Kai Stalmann <ks@qantr.com>
**Cross-references:** 261109-1521-spec-apple-silicon-inference-runtime-v1.md, 261109-1311-prior-art-and-rust-sme-status.md, 261109-1629-apple-silicon-inference-runtime-v1.md, 261109-1644-plan-apple-silicon-inference-runtime-v1.md

---

## Question

The goal sketch fixed Rust. The user reopened the choice ("Die Festlegung auf Rust kann hinterfrat werden, wenn zB C besser geeignet wäre ist das eine Option."), and the approved spec left it to the implementation plan. Two facts changed since the sketch. The spec's constraint "own code and Apple's system libraries only" removes every crate the sketch counted on (`objc2-metal`, `tokenizers`, `minijinja`, `cc`, PyO3). The GPU is now used for every model, so Metal is in version 1 from the first step. The choice must be made before the first line of runtime code, because every runtime step of the plan is written in it. The measurement harness is not affected: it stands outside the shipped runtime and is written in Python, with one small Go program for the ONNX Runtime comparison.

What version 1 needs from the language: access to Metal and to shader source in the Metal Shading Language, access to Accelerate, a C interface, a Go binding that builds without third-party Go modules, in-house tokenizers with Unicode normalisation and pattern matching, in-house readers for JSON and weight files, an interpreter for a subset of the chat-template language, and memory-mapped weight loading.

What the language does not decide: speed. The GPU routines are Metal Shading Language source in every candidate, and the CPU-side work that sits inside the timed region (tokenisation, batching, sampling) compiles to equivalent machine code from Rust, C and C++.

## Options

1. **Rust (stable, standard library only) for the runtime, one Objective-C module for the Metal host layer, Metal Shading Language for the GPU routines.** The Objective-C module exposes a flat C interface of about twenty functions (device, buffers, shader compilation, dispatch, commit). Rust calls it through hand-written `extern "C"` declarations. The published C header is written by hand, and the Go binding uses cgo over that header.
   - Pros: The largest in-house parts are string and data-structure code: three tokenizer families, a JSON reader, the weight-file readers and the template interpreter. Rust's standard library supplies UTF-8 strings, `char`, hash maps, vectors, slices, threads and locks, and the compiler rules out the memory errors that this kind of code produces in C. Thread safety of a loaded model, which the spec requires for concurrent goroutines, is checked by the type system. Verified on the reference machine on 2026-11-09: rustc, cargo, clippy and rustfmt 1.97.1 are installed; a standard-library-only static library linked with an Objective-C Metal object ran a GPU kernel when called from a C program and from a Go program built with `GOPROXY=off`.
   - Cons: Two compilers in the build (rustc and clang). The Objective-C layer is needed anyway, because Metal has no C interface and the binding crates are excluded. The `extern "C"` declarations and the published header mirror their counterparts by hand, so a mismatch is not caught by a compiler and needs a test. The `i8mm` and BF16 NEON intrinsics are unstable in Rust (analysis B.1); a CPU routine that needs them is written in C and compiled by the same clang step. The machine's default toolchain is rustc 1.80.0, so the project pins 1.97.1 in `rust-toolchain.toml`.
2. **C for the runtime, Objective-C for the Metal host layer, Metal Shading Language for the GPU routines.** One compiler, one build.
   - Pros: Metal, Accelerate, `mmap` and Grand Central Dispatch are used directly. The published header is the implementation's own declaration, checked by the compiler. cgo consumes the header natively. Every NEON intrinsic is available.
   - Cons: No containers and no string type. Arena, dynamic array, hash map, UTF-8 decoding and a dynamic value type for the template interpreter are written first, by hand. The tokenizers, the JSON reader, the checkpoint reader and the template interpreter are the code where C's memory errors occur, and the spec demands exact token identity over 24 scripts, emoji and control characters. Address and undefined-behaviour sanitizers in the test runs reduce that risk and do not remove it.
3. **C++ with Objective-C++ for the Metal host layer, Metal Shading Language for the GPU routines.** The route llama.cpp and MLX take.
   - Pros: Standard containers and strings, the same compiler as the Metal layer, direct use of every system interface, `extern "C"` for the published interface. Of the three it has the least friction with the platform.
   - Cons: No memory safety; the same sanitizer dependence as C. Exceptions must be stopped at every interface function. The sketch already weighed C++ and judged tokenizers and packaging harder in it.
4. **Swift for the runtime, Metal Shading Language for the GPU routines.**
   - Pros: Metal and Accelerate are first-class. The deferred Swift interface would come for free.
   - Cons: Swift's own Unicode handling follows the operating-system version, so token ids could differ between macOS releases; own tables are needed anyway. Exporting a C interface with streaming is awkward. Byte-level loops need unsafe pointers to be fast. Linking Swift code into a Go program adds the Swift runtime to the link.

Zig was named in the sketch and is not offered: it is not installed on the reference machine and adds a toolchain for no advantage over C.

## Constraints

- The shipped runtime contains own code and calls into Apple's system libraries only (spec, `## Constraints`). The compiler, the build tools and the standard library of the chosen language count as tools.
- A C interface and a Go interface are part of version 1. The Go interface builds with the standard Go toolchain without downloading third-party modules (spec C6).
- The reference machine is the only build and test machine. Installed there: Apple clang 21.0.0, Xcode 27.2, Go 1.26.0, rustc 1.97.1 (and 1.80.0 as default), Swift 6.4.2. The offline Metal shader compiler is not installed (`xcrun metal` reports a missing Metal Toolchain), so shaders are compiled at run time from source in every option, unless the user approves installing that component.
- The choice cannot be changed cheaply after the first model runs end to end: loaders, tokenizers and model paths would be rewritten. The Metal host module and the shader sources survive a change between options 1, 2 and 3.

## Recommendation

Option 1. Rust stays, on different grounds than the sketch gave. The sketch chose it for its ecosystem; that ground is gone. What remains is that most of version 1's own code is exactly the kind Rust is safest and most productive for, while the one part where C is more natural, the Metal host layer, is small and is Objective-C under every option. C would be better suited only if the build simplicity of a single compiler weighed more than the safety of the string-handling code; we judge it does not, given that the spec's correctness bar is exact token identity. C++ is the strongest alternative and the one to take if the user prefers to stay close to the code of the two fastest comparison projects.

What option 1 forecloses: a single-compiler build; a compiler-checked header; Rust intrinsics for `i8mm` and BF16; a native Swift interface later (a Swift interface would wrap the C header instead).

---
Answered: 261109-1629-apple-silicon-inference-runtime-v1.md, `## The user's words`, the line of 2026-11-12 ("a1 b1") — option 1: Rust with the standard library only for the runtime, one Objective-C module for the Metal host layer, Metal Shading Language for the GPU routines; ruled by user, Kai Stalmann <ks@qantr.com>

---
Implemented: commit 6111d87 — `Cargo.toml`, `rust-toolchain.toml` (1.97.1), `runtime/Cargo.toml` (no dependency), `runtime/build.rs` (the system clang compiles `runtime/gpu/host/metal_host.m`), `runtime/gpu/kernels/selftest.metal`; `.cargo/config.toml` sets the macOS 15 deployment target
