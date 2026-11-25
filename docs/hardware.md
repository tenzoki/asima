# The hardware asirl runs on

What spec C8 asks the delivered documentation to state: the hardware floor, the CPU target of every build that goes into the shipped runtime, the minimum system, the chip classes and the machine each was measured on, and what was not tested on real hardware. Plan step 55 wrote this page on 2026-11-25; the memory figures at its end are the M2 Max's records under `bench/results/memory/`.

## The floor: the M2

asirl runs on every Apple Silicon Mac from the M2 on.

- **CPU:** the M2's instruction set, what the compiler's `apple-m2` target enables, the Armv8.6-A level (BF16 and the int8 matrix product over the M1's Armv8.5-A). No CPU code of the shipped build is compiled for more, and none for the build machine: a build on the M3 Max yields the same instructions as a build on the M2 Max. `apple-m3` adds no user-level instruction over `apple-m2`, so the M2 baseline withholds nothing from the M3.
- **GPU:** the Apple8 family, the M2's. The own path's kernels and llama.cpp's Metal kernels are compiled from source on the user's device at load; MLX's shader library `mlx.metallib` is compiled ahead for the macOS 27.0 target, its generation-specific kernels chosen on the device at run time.
- **A Mac below the M2 is refused at load**, with `ASIRL_ERROR_UNSUPPORTED` and an error naming its chip: `the chip <name> (GPU family Apple<n>) is below asirl's floor, the M2 (GPU family Apple8)`. The check runs before any file is read and before any call into mlx-c or llama.cpp, the error comes back as a value, and the calling process keeps running (`runtime/src/device.rs`; `docs/interface.md`, "The GPU floor is the M2").

**The M1 is no longer a target.** The floor was the M1 until the user's ruling of 2026-11-16 ("Wir bauen für M2 aufwärts"); since then an M1 is refused as above. No Mac below the M2 was at hand, so the refusal was shown by the function that maps a GPU family to its answer and by a load with the family injected in a test (`runtime/tests/device.rs`), never on an M1.

## The CPU target of every build

Each compilation of CPU code that goes into the shipped runtime names its target explicitly, at most `apple-m2`, or takes the toolchain's default, which is `apple-m1` for clang 21 and Rust 1.97.1; none names `native`, and llama.cpp's `GGML_NATIVE` is off. `make audit-own-code` holds the own build settings and the newest build record of each foreign project to the list of admitted targets in `runtime/foreign-libraries.json` (`cpu_targets`: `apple-m1`, `apple-m2`).

| Build | CPU target | Set by | Record |
|---|---|---|---|
| asirl's own objects (Rust, and the Objective-C Metal host module compiled by `runtime/build.rs`) | `apple-m1` | named explicitly: `-C target-cpu=apple-m1` in `.cargo/config.toml` for rustc, `-mcpu=apple-m1` from `runtime/build.rs` for clang; the build refuses a run in which the two differ | the library build identity, `asirl_build()`, which names the CPU target |
| mlx-c 0.8.0 and MLX 0.32.4 (`libmlxc.a`, `libmlx.a`, `libjaccl.a`) | `apple-m1` | clang's default: none of the 135 compile commands names a CPU flag | `bench/results/mlxc-build/20261116T220054Z.json`, `cpu_target` |
| llama.cpp (`libllama.a` and the ggml archives) | `apple-m2` | `-DGGML_NATIVE=OFF` and `-mcpu=apple-m2` for C, C++ and Objective-C | `bench/results/llamacpp-build/20261117T061534Z.json`, `cpu_target` |

Both `apple-m1` and `apple-m2` run on every M2 and later.

## The minimum system: macOS 27.0

The runtime and every linked foreign archive are built for the deployment target macOS 27.0 (`runtime/foreign-libraries.json`, `deployment_target`; the build records name it for each archive member). It is the minimum system of version 1; no older macOS was tried.

## The chip classes and the machines they were measured on

The router reads the chip class at load from the GPU family and takes the routing entry of that class from `bench/models.toml` (`runtime/routing.json`):

| Class | GPU family | Measured on |
|---|---|---|
| M2 | Apple8 | the M2 Max with 64 GB (`apple-m2-max-64gb`), the build machine |
| M3 | Apple9 and later | the M3 Max with 128 GB (`apple-m3-max-128gb`) |

Every speed and closeness figure of version 1 was measured on one of these two machines and names it in its record. **A chip newer than the M3** (an M4, an M5 and later) belongs to the Apple9 family or a later one and takes the M3 class's entry and the kernel variants that ship for it; no speed or closeness claim is made for it, because neither measurement machine is such a chip.

## 16 GB and 8 GB machines

**Operation on 16 GB and 8 GB machines was not tested on real hardware.** The project has no such Mac. The two tiers of C8 are checked on the M2 Max by the memory budget instead: the 16 GB tier against a budget of 12 GiB, the 8 GB tier against 5 GiB, each held against the ruled memory reading of a run of the model's frozen request set (`bench/harness/memory.py`; `make mem`). The reading is the one the user ruled on 2026-11-12, applied per path: the peak footprint of the process plus the weight files it maps and wraps as GPU buffers on the own path; the peak footprint alone on the MLX path, which copies its weights, a quantised file loaded from the cache included; the peak footprint plus the mapped GGUF on the llama.cpp path. Building a cached file is held to the same budgets: its reading is the peak footprint of the load that built, from the published weights into an empty cache directory, plus the largest range the build wrapped at once.

### The generation part on the M2 Max

The records of plan step 55 (`make mem PART=generation`, 2026-11-25, one-minute load average under 3.0 at each start). Each configuration was first built from the published weights into an empty cache directory, and the ordinary run then loaded the file that build wrote. The 9B's 16 GB evidence is its routed configuration; the 14B's routed configuration lies over 12 GiB, so its 16 GB evidence is `q5_k_m` (spec C8, "one configuration within the budget stands beside it as the 16 GB evidence, with no speed claim attached").

| Model, configuration | Role | Ruled reading | 12 GiB | 5 GiB | Budget estimate | Build reading | Build duration | Record |
|---|---|---|---|---|---|---|---|---|
| qwen3.5-9b, MLX `nvfp4mo_mxfp8` | routed, and the 16 GB evidence | 9.72 GiB (footprint alone) | within | over | 11.87 GiB | 9.43 GiB | 16.2 s | `qwen3.5-9b/20261125T143404Z-asirl-mlx-nvfp4mo_mxfp8.json` |
| ministral-3-14b, llama.cpp `q8_0` | routed | 16.36 GiB (2.99 footprint + 13.37 GGUF) | over | over | 23.95 GiB | 2.80 GiB | 12.4 s | `ministral-3-14b/20261125T144143Z-asirl-llamacpp-q8_0.json` |
| ministral-3-14b, llama.cpp `q5_k_m` | the 16 GB evidence | 11.95 GiB (2.99 footprint + 8.96 GGUF) | within | over | 19.54 GiB | 2.76 GiB | 61.6 s | `ministral-3-14b/20261125T144143Z-asirl-llamacpp-q5_k_m.json` |

The build reading is the peak footprint of the whole load that built, plus the largest range the build wrapped (the 9B's largest nvfp4 tensor, 0.09 GiB; nothing on the 14B's builds, which quantise on the CPU), so it bounds the build from above; every build lies within 12 GiB. The 14B's `q5_k_m` reading lies 0.05 GiB under 12 GiB. Neither generative model fits the 5 GiB of the 8 GB tier, so both are listed as **not supported on 8 GB**.

**The budget's estimate on a 16 GB machine.** The runtime refuses a load whose estimate exceeds the machine's memory before it touches the cache. The table's estimates are those the records carry. The 9B's, 11.87 GiB, fits 16 GB. The 14B's `q5_k_m` estimate in its record, 19.54 GiB, did not: its llama.cpp compute bound, fitted on the embedder, stood 7.59 GiB above the reading, so on a 16 GB Mac the runtime would have refused the configuration whose reading lies within 12 GiB. The bound has since been derived from the compute buffers llama.cpp reports for the decoder's own context (`runtime/src/weights/budget.rs`, `# The generative terms against the readings`; issue `261125-1613-…`): the `q5_k_m` estimate is now 14.91 GiB, 2.97 GiB above its reading, and 15.27 GiB for a load that builds the cached file first, both within a 16 GB machine's memory; `q8_0`'s is 19.33 GiB, 2.96 GiB above its reading. The records were not measured anew.

### The encoder part on the M2 Max

The newest record of each encoder's routed configuration (`bench/results/memory/<model>/`, 2026-11-22): every reading lies within both budgets, so all nine encoders are expected to run on 8 GB as well.

| Model | Configuration | Ruled reading |
|---|---|---|
| all-MiniLM-L6-v2 | `own-f16` | 0.17 GiB |
| bge-small-en-v1.5 | `own-f16` | 0.24 GiB |
| snowflake-arctic-embed-m-v2.0 | `own-f16` | 1.51 GiB |
| multilingual-e5-base | `mlx-f16` | 1.93 GiB |
| bge-m3 | `mlx-f16` | 2.88 GiB |
| sat-3l-sm | `mlx-f16` | 1.50 GiB |
| xlm-roberta-base-mapa_coarse-ner | `mlx-f16` | 2.10 GiB |
| bge-m3-zeroshot-v2.0-c | `mlx-f16` | 2.27 GiB |
| Qwen3-Embedding-0.6B | `llamacpp-f16` | 4.84 GiB |

The M3 Max's memory records of the generation part are step 37 of the second companion plan and are not on this page.
