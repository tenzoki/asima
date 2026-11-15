# Which answer to item 8 do the records support, and what does each cost before Phase F is planned?

---
**Domain:** data
**Partners:** orchestrator and consultant
**Rounds:** 2
**Ceiling:** 8
**Outcome:** converged
**Cross-references:** 261114-2043-phase-f-scope-under-asirl.md (the discussion this one follows; converged and closed); 261114-1033-plan-asirl-experiment-multilingual-e5-base-over-mlx-c.md (step 8); 261109-1644-plan-apple-silicon-inference-runtime-v1.md (steps 46 to 58); 261112-0706-baseline-of-the-comparison-projects.md; 261112-1144-is-a-lead-reachable.md; 261114-0922-asirl-three-backend-forecast.md (finding 6, item 8); 261109-1521-spec-apple-silicon-inference-runtime-v1.md (C5, Phase F criteria); 261109-1629-apple-silicon-inference-runtime-v1.md (`## The user's words`)

---

## Question

Item 8 of the spec revision after the discussion `261114-2043-phase-f-scope-under-asirl.md`, which converged on 2026-11-14 and whose recommendation named option 1 (route the generative models as the encoders are routed) with three pieces of work in front of its planning, option 3 (defer Phase F past version 1) as the honest scoping answer, and no case for option 2. The user then ruled the two inputs that discussion had named — a competitor rung that fails the closeness bar does not count as the fastest competitor ("i:Nein"), and spec C5 stands, so asirl quantises the 9B itself and does not load Ollama's file ("ii:1") — and was asked to choose between four answers: 1 route with the three preparatory works, 2 own generative path, 3 defer Phase F, 4 defer with a measurement order. Instead of choosing, the user invoked `/fusion:discuss` a second time. This discussion checks what each answer still requires of own code, what the preparatory measurements cost and whether the harness can take them, and what the records say about the 9B, where the previous discussion left option 2 its only ground.

## What held up

### C2 — Reproducing Ollama's mixed 9B recipe as a sixth rung in the harness is not a callable predicate alone; it needs code beyond the predicate.

- **Advanced by:** orchestrator
- **Entered:** round 1
- **Last moved:** round 1
- **Evidence:** the conclusion holds because of the global scale: `mlx_lm/utils.py:999–1002, 1023–1024, 1067–1070` applies `global_scale` only to modules whose `to_quantized` takes it (the switch layers), `mlx/nn/layers/quantized.py` has no `global_scale`, while the op takes it (`mlx/ops.cpp:5375–5411`) and the loading side exists as `ScaledQuantizedLinear` (`bench/mlx/gen.py:277–285`); the extra code is the per-tensor global scale computed and passed at quantisation time and written beside the arrays. The ground the orchestrator gave was wrong: `quant_predicate` may return a dict of per-layer parameters (`utils.py:1025–1028, 1071–1072`; `mlx_lm/convert.py:69–75` does so for its own mixed recipes), so the per-layer mode mix is a callable predicate; only a string recipe with a non-affine mode is refused (`convert.py:121–123`).

### C3 — The closeness figure of a new generative rung can be measured without the three timed screening runs, at a cost per rung well under an hour.

- **Advanced by:** orchestrator
- **Entered:** round 1
- **Last moved:** round 1
- **Evidence:** the mechanism is not a dedicated path but the absence of a verdict: `bench/harness/configurations.py:505–508` selects every remaining candidate and never reaches the screening when the kind has no verdict, and `bench/harness/closeness.py:147` `KINDS_WITH_VERDICT = ENCODER_KINDS`; all four generative selection records carry `screening: null`. `make closeness` is asima's own cargo test for encoders (`Makefile:196–218`); the generative run is `make configurations PROJECT=<llamacpp|mlx> PART=generation`. Cost measured from the raw-result mtimes under `build/closeness-raw/`: 9B 38 to 54 s per rung, 14B 3 min 45 s to 4 min 30 s per rung (16 prompts, 4 096 scored positions); MLX conversion 4 to 11 s per rung (`conversion.json` `build_seconds`), the llama.cpp quantiser about a minute per 14B rung. Minutes, not hours. Two consequences the consultant adds: the closed register's C13 cost sentence is wrong (C8), and once step 54's verdict lands the screening turns on, so new rungs are cheapest measured before it, or the verdict step adds a closeness-only switch.

### C4 — On the 14B the measured shares bracket the bar with room for an intermediate rung; no measured point lies between the 4-bit and the 8-bit rungs.

- **Advanced by:** orchestrator
- **Entered:** round 1
- **Last moved:** round 1
- **Evidence:** `bench/results/closeness/ministral-3-14b/*.json` `figures.most_likely_equal_share`: bar 0.943603515625; llamacpp q8_0 0.992919921875 (+0.0493), mlx q8_g64 0.989013671875 (+0.0454), llamacpp bf16 0.99755859375, mlx bf16 0.9921875; llamacpp q4_k_m 0.943359375 (−0.000244, one position in 4 096), mlx q4_g64 0.91748046875 (−0.0261). Correction: Q4_K_M is about 4.9 bits per weight, not 4.5 (14B file 8 239 071 744 bytes against 27 020 870 144 for bf16), so the unmeasured band is 4.9 to 8.5 bpw. The bar is itself a Q4_K_M file's figure: Ollama's 14B blob is Q4_K_M (`bench/README.md:92`; `settings.model_file_type: "Q4_K - Medium"`), and the same type quantised from the published bf16 lands one position under it.

### C5 — On the 9B the own-kernel bounds of step 24 do not rule out an own decode path, so option 2's remaining ground is the 9B, and there the figure to reach is set by the quantisation scheme, not by the kernel.

- **Advanced by:** orchestrator
- **Entered:** round 1
- **Last moved:** round 1
- **Evidence:** `bench/results/kernel-bounds/generation.json` `models[0].sizes[*].against_baseline.set_bound_over_baseline_median` 1.0419 (bf16), 0.9534 (q8), 1.0333 (q4), each against the fastest baseline at that rung, never against Ollama; `set_bound.seconds` 347.861 / 212.066 / 145.943; the 14B's 1.3736 / 1.363 / 1.7816. `261112-1144-is-a-lead-reachable.md` `### 2` "Per model": 9B not ruled out, 14B ruled out at every weight size. A lead over Ollama's 169.718 s (spread 13.499) needs under 156.219 s: the q4 bound 145.943 s is inside by 10.3 s, the q8 bound is not, and the best passing competitor rung is MLX q8_g64 at 222.425 s; so the 9B's own-path lead hinges on a 4-bit scheme of the published weights passing 0.94873. The report's text still cites the retired cached Ollama figure 156.016 s; the figure of record is 169.718 s.

### C7 — Option 4 (defer item 8 with a measurement order) does not block the spec revision or the seventh plan revision for the encoder part.

- **Advanced by:** orchestrator
- **Entered:** round 1
- **Last moved:** round 1
- **Evidence:** experiment plan step 8's verification admits "a recorded answer or a recorded deferral by the user in the revised spec", with the parent plan's `## Open Questions` of the seventh revision marking each; the parent plan keeps 46–58 suspended "until it is ruled" (`261109-1644-plan-…md:1030, 1479`) and its sixth revision plans no part of the layer (`:10`); the twelve items stand as separate open questions (`:1479–1490`), none of 1–7 and 9–12 depending on 8. Citation corrected: the sentence "ein defer wird beim Schreiben zu einem Record unter $OUT_DECISION" is in the requirements-designer's round-1 report in the chat, not in the work item; the mechanism it describes is the agent definition's (`/Users/kai/.fusion/agents/requirements-designer.md:107`).

### C8 — The generative `make configurations` run is closeness-only today, so the cost of measuring a new rung is minutes, not hours; the closed register's C13 cost sentence is wrong on this point.

- **Advanced by:** consultant
- **Entered:** round 1
- **Last moved:** round 1
- **Evidence:** `bench/harness/configurations.py:505–508`, `bench/harness/closeness.py:147`; the four generative selection records with `screening: null` on every candidate; raw-result mtimes under `build/closeness-raw/` (38 s to 4 min 30 s per rung); `conversion.json` `build_seconds` 4 to 11 s. The closed discussion `261114-2043` C13 said one warm-up and three timed runs per candidate, a session of hours; the code and the records say no screening runs at all. What C13 got right stands: harness-only, rung tables in four places, sixteen test sites. Consequence: the preparatory measurements of option 1 and the measurement order of option 4 cost one `make configurations PROJECT=<p> PART=generation` run of minutes per backend once the rungs are in the tables, provided they run before step 54's verdict turns the screening on.

### C9 — On the 14B the first intermediate rung to measure is Q5_K_M (about 5.3 bpw), because the harness's own Q4_K_M misses the bar by one position in 4 096 and the bar is Ollama's own Q4_K_M file.

- **Advanced by:** consultant
- **Entered:** round 1
- **Last moved:** round 1
- **Evidence:** C4's figures; `bench/README.md:92`; `20261110T180948Z-ollama-default.json` `settings.model_file_type`; `bench/vendor/llama.cpp/tools/quantize/quantize.cpp:67` (Q5_K_M "+0.0569 ppl" against Q4_K_M's "+0.1754" at `:64`). File size at Q5_K_M for the 14B about 9.6 GB by the Llama-3-8B ratio on the measured 8.24 GB, inside the 12 GiB budget with the 1.75 GiB cache. The figures are checked; that one rung is likely to suffice is the consultant's inference. Cost per C8: one quantiser run from the existing bf16 GGUF plus about four minutes of closeness.

### C10 — Options 1 and 2 share the same first measurement on the 9B: whether an own 4-bit quantisation of the published weights passes 0.94873; they differ in whose kernels run it, not in the gate.

- **Advanced by:** consultant
- **Entered:** round 1
- **Last moved:** round 1
- **Evidence:** C5 (the own q4 set bound 145.943 s inside a lead over Ollama by 10.3 s, the q8 bound not); the closed register's C10 and C12 (under option 1 the 9B meets 1:1 only through an own nvfp4 quantisation over mlx-c that reaches the bar). Under ii:1 both options need an own 4-bit scheme that passes: under option 1 the scheme is nvfp4 in MLX's layout and the kernels MLX's, under option 2 scheme and kernels are own (step 54). The harness measurement of C8 answers the gate for option 1 directly (MLX's `quantize` is what asirl's own quantiser reproduces, or its closeness is measured again through asirl's adapter under item 5:1); for option 2 it answers it only as a forecast of a scheme asima has not implemented. The figures are checked; the shared gate is the consultant's inference.

### C11 — A `CANDIDATE=`-restricted generative `make configurations` run writes a selection record naming only the restricted candidate, which `make baseline` and `make compare` then read as the newest, so the next timed session narrows to that rung unless the full ladder is run again or the restricted record is kept out of the selection store.

- **Advanced by:** orchestrator
- **Entered:** round 2
- **Last moved:** round 2
- **Evidence:** `Makefile:353` passes `--candidate`; `bench/harness/configurations.py:761, 813, 277–278` filter the ladder before measuring, `:509–512` select every remaining entry for a kind without a verdict, `:596–622` write `candidates` and `selected` as the measured entries with no field saying the run was restricted (`:61–77`); `bench/harness/tests/test_configurations.py:270–276` asserts exactly that. Newest rule: `configurations.py:79`, `protocol.py:672–686` `read_selected`, `baseline_check.py:172–173`, `Makefile:366–367`. Narrowing: `protocol.py:710–716, 735–740` run one position per selected name; `compare.py:122` with `protocol.py:842–844, 144`. Silent: `configurations.py --check` (`:628–700`) validates layout only, `baseline_check.py:69–72` is built to fail the opposite case. Remedies: a full-ladder run afterwards (minutes per backend, C3/C8); or the module's `--selection <dir>` (`configurations.py:768`), for which the Makefile has no variable. Consultant's addition: for a rung meant to enter the ladder, `CANDIDATE=` is the wrong tool — add it to the adapter's table and run the full ladder once, under half an hour for both backends over both models.

### C12 — `make compare` reads the same newest selection record as `make baseline`, so C11's narrowing reaches every timed session of the harness, and no `make`-level option keeps a restricted run's selection record out of `bench/results/selection/`.

- **Advanced by:** consultant
- **Entered:** round 2
- **Last moved:** round 2
- **Evidence:** `compare.py:122` with `protocol.py:842–844, 144`; `configurations.py:768` (`--selection`); `grep -n "SELECTION\|--selection" Makefile` empty.

## What fell

### C1 — Under option 1, steps 46 to 48 and 53 remain own code for a model routed to MLX because mlx-c provides no tokenizer, template engine or sampling loop; for a model routed to llama.cpp the library provides all three.

- **Advanced by:** orchestrator
- **Entered:** round 1
- **Last moved:** round 1
- **Evidence:** the MLX half holds (`bench/vendor/mlx-c/mlx/c/*.h` export no tokenizer, template engine or loop; `bench/mlx/gen.py:441, 465`), except that mlx-c exports the sampling primitive `mlx_random_categorical` (`mlx/c/random.h:45–65`) — the loop is missing, not the primitive. The llama.cpp half falls on two of three parts: the tokenizer exists (`llama.h:1279`); the generation loop is the caller's (`llama.h:1007` `llama_decode`, `:1441–1451` the sampler chain, `:1347–1370` the usage comment showing the loop as the caller's; `bench/README.md:94` the harness runner drives it); the template only partly — `llama_chat_apply_template` (`llama.h:1322–1336`) uses no jinja parser and takes no template variables, while the 9B request set passes `template_vars: {enable_thinking: false}` on all eight requests, which the published template renders as `<think>\n\n</think>\n\n` (`models/qwen3.5-9b/chat_template.jinja:149–150`) and llama.cpp's built-in `chatml` branch (`src/llama-chat.cpp:99, 251–256`) does not; the jinja engine that does is `common/chat.cpp` in `libllama-common.a`, a second static library (`bench/llamacpp/CMakeLists.txt:7, 34–35`). What survives, stronger than claimed: under option 1 step 53 is own code for every routed generative model, llama.cpp included; steps 46–48 are spared on the llama.cpp-routed model only if item 2:1's statically linked list admits llama.cpp's `common` library beside `libllama` — an input the spec revision has to name.
- **Conceded:** orchestrator, round 1 — `llama.h:1347–1370` and `:1322–1336`: the loop and the jinja template are not in `libllama`.

### C6 — Under option 3 with 3b:2, the spec has to say explicitly that asirl generates no text in version 1, or the llama.cpp path's library API makes text generation available through the routed path with no own generation code at all.

- **Advanced by:** orchestrator
- **Entered:** round 1
- **Last moved:** round 1
- **Evidence:** the requirement to speak holds: the spec's C3 criteria (`261109-1521-spec-…md:164–168`, "generates text through the C interface and through the Go interface, complete and as a stream") and C6's interface criterion (`:207`) require text generation today, and 3b:2 admits every GGUF a caller brings without saying what asirl does with a generative one, so a revision deferring Phase F and leaving C3 and `:207` as written points them at the routed llama.cpp path. The clause "with no own generation code at all" falls: `llama.h` leaves the loop to the caller (`:1347–1370`); stop sequences, streaming, the token count and the C/Go generation interface of step 53 are own code whichever library decodes (`bench/README.md:94`; `bench/llamacpp/runner.cpp`).
- **Conceded:** orchestrator, round 1 — `llama.h:1347–1370`; what survives is that the revision has to state whether version 1 generates text.

## What could not be decided

## Recommendation

Written at `--close`, after convergence in round 2. **This recommendation binds nothing**: item 8 is the user's to rule in the spec revision.

The records support the shape the previous discussion recommended, option 1, and they lower its price. The three preparatory measurements are cheap: a generative `make configurations` run is closeness-only today and costs minutes per rung (C3, C8), so the 9B's own nvfp4 quantisation (uniform, and Ollama's mixed recipe as a sixth rung, which is a callable predicate plus a per-tensor global scale, C2) and the 14B's first intermediate rung (Q5_K_M, one position above a bar that is itself a Q4_K_M figure, C4, C9) can be measured in under an hour of machine time, before the verdict of step 54's bar half lands and turns the screening on. They are measured by adding the rungs to the adapters' tables and running the full ladder, never with `CANDIDATE=`, whose selection record would narrow the next baseline or compare session silently (C11, C12). What option 1 still owes in own code is step 53 for every routed generative model — the loop, stop sequences, streaming and the C/Go generation interface — and steps 46 to 48 for the MLX-routed model, with the llama.cpp-routed model spared them only if the spec's statically linked list admits `libllama-common` for its jinja engine (C1), an input the revision has to name. Option 2's remaining ground is the 9B alone (C5), and there it shares option 1's first gate — an own 4-bit scheme of the published weights passing 0.94873 (C10) — so the measurement that would justify option 2 is the one option 1 runs anyway, and running it first costs nothing option 2 would not also spend. Option 3 is a valid scoping answer but not a silent one: the spec's C3 and C6 criteria require text generation today, and under 3b:2 the revision has to say whether version 1 generates text at all (C6). Option 4 blocks neither the spec revision nor the seventh plan revision for the encoder part (C7); given the measured cost, the gap between answering 1 now and answering 4 is an hour of measurement, so the user may equally rule 1 with the measurements as the first steps of Phase F's planning input, or 4 and rule after them. Nothing here decides between those two, nor rules out 3; that is the user's.
