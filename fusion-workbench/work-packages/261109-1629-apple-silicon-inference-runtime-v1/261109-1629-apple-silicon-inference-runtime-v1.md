# Version 1 of an own inference runtime for Apple Silicon, faster than the existing projects

## Directive

Build version 1 of asima as the approved spec `261109-1521-spec-apple-silicon-inference-runtime-v1.md` describes it: a runtime written by this project for Apple Silicon Macs that runs the named encoder and generative models on the GPU, is callable from C and Go, and contains only own code plus Apple's system libraries. The item is reached when, on the reference machine (M2 Max with 64 GB), the runtime is faster than the fastest of ONNX Runtime, Ollama, llama.cpp and MLX for every model of the spec's model set while its results stay close to the uncompressed originals; or when a staged comparison shows no lead for a part and the user has decided what follows.

## The user's words

The brief is the user's. It consists of the goal sketch `inferenz-runtime-apple-silicon.md` (outside the project tree, dated 9 November 2026) and of what the user said in this project's chat on 2026-11-09, quoted verbatim, typos included:

- "das Ziel des Projekts ist hier skizziert: /Users/kai/Library/Mobile Documents/com~apple~CloudDocs/_ksync/Research/asima/inferenz-runtime-apple-silicon.md"
- "Die Festlegung auf Rust kann hinterfrat werden, wenn zB C besser geeignet wäre ist das eine Option."
- "Ein API Für Go wäre übrignes auch Wünschenswert."
- "Die GPU sollte, wenn vorhanden wie bei den M1+ Macs, unbedingt genutzt werden, es geht um Laufzeitoptimierung für embeddings und Transformer Generation"
- "Hardware, alls ab mindestns M2 mit mindestand 32GB.", then "Ok, M1 ist 16GB, eigentlich sollte das auch problemlos möglich sein.", then "Falls das keine anderen Einschränkungen produziert, gern ab M! 8GB"
- On the first round of clarification questions: "1A 2A 3A 4: die genannten und alle, die in diesem Projekt genutzt werden: /projects/productive/F03_digital-leadership/ax-k2-1"
- On the second round: "auf diesem mac hier, M2 Max mit 64GB" and "1A 2C 3B, 4: M2 Max 64GB"
- On the third round: "Alle A"
- On the spec review (approve, change or discard): "1", the option to approve the spec with all its proposals.
- On whether to file this work as an item and assign it to this checkout, and whether to commit: "1 ja, 2 main"
- On the plan review (approve, change or discard), in one message of three lines: "1", the option to approve the plan; "Wir bauen einen  eigenen Leser für die Modelle ohne Safetensors."; "Führe die Aufgaben autonom aus."
- On the approval of plan step 6 (install the harness's Python packages): "1", the option to install, with step 7 asked separately.
- On the approval of plan step 7 (download the models, the pages and the two publisher files, executed in step 10): "1", the option to download everything.
- On the plan's open questions, put to the user with the proposal of the plan or of the report `261109-1831-request-sets-and-comparison-protocol.md` beside each, on 2026-11-09 at 21:00: "alle wie vorgeschalgen". This settles, as proposed: `CLAUDE.md` declares `**Language:** de` and `**Artifact language:** en`; the 14B request set runs every project without a response schema; the request and check texts come from public sources only, nothing is copied from ax-k2-1; the reference of `ministral-3:14b` is the `-BF16` repository; sat-3l-sm uses the tokenizer file of the base model `FacebookAI/xlm-roberta-base`; ONNX Runtime and Ollama take part only for the models ax-k2-1 configures for them, the three inactive embedders included; bge-small-en-v1.5 runs under ONNX Runtime with the configured int8 file; Ollama stays at 0.40.0 for the baseline; every rung of the generative ladders is timed at the baseline. Not settled by it: the memory reading held against the budgets, whose proposal was withdrawn and which waits for the probe of step 20; the implementation language, the macOS floor, the Unicode tables and the closeness of generated text, which were not in the lists put to the user.
- On the question the fourth plan revision added, whether asima's timed configuration for a generative model must lie within the 12 GiB budget (proposal: yes), on 2026-11-09 at about 23:00, after asking why the question arises: "die 16GB sind die eine Größe bei der asima noch laufen soll, es ist aber nicht die größe mit der wir asima betreiben werden. die liegt eher bei 64GB,". Asked to confirm the reading, "1" (yes, record it so). This settles the question against the proposal: the comparison runs in the fastest configuration that passes the closeness test, without regard to the 12 GiB budget, because the operating size is about 64 GB; beside it, every generative model must have one configuration that fits the budget and passes the closeness test, as the proof that asima still runs on a 16 GB machine, with no speed claim attached; the report names both configurations apart. The plan's `## Open Questions` carries this in its next revision; step 56 is the first step that needs it.
- On the approval of plan step 12 (the Go modules and the ONNX Runtime library into `bench/vendor/`), on 2026-11-10: "1", step 12 alone. On step 13 (the Ollama restart): "1", as planned, the machine check's wait accepted. On step 14 (llama.cpp cloned and built in `bench/vendor/`): "1", as planned.
- On the machine check, whose load bar of 1.0 (the report's value) the screening of step 14 never reached while the session ran, on 2026-11-10 at about 17:00, asked what the waiting means: "ja, passiert seit gefühlt einer stunde nichts. macht keinen sinn. claude läuft ja nun mal." Offered three options, "1": the load bar becomes a parameter with the default 3.0, a quarter of the 12 cores, the GPU bar stays at 5 percent, and every machine record carries the bars in force. This settles item 1 of issue `261110-1140-step-12-found-the-machine-check-refuses-under-ordinary-load-and-three-gaps-in-the-plan-and-analysis-text.md`; step 14 carries the change out.

What each answer settles is recorded in the spec's section `## Decisions the user made`.

## Rests on

- Spec: `261109-1521-spec-apple-silicon-inference-runtime-v1.md` (approved by the user on 2026-11-09).
- Analysis: `261109-1311-prior-art-and-rust-sme-status.md`.
