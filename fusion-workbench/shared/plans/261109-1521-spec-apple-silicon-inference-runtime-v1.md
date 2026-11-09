# Spec: Version 1 of an inference runtime for Apple Silicon (asima)

**Date:** 2026-11-09
**Source:** The user's goal sketch `inferenz-runtime-apple-silicon.md` (German, dated 9 November 2026, outside the project tree), the analysis `261109-1311-prior-art-and-rust-sme-status.md`, three statements the user made after reading that analysis, and the user's answers in three clarification rounds on 2026-11-09. The user's words are quoted verbatim in `## Decisions the user made`, typos included.

## Directive

Version 1 is a runtime written by this project for Apple Silicon Macs that runs a named set of encoder models and generative models on the GPU, takes text in and returns embeddings, labels or generated text, and is callable from C and from Go. It succeeds on one measure only: on the reference machine it is faster than the fastest of the existing projects it is compared with, for every model in the set, while its results stay close to those of the uncompressed original models. The comparison is taken in stages, and a part that shows no lead halts the work and returns the decision to the user.

## Position this spec works from

The sketch is the starting point, and the user changed it after the analysis. The table records every sketch decision that no longer holds and the ones that stand, so that none is carried over silently.

| Sketch | Position in this spec | Basis |
|---|---|---|
| Language: Rust | Open. The implementation-planner proposes the language or languages. | "Die Festlegung auf Rust kann hinterfrat werden, wenn zB C besser geeignet wäre ist das eine Option." |
| Interfaces: C ABI, Swift, PyO3 | C and Go in version 1. Swift and Python are deferred. | "Ein API Für Go wäre übrignes auch Wünschenswert." and round 3, Frage 3 = A |
| "Metal: vorerst weglassen", version 1 CPU-only | Overturned. The GPU is used for every model. | "Die GPU sollte, wenn vorhanden wie bei den M1+ Macs, unbedingt genutzt werden, es geht um Laufzeitoptimierung für embeddings und Transformer Generation" |
| Kernel plan: own NEON routines for decode, Accelerate for large products | Superseded. The compute routines for the GPU are the project's own; how work is divided between GPU and CPU is the planner's. | Round 1, Frage 2 = A |
| "Embedding-Durchsatz ist Hauptziel" | Embeddings and generation are of equal rank, each with its own speed target and measurement. | Round 1, Frage 3 = A |
| "kleine generative Modelle" | The generative models are the two that ax-k2-1 runs locally, a 9B and a 14B model. | Round 1, Frage 4 and round 2, Frage 3 = B |
| Hugging Face `tokenizers` "direkt einbinden oder schlanke Teilmenge nachbauen"; chat templates via `minijinja` | Both excluded. Tokenizers, file readers and chat-template handling are written by this project. | Round 3, Frage 4 = A |
| Group-wise INT4/INT8 weights | Compressed weights are allowed only as far as results still match the uncompressed original closely. | Round 3, Frage 2 = A |
| Open point: compare with MLX, llama.cpp and candle before starting | Done by the analysis. The user chose an own runtime judged on speed alone. | Round 1, Frage 1 = A and Frage 2 = A |
| Fixed architectures, no generic graph interpreter | Stands. | Sketch, not changed |
| No ONNX format, no x86, CUDA or Windows, no training | Stands. | Sketch, not changed |
| SME left out; Neural Engine left out | Stands. The reference machine cannot execute SME code, so nothing SME-related can be measured in this project as it stands. | Sketch; analysis B.4 and source 47 |

## Decisions the user made

The questions and options were put in German. The chosen option is rendered in English here; the user's reply is verbatim.

| Topic | User's words | What it settles |
|---|---|---|
| What the project is for | "1A" (of "1A 2A 3A 4: …") | Speed only. Version 1 succeeds when it is measurably faster on the target hardware than the fastest existing project. Size, licence and embeddability do not count as justification. Accepted consequence: without a lead there is no own project. |
| Form of version 1 | "2A" | Own runtime with own GPU compute routines. Model loading, tokenizers, the embedding and generation procedures and the GPU routines are written by this project. The offered route "measure first, then choose the form" was not taken. |
| Share of generation | "3A" | Embeddings and generation of equal rank in version 1. |
| Models | "4: die genannten und alle, die in diesem Projekt genutzt werden: /projects/productive/F03_digital-leadership/ax-k2-1" | The models named in the question (all-MiniLM-L6-v2, bge-m3, Qwen3-Embedding-0.6B) and the models ax-k2-1 uses, narrowed in round 2. |
| When the comparison is taken | "1A" (of "1A 2C 3B, 4: M2 Max 64GB") | Staged, with a stopping point. The existing projects are measured first. Each part is compared as soon as it is finished. A part without a lead halts the work, and the decision to continue, rebuild as a thin layer over an existing project, or end returns to the user. |
| Compared with what | "2C" | ONNX Runtime and Ollama as ax-k2-1 uses them today, and llama.cpp and MLX on the GPU. Per model the fastest counts. Accepted consequence: a model a comparison project cannot run has no competitor there. |
| Which ax-k2-1 models | "3B" | The embedders, the two local generative models, and the encoders that return no embeddings. qwen3.6:35b and image input are deferred past version 1. |
| Reference machine | "auf diesem mac hier, M2 Max mit 64GB" and "4: M2 Max 64GB" | Speed is measured on this one machine. No other machine was named for development or measurement. |
| Hardware floor | "Hardware, alls ab mindestns M2 mit mindestand 32GB.", then "Ok, M1 ist 16GB, eigentlich sollte das auch problemlos möglich sein.", then "Falls das keine anderen Einschränkungen produziert, gern ab M! 8GB" | The first statement is superseded by the second. Unconditional floor: M1 with 16 GB. Conditional wish, not a requirement: M1 with 8 GB, only where supporting it restricts nothing else. |
| What counts as faster | "Alle A" (Frage 1) | Any lead larger than the variation between measurement runs. There is no minimum margin. |
| What counts as correct | "Alle A" (Frage 2) | Results must match those of the uncompressed original model closely. Compression is allowed as far as that still holds. Agreement with today's results in ax-k2-1 is not required; embeddings stored there would presumably have to be recomputed. |
| Interfaces | "Alle A" (Frage 3) | C and Go. Swift and Python are deferred. |
| Third-party code | "Alle A" (Frage 4) | Own code and Apple's system libraries (Metal, Accelerate) only. Tokenizers, file readers and chat templates are written by this project too. |

**Relayed to the user and not objected to.** The following were announced as going into the spec unless the user objects. The replies answered the questions and raised no objection. They are recorded as unobjected, not as confirmed.

- Version 1 is for Macs only. iPhone and iPad are deferred.
- The comparison is per model, and the lead must be reached for every model of a part. Where one model lacks it, the stopping point applies.
- The quantity that decides is the total time for a fixed set of requests shaped like the workload of ax-k2-1: texts in batches for the encoders, complete requests with input and generated answer for the generative models. Time to the first token and time for a single text are measured and reported and do not decide.
- On a Mac with 8 GB only the models that fit are expected to run, without a speed target. If that already counts as a restriction, 8 GB drops out of version 1.

## Shape of version 1

```mermaid
flowchart LR
  subgraph Callers["Callers"]
    GoApp["Go program, for example ax-k2-1"]
    CApp["C program"]
  end
  subgraph Asima["asima version 1, own code only"]
    direction TB
    Bind["Interfaces: C and Go"]
    Tok["Tokenizers and chat templates"]
    Load["Model loading from original weights"]
    Enc["Encoder results: embeddings, token labels, sequence labels"]
    Gen["Text generation"]
    Comp["Compute routines"]
  end
  subgraph Apple["Apple system libraries"]
    Metal["Metal, GPU"]
    Acc["Accelerate, CPU"]
  end
  subgraph Check["Measurement and checking, outside the shipped runtime"]
    Harness["Speed comparison on the M2 Max with 64 GB"]
    Others["ONNX Runtime, Ollama, llama.cpp, MLX"]
    Ref["Uncompressed original models"]
  end
  GoApp -->|calls| Bind
  CApp -->|calls| Bind
  Bind -->|passes text to| Tok
  Bind -->|loads models through| Load
  Tok -->|token ids| Enc
  Tok -->|token ids| Gen
  Load -->|weights| Comp
  Enc -->|runs on| Comp
  Gen -->|runs on| Comp
  Comp -->|GPU work| Metal
  Comp -->|CPU work where used| Acc
  Harness -->|times| Bind
  Harness -->|times| Others
  Harness -->|compares results with| Ref
```

The diagram shows what version 1 consists of from the caller's side and what it is checked against. It is not a module design; the internal structure is the planner's.

## Model set of version 1

The speed and correctness criteria below apply to each model in this list. The ax-k2-1 entries were read from that project's configuration on 2026-11-09 (`codebase/config/task-model-mapping.yaml`, `codebase/config/llm-class-examples/`, `codebase/go/models/`).

| Group | Models | Result returned |
|---|---|---|
| Embedders, encoder-based | snowflake-arctic-embed-m-v2.0 (the embedder active in ax-k2-1), all-MiniLM-L6-v2, bge-small-en-v1.5, multilingual-e5-base, bge-m3 | One vector per text |
| Embedder, decoder-based | Qwen3-Embedding-0.6B | One vector per text |
| Non-embedding encoders | sat-3l-sm (sentence boundaries), xlm-roberta-base-mapa_coarse-ner (named entities), bge-m3-zeroshot-v2.0-c (zero-shot classification) | Labels per token for the first two, a label per text pair for the last |
| Generative models | qwen3.5:9b, ministral-3:14b (the names are Ollama tags as ax-k2-1 uses them) | Generated text |

The work is divided into the encoder part (the embedders and the non-embedding encoders) and the generation part (the generative models). The user's round-2 answer spoke of the parts as embeddings and generation; placing the non-embedding encoders in the encoder part is our reading and is listed for confirmation.

## Measurement protocol

Every speed criterion in this spec is evaluated by this protocol. Items marked *proposal* are ours, taken from ordinary measurement practice where the user's answers left the operational detail open; they are listed again under `## User Decisions Pending`.

1. **Machine.** The Apple M2 Max with 64 GB on which this project is developed, on mains power, with no other heavy load.
2. **Request sets.** One fixed set of requests per model, shaped like the workload of ax-k2-1: batches of texts for the encoders, complete requests with prompt and generated answer for the generative models. Each set is written down before the first measurement and is not changed afterwards; a changed set invalidates every earlier figure for that model.
3. **Same work for every project.** Each project receives text and returns the result, so tokenization is inside the measured time. For generation every project produces the same number of tokens per request (*proposal*).
4. **Comparison projects.** ONNX Runtime and Ollama are run as ax-k2-1 runs them today, with the model files ax-k2-1 uses. llama.cpp and MLX are run on the GPU in the fastest configuration whose results pass the same closeness test as asima's (*proposal*). Versions, settings and model files of every project are recorded with the figures.
5. **What is timed.** With the model loaded and one untimed warm-up run done, the wall-clock time from the first request of the set to the last result. asima is timed through its Go interface (*proposal*). Model loading time, time to the first token and time for a single text are measured and reported and do not decide.
6. **Runs.** Ten timed runs per model and project, taken in one session with the projects alternating (*proposal*).
7. **Lead beyond variation.** For one model, asima is faster than a comparison project when its median total time is lower and the gap between the two medians is larger than the larger of the two spreads, a spread being the slowest minus the fastest of the ten timed runs (*proposal*).
8. **Fastest competitor.** For each model the comparison project with the lowest median counts. A comparison project that cannot run a model does not take part for that model.

## Capabilities

### C1: Baseline of the existing projects

**Description:** Before any part of asima is compared, the comparison projects (ONNX Runtime, Ollama, llama.cpp, MLX) are measured on the reference machine with the fixed request sets. The baseline establishes the request sets, the measuring procedure and the first figures. It is reported to the user and carries no decision by itself, because the user chose to build the own runtime without making the form depend on a first measurement.

**Acceptance criteria:**
- [ ] For every model in the model set a fixed request set exists in the repository, with a written statement of how it reflects the workload of ax-k2-1.
- [ ] For every model and every comparison project that can run it, the ten timed runs, their median and their spread are recorded, with version, settings and model file.
- [ ] For every pair of model and comparison project where the project cannot run the model, the record says so and gives the reason.
- [ ] For every comparison configuration, the closeness of its results to the uncompressed original is measured by the tests of C7 and recorded.
- [ ] A person who was not involved can repeat the baseline from the written instructions with one command per project and obtains medians within the recorded spread.

**Decisions made:**
- Comparison projects: ONNX Runtime, Ollama, llama.cpp and MLX; the fastest per model counts (user, round 2, "2C").
- Order: the baseline comes first (user, round 2, "1A").

### C2: Encoder results from text

**Description:** A caller hands over texts and the name of a loaded encoder model and receives the result that model produces. For the embedders that result is one vector per text, with the pooling the model prescribes, optional query and passage prefixes, length normalisation, and optional shortening to a smaller dimension where the model supports it. For the non-embedding encoders the result is the labels and their scores per token or per text pair. Texts are processed in batches on the GPU.

**Acceptance criteria:**
- [ ] Each model of the encoder part loads from its original published files and returns results for a batch of texts through the C interface and through the Go interface.
- [ ] Results pass the closeness test of C7 for every model of the encoder part.
- [ ] For every model of the encoder part, asima shows a lead beyond variation over the fastest comparison project under the measurement protocol.
- [ ] A text longer than the model's limit is shortened to the limit and the result says that it was shortened; the caller can instead ask for an error.
- [ ] During the timed runs the Mac's GPU load reading shows the asima process using the GPU; any step kept on the CPU is listed with the measurement that justifies it.

**Decisions made:**
- Non-embedding encoders are in version 1 (user, round 2, "3B").
- Shortening over-long texts by default, error on request: default, to be confirmed at review.
- Optional shortening of the vector: carried over from the sketch ("ggf. Matryoshka-Kürzung").

### C3: Text generation

**Description:** A caller hands over a prompt or a chat conversation and the name of a loaded generative model and receives generated text, either complete or token by token as it is produced. The caller controls the choice of the next token (temperature, top-k, top-p, repetition penalty), the stop sequences and the maximum length. Chat conversations are turned into the model's prompt format by the template published with the model. Image input is not part of version 1.

**Acceptance criteria:**
- [ ] Each generative model loads from its original published files and generates text through the C interface and through the Go interface, complete and as a stream.
- [ ] Temperature, top-k, top-p, repetition penalty, stop sequences and maximum length each change the output as documented; at temperature 0 the same request returns the same text on every run.
- [ ] For a set of chat conversations, the prompt asima builds from the model's published template is identical, character for character, to the one the model's reference implementation builds.
- [ ] Results pass the closeness test of C7 for each generative model.
- [ ] For each generative model, asima shows a lead beyond variation over the fastest comparison project under the measurement protocol.
- [ ] During the timed runs the Mac's GPU load reading shows the asima process using the GPU; any step kept on the CPU is listed with the measurement that justifies it.

**Decisions made:**
- Generation is of equal rank with embeddings in version 1 (user, round 1, "3A").
- The generative models are qwen3.5:9b and ministral-3:14b; qwen3.6:35b and image input are deferred (user, round 2, "3B").
- Controls for generation: carried over from the sketch (sampling, stop sequences, streaming, chat templates).

### C4: Tokenizers written by this project

**Description:** asima turns text into token ids and back with its own code, reading the tokenizer files published with each model. The model set needs every tokenizer family named in the sketch: WordPiece for the BERT-style models, the SentencePiece Unigram family for the models built on XLM-RoBERTa, and byte-level BPE for the generative models and the decoder-based embedder. The scope is large, because the text normalisation and pre-splitting rules of each family have to be reproduced exactly and for many scripts; ax-k2-1 declares a list of scripts for its active embedder that runs from Arabic, Bengali, Cyrillic and Devanagari through Han, Hangul and Hebrew to Tamil, Telugu and Thai (`embedder.scripts` in its `task-model-mapping.yaml`, read 2026-11-09).

**Acceptance criteria:**
- [ ] For every model in the model set, asima's token ids are identical to those of the model's reference tokenizer for every text of a check set that covers the scripts ax-k2-1 declares, mixed-script text, emoji, control characters and empty input.
- [ ] For the generative models, decoding the token ids returns the same text as the reference tokenizer for every text of the check set.
- [ ] The shipped runtime contains no tokenizer code from outside this project.

**Decisions made:**
- No ready-made tokenizer components (user, round 3, "Alle A", Frage 4).

### C5: Loading models from their original files

**Description:** A caller names a directory with a model's published files and asima loads it with its own readers. The correctness reference is the uncompressed original, so the starting point is the original weights; where asima compresses weights it does so itself from those originals. Loading a model that does not fit the machine's memory is refused with a clear message.

**Acceptance criteria:**
- [ ] Every model in the model set loads from the files its publisher provides, without a conversion step through another project's tools.
- [ ] A missing, damaged or unsupported file produces an error that names the file and the reason; the calling program keeps running.
- [ ] A model whose memory need exceeds what the machine can provide is refused before computation starts, with a message stating the need and the available amount.
- [ ] The shipped runtime contains no file-reading code from outside this project.

**Decisions made:**
- File readers are written by this project (user, round 3, "Alle A", Frage 4).
- Weight format: safetensors, as the sketch names first. GGUF and ONNX files are not required in version 1: default, to be confirmed at review.

### C6: Interfaces for C and Go

**Description:** The whole of C2, C3 and C5 is reachable from a C program and from a Go program. ax-k2-1 calls its models from Go, which is why Go is in version 1.

**Acceptance criteria:**
- [ ] A C program and a Go program, each written only against the published interface description, load a model, compute encoder results, generate text as a stream and release the model.
- [ ] Every error reaches the caller as a value the caller can inspect; no error ends the calling process.
- [ ] Calls on one loaded model from several threads or goroutines at once return correct results.
- [ ] The Go interface builds with the standard Go toolchain on a Mac without downloading third-party Go modules.

**Decisions made:**
- C and Go in version 1, Swift and Python deferred (user, round 3, "Alle A", Frage 3).
- Safe use from several goroutines: default, to be confirmed at review.

### C7: Results close to the uncompressed original

**Description:** For every model, asima's results are compared with those of the uncompressed original model, run in its publisher's reference implementation at full precision on a fixed check set. Compression of weights is permitted exactly as far as these tests still pass. The user's answer says "closely" without a number; the thresholds below are our proposals.

**Acceptance criteria:**
- [ ] Embeddings: for every text of the check set the cosine similarity between asima's vector and the reference vector is at least 0.999 (*proposal*).
- [ ] Token labels (sat-3l-sm, xlm-roberta-base-mapa_coarse-ner): the label is identical to the reference label for at least 99.9 percent of the tokens of the check set (*proposal*).
- [ ] Sequence labels (bge-m3-zeroshot-v2.0-c): the label is identical for at least 99.5 percent of the inputs, and the mean absolute difference of the class probabilities is at most 0.01 (*proposal*).
- [ ] Generated text: see `## User Decisions Pending`, item 3. No threshold is set here, because the choice decides whether the 14B model can run on a 16 GB Mac at all.
- [ ] The check sets, the reference results and the comparison figures are recorded so that a person who was not involved can repeat each test.

**Decisions made:**
- Reference is the uncompressed original, not today's results in ax-k2-1 (user, round 3, "Alle A", Frage 2).

### C8: Hardware coverage

**Description:** Version 1 targets Apple Silicon Macs from the M1 with 16 GB upward and uses the GPU on all of them. Speed targets hold on the reference machine only. The project has no M1, no 16 GB Mac and no 8 GB Mac, so running on those machines is designed for and checked by a memory budget on the reference machine, not tested on real hardware. That limit is a known property of version 1.

**Acceptance criteria:**
- [ ] For every model, the peak memory use of a process running it is measured on the reference machine and recorded.
- [ ] 16 GB tier: every model in the model set runs with a peak memory use of at most 12 GB, in a configuration that passes C7 (*proposal for the budget*).
- [ ] 8 GB tier, conditional: every model whose peak memory use is at most 5 GB is listed as expected to run on 8 GB; the others are listed as not supported there (*proposal for the budget*).
- [ ] The runtime uses no processor or GPU feature that the M1 lacks, unless a fallback exists; the features used are listed.
- [ ] The delivered documentation states that 16 GB and 8 GB operation and M1 operation were not tested on real hardware.

**Decisions made:**
- Floor M1 with 16 GB, 8 GB as a conditional wish, reference machine M2 Max with 64 GB (user; words in `## Decisions the user made`).
- Macs only: relayed and unobjected.

## Stops when

- **No lead for a part.** If the comparison of a finished part shows, for any model of that part, no lead beyond variation over the fastest comparison project, the work halts. The figures go to the user, who decides between continuing, rebuilding as a thin layer over an existing project, and ending (user, round 2, "1A").
- **No competitor for a model.** If the baseline shows that no comparison project can run a model, the speed criterion for that model cannot be evaluated. The work on that model stops and the user decides whether it stays in version 1 (*proposal*).
- **8 GB costs something.** If supporting 8 GB Macs would remove a model from the model set, make compressed weights mandatory on larger machines, or lower the speed on the reference machine, 8 GB support is dropped from version 1 without a further question (the condition is the user's; the list of costs is our *proposal*).
- **Closeness and the 16 GB floor conflict.** If, for a generative model, no compression both passes the closeness test and stays inside the 16 GB budget, the work on that model stops and the user decides between a looser closeness test and a higher memory floor for that model.
- **No usable original.** If a model's uncompressed original is not published in a form asima's own readers are specified to load, the work on that model stops and the user decides (*proposal*).

## Constraints

- The shipped runtime and its C and Go interfaces contain only code written in this project and calls into Apple's system libraries. We read the user's answer as follows, and each point is listed for confirmation: code in any language written in this project, including C, assembly and GPU shader code beside the main language, is own code; the compiler, the build tools and the standard library of the chosen language are tools, not third-party code; "Apple's system libraries" means what ships with macOS, of which the user named Metal and Accelerate; packages from other parties (crates, Go modules, C libraries) are excluded.
- The restriction covers what ships. The measurement harness and the correctness checks stand outside the runtime and have to use third-party software, namely the comparison projects and the publishers' reference implementations (our reading).
- The GPU is used for every model on every target machine.
- Model architectures are implemented as fixed code paths configured per model; there is no generic graph interpreter and no ONNX support (sketch).
- No SME-specific code paths and no use of the Neural Engine in version 1 (sketch, confirmed by the analysis).
- The reference machine is the only machine for development and measurement. No claim about speed on any other machine may be made from version 1's figures.
- The request sets are frozen before the first measurement.
- ax-k2-1 is read as the source of the model list and the workload shape. Nothing in ax-k2-1 is changed by this work, and its `.secrets` files, `Axibra/route-access.json` and `Axibra/sessions/` are not read.

## Out of Scope

- Swift and Python interfaces (deferred by the user).
- iPhone and iPad (deferred; relayed and unobjected).
- qwen3.6:35b, Qwen3.5-397B-A17B, image input, and the cloud models ax-k2-1 uses.
- Agreement with the results ax-k2-1 produces today, and recomputing the embeddings stored there.
- Switching ax-k2-1 over to asima. Version 1 delivers the runtime and its figures; integration is separate work.
- A network endpoint, including an OpenAI-compatible one. ax-k2-1 reaches its generative models through such an endpoint today; the user chose C and Go as the interfaces. Not raised in clarification; say so at review if it is needed.
- Output constrained to a format such as JSON. Not raised in clarification; say so at review if ax-k2-1 depends on it.
- A CPU-only mode, x86, Windows, CUDA, training, and model types outside the model set.
- A thin layer over an existing project. It exists in this spec only as one of the choices the user has when a part shows no lead.
- Minimum speed-up, binary size, licence and embeddability as success measures (excluded by the user's answer "1A" in round 1).

## Open for Planner

- Implementation language or languages. The user left it open: "Die Festlegung auf Rust kann hinterfrat werden, wenn zB C besser geeignet wäre ist das eine Option." Two findings bear on the choice: the analysis recorded that some NEON intrinsics are unstable in Rust and that C or assembly is the fallback route (B.1), and the exclusion of third-party packages removes the crates the sketch counted on for Metal access, tokenizers and chat templates.
- Design of the GPU compute routines, and which steps run on the GPU and which on the CPU. The analysis found no GPU advantage at batch size 1 in the one benchmark available (A.6).
- Whether and how weights are compressed per model, within C7 and the memory budgets of C8.
- Which architecture variants each model in the model set needs, and which tokenizer family each uses; both are to be read from the published model files. The family assignment in C4 is by model lineage and was not checked file by file.
- Which published original models correspond to the Ollama tags qwen3.5:9b and ministral-3:14b.
- How much of the template language the chat templates of the two generative models use, and therefore how much of it asima has to interpret.
- How text normalisation and pattern matching for the tokenizers are done without third-party code.
- How the Go interface is built on the C interface.
- How each comparison project is invoked for the measurement, and the tooling of the harness.
- The order in which the encoder part and the generation part are built.

## User Decisions Pending

Nothing below was deferred by the user. Items 1 to 8 are proposals and readings of ours that fill operational detail the answers left open; item 9 records what was relayed without objection.

- [ ] 1. **Variation between runs.** Ten timed runs, medians compared, lead counts when the gap between the medians exceeds the larger of the two spreads (measurement protocol, steps 6 and 7).
- [ ] 2. **Closeness thresholds** for embeddings (cosine at least 0.999), token labels (99.9 percent identical) and sequence labels (99.5 percent identical, mean probability difference at most 0.01).
- [ ] 3. **Closeness for generated text.** Open. A 14B model needs about 28 GB at half precision, so it runs on a 16 GB Mac only with strongly compressed weights, and a strict test against the uncompressed original may rule those out. Our proposal: measure, on fixed prompts with the original's continuation given, the share of positions where asima's most likely next token equals the original's, and accept a compressed configuration when that share is at least as high as the share reached by the model files ax-k2-1 runs through Ollama today. Whether that share can be read from every comparison project is not established.
- [ ] 4. **Memory budgets** standing in for real 16 GB and 8 GB machines: 12 GB and 5 GB peak use.
- [ ] 5. **What counts as a cost of 8 GB support** (the list in `## Stops when`).
- [ ] 6. **Configuration of llama.cpp and MLX in the comparison**: fastest configuration that passes the same closeness test; ONNX Runtime and Ollama as ax-k2-1 runs them, whatever their closeness. Also: same number of generated tokens for every project, asima timed through its Go interface, comparison-project versions current at the date of each comparison.
- [ ] 7. **Reading of "own code and Apple's system libraries only"** as set out in `## Constraints`, including the exemption of the measurement and checking tools.
- [ ] 8. **Non-embedding encoders belong to the encoder part**, so a missing lead on one of them halts that part. Also: a model no comparison project can run, and a model without a usable original, return to the user.
- [ ] 9. **Unobjected defaults**: Macs only; lead required for every model of a part; total time for the fixed request set decides; on 8 GB only the models that fit, without a speed target. Further defaults set in this spec without having been put to the user: safetensors as the only weight format, shortening over-long texts by default, safe use from several goroutines, no network endpoint, no format-constrained output.
