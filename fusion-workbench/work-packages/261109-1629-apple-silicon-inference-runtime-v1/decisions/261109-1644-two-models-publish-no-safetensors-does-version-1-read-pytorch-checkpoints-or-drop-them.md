# Two models publish no safetensors file: does version 1 read PyTorch checkpoints, or do the two models leave the model set?

---
**Domain:** code
**Filed by:** implementation-planner, Kai Stalmann <ks@qantr.com>
**Cross-references:** 261109-1521-spec-apple-silicon-inference-runtime-v1.md, 261109-1629-apple-silicon-inference-runtime-v1.md, 261109-1644-plan-apple-silicon-inference-runtime-v1.md

---

## Question

The spec sets safetensors as the only weight format of version 1 (C5, a default "to be confirmed at review") and says under `## Stops when`, "No usable original", that a model whose original is not published in a form asima's readers are specified to load returns to the user. Planning read the publishers' file lists on 2026-11-09 and found the condition already met for two models of the encoder part:

| Model | Repository and revision | Weight files the publisher provides |
|---|---|---|
| bge-m3 | `BAAI/bge-m3` at `5617a9f6` | `pytorch_model.bin` (2 166 MB) and an ONNX export; no safetensors file |
| xlm-roberta-base-mapa_coarse-ner | `dmargutierrez/xlm-roberta-base-mapa_coarse-ner` at `79a4e9c0` | `pytorch_model.bin` (529 MB); no safetensors file, no ONNX export |

Both files begin with the bytes `50 4b 03 04`, so they are ZIP archives in the PyTorch format introduced with version 1.6. Every other model of the model set publishes safetensors. The question is asked now, before the encoder part is built, because the answer decides whether plan step 36 runs and whether these two models belong to the encoder part.

## Options

1. **asima gets a second own reader, for PyTorch checkpoint archives.** The format is a ZIP archive with uncompressed entries: one pickle stream that describes the tensors, and one raw little-endian data entry per tensor. The reader walks the ZIP directory, interprets the small fixed set of pickle instructions a state dictionary uses, executes nothing, and refuses any other instruction with a named error. Because the entries are stored uncompressed, the tensor data can be memory-mapped as with safetensors.
   - Pros: Both models stay in version 1 and load from the files their publishers provide, as C5 requires. The reader is small next to a tokenizer family. It also covers any later model published the same way.
   - Cons: One more reader to write and test. A pickle stream is a program; the reader must be strict about the instructions it accepts, and that strictness needs its own tests.
2. **The two models leave version 1.** The encoder part is compared without them.
   - Pros: No further reader. The spec's default stands unchanged.
   - Cons: bge-m3 is one of the three models the user named first, and the named-entity model is the recogniser ax-k2-1 runs today. The non-embedding encoders lose their only model with a multi-class label per token.
3. **The two models are converted to safetensors once, with the publisher's reference tooling, and asima loads the converted file.**
   - Pros: No further reader, both models stay.
   - Cons: Contradicts C5's criterion "without a conversion step through another project's tools". The loaded file is no longer the publisher's.

## Constraints

- File readers are written by this project (user, round 3, Frage 4).
- C5: every model loads from the files its publisher provides, without a conversion step through another project's tools.
- The uncompressed original is the correctness reference (C7); for the named-entity model the publisher's dtype is `bfloat16`, for bge-m3 `float32`.

## Recommendation

Option 1. It is the only option that keeps both models and C5 as written. The plan carries the reader as step 36, which runs only on this answer; under option 2 the step is skipped and the two models drop out of steps 37, 43, 44 and 45.

---
Answered: `261109-1629-apple-silicon-inference-runtime-v1.md` `## The user's words` — option 1: asima gets a second own reader, for PyTorch checkpoint archives, so bge-m3 and the named-entity model stay in version 1 and plan step 36 runs; ruled by user, Kai Stalmann <ks@qantr.com>

---
Implemented: `runtime/src/weights/torch_zip.rs` (module header), `runtime/src/weights/pickle.rs` (module header), `runtime/src/weights/mod.rs` `Weights::open`, `runtime/tests/weights_torch.rs` — asima reads `pytorch_model.bin` as a ZIP of stored entries with the state-dictionary subset of pickle protocol 2, executing nothing; bge-m3 loads, passes the layer test and the closeness check through it (plan step 36), the named-entity model loads its 200 tensors for step 37
