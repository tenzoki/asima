# Analysis: Request sets and comparison protocol

**Date:** 2026-11-09 18:31
**Type:** Document Study (of ax-k2-1's call shapes) with a protocol design derived from it
**Status:** Complete
**Requested by:** orchestrator, as step 1 of `261109-1644-plan-apple-silicon-inference-runtime-v1.md`

## Question

For every model of the spec's model set: how does ax-k2-1 call it today, which fixed set of requests reflects that workload, and by which procedure are the four comparison projects (ONNX Runtime, Ollama, llama.cpp, MLX) invoked, held to the same work, checked for closeness to the uncompressed original and read for GPU use and peak memory? The report answers the plan's parts (a) to (g) so that plan step 8 can author the request-set files and steps 4 to 19 can build and run the baseline without a further question.

## Scope

- **Read in full:** the plan `261109-1644-plan-apple-silicon-inference-runtime-v1.md`, the spec `261109-1521-spec-apple-silicon-inference-runtime-v1.md`, the analysis `261109-1311-prior-art-and-rust-sme-status.md`, both decision records of the work item, and the work item's narrative.
- **Read in ax-k2-1, read-only:** `codebase/config/task-model-mapping.yaml`, `codebase/config/llm-routes.yaml`, `codebase/config/llm-class.yaml`, `codebase/config/llm-class-examples/local-16gb.yaml`, `local-32gb.yaml` and `customer-hosted.yaml`, the Go files of `pkg/rag`, `pkg/satchunk`, `pkg/pseudonym/onnxrec`, `pkg/exclusion/nli`, `pkg/onnxlib`, `pkg/ai` (`openai_compatible.go`, `openai_wire.go`, `llm.go`) and `pkg/modelconfig/llm_routes.go` named below, the `Makefile` sections on the embedder table and the native libraries, the head of each `tokenizer*.json` under `codebase/go/models/`, and the metadata (not the prompt bodies) of the three fixtures under `research/261004-local-llm-candidates/fixtures/`. No `.secrets` file, `Axibra/route-access.json` or `Axibra/sessions/` path was read. Nothing was changed.
- **Citation form.** `ax:<path>:<lines>` is a path under `/projects/productive/F03_digital-leadership/ax-k2-1`.
- **Git state, asima:** HEAD `bb4984a371a396651bec84a91c3a69a5cb74a7bb` (2026-11-09T18:15:53+01:00), branch `main`, four commits ahead of `origin/main`; two tracked workbench files modified, no code in the tree.
- **Git state, ax-k2-1:** HEAD `a3c4995890a215bae6b564f23c1dcceb956b33ed` (2026-11-06T09:49:45+01:00), branch `main`, tracking `origin/main` with no ahead or behind count; two workbench files modified. Every claim about ax-k2-1 below is dated by that commit.
- **Local probes on the reference machine (Apple M2 Max, 68 719 476 736 bytes, macOS 27.2, on AC power), all read-only:** `ollama --version`, `ollama list`, `ollama show`, the local Ollama manifests, `shasum` and `otool` on ax-k2-1's bundled files, `ioreg`, `proc_pid_rusage` through `ctypes`, `/usr/bin/time -l`, and installed package versions. No server was started or restarted, nothing was installed, no model was downloaded.
- **Published sources read on 2026-11-09:** PyPI and GitHub release metadata, Hugging Face file lists and small configuration files, the two chat templates, wtpsplit and mlx-lm sources, llama.cpp sources at the release commit, the EUR-Lex legal notice, and five EUR-Lex documents in English and German. The fetched copies were scratch files and are not in the repository.
- **Evidence labels.** A statement without a label was read in the cited file or observed in the named probe. `inference:` marks a reasoned statement that no file or probe settles. A design choice of ours is written as a choice.
- **Not done.** No timing was taken and no model was run. Which comparison project can run which architecture stays for steps 14 to 17, as the plan says.

## Findings

### Overview

One request is the unit of work ax-k2-1 performs in one logical operation: all chunks of one document, the queries of one canvas, the windows of one outbound prompt, the sentence pairs of one uploaded document, or one chat completion. Every project receives the same requests as text. A project that batches may batch inside a request; the ONNX Runtime runner calls the model once per text, because ax-k2-1 does.

All texts come from five EU legal acts on EUR-Lex in English and German. Lengths are fixed in tokens of each model's own reference tokenizer, as ax-k2-1 budgets its chunks with the embedder's tokenizer.

```mermaid
flowchart LR
  subgraph Inputs["Frozen inputs"]
    RS["Request set of the model"]
    CS["Closeness check set"]
    REF["Reference records of the original"]
  end
  subgraph Session["One session per model"]
    LOAD["Load every participating project"]
    WARM["Warm-up run, untimed"]
    TIMED["Ten rounds, one timed run per project per round"]
    EXTRA["Passes that do not decide: single text, first token"]
  end
  subgraph Outputs["Records"]
    RR["Result record per project"]
    CR["Closeness record per configuration"]
  end
  RS -->|requests| WARM
  LOAD -->|models resident| WARM
  WARM -->|caches and shaders warm| TIMED
  TIMED -->|run times and token counts| RR
  TIMED -->|followed by| EXTRA
  EXTRA -->|reported figures| RR
  CS -->|texts| CR
  REF -->|compared with| CR
```

Closeness is measured once per configuration outside the timed session, which is why its two inputs bypass the session in the diagram.

### (a) How ax-k2-1 calls each model today

All encoder models run in process on ONNX Runtime through `github.com/yalue/onnxruntime_go v1.28.0`, with tokenisation through `github.com/daulet/tokenizers v1.27.0` (ax:`codebase/go/go.mod`:16,25). The library ax-k2-1 loads on macOS is `codebase/go/lib/onnxruntime_arm64.dylib`; `otool -L` reports `libonnxruntime.1.25.0.dylib`, current version 1.25.0, and its SHA-256 `2475226c9bc2c5dde0204e0db3c79fa0c03dca0cfcf2b22469da4c0a6c145f08` equals the pin in ax:`Makefile`:3356. The file is copied out of the Go module (ax:`Makefile`:3613). Every session is created with `ort.NewDynamicAdvancedSession(modelPath, inputs, outputs, nil)`, so with default session options (ax:`codebase/go/pkg/rag/embedder.go`:176-177, ax:`codebase/go/pkg/satchunk/sat_onnx.go`:89, ax:`codebase/go/pkg/pseudonym/onnxrec/recogniser.go`:216, ax:`codebase/go/pkg/exclusion/nli/classifier.go`:180). inference: default options mean the CPU execution provider; no provider is appended anywhere in the four files. Each session is serialised by a mutex, so calls never overlap (ax:`codebase/go/pkg/rag/embedder.go`:202-209).

| Model | Status in ax-k2-1 | Call shape today | Citations |
|---|---|---|---|
| snowflake-arctic-embed-m-v2.0 | The active embedder | int8 ONNX file; one text per `Run`, tensor shape `[1, seq]`; `EmbedBatch` is a loop over `Embed`; CLS pooling and L2 normalisation in Go; 768 dimensions; prefix `query: ` for queries, none for passages; cap 512 tokens, and a text over the cap is **refused**, never shortened; chunks are packed to target 200 and at most 256 tokens of the embedder's tokenizer; catalog fields outside the packed set are embedded as one sentence per vector | ax:`codebase/config/task-model-mapping.yaml`:148-160, 211-213, 238-240; ax:`codebase/go/pkg/rag/embedder.go`:211-228, 279, 346-358; ax:`codebase/go/pkg/rag/model.go`:306-308; ax:`codebase/go/pkg/rag/primitive.go` (`chunkEmbed`, one `Embed` per piece); ax:`codebase/go/cmd/unite/main.go`:2169; ax:`codebase/go/pkg/catalog/builder.go`:117-118 |
| all-MiniLM-L6-v2 | Configured, selectable by the build variable `EMBEDDER`, not active | Same code path; int8 file; mean pooling; no prefix; cap 256; 384 dimensions. Its bundled `tokenizer.json` pads every encoding to a fixed 128 tokens, and ax-k2-1 keeps that padding while switching truncation off | ax:`Makefile`:2864, 2909-2917; ax:`codebase/go/pkg/rag/tokenizer.go`:54-60, 88-104; probe of `codebase/go/models/tokenizer.json` (`padding.strategy = Fixed 128`) |
| bge-small-en-v1.5 | Configured, not active; also named by an optional pre-selection layer whose runtime loader is not wired | Same code path; CLS pooling; no prefix; cap 512; 384 dimensions | ax:`Makefile`:2918-2926, 233-238; ax:`codebase/config/task-model-mapping.yaml`:176-179, 1127-1131 |
| multilingual-e5-base | Configured, not active | Same code path; int8 file; mean pooling; `query: ` and `passage: `; cap 512; 768 dimensions | ax:`Makefile`:2944-2958; ax:`codebase/config/task-model-mapping.yaml`:184-192 |
| bge-m3 | Not present | No mention in `codebase/config`, the `Makefile`, `codebase/go/pkg` or `codebase/go/cmd` (grep for `BAAI/bge-m3`, 2026-11-09) | none |
| Qwen3-Embedding-0.6B | Not present | No mention in the same places (grep for `Qwen3-Embedding`) | none |
| sat-3l-sm | Active, tier `standard` | int8 ONNX file built by ax-k2-1's own build from the publisher's `model.onnx`; text tokenised without special tokens by the tokenizer of `xlm-roberta-base`; windows of 510 tokens advanced by 256, each run as `[CLS] + ids + [SEP]` in its own call with an all-ones mask; logits averaged over overlapping windows; a boundary where the sigmoid exceeds 0.25 | ax:`codebase/config/task-model-mapping.yaml`:272-289; ax:`codebase/go/pkg/satchunk/sat_onnx.go`:23-29, 147-166, 187-194; ax:`codebase/go/pkg/satchunk/encode.go` (`encode`, `add_special_tokens` false) |
| xlm-roberta-base-mapa_coarse-ner | Active | int8 ONNX file built by ax-k2-1 from the publisher's PyTorch weights; same tokenizer file as sat-3l-sm; windows of 510 tokens advanced by 128, one window per call, all-ones mask; logits averaged over windows; 13 labels (O plus B and I for six types); argmax, no threshold | ax:`codebase/config/task-model-mapping.yaml`:354-394; ax:`codebase/go/pkg/pseudonym/onnxrec/recogniser.go`:397-437, 441-464 |
| bge-m3-zeroshot-v2.0-c | Active on routes R1 to R3 | int8 ONNX file built by ax-k2-1; one pair per call in the form `<s> premise </s></s> hypothesis </s>`; two passes per sentence, one per fixed hypothesis; at most 512 tokens per pair, and a longer pair is refused; softmax over two labels | ax:`codebase/config/task-model-mapping.yaml`:408-493, 530-535; ax:`codebase/go/pkg/exclusion/nli/classifier.go`:301-309, 361-369, 388-393, 403-404 |
| ministral-3:14b | Effective model of every task except `generate_text` under both local classes | `POST {endpoint}/chat/completions` on Ollama's OpenAI-compatible endpoint at `http://127.0.0.1:11434/v1`; body fields `model`, `messages` (system message first), `max_tokens`, `temperature` 0, `reasoning_effort` `none`; `response_format` of type `json_schema` with `strict` true for the eleven schema tasks only; `max_tokens` 4 096; measured populate prompt 11 497 tokens, completion five-sample mean 857 and per-sample maximum 996 | ax:`codebase/config/llm-class-examples/local-32gb.yaml`:157-176; ax:`codebase/go/pkg/ai/openai_compatible.go`:990-1021; ax:`codebase/go/pkg/ai/openai_wire.go`:70-93, 107-120; ax:`codebase/go/pkg/ai/llm.go`:83-95; ax:`codebase/config/task-model-mapping.yaml`:916-946 |
| qwen3.5:9b | Effective model of `generate_text` only | Same endpoint and fields, never a schema (Ollama's MLX runner refuses one with HTTP 501); `max_tokens` 8 192; measured prompt 1 179 tokens, completion five-sample mean 1 586 at temperature 0 and per-sample maximum 2 017 | ax:`codebase/config/llm-class-examples/local-32gb.yaml`:128-131, 168-176; ax:`codebase/config/task-model-mapping.yaml`:948-967 |

Four facts in the table differ from the plan's `### Workload shape read from ax-k2-1` and are carried into `### Disagreements and defects` below: the embedder refuses over-long text where the plan says "at most 512 tokens"; all-MiniLM-L6-v2 is padded to 128 tokens; the reference machine resolves to the class `local-32gb`, not `local-16gb`; and not every task on the 14B model sends a schema.

**Which class applies on the reference machine.** Route R1 lists both local classes and the loader keeps the one that fits physical memory, with the threshold `R1FitThreshold = 32 * sysmem.GiB` (ax:`codebase/go/pkg/modelconfig/llm_routes.go`:54; ax:`codebase/config/llm-routes.yaml`, header). The reference machine has 64 GiB, so ax-k2-1 runs `local-32gb` there. Model settings are identical in both files. The server settings differ: `local-32gb` states `OLLAMA_CONTEXT_LENGTH=32768` and no other variable (ax:`codebase/config/llm-class-examples/local-32gb.yaml`:73-74, 126-127), while `local-16gb` adds `OLLAMA_FLASH_ATTENTION=1` and `OLLAMA_KV_CACHE_TYPE=q4_0` at a context of 20 480 (ax:`codebase/config/llm-class-examples/local-16gb.yaml`:74-77).

**Which tasks send a schema.** The eleven keys of `schemaTasks` do, `populate_framework` among them (ax:`codebase/go/pkg/ai/llm.go`:83-95). `generate_field`, the chat task `system` and both stages of `condense_rfp` send none (ax:`codebase/go/pkg/ai/llm.go`:68-82). The only prompt and completion sizes ax-k2-1 records for the 14B model are those of populate, a schema task.

**Shape of the two measured prompts,** from fixture metadata only. The populate request is a system prompt of 114 characters and a user prompt of 35 375 characters (39 457 bytes) in English, holding instructions, evidence blocks for 11 fields from 20 distinct chunks, the whole text of one document as a fallback block, and output rules (ax:`research/261004-local-llm-candidates/fixtures/populate-bmc-mittelstand-bank/meta.json`). The `generate_text` request is a system prompt of 130 characters and a user prompt of 5 339 characters holding one canvas as a list of field values and the instruction to write a report (ax:`research/261004-local-llm-candidates/fixtures/generate-text-bmc-mittelstand-bank/meta.json`). The same file notes that the fixture's RFP document is about 700 tokens long, so a small document yields about four chunks.

### (b) Request-set specifications

#### b.0 Rules common to all sets

**File and fields.** One file `bench/requests/<model>/requests.jsonl` per model, with `<model>` one of `all-MiniLM-L6-v2`, `bge-small-en-v1.5`, `multilingual-e5-base`, `bge-m3`, `snowflake-arctic-embed-m-v2.0`, `Qwen3-Embedding-0.6B`, `sat-3l-sm`, `xlm-roberta-base-mapa_coarse-ner`, `bge-m3-zeroshot-v2.0-c`, `qwen3.5-9b`, `ministral-3-14b`. UTF-8, one JSON object per line, LF line ends, a final newline, non-ASCII characters written as themselves, keys in the order shown.

| Kind | Line |
|---|---|
| Embedding | `{"id": "e-001", "kind": "embed", "role": "passage", "texts": ["...", "..."]}` with `role` `query` or `passage` |
| Token labels | `{"id": "t-001", "kind": "label_tokens", "texts": ["...", "..."]}` |
| Pair labels | `{"id": "p-001", "kind": "label_pairs", "pairs": [["premise", "hypothesis"], ["premise", "hypothesis"]]}` |
| Generation | `{"id": "g-001", "messages": [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}], "template_vars": {}, "max_tokens": 857, "temperature": 0}` |

The fields are those of the plan's `## Data Structures`, with two clarifications. `role` is present on `embed` lines only, because it has no meaning for labels. `max_tokens` carries the number of tokens every project must generate (part c), not an upper bound that may go unused. The request text never contains a prefix; the project applies the prefix its model prescribes for the role, read from the model manifest.

**Source documents.** Five EU acts, each in its English and its German rendition from `https://eur-lex.europa.eu/legal-content/{EN|DE}/TXT/HTML/?uri=CELEX:{number}`. All ten URLs answered HTTP 200 on 2026-11-09.

| Key | CELEX number | Act | Used for |
|---|---|---|---|
| D1 | 32014L0024 | Directive 2014/24/EU on public procurement | Request sets |
| D2 | 32016R0679 | Regulation (EU) 2016/679, General Data Protection Regulation | Request sets |
| D3 | 32022R2554 | Regulation (EU) 2022/2554 on digital operational resilience for the financial sector | Request sets |
| D4 | 32024R1689 | Regulation (EU) 2024/1689, Artificial Intelligence Act | Request sets |
| D5 | 32022L2555 | Directive (EU) 2022/2555, NIS 2 | Reserved for the check sets of step 9, so that no check text is a timed text |

**Extraction.** The data author fetches each page once, records the SHA-256 of the fetched bytes, and derives three unit lists per document and language.

- A **paragraph** is the text of one `<p>` element whose class is exactly `oj-normal`, in document order: tags removed, HTML entities decoded, every run of space, tab, carriage return and line feed replaced by one space, both ends trimmed, empty results dropped. No other character is changed; a no-break space stays.
- An **article** starts at a `<p class="oj-ti-art">`. Its **title** is the text of the next `<p class="oj-sti-art">`, cleaned the same way. Its **body** is the list of paragraphs up to the next `oj-ti-art`.
- The **preamble** is the list of paragraphs before the first article.

Measured supply under these rules, counted with the XLM-RoBERTa vocabulary of ax-k2-1's `tokenizer-snowflake-arctic-embed-m-v2.0.json` without special tokens: 10 961 paragraphs and 397 768 tokens in English, 10 958 paragraphs and 446 249 tokens in German, 416 article titles per language over D1 to D5. English D1 to D4 hold 345 763 tokens, and 323 050 tokens in the WordPiece vocabulary of all-MiniLM-L6-v2. Every count below fits this supply. The tightest case is the document block of the two English-only embedders, which needs 768 chunks where the English text of D1 to D4 yields about 1 200 (inference from the token total, the chunk bounds and the share of over-long paragraphs); every other block has a margin of at least 1.7 by the XLM-RoBERTa counts, which stand in for the other vocabularies here (inference).

**Token counting.** Every length is counted with the model's own reference tokenizer, the `tokenizer.json` the model manifest names, with truncation and padding switched off.

| Kind | What is counted |
|---|---|
| `embed` | The model's prefix for the role followed by the text, special tokens included |
| `label_tokens` | The text alone, without special tokens |
| `label_pairs` | The pair as the model encodes it, special tokens included |
| Generation | The messages rendered through the published `chat_template.jinja` with `add_generation_prompt` true and the line's `template_vars` |

**Packing.** Two packers build longer texts from consecutive paragraphs of one document, joined by a single line feed. Neither crosses a document boundary.

- `pack(target, max, min)`: append the next paragraph while the count stays at or under `max`; close the text once the count has reached `target` or the next paragraph would exceed `max`; a paragraph that alone exceeds `max` is skipped and closes the open text; a closed text under `min` is discarded.
- A **stream** for a language is the sequence of texts a packer yields over the named documents in the order given. Requests take consecutive texts from the stream and never reuse one.

#### b.1 The six embedders

The four embedders ax-k2-1 configures take ax-k2-1's shape, and bge-m3 and Qwen3-Embedding-0.6B take the same shape, as the plan rules. Each set has 40 requests and 1 456 texts.

| Block | Requests | Role | Texts per request | Text unit | Length, counted as in b.0 |
|---|---|---|---|---|---|
| Document ingest | `e-001` to `e-016` | passage | 4, 8, 8, 16, 16, 24, 32, 32, 48, 48, 64, 64, 80, 96, 132, 96 in this order (768 in all) | Chunk: `pack(200, 256, 100)` over D1, D2, D3, D4 | 100 to 256; expected between 200 and 256 for most chunks (inference from the packing rule and the paragraph lengths measured) |
| Sentence vectors | `e-017` to `e-024` | passage | 64 each (512) | One paragraph of D4, in document order | 8 to 64 |
| Queries | `e-025` to `e-040` | query | 11 each (176) | One article title of D1 to D4 in document order; an exact duplicate within a language is dropped after its first occurrence | at most 48 |

The basis of each figure: chunks at target 200 and at most 256 are ax-k2-1's budgets (ax:`codebase/go/cmd/unite/main.go`:2169; ax:`codebase/config/task-model-mapping.yaml`:239-240). Eleven queries per request is the number of fields of the measured populate call, one retrieval query per field (ax:`research/261004-local-llm-candidates/fixtures/populate-bmc-mittelstand-bank/meta.json`, `"fields": 11`). The spread of 4 to 132 chunks per document is our choice; ax-k2-1 records no distribution of document sizes, and its fixture document yields about four chunks. The sentence block stands for the catalog path that embeds one sentence per vector. A paragraph of D4 can occur inside a chunk and again as a sentence text; no project keeps results between calls, so the repetition changes no time.

**Languages.**

| Models | Languages | Assignment |
|---|---|---|
| all-MiniLM-L6-v2, bge-small-en-v1.5 | English only; ax-k2-1 declares the single script `Latin` for both (ax:`Makefile`:2917, 2926), and the second carries English in its name | Every request English |
| multilingual-e5-base, bge-m3, snowflake-arctic-embed-m-v2.0, Qwen3-Embedding-0.6B | English and German, half each | Within each block the requests alternate, odd-numbered English, even-numbered German. Ingest therefore holds 384 English chunks (requests of 4, 8, 16, 32, 48, 64, 80, 132) and 384 German chunks (8, 16, 24, 32, 48, 64, 96, 96) |

English and German are the languages the files we read show for ax-k2-1's documents: the three fixture prompts are English (probe: no German function word in any of them), the recogniser was measured on "german-english-consulting-prose", and the classifier's word lists exist for `en` and `de` (ax:`codebase/config/task-model-mapping.yaml`:347, 509-522). Other scripts are covered by the tokenizer check set of step 9, not by the timed sets.

**Prefixes and limits the manifest must carry** for these sets to be run as specified.

| Model | Query prefix | Passage prefix | Token limit | Source |
|---|---|---|---|---|
| all-MiniLM-L6-v2 | none | none | 256 | ax:`Makefile`:2909-2917; `sentence_bert_config.json` of the publisher's repository |
| bge-small-en-v1.5 | none | none | 512 | ax:`Makefile`:2918-2926; `sentence_bert_config.json` |
| multilingual-e5-base | `query: ` | `passage: ` | 512 | ax:`Makefile`:2944-2958; `sentence_bert_config.json` |
| bge-m3 | none | none | 8 192 | `sentence_bert_config.json` of `BAAI/bge-m3` |
| snowflake-arctic-embed-m-v2.0 | `query: ` | none | 8 192 published, 512 in ax-k2-1 | `config_sentence_transformers.json` and `config.json` at revision `95c27414`; ax:`Makefile`:2927-2943 |
| Qwen3-Embedding-0.6B | `Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:` | none | 32 768 | `config_sentence_transformers.json` and `config.json` of `Qwen/Qwen3-Embedding-0.6B` |

Every text of every embedder set is at most 256 tokens long, so it lies inside every model's limit and inside ax-k2-1's refusal cap. The vectors compared are the model's full output, 768 dimensions for snowflake-arctic-embed-m-v2.0; see `### Disagreements and defects`, item 4.

#### b.2 sat-3l-sm

24 requests of kind `label_tokens`, 640 texts. Tokenizer: `tokenizer.json` of `FacebookAI/xlm-roberta-base`.

| Block | Requests | Texts per request | Text unit | Length without special tokens |
|---|---|---|---|---|
| Documents | `t-001` to `t-016` | 24 each (384) | Window: `pack(510, 510, 384)` over D1, D2, D3, D4, so a window is filled until the next paragraph would exceed 510 | 384 to 510 |
| Short fields | `t-017` to `t-024` | 32 each (256) | One paragraph of D4 in document order | 16 to 128 |

Requests alternate English and German within each block, odd-numbered English. No text exceeds 510 tokens, which with the two special tokens is the 512-token window of ax-k2-1 and of the reference code (`wtpsplit/extract.py`, lines 250-253). No project therefore needs windowing. The set does not reproduce ax-k2-1's overlap: with a stride of 256 ax-k2-1 computes most tokens of a long document twice, which changes every project's total by the same factor.

#### b.3 xlm-roberta-base-mapa_coarse-ner

16 requests of kind `label_tokens`, `t-001` to `t-016`, 22 texts each, 352 texts. Tokenizer: the model's own `tokenizer.json`. Text unit and length as the document block of b.2: `pack(510, 510, 384)` over D1 to D4, 384 to 510 tokens without special tokens. Requests alternate English and German. One request stands for one outbound prompt of about 11 000 tokens, the size of the populate prompt the recogniser scans before it leaves the machine. The stride of 128 is not reproduced, for the reason given in b.2.

#### b.4 bge-m3-zeroshot-v2.0-c

16 requests of kind `label_pairs`, `p-001` to `p-016`, 64 pairs each, 1 024 pairs. Tokenizer: the model's own `tokenizer.json`.

- **Premises:** single paragraphs of D1 in document order whose length without special tokens is 8 to 64 tokens; 32 premises per request; requests alternate English and German.
- **Hypotheses:** two fixed English sentences written for this project, `This sentence imposes an obligation on a contracting authority.` and `This sentence grants a right to an economic operator.`
- **Order inside a request:** premise 1 with hypothesis 1, premise 1 with hypothesis 2, premise 2 with hypothesis 1, and so on. ax-k2-1 scores each sentence against two hypotheses in two passes.

Every pair is far under the model's 512-token cap.

#### b.5 ministral-3:14b

Two requests, `g-001` and `g-002`. `template_vars` is `{}`: the published template has no variable for thinking. `max_tokens` 857, `temperature` 0. Tokenizer and template: `tokenizer.json` and `chat_template.jinja` of `mistralai/Ministral-3-14B-Instruct-2512-BF16`.

| Request | Evidence language | Document | Prompt size |
|---|---|---|---|
| `g-001` | English | D1 | 11 382 to 11 612 tokens, which is 11 497 within one percent |
| `g-002` | German | D3 | same window |

Every request carries a system message. The published template inserts a long default system message with unfilled date placeholders when none is passed (`chat_template.jinja`, first lines), and both of ax-k2-1's measured calls send one.

System message, identical in both requests:

```text
You fill briefing sheets from source excerpts. Use only the excerpts you are given.
```

User message, with the slots filled by the rule below:

```text
Briefing sheet {n}: {title of the act}

## Task
Fill the briefing sheet below. It has 24 fields. For each field write at least 150 words that state what the excerpts say about the field, name the articles you rely on, and list what the excerpts leave open.

## Fields
1. {field name 1}
...
24. {field name 24}

## Excerpts by field
### {field name 1}
{article body 1}
...
### {field name 24}
{article body 24}

## Further context
{preamble paragraphs}

## Output
Return one JSON object of the form {"fields": [{"name": "...", "value": "..."}]} with the 24 fields in the order above and nothing else.
```

Fill rule. `{n}` is 1 or 2. The 24 fields are the first 24 articles of the document whose body holds at least 60 words; the field name is the article title, the article body its paragraphs joined by line feeds, cut after the last paragraph that keeps the body at or under 380 tokens. The preamble paragraphs are then appended one by one, joined by line feeds, until the rendered prompt lies in the window; a paragraph that would overshoot the window is skipped. The instruction text stays English in both requests, as the instructions of ax-k2-1's fixture prompts are.

The request deliberately asks for at least 3 600 words, several times the 857 tokens every project generates, so that no project reaches a natural end first (part c). The two user messages differ from their first line, which keeps a server's prompt cache from carrying work from one request to the next (part d, Ollama).

#### b.6 qwen3.5:9b

Four requests, `g-001` to `g-004`. `template_vars` is `{"enable_thinking": false}`; with it the published template ends the prompt in an empty thinking block (`chat_template.jinja` of `Qwen/Qwen3.5-9B`, last lines). `max_tokens` 1 586, `temperature` 0.

| Request | Language | Document | Prompt size |
|---|---|---|---|
| `g-001` | English | D2 | 1 155 to 1 203 tokens, which is 1 179 within two percent |
| `g-002` | German | D2 | same window |
| `g-003` | English | D4 | same window |
| `g-004` | German | D4 | same window |

System message, identical in the four requests:

```text
You write advisory reports for decision makers from structured notes. Write in the language of the notes.
```

User message:

```text
Report {n}: {title of the act}

Write an advisory report of at least 3000 words on the notes below. Give every note its own chapter with a heading, explain what it means in practice, and close with recommendations.

## Notes
- **{article title}**: {first paragraph of the article}
...
```

Fill rule. `{n}` is 1 to 4. Notes are added article by article from the first article of the document, one line each, the value being the article's first paragraph, until the rendered prompt lies in the window; an article whose line would overshoot the window is skipped. inference: about a dozen notes fit, close to the eleven fields of ax-k2-1's canvas.

#### b.7 Statement and freeze

Each `STATEMENT.md` states, for its model: the paragraph of part (a) it reflects; what the set leaves out (window overlap, the response schema, texts over the limit); per request the document, the language and the range of unit indices used; the SHA-256 of each fetched source page with the fetch date; the realised token-length histogram in bins of 32 tokens and the total token count; the tokenizer file with its hash; and the attribution line of part (g). `bench/requests/FROZEN.sha256` lists one `shasum -a 256` line per `requests.jsonl`.

### (c) The rule for the number of generated tokens

**Rule.** For every request, every project produces exactly `max_tokens` tokens after the prompt, counted in the model's own vocabulary: 857 per request for ministral-3:14b and 1 586 for qwen3.5:9b, the completion means ax-k2-1 measured. A timed run counts only if every request of the run met the rule. No time is scaled by a token count.

Two means reach the count. A project whose stop can be switched off is run with the end-of-sequence stop disabled, which guarantees the count. A project that offers no such switch relies on the request design: each request asks for an answer several times longer than `max_tokens`, so the cap ends the generation.

| Project | Enforces | Reports |
|---|---|---|
| Ollama | `max_tokens` on the request, as ax-k2-1 sends it. The endpoint ax-k2-1 uses has no switch against the end token, so the count rests on the request design | `usage.completion_tokens` and `finish_reason`. The rule is met when the count equals `max_tokens` and the reason is `length`. ax-k2-1 reads `length` as the cap being reached (ax:`codebase/go/pkg/ai/openai_wire.go`:261-272) |
| llama.cpp | The harness's own runner drives the decode loop through the C interface, so it stops after `max_tokens` tokens and never on an end token; end-of-generation tokens are excluded from the choice with `llama_sampler_init_logit_bias` (`include/llama.h`:1609 at commit `cd959bae`). The server's equivalent is `ignore_eos` (`tools/server/README.md`:585) | The runner's own token counter and a stop cause that is always the limit |
| MLX | `mlx_lm.generate.generate_step` with `max_tokens`, which yields tokens without testing for an end token; the end-token test sits only in `stream_generate` (`mlx_lm/generate.py`:313-320, 739, 770 at v0.32.2). A logits processor excludes the end tokens | The count of yielded tokens |
| asima | The generation interface needs an option that disables the end-token stop and must report the number of generated tokens and the stop cause. The plan's outline of the C interface carries neither; see `### Disagreements and defects`, item 9 | Token count and stop cause from the interface |

**When the rule is missed.** A run in which a request ends early is recorded with the actual count and the flag `token_rule_met: false`, is left out of the ten timed runs and is repeated once. A project that misses the rule again is reported in step 19 as unable to meet it for that request set, as the plan's risk table provides; its figure is then not comparable and the user decides.

**Prompt tokens.** Each project builds the prompt from the same messages with its own template handling, because prompt construction is part of the work. The record carries the prompt token count per request and its difference from the reference count of step 11. A difference is a finding to report, not a failure of the rule.

**Sampling.** `temperature` 0 for every project. Ollama additionally applies the defaults stored with its model, which ax-k2-1 does not override: `ollama show qwen3.5:9b` lists `presence_penalty 1.5`, `top_k 20`, `top_p 0.95`, `repeat_penalty 1`. They change which tokens appear, not how many, and are recorded as settings.

### (d) The comparison projects

**Participation.** ONNX Runtime takes part for the seven models ax-k2-1 configures an ONNX file for, Ollama for the two generative models. Whether llama.cpp and MLX can run a model is established in steps 14 to 17; the two right-hand columns record only what the published sources show today.

| Model | ONNX Runtime | Ollama | llama.cpp, as far as read | MLX, as far as read |
|---|---|---|---|---|
| all-MiniLM-L6-v2 | yes | no | architecture `bert` registered | `bert.py` present |
| bge-small-en-v1.5 | yes | no | `bert` | `bert.py` |
| multilingual-e5-base | yes | no | not established | `xlm_roberta.py` present |
| bge-m3 | no | no | not established | `xlm_roberta.py` |
| snowflake-arctic-embed-m-v2.0 | yes | no | no architecture named `gte` in `src/llama-arch.cpp`; not established | no model file for the GTE architecture in `mlx_embeddings/models`; not established |
| Qwen3-Embedding-0.6B | no | no | `qwen3` registered | `qwen3.py` present |
| sat-3l-sm | yes | no | inference: no route to a token-label head; step 14 establishes it | not established |
| xlm-roberta-base-mapa_coarse-ner | yes | no | as sat-3l-sm | not established |
| bge-m3-zeroshot-v2.0-c | yes | no | pooling type `RANK` attaches a classification head (`include/llama.h`:184, 615); not established for this model | not established |
| qwen3.5:9b | no | yes | `qwen35` registered | `qwen3_5.py` in mlx-lm v0.32.2 |
| ministral-3:14b | no | yes | `mistral3` registered | `ministral3.py` and `mistral3.py` in mlx-lm v0.32.2 |

inference: for the active embedder and for the two token-label models, ONNX Runtime on the CPU may turn out to be the only competitor.

**Versions.** The spec asks for ONNX Runtime and Ollama as ax-k2-1 runs them and for versions current at the date of each comparison. We read the two together as: the first two stay at ax-k2-1's versions, the other two are taken current.

| Project | Version for the baseline | Installed today | Latest published, read 2026-11-09 |
|---|---|---|---|
| ONNX Runtime | 1.25.0 through `yalue/onnxruntime_go` v1.28.0, tokenizers through `daulet/tokenizers` v1.27.0 | In ax-k2-1's tree, as part (a) shows. The system Python holds `onnxruntime` 1.24.4, which is not used | 1.31.1 (2026-10-26) |
| Ollama | 0.40.0 | 0.40.0, binary and running server (`ollama --version`, `/api/version`) | v0.40.15 (2026-11-03) |
| llama.cpp | Release `v0.9.0`, commit `cd959bae99ff4bed22bef2604f45241c09bbb8c8` (2026-11-04), or what is current on the day step 14 runs | not installed | the same |
| MLX | `mlx` 0.32.4, `mlx-lm` 0.32.2, `mlx-embeddings` 0.1.0 in `bench/.venv` | `mlx` 0.31.2 and `mlx-lm` 0.31.3 in the system Python; `mlx-embeddings` not installed | `mlx` 0.32.4 (2026-10-14), `mlx-lm` 0.32.2 (2026-10-16), `mlx-embeddings` 0.1.0 (2026-03-24, GPL v3) |

**ONNX Runtime: invocation and settings.** The Go program of plan step 12, one process, model loaded once. Per text: tokenise with the tokenizer file ax-k2-1 uses, build `int64` tensors of shape `[1, seq]`, one `Run`, post-process in Go. Session options: none. Threads: the runtime's default. Tokenizer handling as ax-k2-1: truncation removed from the file, padding left as the file has it (ax:`codebase/go/pkg/rag/tokenizer.go`:88-104). Per group: embedders add the role prefix, pool as the model prescribes and normalise; the token-label models wrap each text in the two special tokens with an all-ones mask, whose element type follows the graph's declaration (ax:`codebase/go/pkg/satchunk/sat_onnx.go`:201-219); the classifier builds the pair and caches the token ids of each distinct hypothesis, as ax-k2-1 encodes its hypotheses once at load (ax:`codebase/go/pkg/exclusion/nli/classifier.go`:140-155).

Model files, read in place from ax:`codebase/go/models/` unless noted. Sizes in bytes; hashes computed on 2026-11-09.

| Model | File | Size | SHA-256 |
|---|---|---|---|
| snowflake-arctic-embed-m-v2.0 | `snowflake-arctic-embed-m-v2.0.onnx`, equal to the publisher's `onnx/model_int8.onnx` at `95c27414` | 310 916 060 | `03d923bb1850ebdccb068e2f3abd8aa43fe81c50d07d037ef103fe3d0fb78e3b` |
| all-MiniLM-L6-v2 | `all-MiniLM-L6-v2.onnx`, equal to `onnx/model_quantized.onnx` of `Xenova/all-MiniLM-L6-v2` | 22 972 370 | `afdb6f1a0e45b715d0bb9b11772f032c399babd23bfc31fed1c170afc848bdb1` |
| bge-small-en-v1.5 | **Open.** Configured: `onnx/model_int8.onnx` of `Xenova/bge-small-en-v1.5` at `ea104dac`, not on disk. On disk: `bge-small-en-v1.5.onnx`, which is that repository's fp32 `onnx/model.onnx` | 33 760 831 configured; 133 093 490 on disk | `bf64d05457cb391fa88d045faf5927a15ea36d96228ddf23ea970087afdc1197` configured; `828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35` on disk |
| multilingual-e5-base | `onnx/model_int8.onnx` of `Xenova/multilingual-e5-base` at `1ec92430`, not on disk, fetched in step 7 | 278 184 162 | `9ddfd8b45086dabc59a7e1bb00463225dace8954962418b240840f2153bc87da` |
| sat-3l-sm | `sat-3l-sm-int8.onnx`, built by ax-k2-1, not a published file | 214 761 344 | `205c038f1a5257090a9cdfb6e56c62aee0a82c6d1717345dedfe0efe3d0e910b` |
| xlm-roberta-base-mapa_coarse-ner | `ner-xlm-roberta-base-mapa-int8.onnx`, built by ax-k2-1; hash equals the one its configuration records | 278 390 159 | `9e79b2090a79d5ff1bae1b25148742aa2d231d65b86ac3c4a8d78d6ceb2077c1` |
| bge-m3-zeroshot-v2.0-c | `exclusion-nli-bge-m3-zeroshot-v2.0-c-int8.onnx`, built by ax-k2-1 | 570 162 810 | `c486a0e9129c772fa3282928e8154f3b931a09eda051e4446c06b380fc19e9b6` |

Tokenizer files in the same directory: `tokenizer-snowflake-arctic-embed-m-v2.0.json` (`f1cc44ad7faaeec47241864835473fd5403f2da94673f3f764a77ebcb0a803ec`), `tokenizer.json` for all-MiniLM-L6-v2 (`da0e79933b9ed51798a3ae27893d3c5fa4a201126cef75586296df9b4d2c62a0`), `xlm-roberta-base-tokenizer.json` for sat-3l-sm and the named-entity model (`a898ea75433890f6610f4e470b8ebeb0c21dce5c8dd61f892eb09eb5919d2e2c`), `tokenizer-bge-m3-zeroshot-v2.0-c.json` (`6710678b12670bc442b99edc952c4d996ae309a7020c1fa0096dd245c2faf790`). The tokenizer files of bge-small-en-v1.5 and multilingual-e5-base are not on disk; their URLs are in ax:`codebase/config/task-model-mapping.yaml`:176-192.

**Ollama: invocation and settings.** `POST http://127.0.0.1:11434/v1/chat/completions`, not streamed, with exactly the fields ax-k2-1 sends: `model`, `messages`, `max_tokens`, `temperature` 0, `reasoning_effort` `none`, and no `response_format` under the plan's proposal. Server setting: `OLLAMA_CONTEXT_LENGTH=32768` and nothing else, the class ax-k2-1 keeps on this machine. Each request's prompt plus `max_tokens` is under 12 500 tokens and fits that context. The class sets no `OLLAMA_MAX_LOADED_MODELS`, and ax-k2-1 measured that the two models were never resident together (ax:`codebase/config/llm-class-examples/local-32gb.yaml`:35-48, 126-127), so each model's session loads its own model.

| Tag | ID from `ollama list` | What `ollama show` and the local manifest report |
|---|---|---|
| `ministral-3:14b` | `129e04c05b56` | Q4_K_M, runner `llamacpp`; the tag holds two variants, `llamacpp:sha256:129e04c05b56` and `ggml:sha256:ea48518bc8c1`. The `llamacpp` variant's model blob begins `sha256:ed0048213f900d87c8ce` (8 236 880 608 bytes), its projector blob `sha256:595dcf01520fa2ee9b7e`. Default parameter `temperature 0.15` |
| `qwen3.5:9b` | `d63f830f28d5` | nvfp4, runner `mlx`, format `safetensors`; the manifest lists 788 layers, one blob per tensor; thinking defaults to on |

The harness records, per session, the output of `ollama show` for the tag, the runner `ollama ps` names, `size` and `size_vram` from `/api/ps`, and per request `usage.prompt_tokens_details.cached_tokens`, which Ollama's endpoint reports on every answer (ax:`codebase/go/pkg/ai/openai_wire.go`:200-210). The server's prompt cache stays on, because ax-k2-1 runs with it; the request design keeps consecutive requests from sharing more than the system message.

**llama.cpp: invocation and settings.** The in-process runner of plan step 14 against `include/llama.h`, built in release mode with Metal, all layers on the GPU. Model files are converted from the originals with the project's own converter at the same commit, whose output types are `f32`, `f16`, `bf16` and `q8_0` (`convert_hf_to_gguf.py`:60). For the generative models the ladder of plan step 15 adds the project's quantiser for the 8-bit and 4-bit rungs, and the model file Ollama uses for the 14B model is loaded directly from its blob. Embedders run with the pooling type the model prescribes (`LLAMA_POOLING_TYPE_MEAN`, `_CLS`, `_LAST`, `include/llama.h`:179-184) and are normalised by the runner. All texts of a request go into the runner in one call.

Candidate settings, of which the fastest that passes closeness is chosen: output type `f32` or `f16` for the encoders; the batch layout (the whole request as one multi-sequence batch, or sub-batches sorted by length); the number of sequences per batch. The generative ladder is the plan's.

**MLX: invocation and settings.** Encoders through `mlx_embeddings.load` in process on the GPU; generative models through `mlx_lm.load` and `generate_step`. The adapter takes the pooling the model prescribes from the last hidden state, because the package's ready-made text embedding uses mean pooling for the BERT and XLM-RoBERTa families (`README.md` of mlx-embeddings, line 130). Candidates: the published precision or 16-bit floats for the encoders; the whole request padded to its longest text, or length-sorted sub-batches. The generative ladder is the plan's, built with `mlx_lm.convert`.

**Choosing the configuration of llama.cpp and MLX.** Per model: run every candidate on the closeness check set (part e); discard those that fail; time each survivor on the frozen request set with one warm-up and three runs; take the lowest median into the full protocol. The candidates, their closeness figures and their screening times are recorded.

**The session.** These points complete the spec's protocol where the harness needs a rule.

- Requests are issued one after another, never concurrently; ax-k2-1 serialises its calls.
- A round runs every participating project once. The starting project rotates from round to round, so that no project always runs first or last.
- Every project stays loaded for the whole session when the sum of the peak memory figures from the warm-up run is at most 48 GiB. inference: the bf16 rungs of the 14B model, at 26 GiB each, exceed that when three projects hold them at once. In that case each round loads a project, sends the first request once untimed, takes the timed run and unloads the project; the record names the mode.
- Before a session the harness checks AC power, a one-minute load average under 1.0 and an idle GPU reading under 5 percent. The two thresholds are our choice.
- Figures that do not decide are taken after the ten rounds: for encoders the first text of each request as a single call, median reported; for the generative models one streamed pass, time to the first non-empty piece per request, median reported; loading time once per project per session.

### (e) Measuring closeness

**Reference.** The records of plan steps 10 and 11: the publisher's reference implementation with the weights as published. For the encoders we propose computing in 32-bit floats on the CPU, which widens 16-bit weights exactly and is repeatable; for the generative models the published 16-bit precision, as the plan states. The reference applies the same prefixes and limits as b.1.

**Check sets.** Step 9 authors them; the sizes below are what the thresholds need to be resolvable, and the texts come from D5 and, for the scripts D5 lacks, from the sources of part (g).

| Result kind | Minimum size | Reason |
|---|---|---|
| Embeddings | 200 texts per model, from 4 tokens up to the model's limit, plus one text over the limit | The criterion holds per text |
| Token labels | 20 000 tokens per model in texts of at most 510 tokens, plus one longer text | 99.9 percent leaves 20 differing tokens |
| Pair labels | 1 000 pairs | 99.5 percent leaves 5 differing pairs |
| Generated text | 16 prompts per model with 256 continuation tokens each, 4 096 positions; 12 prompts of 64 to 512 tokens and 4 at the request-set sizes | One position is 0.024 percent |

**Procedure per comparison configuration.**

1. Run the configuration on the model's check set through the same adapter that is timed, and store its raw results.
2. **Embeddings:** cosine similarity with the reference vector per text. Record the minimum, the first percentile and the mean, and whether every text reaches 0.999.
3. **Token labels:** the label of a token is the argmax over the label scores for the named-entity model and `sigmoid(score) > 0.25` for sat-3l-sm, the default of the reference code for this model (`wtpsplit/__init__.py`:1218-1234) and ax-k2-1's threshold. Labels are compared by token index where the configuration's token ids equal the reference ids. A text whose ids differ counts with all its tokens as differing and is listed. Record the share of identical labels.
4. **Pair labels:** share of pairs with the identical label, and the mean absolute difference of the class probabilities over pairs and classes.
5. **The text over the limit** is reported apart from the shares: shortened, refused or failed. ax-k2-1's embedder refuses it.
6. Write one closeness record per configuration with the figures, the check-set hash, the reference record's hash and, for ONNX Runtime and Ollama, the note that the configuration is taken as ax-k2-1 runs it whatever the figure.

**Generated text: a measurement without a verdict.** For each check prompt the reference record holds the original's own continuation at temperature 0 and, at every position of it, the original's most likely token and five highest scores. The configuration is fed the reference prompt's token ids followed by the continuation and yields its most likely token at every position. Recorded per model and configuration:

- the share of positions where the configuration's most likely token equals the original's;
- the share where it is among the original's five highest;
- per prompt, the first position that differs.

No threshold is applied and no configuration is called passing or failing.

| Project | How the scores are read |
|---|---|
| llama.cpp | The runner decodes prompt and continuation with scores requested at every position and reads them with `llama_get_logits_ith` (`include/llama.h`:1148). The same runner loads the blob Ollama uses for the 14B model |
| MLX | inference: one forward pass of the loaded model over prompt and continuation returns the scores of every position; step 17 establishes it |
| Ollama | Not through the endpoint ax-k2-1 uses, as plan step 13 records. Its files are measured in the two projects above |

One gap is visible already. Ollama stores the 9B model as 788 tensor blobs in the nvfp4 format, and the analysis lists MLX's quantisation modes as group-wise affine, `mxfp4` and `mxfp8` (`261109-1311-prior-art-and-rust-sme-status.md`, A.1, component 3). inference: mlx-lm may be unable to load that model, in which case the agreement share of the configuration ax-k2-1 runs for the 9B model cannot be measured, and the spec's proposed bar for generated text has no figure for that model.

### (f) Reading GPU use and peak memory

All three readings work without `sudo` on the reference machine; each was tried on 2026-11-09.

| Quantity | Reading | Tried |
|---|---|---|
| GPU time of one process | `ioreg -r -c AGXDeviceUserClient -l -w 0` lists one entry per open GPU connection with `"IOUserClientCreator" = "pid <n>, <name>"` and `"AppUsage"`, an array whose entries carry `"accumulatedGPUTime"`. The harness sums the values of all entries of a process identifier | 27 entries with the field; the window server's largest value was 1 530 101 001 250. inference: the unit is nanoseconds; step 4 confirms it against a known load |
| GPU use system-wide | `ioreg -r -d 1 -w 0 -c IOAccelerator`, dictionary `"PerformanceStatistics"` with `"Device Utilization %"`, `"In use system memory"` and `"Alloc system memory"` | read; class `AGXAcceleratorG14X` |
| Peak memory of a process | `proc_pid_rusage(pid, RUSAGE_INFO_V4, …)` from `/usr/lib/libproc.dylib`, field `ri_lifetime_max_phys_footprint`; callable through `ctypes` for the own process and for another process of the same user | 208 MiB for a probe that had touched 200 MiB; a valid reading for the running `ollama serve` |
| Peak resident size | `ru_maxrss` from `wait4` for a child of the harness, in bytes on macOS; `ri_resident_size` read between runs for a process the harness did not start | `ru_maxrss` 214 MiB in the same probe; `/usr/bin/time -l` prints both figures |

**Procedure.**

- **GPU time.** Read the process's accumulated GPU time after the warm-up run and after the last timed run, both while the process lives, since the entry disappears with the process. The record carries the difference and its ratio to the summed wall time of the ten runs. A difference above zero is the evidence C2 and C3 ask for. Nothing is sampled inside a timed run.
- **System-wide use** is sampled once per second during the warm-up run only and recorded as mean and maximum.
- **Which process.** The harness's own child for ONNX Runtime, llama.cpp, MLX and asima. For Ollama the runner process, a child of `ollama serve`, found through the server's process identifier.
- **Peak memory.** Read `ri_lifetime_max_phys_footprint` after the last timed run. Record the peak resident size beside it.

The two memory figures answer different questions. The footprint counts memory the process dirtied. inference: it includes GPU allocations on a machine with unified memory and leaves out clean pages of memory-mapped weight files, which the resident size includes. A runtime that maps its weights, as asima and llama.cpp do, therefore shows a low footprint and a high resident size. Step 4 should verify both statements with a buffer of known size. We recommend recording both and holding the larger against the 12 GiB and 5 GiB budgets of C8; the choice is listed under `## Open Questions`.

### (g) Sources and licences of the texts

Every text of every request set comes from the five acts of b.0, fetched from EUR-Lex. No content of ax-k2-1 is copied: not a prompt, not a fixture text, not a hypothesis, not a heading. The instruction texts, system messages and hypotheses in b.4 to b.6 were written for this report.

| Source | Terms, as read | Where |
|---|---|---|
| EUR-Lex, legal acts D1 to D5 in English and German | "The Commission's document reuse policy is based on Decision 2011/833/EU. Unless otherwise specified, you can re-use the legal documents published in EUR-Lex for commercial or non-commercial purposes." | `https://eur-lex.europa.eu/content/legal-notice/legal-notice.html`, section "Copyright notice", read 2026-11-09 |

The notice names special conditions for some documents, such as the International Accounting Standards; none of the five acts is of that kind. We did not read Decision 2011/833/EU itself. Each `STATEMENT.md` and `bench/checksets/SOURCES.md` carries the line `Source: EUR-Lex, © European Union, https://eur-lex.europa.eu, CELEX <number>, <language>, fetched <date>; text extracted and cut into units, otherwise unchanged.`

The tokenizer check set of step 9 needs the 24 scripts ax-k2-1 declares, and EUR-Lex supplies Latin, Greek and Cyrillic only. The page of the "UDHR in Unicode" project states that the Unicode Consortium stopped hosting it in January 2024 and gives no terms for the texts (`https://www.unicode.org/udhr/`), so we do not name it as a source. We recommend that the data author writes the short strings for the remaining scripts, which carries no licence at all. That choice belongs to step 9 and is listed under `## Open Questions`.

### Design under the three open points

The design above follows the plan's proposal on each point. The table states what changes under the other answer.

| Point | Designed under | What changes under the other answer |
|---|---|---|
| 1. Response schema for the 14B set | No project receives a schema. The user message asks for a JSON object in words. Each `STATEMENT.md` of the 14B set records the deviation: ax-k2-1 sends `response_format` with a strict JSON schema on populate | Each 14B line gains a `response_schema` field with the schema of the 24-field object, and the data format, the harness reader and every adapter gain the field. Ollama receives it as ax-k2-1 sends it. llama.cpp needs its grammar route, and MLX has no constrained decoding of its own (inference), so it may drop out for this model. asima would need constrained output, which the spec puts out of scope, so the spec changes. The token rule of part (c) stays, and an answer cut at 857 tokens is then an incomplete JSON object, which is acceptable for timing only. The 9B set does not change. Blocks step 8 |
| 2. Text sources | Public texts only | The generative sets could be ax-k2-1's two measured fixtures, and the encoder sets chunks of the fixture project's documents, which is closer to the workload. Counts, lengths, roles and the token rule stay. b.0, b.5, b.6 and part (g) are rewritten. The fixture files carry real names by their own metadata ("Cover names are NOT applied"), so customer-like text would enter this repository. Blocks step 8 |
| 3a. Reference for `ministral-3:14b` is the `-BF16` repository | Tokenizer, template and reference results from `mistralai/Ministral-3-14B-Instruct-2512-BF16` | With the repository ax-k2-1's configuration cites as reference, the original would be the publisher's 8-bit float file (15.7 GB in one file by the published file list). The request set keeps its shape; its token counts must be retaken, because the two repositories' `tokenizer.json` files differ in size and hash while their `tekken.json` is identical. Every closeness figure of the model changes. Blocks steps 5, 7, 8 and 11 |
| 3b. sat-3l-sm uses the base model's tokenizer | `tokenizer.json` of `FacebookAI/xlm-roberta-base` | No other answer is available in practice: the model repository publishes no tokenizer, and the reference code loads `facebookAI/xlm-roberta-base` by default (`wtpsplit/__init__.py`:647). A "no" would meet the spec's stop condition "No usable original". Blocks steps 5, 8 and 10 |
| 3c. ONNX Runtime and Ollama take part only for ax-k2-1's models | Seven models for ONNX Runtime, two for Ollama | With "every model they can run", ONNX Runtime needs ONNX files for bge-m3 and Qwen3-Embedding-0.6B and Ollama needs embedding models pulled, both downloads that need approval. Steps 12 and 13 grow by those adapters and part (d) by those rows. No request set changes. Blocks steps 5, 12 and 13 |

### Disagreements and defects

Where plan and spec disagree the spec governs. Items 1 to 5 are disagreements between the plan and ax-k2-1 or the spec; items 6 to 13 are gaps this step found. No issue file was written, because this step may write its report only.

| # | Finding | Evidence | Consequence in this design | Blocks |
|---|---|---|---|---|
| 1 | Plan step 12 says the ONNX Runtime runner uses "no padding". ax-k2-1 keeps the padding of the bundled tokenizer file, and that file pads all-MiniLM-L6-v2 to 128 tokens | ax:`codebase/go/pkg/rag/tokenizer.go`:54-60; probe of `tokenizer.json` | The runner keeps each file's padding, as the spec's "as ax-k2-1 runs them" requires | 12 |
| 2 | The plan's workload table says "at most 512 tokens" for the embedder. ax-k2-1 refuses a longer text and embeds chunks of at most 256 tokens | ax:`codebase/go/pkg/rag/embedder.go`:346-358; ax:`codebase/go/cmd/unite/main.go`:2169 | Embedder texts are at most 256 tokens | 8 |
| 3 | The plan cites `local-16gb.yaml`. On the reference machine ax-k2-1 keeps `local-32gb` | ax:`codebase/go/pkg/modelconfig/llm_routes.go`:54 | Ollama runs with `OLLAMA_CONTEXT_LENGTH=32768` only | 13 |
| 4 | The plan's model table says of snowflake-arctic-embed-m-v2.0 "vector cut to 256". The published pooling yields 768 dimensions, 256 is an optional shortening (`"matryoshka_dimensions": [256]`), and ax-k2-1 uses 768 | `1_Pooling/config.json` and `config.json` at `95c27414`; ax:`codebase/config/task-model-mapping.yaml`:152 | Timed runs and closeness use 768 dimensions; the cut is a feature test of C2 | 5, 10 |
| 5 | The spec asks for ONNX Runtime and Ollama "as ax-k2-1 runs them today" and for "comparison-project versions current at the date of each comparison" | spec, `## Measurement protocol` step 4 and `## User Decisions Pending` item 6 | Read as in part (d): ax-k2-1's versions for the first two, current versions for the other two | 12, 13, 44 |
| 6 | "The model files ax-k2-1 uses" is not settled for bge-small-en-v1.5: the configuration names the int8 file, the file on disk is the fp32 export | hashes in part (d) | Left open; we recommend the configured int8 file, fetched at its pinned revision | 5, 7, 12 |
| 7 | "The models ax-k2-1 runs through ONNX Runtime" can mean the one active embedder or the four configured ones | ax:`Makefile`:2864, 2909-2958 | The four configured ones, as plan step 7 already assumes | 5, 12 |
| 8 | Step 8 lists steps 1 and 4 as its dependencies, but its lengths are counted with each model's tokenizer and chat template, which step 7 fetches. Its file list also has no place for the extraction tool that cuts about 1 456 texts per embedder out of the sources | b.0 | Step 8 runs after step 7 has delivered the tokenizer and template files; the orchestrator decides where the extraction tool lives and who writes it | 8 |
| 9 | The plan's outline of asima's C interface has no option to continue past the end token and no accessor for the number of generated tokens or the stop cause | plan, `## API Changes` | Part (c) names both as requirements on step 53 | 53, 56 |
| 10 | The tag `ministral-3:14b` holds two variants for two runners. A record that names only the tag does not say which file ran | `ollama show`, local manifest | The record carries the runner and the variant's digest | 13 |
| 11 | Ollama's 9B model may not be loadable by mlx-lm, so its agreement share may be unmeasurable | part (e) | Reported in step 19 and put to the user in step 25 with the decision on closeness | 17, 25 |
| 12 | With all projects loaded at once, the 16-bit rungs of the 14B model exceed the machine's memory | part (d), the session | The harness needs the second session mode | 4, 18 |
| 13 | The data format has no field that tells the harness that `role` is absent on label lines, and its `max_tokens` example is 0 | plan, `## Data Structures` | b.0 fixes both; the harness reader of step 4 follows b.0 | 4 |

Two plan assumptions are settled by the probes of this step: GPU time per process is readable without `sudo` (part f), and ax-k2-1 ships ONNX Runtime 1.25.0 (part a). The size of the int8 file for multilingual-e5-base, which plan step 7 left open, is 278 184 162 bytes.

## Implications

The request sets can be authored from public text alone, and the supply suffices: the tightest set, that of an English-only embedder, draws about 190 000 of roughly 320 000 available English tokens (inference from the counts in b.0 and b.1). Step 8 is therefore not limited by sources. It is limited by tooling, since every length is defined in a model's own tokens.

The baseline will probably be thin for three models. For the active embedder and the two token-label models the published sources show no ready route in llama.cpp or MLX, which would leave ONNX Runtime with int8 files on the CPU as the single competitor. The spec accepts that, and it matters for how the encoder part's result will read: a lead over a CPU project running compressed files is a different statement from a lead over a GPU project.

The token rule holds by construction for three projects and by request design for Ollama. If Ollama ends an answer early in spite of the design, the comparison for that model has no clean figure, and the remedy is a request that asks for still more text. Such a change is a new request set under the spec, so the first Ollama run of step 13 is the moment to find out, before step 18.

The closeness bar the spec proposes for generated text rests on measuring the files Ollama runs. Measuring them looks feasible for the 14B model, whose file the manifest declares as GGUF for a llama.cpp runner, and is uncertain for the 9B model.

## Recommendations

1. **Orchestrator:** put the three open points and items 6 and 7 of `### Disagreements and defects` to the user before step 8; the table under `### Design under the three open points` holds what each answer changes.
2. **Orchestrator:** run step 8 after step 7, and settle where the extraction tool of step 8 lives (item 8).
3. **code-implementer, step 4:** build the request reader to b.0, the two session modes of part (d), and the three readers of part (f); confirm the unit of `accumulatedGPUTime` and what the memory footprint includes.
4. **data-implementer, step 5:** take prefixes, limits, hashes and Ollama digests from parts (b) and (d); record 768 dimensions for the active embedder.
5. **data-implementer, step 8:** author the sets to b.0 through b.7; no further question should be needed once the open points are answered.
6. **data-implementer, step 9:** size the check sets as part (e) states and draw them from D5.
7. **code-implementer, steps 12 to 17:** follow part (d) per project and part (c) for the token rule; in step 13, send both generative request sets once and report whether every request ends on the limit.
8. **implementation-planner or orchestrator:** carry item 9 into step 53.

## Filed Issues

None. This step's dispatch limits writing to this report; the thirteen findings above are named for the orchestrator to file or route.

## Sources

**Workbench records:** `261109-1644-plan-apple-silicon-inference-runtime-v1.md`; `261109-1521-spec-apple-silicon-inference-runtime-v1.md`; `261109-1311-prior-art-and-rust-sme-status.md`; `261109-1644-two-models-publish-no-safetensors-does-version-1-read-pytorch-checkpoints-or-drop-them.md`; `261109-1644-which-language-is-the-runtime-written-in-now-that-third-party-packages-are-excluded.md`; `261109-1629-apple-silicon-inference-runtime-v1.md`.

**ax-k2-1 at `a3c49958`,** paths under `/projects/productive/F03_digital-leadership/ax-k2-1`: `codebase/config/task-model-mapping.yaml`; `codebase/config/llm-routes.yaml`; `codebase/config/llm-class.yaml`; `codebase/config/llm-class-examples/local-16gb.yaml`, `local-32gb.yaml`, `customer-hosted.yaml`; `codebase/go/go.mod`; `codebase/go/pkg/rag/embedder.go`, `tokenizer.go`, `model.go`, `primitive.go`; `codebase/go/pkg/satchunk/sat_onnx.go`, `encode.go`, `satchunk.go`; `codebase/go/pkg/pseudonym/onnxrec/recogniser.go`; `codebase/go/pkg/exclusion/nli/classifier.go`; `codebase/go/pkg/onnxlib/env.go`, `onnxlib.go`; `codebase/go/pkg/ai/openai_compatible.go`, `openai_wire.go`, `llm.go`; `codebase/go/pkg/modelconfig/llm_routes.go`; `codebase/go/pkg/catalog/builder.go`; `codebase/go/cmd/unite/main.go`; `Makefile`; `codebase/go/models/` (file sizes, hashes, tokenizer heads); `codebase/go/lib/onnxruntime_arm64.dylib` (hash, `otool -L`); `research/261004-local-llm-candidates/README.md` and the `meta.json` and `fixture.json` of its three fixtures.

**Local probes, 2026-11-09:** `ollama --version` (0.40.0); `ollama list`; `ollama show ministral-3:14b`; `ollama show qwen3.5:9b`; `curl http://127.0.0.1:11434/api/version`; manifests under `~/.ollama/models/manifests/registry.ollama.ai/library/`; `ioreg` as quoted in part (f); `proc_pid_rusage` through Python `ctypes`; `/usr/bin/time -l true`; `importlib.metadata` versions in Python 3.11.8; token counts of the fetched EUR-Lex pages with `tokenizers` 0.22.2 and ax-k2-1's tokenizer files.

**Published sources, read 2026-11-09:**

- PyPI metadata: `https://pypi.org/pypi/<name>/json` for `mlx`, `mlx-lm`, `mlx-embeddings`, `onnxruntime`, `wtpsplit`.
- GitHub releases: `https://api.github.com/repos/ggml-org/llama.cpp/releases/latest` and the tag object of `v0.9.0`; `https://api.github.com/repos/ollama/ollama/releases/latest`; `https://api.github.com/repos/microsoft/onnxruntime/releases/latest`.
- llama.cpp at `cd959bae99ff4bed22bef2604f45241c09bbb8c8`: `include/llama.h`, `src/llama-arch.cpp`, `tools/server/README.md`, `convert_hf_to_gguf.py`.
- mlx-lm v0.32.2: `mlx_lm/generate.py`; directory listing of `mlx_lm/models`.
- mlx-embeddings, default branch: `README.md`; directory listing of `mlx_embeddings/models`.
- wtpsplit, default branch: `wtpsplit/__init__.py`, `wtpsplit/extract.py`.
- Hugging Face file lists (`https://huggingface.co/api/models/<repository>/tree/<revision>`) for `Xenova/bge-small-en-v1.5`, `Xenova/all-MiniLM-L6-v2`, `Snowflake/snowflake-arctic-embed-m-v2.0`, `Xenova/multilingual-e5-base`, `segment-any-text/sat-3l-sm`, `mistralai/Ministral-3-14B-Instruct-2512-BF16`, `mistralai/Ministral-3-14B-Instruct-2512`, `Qwen/Qwen3.5-9B`.
- Hugging Face configuration files: `config.json`, `config_sentence_transformers.json`, `1_Pooling/config.json` of `Snowflake/snowflake-arctic-embed-m-v2.0` and `Qwen/Qwen3-Embedding-0.6B`; `config.json` of `segment-any-text/sat-3l-sm`; `sentence_bert_config.json` of `sentence-transformers/all-MiniLM-L6-v2`, `BAAI/bge-small-en-v1.5`, `intfloat/multilingual-e5-base`, `BAAI/bge-m3`; `chat_template.jinja` of `Qwen/Qwen3.5-9B` and of `mistralai/Ministral-3-14B-Instruct-2512-BF16`.
- EUR-Lex: the legal notice, `https://eur-lex.europa.eu/content/legal-notice/legal-notice.html`; the ten document pages of b.0.
- `https://www.unicode.org/udhr/`.

## Open Questions

For the user, already open in the plan:

- [ ] Response schema for the 14B model's request set. Designed without a schema.
- [ ] Text sources. Designed on public texts only.
- [ ] The three readings: the `-BF16` repository as reference, the base model's tokenizer for sat-3l-sm, participation of ONNX Runtime and Ollama.

For the user, new from this step:

- [ ] bge-small-en-v1.5 under ONNX Runtime: the int8 file the configuration names, or the fp32 file that lies on disk in ax-k2-1? We recommend the configured int8 file.
- [ ] Do the three embedders that ax-k2-1 configures but does not build today count as models it runs through ONNX Runtime? Designed as yes.
- [ ] Which memory reading is held against the budgets of C8: the peak footprint, the peak resident size, or the larger? We recommend the larger.
- [ ] Ollama stays at 0.40.0 for the baseline although 0.40.15 is published. Confirm, or approve an update.

Not established by this step:

- [ ] Whether llama.cpp and MLX can run each encoder model; steps 14 and 16.
- [ ] Whether Ollama ends every request of the two generative sets on the limit; first run of step 13.
- [ ] Whether mlx-lm can load Ollama's nvfp4 tensors for the 9B model; step 17.
- [ ] The unit of `accumulatedGPUTime` and what the memory footprint counts on this machine; step 4.
- [ ] The realised token-length histograms of the request sets; step 8 records them.
- [ ] The source of the check-set texts in the scripts EUR-Lex lacks; step 9.

## Addendum of 2026-11-13 to `### (d)`: the token-label call shape, two facts the body does not state

Appended by the fifth revision of the plan `261109-1644-plan-apple-silicon-inference-runtime-v1.md`, for items 3 and 4 of issue `261110-1140-step-12-found-the-machine-check-refuses-under-ordinary-load-and-three-gaps-in-the-plan-and-analysis-text.md`. The body above is the report as the plan was revised against on 2026-11-09 and is not rewritten; `### (a)` and `### (d)` describe one window geometry for both token-label models, and the ONNX Runtime runner of step 12 had to settle two settings they leave open. Both were read from ax-k2-1 at the step and stand, with their citations, once in `bench/harness/adapters/ort.py` (`TOKEN_LABEL_SETTINGS`), from where the MLX adapter (step 16) and asima's adapter (step 37) import them, so that the three projects run the same windows and their figures compare.

1. **The special positions.** The reference record of the named-entity model (step 10) lists ids and labels with the two special positions, the first and the last row of each window; ax-k2-1 drops those two rows. A runner emits them with the labels the model gives its own first and last rows (`--special-positions keep`), because a text whose ids lack them would count as "ids differ" against the reference under point 3 of `### (e)`; for sat-3l-sm it emits the ids without special tokens, as wtpsplit does (`drop`).
2. **The last window.** ax-k2-1's two token-label packages differ here: the sentence splitter pulls the last window back so that it holds a full body of 510 tokens (`--last-window full`), the recogniser runs the remainder as a shorter window (`remainder`). A runner mirrors each.

The request sets of b.2 and b.3 keep every text at or under 510 tokens, so no timed request is windowed and neither setting changes a timed figure; both bear on the closeness check sets, whose one longer text per token-label model is windowed, and on asima's own interface, which carries the two settings as caller options because the model files carry none of them (`docs/interface.md`, `asima_label_options`).
