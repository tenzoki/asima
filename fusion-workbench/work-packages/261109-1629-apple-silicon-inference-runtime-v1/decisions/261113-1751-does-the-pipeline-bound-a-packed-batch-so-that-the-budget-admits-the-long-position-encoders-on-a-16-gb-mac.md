# Does the pipeline bound a packed batch, so that the corrected memory budget admits the long-position encoders on a 16 GB Mac?

---
**Domain:** code
**Filed by:** code-implementer, Kai Stalmann <ks@qantr.com>
**Cross-references:** 261109-1644-plan-apple-silicon-inference-runtime-v1.md (step 43, the budget estimate against the measured reading); 261112-1144-is-a-lead-reachable.md (option 6, the ruled reading 4.6); 261109-1521-spec-apple-silicon-inference-runtime-v1.md (C5.3, C8)

---

## Question

Step 43 found the estimate of `runtime/src/weights/budget.rs` below the measured reading on eight of the nine encoder models (it counted one sequence at the position table's length and no weight copy or table) and corrected it to what the path allocates: the weight files, the fp16 copies of the product weights, the runtime's tables, and the workspace of the largest batch the pipeline packs, `BATCH_SEQUENCES` = 16 sequences of `max_position_embeddings` tokens each in fp32 (`runtime/src/pipeline/mod.rs` `pack` cuts the sorted texts into batches of sixteen with no bound on their tokens; `workspace_for` grows the workspace to the largest batch seen). The corrected estimate is above the measured reading on every encoder model (`bench/results/memory/`). It is also what `Model::load` holds against the machine's memory, and for the models with long position tables it is far above what any request set of this project allocates: Qwen3-Embedding-0.6B is estimated at 30.14 GiB (28.03 GiB of activations for sixteen sequences of 32 768 tokens) against a measured reading of about 1.5 GiB, bge-m3 at 8.95 GiB, snowflake-arctic-embed-m-v2.0 at 7.62 GiB and bge-m3-zeroshot-v2.0-c at 7.89 GiB against readings under 4 GiB. A 16 GB Mac has 16 GiB, so `Model::load` refuses Qwen3-Embedding-0.6B there (and on a 32 GB one) with `ASIMA_ERROR_MEMORY`, while C8's 12 GiB budget, which the user ruled is judged by the measured reading, is met by every encoder model. The estimate is true (a call of sixteen texts of 32 768 tokens allocates that workspace) and the refusal follows from it, so the two cannot both stand as they are. The choice is where the bound goes, and it has to be made before step 44 changes the pipeline's batching and before step 56 states which models run on the 16 GB tier.

## Options

1. **The pipeline bounds the tokens of a packed batch** — `pack` closes a batch at a token bound as well as at sixteen sequences (a sequence longer than the bound stands alone), and the budget estimates the workspace at that bound instead of at sixteen times the position table. The bound is chosen by measurement in step 44, which owns the batching.
   - Pros: the estimate and the refusal follow the pipeline's real maximum; the long-position models are admitted on 16 GB; a batch of sixteen 32 768-token sequences, which is also the single 40-second command buffer the system ended in step 41's runs, cannot form.
   - Cons: a pipeline change, and a parameter the throughput work has to settle; a very long text still allocates its own rows.
2. **The caller names the length at load** — `asima_load_options` gains a maximum length, the estimate follows it, and a text over it is refused or shortened. The pipeline stays as it is.
   - Pros: no pipeline change; the caller who knows its texts gets the budget it needs.
   - Cons: the published interface grows; a caller who names nothing keeps the refusal; the workspace is still unbounded for a caller who names the position table.
3. **The refusal stands** — the estimate is the maximum a call may allocate, and a 16 GB Mac does not hold it for Qwen3-Embedding-0.6B; the 16 GB tier lists that model as not supported, with the figure.
   - Pros: nothing changes; the statement is honest about the worst case.
   - Cons: contradicts C8's budget verdict by the ruled reading, which admits every encoder model under 5 GiB; a model that runs in 1.5 GiB is refused for a call nobody makes.

## Constraints

The ruled reading (4.6) stays the figure held against C8. An estimate below a measured reading is a defect (plan step 43). The refusal of C5.3 has to stay on the safe side of what a call can allocate.

## Recommendation

Option 1. The budget should bound what the pipeline can allocate, and the pipeline should not allocate what no machine of the floor holds; the bound belongs to the batching, which step 44 is about to measure anyway, and the estimate follows it by one constant in `budget.rs`.

---
Answered: 261109-1629-apple-silicon-inference-runtime-v1.md, `## The user's words`, 2026-11-13 "2:2 3:1" — option 1: the pipeline closes a packed batch at a token bound as well as at sixteen sequences, the budget estimate follows that bound, and plan step 44 chooses the bound by measurement; ruled by user, Kai Stalmann <ks@qantr.com>
Implemented: commit `9df3b6d` (plan step 44, 2026-11-13) — the pipeline closes a packed batch before the sequence that would carry it over `BATCH_TOKENS = 8192` tokens, chosen by measurement over 2048, 4096 and 8192 (no frozen set's batch changes; 4096 costs one to two percent on the label sets); `runtime/src/budget.rs` estimates with max(BATCH_TOKENS, L) rows and `bench/harness/memory.py` transcribes the formula; every encoder is admitted under the 8 GiB cap (Qwen3-Embedding-0.6B 3.86 GiB, before 30.14 GiB), the memory records under `bench/results/memory/` pass `--check`.
