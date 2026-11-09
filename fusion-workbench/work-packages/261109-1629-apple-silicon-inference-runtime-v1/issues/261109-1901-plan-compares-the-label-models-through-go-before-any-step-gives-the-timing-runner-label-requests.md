The plan compares the label models through Go before any step gives the timing runner label requests
---
Step 37 of `261109-1644-plan-apple-silicon-inference-runtime-v1.md` runs `make compare` for sat-3l-sm, bge-m3-zeroshot-v2.0-c and xlm-roberta-base-mapa_coarse-ner. The spec times asima through its Go interface. The Go and C entry points for token labels and pair labels arrive only in step 42, which depends on step 37, and no step gives the timing runner label requests at all. The three interim comparisons of step 37 and the label models' share of step 44 cannot run as the plan is written.
---
**Filed by:** implementation-planner, Kai Stalmann <ks@qantr.com>

**Evidence.** All in the plan's `## Implementation Steps`, read on 2026-11-09 after the revision of that day.

- Step 31 builds the timing runner `bench/asima-go/main.go` and the adapter `bench/harness/adapters/asima.py` on "Load, embed, release". Embedding requests are all the Go package offers at that step.
- Step 37 lists `runtime/src/model/heads.rs`, `runtime/src/pipeline/label_tokens.rs` and `runtime/src/pipeline/label_pairs.rs` in its `Files:` line, and no file of the C interface, the Go package or the timing runner. Its `Verification:` line runs `make compare` for the three label models.
- Step 42 adds "Token labels and pair labels in both interfaces" and depends on steps 37 and 41. Its `Files:` line names neither the timing runner nor the adapter.
- Step 44 runs `make compare PART=encoders`, which includes the three label models.
- Step 53 names the timing runner and the adapter for generation requests since the revision. Label requests are named by no step.
- Spec `261109-1521-spec-apple-silicon-inference-runtime-v1.md`, `## Measurement protocol`, step 5: asima is timed through its Go interface.

**Why the revision did not fix it.** The revision of 2026-11-09 was limited to the findings of `261109-1831-request-sets-and-comparison-protocol.md`, and this defect is not among them. The fix moves work between steps 37 and 42.

**Proposed fix.** Step 37 gains the first cut of the label entry points in C and Go and the label requests of the timing runner and the adapter: `runtime/include/asima.h`, `runtime/src/capi/labels.rs`, `go/asima/labels.go`, `bench/asima-go/main.go`, `bench/harness/adapters/asima.py`. Step 42 then completes those entry points instead of creating them. The step numbers, the order and the clause of `## Where this work stops` on interim comparisons stay as they are.

**Needed before** step 37 starts.

**Acceptance test.** Read steps 31, 37, 42 and 44 of the plan. Every step whose `Verification:` line runs `make compare` for a label model either names the Go label entry points and the label requests of the timing runner and adapter in its own `Files:` line, or depends on a step that does.

---
Resolved: `261109-1644-plan-apple-silicon-inference-runtime-v1.md` `## Implementation Steps`, second revision of 2026-11-09. Step 37 now names the label entry points in C and Go, the timing runner and the adapter in its `Files:` line and builds their first cut; step 42 completes them, and step 31 and `## API Changes` name step 37. Step numbers, order and the clause on interim comparisons are unchanged.
