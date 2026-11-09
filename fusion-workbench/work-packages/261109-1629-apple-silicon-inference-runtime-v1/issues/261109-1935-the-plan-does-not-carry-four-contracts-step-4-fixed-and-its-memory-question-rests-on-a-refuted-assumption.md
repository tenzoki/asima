The plan does not carry four contracts step 4 fixed, and its memory question rests on a refuted assumption
---
Step 4 of `261109-1644-plan-apple-silicon-inference-runtime-v1.md` built the harness core (commit `72e3a60`) and, in doing so, fixed four contracts that later steps must follow and that the plan does not state. Its probe also showed that the proposal behind one open user question, "hold the larger of the two memory readings against the budgets of C8", can undercount. Until the plan carries these, each one lives only in the code of step 4 and in the dispatch that happens to repeat it.
---
**Filed by:** orchestrator, Kai Stalmann <ks@qantr.com>

**Evidence.** The return of the code-implementer for step 4 on 2026-11-09, checked against the committed files.

1. **Manifest format (step 5).** `bench/harness/manifest.py` requires per model the keys `dir` and `kind` (`embed`, `label_tokens`, `label_pairs`, `generate`) beyond the fields step 5 lists, refuses unknown keys, expects full 40-digit revisions, and accepts per file either `sha256` or `git_oid`. Step 5 says "SHA-256 as the publisher's file list states them". inference, stated by the executor and not checked: the publisher's file list states a SHA-256 only for large files and a git blob id for small ones, so step 5 cannot follow its own wording for every file, and step 7's `verify-models` has to check a `git_oid` entry as well.
2. **Facts file (steps 7 and 8).** For a generation set the session runner reads `facts.json` beside `requests.jsonl` and expects `{"requests": [{"id": "...", "tokens": <int>}, ...]}`. Step 7 writes the facts file and names no field.
3. **`baseline-check` (step 18).** `python3 -m bench.harness.records --check` validates one record. No file tests that every pair of model and project has ten timed runs or a "cannot run" record, which is what the `baseline-check` target promises, and step 18 lists no code file for it.
4. **Session-mode figure (steps 4 and 18).** The report `261109-1831-request-sets-and-comparison-protocol.md`, `### (d) The comparison projects` ("The session"), speaks of "the sum of the peak memory figures" without naming the figure. Step 4 takes the larger of peak footprint and resident size after the warm-up run, decided on the running sum while projects load one after another. The plan's rule in `### Rules the report of step 1 fixes for several steps` does not say so.
5. **Memory question (steps 43, 54, 55).** `bench/results/probes/readers.json`: the footprint leaves out clean pages of a mapped file (growth 131 264 bytes for a 256 MiB mapping) and the resident size did not count a GPU buffer (growth 131 072 bytes for a 512 MiB buffer). The larger of the two therefore undercounts a process that holds both, and their sum counts ordinary memory twice. Not probed: a GPU buffer created without a copy over a mapped file, which is asima's planned layout. The plan's `## Open Questions` still offers "the larger" as the proposal without this finding.

Also observed, for step 18: one reading of the idle-GPU check showed 98 percent with no harness load running and 0 percent two seconds later. The check is a single reading, as the report specifies.

**Proposed fix.** Revise the plan in place, step numbers unchanged: step 5 names the manifest keys and the two hash kinds; step 7 names the fields of `facts.json` and lets `verify-models` check both hash kinds; step 18 gains the file that implements `baseline-check`; the session rule names its figure; the open question on the memory reading states the probe's finding, and a step before step 43 probes the mapped-buffer case so the user rules on a measured basis. Whether the idle-GPU check should take more than one reading is the planner's to weigh.

**Needed before** step 7 for items 1 and 2 (their dispatches carry the contracts until then), step 18 for items 3 and 4, step 43 for item 5.

**Acceptance test.** Read steps 5, 7, 18 and the open question on the memory reading in the plan. Each of the five items above is stated there or the plan says why it is not taken.
