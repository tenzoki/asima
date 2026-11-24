# Implementation Plan: asirl version 1, the two generative models admitted by the manifest ahead of their model code (third companion of the layer plan)

**Date:** 2026-11-24
**Spec:** `261115-1226-spec-asirl-three-backend-layer-v1.md`, as revised through 2026-11-16 and approved by the user. C9.1 (the routing entries) is the criterion this step serves.
**Layer plan:** `261115-1524-plan-asirl-three-backend-layer-v1.md`, revised in place on 2026-11-24 for this step. The codec adds no step anchor to a filed plan (`unknown-step-id`). Under the user's precedent of 2026-11-16 ("1"), new steps go into a companion record, as steps 24 to 27 and 28 to 38 did. So step 39 lives here, continuing the layer's numbering, and this record is its one home. In this record a bare number is a step of this record. `L<n>` is a step of the layer plan or of its first two companions (`261116-1028-plan-asirl-quantisation-cache-and-caller-gguf-v1.md`, `261116-2028-plan-asirl-m2-floor-m3-machine-and-apple9-variants-v1.md`), and `P<n>` is a step of the parent plan `261109-1644-plan-apple-silicon-inference-runtime-v1.md`. The layer plan's `### Shape and order` states the joint order of all five records.
**Decidability:** The load-bearing question is: "may a routing entry name this backend, family, kind and weights, and can this build load it?" It is decidable from the inputs the mechanism has. Both lists are static tables in `bench/harness/manifest.py`, copied into `runtime/routing.json`. The loadable list is held equal to the runtime's predicates (`Backend::model_types`, `kinds`, `weights`), and the pending list is held disjoint from them, so each pair falls into exactly one of three answers: loadable, admitted but not yet loadable, or refused. Whether a model is one of the set is decided by its `config.json` SHA-256, which step 20 writes for the two generative models.

## Directive

Step 20 writes the routing entries of qwen3.5-9b and ministral-3-14b, both chip classes, as the user approved them. On 2026-11-24 the data-implementer found that `bench/harness/manifest.py` refuses all four entries. `BACKEND_CAPABILITIES` admits on `mlx` and `llamacpp` only the encoder kinds, the families `bert`, `xlm-roberta` and `xlm-token` (mlx) and `qwen3` (llamacpp), and only `weights = "f16"`. A routed model must also list a `sha256` for its `config.json`, which the two generative models lack (they carry only `git_oid`). Steps 21, 22 and `L25` depend on step 20, so step 20 cannot wait until the model code exists. The user ruled on 2026-11-24 ("1"): one small code step before step 20. The manifest check admits the two generative models with their weights, and the runtime refuses loading them with a "not yet supported" `Code::Unsupported` until steps 21 and 22 supply the model code. This record carries that step.

## Current State

Read in the working tree after `c46d0a9` on 2026-11-24. Where this section and a file differ, the file governs.

- `bench/harness/manifest.py`, lines 203 to 225: `BACKENDS` and `BACKEND_CAPABILITIES`, one flat list per backend (`model_types`, `kinds`, `weights`). `_check_entry` (from line 657) refuses an entry whose weights, kind or family the backend's list does not name. `_check_routing` (lines 643 to 649) refuses a routed model without a `config.json` `sha256`.
- `bench/harness/routing.py`: the generator writes `capabilities` (a copy of `BACKEND_CAPABILITIES`) and builds each family's order from the members' backend, then every other backend whose `model_types` names the family (line 130).
- `runtime/src/route.rs`: parses `capabilities`. Its test `the_embedded_table_parses_and_its_capability_list_is_the_predicates` holds the list equal to `Backend::{model_types, kinds, weights}`, and from line 426 holds every family order the generator wrote to backends admitted by the list. With a `qwen3_5` or `mistral3` family in the table, that test would fail. `choose` already returns `Code::Unsupported` when a member's backend does not serve its configuration, but its text names no plan step and does not say "not yet supported".
- `runtime/src/model/mod.rs`, lines 896 to 905: `Architecture::Mistral3` and `Architecture::Qwen3_5` return `not_yet(config, "step 50")` and `"step 52"`, the parent's dropped steps.
- The two `config.json` files, checked on 2026-11-24: `models/qwen3.5-9b/config.json` has SHA-256 `d0883072e01861ed0b2d47be3c16c36a8e81c224c7ffaa310c6558fb3f932b05` and git blob `273ce437e01baf96a07cd9eb3d5f48bac8d7c657`. `models/ministral-3-14b/config.json` has SHA-256 `b1897778395bb1795489a048ebde2e6d216eee21014ce9c18193d15f097454a6` and blob `9fb1dd07e8db656da614aa0c6328420b76f2872f`. Each blob equals the `git_oid` that `bench/models.toml` records for that file. Writing the SHA-256 values is step 20's data work.

## Approach

**Two lists per backend, one meaning each.** `BACKEND_CAPABILITIES` keeps its meaning: what this build can load, equal to the runtime's predicates, unchanged by this step. A new table `BACKEND_PENDING` names what the manifest admits ahead of the model code, keyed backend → family → `{kind, weights, lifted_by}`. It is keyed by family rather than merged into the flat lists, so admitting `nvfp4mo_mxfp8` on `mlx` does not also admit it for `bert`. An entry passes `manifest.py --check` when either the loadable list or the backend's pending entry for its family admits its kind and weights. The generator writes `pending` beside `capabilities`, and the runtime refuses a pending pair with a text naming the step that lifts it. Steps 21 and 22 each move their own entries from the pending table into the loadable list and the predicates. Once step 22 is done, the pending table is empty. One mechanism serves both the check and the runtime, and nothing is special-cased per model.

```mermaid
flowchart LR
  Manifest["bench/models.toml routing entry"] --> Check["manifest.py --check"]
  Cap["BACKEND_CAPABILITIES: loadable"] --> Check
  Pend["BACKEND_PENDING: admitted, lifted_by"] --> Check
  Check -->|passes| Gen["routing.py: capabilities and pending"]
  Gen --> Json["runtime/routing.json"]
  Json --> Route["route.rs choose"]
  Pred["Backend predicates"] --> Route
  Route -->|serves| Load["load"]
  Route -->|pending names the family| NotYet["Unsupported: not yet supported, step lifted_by"]
  Route -->|neither| Refused["Unsupported: no model code"]
```

Coherence check: the graph is a DAG. The three outcomes at `route.rs` partition the cases, because the test below holds the pending list disjoint from the predicates.

Position in the joint order (the layer plan's `### Shape and order` draws it in full): `L19` → 39 → `L20`, then `L20` → `L21`, `L22`, `L25`, and `L21`, `L22` each lift their entries.

## Implementation Steps

39. **The manifest admits the two generative models ahead of their model code, and the runtime refuses loading them as not yet supported**
    - Executor: code-implementer
    - Approval: none. The step changes the check and the runtime's refusal text, and routes nothing. The routing data is step 20's, which carries `Approval: yes`.
    - Source: the data-implementer's finding on `L20`, 2026-11-24, approved by the user; the user's ruling of 2026-11-24 ("1"); spec C9.1; the layer plan's decision 2 (the router reads a table generated from the manifest and held equal to it)
    - Files: `bench/harness/manifest.py` (its header's "Routing entries", `BACKEND_PENDING` new, `_check_entry`), `bench/harness/routing.py` (`pending` in the table; family orders from both lists), `bench/harness/tests/test_manifest.py`, `bench/harness/tests/test_routing.py`, `runtime/src/route.rs` (`pending` parsed; `choose`; the embedded-table test), `runtime/src/model/mod.rs` (`not_yet`), `runtime/routing.json` (regenerated by `make routing` from the manifest as it stands; the generative entries are step 20's)
    - Changes: **`BACKEND_PENDING`** in `manifest.py`, beside `BACKEND_CAPABILITIES`, with the three entries below. The header's "Routing entries" states the two lists' meanings. `q5_k_m` is not admitted here: it appears only in the comment of step 20's table as the 16 GB evidence, and step 22 adds it to the loadable weights when it builds that conversion.
      - `mlx.qwen3_5 = {kind: "generate", weights: ("nvfp4mo_mxfp8",), lifted_by: "L21"}`
      - `mlx.mistral3 = {kind: "generate", weights: ("q8_g64",), lifted_by: "L21"}`
      - `llamacpp.mistral3 = {kind: "generate", weights: ("q8_0",), lifted_by: "L22"}`

      **`_check_entry`** accepts an entry when the loadable list admits its family, kind and weights, or when `BACKEND_PENDING[backend][family]` names its kind and lists its weights. Otherwise the refusal names both lists. **The generator** writes `"pending": {"<backend>": {"<family>": {"kind": …, "weights": […], "lifted_by": …}}}` beside `capabilities`. A family's order is the members' backend first, then every other backend whose loadable or pending list names the family. **`route.rs`** parses `pending`. The embedded-table test keeps `capabilities` equal to the predicates, and gains three properties: no pending (backend, family) is served by the predicates; every family order is admitted by one list or the other; every `lifted_by` is non-empty. In `choose`, where the backend a member, an override or the family rule names fails `serves` and `pending` names the configuration's family for that backend, the error is `Code::Unsupported` with the text "the model path for <family> over <backend> is not yet supported by this build; the routing entry admits it, and plan step <lifted_by> brings it up". Otherwise the existing refusal stands. **`not_yet`** cites `L21` for `qwen3_5` and `L21`/`L22` for `mistral3` in place of the parent's dropped steps 50 and 52. **Tests**:
      - `test_manifest.py`: a fixture entry `mlx`/`qwen3_5`/`generate`/`nvfp4mo_mxfp8` passes; the same entry with `f16` is refused; `nvfp4mo_mxfp8` on a `bert` model is refused; `llamacpp`/`mistral3`/`q8_0` passes; `llamacpp`/`qwen3_5` is refused.
      - `test_routing.py`: `pending` is written, and a pending family's order names its backend.
      - `route.rs`: a fixture table with a pending member is refused with `Code::Unsupported` and the "not yet supported" text naming `L21`, both routed and by override.
    - Endpoint: `BACKEND_PENDING` holds exactly the three entries above. `runtime/routing.json` carries them under `pending`, and `make routing-check` is green. A load the pending list names is refused with the text above. The step leaves `bench/models.toml` unchanged.
    - Verification: `python3 -B -m bench.harness.manifest --check bench/models.toml && make routing-check && make build && make test && make lint && make bench-selftest` (the manifest as it stands still passes, because it carries no generative entry yet; the new tests are part of `make test` and `make bench-selftest`)
    - Dependencies: `L19` (its report names the backends and weights admitted here)

## Where this work stops

- Is step 39 done with its `Verification:` line passing before step 20 writes the generative entries?
- Does `BACKEND_PENDING` hold exactly the three entries of step 39, each naming the step that lifts it?
- After step 22 is done, is `BACKEND_PENDING` empty, with steps 21 and 22 each having moved their own entries into `BACKEND_CAPABILITIES` and the runtime's predicates? (Answered at the layer's closure, from steps 21 and 22.)

This record tags and releases nothing.

## Data Structures

`runtime/routing.json` gains `pending`: `{"<backend>": {"<family>": {"kind": "generate", "weights": ["…"], "lifted_by": "L21"}}}`, beside `capabilities` and `classes` as the layer plan's `## Data Structures` defines them.

## API Changes

None. The refusal is `Code::Unsupported` with a new text, through the existing load functions.

## Testing Strategy

The tests are listed in step 39's Changes. `make bench-selftest` covers the Python half and `make test` the Rust half.

## Risks & Mitigations

| Risk | Mitigation |
|---|---|
| A pending entry is never lifted, so a routed model stays unloadable | Steps 21 and 22 name the lift in their Changes, and `## Where this work stops` asks that the table be empty after step 22 |
| The pending list admits more than the approved entries | It is keyed by family with an explicit weights tuple, and `test_manifest.py` refuses `f16`, a `bert` model and `llamacpp`/`qwen3_5` |
| A step text here and its pointer in the layer plan drift apart | The pointer carries the title and the dependencies only; the text lives here alone |

## Open Questions

None.
