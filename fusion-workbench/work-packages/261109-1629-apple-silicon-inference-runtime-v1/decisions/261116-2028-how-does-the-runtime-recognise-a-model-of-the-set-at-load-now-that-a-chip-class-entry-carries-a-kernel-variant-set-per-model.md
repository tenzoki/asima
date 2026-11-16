# How does the runtime recognise a model of the set at load, now that a chip class's routing entry carries a kernel variant set per model?

---
**Domain:** code
**Filed by:** implementation-planner, Kai Stalmann <ks@qantr.com>
**Cross-references:** `261115-1226-spec-asirl-three-backend-layer-v1.md` (C8, the Apple9 variant set chosen per model; C9.1 and C9.2, one routing entry per chip class; `## Open for Planner`, the router's and the Apple9 variants' bullets); `261115-1524-what-key-does-the-router-read-a-models-backend-under-and-where-does-the-shipped-library-hold-the-routing.md` (answered "2a", option 1, the family key); `261115-1524-plan-asirl-three-backend-layer-v1.md` (steps 12 to 14); `261116-2028-plan-asirl-m2-floor-m3-machine-and-apple9-variants-v1.md` (steps 32, 34 and 36)

---

## Question

The router decided on 2026-11-15 reads a model's backend under its family, the `model_type` of `config.json`. That record named the case it cannot express: "a future member of a family whose measured members route differently has no expression in this table … an identity key has to be added at that point." The spec's revisions of 2026-11-16 bring that case in by two routes. First, the M3 class's variant set is chosen per model, and "two models that share a kernel may run different variants of it" (C8). Two models of one family can therefore need different sets, so a per-family key cannot carry them. Second, the M3 class's entries are measured on the M3 Max independently of the M2 class's, so a family whose members route alike on the M2 Max may be split on the M3 Max. The runtime is a static library that loads a directory, and the caller names no model. The question is which key, read from the directory, tells the runtime that the directory holds a given model of the set. It must be settled before the router's format (layer step 12) is built.

## Options

1. **The SHA-256 of the model's `config.json`.** The generator writes, per chip class, each member's entry under the SHA-256 that `bench/models.toml` already records for that member's `config.json`, and it refuses two members whose `config.json` hashes are equal. At load, the runtime hashes the `config.json` it parses anyway (a few kilobytes). A match takes that member's entry for the device's chip class: backend, weights and, on the M3 class, the variant set. No match makes the model one outside the set, which takes the family rule and the M2 variants, as C8 states for such a model.
   - Pros: the hash costs nothing measurable and needs no new data, because the manifest already holds it. Recognition is decided from one file, before any weight file is read. A caller who edits `config.json` gets a model outside the set, and no speed or closeness claim is made for it. That is the conservative reading of C9's "nothing about its speed or closeness is claimed". The family table stays for models outside the set, so the earlier answer stands for them.
   - Cons: two lookups, member first and family second. A member's weights swapped under an unchanged `config.json` are still recognised as the member. The cache module hashes the weights only for cached configurations, so it does not catch this either.
2. **The SHA-256 of the weight files.** Exact identity.
   - Pros: a swapped weight file is not recognised.
   - Cons: a full hash on every load: 2.2 GB for bge-m3 and 1.1 GB for multilingual-e5-base, which is the cost the earlier record avoided. The variant set would wait on a hash that the own path's f16 load otherwise never needs.
3. **A model name the caller passes in the load options.**
   - Pros: no hashing.
   - Cons: routing would rest on what the caller says rather than on the files. A wrong or missing name silently changes the backend and the variant set, which is the kind of input C9 keeps out of the decision.
4. **Keep the family key alone.**
   - Pros: no change.
   - Cons: it cannot carry a per-model variant set or a family split on one chip class, so it fails C8 as revised.

## Constraints

- C8: on the M3 class, the own path runs the Apple9 variants that ship for the loaded model, and a model outside the set runs the M2 variants. C9.1: the backend, and on the M3 class the variant set, come from the entry of the device's chip class and from nowhere else. C9.2 and 7b: the family rule outside the set. 7:1: no fallback after a failed load.
- The decision of 2026-11-15 (family key, generated table, override first) stands wherever this record does not change it.

## Recommendation

Option 1. It adds the identity key the earlier record foresaw, at the cost that record weighed for it: a hash of `config.json` rather than of the weights. The family table keeps serving models outside the set unchanged. The layer plan proceeds under this recommendation in its revised steps 12 to 14. If the user answers otherwise, those steps change before step 12 starts, and no step before 12 depends on the answer.

Answered: 261109-1629-apple-silicon-inference-runtime-v1.md, `## The user's words`, 2026-11-16 "1:1 2:1 3:1 4:1" — option 1: the SHA-256 of the model's `config.json`, member entry first, the family rule for a model outside the set; ruled by user, Kai Stalmann <ks@qantr.com>
