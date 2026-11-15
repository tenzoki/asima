# What key does the router read a model's backend under, and where does the shipped library hold the routing the manifest records?

---
**Domain:** code
**Filed by:** implementation-planner, Kai Stalmann <ks@qantr.com>
**Cross-references:** `261115-1226-spec-asirl-three-backend-layer-v1.md` (C9, `## Open for Planner`, second bullet; 3a, 3b, 7, 7b); `261115-1524-plan-asirl-three-backend-layer-v1.md` (steps 12 to 14); `261109-1644-plan-apple-silicon-inference-runtime-v1.md`

---

## Question

C9 requires three things. The manifest `bench/models.toml` carries, for every model of the set, the backend, the versions it was measured under and the session that measured it. The runtime reads the backend from there. Beyond the nine models, a model takes the path that was fastest for its family's measured members, and the path that can load it where that one cannot (7b). The runtime is a static library loaded by a caller's program from a model directory. That program never sees `bench/models.toml`, and the library has no TOML reader. Two things are therefore open: which key a loaded directory is matched under, and in what form the library carries the manifest's routing. The choice binds every later model, inside the set and outside it.

## Options

1. **The family key, a table generated from the manifest and compiled in.** A family is the `model_type` of `config.json`, the key the runtime already selects its model code by (`runtime/src/config.rs`). A generator reads the manifest's routing entries through `bench/harness/manifest.py` and writes `runtime/routing.json`, which the library embeds with `include_str!` and parses with its own JSON reader. The file holds, per family, the backends in preference order: first the backend all of the family's measured members route to, then every other backend that has model code for the family. The generator refuses when two measured members of one family route to different backends, and it names the models. At load, the router takes the caller's override where one is set. Otherwise it takes the first backend in the family's order whose capability predicate admits the parsed configuration. A load that then fails names its backend and the reason, and nothing falls back.
   - Pros: one rule serves the nine and every model outside them, so 3b and 7b are not a second mechanism beside 3a. The nine route today exactly as the manifest says: `bert` to the own path (all-MiniLM-L6-v2, bge-small-en-v1.5), `gte` to the own path (snowflake-arctic-embed-m-v2.0), `xlm-roberta` and `xlm-token` to MLX (multilingual-e5-base, bge-m3, the named-entity model, the zero-shot classifier; sat-3l-sm), and `qwen3` to llama.cpp. Routing is decided from `config.json` alone, so no weight file is hashed to route. 7b's "the one that can" is a predicate over the configuration, evaluated before any load, so it never acts as a fallback after a failure and does not collide with 7:1.
   - Cons: a future member of a family whose measured members route differently has no expression in this table. The generator then stops, and an identity key has to be added at that point. Today no family is split.
2. **An identity key per model.** Each entry is keyed by the SHA-256 of the model's `config.json` or of its weight files, with a separate family table for models outside the set.
   - Pros: the per-model entry stays per-model in the library too.
   - Cons: two mechanisms, one inside the set and one outside, where 7b already names the family rule. Hashing weight files at every load is the cost a config key avoids. A fine-tuned copy of a model of the set routes by the family rule anyway.
3. **The runtime reads the manifest file itself.** A TOML reader is added to the runtime, and the caller ships `models.toml` beside the model.
   - Pros: literally "from there".
   - Cons: a second format reader in the shipped runtime, a harness file turned into a shipped artefact, and a caller-side file that can drift from the release.

## Constraints

- C9.1: the backend comes from the manifest's entry. C9.2 and 7b: the family rule outside the nine. 7:1: no silent fallback after a failure. 3a: a caller override per load, refused where the named backend has no model code for the architecture (C6.3).
- The runtime takes no third-party package, and its JSON reader exists (`runtime/src/json.rs`).

## Recommendation

Option 1. It is one rule where the spec's three rulings (3a, 3b, 7b) would otherwise build two. It routes the nine exactly as recorded, and the generator's refusal turns the one case it cannot express into a stop rather than a silent misroute. Spec C9.1's "from nowhere else" is read as "from the manifest, through a file generated from it and held equal to it by `make routing-check`". The caller's override is the one other source, and C9 admits it itself. The layer plan `261115-1524-plan-asirl-three-backend-layer-v1.md` proceeds under this recommendation in its steps 12 to 14.

Answered: 261109-1629-apple-silicon-inference-runtime-v1.md, `## The user's words`, 2026-11-15 "2a" — option 1: the family key (`model_type`), a table generated from the manifest and compiled into the library, the caller's override first, no fallback on a failed load; ruled by user, Kai Stalmann <ks@qantr.com>
