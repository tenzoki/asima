# Unicode Character Database 9.0.0, the files the decomposition table needs

Generator input for `tools/unicode-gen`, never read by the runtime. The
table built from it is `runtime/src/unicode/tables_decomposition.rs`
(`make unicode-tables`): the full canonical decompositions and the canonical
combining classes.

| File | Source | Downloaded | SHA-256 |
|---|---|---|---|
| `UnicodeData.txt` | https://www.unicode.org/Public/9.0.0/ucd/UnicodeData.txt | 2026-11-12 | `68dfc414d28257b9b5d6ddbb8b466c768c00ebdf6cbf7784364a9b6cad55ee8f` |
| `LICENSE` | https://www.unicode.org/license.txt (Unicode License v3, read 2026-11-12) | 2026-11-12 | `e7a93b009565cfce55919a381437ac4db883e9da2126fa28b91d12732bc53d96` |

Why this version: the reference tokenizer (`tokenizers==0.23.3`,
`bench/harness/requirements.lock`) normalises through the crate
`unicode-normalization-alignments` 0.1.12, whose `src/tables.rs` states
`UNICODE_VERSION: (u64, u64, u64) = (9, 0, 0)` (read 2026-11-12 in the
crate's source from crates.io).

Plan step 39 (NFC) will add `CompositionExclusions.txt` or
`DerivedNormalizationProps.txt` and `NormalizationTest.txt` of this version
beside this file; step 28 holds only what NFD needs.

A file in this directory is not edited: a change would move the generated
table away from the reference. A regeneration is reproducible from these
files alone, and `git diff --exit-code runtime/src/unicode` after
`make unicode-tables` proves the committed table matches them.
