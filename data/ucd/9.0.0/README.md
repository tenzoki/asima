# Unicode Character Database 9.0.0, the files the decomposition and composition tables need

Generator input for `tools/unicode-gen`, and the normalisation test file
the runtime's tests read. The tables built from it are
`runtime/src/unicode/tables_decomposition.rs` (the full canonical
decompositions and the canonical combining classes) and
`runtime/src/unicode/tables_composition.rs` (the primary composites and
the `NFC_Quick_Check` property), both by `make unicode-tables`.

| File | Source | Downloaded | SHA-256 |
|---|---|---|---|
| `UnicodeData.txt` | https://www.unicode.org/Public/9.0.0/ucd/UnicodeData.txt | 2026-11-12 | `68dfc414d28257b9b5d6ddbb8b466c768c00ebdf6cbf7784364a9b6cad55ee8f` |
| `CompositionExclusions.txt` | https://www.unicode.org/Public/9.0.0/ucd/CompositionExclusions.txt | 2026-11-13 | `5623df16856ad4007c60bdfff6f054e087521becd24cb4006be69c3a1d851aee` |
| `NormalizationTest.txt` | https://www.unicode.org/Public/9.0.0/ucd/NormalizationTest.txt | 2026-11-13 | `2d48d848656b3cf889df59980ab13551988950c4ca8c5190a17c691a17f8b9bb` |
| `LICENSE` | https://www.unicode.org/license.txt (Unicode License v3, read 2026-11-12) | 2026-11-12 | `e7a93b009565cfce55919a381437ac4db883e9da2126fa28b91d12732bc53d96` |

Why this version: the reference tokenizer (`tokenizers==0.23.3`,
`bench/harness/requirements.lock`) decomposes (the BERT normaliser's
strip-accents step) and composes (the `NFC` normaliser of the Qwen family)
through the crate `unicode-normalization-alignments` 0.1.12, whose
`src/tables.rs` states `UNICODE_VERSION: (u64, u64, u64) = (9, 0, 0)` (read
2026-11-12 and 2026-11-13 in the crate's source from crates.io).

What each file serves: `UnicodeData.txt` both tables (plan step 28 for the
decompositions and combining classes, step 39 for the single-step pairs the
composites are keyed by); `CompositionExclusions.txt` the composition table
(step 39), the characters excluded from composition by decision, while the
singletons and the non-starter decompositions it lists only as comments are
derived from `UnicodeData.txt` by the generator; `NormalizationTest.txt`
the conformance test `runtime/tests/nfc_conformance.rs` (step 39), which
reads it here. `DerivedNormalizationProps.txt` is not held: the generator
derives `NFC_Quick_Check` from the two files above (UAX #15, section 9),
and the derived table was compared with that file's `NFC_QC` lines and
with the crate's own table on 2026-11-13, with no difference.

A file in this directory is not edited: a change would move the generated
tables away from the reference. A regeneration is reproducible from these
files alone, and `git diff --exit-code runtime/src/unicode` after
`make unicode-tables` proves the committed tables match them.
