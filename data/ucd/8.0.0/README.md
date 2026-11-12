# Unicode Character Database 8.0.0, the files the general-category table needs

Generator input for `tools/unicode-gen`, never read by the runtime. The
table built from it is `runtime/src/unicode/tables_category.rs`
(`make unicode-tables`).

| File | Source | Downloaded | SHA-256 |
|---|---|---|---|
| `UnicodeData.txt` | https://www.unicode.org/Public/8.0.0/ucd/UnicodeData.txt | 2026-11-12 | `38b17e1118206489a7e0ab5d29d7932212d38838df7d3ec025ecb58e8798ec20` |
| `LICENSE` | https://www.unicode.org/license.txt (Unicode License v3, read 2026-11-12) | 2026-11-12 | `e7a93b009565cfce55919a381437ac4db883e9da2126fa28b91d12732bc53d96` |

Why this version: the reference tokenizer (`tokenizers==0.23.3`,
`bench/harness/requirements.lock`) takes the general category from the crate
`unicode_categories` 0.1.1, whose tables equal the rows of this file
(compared row for row on 2026-11-12: every category identical; against
9.0.0 eleven categories differ). The header of `tables_category.rs` says what
of the crate's behaviour the runtime reproduces.

A file in this directory is not edited: a change would move the generated
table away from the reference. A regeneration is reproducible from these
files alone, and `git diff --exit-code runtime/src/unicode` after
`make unicode-tables` proves the committed table matches them.
