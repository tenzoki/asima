# Unicode Character Database 16.0.0, the file the split pattern's category table needs

Generator input for `tools/unicode-gen`, never read by the runtime except in
its tests. The table built from it is
`runtime/src/unicode/tables_category_regex.rs` (`make unicode-tables`), the
general category the character classes `\p{L}` and `\p{N}` of the byte-level
BPE tokenizers' split pattern are read from (plan step 40).

| File | Source | Downloaded | SHA-256 |
|---|---|---|---|
| `UnicodeData.txt` | https://www.unicode.org/Public/16.0.0/ucd/UnicodeData.txt | 2026-11-13 | `ff58e5823bd095166564a006e47d111130813dcf8bf234ef79fa51a870edb48f` |
| `LICENSE` | https://www.unicode.org/license.txt (Unicode License v3, read 2026-11-12) | 2026-11-12 | `e7a93b009565cfce55919a381437ac4db883e9da2126fa28b91d12732bc53d96` |

Why this version: the reference tokenizer (`tokenizers==0.23.3`,
`bench/harness/requirements.lock`) applies a `Split` pre-tokeniser's regex
through its `SysRegex`, which the Python wheel builds over the crate `onig`
6.5.3 (`onig_sys` 69.9.3, Oniguruma) with the default feature `onig`; the
crates `regex` 1.13.1 and `regex-syntax` 0.8.11 in the same lock file carry
tables of the same Unicode version (both `bindings/python/Cargo.lock` of the
tag `v0.23.3`, read 2026-11-13). The version was established against the
installed wheel in `bench/.venv` on 2026-11-13: the pattern's `\p{L}` matches
letters assigned in Unicode 16.0.0 (U+10D50 Garay, U+105C0 Todhri) and not
letters assigned in 17.0.0 (U+10940 Sidetic, U+11DB0 Tolong Siki, U+16EA0
Beria Erfe), and `\p{N}` matches the Garay and Kirat Rai digits of 16.0.0.
The 8.0.0 table of `tables_category.rs` does not serve: the check set of
the Qwen models carries code points of the groups `unicode-16.0` and
`unicode-17.0`, which the two versions classify differently.

A file in this directory is not edited: a change would move the generated
table away from the reference. A regeneration is reproducible from these
files alone, and `git diff --exit-code runtime/src/unicode` after
`make unicode-tables` proves the committed table matches them.
