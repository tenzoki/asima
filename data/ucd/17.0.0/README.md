# Unicode Character Database 17.0.0, the files the white-space and grapheme tables need

Generator input for `tools/unicode-gen`, never read by the runtime except in
its tests. Two tables are built from this directory (`make unicode-tables`):
`runtime/src/unicode/tables_white_space.rs`, the `White_Space` property,
from `PropList.txt` (plan step 28); and `runtime/src/unicode/tables_grapheme.rs`,
the `Grapheme_Cluster_Break`, `Extended_Pictographic` and
`Indic_Conjunct_Break` properties, from `GraphemeBreakProperty.txt`,
`emoji-data.txt` and `DerivedCoreProperties.txt` (plan step 33).
`GraphemeBreakTest.txt` is read by the runtime's test of the grapheme
cluster rules (`runtime/src/unicode/grapheme.rs`), not by the generator.

| File | Source | Downloaded | SHA-256 |
|---|---|---|---|
| `PropList.txt` | https://www.unicode.org/Public/17.0.0/ucd/PropList.txt | 2026-11-12 | `130dcddcaadaf071008bdfce1e7743e04fdfbc910886f017d9f9ac931d8c64dd` |
| `GraphemeBreakProperty.txt` | https://www.unicode.org/Public/17.0.0/ucd/auxiliary/GraphemeBreakProperty.txt | 2026-11-13 | `d6b51d1d2ae5c33b451b7ed994b48f1f4dc62b2272a5831e7fd418514a6bae89` |
| `emoji-data.txt` | https://www.unicode.org/Public/17.0.0/ucd/emoji/emoji-data.txt | 2026-11-13 | `2cb2bb9455cda83e8481541ecf5b6dfda66a3bb89efa3fa7c5297eccf607b72b` |
| `DerivedCoreProperties.txt` | https://www.unicode.org/Public/17.0.0/ucd/DerivedCoreProperties.txt | 2026-11-13 | `24c7fed1195c482faaefd5c1e7eb821c5ee1fb6de07ecdbaa64b56a99da22c08` |
| `GraphemeBreakTest.txt` | https://www.unicode.org/Public/17.0.0/ucd/auxiliary/GraphemeBreakTest.txt | 2026-11-13 | `e2d134d2c52919bace503ebb6a551c1855fe1a1faec18478c78fff254a1793ec` |
| `LICENSE` | https://www.unicode.org/license.txt (Unicode License v3, read 2026-11-12) | 2026-11-12 | `e7a93b009565cfce55919a381437ac4db883e9da2126fa28b91d12732bc53d96` |

Why this version, for the white-space table: the reference tokenizer
(`tokenizers==0.23.3`, `bench/harness/requirements.lock`) tests white space
with the Rust standard library's `char::is_whitespace`, which is the
`White_Space` property of the Unicode version the standard library of the
compiler that built the wheel carries. The wheel's shared object names rustc
commit `b940084d7eb6a299eb4bfeb8e34901bc051e7ac4` in its panic paths, the
1.99.0 release commit, whose `library/core/src/unicode/unicode_data.rs`
states `UNICODE_VERSION: (u8, u8, u8) = (17, 0, 0)` (read 2026-11-12). The
project's own toolchain, 1.97.1, carries the same version
(`char::UNICODE_VERSION`), so the lowercase mapping plan step 29 takes from
the standard library is of this version too.

Why this version, for the grapheme table: the reference's precompiled
character map (`normalizers/precompiled.rs` of the tag `v0.23.3`) segments
the text into extended grapheme clusters through the crate
`unicode-segmentation`, which the tag's `bindings/python/Cargo.lock` pins at
1.13.3 (checksum `c6f5d3c3b1bf09027a88a6bc961fc00497d651009560b5463668dc81b0fa87a8`);
that crate's `src/tables.rs` states `UNICODE_VERSION: (u64, u64, u64) = (17, 0, 0)`
(read 2026-11-13 in the crate's source from crates.io). The crate's rules
include GB9c, the Indic conjunct rule, which reads `Indic_Conjunct_Break`
from `DerivedCoreProperties.txt`; that file is the fourth input for that
reason. The same version happens to serve both tables, which is why they
share this directory; the two components were established separately.

A file in this directory is not edited: a change would move the generated
table away from the reference. A regeneration is reproducible from these
files alone, and `git diff --exit-code runtime/src/unicode` after
`make unicode-tables` proves the committed table matches them.
