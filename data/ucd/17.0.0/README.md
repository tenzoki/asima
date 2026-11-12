# Unicode Character Database 17.0.0, the file the white-space table needs

Generator input for `tools/unicode-gen`, never read by the runtime. The
table built from it is `runtime/src/unicode/tables_white_space.rs`
(`make unicode-tables`): the `White_Space` property.

| File | Source | Downloaded | SHA-256 |
|---|---|---|---|
| `PropList.txt` | https://www.unicode.org/Public/17.0.0/ucd/PropList.txt | 2026-11-12 | `130dcddcaadaf071008bdfce1e7743e04fdfbc910886f017d9f9ac931d8c64dd` |
| `LICENSE` | https://www.unicode.org/license.txt (Unicode License v3, read 2026-11-12) | 2026-11-12 | `e7a93b009565cfce55919a381437ac4db883e9da2126fa28b91d12732bc53d96` |

Why this version: the reference tokenizer (`tokenizers==0.23.3`,
`bench/harness/requirements.lock`) tests white space with the Rust standard
library's `char::is_whitespace`, which is the `White_Space` property of the
Unicode version the standard library of the compiler that built the wheel
carries. The wheel's shared object names rustc commit
`b940084d7eb6a299eb4bfeb8e34901bc051e7ac4` in its panic paths, the 1.99.0
release commit, whose `library/core/src/unicode/unicode_data.rs` states
`UNICODE_VERSION: (u8, u8, u8) = (17, 0, 0)` (read 2026-11-12). The
project's own toolchain, 1.97.1, carries the same version
(`char::UNICODE_VERSION`), so the lowercase mapping plan step 29 will take
from the standard library is of this version too.

A file in this directory is not edited: a change would move the generated
table away from the reference. A regeneration is reproducible from these
files alone, and `git diff --exit-code runtime/src/unicode` after
`make unicode-tables` proves the committed table matches them.
