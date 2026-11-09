# Request set of sat-3l-sm

Statement of the frozen request set `bench/requests/sat-3l-sm/requests.jsonl`, as b.7 of `261109-1831-request-sets-and-comparison-protocol.md` asks for it. The figures below are taken from `facts.json` beside the request file, which `make request-sets` wrote from `bench/requests/sets.toml`. The request file is frozen by `bench/requests/FROZEN.sha256` and is not edited.

## What the set reflects

The row sat-3l-sm of `### (a) How ax-k2-1 calls each model today`: active, tier `standard`; text tokenised without special tokens by the tokenizer of `xlm-roberta-base`, windows of 510 tokens advanced by 256, each run as `[CLS] + ids + [SEP]` in its own call with an all-ones mask, logits averaged over overlapping windows, a boundary where the sigmoid exceeds 0.25.

## Shape

Two blocks of b.2: documents, `t-001` to `t-016`, 24 windows per request packed with `pack(510, 510, 384)` over D1 to D4, so a window is filled until the next paragraph would exceed 510 tokens; short fields, `t-017` to `t-024`, 32 single paragraphs of D4 per request, 16 to 128 tokens. Lengths are counted as b.0 states for `label_tokens`: the text alone, without special tokens, with the tokenizer file of `FacebookAI/xlm-roberta-base` that the manifest names (the user's ruling of 2026-11-09, since the model's repository publishes no tokenizer).

**Languages.** English and German: within each block the requests alternate, odd-numbered English, even-numbered German (b.2).

**Realised figures.** 24 requests, 640 texts, 197 078 tokens in all.

## What the set leaves out

- The window overlap of ax-k2-1 (stride 256) is not reproduced: with it most tokens of a long document are computed twice, which changes every project's total by the same factor (b.2).
- No text exceeds 510 tokens, which with the two special tokens is the 512-token window of ax-k2-1 and of the reference code, so no project needs windowing; a longer text belongs to the closeness check sets of step 9.
- The boundary threshold and the averaging are the project's work on its output, not part of the texts.

## Requests

Per request the language, the number of texts, the token count (the sum over the request's texts) and the units used, as the ranges of unit indices per document from `facts.json` (`spans`; `first` and `last` inclusive, indices count from 0 in the unit list of the document and language). A gap in a paragraph range is a paragraph the packer skipped (alone over `max`) or a text the rule discarded; a packed stream may cross from one act into the next inside a request, which is why a request can name more than one document.

| Request | Language | Texts | Tokens | Units used |
|---|---|---|---|---|
| `t-001` | EN | 24 | 10 955 | D1 paragraph 0–77; D1 paragraph 83–100; D1 paragraph 107–117; D1 paragraph 123–126; D1 paragraph 135–170 |
| `t-002` | DE | 24 | 10 950 | D1 paragraph 23–43; D1 paragraph 54–91; D1 paragraph 96–102; D1 paragraph 109–161; D1 paragraph 166–170 |
| `t-003` | EN | 24 | 10 629 | D1 paragraph 171–183; D1 paragraph 188–253; D1 paragraph 258–285; D1 paragraph 295–301 |
| `t-004` | DE | 24 | 10 916 | D1 paragraph 171–202; D1 paragraph 204–207; D1 paragraph 210–242; D1 paragraph 247–275; D1 paragraph 281–285 |
| `t-005` | EN | 24 | 11 709 | D1 paragraph 302–313; D1 paragraph 318–332; D1 paragraph 335–613 |
| `t-006` | DE | 24 | 11 172 | D1 paragraph 286–309; D1 paragraph 321–324; D1 paragraph 335–566 |
| `t-007` | EN | 24 | 11 246 | D1 paragraph 614–856 |
| `t-008` | DE | 24 | 11 516 | D1 paragraph 567–806 |
| `t-009` | EN | 24 | 11 147 | D1 paragraph 857–1097 |
| `t-010` | DE | 24 | 11 431 | D1 paragraph 807–814; D1 paragraph 823–1048 |
| `t-011` | EN | 24 | 11 370 | D1 paragraph 1098–1352; D1 paragraph 1358–1390 |
| `t-012` | DE | 24 | 11 309 | D1 paragraph 1049–1269 |
| `t-013` | EN | 24 | 11 888 | D1 paragraph 1391–2484 |
| `t-014` | DE | 24 | 11 651 | D1 paragraph 1270–1923 |
| `t-015` | EN | 24 | 12 061 | D1 paragraph 2485–3922 |
| `t-016` | DE | 24 | 12 111 | D1 paragraph 1924–3336 |
| `t-017` | EN | 32 | 2 748 | D4 paragraph 0–1; D4 paragraph 12; D4 paragraph 18; D4 paragraph 20; D4 paragraph 22; D4 paragraph 30; D4 paragraph 34; D4 paragraph 36; D4 paragraph 50; D4 paragraph 54; D4 paragraph 60; D4 paragraph 64; D4 paragraph 80; D4 paragraph 94; D4 paragraph 98; D4 paragraph 110; D4 paragraph 140; D4 paragraph 166; D4 paragraph 182; D4 paragraph 188; D4 paragraph 204; D4 paragraph 206; D4 paragraph 208; D4 paragraph 224; D4 paragraph 234; D4 paragraph 254; D4 paragraph 256; D4 paragraph 260; D4 paragraph 262; D4 paragraph 278; D4 paragraph 282 |
| `t-018` | DE | 32 | 2 530 | D4 paragraph 0–1; D4 paragraph 3–4; D4 paragraph 12; D4 paragraph 18; D4 paragraph 20; D4 paragraph 22; D4 paragraph 30; D4 paragraph 34; D4 paragraph 36; D4 paragraph 50; D4 paragraph 54; D4 paragraph 60; D4 paragraph 80; D4 paragraph 94; D4 paragraph 98; D4 paragraph 110; D4 paragraph 166; D4 paragraph 182; D4 paragraph 188; D4 paragraph 204; D4 paragraph 206; D4 paragraph 208; D4 paragraph 224; D4 paragraph 254; D4 paragraph 282; D4 paragraph 296; D4 paragraph 312; D4 paragraph 316; D4 paragraph 340; D4 paragraph 348 |
| `t-019` | EN | 32 | 1 786 | D4 paragraph 296; D4 paragraph 302; D4 paragraph 312; D4 paragraph 316; D4 paragraph 340; D4 paragraph 342; D4 paragraph 348; D4 paragraph 352; D4 paragraph 358; D4 paragraph 364; D4 paragraph 368; D4 paragraph 370; D4 paragraph 373; D4 paragraph 377; D4 paragraph 381; D4 paragraph 383; D4 paragraph 385; D4 paragraph 388; D4 paragraph 390; D4 paragraph 392; D4 paragraph 396; D4 paragraph 398; D4 paragraph 401–410 |
| `t-020` | DE | 32 | 1 706 | D4 paragraph 352; D4 paragraph 358; D4 paragraph 364; D4 paragraph 368; D4 paragraph 370; D4 paragraph 373; D4 paragraph 377; D4 paragraph 379; D4 paragraph 381; D4 paragraph 383; D4 paragraph 385; D4 paragraph 388; D4 paragraph 390; D4 paragraph 392; D4 paragraph 396; D4 paragraph 398; D4 paragraph 401–413; D4 paragraph 416; D4 paragraph 418; D4 paragraph 420 |
| `t-021` | EN | 32 | 1 444 | D4 paragraph 411–413; D4 paragraph 416; D4 paragraph 418; D4 paragraph 420; D4 paragraph 422; D4 paragraph 424; D4 paragraph 426; D4 paragraph 428; D4 paragraph 430; D4 paragraph 432; D4 paragraph 434; D4 paragraph 436; D4 paragraph 438; D4 paragraph 440; D4 paragraph 442; D4 paragraph 444; D4 paragraph 446; D4 paragraph 448; D4 paragraph 450; D4 paragraph 452; D4 paragraph 454; D4 paragraph 456; D4 paragraph 458; D4 paragraph 460; D4 paragraph 462; D4 paragraph 464; D4 paragraph 466; D4 paragraph 468; D4 paragraph 470; D4 paragraph 472 |
| `t-022` | DE | 32 | 1 583 | D4 paragraph 422; D4 paragraph 424; D4 paragraph 426; D4 paragraph 428; D4 paragraph 430; D4 paragraph 432; D4 paragraph 434; D4 paragraph 436; D4 paragraph 438; D4 paragraph 440; D4 paragraph 442; D4 paragraph 444; D4 paragraph 446; D4 paragraph 448; D4 paragraph 450; D4 paragraph 452; D4 paragraph 454; D4 paragraph 456; D4 paragraph 458; D4 paragraph 460; D4 paragraph 462; D4 paragraph 464; D4 paragraph 466; D4 paragraph 468; D4 paragraph 470; D4 paragraph 472; D4 paragraph 474; D4 paragraph 476; D4 paragraph 478; D4 paragraph 480; D4 paragraph 482; D4 paragraph 484 |
| `t-023` | EN | 32 | 1 525 | D4 paragraph 474; D4 paragraph 476; D4 paragraph 478; D4 paragraph 480; D4 paragraph 482; D4 paragraph 484; D4 paragraph 486; D4 paragraph 488; D4 paragraph 490; D4 paragraph 492; D4 paragraph 494; D4 paragraph 496; D4 paragraph 498; D4 paragraph 500; D4 paragraph 502; D4 paragraph 506; D4 paragraph 508; D4 paragraph 510; D4 paragraph 512; D4 paragraph 514; D4 paragraph 516; D4 paragraph 518; D4 paragraph 520; D4 paragraph 522; D4 paragraph 526; D4 paragraph 528; D4 paragraph 530; D4 paragraph 532; D4 paragraph 534; D4 paragraph 536; D4 paragraph 538; D4 paragraph 540 |
| `t-024` | DE | 32 | 1 695 | D4 paragraph 486; D4 paragraph 488; D4 paragraph 490; D4 paragraph 492; D4 paragraph 494; D4 paragraph 496; D4 paragraph 498; D4 paragraph 500; D4 paragraph 502; D4 paragraph 506; D4 paragraph 508; D4 paragraph 510; D4 paragraph 512; D4 paragraph 514; D4 paragraph 516; D4 paragraph 520; D4 paragraph 522; D4 paragraph 526; D4 paragraph 528; D4 paragraph 530; D4 paragraph 532; D4 paragraph 534; D4 paragraph 536; D4 paragraph 538; D4 paragraph 540; D4 paragraph 542; D4 paragraph 544; D4 paragraph 546; D4 paragraph 548; D4 paragraph 550; D4 paragraph 554; D4 paragraph 556 |

## Token-length histogram

Counts of texts per bin of 32 tokens; total 197 078 tokens over 640 texts.

| From | To | Count |
|---|---|---|
| 0 | 31 | 56 |
| 32 | 63 | 100 |
| 64 | 95 | 64 |
| 96 | 127 | 36 |
| 384 | 415 | 34 |
| 416 | 447 | 43 |
| 448 | 479 | 91 |
| 480 | 511 | 216 |

## Tokenizer and template

- Tokenizer file: `models/sat-3l-sm/tokenizer.json`, SHA-256 `a898ea75433890f6610f4e470b8ebeb0c21dce5c8dd61f892eb09eb5919d2e2c`

## Source pages

The pages the description's blocks name, each with the SHA-256 of the fetched bytes and the fetch date from `bench/sources/pages.json`. The column "Text in this set" says whether the stream drew a unit from the page; a block names its documents in order and a stream reaches the next act only when the one before it is used up.

| Key | CELEX | Language | SHA-256 | Fetched | Text in this set |
|---|---|---|---|---|---|
| D1 | 32014L0024 | EN | `a147a5331a3165242fa2320972dd0037d80f9e8a575987af0dcbf72dfb5595a3` | 2026-11-09 | yes |
| D2 | 32016R0679 | EN | `a71de7849b9f605e64ac08bd7c27826a229f195ca9b6b99a941f520dc60bd577` | 2026-11-09 | no |
| D3 | 32022R2554 | EN | `7d6a9c6f8bae71e379f4b14c1ecf457c6f84de83fc394ff53609272d423569fb` | 2026-11-09 | no |
| D4 | 32024R1689 | EN | `80c985c19fac7ec4eef9223085a8191a0ec92e9576a82896b2be74d52bd4f9a8` | 2026-11-09 | yes |
| D1 | 32014L0024 | DE | `d30da96e6c13e3ce4983bf1a300a0f238fb03407c10dab4510018ecf7b6e0049` | 2026-11-09 | yes |
| D2 | 32016R0679 | DE | `3fa7f4177c7110e5fd04fd6122ed2d1378302cbdcfe01484afe9c5b330e96cf4` | 2026-11-09 | no |
| D3 | 32022R2554 | DE | `9394c04f5e533475b0218df12d7c0e0678435ddd6bf15cb141c5423567f5a2f5` | 2026-11-09 | no |
| D4 | 32024R1689 | DE | `00467ef1de94995acabdb4ff877b3efca29cc689b9de4b881719704ca22f36a5` | 2026-11-09 | yes |

## Attribution

Every text comes from the acts above as EUR-Lex publishes them; nothing of ax-k2-1 is copied. The system message, the user message and the hypotheses, where the set has them, were written for the report.

Source: EUR-Lex, © European Union, https://eur-lex.europa.eu, CELEX 32014L0024, EN, fetched 2026-11-09; text extracted and cut into units, otherwise unchanged.

Source: EUR-Lex, © European Union, https://eur-lex.europa.eu, CELEX 32024R1689, EN, fetched 2026-11-09; text extracted and cut into units, otherwise unchanged.

Source: EUR-Lex, © European Union, https://eur-lex.europa.eu, CELEX 32014L0024, DE, fetched 2026-11-09; text extracted and cut into units, otherwise unchanged.

Source: EUR-Lex, © European Union, https://eur-lex.europa.eu, CELEX 32024R1689, DE, fetched 2026-11-09; text extracted and cut into units, otherwise unchanged.
