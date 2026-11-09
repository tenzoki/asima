# Request set of xlm-roberta-base-mapa_coarse-ner

Statement of the frozen request set `bench/requests/xlm-roberta-base-mapa_coarse-ner/requests.jsonl`, as b.7 of `261109-1831-request-sets-and-comparison-protocol.md` asks for it. The figures below are taken from `facts.json` beside the request file, which `make request-sets` wrote from `bench/requests/sets.toml`. The request file is frozen by `bench/requests/FROZEN.sha256` and is not edited.

## What the set reflects

The row xlm-roberta-base-mapa_coarse-ner of `### (a) How ax-k2-1 calls each model today`: active; windows of 510 tokens advanced by 128, one window per call with an all-ones mask, logits averaged over windows, 13 labels with argmax and no threshold. ax-k2-1 runs it with the tokenizer file of `FacebookAI/xlm-roberta-base`; the counts here use the model's own `tokenizer.json`, as b.3 states.

## Shape

One block of b.3: `t-001` to `t-016`, 22 windows per request packed with `pack(510, 510, 384)` over D1 to D4, 384 to 510 tokens without special tokens. One request stands for one outbound prompt of about 11 000 tokens, the populate prompt the recogniser scans before it leaves the machine. Lengths are counted as b.0 states for `label_tokens`: the text alone, without special tokens.

**Languages.** English and German: the requests alternate, odd-numbered English, even-numbered German (b.3).

**Realised figures.** 16 requests, 352 texts, 165 955 tokens in all.

## What the set leaves out

- The window overlap of ax-k2-1 (stride 128) is not reproduced, for the reason b.2 gives.
- No text exceeds 510 tokens, so no project needs windowing; a longer text belongs to the closeness check sets of step 9.

## Requests

Per request the language, the number of texts, the token count (the sum over the request's texts) and the units used, as the ranges of unit indices per document from `facts.json` (`spans`; `first` and `last` inclusive, indices count from 0 in the unit list of the document and language). A gap in a paragraph range is a paragraph the packer skipped (alone over `max`) or a text the rule discarded; a packed stream may cross from one act into the next inside a request, which is why a request can name more than one document.

| Request | Language | Texts | Tokens | Units used |
|---|---|---|---|---|
| `t-001` | EN | 22 | 10 063 | D1 paragraph 0–77; D1 paragraph 83–100; D1 paragraph 107–117; D1 paragraph 123–126; D1 paragraph 135–159 |
| `t-002` | DE | 22 | 10 045 | D1 paragraph 23–43; D1 paragraph 54–91; D1 paragraph 96–102; D1 paragraph 109–156 |
| `t-003` | EN | 22 | 9 728 | D1 paragraph 160–183; D1 paragraph 188–253; D1 paragraph 258–269 |
| `t-004` | DE | 22 | 9 993 | D1 paragraph 157–161; D1 paragraph 166–202; D1 paragraph 204–207; D1 paragraph 210–242; D1 paragraph 247–263 |
| `t-005` | EN | 22 | 10 515 | D1 paragraph 270–285; D1 paragraph 295–313; D1 paragraph 318–332; D1 paragraph 335–512 |
| `t-006` | DE | 22 | 10 187 | D1 paragraph 264–275; D1 paragraph 281–309; D1 paragraph 321–324; D1 paragraph 335–490 |
| `t-007` | EN | 22 | 10 450 | D1 paragraph 513–768 |
| `t-008` | DE | 22 | 10 465 | D1 paragraph 491–736 |
| `t-009` | EN | 22 | 10 334 | D1 paragraph 769–1005 |
| `t-010` | DE | 22 | 10 576 | D1 paragraph 737–814; D1 paragraph 823–962 |
| `t-011` | EN | 22 | 10 232 | D1 paragraph 1006–1203 |
| `t-012` | DE | 22 | 10 438 | D1 paragraph 963–1157 |
| `t-013` | EN | 22 | 10 570 | D1 paragraph 1204–1352; D1 paragraph 1358–1690 |
| `t-014` | DE | 22 | 10 355 | D1 paragraph 1158–1397 |
| `t-015` | EN | 22 | 11 089 | D1 paragraph 1691–2944 |
| `t-016` | DE | 22 | 10 915 | D1 paragraph 1398–2364 |

## Token-length histogram

Counts of texts per bin of 32 tokens; total 165 955 tokens over 352 texts.

| From | To | Count |
|---|---|---|
| 384 | 415 | 34 |
| 416 | 447 | 43 |
| 448 | 479 | 91 |
| 480 | 511 | 184 |

## Tokenizer and template

- Tokenizer file: `models/xlm-roberta-base-mapa_coarse-ner/tokenizer.json`, SHA-256 `46afe88da5fd71bdbab5cfab5e84c1adce59c246ea5f9341bbecef061891d0a7`

## Source pages

The pages the description's blocks name, each with the SHA-256 of the fetched bytes and the fetch date from `bench/sources/pages.json`. The column "Text in this set" says whether the stream drew a unit from the page; a block names its documents in order and a stream reaches the next act only when the one before it is used up.

| Key | CELEX | Language | SHA-256 | Fetched | Text in this set |
|---|---|---|---|---|---|
| D1 | 32014L0024 | EN | `a147a5331a3165242fa2320972dd0037d80f9e8a575987af0dcbf72dfb5595a3` | 2026-11-09 | yes |
| D2 | 32016R0679 | EN | `a71de7849b9f605e64ac08bd7c27826a229f195ca9b6b99a941f520dc60bd577` | 2026-11-09 | no |
| D3 | 32022R2554 | EN | `7d6a9c6f8bae71e379f4b14c1ecf457c6f84de83fc394ff53609272d423569fb` | 2026-11-09 | no |
| D4 | 32024R1689 | EN | `80c985c19fac7ec4eef9223085a8191a0ec92e9576a82896b2be74d52bd4f9a8` | 2026-11-09 | no |
| D1 | 32014L0024 | DE | `d30da96e6c13e3ce4983bf1a300a0f238fb03407c10dab4510018ecf7b6e0049` | 2026-11-09 | yes |
| D2 | 32016R0679 | DE | `3fa7f4177c7110e5fd04fd6122ed2d1378302cbdcfe01484afe9c5b330e96cf4` | 2026-11-09 | no |
| D3 | 32022R2554 | DE | `9394c04f5e533475b0218df12d7c0e0678435ddd6bf15cb141c5423567f5a2f5` | 2026-11-09 | no |
| D4 | 32024R1689 | DE | `00467ef1de94995acabdb4ff877b3efca29cc689b9de4b881719704ca22f36a5` | 2026-11-09 | no |

## Attribution

Every text comes from the acts above as EUR-Lex publishes them; nothing of ax-k2-1 is copied. The system message, the user message and the hypotheses, where the set has them, were written for the report.

Source: EUR-Lex, © European Union, https://eur-lex.europa.eu, CELEX 32014L0024, EN, fetched 2026-11-09; text extracted and cut into units, otherwise unchanged.

Source: EUR-Lex, © European Union, https://eur-lex.europa.eu, CELEX 32014L0024, DE, fetched 2026-11-09; text extracted and cut into units, otherwise unchanged.
