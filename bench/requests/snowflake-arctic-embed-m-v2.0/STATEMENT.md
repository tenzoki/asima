# Request set of snowflake-arctic-embed-m-v2.0

Statement of the frozen request set `bench/requests/snowflake-arctic-embed-m-v2.0/requests.jsonl`, as b.7 of `261109-1831-request-sets-and-comparison-protocol.md` asks for it. The figures below are taken from `facts.json` beside the request file, which `make request-sets` wrote from `bench/requests/sets.toml`. The request file is frozen by `bench/requests/FROZEN.sha256` and is not edited.

## What the set reflects

The row snowflake-arctic-embed-m-v2.0 of `### (a) How ax-k2-1 calls each model today`: the active embedder; one text per call, CLS pooling and L2 normalisation, 768 dimensions, the prefix `query: ` for queries and none for passages, a cap of 512 tokens where a longer text is refused; chunks packed to target 200 and at most 256 tokens of the embedder's tokenizer; catalog fields embedded as one sentence per vector.

## Shape

Three blocks of b.1: document ingest, `e-001` to `e-016`, 768 chunks packed with `pack(200, 256, 100)` over D1 to D4 in 16 requests of 4, 8, 8, 16, 16, 24, 32, 32, 48, 48, 64, 64, 80, 96, 132 and 96 chunks; sentence vectors, `e-017` to `e-024`, 64 single paragraphs of D4 per request, 8 to 64 tokens; queries, `e-025` to `e-040`, 11 article titles of D1 to D4 per request, at most 48 tokens, with the role `query`. Every length is counted as b.0 states for `embed`: the model's prefix for the role, the text and the special tokens. The request text carries no prefix; a project applies the prefix the manifest names for the role.

**Languages.** English and German, half each: within each block the requests alternate, odd-numbered English, even-numbered German (b.1).

**Realised figures.** 40 requests, 1 456 texts, 176 613 tokens in all.

## What the set leaves out

- No text over 256 tokens, so none reaches ax-k2-1's cap of 512 at which a text is refused: the texts over the limit belong to the closeness check sets of step 9.
- The prefix `query: ` is counted in every query length here and is not in the request text; the project prepends it.
- The vectors compared are the full 768 dimensions; the optional shortening to 256 is a feature test, not part of the timed set (`### Disagreements and defects`, item 4).

## Requests

Per request the language, the number of texts, the token count (the sum over the request's texts) and the units used, as the ranges of unit indices per document from `facts.json` (`spans`; `first` and `last` inclusive, indices count from 0 in the unit list of the document and language). A gap in a paragraph range is a paragraph the packer skipped (alone over `max`) or a text the rule discarded; a packed stream may cross from one act into the next inside a request, which is why a request can name more than one document.

| Request | Language | Texts | Tokens | Units used |
|---|---|---|---|---|
| `e-001` | EN | 4 | 706 | D1 paragraph 0–15 |
| `e-002` | DE | 8 | 1 545 | D1 paragraph 0–10; D1 paragraph 12–20; D1 paragraph 23–29 |
| `e-003` | EN | 8 | 1 438 | D1 paragraph 16–20; D1 paragraph 23–35 |
| `e-004` | DE | 16 | 2 991 | D1 paragraph 30–67 |
| `e-005` | EN | 16 | 2 817 | D1 paragraph 36–67; D1 paragraph 69–81 |
| `e-006` | DE | 24 | 4 738 | D1 paragraph 69–82; D1 paragraph 84–89; D1 paragraph 92–103; D1 paragraph 108–109; D1 paragraph 113–121; D1 paragraph 126–132; D1 paragraph 136–143; D1 paragraph 146–148 |
| `e-007` | EN | 32 | 6 158 | D1 paragraph 82; D1 paragraph 84–106; D1 paragraph 108–119; D1 paragraph 123–129; D1 paragraph 136–150; D1 paragraph 152–154; D1 paragraph 156–170; D1 paragraph 172–179 |
| `e-008` | DE | 32 | 6 176 | D1 paragraph 149–150; D1 paragraph 152–154; D1 paragraph 156–169; D1 paragraph 172–187; D1 paragraph 189–203; D1 paragraph 205–207; D1 paragraph 211–212; D1 paragraph 215–221; D1 paragraph 224–230 |
| `e-009` | EN | 48 | 9 138 | D1 paragraph 180–187; D1 paragraph 189–208; D1 paragraph 211–212; D1 paragraph 214–221; D1 paragraph 224–255; D1 paragraph 259–261; D1 paragraph 264–269; D1 paragraph 272–280; D1 paragraph 282–295 |
| `e-010` | DE | 48 | 9 059 | D1 paragraph 231–237; D1 paragraph 241–257; D1 paragraph 261–269; D1 paragraph 273–280; D1 paragraph 282–289; D1 paragraph 292–302; D1 paragraph 304–317; D1 paragraph 319; D1 paragraph 322–332; D1 paragraph 336–361 |
| `e-011` | EN | 64 | 12 864 | D1 paragraph 296–317; D1 paragraph 319–320; D1 paragraph 322–330; D1 paragraph 333; D1 paragraph 336–641 |
| `e-012` | DE | 64 | 13 574 | D1 paragraph 362–709 |
| `e-013` | EN | 80 | 16 795 | D1 paragraph 642–1007 |
| `e-014` | DE | 96 | 19 864 | D1 paragraph 710–1100 |
| `e-015` | EN | 132 | 27 621 | D1 paragraph 1008–1186; D1 paragraph 1188–2414 |
| `e-016` | DE | 96 | 20 365 | D1 paragraph 1101–1186; D1 paragraph 1188–1946 |
| `e-017` | EN | 64 | 2 174 | D4 paragraph 0–7; D4 paragraph 30; D4 paragraph 54; D4 paragraph 98; D4 paragraph 166; D4 paragraph 206; D4 paragraph 254; D4 paragraph 312; D4 paragraph 358; D4 paragraph 364; D4 paragraph 368–369; D4 paragraph 371; D4 paragraph 373; D4 paragraph 375; D4 paragraph 377; D4 paragraph 379; D4 paragraph 381; D4 paragraph 383; D4 paragraph 385–386; D4 paragraph 388; D4 paragraph 390; D4 paragraph 392; D4 paragraph 394; D4 paragraph 396; D4 paragraph 398; D4 paragraph 400; D4 paragraph 403–404; D4 paragraph 406–407; D4 paragraph 409–411; D4 paragraph 413–414; D4 paragraph 418; D4 paragraph 422; D4 paragraph 426; D4 paragraph 428; D4 paragraph 430; D4 paragraph 432; D4 paragraph 434; D4 paragraph 436; D4 paragraph 438; D4 paragraph 440; D4 paragraph 442; D4 paragraph 444; D4 paragraph 446; D4 paragraph 448; D4 paragraph 450; D4 paragraph 452; D4 paragraph 454; D4 paragraph 456; D4 paragraph 458; D4 paragraph 462 |
| `e-018` | DE | 64 | 2 230 | D4 paragraph 0–8; D4 paragraph 30; D4 paragraph 54; D4 paragraph 98; D4 paragraph 254; D4 paragraph 312; D4 paragraph 358; D4 paragraph 364; D4 paragraph 368–369; D4 paragraph 371; D4 paragraph 373; D4 paragraph 375; D4 paragraph 377; D4 paragraph 379; D4 paragraph 381; D4 paragraph 383; D4 paragraph 385; D4 paragraph 388; D4 paragraph 390; D4 paragraph 392; D4 paragraph 394; D4 paragraph 396; D4 paragraph 398; D4 paragraph 400; D4 paragraph 406–407; D4 paragraph 410–411; D4 paragraph 413–414; D4 paragraph 418; D4 paragraph 422; D4 paragraph 426; D4 paragraph 428; D4 paragraph 430; D4 paragraph 432; D4 paragraph 434; D4 paragraph 436; D4 paragraph 442; D4 paragraph 444; D4 paragraph 446; D4 paragraph 448; D4 paragraph 450; D4 paragraph 452; D4 paragraph 454; D4 paragraph 456; D4 paragraph 458; D4 paragraph 462; D4 paragraph 466; D4 paragraph 468; D4 paragraph 470; D4 paragraph 472; D4 paragraph 474; D4 paragraph 476; D4 paragraph 478 |
| `e-019` | EN | 64 | 2 444 | D4 paragraph 464; D4 paragraph 466; D4 paragraph 468; D4 paragraph 470; D4 paragraph 472; D4 paragraph 474; D4 paragraph 476; D4 paragraph 478; D4 paragraph 480; D4 paragraph 482; D4 paragraph 484; D4 paragraph 486; D4 paragraph 488; D4 paragraph 490; D4 paragraph 492; D4 paragraph 494; D4 paragraph 496; D4 paragraph 500; D4 paragraph 502; D4 paragraph 504; D4 paragraph 506; D4 paragraph 510; D4 paragraph 516; D4 paragraph 518; D4 paragraph 520; D4 paragraph 522; D4 paragraph 524; D4 paragraph 526; D4 paragraph 528; D4 paragraph 530; D4 paragraph 532; D4 paragraph 534; D4 paragraph 542; D4 paragraph 546; D4 paragraph 548; D4 paragraph 550; D4 paragraph 552; D4 paragraph 554; D4 paragraph 556; D4 paragraph 558; D4 paragraph 560; D4 paragraph 564; D4 paragraph 568; D4 paragraph 570; D4 paragraph 572; D4 paragraph 574; D4 paragraph 582; D4 paragraph 584; D4 paragraph 588; D4 paragraph 594; D4 paragraph 596; D4 paragraph 598; D4 paragraph 601; D4 paragraph 604; D4 paragraph 606; D4 paragraph 614–615; D4 paragraph 617; D4 paragraph 620; D4 paragraph 622; D4 paragraph 624; D4 paragraph 626; D4 paragraph 628; D4 paragraph 630 |
| `e-020` | DE | 64 | 2 370 | D4 paragraph 480; D4 paragraph 482; D4 paragraph 486; D4 paragraph 488; D4 paragraph 490; D4 paragraph 492; D4 paragraph 500; D4 paragraph 502; D4 paragraph 504; D4 paragraph 506; D4 paragraph 516; D4 paragraph 518; D4 paragraph 520; D4 paragraph 522; D4 paragraph 524; D4 paragraph 526; D4 paragraph 528; D4 paragraph 530; D4 paragraph 532; D4 paragraph 534; D4 paragraph 542; D4 paragraph 548; D4 paragraph 550; D4 paragraph 552; D4 paragraph 554; D4 paragraph 556; D4 paragraph 560; D4 paragraph 564; D4 paragraph 568; D4 paragraph 574; D4 paragraph 582; D4 paragraph 584; D4 paragraph 588; D4 paragraph 594; D4 paragraph 596; D4 paragraph 598; D4 paragraph 601; D4 paragraph 604; D4 paragraph 606; D4 paragraph 614–615; D4 paragraph 617; D4 paragraph 620; D4 paragraph 622; D4 paragraph 624; D4 paragraph 626; D4 paragraph 628; D4 paragraph 630–631; D4 paragraph 637; D4 paragraph 639; D4 paragraph 642; D4 paragraph 644; D4 paragraph 646; D4 paragraph 648; D4 paragraph 650; D4 paragraph 654; D4 paragraph 662; D4 paragraph 664; D4 paragraph 666; D4 paragraph 668–669; D4 paragraph 671; D4 paragraph 673 |
| `e-021` | EN | 64 | 2 243 | D4 paragraph 631; D4 paragraph 637; D4 paragraph 639; D4 paragraph 641–642; D4 paragraph 644; D4 paragraph 646; D4 paragraph 648; D4 paragraph 650; D4 paragraph 654; D4 paragraph 656; D4 paragraph 662; D4 paragraph 664; D4 paragraph 666; D4 paragraph 668–669; D4 paragraph 671; D4 paragraph 673; D4 paragraph 676–677; D4 paragraph 679; D4 paragraph 681; D4 paragraph 683; D4 paragraph 685–686; D4 paragraph 688–689; D4 paragraph 691; D4 paragraph 693; D4 paragraph 695; D4 paragraph 697–698; D4 paragraph 700–703; D4 paragraph 705; D4 paragraph 707; D4 paragraph 709; D4 paragraph 711; D4 paragraph 713; D4 paragraph 715; D4 paragraph 717; D4 paragraph 719; D4 paragraph 721; D4 paragraph 724; D4 paragraph 726; D4 paragraph 730; D4 paragraph 732; D4 paragraph 735–736; D4 paragraph 740–741; D4 paragraph 743; D4 paragraph 745; D4 paragraph 747–748; D4 paragraph 750; D4 paragraph 752; D4 paragraph 754; D4 paragraph 756; D4 paragraph 758–759; D4 paragraph 761 |
| `e-022` | DE | 64 | 2 377 | D4 paragraph 676–677; D4 paragraph 679; D4 paragraph 681; D4 paragraph 683; D4 paragraph 685–686; D4 paragraph 688–689; D4 paragraph 691; D4 paragraph 693; D4 paragraph 695; D4 paragraph 698; D4 paragraph 700; D4 paragraph 703; D4 paragraph 705; D4 paragraph 707; D4 paragraph 709; D4 paragraph 711; D4 paragraph 713; D4 paragraph 717; D4 paragraph 719; D4 paragraph 724; D4 paragraph 726; D4 paragraph 730; D4 paragraph 732; D4 paragraph 735–736; D4 paragraph 740–741; D4 paragraph 743; D4 paragraph 745; D4 paragraph 747–748; D4 paragraph 750; D4 paragraph 752; D4 paragraph 754; D4 paragraph 756; D4 paragraph 759; D4 paragraph 761; D4 paragraph 763; D4 paragraph 771; D4 paragraph 773; D4 paragraph 775; D4 paragraph 777; D4 paragraph 779; D4 paragraph 781; D4 paragraph 785–786; D4 paragraph 788; D4 paragraph 790; D4 paragraph 792–793; D4 paragraph 795; D4 paragraph 799; D4 paragraph 801; D4 paragraph 803; D4 paragraph 806; D4 paragraph 808; D4 paragraph 810; D4 paragraph 812–813; D4 paragraph 815; D4 paragraph 817 |
| `e-023` | EN | 64 | 2 331 | D4 paragraph 763; D4 paragraph 769; D4 paragraph 771; D4 paragraph 773; D4 paragraph 775; D4 paragraph 777; D4 paragraph 779; D4 paragraph 781; D4 paragraph 783; D4 paragraph 785–786; D4 paragraph 788; D4 paragraph 790; D4 paragraph 792–793; D4 paragraph 795; D4 paragraph 797; D4 paragraph 799; D4 paragraph 801; D4 paragraph 803; D4 paragraph 805–806; D4 paragraph 808; D4 paragraph 810; D4 paragraph 812–813; D4 paragraph 815; D4 paragraph 817; D4 paragraph 819; D4 paragraph 821; D4 paragraph 823; D4 paragraph 825; D4 paragraph 827; D4 paragraph 829; D4 paragraph 831; D4 paragraph 833; D4 paragraph 835; D4 paragraph 837; D4 paragraph 839–840; D4 paragraph 842; D4 paragraph 844; D4 paragraph 846; D4 paragraph 848; D4 paragraph 850; D4 paragraph 854; D4 paragraph 856; D4 paragraph 858; D4 paragraph 860; D4 paragraph 862; D4 paragraph 864; D4 paragraph 866–868; D4 paragraph 870; D4 paragraph 872; D4 paragraph 874; D4 paragraph 876; D4 paragraph 878; D4 paragraph 880; D4 paragraph 882; D4 paragraph 884; D4 paragraph 888–889 |
| `e-024` | DE | 64 | 2 391 | D4 paragraph 819; D4 paragraph 821; D4 paragraph 823; D4 paragraph 825; D4 paragraph 827; D4 paragraph 829; D4 paragraph 831; D4 paragraph 833; D4 paragraph 835; D4 paragraph 837; D4 paragraph 839–840; D4 paragraph 842; D4 paragraph 844; D4 paragraph 846; D4 paragraph 848; D4 paragraph 854; D4 paragraph 856; D4 paragraph 858; D4 paragraph 860; D4 paragraph 862; D4 paragraph 864; D4 paragraph 866; D4 paragraph 870; D4 paragraph 872; D4 paragraph 874; D4 paragraph 876; D4 paragraph 878; D4 paragraph 880; D4 paragraph 882; D4 paragraph 889–891; D4 paragraph 894; D4 paragraph 900; D4 paragraph 902–903; D4 paragraph 905; D4 paragraph 907; D4 paragraph 909; D4 paragraph 911; D4 paragraph 913; D4 paragraph 915–916; D4 paragraph 922; D4 paragraph 926; D4 paragraph 928; D4 paragraph 930; D4 paragraph 936; D4 paragraph 938; D4 paragraph 941–945; D4 paragraph 956; D4 paragraph 959; D4 paragraph 961; D4 paragraph 964; D4 paragraph 966; D4 paragraph 968; D4 paragraph 970; D4 paragraph 972; D4 paragraph 974 |
| `e-025` | EN | 11 | 161 | D1 title 0–10 |
| `e-026` | DE | 11 | 181 | D1 title 0–10 |
| `e-027` | EN | 11 | 143 | D1 title 11–21 |
| `e-028` | DE | 11 | 169 | D1 title 11–21 |
| `e-029` | EN | 11 | 112 | D1 title 22–32 |
| `e-030` | DE | 11 | 109 | D1 title 22–32 |
| `e-031` | EN | 11 | 131 | D1 title 33–43 |
| `e-032` | DE | 11 | 142 | D1 title 33–43 |
| `e-033` | EN | 11 | 113 | D1 title 44–54 |
| `e-034` | DE | 11 | 121 | D1 title 44–54 |
| `e-035` | EN | 11 | 158 | D1 title 55–65 |
| `e-036` | DE | 11 | 162 | D1 title 55–65 |
| `e-037` | EN | 11 | 121 | D1 title 66–76 |
| `e-038` | DE | 11 | 140 | D1 title 66–76 |
| `e-039` | EN | 11 | 119 | D1 title 77–87 |
| `e-040` | DE | 11 | 122 | D1 title 77–87 |

## Token-length histogram

Counts of texts per bin of 32 tokens; total 176 613 tokens over 1 456 texts.

| From | To | Count |
|---|---|---|
| 0 | 31 | 382 |
| 32 | 63 | 296 |
| 64 | 95 | 10 |
| 96 | 127 | 26 |
| 128 | 159 | 66 |
| 160 | 191 | 117 |
| 192 | 223 | 348 |
| 224 | 255 | 202 |
| 256 | 287 | 9 |

## Tokenizer and template

- Tokenizer file: `models/snowflake-arctic-embed-m-v2.0/tokenizer.json`, SHA-256 `f1cc44ad7faaeec47241864835473fd5403f2da94673f3f764a77ebcb0a803ec`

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
