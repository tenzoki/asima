# Request set of Qwen3-Embedding-0.6B

Statement of the frozen request set `bench/requests/Qwen3-Embedding-0.6B/requests.jsonl`, as b.7 of `261109-1831-request-sets-and-comparison-protocol.md` asks for it. The figures below are taken from `facts.json` beside the request file, which `make request-sets` wrote from `bench/requests/sets.toml`. The request file is frozen by `bench/requests/FROZEN.sha256` and is not edited.

## What the set reflects

The row Qwen3-Embedding-0.6B of `### (a) How ax-k2-1 calls each model today`: not present in ax-k2-1. The plan adds the model to the set, and b.1 gives it the same shape as the embedders ax-k2-1 configures.

## Shape

Three blocks of b.1: document ingest, `e-001` to `e-016`, 768 chunks packed with `pack(200, 256, 100)` over D1 to D4 in 16 requests of 4, 8, 8, 16, 16, 24, 32, 32, 48, 48, 64, 64, 80, 96, 132 and 96 chunks; sentence vectors, `e-017` to `e-024`, 64 single paragraphs of D4 per request, 8 to 64 tokens; queries, `e-025` to `e-040`, 11 article titles of D1 to D4 per request, at most 48 tokens, with the role `query`. Every length is counted as b.0 states for `embed`: the model's prefix for the role, the text and the special tokens. The request text carries no prefix; a project applies the prefix the manifest names for the role.

**Languages.** English and German, half each: within each block the requests alternate, odd-numbered English, even-numbered German (b.1).

**Realised figures.** 40 requests, 1 456 texts, 180 683 tokens in all.

## What the set leaves out

- No text over 256 tokens, far under the model's limit of 32 768: the texts over the limit belong to the closeness check sets of step 9.
- The query prefix `Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:` is counted in every query length here and is not in the request text; the project prepends it.
- No call shape of ax-k2-1 is reflected, because ax-k2-1 does not run this model.

## Requests

Per request the language, the number of texts, the token count (the sum over the request's texts) and the units used, as the ranges of unit indices per document from `facts.json` (`spans`; `first` and `last` inclusive, indices count from 0 in the unit list of the document and language). A gap in a paragraph range is a paragraph the packer skipped (alone over `max`) or a text the rule discarded; a packed stream may cross from one act into the next inside a request, which is why a request can name more than one document.

| Request | Language | Texts | Tokens | Units used |
|---|---|---|---|---|
| `e-001` | EN | 4 | 930 | D1 paragraph 0–18 |
| `e-002` | DE | 8 | 1 606 | D1 paragraph 0–9; D1 paragraph 15; D1 paragraph 17–21; D1 paragraph 24–25; D1 paragraph 28–29; D1 paragraph 31–32 |
| `e-003` | EN | 8 | 1 246 | D1 paragraph 19–37 |
| `e-004` | DE | 16 | 3 316 | D1 paragraph 33–53; D1 paragraph 55–58; D1 paragraph 61–67; D1 paragraph 71–77 |
| `e-005` | EN | 16 | 3 099 | D1 paragraph 38–67; D1 paragraph 69–91 |
| `e-006` | DE | 24 | 3 980 | D1 paragraph 78–82; D1 paragraph 84–92; D1 paragraph 97–106; D1 paragraph 110–112; D1 paragraph 114–117; D1 paragraph 119–120; D1 paragraph 127–132; D1 paragraph 136–140; D1 paragraph 146–149 |
| `e-007` | EN | 32 | 6 536 | D1 paragraph 92–103; D1 paragraph 107–149; D1 paragraph 151; D1 paragraph 155–170; D1 paragraph 172–187 |
| `e-008` | DE | 32 | 6 014 | D1 paragraph 152–154; D1 paragraph 156–159; D1 paragraph 163–170; D1 paragraph 172–178; D1 paragraph 181–187; D1 paragraph 189–191; D1 paragraph 193–194; D1 paragraph 196–199; D1 paragraph 205–206; D1 paragraph 217–220; D1 paragraph 222–223; D1 paragraph 225–229; D1 paragraph 237–243; D1 paragraph 248–249 |
| `e-009` | EN | 48 | 9 117 | D1 paragraph 189–208; D1 paragraph 211–219; D1 paragraph 221–242; D1 paragraph 245–256; D1 paragraph 259–280; D1 paragraph 282–318 |
| `e-010` | DE | 48 | 9 257 | D1 paragraph 250–253; D1 paragraph 255–257; D1 paragraph 259–260; D1 paragraph 262–263; D1 paragraph 265–268; D1 paragraph 270–271; D1 paragraph 273–280; D1 paragraph 282–290; D1 paragraph 292–293; D1 paragraph 296–301; D1 paragraph 304–310; D1 paragraph 313–316; D1 paragraph 322–326; D1 paragraph 330–332; D1 paragraph 336–426 |
| `e-011` | EN | 64 | 13 663 | D1 paragraph 319–334; D1 paragraph 336–708 |
| `e-012` | DE | 64 | 13 405 | D1 paragraph 427–523; D1 paragraph 529–667 |
| `e-013` | EN | 80 | 17 093 | D1 paragraph 709–1111 |
| `e-014` | DE | 96 | 19 543 | D1 paragraph 668–677; D1 paragraph 679–822; D1 paragraph 824–831; D1 paragraph 836–848; D1 paragraph 853–970 |
| `e-015` | EN | 132 | 28 012 | D1 paragraph 1112–1357; D1 paragraph 1359–2400 |
| `e-016` | DE | 96 | 19 889 | D1 paragraph 971–974; D1 paragraph 977–1098; D1 paragraph 1100–1140; D1 paragraph 1142–1181; D1 paragraph 1185–1187; D1 paragraph 1189–1207; D1 paragraph 1209–1254 |
| `e-017` | EN | 64 | 2 158 | D4 paragraph 0–7; D4 paragraph 12; D4 paragraph 18; D4 paragraph 30; D4 paragraph 54; D4 paragraph 98; D4 paragraph 166; D4 paragraph 206; D4 paragraph 254; D4 paragraph 296; D4 paragraph 312; D4 paragraph 358; D4 paragraph 364; D4 paragraph 368–369; D4 paragraph 371; D4 paragraph 373; D4 paragraph 375; D4 paragraph 377; D4 paragraph 379; D4 paragraph 381; D4 paragraph 383; D4 paragraph 385–386; D4 paragraph 388; D4 paragraph 390; D4 paragraph 392; D4 paragraph 394; D4 paragraph 396; D4 paragraph 398; D4 paragraph 400; D4 paragraph 402–404; D4 paragraph 406–407; D4 paragraph 409–411; D4 paragraph 413–414; D4 paragraph 418; D4 paragraph 422; D4 paragraph 424; D4 paragraph 426; D4 paragraph 428; D4 paragraph 430; D4 paragraph 432; D4 paragraph 434; D4 paragraph 436; D4 paragraph 438; D4 paragraph 440; D4 paragraph 442; D4 paragraph 444; D4 paragraph 446; D4 paragraph 448; D4 paragraph 450 |
| `e-018` | DE | 64 | 2 365 | D4 paragraph 0–8; D4 paragraph 54; D4 paragraph 98; D4 paragraph 254; D4 paragraph 364; D4 paragraph 369; D4 paragraph 371; D4 paragraph 373; D4 paragraph 375; D4 paragraph 377; D4 paragraph 379; D4 paragraph 381; D4 paragraph 383; D4 paragraph 385–386; D4 paragraph 390; D4 paragraph 392; D4 paragraph 394; D4 paragraph 396; D4 paragraph 398; D4 paragraph 400; D4 paragraph 406–407; D4 paragraph 410–411; D4 paragraph 414; D4 paragraph 418; D4 paragraph 428; D4 paragraph 430; D4 paragraph 432; D4 paragraph 436; D4 paragraph 444; D4 paragraph 446; D4 paragraph 448; D4 paragraph 450; D4 paragraph 454; D4 paragraph 456; D4 paragraph 458; D4 paragraph 466; D4 paragraph 468; D4 paragraph 472; D4 paragraph 474; D4 paragraph 476; D4 paragraph 478; D4 paragraph 480; D4 paragraph 482; D4 paragraph 490; D4 paragraph 492; D4 paragraph 500; D4 paragraph 504; D4 paragraph 516; D4 paragraph 518; D4 paragraph 520; D4 paragraph 522; D4 paragraph 524; D4 paragraph 526 |
| `e-019` | EN | 64 | 2 336 | D4 paragraph 452; D4 paragraph 454; D4 paragraph 456; D4 paragraph 458; D4 paragraph 462; D4 paragraph 464; D4 paragraph 466; D4 paragraph 468; D4 paragraph 470; D4 paragraph 472; D4 paragraph 474; D4 paragraph 476; D4 paragraph 478; D4 paragraph 480; D4 paragraph 482; D4 paragraph 484; D4 paragraph 486; D4 paragraph 490; D4 paragraph 492; D4 paragraph 494; D4 paragraph 496; D4 paragraph 498; D4 paragraph 500; D4 paragraph 502; D4 paragraph 504; D4 paragraph 506; D4 paragraph 508; D4 paragraph 510; D4 paragraph 514; D4 paragraph 516; D4 paragraph 518; D4 paragraph 520; D4 paragraph 522; D4 paragraph 524; D4 paragraph 526; D4 paragraph 528; D4 paragraph 530; D4 paragraph 532; D4 paragraph 534; D4 paragraph 542; D4 paragraph 544; D4 paragraph 546; D4 paragraph 548; D4 paragraph 550; D4 paragraph 552; D4 paragraph 554; D4 paragraph 556; D4 paragraph 558; D4 paragraph 560; D4 paragraph 564; D4 paragraph 568; D4 paragraph 570; D4 paragraph 572; D4 paragraph 574; D4 paragraph 582; D4 paragraph 584; D4 paragraph 588; D4 paragraph 590; D4 paragraph 594; D4 paragraph 596; D4 paragraph 598; D4 paragraph 601; D4 paragraph 604; D4 paragraph 606 |
| `e-020` | DE | 64 | 2 729 | D4 paragraph 528; D4 paragraph 530; D4 paragraph 542; D4 paragraph 548; D4 paragraph 550; D4 paragraph 552; D4 paragraph 554; D4 paragraph 556; D4 paragraph 560; D4 paragraph 564; D4 paragraph 574; D4 paragraph 582; D4 paragraph 584; D4 paragraph 596; D4 paragraph 598; D4 paragraph 601; D4 paragraph 604; D4 paragraph 606; D4 paragraph 614; D4 paragraph 617; D4 paragraph 620; D4 paragraph 622; D4 paragraph 624; D4 paragraph 626; D4 paragraph 630–631; D4 paragraph 639; D4 paragraph 642; D4 paragraph 644; D4 paragraph 646; D4 paragraph 648; D4 paragraph 650; D4 paragraph 662; D4 paragraph 664; D4 paragraph 666; D4 paragraph 668; D4 paragraph 671; D4 paragraph 673; D4 paragraph 676; D4 paragraph 679; D4 paragraph 681; D4 paragraph 683; D4 paragraph 685–686; D4 paragraph 689; D4 paragraph 691; D4 paragraph 693; D4 paragraph 695; D4 paragraph 698; D4 paragraph 703; D4 paragraph 705; D4 paragraph 707; D4 paragraph 709; D4 paragraph 711; D4 paragraph 713; D4 paragraph 717; D4 paragraph 719; D4 paragraph 724; D4 paragraph 726; D4 paragraph 730; D4 paragraph 732; D4 paragraph 735–736; D4 paragraph 740 |
| `e-021` | EN | 64 | 2 217 | D4 paragraph 614–615; D4 paragraph 617; D4 paragraph 620–622; D4 paragraph 624; D4 paragraph 626; D4 paragraph 628; D4 paragraph 630–631; D4 paragraph 637; D4 paragraph 639; D4 paragraph 641–642; D4 paragraph 644; D4 paragraph 646; D4 paragraph 648; D4 paragraph 650; D4 paragraph 654; D4 paragraph 656; D4 paragraph 658; D4 paragraph 660; D4 paragraph 662; D4 paragraph 664; D4 paragraph 666; D4 paragraph 668–669; D4 paragraph 671; D4 paragraph 673; D4 paragraph 676–677; D4 paragraph 679; D4 paragraph 681; D4 paragraph 683; D4 paragraph 685–686; D4 paragraph 688–689; D4 paragraph 691; D4 paragraph 693; D4 paragraph 695–698; D4 paragraph 700–703; D4 paragraph 707; D4 paragraph 709; D4 paragraph 711; D4 paragraph 713; D4 paragraph 715; D4 paragraph 717; D4 paragraph 719; D4 paragraph 721; D4 paragraph 724; D4 paragraph 726; D4 paragraph 728; D4 paragraph 730; D4 paragraph 732; D4 paragraph 735–736 |
| `e-022` | DE | 64 | 2 466 | D4 paragraph 743; D4 paragraph 745; D4 paragraph 747–748; D4 paragraph 750; D4 paragraph 752; D4 paragraph 754; D4 paragraph 756; D4 paragraph 759; D4 paragraph 761; D4 paragraph 763; D4 paragraph 765; D4 paragraph 771; D4 paragraph 773; D4 paragraph 775; D4 paragraph 777; D4 paragraph 779; D4 paragraph 790; D4 paragraph 792; D4 paragraph 799; D4 paragraph 801; D4 paragraph 803; D4 paragraph 808; D4 paragraph 810; D4 paragraph 812–813; D4 paragraph 815; D4 paragraph 817; D4 paragraph 821; D4 paragraph 823; D4 paragraph 825; D4 paragraph 827; D4 paragraph 829; D4 paragraph 831; D4 paragraph 833; D4 paragraph 835; D4 paragraph 837; D4 paragraph 839; D4 paragraph 842; D4 paragraph 844; D4 paragraph 846; D4 paragraph 848; D4 paragraph 854; D4 paragraph 856; D4 paragraph 858; D4 paragraph 862; D4 paragraph 864; D4 paragraph 866; D4 paragraph 870; D4 paragraph 872; D4 paragraph 874; D4 paragraph 876; D4 paragraph 878; D4 paragraph 880; D4 paragraph 889–891; D4 paragraph 894; D4 paragraph 903; D4 paragraph 905; D4 paragraph 907; D4 paragraph 909; D4 paragraph 911; D4 paragraph 913 |
| `e-023` | EN | 64 | 2 101 | D4 paragraph 740–741; D4 paragraph 743; D4 paragraph 745; D4 paragraph 747–748; D4 paragraph 750; D4 paragraph 752; D4 paragraph 754; D4 paragraph 756; D4 paragraph 758–759; D4 paragraph 761; D4 paragraph 763; D4 paragraph 767; D4 paragraph 769; D4 paragraph 771; D4 paragraph 773; D4 paragraph 775; D4 paragraph 777; D4 paragraph 779; D4 paragraph 781; D4 paragraph 783; D4 paragraph 785–786; D4 paragraph 788; D4 paragraph 790; D4 paragraph 792–793; D4 paragraph 795; D4 paragraph 797; D4 paragraph 799; D4 paragraph 801; D4 paragraph 803; D4 paragraph 805–806; D4 paragraph 808–810; D4 paragraph 812–813; D4 paragraph 815; D4 paragraph 817; D4 paragraph 819; D4 paragraph 821; D4 paragraph 823; D4 paragraph 825; D4 paragraph 827; D4 paragraph 829; D4 paragraph 831; D4 paragraph 833; D4 paragraph 835; D4 paragraph 837; D4 paragraph 839–840; D4 paragraph 842; D4 paragraph 844; D4 paragraph 846; D4 paragraph 848; D4 paragraph 850; D4 paragraph 854; D4 paragraph 856; D4 paragraph 858; D4 paragraph 860 |
| `e-024` | DE | 64 | 2 732 | D4 paragraph 930; D4 paragraph 936; D4 paragraph 938; D4 paragraph 943; D4 paragraph 959; D4 paragraph 961; D4 paragraph 964; D4 paragraph 966; D4 paragraph 968; D4 paragraph 972; D4 paragraph 974; D4 paragraph 983–984; D4 paragraph 986; D4 paragraph 988; D4 paragraph 991; D4 paragraph 996; D4 paragraph 1010–1011; D4 paragraph 1013; D4 paragraph 1016; D4 paragraph 1019–1020; D4 paragraph 1025; D4 paragraph 1027; D4 paragraph 1029; D4 paragraph 1033; D4 paragraph 1045; D4 paragraph 1049–1050; D4 paragraph 1053–1054; D4 paragraph 1065; D4 paragraph 1067; D4 paragraph 1069; D4 paragraph 1071; D4 paragraph 1074–1075; D4 paragraph 1085; D4 paragraph 1087–1088; D4 paragraph 1090; D4 paragraph 1092; D4 paragraph 1094; D4 paragraph 1096; D4 paragraph 1104; D4 paragraph 1109–1110; D4 paragraph 1112; D4 paragraph 1116; D4 paragraph 1118; D4 paragraph 1121; D4 paragraph 1123; D4 paragraph 1127; D4 paragraph 1133; D4 paragraph 1140; D4 paragraph 1150; D4 paragraph 1152; D4 paragraph 1154; D4 paragraph 1156–1158; D4 paragraph 1167; D4 paragraph 1169 |
| `e-025` | EN | 11 | 298 | D1 title 0–10 |
| `e-026` | DE | 11 | 384 | D1 title 0–7; D1 title 9–11 |
| `e-027` | EN | 11 | 284 | D1 title 11–21 |
| `e-028` | DE | 11 | 328 | D1 title 12–15; D1 title 17–23 |
| `e-029` | EN | 11 | 263 | D1 title 22–32 |
| `e-030` | DE | 11 | 308 | D1 title 24–34 |
| `e-031` | EN | 11 | 273 | D1 title 33–43 |
| `e-032` | DE | 11 | 336 | D1 title 35–45 |
| `e-033` | EN | 11 | 264 | D1 title 44–54 |
| `e-034` | DE | 11 | 304 | D1 title 46–56 |
| `e-035` | EN | 11 | 300 | D1 title 55–65 |
| `e-036` | DE | 11 | 336 | D1 title 57–62; D1 title 64–68 |
| `e-037` | EN | 11 | 273 | D1 title 66–76 |
| `e-038` | DE | 11 | 343 | D1 title 69–79 |
| `e-039` | EN | 11 | 271 | D1 title 77–87 |
| `e-040` | DE | 11 | 308 | D1 title 80–90 |

## Token-length histogram

Counts of texts per bin of 32 tokens; total 180 683 tokens over 1 456 texts.

| From | To | Count |
|---|---|---|
| 0 | 31 | 335 |
| 32 | 63 | 341 |
| 64 | 95 | 12 |
| 96 | 127 | 33 |
| 128 | 159 | 67 |
| 160 | 191 | 112 |
| 192 | 223 | 317 |
| 224 | 255 | 238 |
| 256 | 287 | 1 |

## Tokenizer and template

- Tokenizer file: `models/Qwen3-Embedding-0.6B/tokenizer.json`, SHA-256 `def76fb086971c7867b829c23a26261e38d9d74e02139253b38aeb9df8b4b50a`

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
