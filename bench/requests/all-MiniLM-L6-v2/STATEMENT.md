# Request set of all-MiniLM-L6-v2

Statement of the frozen request set `bench/requests/all-MiniLM-L6-v2/requests.jsonl`, as b.7 of `261109-1831-request-sets-and-comparison-protocol.md` asks for it. The figures below are taken from `facts.json` beside the request file, which `make request-sets` wrote from `bench/requests/sets.toml`. The request file is frozen by `bench/requests/FROZEN.sha256` and is not edited.

## What the set reflects

The row all-MiniLM-L6-v2 of `### (a) How ax-k2-1 calls each model today`: configured in ax-k2-1 and selectable by the build variable `EMBEDDER`, not active; the embedder code path with one text per call, mean pooling, no prefix, a cap of 256 tokens and 384 dimensions. The set takes the shape of the active embedder's workload, as b.1 rules: chunks packed to ax-k2-1's budgets, one sentence per vector and eleven retrieval queries per populate call.

## Shape

Three blocks of b.1: document ingest, `e-001` to `e-016`, 768 chunks packed with `pack(200, 256, 100)` over D1 to D4 in 16 requests of 4, 8, 8, 16, 16, 24, 32, 32, 48, 48, 64, 64, 80, 96, 132 and 96 chunks; sentence vectors, `e-017` to `e-024`, 64 single paragraphs of D4 per request, 8 to 64 tokens; queries, `e-025` to `e-040`, 11 article titles of D1 to D4 per request, at most 48 tokens, with the role `query`. Every length is counted as b.0 states for `embed`: the model's prefix for the role, the text and the special tokens. The request text carries no prefix; a project applies the prefix the manifest names for the role.

**Languages.** English only in every request, because ax-k2-1 declares the single script `Latin` for this model (b.1).

**Realised figures.** 40 requests, 1 456 texts, 179 386 tokens in all.

## What the set leaves out

- No text over the model's limit of 256 tokens and none over ax-k2-1's refusal cap of 512: the texts over the limit belong to the closeness check sets of step 9.
- The padding to a fixed 128 tokens that ax-k2-1's bundled tokenizer file applies is a property of the ONNX Runtime runner, not of the texts; the set carries unpadded text.
- The counts here were taken with the publisher's `tokenizer.json`, which is not the file ONNX Runtime runs with (`Xenova/all-MiniLM-L6-v2`); the runner's own count may differ.

## Requests

Per request the language, the number of texts, the token count (the sum over the request's texts) and the units used, as the ranges of unit indices per document from `facts.json` (`spans`; `first` and `last` inclusive, indices count from 0 in the unit list of the document and language). A gap in a paragraph range is a paragraph the packer skipped (alone over `max`) or a text the rule discarded; a packed stream may cross from one act into the next inside a request, which is why a request can name more than one document.

| Request | Language | Texts | Tokens | Units used |
|---|---|---|---|---|
| `e-001` | EN | 4 | 788 | D1 paragraph 0–17 |
| `e-002` | EN | 8 | 1 373 | D1 paragraph 18–37 |
| `e-003` | EN | 8 | 1 666 | D1 paragraph 38–67 |
| `e-004` | EN | 16 | 3 366 | D1 paragraph 68–103; D1 paragraph 107–118 |
| `e-005` | EN | 16 | 3 324 | D1 paragraph 119–129; D1 paragraph 133–149; D1 paragraph 155–166 |
| `e-006` | EN | 24 | 4 450 | D1 paragraph 167–170; D1 paragraph 172–187; D1 paragraph 189–208; D1 paragraph 211–219; D1 paragraph 221–232 |
| `e-007` | EN | 32 | 6 142 | D1 paragraph 233–242; D1 paragraph 245–255; D1 paragraph 259–280; D1 paragraph 282–320 |
| `e-008` | EN | 32 | 6 861 | D1 paragraph 321–334; D1 paragraph 336–526 |
| `e-009` | EN | 48 | 10 386 | D1 paragraph 527–800 |
| `e-010` | EN | 48 | 10 394 | D1 paragraph 801–1055 |
| `e-011` | EN | 64 | 13 469 | D1 paragraph 1056–1427 |
| `e-012` | EN | 64 | 13 642 | D1 paragraph 1428–2175 |
| `e-013` | EN | 80 | 16 607 | D1 paragraph 2176–3519 |
| `e-014` | EN | 96 | 19 285 | D1 paragraph 3520–4191; D1 paragraph 4202–4297; D1 paragraph 4299–4377; D2 paragraph 0–26; D2 paragraph 28–32; D2 paragraph 34–41; D2 paragraph 45–50; D2 paragraph 55–79; D2 paragraph 81–84; D2 paragraph 87–97; D2 paragraph 99–101; D2 paragraph 106–107; D2 paragraph 109; D2 paragraph 112–113; D2 paragraph 116–134; D2 paragraph 140–143; D2 paragraph 146–150; D2 paragraph 152–154; D2 paragraph 157–164; D2 paragraph 166; D2 paragraph 173–189; D2 paragraph 193–197 |
| `e-015` | EN | 132 | 27 671 | D2 paragraph 198–225; D2 paragraph 227–232; D2 paragraph 235–236; D2 paragraph 240–256; D2 paragraph 258–263; D2 paragraph 269–294; D2 paragraph 298–301; D2 paragraph 307–310; D2 paragraph 312–315; D2 paragraph 320–322; D2 paragraph 324–1025 |
| `e-016` | EN | 96 | 20 130 | D2 paragraph 1026–1319; D2 paragraph 1321–1535; D3 paragraph 0–30; D3 paragraph 32–47; D3 paragraph 49; D3 paragraph 52–56; D3 paragraph 60–69 |
| `e-017` | EN | 64 | 2 159 | D4 paragraph 0–7; D4 paragraph 18; D4 paragraph 30; D4 paragraph 54; D4 paragraph 98; D4 paragraph 166; D4 paragraph 206; D4 paragraph 254; D4 paragraph 296; D4 paragraph 312; D4 paragraph 352; D4 paragraph 358; D4 paragraph 364; D4 paragraph 368; D4 paragraph 371; D4 paragraph 373; D4 paragraph 375; D4 paragraph 377; D4 paragraph 379; D4 paragraph 381; D4 paragraph 383; D4 paragraph 385–386; D4 paragraph 388; D4 paragraph 390; D4 paragraph 392; D4 paragraph 394; D4 paragraph 396; D4 paragraph 398; D4 paragraph 400; D4 paragraph 402–404; D4 paragraph 406–407; D4 paragraph 409–411; D4 paragraph 413–414; D4 paragraph 418; D4 paragraph 422; D4 paragraph 424; D4 paragraph 426; D4 paragraph 428; D4 paragraph 430; D4 paragraph 432; D4 paragraph 434; D4 paragraph 436; D4 paragraph 438; D4 paragraph 440; D4 paragraph 442; D4 paragraph 444; D4 paragraph 446; D4 paragraph 448; D4 paragraph 450; D4 paragraph 452 |
| `e-018` | EN | 64 | 2 345 | D4 paragraph 454; D4 paragraph 456; D4 paragraph 458; D4 paragraph 462; D4 paragraph 464; D4 paragraph 466; D4 paragraph 468; D4 paragraph 470; D4 paragraph 472; D4 paragraph 474; D4 paragraph 476; D4 paragraph 478; D4 paragraph 480; D4 paragraph 482; D4 paragraph 484; D4 paragraph 486; D4 paragraph 488; D4 paragraph 490; D4 paragraph 492; D4 paragraph 494; D4 paragraph 496; D4 paragraph 498; D4 paragraph 500; D4 paragraph 502; D4 paragraph 504; D4 paragraph 506; D4 paragraph 508; D4 paragraph 510; D4 paragraph 514; D4 paragraph 516; D4 paragraph 518; D4 paragraph 520; D4 paragraph 522; D4 paragraph 524; D4 paragraph 526; D4 paragraph 528; D4 paragraph 530; D4 paragraph 532; D4 paragraph 534; D4 paragraph 542; D4 paragraph 544; D4 paragraph 546; D4 paragraph 548; D4 paragraph 550; D4 paragraph 552; D4 paragraph 554; D4 paragraph 556; D4 paragraph 558; D4 paragraph 560; D4 paragraph 564; D4 paragraph 568; D4 paragraph 570; D4 paragraph 572; D4 paragraph 574; D4 paragraph 582; D4 paragraph 584; D4 paragraph 588; D4 paragraph 594; D4 paragraph 596; D4 paragraph 598; D4 paragraph 601; D4 paragraph 604; D4 paragraph 606; D4 paragraph 614 |
| `e-019` | EN | 64 | 2 277 | D4 paragraph 615; D4 paragraph 617; D4 paragraph 620–622; D4 paragraph 624; D4 paragraph 626; D4 paragraph 628; D4 paragraph 630–631; D4 paragraph 637; D4 paragraph 639; D4 paragraph 641–642; D4 paragraph 644; D4 paragraph 646; D4 paragraph 648; D4 paragraph 650; D4 paragraph 654; D4 paragraph 656; D4 paragraph 658; D4 paragraph 662; D4 paragraph 664; D4 paragraph 666; D4 paragraph 668–669; D4 paragraph 671; D4 paragraph 673; D4 paragraph 676–677; D4 paragraph 679; D4 paragraph 681; D4 paragraph 683; D4 paragraph 685–686; D4 paragraph 688–689; D4 paragraph 691; D4 paragraph 693; D4 paragraph 695–698; D4 paragraph 700–703; D4 paragraph 707; D4 paragraph 709; D4 paragraph 711; D4 paragraph 713; D4 paragraph 715; D4 paragraph 717; D4 paragraph 719; D4 paragraph 721; D4 paragraph 724; D4 paragraph 726; D4 paragraph 728; D4 paragraph 730; D4 paragraph 732; D4 paragraph 735–736; D4 paragraph 739–740 |
| `e-020` | EN | 64 | 2 056 | D4 paragraph 741; D4 paragraph 743; D4 paragraph 745; D4 paragraph 747–748; D4 paragraph 750; D4 paragraph 752; D4 paragraph 754; D4 paragraph 756; D4 paragraph 758–759; D4 paragraph 761; D4 paragraph 763; D4 paragraph 769; D4 paragraph 771; D4 paragraph 773; D4 paragraph 775; D4 paragraph 777; D4 paragraph 779; D4 paragraph 781; D4 paragraph 783; D4 paragraph 785–786; D4 paragraph 788; D4 paragraph 790; D4 paragraph 792–793; D4 paragraph 795; D4 paragraph 797; D4 paragraph 799; D4 paragraph 801; D4 paragraph 803; D4 paragraph 805–806; D4 paragraph 808; D4 paragraph 810; D4 paragraph 812–813; D4 paragraph 815; D4 paragraph 817; D4 paragraph 819; D4 paragraph 821; D4 paragraph 823; D4 paragraph 825; D4 paragraph 827; D4 paragraph 829; D4 paragraph 831; D4 paragraph 833; D4 paragraph 835; D4 paragraph 837; D4 paragraph 839–840; D4 paragraph 842; D4 paragraph 844; D4 paragraph 846; D4 paragraph 848; D4 paragraph 850; D4 paragraph 854; D4 paragraph 856; D4 paragraph 858; D4 paragraph 860; D4 paragraph 862; D4 paragraph 864; D4 paragraph 866 |
| `e-021` | EN | 64 | 2 529 | D4 paragraph 867–868; D4 paragraph 870; D4 paragraph 872; D4 paragraph 874; D4 paragraph 876; D4 paragraph 878; D4 paragraph 880–882; D4 paragraph 884; D4 paragraph 888–891; D4 paragraph 894; D4 paragraph 900; D4 paragraph 902–903; D4 paragraph 905; D4 paragraph 907; D4 paragraph 909; D4 paragraph 911; D4 paragraph 913; D4 paragraph 915–916; D4 paragraph 919; D4 paragraph 922; D4 paragraph 924–926; D4 paragraph 928; D4 paragraph 930; D4 paragraph 932; D4 paragraph 936; D4 paragraph 938; D4 paragraph 941–945; D4 paragraph 949; D4 paragraph 952; D4 paragraph 956; D4 paragraph 958–959; D4 paragraph 961; D4 paragraph 964; D4 paragraph 966; D4 paragraph 968; D4 paragraph 970; D4 paragraph 972; D4 paragraph 974; D4 paragraph 978–986; D4 paragraph 988–989 |
| `e-022` | EN | 64 | 2 470 | D4 paragraph 991–992; D4 paragraph 996–998; D4 paragraph 1003–1005; D4 paragraph 1007; D4 paragraph 1009–1013; D4 paragraph 1015–1020; D4 paragraph 1023–1025; D4 paragraph 1027; D4 paragraph 1029; D4 paragraph 1031; D4 paragraph 1033; D4 paragraph 1035–1036; D4 paragraph 1038; D4 paragraph 1041; D4 paragraph 1043; D4 paragraph 1045–1050; D4 paragraph 1052–1055; D4 paragraph 1059; D4 paragraph 1061; D4 paragraph 1065; D4 paragraph 1067; D4 paragraph 1069; D4 paragraph 1071; D4 paragraph 1074–1076; D4 paragraph 1081; D4 paragraph 1085; D4 paragraph 1087–1088; D4 paragraph 1090; D4 paragraph 1092; D4 paragraph 1094; D4 paragraph 1096; D4 paragraph 1098; D4 paragraph 1102; D4 paragraph 1104; D4 paragraph 1106; D4 paragraph 1109 |
| `e-023` | EN | 64 | 2 412 | D4 paragraph 1110; D4 paragraph 1112; D4 paragraph 1114; D4 paragraph 1116; D4 paragraph 1118; D4 paragraph 1120–1121; D4 paragraph 1123; D4 paragraph 1125–1127; D4 paragraph 1131; D4 paragraph 1133–1134; D4 paragraph 1138–1141; D4 paragraph 1144; D4 paragraph 1146; D4 paragraph 1150; D4 paragraph 1152; D4 paragraph 1154; D4 paragraph 1156–1158; D4 paragraph 1164–1165; D4 paragraph 1167; D4 paragraph 1169; D4 paragraph 1171–1172; D4 paragraph 1177–1178; D4 paragraph 1180–1181; D4 paragraph 1187; D4 paragraph 1189; D4 paragraph 1191; D4 paragraph 1193; D4 paragraph 1195; D4 paragraph 1197–1201; D4 paragraph 1204; D4 paragraph 1206; D4 paragraph 1208; D4 paragraph 1210–1212; D4 paragraph 1214; D4 paragraph 1216; D4 paragraph 1218; D4 paragraph 1220; D4 paragraph 1222; D4 paragraph 1224–1226; D4 paragraph 1228; D4 paragraph 1230; D4 paragraph 1232; D4 paragraph 1235 |
| `e-024` | EN | 64 | 2 313 | D4 paragraph 1239–1242; D4 paragraph 1245–1247; D4 paragraph 1251; D4 paragraph 1254; D4 paragraph 1256; D4 paragraph 1258; D4 paragraph 1260; D4 paragraph 1262; D4 paragraph 1264; D4 paragraph 1268–1269; D4 paragraph 1273; D4 paragraph 1275; D4 paragraph 1277; D4 paragraph 1279–1281; D4 paragraph 1283; D4 paragraph 1285; D4 paragraph 1287; D4 paragraph 1289; D4 paragraph 1291; D4 paragraph 1297; D4 paragraph 1299; D4 paragraph 1302; D4 paragraph 1304; D4 paragraph 1306; D4 paragraph 1308; D4 paragraph 1312; D4 paragraph 1314; D4 paragraph 1316; D4 paragraph 1320; D4 paragraph 1322; D4 paragraph 1324; D4 paragraph 1326; D4 paragraph 1328; D4 paragraph 1330; D4 paragraph 1332; D4 paragraph 1336–1340; D4 paragraph 1342; D4 paragraph 1348; D4 paragraph 1350; D4 paragraph 1354; D4 paragraph 1360; D4 paragraph 1362; D4 paragraph 1366–1368; D4 paragraph 1370; D4 paragraph 1372; D4 paragraph 1374; D4 paragraph 1376; D4 paragraph 1378–1380 |
| `e-025` | EN | 11 | 101 | D1 title 0–10 |
| `e-026` | EN | 11 | 84 | D1 title 11–21 |
| `e-027` | EN | 11 | 62 | D1 title 22–32 |
| `e-028` | EN | 11 | 73 | D1 title 33–43 |
| `e-029` | EN | 11 | 63 | D1 title 44–54 |
| `e-030` | EN | 11 | 98 | D1 title 55–65 |
| `e-031` | EN | 11 | 73 | D1 title 66–76 |
| `e-032` | EN | 11 | 67 | D1 title 77–87 |
| `e-033` | EN | 11 | 57 | D1 title 88–93; D2 title 0–2; D2 title 4–5 |
| `e-034` | EN | 11 | 131 | D2 title 6–16 |
| `e-035` | EN | 11 | 85 | D2 title 17–27 |
| `e-036` | EN | 11 | 87 | D2 title 28–38 |
| `e-037` | EN | 11 | 81 | D2 title 39–49 |
| `e-038` | EN | 11 | 67 | D2 title 50–60 |
| `e-039` | EN | 11 | 56 | D2 title 61–64; D2 title 66–67; D2 title 69–73 |
| `e-040` | EN | 11 | 86 | D2 title 74; D2 title 76–85 |

## Token-length histogram

Counts of texts per bin of 32 tokens; total 179 386 tokens over 1 456 texts.

| From | To | Count |
|---|---|---|
| 0 | 31 | 383 |
| 32 | 63 | 300 |
| 64 | 95 | 5 |
| 96 | 127 | 19 |
| 128 | 159 | 39 |
| 160 | 191 | 82 |
| 192 | 223 | 415 |
| 224 | 255 | 209 |
| 256 | 287 | 4 |

## Tokenizer and template

- Tokenizer file: `models/all-MiniLM-L6-v2/tokenizer.json`, SHA-256 `be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037`

## Source pages

The pages the description's blocks name, each with the SHA-256 of the fetched bytes and the fetch date from `bench/sources/pages.json`. The column "Text in this set" says whether the stream drew a unit from the page; a block names its documents in order and a stream reaches the next act only when the one before it is used up.

| Key | CELEX | Language | SHA-256 | Fetched | Text in this set |
|---|---|---|---|---|---|
| D1 | 32014L0024 | EN | `a147a5331a3165242fa2320972dd0037d80f9e8a575987af0dcbf72dfb5595a3` | 2026-11-09 | yes |
| D2 | 32016R0679 | EN | `a71de7849b9f605e64ac08bd7c27826a229f195ca9b6b99a941f520dc60bd577` | 2026-11-09 | yes |
| D3 | 32022R2554 | EN | `7d6a9c6f8bae71e379f4b14c1ecf457c6f84de83fc394ff53609272d423569fb` | 2026-11-09 | yes |
| D4 | 32024R1689 | EN | `80c985c19fac7ec4eef9223085a8191a0ec92e9576a82896b2be74d52bd4f9a8` | 2026-11-09 | yes |

## Attribution

Every text comes from the acts above as EUR-Lex publishes them; nothing of ax-k2-1 is copied. The system message, the user message and the hypotheses, where the set has them, were written for the report.

Source: EUR-Lex, © European Union, https://eur-lex.europa.eu, CELEX 32014L0024, EN, fetched 2026-11-09; text extracted and cut into units, otherwise unchanged.

Source: EUR-Lex, © European Union, https://eur-lex.europa.eu, CELEX 32016R0679, EN, fetched 2026-11-09; text extracted and cut into units, otherwise unchanged.

Source: EUR-Lex, © European Union, https://eur-lex.europa.eu, CELEX 32022R2554, EN, fetched 2026-11-09; text extracted and cut into units, otherwise unchanged.

Source: EUR-Lex, © European Union, https://eur-lex.europa.eu, CELEX 32024R1689, EN, fetched 2026-11-09; text extracted and cut into units, otherwise unchanged.
