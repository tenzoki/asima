# Request set of bge-m3-zeroshot-v2.0-c

Statement of the frozen request set `bench/requests/bge-m3-zeroshot-v2.0-c/requests.jsonl`, as b.7 of `261109-1831-request-sets-and-comparison-protocol.md` asks for it. The figures below are taken from `facts.json` beside the request file, which `make request-sets` wrote from `bench/requests/sets.toml`. The request file is frozen by `bench/requests/FROZEN.sha256` and is not edited.

## What the set reflects

The row bge-m3-zeroshot-v2.0-c of `### (a) How ax-k2-1 calls each model today`: active on routes R1 to R3; one pair per call in the form `<s> premise </s></s> hypothesis </s>`, two passes per sentence, one per fixed hypothesis, at most 512 tokens per pair where a longer pair is refused, softmax over two labels.

## Shape

One block of b.4: `p-001` to `p-016`, 32 premises per request, each paired with both hypotheses, so 64 pairs per request and 1 024 pairs. Premises are single paragraphs of D1 in document order whose length without special tokens is 8 to 64 tokens. The hypotheses are two fixed English sentences written for the report: `This sentence imposes an obligation on a contracting authority.` and `This sentence grants a right to an economic operator.` Inside a request the order is premise 1 with hypothesis 1, premise 1 with hypothesis 2, premise 2 with hypothesis 1, and so on. The length of a pair is counted as b.0 states for `label_pairs`: the pair as the model encodes it, special tokens included.

**Languages.** English and German premises: the requests alternate, odd-numbered English, even-numbered German; the hypotheses stay English in every pair (b.4).

**Realised figures.** 16 requests, 1 024 pairs, 55 388 tokens in all.

## What the set leaves out

- No pair approaches the model's cap of 512 tokens at which ax-k2-1 refuses a pair; a pair over the cap belongs to the closeness check sets of step 9.
- ax-k2-1's two passes per sentence are reflected in the pair order, not in two requests; a project may batch the pairs of one request.

## Requests

Per request the language, the number of pairs, the token count (the sum over the request's pairs) and the units used, as the ranges of unit indices per document from `facts.json` (`spans`; `first` and `last` inclusive, indices count from 0 in the unit list of the document and language). A gap in a paragraph range is a paragraph the packer skipped (alone over `max`) or a text the rule discarded; a packed stream may cross from one act into the next inside a request, which is why a request can name more than one document.

| Request | Language | Pairs | Tokens | Units used |
|---|---|---|---|---|
| `p-001` | EN | 64 | 3 786 | D1 paragraph 0–6; D1 paragraph 13; D1 paragraph 20; D1 paragraph 26; D1 paragraph 46; D1 paragraph 58; D1 paragraph 73–74; D1 paragraph 80; D1 paragraph 111; D1 paragraph 121; D1 paragraph 124; D1 paragraph 127; D1 paragraph 129; D1 paragraph 131; D1 paragraph 136–137; D1 paragraph 154; D1 paragraph 196–197; D1 paragraph 201; D1 paragraph 218; D1 paragraph 227; D1 paragraph 236; D1 paragraph 242; D1 paragraph 255 |
| `p-002` | DE | 64 | 3 352 | D1 paragraph 0–7; D1 paragraph 74; D1 paragraph 80; D1 paragraph 121; D1 paragraph 124; D1 paragraph 131; D1 paragraph 136–137; D1 paragraph 154; D1 paragraph 197; D1 paragraph 201; D1 paragraph 227; D1 paragraph 242; D1 paragraph 255; D1 paragraph 277; D1 paragraph 282; D1 paragraph 284; D1 paragraph 337; D1 paragraph 343; D1 paragraph 348; D1 paragraph 352; D1 paragraph 355–356; D1 paragraph 358; D1 paragraph 360 |
| `p-003` | EN | 64 | 3 318 | D1 paragraph 256; D1 paragraph 277; D1 paragraph 282; D1 paragraph 284; D1 paragraph 302; D1 paragraph 337; D1 paragraph 343; D1 paragraph 348; D1 paragraph 352; D1 paragraph 355–358; D1 paragraph 360; D1 paragraph 362; D1 paragraph 364; D1 paragraph 366; D1 paragraph 368; D1 paragraph 370; D1 paragraph 372; D1 paragraph 378; D1 paragraph 380; D1 paragraph 382; D1 paragraph 384; D1 paragraph 386; D1 paragraph 388; D1 paragraph 390; D1 paragraph 392; D1 paragraph 394; D1 paragraph 396; D1 paragraph 398; D1 paragraph 402 |
| `p-004` | DE | 64 | 3 156 | D1 paragraph 362; D1 paragraph 364; D1 paragraph 366; D1 paragraph 368; D1 paragraph 370; D1 paragraph 372; D1 paragraph 378; D1 paragraph 380; D1 paragraph 382; D1 paragraph 384; D1 paragraph 386; D1 paragraph 388; D1 paragraph 392; D1 paragraph 396; D1 paragraph 398; D1 paragraph 402; D1 paragraph 404; D1 paragraph 406; D1 paragraph 408; D1 paragraph 410; D1 paragraph 412; D1 paragraph 414; D1 paragraph 416; D1 paragraph 418; D1 paragraph 420; D1 paragraph 422; D1 paragraph 430; D1 paragraph 432; D1 paragraph 434–435; D1 paragraph 438–439 |
| `p-005` | EN | 64 | 3 434 | D1 paragraph 404; D1 paragraph 406; D1 paragraph 408; D1 paragraph 410; D1 paragraph 412; D1 paragraph 414; D1 paragraph 416; D1 paragraph 418; D1 paragraph 420; D1 paragraph 422; D1 paragraph 426; D1 paragraph 430; D1 paragraph 432; D1 paragraph 434–436; D1 paragraph 438–439; D1 paragraph 444–445; D1 paragraph 447; D1 paragraph 453–457; D1 paragraph 460; D1 paragraph 462–466 |
| `p-006` | DE | 64 | 3 618 | D1 paragraph 444–445; D1 paragraph 447; D1 paragraph 453–457; D1 paragraph 460; D1 paragraph 462–466; D1 paragraph 468; D1 paragraph 470; D1 paragraph 472–473; D1 paragraph 475; D1 paragraph 477–478; D1 paragraph 480; D1 paragraph 482; D1 paragraph 484–485; D1 paragraph 487; D1 paragraph 489; D1 paragraph 492; D1 paragraph 494; D1 paragraph 496; D1 paragraph 498; D1 paragraph 509 |
| `p-007` | EN | 64 | 3 484 | D1 paragraph 468; D1 paragraph 470; D1 paragraph 472–473; D1 paragraph 475; D1 paragraph 477–478; D1 paragraph 480; D1 paragraph 482; D1 paragraph 484–485; D1 paragraph 487; D1 paragraph 489; D1 paragraph 492; D1 paragraph 494; D1 paragraph 496; D1 paragraph 498–499; D1 paragraph 504; D1 paragraph 507; D1 paragraph 509; D1 paragraph 513–516; D1 paragraph 521; D1 paragraph 523–524; D1 paragraph 526; D1 paragraph 534; D1 paragraph 536; D1 paragraph 538 |
| `p-008` | DE | 64 | 3 396 | D1 paragraph 513–516; D1 paragraph 521; D1 paragraph 523–524; D1 paragraph 526; D1 paragraph 530; D1 paragraph 534; D1 paragraph 536; D1 paragraph 538; D1 paragraph 542; D1 paragraph 544; D1 paragraph 546; D1 paragraph 550; D1 paragraph 556; D1 paragraph 558; D1 paragraph 560; D1 paragraph 562; D1 paragraph 564; D1 paragraph 569; D1 paragraph 571; D1 paragraph 573; D1 paragraph 576; D1 paragraph 578; D1 paragraph 580; D1 paragraph 582–583; D1 paragraph 585; D1 paragraph 587; D1 paragraph 589 |
| `p-009` | EN | 64 | 3 310 | D1 paragraph 542; D1 paragraph 544; D1 paragraph 546; D1 paragraph 550; D1 paragraph 556; D1 paragraph 558–560; D1 paragraph 562; D1 paragraph 564; D1 paragraph 569; D1 paragraph 571; D1 paragraph 573; D1 paragraph 576; D1 paragraph 578; D1 paragraph 580; D1 paragraph 582–583; D1 paragraph 585; D1 paragraph 587; D1 paragraph 589; D1 paragraph 592; D1 paragraph 594; D1 paragraph 596; D1 paragraph 598; D1 paragraph 600–602; D1 paragraph 604; D1 paragraph 606–607; D1 paragraph 609 |
| `p-010` | DE | 64 | 3 532 | D1 paragraph 592; D1 paragraph 594; D1 paragraph 596; D1 paragraph 598; D1 paragraph 600–601; D1 paragraph 604; D1 paragraph 606–607; D1 paragraph 609; D1 paragraph 611; D1 paragraph 615–618; D1 paragraph 620; D1 paragraph 623–626; D1 paragraph 630; D1 paragraph 633; D1 paragraph 635; D1 paragraph 640; D1 paragraph 642–643; D1 paragraph 645; D1 paragraph 647; D1 paragraph 649; D1 paragraph 651; D1 paragraph 655; D1 paragraph 657 |
| `p-011` | EN | 64 | 3 578 | D1 paragraph 611; D1 paragraph 615–618; D1 paragraph 620; D1 paragraph 623–626; D1 paragraph 628; D1 paragraph 630; D1 paragraph 633; D1 paragraph 635; D1 paragraph 640; D1 paragraph 642–643; D1 paragraph 645; D1 paragraph 647; D1 paragraph 649; D1 paragraph 651; D1 paragraph 653; D1 paragraph 655; D1 paragraph 657–658; D1 paragraph 664–665; D1 paragraph 671–672; D1 paragraph 674; D1 paragraph 676; D1 paragraph 681 |
| `p-012` | DE | 64 | 3 666 | D1 paragraph 658; D1 paragraph 664–665; D1 paragraph 671–672; D1 paragraph 674; D1 paragraph 676; D1 paragraph 681; D1 paragraph 683; D1 paragraph 685; D1 paragraph 688; D1 paragraph 690; D1 paragraph 693–696; D1 paragraph 698; D1 paragraph 700; D1 paragraph 702; D1 paragraph 704; D1 paragraph 706; D1 paragraph 710; D1 paragraph 712; D1 paragraph 714–717; D1 paragraph 719; D1 paragraph 721; D1 paragraph 723–725 |
| `p-013` | EN | 64 | 3 546 | D1 paragraph 683; D1 paragraph 685; D1 paragraph 688; D1 paragraph 690; D1 paragraph 693–696; D1 paragraph 698; D1 paragraph 700; D1 paragraph 704; D1 paragraph 706; D1 paragraph 710; D1 paragraph 713–716; D1 paragraph 719; D1 paragraph 721; D1 paragraph 724–727; D1 paragraph 730; D1 paragraph 732; D1 paragraph 734–735; D1 paragraph 737; D1 paragraph 739–740; D1 paragraph 742; D1 paragraph 744 |
| `p-014` | DE | 64 | 3 532 | D1 paragraph 726–728; D1 paragraph 730; D1 paragraph 732; D1 paragraph 734–735; D1 paragraph 737; D1 paragraph 739–740; D1 paragraph 742; D1 paragraph 745–747; D1 paragraph 752–753; D1 paragraph 757; D1 paragraph 760; D1 paragraph 763; D1 paragraph 765–766; D1 paragraph 768; D1 paragraph 773–774; D1 paragraph 778; D1 paragraph 782–783; D1 paragraph 785; D1 paragraph 788; D1 paragraph 790; D1 paragraph 792; D1 paragraph 794 |
| `p-015` | EN | 64 | 3 278 | D1 paragraph 745–747; D1 paragraph 752–753; D1 paragraph 757; D1 paragraph 760; D1 paragraph 763; D1 paragraph 765–766; D1 paragraph 768; D1 paragraph 770; D1 paragraph 773–774; D1 paragraph 778–779; D1 paragraph 782–783; D1 paragraph 788; D1 paragraph 790; D1 paragraph 794–795; D1 paragraph 798; D1 paragraph 800; D1 paragraph 804; D1 paragraph 806; D1 paragraph 809–814 |
| `p-016` | DE | 64 | 3 402 | D1 paragraph 795; D1 paragraph 798; D1 paragraph 804; D1 paragraph 809–811; D1 paragraph 813–819; D1 paragraph 826; D1 paragraph 829; D1 paragraph 831; D1 paragraph 833; D1 paragraph 835; D1 paragraph 838; D1 paragraph 842–844; D1 paragraph 846; D1 paragraph 850; D1 paragraph 852; D1 paragraph 855; D1 paragraph 858–860; D1 paragraph 862; D1 paragraph 864–865 |

## Token-length histogram

Counts of pairs per bin of 32 tokens; total 55 388 tokens over 1 024 pairs.

| From | To | Count |
|---|---|---|
| 0 | 31 | 76 |
| 32 | 63 | 624 |
| 64 | 95 | 324 |

## Tokenizer and template

- Tokenizer file: `models/bge-m3-zeroshot-v2.0-c/tokenizer.json`, SHA-256 `6710678b12670bc442b99edc952c4d996ae309a7020c1fa0096dd245c2faf790`

## Source pages

The pages the description's blocks name, each with the SHA-256 of the fetched bytes and the fetch date from `bench/sources/pages.json`. The column "Text in this set" says whether the stream drew a unit from the page; a block names its documents in order and a stream reaches the next act only when the one before it is used up.

| Key | CELEX | Language | SHA-256 | Fetched | Text in this set |
|---|---|---|---|---|---|
| D1 | 32014L0024 | EN | `a147a5331a3165242fa2320972dd0037d80f9e8a575987af0dcbf72dfb5595a3` | 2026-11-09 | yes |
| D1 | 32014L0024 | DE | `d30da96e6c13e3ce4983bf1a300a0f238fb03407c10dab4510018ecf7b6e0049` | 2026-11-09 | yes |

## Attribution

Every text comes from the acts above as EUR-Lex publishes them; nothing of ax-k2-1 is copied. The system message, the user message and the hypotheses, where the set has them, were written for the report.

Source: EUR-Lex, © European Union, https://eur-lex.europa.eu, CELEX 32014L0024, EN, fetched 2026-11-09; text extracted and cut into units, otherwise unchanged.

Source: EUR-Lex, © European Union, https://eur-lex.europa.eu, CELEX 32014L0024, DE, fetched 2026-11-09; text extracted and cut into units, otherwise unchanged.
