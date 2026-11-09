# Check sets: sources, construction and figures

The check sets measure closeness (plan step 12 through `bench/harness/closeness.py`), tokenizer agreement (step 10), chat-template rendering and generation agreement (step 11). They are frozen by `FROZEN.sha256` in this directory, written as `cd bench/checksets && shasum -a 256 tokenizer/texts.jsonl closeness/*.jsonl generation/*.jsonl chat/conversations.jsonl > FROZEN.sha256`, and checked with `python3 -B -m bench.harness.frozen --check bench/checksets`. A frozen file is not edited; this statement is not frozen, so a correction to it needs no refreeze.

Every count below is the count of the model's manifest tokenizer under the rule of the report's b.0 for the kind (`261109-1831-request-sets-and-comparison-protocol.md`): an embedder text with the prefix of its role and the special tokens, a token-label text alone, a pair as the model encodes it, a generation prompt as the published `chat_template.jinja` renders the messages with the line's `template_vars`. The counting code is the request-set tool's `Counter` (`bench/tools/request_sets.py`), truncation and padding off.

## Source of the texts

Source: EUR-Lex, © European Union, https://eur-lex.europa.eu, CELEX 32022L2555, EN and DE, fetched 2026-11-09; text extracted and cut into units, otherwise unchanged.

Every text taken from a document comes from the act D5 of the manifest's source table, Directive (EU) 2022/2555 (NIS 2), in its English and its German rendition, cut into paragraphs by the extraction rule of b.0 (`bench/tools/eurlex_units.py`) and listed with `python -m bench.tools.request_sets units --document D5`. D5 is reserved for the check sets, so no check text is a timed text: no text of any check set equals a text of a frozen request set under `bench/requests/`, verified by hashing every text of both (overlap 0). Lines shared by every EU act, such as "Having regard to the proposal from the European Commission," or the article title "Definitions", were excluded from the check sets for that reason. EUR-Lex numbers paragraphs with no-break spaces (U+00A0); the texts keep them. The last article of each D5 page runs into the annexes under the extraction rule (paragraphs 1080 to 1251); no check set takes it as an article-sized unit, and the paragraph streams below run through it as plain paragraphs.

Paragraph indices named below are the indices of the `units` listing, 0-based, per language; the preamble is paragraphs 0 to 299.

**Written for this project**, with no licence attached, are: the hypotheses of the pair-label set; the system messages and instructions of the generation prompts and of the chat conversations, and every assistant turn in the conversations; and in the tokenizer set every string whose `source` says so, which is every string outside the Latin script (the 23 scripts beside Latin that ax-k2-1 declares, Ethiopic and Oriya, the mixed-script, emoji, control, whitespace, normalisation, Unicode-version, unassigned and three of the four long strings).

## Closeness check sets, `closeness/<dir>.jsonl`

One file per encoder model, named by the manifest's `dir`, in the request-line format of the plan's `## Data Structures` for the model's kind, which the request reader `bench/harness/requests.py` reads: UTF-8, LF, final newline, keys in order, `role` on every embed line. An adapter takes a file as it takes a request set.

### Embedders (six files)

- **Texts of at most 512 tokens** are single paragraphs of D5, English and German in turn, in document order, drawn into seven bands of the count: 4 to 7, 8 to 15, 16 to 31, 32 to 63, 64 to 127, 128 to 255 and 256 to 511 (for a limit of 256 the last band is 128 to 256, for 512 the last is 256 to 512), 200 texts in all, the 200 shared equally over the bands the model's limit allows. No two single-paragraph texts of a file are equal.
- **Queries**: the first twelve distinct article titles of D5 per language that no request set holds, 24 texts with the role `query`, on the first two lines (`e-001`, `e-002`). Every other text has the role `passage`.
- **Texts over 512 tokens**, for the three models whose limit allows them: consecutive paragraphs of D5 joined by a line feed, packed from one cursor over D5's paragraphs, English then German. The text over the limit is drawn first, from the first English paragraph, until its count passes the limit by at least 32; then the bands 16384 to 32767 (1 text), 8192 to 16383 (2), 4096 to 8191 (4), 2048 to 4095 (6), 1024 to 2047 (8) and 512 to 1023 (12), from the longest band down, each band's texts packed towards targets spread from the band's lower edge to eight tokens under its ceiling. A paragraph that would pass the ceiling closes the text once the band's lower edge is reached and is skipped before that. When the cursor reaches the end of the German text inside a text, the text closes if it has reached the band's lower edge; otherwise it is dropped and starts over at the first English paragraph. One text of bge-m3 and of snowflake-arctic-embed-m-v2.0 (3 989 tokens) and one of Qwen3-Embedding-0.6B (32 765 tokens) therefore run from the end of the English text into the German text. For Qwen3-Embedding-0.6B the cursor started over once, so its texts from the band 4096 to 8191 downward reuse paragraphs that its over-limit text also holds; for every other model no paragraph stands in two texts over 512 tokens.
- **Requests**: texts of at most 512 tokens stand sixteen per request in ascending order of their count; every text over 512 tokens is the only text of its request, so that a project which refuses a text (ax-k2-1's embedder refuses one over 512 tokens) refuses one text's request and no other text; the text over the limit is the last line of the file.
- bge-m3 and snowflake-arctic-embed-m-v2.0 share the XLM-RoBERTa vocabulary, so their two files hold the same texts and are byte-identical; their counts differ only by the `query: ` prefix of snowflake-arctic-embed-m-v2.0.

### Token-label models (two files)

48 windows of consecutive paragraphs joined by a line feed, `pack(510, 510, 384)` of b.0 over D5 from the first paragraph, 24 English and 24 German, English and German in turn; then 96 single paragraphs of 16 to 128 tokens, 48 per language, taken in document order from the paragraph after the last window; then one longer text of 803 tokens, `pack(768, 1024, 600)` over the English paragraphs after the singles (paragraphs 347 to 369), the only text of the last request. Sixteen texts per request. sat-3l-sm and xlm-roberta-base-mapa_coarse-ner count with the same vocabulary (the tokenizer file of `FacebookAI/xlm-roberta-base` and the model's own `tokenizer.json`, which is the same vocabulary), so their files are byte-identical.

### Pair-label model (one file)

250 premises, single paragraphs of D5 of 4 to 200 tokens without special tokens, 125 English and 125 German in document order from the first paragraph, English and German in turn, no two equal; each premise paired with four hypotheses written for this project, in this order:

1. `This sentence imposes an obligation on a Member State.`
2. `This sentence describes a cybersecurity incident or a risk.`
3. `This sentence defines a term used in the directive.`
4. `Dieser Satz nennt eine Frist oder einen Zeitpunkt.`

1 000 pairs, 40 per request, premise 1 with hypotheses 1 to 4, then premise 2, and so on. Every pair is at most 214 tokens as the model encodes it, far under its limit of 512.

## Generation check prompts, `generation/<dir>.jsonl`

Sixteen prompts per generative model in the request-line format of generation sets, `max_tokens` 256 and `temperature` 0 on every line, so that step 11 records 256 continuation tokens for each. `template_vars` is `{}` for ministral-3:14b and `{"enable_thinking": false}` for qwen3.5:9b as in the request sets, except `g-007` and `g-010` of qwen3.5:9b, which carry `{"enable_thinking": true}` and test the template with thinking on.

- `g-001` to `g-012`: twelve prompts of 64 to 512 rendered tokens. Each instruction, written for this project, acts on an excerpt of consecutive D5 paragraphs taken in order from paragraph 300 on, in the prompt's language (eight English, four German); the excerpt sizes grow from about 40 to about 380 plain tokens. For qwen3.5:9b, `g-004`, `g-006`, `g-008` and `g-011` carry no system message. For ministral-3:14b every prompt carries a system message, because the published template inserts its default system message of about 520 tokens when none is passed, and a prompt without one cannot stay under 512 tokens.
- `g-013` to `g-016`: four prompts at the prompt size of the model's request set, English, German, English, German, a briefing instruction written for this project followed by D5's paragraphs in order from the first paragraph (the English pair continues where the previous English prompt stopped, the German pair likewise), appended until the rendered prompt lies in the window of the request set (11 382 to 11 612 tokens for ministral-3:14b, 1 155 to 1 203 for qwen3.5:9b); a paragraph that would overshoot the window is skipped, as the tool's fill rules do. Each first line carries the prompt's number, so no two prompts share a prefix.

## Chat conversations, `chat/conversations.jsonl`

Fourteen conversations for rendering through both published chat templates (step 11). The file is not in the request reader's format, because a conversation is rendered and never generated, so `max_tokens` and `temperature` would be meaningless on it, because two of them end with an assistant turn or carry `reasoning_content` on an assistant message, and because one file serves two templates. Its shape, one JSON object per line, UTF-8, LF, final newline, non-ASCII characters as themselves:

```
{"id": "c-001", "messages": [{"role": "...", "content": "..."}], "template_vars": {}, "add_generation_prompt": true, "note": "..."}
```

`messages` holds `role` and `content`; an assistant message may also hold `reasoning_content` (`c-007`). `template_vars` are passed to the template as they are: `{}`, `{"enable_thinking": true}` or `{"enable_thinking": false}`. The 14B template has no thinking variable; `enable_thinking` is passed to it as well and is unused there, so "thinking on" and "thinking off" differ only for the 9B template. `add_generation_prompt` is the template's argument of that name; it is `false` for `c-010`, which ends with an assistant turn. `note` says what the line tests. The set covers: no system message (`c-001`, `c-004`, `c-007`, `c-008`, `c-011`), a system message (the others), an empty system message (`c-014`), several turns (up to five, `c-004`), thinking on (`c-005`, `c-007`) and off (`c-006`, `c-008`, `c-012`), an inline think block in an earlier assistant turn (`c-008`), two consecutive user turns (`c-011`), German (`c-009`, `c-012`), non-ASCII quotation marks (`c-012`), and a long user turn holding one article of D5 (`c-013`). Both templates rendered every conversation without error on 2026-11-09 (transformers' `render_jinja_template`).

## Tokenizer check set, `tokenizer/texts.jsonl`

80 strings for every model's tokenizer (step 10) and for the decoded text of the generative models (step 11). The file is not in the request reader's format, which has no kind for it. Its shape, one JSON object per line, UTF-8, LF, final newline:

```
{"id": "k-001", "group": "script:Latin", "source": "D5 EN paragraph 1", "text": "..."}
```

Control characters under U+0020 stand as JSON escapes (`\t`, `\n`, `\u0000`); every other character, U+2028 and U+2029 included, stands as itself, so a reader splits the file on LF alone and parses each line as JSON. `group` names what the string tests, `source` where it comes from. Groups:

| Group | Strings | Content |
|---|---|---|
| `script:<name>` | 32 | Latin: six texts of D5 (English and German paragraphs, one with a no-break space, one article title). The 23 other scripts ax-k2-1 declares in `embedder.scripts` for its active embedder (`codebase/config/task-model-mapping.yaml`, line 157): Arabic, Armenian, Bengali, Cyrillic, Devanagari, Georgian, Greek, Gujarati, Gurmukhi, Han (two strings, simplified and traditional), Hangul, Hebrew, Hiragana, Kannada, Katakana, Khmer, Lao, Malayalam, Myanmar, Sinhala, Tamil, Telugu, Thai, one short sentence each, written for this project. Ethiopic and Oriya, which ax-k2-1's `Makefile` (line 2958) declares for multilingual-e5-base beyond the 24, one each |
| `mixed` | 5 | Several scripts in one string, digits, currency and other symbols, a URL, an e-mail address and a telephone number |
| `emoji` | 6 | Single emoji, skin-tone modifier, zero-width-joiner sequences, flags, variation selector 16, keycaps |
| `control` | 11 | Tab, line feed, CR LF, NUL, BEL and an ANSI escape, zero-width space, non-joiner and joiner, soft hyphen and no-break space, bidirectional embedding and marks, a byte order mark inside the text, NEL, line and paragraph separator, C0 controls |
| `empty` | 1 | The empty string |
| `whitespace` | 5 | One space, three spaces, a line feed, a no-break space, tab, space, line feed, tab |
| `normalisation` | 5 | NFC and NFD forms of one text, compatibility characters, precomposed Hangul against conjoining jamo, three forms of Å |
| `unicode-16.0`, `unicode-17.0`, `unicode-18.0` | 3 each | Code points assigned in the last three Unicode versions, read from `DerivedAge-18.0.0.txt` of the Unicode Character Database (https://www.unicode.org/Public/UCD/latest/ucd/DerivedAge.txt, dated 2026-06-29, read 2026-11-09), new scripts, letters, symbols and emoji of each version; the `source` field lists the code points |
| `unicode-15.1` | 1 | CJK Extension I, ideographic description characters, a CJK stroke, the version before those three |
| `unassigned` | 1 | An unassigned code point, a private-use code point, the replacement character |
| `long` | 4 | A word of 400 letters, 200 digits, 100 exclamation marks, and D5's longest article (Article 6, Definitions, English) |

The Python of the harness environment (3.11, Unicode 14.0) cannot classify the recent code points, so the three version groups rest on the DerivedAge table alone; the single-character emoji of 16.0 to 18.0 may render as boxes on a machine whose fonts predate them.

## Realised figures

As frozen on 2026-11-09. Counts as stated at the top; "texts" excludes the text over the limit, which the last column gives.

| File | Texts or pairs or prompts | Requests | Token range | Total tokens | Over the limit |
|---|---|---|---|---|---|
| `closeness/all-MiniLM-L6-v2.jsonl` (limit 256) | 224 (200 passages, 24 queries) | 16 | 4 to 255 | 12 989 | 583 (EN 0 to 15) |
| `closeness/bge-small-en-v1.5.jsonl` (limit 512) | 224 | 16 | 4 to 508 | 22 343 | 583 (EN 0 to 15) |
| `closeness/multilingual-e5-base.jsonl` (limit 512) | 224 | 16 | 5 to 481 | 20 814 | 642 (EN 0 to 15) |
| `closeness/bge-m3.jsonl` (limit 8 192) | 254 (230 passages, 24 queries) | 46 | 4 to 8 154 | 89 923 | 8 702 (EN 0 to 111) |
| `closeness/snowflake-arctic-embed-m-v2.0.jsonl` (limit 8 192) | 254 | 46 | 4 to 8 154 | 89 995 | 8 702 (EN 0 to 111) |
| `closeness/Qwen3-Embedding-0.6B.jsonl` (limit 32 768) | 257 (233 passages, 24 queries) | 49 | 4 to 32 765 | 153 280 | 32 932 (EN 0 to 719) |
| `closeness/sat-3l-sm.jsonl` | 144 texts of at most 510 tokens | 10 | 16 to 510 | 27 665 | 803, the longer text (EN 347 to 369) |
| `closeness/xlm-roberta-base-mapa_coarse-ner.jsonl` | 144 | 10 | 16 to 510 | 27 665 | 803 |
| `closeness/bge-m3-zeroshot-v2.0-c.jsonl` | 1 000 pairs (250 premises, 4 hypotheses) | 25 | 19 to 214 per pair | 110 614 | none |
| `generation/ministral-3-14b.jsonl` | 16 prompts | 16 | 76 to 434 (twelve), 11 385 to 11 488 (four) | 48 286 | none |
| `generation/qwen3.5-9b.jsonl` | 16 prompts | 16 | 87 to 420 (twelve), 1 157 to 1 198 (four) | 7 296 | none |
| `chat/conversations.jsonl` | 14 conversations | | 13 to 869 rendered | | none |
| `tokenizer/texts.jsonl` | 80 strings | | | | none |

The minimum of 4 tokens for an embedder text is the count with the special tokens: the shortest texts are list markers such as `(1)`. multilingual-e5-base starts at 5 because its `passage: ` prefix is counted. The report's minima (`### (e) Measuring closeness`): 200 texts per embedder from 4 tokens to the limit plus one over it, 20 000 tokens per token-label model in texts of at most 510 tokens plus one longer, 1 000 pairs, 16 prompts per generative model of which 12 of 64 to 512 tokens and 4 at the request-set size; each is met.
