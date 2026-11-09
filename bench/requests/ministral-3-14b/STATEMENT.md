# Request set of ministral-3:14b

Statement of the frozen request set `bench/requests/ministral-3-14b/requests.jsonl`, as b.7 of `261109-1831-request-sets-and-comparison-protocol.md` asks for it. The figures below are taken from `facts.json` beside the request file, which `make request-sets` wrote from `bench/requests/sets.toml`. The request file is frozen by `bench/requests/FROZEN.sha256` and is not edited.

## What the set reflects

The row ministral-3:14b of `### (a) How ax-k2-1 calls each model today`: the effective model of every task except `generate_text` under both local classes; `POST /chat/completions` on Ollama's OpenAI-compatible endpoint with a system message first, `max_tokens` 4 096, `temperature` 0 and `reasoning_effort` `none`; the measured populate prompt of 11 497 tokens with a completion mean of 857 tokens. The set reflects that populate call: a briefing sheet of 24 fields filled from excerpts (b.5).

## Shape

Two requests of b.5, `g-001` (English, D1) and `g-002` (German, D3), each a system message and a user message built by the `briefing` fill rule: the 24 fields are the first 24 articles whose body holds at least 60 words, each excerpt cut after the last paragraph that keeps it at or under 380 tokens, and preamble paragraphs appended until the rendered prompt lies in the window of 11 382 to 11 612 tokens (11 497 within one percent). The instruction text is English in both requests, as ax-k2-1's fixture prompts are. `template_vars` is `{}` because the published template has no variable for thinking; `max_tokens` is 857 and `temperature` 0. The prompt size is counted as b.0 states for generation: the messages rendered through the published `chat_template.jinja` with `add_generation_prompt` true. Tokenizer and template are those of `mistralai/Ministral-3-14B-Instruct-2512-BF16` (the user's ruling of 2026-11-09).

**Languages.** The evidence (titles, excerpts and context) is English in `g-001` and German in `g-002`; the instruction text is English in both.

**Realised figures.** 2 requests, 2 prompts, 22 887 tokens in all.

## What the set leaves out

- **No response schema is sent.** ax-k2-1 sends `response_format` of type `json_schema` with `strict` true on `populate_framework`, the task this set reflects (one of the eleven schema tasks of `schemaTasks`). This set carries no schema field, by the user's ruling of 2026-11-09; the user message asks for the JSON object in words. An answer cut at 857 tokens is an incomplete JSON object, which is acceptable for timing only.
- ax-k2-1's `max_tokens` of 4 096 is replaced by the exact count of 857 every project generates under the token rule of part (c); `reasoning_effort` is not part of the request set.
- The two user messages differ from their first line on, which keeps a server's prompt cache from carrying work from one request to the next (part d).
- Ollama's stored sampling defaults are settings of the project, recorded with its result, not part of the set.

## Requests

Per request the language, the size of the rendered prompt in tokens and the units used, as the ranges of unit indices per document from `facts.json` (`spans`; `first` and `last` inclusive, indices count from 0 in the unit list of the document and language). Article indices name the articles whose title and body fill the fields and excerpts; a gap in the article range is an article the fill rule skipped (a body under 60 words). Paragraph indices name the preamble paragraphs appended as context; a gap there is a paragraph that would have overshot the window.

| Request | Language | Prompts | Tokens | Units used |
|---|---|---|---|---|
| `g-001` | EN | 1 | 11 456 | D1 article 0–9; D1 article 11–24; D1 paragraph 0–82 |
| `g-002` | DE | 1 | 11 431 | D3 article 0–21; D3 article 23–24; D3 paragraph 0–30; D3 paragraph 32–33 |

## Token-length histogram

Counts of prompts per bin of 32 tokens; total 22 887 tokens over 2 prompts.

| From | To | Count |
|---|---|---|
| 11 424 | 11 455 | 1 |
| 11 456 | 11 487 | 1 |

## Tokenizer and template

- Tokenizer file: `models/ministral-3-14b/tokenizer.json`, SHA-256 `d5f6046775b112f0e2d456ee9dba450684ab964fe5c4e231599bdc6773028135`
- Chat template: `models/ministral-3-14b/chat_template.jinja`, SHA-256 `2f545122222db8bb43ca0ea0c49e9185320a8670f7d35575b0da0eb48b1e8970`

## Source pages

The pages the description's blocks name, each with the SHA-256 of the fetched bytes and the fetch date from `bench/sources/pages.json`. The column "Text in this set" says whether the stream drew a unit from the page; a block names its documents in order and a stream reaches the next act only when the one before it is used up.

| Key | CELEX | Language | SHA-256 | Fetched | Text in this set |
|---|---|---|---|---|---|
| D1 | 32014L0024 | EN | `a147a5331a3165242fa2320972dd0037d80f9e8a575987af0dcbf72dfb5595a3` | 2026-11-09 | yes |
| D3 | 32022R2554 | DE | `9394c04f5e533475b0218df12d7c0e0678435ddd6bf15cb141c5423567f5a2f5` | 2026-11-09 | yes |

## Attribution

Every text comes from the acts above as EUR-Lex publishes them; nothing of ax-k2-1 is copied. The system message, the user message and the hypotheses, where the set has them, were written for the report.

Source: EUR-Lex, © European Union, https://eur-lex.europa.eu, CELEX 32014L0024, EN, fetched 2026-11-09; text extracted and cut into units, otherwise unchanged.

Source: EUR-Lex, © European Union, https://eur-lex.europa.eu, CELEX 32022R2554, DE, fetched 2026-11-09; text extracted and cut into units, otherwise unchanged.
