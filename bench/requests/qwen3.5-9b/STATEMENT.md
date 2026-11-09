# Request set of qwen3.5:9b

Statement of the frozen request set `bench/requests/qwen3.5-9b/requests.jsonl`, as b.7 of `261109-1831-request-sets-and-comparison-protocol.md` asks for it. The figures below are taken from `facts.json` beside the request file, which `make request-sets` wrote from `bench/requests/sets.toml`. The request file is frozen by `bench/requests/FROZEN.sha256` and is not edited.

## What the set reflects

The row qwen3.5:9b of `### (a) How ax-k2-1 calls each model today`: the effective model of `generate_text` only; the same endpoint and fields as the 14B model, never a schema, `max_tokens` 8 192; the measured prompt of 1 179 tokens with a completion mean of 1 586 tokens at temperature 0. The set reflects that call: an advisory report written from the field values of one canvas (b.6).

## Shape

Four requests of b.6, `g-001` (English, D2), `g-002` (German, D2), `g-003` (English, D4) and `g-004` (German, D4), each a system message and a user message built by the `report` fill rule: notes are added article by article from the first article, one line `- **title**: first paragraph` each, until the rendered prompt lies in the window of 1 155 to 1 203 tokens (1 179 within two percent). `template_vars` is `{"enable_thinking": false}`, with which the published template ends the prompt in an empty thinking block; `max_tokens` is 1 586 and `temperature` 0. The prompt size is counted as b.0 states for generation: the messages rendered through the published `chat_template.jinja` of `Qwen/Qwen3.5-9B` with `add_generation_prompt` true and the line's `template_vars`.

**Languages.** The notes are English in `g-001` and `g-003` and German in `g-002` and `g-004`; the instruction text is English in all four.

**Realised figures.** 4 requests, 4 prompts, 4 708 tokens in all.

## What the set leaves out

- No response schema, as ax-k2-1 sends none on this task.
- ax-k2-1's `max_tokens` of 8 192 is replaced by the exact count of 1 586 every project generates under the token rule of part (c); `reasoning_effort` is not part of the request set.
- The user messages differ from their first line on, which keeps a server's prompt cache from carrying work between requests (part d).
- Ollama's stored sampling defaults (`presence_penalty 1.5`, `top_k 20`, `top_p 0.95`, `repeat_penalty 1`) are settings of the project, recorded with its result, not part of the set.

## Requests

Per request the language, the size of the rendered prompt in tokens and the units used, as the ranges of unit indices per document from `facts.json` (`spans`; `first` and `last` inclusive, indices count from 0 in the unit list of the document and language). Article indices name the articles whose title and body fill the notes; a gap in the article range is an article the fill rule skipped (a line that would have overshot the window, or an article without a body).

| Request | Language | Prompts | Tokens | Units used |
|---|---|---|---|---|
| `g-001` | EN | 1 | 1 175 | D2 article 0–16 |
| `g-002` | DE | 1 | 1 184 | D2 article 0–14 |
| `g-003` | EN | 1 | 1 163 | D4 article 0–18 |
| `g-004` | DE | 1 | 1 186 | D4 article 0–15; D4 article 17 |

## Token-length histogram

Counts of prompts per bin of 32 tokens; total 4 708 tokens over 4 prompts.

| From | To | Count |
|---|---|---|
| 1 152 | 1 183 | 2 |
| 1 184 | 1 215 | 2 |

## Tokenizer and template

- Tokenizer file: `models/qwen3.5-9b/tokenizer.json`, SHA-256 `5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42`
- Chat template: `models/qwen3.5-9b/chat_template.jinja`, SHA-256 `a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715`

## Source pages

The pages the description's blocks name, each with the SHA-256 of the fetched bytes and the fetch date from `bench/sources/pages.json`. The column "Text in this set" says whether the stream drew a unit from the page; a block names its documents in order and a stream reaches the next act only when the one before it is used up.

| Key | CELEX | Language | SHA-256 | Fetched | Text in this set |
|---|---|---|---|---|---|
| D2 | 32016R0679 | EN | `a71de7849b9f605e64ac08bd7c27826a229f195ca9b6b99a941f520dc60bd577` | 2026-11-09 | yes |
| D2 | 32016R0679 | DE | `3fa7f4177c7110e5fd04fd6122ed2d1378302cbdcfe01484afe9c5b330e96cf4` | 2026-11-09 | yes |
| D4 | 32024R1689 | EN | `80c985c19fac7ec4eef9223085a8191a0ec92e9576a82896b2be74d52bd4f9a8` | 2026-11-09 | yes |
| D4 | 32024R1689 | DE | `00467ef1de94995acabdb4ff877b3efca29cc689b9de4b881719704ca22f36a5` | 2026-11-09 | yes |

## Attribution

Every text comes from the acts above as EUR-Lex publishes them; nothing of ax-k2-1 is copied. The system message, the user message and the hypotheses, where the set has them, were written for the report.

Source: EUR-Lex, © European Union, https://eur-lex.europa.eu, CELEX 32016R0679, EN, fetched 2026-11-09; text extracted and cut into units, otherwise unchanged.

Source: EUR-Lex, © European Union, https://eur-lex.europa.eu, CELEX 32016R0679, DE, fetched 2026-11-09; text extracted and cut into units, otherwise unchanged.

Source: EUR-Lex, © European Union, https://eur-lex.europa.eu, CELEX 32024R1689, EN, fetched 2026-11-09; text extracted and cut into units, otherwise unchanged.

Source: EUR-Lex, © European Union, https://eur-lex.europa.eu, CELEX 32024R1689, DE, fetched 2026-11-09; text extracted and cut into units, otherwise unchanged.
