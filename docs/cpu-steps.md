# The CPU steps and the GPU use of the encoder and generation parts

What C2.5 asks for: which steps of an encoder call stay on the CPU and what share of the wall time they take, and the evidence that the work runs on the GPU. The figures are the stage timers of the runtime (`runtime/src/pipeline/timers.rs`, `ASIRL_TIMERS=1`) over one pass of each model's frozen request set, and the GPU ratio of the newest interim session per model (`bench/results/interim/<model directory>/<session>-asima.json`, `gpu.ratio`). Plan step 43 wrote this page on 2026-11-13 at the library build `0.1.0+5dfacc628ae6.dirty`; no stage was moved for it, and the throughput work of step 44 is where a figure here changes.

## The stages an encoder call runs on the CPU

A call runs these stages in this order (`runtime/src/pipeline/mod.rs`, `# What the three pipelines share`), the GPU section between the upload and the download:

| Stage | What it does | Where |
|---|---|---|
| tokenise | every text through the model's tokenizer, in parallel on standard library threads, as many as the machine has cores | CPU |
| pack | sort the sequences by length and cut them into batches of at most 16 sequences and at most 8 192 tokens (a longer sequence stands alone; plan step 44), with the extent table of every batch and the permutation back to the caller's order | CPU |
| upload | write the ids and the extents into two GPU buffers | CPU |
| gpu section | encode one command buffer per batch (one per dispatch over a sequence longer than 4 096 tokens), at most eight committed ahead, wait for the last | CPU encodes, GPU computes |
| download | read the pooled rows, the token scores or the pair scores out of the output buffer | CPU |
| reorder | put the results back into the caller's order; for a token-label call also the windows' average and the labels' argmax, for a pair call the softmax over the head's scores (`runtime/src/model/heads.rs`, `runtime/src/pipeline/label_tokens.rs`, `label_pairs.rs`) | CPU |

## Shares of the wall time, per model

One pass of the frozen request set with a command buffer per dispatch (`ASIRL_MODELS=models ASIRL_MODEL=<m> ASIRL_TIMERS=1 cargo test --offline --release --test closeness -- --ignored --nocapture wall_time`), which is why the timed wall time stands above the plain median of the same run. The timers exist on the embedding call (`Model::embed_timed`); the three label models have no timed call yet, so their rows carry the GPU ratio alone and the kernel bound's stage split (`bench/results/kernel-bounds/encoders.json`, `stages`) stands in for the GPU side.

| Model | Wall, timed pass | tokenise | pack | upload | gpu section | download | reorder | GPU ratio (session) |
|---|---|---|---|---|---|---|---|---|
| all-MiniLM-L6-v2 | 0.887 s (median 0.859 s) | 1.9 % | 0.0 % | 0.1 % | 97.6 % | 0.1 % | 0.0 % | 0.970 (`20261113T000552Z`) |
| bge-small-en-v1.5 | 1.831 s (1.723 s) | 1.0 % | 0.0 % | 0.1 % | 98.8 % | 0.0 % | 0.0 % | 0.982 (`20261113T000806Z`) |
| multilingual-e5-base | 6.309 s (6.218 s) | 2.8 % | 0.0 % | 0.0 % | 97.1 % | 0.0 % | 0.0 % | 0.928 (`20261113T082940Z`) |
| bge-m3 | 27.567 s (25.148 s) | 0.7 % | 0.0 % | 0.0 % | 99.3 % | 0.0 % | 0.0 % | 0.966 (`20261113T093059Z`) |
| snowflake-arctic-embed-m-v2.0 | 8.758 s (9.725 s) | 2.3 % | 0.0 % | 0.0 % | 97.6 % | 0.0 % | 0.0 % | 0.956 (`20261113T155421Z`) |
| Qwen3-Embedding-0.6B | 36.836 s (36.778 s) | 0.1 % | 0.0 % | 0.0 % | 99.9 % | 0.0 % | 0.0 % | 0.965 (`20261113T145230Z`) |
| sat-3l-sm | no timed call | | | | | | | 0.887 (`20261113T104101Z`) |
| xlm-roberta-base-mapa_coarse-ner | no timed call | | | | | | | 0.898 (`20261113T105229Z`) |
| bge-m3-zeroshot-v2.0-c | no timed call | | | | | | | 0.983 (`20261113T104400Z`) |

The headline: on every embedder the CPU stages together take under 3 percent of the wall time (tokenisation 0.1 to 2.8 percent, the rest under 0.2 percent together), and the GPU section takes 97 to 99.9 percent. The GPU ratio of the process, its accumulated GPU time over the summed wall time of the ten timed runs of a session, lies between 0.887 (sat-3l-sm, whose 512-token windows are many short dispatches) and 0.983; a ratio of 1 would mean the GPU never idled between two command buffers.

## Where the GPU time goes

The GPU stages of the same timed pass, as shares of the GPU total: the four `linear` products (the query-key-value projection, the output projection, the intermediate product with its activation, the down product) take 78.8 to 88.8 percent, the attention 8.5 to 13.1 percent, the norms 1.4 to 7.4 percent, the embedding and the pooling under 1 percent each.

| Model | GPU total | every linear | attention | norm + residual | q/k head norm | gate | embedding + pooling |
|---|---|---|---|---|---|---|---|
| all-MiniLM-L6-v2 | 0.840 s | 78.8 % | 12.2 % | 7.4 % | | | 1.7 % |
| bge-small-en-v1.5 | 1.778 s | 80.0 % | 12.3 % | 7.3 % | | | 0.4 % |
| multilingual-e5-base | 6.088 s | 88.8 % | 8.5 % | 2.5 % | | | 0.3 % |
| bge-m3 | 27.327 s | 87.9 % | 10.4 % | 1.6 % | | | 0.0 % |
| snowflake-arctic-embed-m-v2.0 | 8.508 s | 85.0 % | 11.6 % | 1.9 % | | 1.5 % | 0.1 % |
| Qwen3-Embedding-0.6B | 36.734 s | 83.3 % | 13.1 % | 1.4 % | 2.1 % | | 0.0 % |

The two Qwen3-Embedding-0.6B rows were measured on the own Qwen3 decoder path, which layer plan step 15 removed together with its `q/k head norm` stage timer; the model is served by the llama.cpp path since, and the rows stand as the record of 2026-11-13.

For the three label models the kernel bound's stage split over the same request sets (an fp32 pass with random weights, `bench/results/kernel-bounds/encoders.json`) puts the products at 73 percent and the attention at 24 to 25 percent on the two token-label models with their 512-token windows, and the products at 92 percent on the zero-shot classifier.

## The stages a generation call runs on the CPU

Plan step 55 adds the generation part. A generation call (`asirl_generate`, and `asirl_generate_start` with `asirl_generate_next` for a stream, in C; `Generate` and `GenerateStream` in Go; `runtime/src/pipeline/generate.rs`) runs these stages, the same on the MLX path and on the llama.cpp path, because the loop is asirl's and the backend gives only the decode seam (`prompt` and `step`, layer plan steps 21 and 22):

| Stage | What it does | Where |
|---|---|---|
| render | a chat conversation turned into the prompt text by asirl's template interpreter from the model's published `chat_template.jinja`, the assistant's turn opened (`runtime/src/template/`, plan steps 47 and 48); a plain text skips it | CPU, once per call |
| tokenise | the prompt text through asirl's byte-level BPE tokenizer (`runtime/src/tokenizer/`, plan step 46); no backend's tokenizer is called | CPU, once per call |
| prompt pass | every id but the last run as one pass that fills the backend's key-value cache, on the MLX path in chunks of 2 048 rows | CPU encodes, GPU computes |
| step | one id in, the float32 scores of the whole vocabulary back on the host | CPU encodes, GPU computes, once per generated token |
| choose | the next token from those scores by asirl's sampler: greedy at temperature 0, otherwise repetition penalty, temperature, top-k and top-p, then a draw (`runtime/src/pipeline/sampler.rs`); the figures follow below | CPU, once per generated token |
| stop | the end tokens of the model checked, unless the caller set the option to continue past them; the stop sequences matched over the text so far, the end of the text held back while a stop sequence could still be completed in it and passed on as soon as none can (`runtime/src/pipeline/stop.rs`); the maximum length counted | CPU, once per generated token |
| decode | the chosen id turned into text by the tokenizer's streaming decoder, the bytes of a character not yet complete kept for the piece that completes it, special tokens left out, so that the pieces joined are the text of all the ids (`runtime/src/tokenizer/decode.rs`) | CPU, once per generated token |
| stream | in the streaming form the piece is handed to the caller when it pulls (`asirl_generate_next`, `Stream.Next`), and the call ends with the number of generated tokens and the stop cause readable; the complete form joins the pieces | CPU, once per piece |

Per generated token the CPU's own work is the choice, the stop check and the decoding of one id. The choice is the one of these whose cost grows with the vocabulary (below); the stop check works on the few characters held back and the decoding on the bytes of one token, both independent of the vocabulary and of the model's size. The GPU use of the generation part is read from the result records of the part comparison (plan step 56), as C2.5's is for the encoder part.

## The choice of the next token in generation

Plan step 53 runs the generation loop on the CPU between two decode steps: the decoder's `step` returns the float32 scores of the whole vocabulary to the host, the runtime's own sampler (`runtime/src/pipeline/sampler.rs`) picks the next token, the stop matcher (`runtime/src/pipeline/stop.rs`) and the streaming decoder of the tokenizer turn it into a piece. No backend's sampler is called. `runtime/tests/sampler_cost.rs` times that choice against MLX's own sampling primitive, mlx-c's `mlx_random_categorical` (and `mlx_argmax_axis` for the greedy case), over one row of fixed pseudo-random scores of each generative model's vocabulary, each figure the median of 200 picks after ten warm-up picks (`cargo test --offline --release --test sampler_cost -- --nocapture`, 2026-11-25, M2 Max, one-minute load average 2.57 at the start, library build `0.1.0+268b879d536e.dirty`):

| Way to pick | qwen3.5-9b, 248 320 scores | ministral-3-14b, 131 072 scores |
|---|---|---|
| CPU, greedy (temperature 0) | 162 µs | 123 µs |
| CPU, draw at temperature 1 over the whole vocabulary | 956 µs | 517 µs |
| CPU, draw at temperature 1 with top-k 40 and top-p 0.95 | 435 µs | 222 µs |
| MLX categorical, the scores copied from the host | 415 µs | 296 µs |
| MLX argmax, the scores copied from the host | 232 µs | 193 µs |
| MLX categorical over scores already on the device | 433 µs | 347 µs |

The CPU draw figures include a copy of the score row (about 1 MB for the 9B), which the loop does not make; the MLX figures include building the array, the evaluation on the GPU and the read-back of the index. Greedy decoding, which every request set and the token rule use, costs 0.12 to 0.16 ms per token on the CPU, below the MLX argmax over the same scores; a draw over the whole vocabulary is the one case where the CPU is slower than MLX's primitive, by about 0.5 ms per token on the 9B, and a draw with top-k is faster again. Against a decode step of the 9B, tens of milliseconds, each is under a few percent, so the choice stays on the CPU, where the loop owns the scores in any case. The measurement decides nothing and moves no stage.
