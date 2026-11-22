The MLX budget estimate leaves out the head parameters the MLX path now copies
---
Layer step 9 (`261115-1524-plan-asirl-three-backend-layer-v1.md`) gave the MLX path the token-label and pair heads, copied to fp16 beside the encoder weights. Layer step 8's `Need::estimate_mlx` in `runtime/src/weights/budget.rs` counts the encoder's floating-point parameters as the copies term and nothing of the head. The executor measured the gap at about 2 MB on bge-m3-zeroshot-v2.0-c and almost nothing on the token heads. Step 8 ruled that an estimate below its reading is a defect; the 256 MiB rounding of the runtime constant probably absorbs this, but nothing holds the copies term to the parameters the path actually copies.
---
**Filed by:** orchestrator, Kai Stalmann <ks@qantr.com>

Evidence: step 9's report, 2026-11-18; `runtime/src/weights/budget.rs` `estimate_mlx`; `runtime/src/mlx/encoder_bert_mlx.rs` `MlxHead`.

Acceptance: the MLX copies term counts the head's parameters, and `runtime/tests/mlx_shader_library.rs` case (iii) (`own_weight_bytes()` equal to the copies term) holds on a model with a head. To be taken up no later than layer step 16, whose memory records of the label models read the estimate.

Resolved: 2026-11-22 — `Need::estimate_mlx` counts the label head's parameters in the copies term (`mlx_head_parameters` in `runtime/src/weights/budget.rs`: L(H+1) for the token head, H²+H+L(H+1) for the pair head). Case (iii) of `runtime/tests/mlx_shader_library.rs` holds `own_weight_bytes()` equal to the copies term on bge-m3-zeroshot-v2.0-c (1 135 513 604 bytes, previously 2 103 300 under) and xlm-roberta-base-mapa_coarse-ner (554 926 106, previously 21 994 under); a unit test pins both formulas. `make build && make lint && make test && make audit-own-code && make closeness PART=encoders` and the shader-library test exit 0.
