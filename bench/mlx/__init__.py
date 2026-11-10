"""The runner programs of the MLX project (plan steps 16 and 17): `enc` for
the encoder part, `gen` for the generation part. They import `mlx`,
`mlx_embeddings` and `mlx_lm`, run with the Python of `bench/.venv`, and lie
outside `bench/harness/`, which imports the standard library only. The
adapters `bench/harness/adapters/mlx_enc.py` and `mlx_gen.py` start them as
their children with `bench/.venv/bin/python -B -m bench.mlx.<program>` from
the repository root."""
