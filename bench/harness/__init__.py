"""Measurement harness of asima.

The harness times asima and the comparison projects under the measurement
protocol of the spec and stands outside the shipped runtime. Every module of
this package imports the Python standard library only. The one exception is
`bench.harness.probes.readers_probe`, whose worker process imports `mlx` to
put a known load on the GPU.

Modules:

- `requests`  reads a request-set file and checks its format.
- `protocol`  runs one session: warm-up, ten rounds, the passes that do not
              decide, in one of two session modes or dry.
- `stats`     median, spread and the lead test.
- `records`   builds, checks and writes result records.
- `machine`   reads the machine state and checks it before a session.
- `readers`   GPU time of a process, system-wide GPU use, peak memory.
- `manifest`  reads and validates the model manifest.
- `frozen`    checks the files a `FROZEN.sha256` names.
- `adapters`  the interface every project implements.
"""
