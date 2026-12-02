# Benchmark

`harness/bench.py` is a stdlib-only load test against a running `loom-serve`.
It reports prefill tokens per second and aggregate decode tokens per second at
1, 2, 4 and 8 concurrent streams, and records six greedy answers so output can
be checked by eye.

## Running

`harness/run_cfg.sh` starts a server for a card list, runs the benchmark, and
stops the server. It expects `~/tp/loom-serve` and the package in
`~/tp/pkg-tp`, and works under `~/tp/bench/<label>`.

```bash
bash harness/run_cfg.sh one 9101 0
bash harness/run_cfg.sh pair01 9102 0,1
bash harness/run_cfg.sh pair23 9103 2,3
bash harness/run_cfg.sh variant 9104 0,1 /path/to/program
```

Arguments are label, port, a comma list of one or two cards, and optionally a
program directory to substitute into a copy of the package. The service must be
stopped first so the cards are free.

`harness/mkcfg.py DIR PACKAGE GPUS` writes `devices.json` and per-shard deploy
documents for one or two cards. `harness/mkvariants.sh SRC OUT` builds program
variants that each change one tunable.

`bench.py LABEL` reads `PORT`, `MODEL`, `LEVELS` (default `1,2,4,8`), `GEN`
(tokens per stream, default 256) and `OUT` (default `~/analysis`), and writes
`bench_<LABEL>.json` there plus a one-line summary on stdout.

## Reading the result

- `prefill_pps` is prompt tokens per second for a long prompt, median of three.
- `decode_agg_tps` is total generated tokens per second across all streams, best
  of two runs; divide by the stream count for the per-stream rate.
- `answers` should be sensible. A fast number with wrong answers is not a result.

## Measured on the W7900 host, 2026-12-02

| cards | prefill (pps) | decode tok/s at 1 / 2 / 4 / 8 streams |
|---|---|---|
| one | 3252 | 101.1 / 144.8 / 209.9 / 286.7 |
| two, pair {0,1} | 4681 | 106.5 / 165.9 / 259.4 / 375.0 |
| two, pair {2,3} | 4809 | 111.0 / 174.5 / 271.5 / 391.5 |

The two pairs are identical hardware and differ by 3 to 4 percent, so
differences smaller than that are noise.
