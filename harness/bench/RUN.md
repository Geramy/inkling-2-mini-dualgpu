# GPU runbook for the ceiling benchmarks

How to measure the device ceilings and the program's own kernels with `loom-benchmark` on the W7900 host, and how to read the result. The model that the numbers feed is `docs/CEILING.md`. Nothing here has been run on a device: every command that opens a GPU is untried, and the first step exists to find out whether the device URI form is right.

## Rules for the GPU phase

- Use loom ordinals 0 and 3 only. The host has had hard resets involving cards 1 and 2. `run_gpu.sh` refuses any other ordinal.
- One process on a card at a time. Before starting, nothing else may hold the cards: `pgrep -a loom-serve` must be empty, and the service units must be stopped (`docs/SERVICE.md`). The cards belong to whoever is serving or testing; ask before taking them.
- Never reload `amdgpu` and never reset a card. A wedged card is recovered by rebooting the host.
- If a command is refused by the permission system, do not retry it; report it.
- Stop at the first sign of trouble. `run_gpu.sh` stops itself when `uptime -s` or the kernel fault count changes.

## What to record around every run

Before and after each module run, record

```
uptime -s
sudo journalctl -k --no-pager | grep -ciE 'page fault|CmpltTO|device lost'
```

`run_gpu.sh` does this after every benchmark and appends one line per benchmark to `OUT/gpu/guard.log`. The account `gloveles` is not in group `adm`, so `dmesg` is refused and `journalctl -k` prints only a hint and returns a count of zero. A zero read that way means nothing. Either add the account to `adm`, or run the script with `KERNEL_LOG='sudo journalctl -k --no-pager'` after `sudo -v`. With neither, the script refuses to start.

A change in `uptime -s` is a reboot. A rise in the count is a fault. Either one ends the session; keep `guard.log` and the benchmark that was running.

## Build and prepare (no GPU)

On the Linux host, in an own copy of the tree (not in `~/hrx-system` or any of the other build directories):

```
mkdir -p ~/hrx-bench && cd ~/hrx-bench && tar xzf /tmp/hrx-bench.tgz
~/bin/bazelisk build --linkopt=-fuse-ld=lld --host_linkopt=-fuse-ld=lld \
  //loom/src/loom/tools/loom-benchmark:loom-benchmark \
  //loom/src/loom/tools/loom-link:loom-link \
  //loom/src/loom/tools/loom-compile:loom-compile
export PATH=$HOME/hrx-bench/bazel-bin/loom/src/loom/tools/loom-benchmark:$HOME/hrx-bench/bazel-bin/loom/src/loom/tools/loom-link:$HOME/hrx-bench/bazel-bin/loom/src/loom/tools/loom-compile:$PATH
```

Link and prove every module, from a checkout of this repository:

```
UNIT_COUNT=96 bash harness/bench/compile_all.sh program OUT
```

This writes `OUT/MODULE.loombc` (the benchmark module linked with the program files it needs), `OUT/facts.tsv` (registers, LDS, occupancy, code size per kernel) and a compile report for every kernel. `UNIT_COUNT=96` only affects the offline compile; the device runs use the real unit count.

## Order

1. Device ceilings, then the dispatch floor, then the kernels. A kernel's percent-of-ceiling needs the ceilings first.
2. Within a module, decode shapes before prefill shapes.
3. For each module the pre-pass first, then the timed passes.

### 0. Pre-pass, once per module

The authored buffers were sized from the kernels' declared views and have never run. A wrong size would be an out-of-bounds access on a card, so run each module once under the access sanitizer, which turns it into a reported failure:

```
PREPASS=1 bash harness/bench/run_gpu.sh 0 OUT kernels_mix 1
jq '.failures // [] | length' OUT/gpu/kernels_mix/card0/rep1/*.prepass.json
```

Start with the smallest module (`ceiling_memory`), then `ceiling_wmma`, `kernels_dense`, `kernels_experts`, `kernels_mix`. The first command of the whole session should be `ceiling_memory` on ordinal 0; its `device` section in the result shows the device identity and whether `--device=amdgpu://0` was accepted. If the URI form is rejected, fix it in `run_gpu.sh` before anything else.

### 1. Device ceilings

```
bash harness/bench/run_gpu.sh 0 OUT ceiling_memory 5
bash harness/bench/run_gpu.sh 3 OUT ceiling_memory 5
bash harness/bench/run_gpu.sh 0 OUT ceiling_wmma 5
bash harness/bench/run_gpu.sh 3 OUT ceiling_wmma 5
```

| benchmark | what to take from it |
|---|---|
| `stream_read_1gib`, `stream_read_256mib` | achievable VRAM read bandwidth: the larger of the two medians. Both footprints exceed the 96 MiB last-level cache |
| `stream_read_64mib` to `_4mib` | the cache effect: a footprint at or below 96 MiB (64 MiB, 16 MiB, 4 MiB) may exceed the DRAM rate |
| `stream_copy_1gib` | achievable read + write bandwidth |
| `wmma_8192x4096x2048` | achievable matrix FLOP/s: take the median; `wmma_1536x2304x2048` is the program's own shape |
| `dispatch_empty_1`, run with `BATCH=1 RING_BYTES=0` | isolated dispatch latency |
| `dispatch_empty_1` with `BATCH=64`, `dispatch_chain` with `BATCH=64 RING_BYTES=0` | amortised and dependent-chain dispatch cost |
| `dispatch_empty_96`, `_1024`, `_8192` | cost of the grid itself |

`RING_BYTES=0` records one hot binding set, which is what a latency probe wants; `loom-benchmark` also accepts `--input-ring-count=1`.

### 2. Kernels

```
for module in kernels_dense kernels_experts kernels_mix; do
  bash harness/bench/run_gpu.sh 0 OUT $module 5
  bash harness/bench/run_gpu.sh 3 OUT $module 5
done
```

Each invocation of `run_gpu.sh` runs the whole benchmark list of the module `REPETITIONS` times, one `loom-benchmark` process per benchmark. Doing card 0 then card 3 alternately over five passes keeps slow drift from landing on one card.

The decode benchmarks use `--input-ring-min-bytes` of 384 MiB (four times the last-level cache), so successive launches in a batch read different copies of the weights and a kernel never finds its weights cached; the program itself reads about 2.5 GB per step against a 96 MiB cache. `RING_BYTES=0` would measure hot-cache behaviour and is not representative.

For the chained benchmarks (`experts_decode_*`, `ctrl_*`, `experts_prefill_*`) the primary score is the whole chain. To split it into dispatches, rerun a single benchmark with `PROFILE=true` and read the profile replay:

```
jq '.work_items[].profile_replay.summary.rows[] | select(.type=="dispatch_function") | {function_name, mean_ns: .timing.mean_ns}' RESULT.json
```

Profile replay is a separate instrumented run after the timed window and is not comparable with the primary score (`loom/docs/src/workflows/benchmark.md`); use it for proportions only.

## Noise

The two card pairs differ by 3 to 4 percent on identical hardware (`docs/BENCH.md`), so a difference under 4 percent is not a result.

- Five passes per card; `report.py` prints the median of the per-pass p50 and the spread `(max - min) / median`. Distrust any row whose spread is above 4 percent and rerun it.
- A before/after comparison of two variants of a kernel uses interleaved windows in one process, never two separate runs:

```
loom-benchmark OUT/MODULE.loombc --device=amdgpu://0 --config-file=harness/bench/config/tp2_decode.json \
  --compare=@baseline,@variant --interleave=ABABA --repetitions=4 --measure=dispatch_complete \
  --batch-size=64 --input-ring-min-bytes=402653184 --output-format=jsonl --output=compare.jsonl
jq 'select(.row=="comparison") | {ratio_p50, speedup_p50, candidate_p50_spread_ppm}' compare.jsonl
```

  Both candidates must plan the same single sample; add `--sample=N` if a benchmark has more. Treat a speedup as real only above the spread reported with it and above 4 percent.
- Check `measurement.timing_interpretation.warnings` in every result; a non-empty list means a short window or unstable spread.

## From the JSON to GB/s, TFLOP/s and percent of ceiling

`harness/bench/report.py` holds, per benchmark, the bytes and FLOPs of one launch (`--work` prints them; they are derived in `docs/CEILING.md`) and divides by the median `measurement.operation_timing_ns.p50`.

```
python3 -I harness/bench/report.py --work
python3 -I harness/bench/report.py OUT/gpu/ceiling_memory/card0/rep*/stream_read_1gib.json
python3 -I harness/bench/report.py OUT/gpu/kernels_dense/card0/rep*/*.json OUT/gpu/kernels_experts/card0/rep*/*.json OUT/gpu/kernels_mix/card0/rep*/*.json \
  --bandwidth-gbs BANDWIDTH --tflops TFLOPS --rank
```

`BANDWIDTH` is the `stream_read_1gib` GB/s from the first command and `TFLOPS` the `wmma_8192x4096x2048` TFLOP/s. The same arithmetic by hand, for one result:

```
GB/s    = bytes_per_launch / (p50_ns * 1e-9) / 1e9
TFLOP/s = flops_per_launch / (p50_ns * 1e-9) / 1e12
percent of ceiling = achieved / ceiling
```

The output has one table row per benchmark: p50, spread, GB/s and percent of the bandwidth ceiling, TFLOP/s and percent of the FLOP ceiling. A decode GEMV or expert kernel is judged against the bandwidth ceiling, a prefill GEMM or WMMA expert kernel against the FLOP ceiling, and the small kernels (`rms_norm_decode`, `router_logits_n1`, `ctrl_*`) against the dispatch floor from section 1.

## Where optimisation pays

`--rank` weights each decode kernel by how often a step calls it and orders them by recoverable time:

```
calls per step    = the last column of the benchmark table in docs/CEILING.md
measured ms       = calls x p50
ceiling ms        = calls x max(bytes / bandwidth_ceiling, flops / flop_ceiling)
recoverable ms    = measured - ceiling                  (time share x gap to ceiling)
```

Rows at the top are where a kernel change buys the most per step. Compare the sum of the benchmarked kernels against the measured step time of the whole program (`docs/HANDOFF.md` section 7b gives the per-stage budget for the other host): the difference is what no single kernel owns, namely launch gaps, the exchange and the loop control, and is the target for program-level work. Kernels not benchmarked (attention, exchange, mix states, conv, sampling; see `docs/CEILING.md`) are in that difference.

Two checks before believing a ranking:

- A kernel at 90 percent of the bandwidth ceiling cannot be improved by streaming changes; a kernel at 30 percent with 31 percent occupancy and 168 vector registers (`OUT/facts.tsv`) is a candidate for a register-pressure change first.
- A chained benchmark's score includes its small kernels; split it with `PROFILE=true` before attributing the gap to the large one.

## Host to device and device to host copies

Not measurable with anything that exists. No ROCm utilities are installed, `loom-benchmark` times kernels only, and the repository's `peer_bandwidth_benchmark` copies between devices and takes the first two endpoints (`runtime/src/iree/hal/driver/amd/cts/peer_bandwidth_benchmark.cc:136-178`), which are ordinals 0 and 1; it must not be run here. What the measurement needs, to be written and reviewed before any run:

1. For one card (ordinal 0, then ordinal 3): a pinned (registered) host buffer of 512 MiB; copy host to device and device to host at 1, 2, 4, 8, 16, 32, 64, 128, 256 and 512 MiB, host wall time around submit and completion, median of at least 20 copies per size, plus 4 KiB, 64 KiB and 256 KiB copies for latency. Report GB/s per size.
2. Cards 0 and 3 copying at the same time, each from its own pinned buffer: aggregate GB/s and the per-card rate against the single-card rate. The host DRAM traffic is the aggregate rate (the DMA reads host memory once per byte).
3. "RAM feeds four cards": untestable here, because only ordinals 0 and 3 may be used. Compare the two-card aggregate with the measured host read rate of 192 GB/s (`docs/CEILING.md`); the four-card claim then rests on extrapolation, not on a run.

Interim end-to-end figure with what exists: on one card only, serve the model with `loom-serve` on ordinal 0, park a checkpoint of known context length and resume it (`docs/SERVICE.md`, the spill section; pairs are not supported there), and divide the snapshot bytes of `docs/CEILING.md` (`32768 N + 171,606,016`) by the resume time. This includes serving overhead and is an upper bound on the copy cost.

The ordinal to PCIe address mapping, needed to know whether cards 0 and 3 share a root complex, is printed in the `device` section of the first result; compare it with `lspci -tv` and `/sys/class/kfd/kfd/topology/nodes/*/properties` `location_id` (58112, 49920, 768, 1536).

## Peer link

The exchange moves 442,368 bytes per token per direction in 96 reduces, so it is latency-bound at decode and bandwidth-bound only at prefill (906 MB per 2048-token pass). The stock benchmark cannot pair ordinals 0 and 3. Until its device selection is changed (a source change in the `hrx-system` tree, not made here), the cost of the exchange comes from the program itself: run the budget protocol of `docs/HANDOFF.md` section 7b on a pair, with and without the reduce, as the owner of that work directs.

## Disk and DRAM (already measured, repeatable without a GPU)

```
gcc -O2 -pthread -o dram_copy harness/bench/dram_copy.c
for mode in copy read write; do for threads in 1 2 4 8 16 32; do ./dram_copy $mode $threads 256 20; done; done
bash harness/bench/disk_bench.sh DIRECTORY
```

`disk_bench.sh` writes at most 4 GiB at a time and removes its files. Record `uptime -s` before and after, and run nothing else on the disk.
