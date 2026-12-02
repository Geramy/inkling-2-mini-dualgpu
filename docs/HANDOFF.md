# Tensor-parallel Inkling-2-Mini on two RDNA4 GPUs — working handoff

Everything another toolkit needs to pick this up: access, hardware, layout, build,
run, what is proven, what is refuted, and what to do next.

Written 2026-12-01. Every number here came from a run on the machine described
below; where something is derived rather than measured it says so.

**This is the orientation document.** `HANDOFF-detail.md` beside it is the
long-form measurement log kept during the work — far more detail on individual
experiments, arms and dead ends. Read this to get working; read that to find out
whether a specific thing was already tried.

---

## 1. What this is

`Inkling-2-Mini` is a looped mixture-of-experts text model (24 resident layers,
**48 visits** per forward pass, 128 experts with 8 active, NVFP4 for layers 0–19
and Q8_0 for 20–23). It is served by `loom-serve` from the ROCm `hrx-system`
stack.

The unusual part: **the model's forward pass is Loom source shipped with the
model**, not compiled code. A "model package" is a directory holding the weights
reference plus a `program/` tree of `.loom` files — kernels, dispatch, control.
`loom-serve` parses and compiles that program *lazily at the first request*.

So tensor parallelism here is implemented by **editing those kernels**, not by
configuring a framework.

### The goal

Two cards delivering **more than 1.85× a single card on both prefill and
decode**, correctness-gated. Then the same across four cards.

### Where it stands

| | now | ×cards |
|---|---|---|
| prefill | 6,233 pps | 1.62× |
| decode, 1 stream | 112.9 tps | 1.13× |
| decode, 2 streams | — | 1.27× |
| decode, 4 streams | — | 1.32× |

Resident weights 12.26 GiB/card against 18.70 GiB on one card. Correct at 1, 2,
4, 6, 8 and 12 concurrent streams.

**Read those ratios with suspicion.** The one-card baseline has drifted *down*
across runs — 105 → 102.5 → 99.9 → **97.2** tok/s and 4,880 → 4,313 → 3,852 pps — so every
ratio is inflating on a shrinking denominator. Nobody has explained the drift.
**Compare two-card absolutes** and say so when you do.

---

## 2. Access and hardware

```
ssh nexus@10.10.12.41          # the GPU host, hostname UWB-NX01-LLM-CT
ssh nexus@10.10.12.38          # the LXD host it runs on (sudo needs a password)
```

`10.10.12.41` is an **LXD container on bare metal** with four GPUs. A previous
two-GPU cloud VM (`192.102.139.29`) was a VM on this same physical box and has
been deleted — ignore any reference to it.

Four **AMD Radeon AI PRO R9700**, `gfx1201` (gfx_target 120001), 32,624 MiB each,
64 CUs. ROCm at `/opt/rocm`. glibc 2.43. No passwordless sudo. `zip` is absent
(not needed). 224 GB free on `/`.

### Device map — this is not the obvious one

| `amdgpu://` ordinal | card | `unique_id` | PCIe |
|---|---|---|---|
| 0 | card1 | `203b62221f3852a0` | `…60:01.1 / 61 / 62:00.0 / 63 / 64:10.0 / 66 / 67 / 68` |
| 1 | **card3** | `fdc094da253a24d1` | `…00:01.1 / 01 / 02 / 03 / 04:00.0 / 05 / 06 / 07` |
| 2 | **card2** | `3fe7f6286955676d` | `…60:01.1 / 61 / 62:04.0 / 69 / 6a / 6b / 6c / 6d` |
| 3 | card4 | `25aec7e3b2a76ae0` | `…00:01.1 / 01 / 02 / 03 / 04:10.0 / 08 / 09 / 0a` |

Ordinals 0 and 1 are **card1 and card3 — one from each root complex.** The
switch-local pairs are `{0,2}` (card1+card2, diverging at switch `62`) and
`{1,3}` (card3+card4, at switch `04`).

**Switch-local placement is not faster** — measured 2–4% *slower*. Use the
default `{0,1}` unless you are running two trials at once, in which case
`{0,1}` and `{2,3}` are independent.

`ROCR_VISIBLE_DEVICES` **has no effect**. `loom-serve` links no ROCm userspace
(only `libm`, `libgcc_s`, `libc`) and talks to `/dev/kfd` directly. Select
devices by `amdgpu://` ordinal only.

### vLLM is stopped and must be restored

The host normally serves `Qwen/Qwen3.8-27B-FP8` at tensor-parallel-size 4 on port
8000. It was stopped to free the cards. They are **systemd user units** with
`Restart=on-failure`, so `kill` would respawn them — use systemctl:

```bash
export XDG_RUNTIME_DIR=/run/user/$(id -u)
systemctl --user stop  vllm-monitor.service vllm-server.service   # free the cards
systemctl --user start vllm-server.service vllm-monitor.service   # RESTORE when done
```

Fallback reconstructed from `/proc`: `/home/nexus/tp/restart_vllm.sh`.
Its weights are at `HF_HOME=/srv/hf/huggingface`, 146 GB on a **separate block
device** — untouched by any cleanup here.

---

## 3. Directory map

### On the GPU host

```
/home/nexus/tp/
  loom-serve              the serving binary in use (built on this machine)
  loom-serve.staged-from-vm   the older binary shipped from the retired VM
  rebuild.sh              installs dualgpu/program/ into pkg-tp/program/
  gate185.sh              THE acceptance gate; starts with a shard-agreement precheck
  perf_probe.sh           timed decode: 1/2/4/6/8 streams, posts to tp0, server fans out
  pp_probe.sh             timed prefill
  distinct_probe.sh       correctness: N distinct prompts, checked on BOTH shards
  scopecheck.py           static .loom region-scope checker — run on every edit
  check_out.py            single-completion oracle (NOT for distinct_probe's log)
  dualgpu/                clone of the program repo (the source of record)
  pkg-tp/                 the SERVED package — rebuild.sh writes program/ here
    model.json            manifest; host-only, NOT in any repo  ← see §7
    llm_config.json       host-only, NOT in any repo            ← see §7
    weights.loom          host-only, NOT in any repo            ← see §7
    tokenizer.json        12 MB upstream data
    parameter -> /home/nexus/loom-r9700/parameter
    program/              installed copy of dualgpu/program/
  rescue/                 bundles rescued from the retired VM, including
                          tp-archive.tgz (355 superseded files + the earlier
                          HANDOFF and the row-pool fix as an isolated diff)
/home/nexus/loom-r9700/parameter/
  Inkling-2-Mini-UD-Q4_K_XL.gguf     17,629,760,736 bytes — the actual weights
/home/nexus/src/hrx-system/          the C sources: loom-serve, runtime, HAL
~/bin/bazelisk                       the build driver
```

### On the workstation (the superset)

```
Documents/Development/loom-serve-2gpu/
  dualgpu/        the program repo (github.com/Geramy/inkling-2-mini-dualgpu-rdna4)
  repo/hrx-system the C repo — holds EVERY commit from all three machines
  model/          the 16.4 GiB GGUF
  vm-rescue/      bundles + diffs rescued from the retired VM
```

If the host and the workstation ever diverge, **pull from the workstation**.
Three divergent clones previously caused a 151-line clobber.

---

## 4. The two repos

### Program (the Loom source) — `dualgpu`

`github.com/Geramy/inkling-2-mini-dualgpu-rdna4`

| branch | what |
|---|---|
| `main` | the verified two-card path |
| `upstream` | the unmodified single-card program, for diffing |
| `n4-rotation` | four-card ring reduce — **unbuilt, untested** |
| `ab-rendezvous-probe` | throwaway rendezvous-pricing probe |
| `logits-exchange` | split output head + logits exchange (see §6) |
| `no-exchange-budget` | reduce removed (`e3abbbf`) + `harness/budget.sh` — **an instrument, serves garbage** |

`program/` is the **source of record**. Edit those files directly. **Never write
a patch script** — that approach was retired; the chain of 35 scripts is in git
history and in `/home/nexus/tp/archive`.

`package/` holds the rest of the served package: `weights.loom`, `model.json`,
`llm_config.json`, `model.json.lock`. These were hand-edited for the split and
lived on exactly one machine until they were versioned. `weights.loom` matters
most — it independently derives the output head's row slice and calls
`@declare_contiguous`, and the runtime requires that capture to cover the
reflected parameter exactly, so head residency cannot change without editing it.
`tokenizer.json` is deliberately excluded as upstream checkpoint data.
**`rebuild.sh` still installs `program/` only**, so the host's copies of these
four remain authoritative at runtime — closing that is open work.

See the split as a branch diff:

```bash
git diff upstream main -- program
```

23 files differ; `program/kernel/peer_sync.loom` (the exchange) and
`program/kernel/weight_slice.loom` (per-card residency) are new.

### C sources — `hrx-system`

`github.com/ROCm/hrx-system`, fork at `github.com/Geramy/hrx-system`.
Working branch `tp/n2-tensor-parallel`. 16 branches total including a `pr*`
series and an `upstream/*` series — **the fork carries some of those at
different commits than local, so reconcile before opening PRs.**

Commit with the identity already in the history:

```bash
git -c user.name="$(git log -1 --format=%an)" -c user.email="$(git log -1 --format=%ae)" commit ...
```

Write that **inline**. A shell variable holding `git -c …` does not expand as a
command in zsh — that mistake silently skipped two commits here.

---

## 5. Build, install, run

### Build the serving binary

```bash
cd /home/nexus/src/hrx-system
~/bin/bazelisk build //loom/src/loom/tools/loom-serve:loom-serve
cp bazel-bin/loom/src/loom/tools/loom-serve/loom-serve /home/nexus/tp/loom-serve
```

Repo pins bazel 9.3.2. Clean build is ~58 s / 5,428 actions. **Always run bazel
from the workspace root** — running it elsewhere fails with "must be invoked from
within a workspace" and, if scripted, can let the rest of a job continue against
a stale binary. gcc here treats warnings as errors and is stricter than clang:
an `enum-compare` and an incomplete-typedef both broke builds that clang's
`-fsyntax-only` had passed.

### Install the program

```bash
bash /home/nexus/tp/rebuild.sh     # rsyncs dualgpu/program/ -> pkg-tp/program/
```

It prints the commit it installed and edits nothing. It does **not** install
`model.json`, `weights.loom` or `llm_config.json` — see §7.

### Run

```bash
cd /home/nexus/tp
SHARDS=2 ROWS=4 NREQ=4 PORT=8000 bash distinct_probe.sh LABEL   # correctness
SHARDS=2 ROWS=8 PORT=8000 bash perf_probe.sh LABEL              # timed decode
TARGET=1.85 bash gate185.sh                                     # the gate
GPU1=2 SHARDS=2 ... bash distinct_probe.sh LABEL                # pick ordinal 2 as shard 1
```

Probes write `out_<LABEL>.txt`, the server log to `t_<LABEL>.log`, and a
telemetry snapshot to `logz_<LABEL>.json`.

### Verification order — follow it, it exists because of real failures

1. edit `dualgpu/program/…`
2. `python3 -I dualgpu/harness/scopecheck.py <file>` — must pass
3. `bash rebuild.sh`
4. **one two-shard request.** The program parses *lazily at first request*, so a
   successful registration proves nothing.
5. correctness on four distinct prompts of **distinct lengths**, repeated and
   **serialized** — wait for `pgrep -x loom-serve` to come back empty between
   runs. Two servers each asking a 29 GiB pool on a 32 GiB card produces garbage
   that looks exactly like a model bug.
6. `TARGET=1.85 bash gate185.sh`

Single passing runs prove nothing where a race is involved. Never trust a timing
number from a binary carrying scratch instrumentation.

---

## 6. What is proven

- **The split works.** Each card owns half the attention heads, half the expert
  channels, half the output head. 96 exchanges per forward pass (48 visits × 2
  reduce points, `program/dispatch/layer.loom:187` and `:223`).
- **Double-buffering the published region** deleted gate modes 0 and 3 — 192
  launches and 96 spin waits per pass. Decode 1.00× → 1.08×.
  *Mode 0 also cleared the step's fault word; that clear had to move to mode 1,
  or every fault becomes sticky forever.*
- **Fusing the remaining two gates** took a reduce to 3 launches. ~0.5%,
  noise-floor, kept because it strictly reduces work.
- **bf16 exchange payload** halved the bytes: prefill 1.24× → 1.37×. Correct
  8/8. The symmetry is a *correctness condition*: both cards must sum
  `round(a) + round(b)`, so the accumulate reads its **own** published region,
  not its f32 partial — otherwise the cards disagree on a router input and pick
  different experts.
- **The row pool must not grow when sharded.** Admission-time growth left one
  card at 8 rows and the other at 4; different row counts mean different span
  counts, the span table is what the plan digest hashes, so the cards disagreed
  and the reduce poisoned the step with NaN. Fixed in the serve layer.
- **The logits exchange is built and load-bearing** (branch `logits-exchange`):
  +5.8% single-stream decode. Proven by a **negative control** — same build with
  only the launch removed gave 0/8 with every request hanging 300 s.

## What is refuted — do not re-run these

| claim | measurement |
|---|---|
| Decode 1.85× via the output head | head buys 0.427 ms of the step; the rest is not the head |
| The residual is ~3.6 ms | **1.974 ms** by per-stage budget; 3.6 came from dividing total bytes by total step time |
| Half-grid bandwidth loss causes it | the byte-carrying stages split **1.87×** (QKV) and **1.85×** (experts) |
| ~696 hook commands at ~1.5 µs = 1.0–1.8 ms | the **whole** floor incl. the 200,058-row head is 1.141 ms; ≤0.4 µs each |
| The link asymmetry is read-vs-write | **both** benchmark arms are pushes (`peer_bandwidth_benchmark.cc:308-320`, `:76`, `:82`) |
| SDMA beats the shader copy | **0.99×** at 16 MiB, both engines, same binary |
| PCIe topology explains the ceiling | switch-local pair measured 2–4% **slower** |
| VM passthrough caused the residual | two-card decode identical on VM and bare metal (8.85 ms) |
| Grid width is the residual | restoring the plan's CU target (217→434 workgroups) moved **nothing** |
| `dense.split.waves` as a speed lever | 4→16 changed nothing and broke 4-concurrent correctness |
| Halving per-card work helps | `attn_prep` halved loads *and* workgroups: no change |
| A queue lane for the exchange | artifact format has no atomic command kind; prize fell to ~0.14 ms |
| Payload aggregation across reduces | reduce 2's input is a function of reduce 1's output |
| Kernels asking to bypass L2 | default hint is `REGULAR`; nothing requests `REQUIRE_UNCACHED` |

The pattern: **per-card work, parallelism and grid width all measure zero.**
Only bytes move the clock, and only in proportion.

---

## 7. Open work, highest value first

### a. Push instead of pull — the current lead

The exchange **reads** from the peer (`@inkling_peer_accumulate`,
`vector.load<volatile>` from `%peer_in` with cache bypass). PCIe reads are
**non-posted** — a round trip the requester stalls on — while writes are posted.

Measured on this hardware, same pair, same run, three times:

```
0 -> 1   691,738 ns for 16 MiB   22.6 GiB/s   38% of 64 GB/s
1 -> 0   364,016 ns              42.9 GiB/s   72% of 64 GB/s
```

PCIe 5.0 x16 is 64 GB/s **per direction**, 128 GB/s full duplex. Topology is
excluded (above), so the asymmetry is *operational*. This also explains the
epic's largest decode win after the fact: widening the peer read to
`vector<4xf32>` over bands collapsed a dependent round-trip chain from depth 9
to depth 1.

**Design:** each card *writes* its partial into the peer's region, raises its
flag, waits, then accumulates from **local memory only**. The handle is already
bound — the service maps ordinal 1 to the *predecessor's* region in the
predecessor's pool, so writing there is already a cross-card write and no
service change is needed. The prize is bracketed: the local-read arm measured
9.11 ms/token against 9.42 shipped.

**Settled, and it cost this section its evidence.** Both arms *are* pushes.
`OneWay(queue_index, src, dst)` issues `copy_linear` on `queues_[queue_index]`
(`peer_bandwidth_benchmark.cc:308-320`) and the sweep fills its columns at `:76`
with `OneWay(0,a,b)` and `:82` with `OneWay(1,b,c)` — dev0 writing into dev1, then
dev1 writing into dev0. So the asymmetry is **directional between the cards**, not
read-versus-write, and the table above does not support the non-posted-read
argument. What survives independently: PCIe reads are genuinely non-posted and the
accumulate does read from the peer, and the local-read arm brackets the prize at
9.11 against 9.42 ms/token — **~0.3 ms/token, not a doubling**. Dropped to P1,
behind the budget. Unexplained: why one card's push direction is half the other's.
Both paths are seven PCIe hops but hang off different root ports (`60:01.1`
against `00:01.1`), so fabric or IO-die routing is the suspicion, not a finding. An
asymmetric all-reduce cannot exploit it anyway — symmetric transfers are
concurrent, so wall time is the slow direction.

### b. The residual — MEASURED, and smaller than claimed

The per-stage budget exists (`harness/budget.sh`, branch `no-exchange-budget`,
reduce removed at commit `e3abbbf`). It is built on `@inkling.stop_after`
(`dispatch/layer.loom:49`), which truncates a visit at any of its 15 hooks in all
48 visits with every fixed cost still standing. Three passes reproduced every
point within 1.4%.

ms/token, decode, single stream, rows=8, head whole:

| stage (hooks) | N=1 | TP2 no-exch | ratio | deficit |
|---|---|---|---|---|
| floor: embed + head + sample + host | 1.141 | 1.290 | **0.88×** | +0.720 |
| mix_attn (0) | 0.265 | 0.280 | **0.95×** | +0.148 |
| mix_msg + ctrl_qkv (1–2) | 0.374 | 0.359 | **1.04×** | +0.172 |
| norm_in (3) | 0.124 | 0.074 | 1.68× | +0.012 |
| QKV projection (4) | 1.859 | 0.992 | 1.87× | +0.062 |
| attn_prep + attn (5–6) | 0.844 | 0.605 | **1.40×** | +0.183 |
| oproj + post_attn (7–8) | 0.699 | 0.506 | **1.38×** | +0.156 |
| mix_ffn + ctrl_ffn (9–10) | 0.511 | 0.517 | **0.99×** | +0.262 |
| norm_ffn + router (11–12) | 0.197 | 0.185 | **1.06×** | +0.086 |
| experts + post_ffn (13–14) | 4.275 | 2.310 | 1.85× | +0.173 |
| **total** | **10.289** | **7.118** | **1.45×** | **+1.974** |

`deficit = TP2 − N1/2`.

**The residual is 1.97 ms, not the 3.6 ms this document previously claimed, and
the framing that produced 3.6 was wrong.** 363-vs-423 GB/s is total bytes over
*total* step time, and ~2.5 ms of that step reads almost no weight bytes or is
whole on both cards. That is why six hypotheses measured zero: they were
explanations for an artifact of the denominator.

**The byte-carrying stages already split.** QKV 1.87×, experts 1.85× — 60% of the
step at 93% of a perfect split. The half-grid bandwidth story is dead.

**The deficit is work that does not shard.** The floor runs 0.88× — it gets
*slower* — and is +0.720 ms, 37% of the residual. Mixing and loop control sit at
0.95–1.06×, flat.

**Largest addressable item, already written: the output head split.** A third arm
with `sampling_decomposable` on drops the floor 1.279 → **0.873** and the step
7.119 → **6.692** — a measured **0.427 ms/token per card** for one descriptor
key. It follows that the head is ≥0.81 ms of the 1.141 ms floor, so
`TP_DESIGN.md:218` is **mislabelled**: its "1.124 ms fixed host cost … needs no
multi-card anything" is three-quarters a GEMV that TP already splits. True
invariant host+dispatch is ~0.3 ms.

**Ceiling.** With the head split and a free exchange, two cards land ~6.69
against 10.148 = **1.52×**. The remaining ~1.35 ms is loop-controller and mixing
work, 1.341 ms at two cards, and `ld9.43.10` proved it unsplittable. **Decode
1.85× is not reachable by splitting this step further.**

Limits of the instrument: `stop_after=14` is refused ("stage parameter counts
differ"), so experts and post_ffn are one row; points were restricted to a set
monotonic in both arms (0,1,3,4,5,7,9,11,13,99), costing five stage separations.
`command.timestamp` (`ops/command/ops.h:222`) is real, lowered and unused — it
would avoid the A/B subtraction but needs a readback path.

**One arm is missing:** nothing measured TP2 *with* the exchange under this same
protocol, so the reduce chain's true cost cannot be had by subtraction without
mixing regimes.

### c. `weights.loom` is not in the repo — P0 bug

`pkg-tp/weights.loom` independently derives the output head's row slice and calls
`@declare_contiguous`; the runtime requires that capture to cover the reflected
parameter exactly. It is **not in the repo and not installed by `rebuild.sh`**,
and neither are `model.json` or `llm_config.json`. Three hand-edited files of
this work exist only on the host. Same class of mistake as the retired patch
chain. Version them, extend `rebuild.sh`, verify byte-for-byte, re-verify a
two-shard request parses.

### d. Plain mode is still wrong with a split head

`@sampling_race`'s shift is shard-local
(`program/control/chat_sampler.loom:236-239`) and needs a second i64 exchange
(~+10 µs). Every logits-exchange number is temperature 0. `top_p < 1` /
`top_k > 1` rows see `-inf` outside this card's slice: bounded-wrong, not
garbage. **Do not enable `sampling_decomposable` by default until this lands.**

### e. L2

The owner reports no L2 cache hits. Nothing in the serve layer requests
`REQUIRE_UNCACHED`; the default temporal hint is `REGULAR`. For a decode
streaming 2.4–4 GB of weights read exactly once, near-zero hits may be correct —
423 GB/s against ~576–645 GB/s of HBM is ordinary streaming efficiency. **Worth
measuring:** L2 hit rate on the *same* kernel at one card vs two, since the
gates' system-scope acquire/release lowers to `global_inv` / `global_wb
scope:SYS` — a whole-cache invalidate 96 times a token.

### f. Four cards

`n4-rotation` implements a ring rotation: the service reserves **exactly two**
regions at any shard count, so N−1 peer regions is a service ABI change and
rotation is the only program-side shape. The accumulate walks **ascending origin
shard** with one carried accumulator, never arrival order — arrival order differs
per card and the cards must agree bit-for-bit.

Unbuilt. **Warning:** ~9 peer waits per reduce at N=4 against 1 today, so four
cards may decode *worse* even as they unlock capacity.

### g. Capacity arithmetic

16 KiB per position per card ⇒ a stream holding 262,144 K/V costs **4,096
MiB/card**. With ~20 GiB free, **two cards hold four such streams**; eight at
that depth needs N=4. Re-measure the 16 KiB figure against the current build.

### h. Smaller

- `perf_probe.sh` bug: 6- and 8-stream reporting is nested inside the 4-stream
  `else`, so those aggregates only print when the 4-stream arm *fails*.
- Nothing on the host reads the ring's fault words. The sticky code at word 18
  is never cleared *specifically so it can be read later*, and no reader exists.
  What is wanted is a plan-digest-versus-peer log line at the comparison point;
  its absence cost hours on the row-pool bug.
- Reconcile resident 11,154 MiB/card on this host against 12.3–12.5 GiB
  previously.

---

## 8. Traps

- **Lazy parse.** Registration proving nothing is the single most expensive trap
  here. Always fire one two-shard request.
- **`kernel.def` has two sibling regions** — the launch-config block and the
  launch body — and they **cannot see each other's values**. An operand defined
  in the config block is not in scope in the body. This has broken more attempts
  than anything else. `scopecheck.py` catches it statically; it is calibrated to
  zero findings across 414 corpus files.
- **48 visits, not 24 layers.** Layers 6–17 run three times. 96 reduces = 48×2.
- **Equal test inputs hide permutation bugs.** Use distinct prompts of distinct
  lengths, and check **both** shards.
- **Serialize runs.** A previous probe's server still dying while the next starts
  produces garbage indistinguishable from a model bug.
- **Nested heredocs mangle escapes.** A `\n` became a literal newline and every
  run reported "unusable". Write scripts to files instead.
- **`set -e` in a chain.** A script that threw halfway left a package that looked
  built and was not, and the symptom read as a hardware fault. Treat an
  unexplained jump in resident VRAM as an incomplete install, not a device
  problem.
- **Never reload `amdgpu` or reset the GPU.** Reboot the host to recover a wedged
  card.
- **One trial per card pair.** Never two on the same pair.

---

## 9. Conventions

- **Nothing** written into any repo, commit message, PR or comment may reference
  AI assistance, or name any AI vendor, model or tool. No co-author trailers. A commit
  message is a subject and a body describing the change; it ends at the last line
  of real content.
- **No option gates on the serving path.** A proven path becomes the default.
- **Near-zero comments.** Comment only what the code cannot say for itself — a
  constraint a future reader would otherwise undo.
- **Record findings and refutations as they happen**, in `bd` (beads-rs, epic
  `hrx-system-ld9`), including wrong calls, with `file:line` for code claims and
  the arithmetic for performance claims. A refuted hypothesis is worth as much as
  a confirmed one.
- **State a number only if a run produced it.** Never present a derivation as a
  measurement.
