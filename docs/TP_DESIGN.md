# Multi-GPU (TP + KV split) for Inkling-2-Mini on Loom

Goal: run one model across 2 or 4 AMD Radeon AI PRO R9700 cards with tensor
parallelism and a split KV cache, portable to a 4-GPU host.

Tracked in beads under epic `hrx-system-ld9`. Work targets `hrx-system` **main**
(`5fbb30ba`), not the `release/v0.3` line the published wheel came from.

---

## GOAL AND PLAN

**Goal — full tensor parallelism, not experts only.** TP=N means *every*
splittable tensor is split across N cards: attention (QKV, the attention op,
the output projection), the expert FFN (`gate_up` column, `down` K), the
head/vocab projection, the KV cache by head, **and weight residency** so the
split frees VRAM instead of only dividing arithmetic. Single-stream decode gets
faster per card added; batching raises aggregate throughput on top.

**Two targets, both measured against the single-card oracle** (108.04 tok/s
median decode, token digest `8ba2a2ff3ba851ce...` over 12 fixed greedy prompts,
reproduced token-identical twice):

| | N=2 | N=4 |
|---|---|---|
| decode speed | **~1.4x** | **~1.8x** |
| per-card VRAM, from 30.71 GiB | **~18-20 GiB** (frees ~11-12) | **~12 GiB** (frees ~18) |

Speed figures are projections on measured inputs: 77.2% measured splittable
share, measured split efficiency, and the model-emitted handshake replacing the
service-side copy exchange. They are not yet measurements.

**Legal shard counts are {1, 2, 4, 8}**, bound by `kv_heads = 8`. The expert
block split alone allows any N in 1..18, but attention does not: N = 3, 6, 9, 18
leave fractional KV heads. The GQA ratio of 3 holds exactly at every legal N
(12/4, 6/2, 3/1), so bit-exactness is structural rather than incidental.

**Done when** (1) N=1 is byte-identical to the single-card run at every stage;
(2) N=2 is token-equal; (3) N=2 decode tok/s beats the oracle **and** per-card
VRAM falls measurably; (4) N=4 runs; (5) `ld9.6`, `ld9.7`, `ld9.8` close on
measured numbers rather than estimates.

### The architecture, settled

The reduce moves **no payload**. A consumer reads its peer's published partial
*in place* through an adopted storage root -- proven byte-exact on hardware by
`PeerLoadTest.StageDispatchReadsPeerShardThroughAdoptedRoot`, whose
distinct-placement guard stops it degrading into a local read. Only ordering
crosses, as one flag word.

Ordering is **model-emitted**, not service-submitted. The service cannot inline
an exchange into a model root (`iree_hal_queue_execute` takes exactly one
command buffer, there is no batched variant, and buffers are immutable after
`end`), and it cannot get ordering by sharing a queue either, because
`queue.h:1201-1202` makes queue submissions non-FIFO -- ordering in this HAL is
semaphore-only. But the Loom kernel language already expresses system-scope
32-bit acquire/release atomics (`LOOM_OP_VIEW_ATOMIC_STORE` at
`ops/view/ops.h:387`, the acquire load at `:343`, a complete producer/consumer
handshake committed at `test/corpus/memory/atomic/narrow/observations.loom:322-341`,
AMDGPU lowering branching on `LOOM_ATOMIC_SCOPE_SYSTEM`). So the model program
publishes and waits itself, inside its own command stream, and the 96 separate
exchange submissions disappear.

That matters because **submission, not transfer, was the cost**: at chain depth
48 an exchange measured 9.78 us of which **8.36 us was host submission**.
Removing the submission and the copy takes 96 reduces from ~940 us to a
projected ~100 us.

**Flag protocol:** one i32 per card at `shard * 4096` in ordinal 2. Publish is
`view.atomic.rmw<addi> 1` with release/system; the wait spins on acquire/system
loads while `(int32)(theirs - mine) < 0`. A symmetric monotonic counter, never
reset, correct if one card runs a whole step ahead. The signed-difference form
is mandatory -- a plain unsigned compare breaks after ~2.4 days of continuous
decoding at 96 reduces/token. Every slot primes to **zero**, by the service,
with a drain on every card before admission: a card priming its own slot is
ordered against its own work but not another card's.

This is the monotone counter rejected earlier for the HAL exchange, where
recorded command buffers carry immediate values and a counter needs a fresh
immediate per exchange. The model-emitted route computes the value in the
dispatch instead of baking it at record time, so the design becomes available
exactly where it was impossible.

**Storage contract, frozen at three ordinals** (declared only when `shards > 1`):

| ordinal | contents |
|---|---|
| 0 | this card's published partial, device root, `packet_capacity * 9216`, align 256 |
| 1 | the predecessor's published partial, adopted |
| 2 | the whole flag reservation, `shards * 4096`, align 4096, slot i at `i * 4096` |

One root for the flags rather than two keeps the ordinal count independent of N
and leaves ring *direction* with the model program, which computes both slot
offsets from `inkling.shard` / `inkling.shards`. "Writes only its own slot" is a
convention the binding cannot enforce, since a 4096-byte page exceeds the word.

**Shard identity** travels in the `%options` JSON of `@text_prepare_v1` as
`{"inkling.shards": N, "inkling.shard": i}`; `{}` still means single-card.
`inkling.sampling_decomposable` (0/1, default 0) gates the head split, because
the vocab split is only correct for decomposable sampling.

### Staged plan

| stage | work | status |
|---|---|---|
| 1 | shard identity, N=1 inert, multi-device serving config | **done, gate 2** |
| 2 | expert `gate_up` column + `down` K split | **done, gate 4** |
| 3 | head/vocab row split + `sampling_decomposable` gate | **done, gate 5** |
| 4 | QKV head split | **done, gate 6** -- 95.4% efficient |
| 5 | attention op head split | **done, gate 7** -- ~2%, correctness only |
| 6 | oproj column split + two-argument residency policy | **done, gate 8** at 1.000x |
| 7 | `down_wmma` split, gated un-fusing, reduce plumbing | **done, gate 10**, both prompt sets |
| 8 | KV pool split + conv narrowing | **done, gate 11**, both prompt sets |
| 9 | `Shape A` weight-policy options argument (service) | **done**, non-breaking proven |
| 10 | flag pool, ring, prime-and-drain, readiness gate (service) | **done**, 4/4 on cards |
| 11 | the park: 3 blocking calls on the owner turn (service) | **done**, fixed and explained |
| 12 | **arm C and N=2 token equality -- the milestone** | blocked on reclaiming gpu1 |
| 13 | the 6-to-5 launch merge, then re-measure | after arm C |
| 14 | residency wave 1: `gate_up` + attn Q/K/V + vocab | planned |
| 15 | `ffn_down_exps` repack (memory + retires a hand-written kernel) | planned |
| 16 | local attention ring split, 80 MiB/row | planned |
| 17 | `gate_up_wmma` split -- optimisation only, not correctness | planned |

**The service side is complete and pushed** -- five commits on
`Geramy/hrx-system` → `tp/cross-device-atomics`: HAL peer atomics, the
atomic-flag exchange, adopted storage roots, the tensor-parallel ring, and the
deployment-shape documentation. All four service tests pass on the cards,
18/18 green uncached.

**Eleven consecutive byte-identical N=1 gates**, every one at core digest
`8ba2a2ff3ba851ce...3026`, the last two also at long digest
`8815000a7cd5c1da...9473` which reaches the wmma expert path above 48 prompt
tokens. Two independent controls sit behind them: an unmodified copy of the
package on the other card, and a *pristine* package through the lean
deployment document, so neither reference digest comes from the sharded build.

**What is NOT proven: two cards producing correct output together.** Every
split is inert at one shard and the service path is proven end to end, but no
N=2 token-equality result exists. A sharded deployment reaches `ready` and
returns an empty body, which is expected while the reduce runs against a ring
whose words were never primed on the descriptor path used for timing --
`ready` must not be read as working.

### Measured, on 2x R9700 -- every first-party number in one place

**Oracle, single card.** Core digest `8ba2a2ff3ba851ce...3026` over
`bench_common.PROMPTS[:12]` (23-29 prompt tokens); long digest
`8815000a7cd5c1da...9473` over three prompts at 38 / 51 / 329 tokens, chosen to
straddle the 48-row boundary that selects the wmma expert path. 108.04 tok/s at
full context, 108.28 lean.

**Ten consecutive byte-identical N=1 gates**, the last over both prompt sets,
with two independent controls behind them: an unmodified copy of the package on
the other card, and a *pristine* package through the lean deployment document.
Neither reference digest comes from the sharded build.

**Decode step breakdown** (9.201 ms/token), via the package's own
`stop_after` gating plus two skip configs:

| component | ms | % | split | measured efficiency |
|---|---|---|---|---|
| expert GEMM | 3.553 | 38.6% | yes | 76% |
| QKV projection | 1.767 | 19.2% | yes | **95%** |
| head / vocab | 0.726 | 7.9% | yes | **94%** |
| oproj | 0.704 | 7.7% | yes | pending |
| attention op | 0.350 | 3.8% | yes | **~2%** |
| norms + mixing | 0.456 | 5.0% | no | -- |
| router | 0.205 | 2.2% | no | -- |
| post_ffn + combine | 0.186 | 2.0% | no | -- |
| attn_prep + post_attn | 0.130 | 1.4% | no | -- |
| **fixed host cost** | **1.124** | **12.2%** | **never** | -- |

Structural splittable share **77.2%**; effective **~69.6%** once measured
efficiencies replace assumed ones. The predictive rule: **the size of the
divided work beats both invasiveness and structural share.**

**Compute speedup** (reduce absent, so output is wrong by design at N>1):

| | tok/s | ms/token | vs N=1 |
|---|---|---|---|
| N=1 | 108.28 | 9.237 | 1.000x |
| N=2 | 155.51 | 6.430 | **1.436x** (includes oproj) |
| N=4 | 186.30 | 5.368 | 1.721x (before oproj) |

**Reduce structure cost, measured (arm B).** The six-launch model-emitted
structure with both waits returning immediately: **0.732 ms/token** for 96
reduces -- 7.63 us a reduce, **1.27 us a launch** derived, with copy and
accumulate inside that difference. Against the copy exchange's measured
0.939 ms, the advantage is only **0.207 ms before any waiting is counted**.
Two earlier estimates of this quantity, 0.14 ms and 0.2 ms, were both wrong by
3-5x in the same direction: a structural argument does not produce a number.

The cost is launch overhead, not work -- the copy and accumulate move ~27 KB a
reduce, under 3 us of bandwidth across all 96. It is 576 kernel dispatches.
A sound merge (`raise_published` with `wait_published`, since the raise targets
this card's own word) takes six launches to five and ~0.12 ms back, putting the
floor near 0.61 ms.

**The comparison is not symmetric, which is why the route still stands.** The
copy exchange's 0.939 ms does not include the ordering it needs to be correct:
a service cannot inline an exchange step into a model root
(`iree_hal_queue_execute` takes one command buffer, no batched variant exists,
buffers are immutable after `end`), and a shared queue grants nothing because
`queue.h:1201-1202` makes submissions non-FIFO. The only service-side fix
"fixes correctness, not cost". The model-emitted route's ordering is free:
recording order inside one command stream orders the store, the wait and the
consumer dispatch together.

**Residency** proved at **97.7%** of predicted -- 230.3 MiB measured against
247.2 MiB, sampled under load with a 1200-token generation in flight.

**Weight accounting**, parsed from the GGUF tensor index: 16.408 GiB over
17,617,780,736 bytes, **99.93% attributed**; experts 89.7% (the model is a UD
mix of 20 NVFP4 and 4 Q8_0 layers); splittable without repack 10.257 GiB, with
repack a further 5.072 GiB, **irreducibly replicated only 0.620 GiB** -- three
quarters of which is `token_embd.weight`.

**The placement guard fires on hardware** in 1.5 ms before a byte of weight
loads, and **the flag readback is a committed regression** that dirties the
reservation with `0xDEADBEEF`, proves the dirt took, then primes and asserts
zero across every word.

### Known limits, recorded rather than discovered later

- **1.124 ms/token (12.2%) is fixed host cost** no TP touches -- per-token
  service turn, sampling, HTTP streaming, not GPU work. `stop_after=4` with no
  attention, FFN or experts still measured only 540 tok/s. Shaving it is worth
  about as much as the entire experts-only split, and needs no multi-card
  anything. A separate thread.
- **Prefill is incorrect at N>1** until stage 10. Decode is valid because
  gfx1201 uses `gate_up`/`down`, and `down_w64` is not exercised on this card.
- **Two concurrent spin waiters on one card collapse throughput** by more than
  an order of magnitude and go bimodal (`device.h:213-218`), so the two
  per-visit reduce points must serialize in one chain.
- **The model-emitted handshake is hardware-dependent** in a way the copy route
  was not: it works here because `select_exchange` picked the dispatch family on
  gfx1201. Where it falls through to a transfer family, a model dispatch cannot
  bind the flag region at all. The service validates this per card at
  registration and fails loudly.
- `top_p < 1` / `top_k > 1` are **not** decomposable, so the head split is off
  unless a deployment asserts otherwise. Correct sampling costs those bytes.


Branch: **`Geramy/hrx-system` → `tp/cross-device-atomics`**, held on the fork
until a model path drives the exchange (per `loom/AGENTS.md`: a producer whose
only consumer arrives in a later PR is not an independently valid change).

| commit | contents |
|---|---|
| `7864cf0023` | `[HAL]` peer atomics for device-local uncached memory on GC12 |
| `9eb47f9d66` | `[Loom]` cross-device shard exchange via peer-written atomic flags |
| `6a1d82fa4b` | `[Loom]` declared storage root adopts a service-supplied region |

**Working, measured on 2x R9700:** cross-device shard exchange at **8.30 us**
(48-deep serial chain, 4608 B, N=2) = 398 us/token = **4.3% of budget**. Zero
cross-device semaphore edges. Re-verified green with zero skips:
`device_group_test` 15/15 (2627 ms), `peer_load_test` 2/2 (130 ms), including a
genuine cross-card peer read of 2304 words whose distinct-placement guard held.

### Both earlier gates are resolved

1. **Peer-copy path above the driver — resolved.** Peer access works at two
   levels: peer-written atomic flags order the exchange, and a dispatch reads
   peer memory *directly*, no copy command, through an adopted storage root. No
   new IR construct was needed. The binding table is built per invocation by the
   runner module (`program/module.c:136-137`) from refs the model program passes
   to `runner.execute_N`, and `storage.buffer(ordinal)` returns the
   service-supplied root with **no device check**. The only obstacle was storage
   initialization allocating every declared ordinal itself;
   `loom_runtime_storage_adoption_t` lets a declared root adopt a supplied
   region instead.
2. **`scripts/gen_hooks.py` absent — accepted and handled.** The generator is in
   no cloned repo (`gen_llm.py` writes `model.loom` and weight policies, not the
   dispatch hooks). `hooks_experts.loom` is therefore edited directly with a
   header note recording the divergence and why.

### Flag protocol: monotone counting rejected FOR THE HAL EXCHANGE

*(Superseded in part. The reasoning below is correct and still binding for the
HAL exchange, but the exchange is no longer on the fast path: the model-emitted
handshake uses a monotone counter, which is available there precisely because a
dispatch computes the value at execution instead of carrying a record-time
immediate. See GOAL AND PLAN.)*

The committed exchange keeps **sense-reversing flags with `CONDITION_EQUAL`**. A
64-bit monotone counter with `>=` was proposed and withdrawn on two findings:

- Atomic wait/store values are **recorded immediates**
  (`runtime/src/iree/hal/atomic.h:102`); only the buffer *ref* can be indirect,
  never the value. Counting needs a fresh immediate per exchange, so it forces
  either per-exchange re-recording -- exactly the cost whose removal bought
  8.30 us -- or periodic resets, reintroducing the reset that caused the wedge.
- "Permanently dead device" was an overstatement.
  `device_group_test.cc:1245-1265` already tests a stray flag write: it yields
  `DEADLINE_EXCEEDED`, and a corrective write releases the exchange with the
  payload intact. It is a host-detectable stall, not a corpse. The HAL is in any
  case explicit that issued waits "are not guaranteed to be cancellable"
  (`command_buffer.h:676-680`), so no flag protocol rescues a wait already
  spinning on an unreachable predicate.

The wedge itself was a **harness defect, not hardware**: priming used
`queue_fill_linear` + `queue_flush` across two devices' queues, so a step-0
store could be clobbered back to the primed value. Deciding evidence was device
0 *completing* step 0 while the forward slot still held the priming value --
overwritten after the fact, not published early. `ResetFlags` is gone; priming
chains both fills on one device and host-waits. 5 clean runs, ~270k exchanges.

### Remaining work as of the experts-only stage (historical)

1. `loom/src/loom/serve/service/text/model.c:295-299` passes `0, NULL` for
   adoptions. The single seam.
2. `program/prepare.loom:128-137` rejects any non-empty options, so shard
   identity cannot reach the model program. Needs the existing `@config_i64`.
3. `program/dispatch/hooks_experts.loom` must declare the sharded roots.

The adoption set's ordinals must match roots the model program declares, so
**(3) leads (1)**, or they move together. Interface contract, fixed: identity
arrives as i64 config values `inkling.shards` and `inkling.shard`.

**Serving config needs almost no new code.** `loom-serve` rejects repeated
`--device` (`tools/loom-serve/options.c:98`) but that is only the shorthand;
`--devices=path.json` takes named entries, and
`serve/server/device_configuration.h` already carries up to
`IREE_HAL_TOPOLOGY_MAX_DEVICE_COUNT` devices, independent pool owners, and
`{"device":"key"}` placement selectors -- the `PLACEMENT_REQUIRED` mechanism
shard pools need. Shard pools can be declared in JSON.

**First gate is N=1 byte identity:** thread shard identity through
`prepare.loom`, run with `shards=1`, require byte-identical output against the
single-card run. Needs no adoption set, independent of the generator question.

### N=1 gate: PASSED five ways

All five runs produced digest
`8ba2a2ff3ba851ce41adb80a7544d1a458be97986fd75b4f28008ce2c3123026`, all 12
fixed greedy prompts matching token-for-token:

| run | tok/s | verdict |
|---|---|---|
| baseline, card 0, original package | 108.04 | reference |
| unmodified copy on card 1 (control) | 107.95 | token-identical |
| modified prepare, options `{}` | 108.44 | token-identical |
| modified prepare, `shards=1, shard=0` | 107.04 | token-identical |
| **+ sliced expert kernels at N=1** | **108.47** | **token-identical** |

The card-1 control rules out "different card" and "different directory" as
confounds. The last row is the strongest single result: the expert slicing is
exactly neutral at `block_first=0, block_count=18`.

The split genuinely splits -- baseline `8ba2a2ff`, N=2 shard 0 `d2dd9845`,
N=2 shard 1 `c96db3f6`. Three distinct digests is what it must be; making
`shard0 + shard1 == baseline` is precisely what the missing all-reduce does.

### THE CEILING on experts-only TP -- why the scope widened

*(Historical. This section measured the ceiling of splitting experts ALONE and
is what drove the move to full TP. The 1.24x N=2 figure is not the project's
target; see GOAL AND PLAN.)*

Measured expert-GEMM share of a decode step, via a skip-config on the GEMMs:

```
expert GEMMs on       108.26 tok/s   9.237 ms/token
expert GEMMs skipped  175.93 tok/s   5.684 ms/token
expert GEMM cost      3.553 ms/token = 38.5% of a decode step
```

Measured with the split implemented (no exchange yet, so output is wrong by
design -- timing is the point):

| configuration | tok/s | ms/token | gross |
|---|---|---|---|
| N=1 whole model | 108.47 | 9.219 | 1.000x |
| N=2 shard 0 | 127.42 | 7.848 | **1.175x** |
| N=4 shard 0 | 139.57 | 7.165 | **1.287x** |

Amdahl on a 38.5% share caps experts-only TP regardless of card count and
regardless of overhead:

```
perfect N=2 expert split   0.615 + 0.385/2 = 0.8075  ->  1.24x
perfect N=4 expert split   0.615 + 0.385/4 = 0.7113  ->  1.41x
perfect infinite split     0.615                     ->  1.63x  ABSOLUTE
```

The measured 1.175x gross at N=2 is already **76% of the achievable 1.24x**, so
the kernels are near their limit. The binding constraint is the **61.5% of the
decode step that is not expert GEMM**, not the quality of the split.

Consequence for the plan: approaching Nx requires `ld9.8` (TP on attention and
the dense path) as well. The 50-root restructure cost is **fixed** while its
benefit grows with how much gets split, so building it for ~1.09x is a bad
trade and building it as the foundation for ~1.6x is a good one. That is the
decision, and it waits on two measurements: per-root submission cost (the
~600 us ring overhead is an estimate, never measured -- above ~15 us per root
the N=2 net reaches break-even), and a decode-step breakdown locating how much
of the 61.5% is attention plus dense projections.

Sub-linearity of the split, both real and both second-order next to the 61.5%:
`down`'s K slice is 36 of 72 units and the 8-lane walk needs `ceil(36/8)=5`
trips instead of 9, giving 1.8x not 2x; `gate_up` drops from 72 to 36
workgroups, costing occupancy. N=4 is worse still -- 5/5/4/4 blocks means
`ceil(20/8)=3` trips, 3x not 4.5x.

### Two gaps that block a correct N>1 request

1. **Prefill is incorrect at N>1.** `gate_up_wmma`, `down_wmma` and `down_w64`
   are unsplit. Decode is valid because it uses `gate_up`/`down`, and on
   gfx1201/GFX12 the `@inkling_rdna3` `down_wave=64` template does not apply so
   `down_w64` is not exercised on this card -- which is why the decode numbers stand.
2. **No exchange point in `layer.loom`.** The `y += peer` accumulate does not
   exist, and `dispatch/model.loom:91-128` is still one `command.serial`.

### VRAM headroom at the experts-only stage

*(Corrected: the two declared roots are NOT a VRAM problem -- 1.15 GiB holds
roughly 66,900 packet rows across both, and the flag pool is a handful of
pages. The KV head split creates headroom rather than competing for it.)*

Card 0 sits at **32.9 of 34.2 GB** under `pool_backing=fixed`, leaving little
room for the two new storage roots plus a flag pool at larger
`packet_capacity`. Memory relief was never the goal of this work, but it
constrains the real serving configuration -- and because attention weights stay
replicated on every card, wider TP does not relieve it either.


---

**Revision note.** An earlier version of this document concluded multi-GPU was
unsupported and recommended expert parallelism. Both conclusions were wrong and
are corrected below: the HAL multi-device substrate is substantially built and
already used by Loom, and the owner's TP-within-every-expert design is the right
one. Sections marked *measured* are first-party results from this hardware.

---

## 1. The oracle (measured 2026-11-29, source build of main)

Required by `loom/AGENTS.md`: *"Missing oracle evidence keeps the work in
investigation and baseline reproduction."* This is that evidence.

| metric | main (source build) | 0.3.0 card | delta |
|---|---|---|---|
| single-stream decode | **107.5 tok/s** | 104.8 | +2.6% |
| 4-stream, one card | **235.1 tok/s** | 220.2 | +6.8% |
| decode @ 2k context | 98.6 tok/s | 96.0 | +2.7% |
| prefill 1k / 2k doc | 3100 / 3662 | 3313 / 3814 | −6.4% / −4.0% |
| **two-replica aggregate** | **475.8 tok/s** | — | **2.024× linear** |

Median of 3 fresh server sessions each, using the publisher's own unmodified
`perf.py` and `c4_steady.py`. Binary verified from `/proc/<pid>/cmdline` on
every run; the 0.3.0 wheel was never started.

**The data-parallel wall, measured.** A replica alone runs 107.35 / 107.75 —
within 0.3% of the single-card baseline. One stream on *each* card concurrently
still gives 106.5 / 106.8, only 0.8% off. Capacity adds perfectly; **per-stream
latency does not improve at all.** This is the number TP must beat, and no amount
of replication can.

### Caveats that travel with these numbers

1. These are **client-side** timings (`perf.py`'s own docstring). The card claims
   server-side `/metrics` timing via a `srv_measure.py` that does not exist in
   the loom-skills checkout. Ours and the published numbers may not be measured
   the same way. Unresolved.
2. The 475.8 is the **sum of two concurrently-measured steady windows**, not one
   merged window (`c4_steady.py` takes a single `--model`). Session sums agree
   within 1.4%, so overlap error is small, but the figure carries an asterisk.
3. **Prefill is the only metric below 0.3.0** while every decode metric is above
   it. Flagged, not explained — could be a main-vs-0.3.0 change or the 8-vCPU
   host. Needs a server-timed comparison before believing either story.
4. An idle parked bazel JVM (~1 GB RSS, 0% CPU) was resident. Load average was
   0.08 immediately before runs, so it almost certainly did not compete.

## 2. Hardware (measured)

| Fact | Value |
|---|---|
| GPUs | 2× Radeon AI PRO R9700, gfx1201 (RDNA4/GFX12), 64 CU |
| VRAM | 32,624 MiB total, **32,558 MiB usable**, idle 57 MiB |
| Device URIs | `rdna://0` = 08:00.0, `rdna://1` = 07:00.0 |
| Interconnect | PCIe 5.0 x16 **through a switch** (owner-confirmed) |
| KFD P2P | `p2p_links/0`: `type 2` (PCIe), `weight 40`, `max_bandwidth 64000` |
| XGMI | **absent** (no `type 11` link) |
| Host | 8 vCPU, 31 GiB RAM, Ubuntu 24.04, kernel 7.0.0-38 |

Peer traffic does not contend through the host root complex, and `64000` matches
PCIe 5.0 x16 — so the link is genuinely fast. **No first-party latency or
bandwidth measurement exists yet** (tracked as `ld9.14`); the figures circulating
from vLLM RFC #55916 (1.026 GB/s at 8 KiB, ~8 µs) are from someone else's
4-card box.

## 3. Memory: the real constraint, and why TP relieves it

*Measured, per card, two-replica run:*

| state | VRAM |
|---|---|
| idle | 57 MiB |
| after prepare | 30,728 MiB |
| **peak under 8-stream load** | **31,447 MiB = 30.71 GiB** |
| **headroom at peak** | **1,111 MiB ≈ 1.08 GiB (3.4%)** |

Peak sits ~720 MiB *above* the post-prepare figure, so a fit check taken right
after `registration: ready` reads ~0.7 GiB rosier than reality. Size TP exchange
buffers against the peak, not the load figure.

**TP reduces this, but only if weight RESIDENCY is sharded and not merely
compute.** Measured composition of the 30.71 GiB peak: weights 16.42 GiB
(`Inkling-2-Mini-UD-Q4_K_XL.gguf`, 17,629,760,736 B), KV cache 9.00 GiB
(294,912 positions × 32,768 B), workspace and activations ~5.29 GiB.

A compute-only split -- which is what the expert, attention and vocab slicing
deliver on their own -- changes loop bounds, not residency: every card still
materializes the whole weight matrix. Splitting KV by head is then the only
memory win, 9.00 -> 4.50 GiB at N=2, about **15%**.

Sharding weight residency is what delivers the rest. Experts are **89.7%** of
the weight bytes. This matters to get right and two earlier estimates in this
document were wrong: ~95% (from parameter counts at a uniform bit width) and
78.0% (from the dispatch views assuming all 24 layers are NVFP4). The model is
a **UD mix -- 20 layers NVFP4 and 4 layers Q8_0** -- and Q8_0 is the larger
encoding. Figures below are parsed from the GGUF tensor index:

| tensor | type | layers | bytes | GiB |
|---|---|---|---|---|
| `ffn_gate_up_exps` | NVFP4 | 20 | 7,644,119,040 | 7.119 |
| `ffn_gate_up_exps` | Q8_0 | 4 | 2,887,778,304 | 2.690 |
| `ffn_down_exps` | NVFP4 | 20 | 3,822,059,520 | 3.560 |
| `ffn_down_exps` | Q8_0 | 4 | 1,443,889,152 | 1.345 |
| **experts total** | | | **15,797,846,016** | **14.712** |

Total accounted 17,617,780,736 B = 16.408 GiB against the file's
17,629,760,736 B; the unaccounted 11.4 MiB is GGUF header, metadata and
alignment padding. 99.93% accounted.

**The three-way split, and the real floor:**

| class | bytes | GiB | share |
|---|---|---|---|
| splittable **without** repack | 11,013,193,728 | 10.257 | 62.5% |
| splittable, **vocab-gated** | 492,106,752 | 0.458 | 2.8% |
| splittable **with** repack | 5,446,434,816 | 5.072 | 30.9% |
| **irreducibly replicated** | 666,045,440 | **0.620** | 3.8% |

Without repack: `ffn_gate_up_exps` 9.809, `attn_gate` 0.168, `attn_q` 0.168,
`attn_k` 0.056, `attn_v` 0.056. With repack: `ffn_down_exps` 4.904,
`attn_output` 0.168. Vocab-gated: `output.weight` 0.458, taken only when
`inkling.sampling_decomposable = 1`.

**The irreducible floor is 0.620 GiB, not the 2.4-2.7 GiB estimated earlier** --
three quarters of it `token_embd.weight` (0.458) alone, then the router
`ffn_gate_inp` 0.026, `attn_rel` 0.021 (replicated by choice), the twelve
`loop_*_ctrl_*` tensors 0.092, and 0.020 for every norm, clip, conv and scale
combined.

**Per-card weight bytes:**

| | today | wave 1 | + repack |
|---|---|---|---|
| N=2 | 16.408 | 11.050 (frees 5.358) | **8.514** (frees 7.894) |
| N=4 | 16.408 | 8.371 (frees 8.036) | **4.567** (frees 11.841) |

With the KV head split's 4.50 GiB at N=2 on top, wave 1 alone frees ~9.86 GiB
of the 30.71 GiB peak and wave 1 plus repack frees ~12.39 GiB, taking the card
to **~18.3 GiB**.

**The repack is cheap, and an earlier claim here that it needed 7,077,888 input
ranges was wrong.** That count applies only to the path with NO preparer
command, where the captured ranges must themselves form the final tensor
contiguously. WITH a command, offsets address command input staging, so the
recipe is **one** contiguous range over the source tensor plus a gather kernel
that pulls this card's blocks into the smaller final tensor. It runs at
model-prepare time on the card as the single preparer command `@prepare_weight`
already allows, costs zero disk, needs ~690 MiB of transient staging sized by
the largest source tensor (Q8_0 `gate_up` at 721,944,576 B) and reused across
tensors per `weights.h:62-63`, and needs no per-N layout because the preparer
runs per card with that card's own config. Time is tens of milliseconds against
a ~10 s preparation -- an order-of-magnitude figure from bandwidth, not a
measurement.

Byte-identity is safe structurally: an NVFP4 block is a self-contained 36 bytes
carrying its own scale, the expert K slice is whole blocks of 18,
`attn_output`'s head-aligned slice is 4 whole Q8_0 blocks of 34 bytes per head,
so a gather of whole blocks preserves every byte and every block-to-scale
association and changes no summation order. And at N=1 `@prepare_weight`
returns 0, no command is declared, and the preserve-file-bytes path runs exactly
as today.

**One open question gates all of this.** `command.parameter` yields a view with
a STATIC extent (`view<191102976xi8>`, a literal), and `ops/command/ops.h:179`
describes substitutions as the pattern's decimal placeholders, not extents. No
`.loom` in the tree uses a dynamic extent there. Shrinking residency appears to
require the extent to be a planning-time function of the shard config, which is
plausible since stage config values are compile-time constants for a stage, but
"the view type system permits it" and "the parameter reflection path permits
it" are different claims. Being settled by the smallest possible compile test.

Halving residency where it is reachable:

| | weights | KV | total | frees |
|---|---|---|---|---|
| today | 16.42 | 9.00 | 30.71 | — |
| N=2 | ~8.6 | 4.50 | ~18.4 | **~12.3 GiB (40%)** |
| N=4 | ~4.7 | 2.25 | ~12.3 | **~18.4 GiB (60%)** |

The slicing arithmetic for this already exists and is proven byte-identical at
N=1; the missing piece is only that the parameter loader still materializes
every slice. Note the expert slice is **strided** -- blocks `[first,
first+count)` at byte `first*36` with the full row stride preserved -- so
whether the GGUF loading path can read a strided sub-range, or needs a repack,
is the open question and a materially different cost. Attention and vocab
slices are contiguous. Token embeddings, all norms and the router stay
replicated.

An earlier revision of this section claimed TP "puts ~8.2 GiB of weights on
each instead of 16.41" as though it followed from the FFN split. It does not:
that figure describes residency sharding, which no part of the compute split
implements.

## 4. Model shape

| Parameter | Value | Divides by 2 | by 4 |
|---|---|---|---|
| hidden | 2304 | — (all-reduce width) | — |
| layers | 24 | | |
| heads / kv_heads | 24 / 8 | 12 / 4 | 6 / 2 |
| MoE experts / active | 128 / 8 | 64 | 32 |
| **moe.ffn** | **1152** | **576** | **288** |
| KV bytes/position | 32,768 | | |
| weights (Q4_K_XL) | 17.6 GB | | |

Every dimension TP needs divides cleanly at both N=2 and N=4. `moe.gate_up_fused`
is true.

## 5. The TP design (owner-specified)

**Split every expert across all N cards** — each card holds 1/N of all 128
experts. Column-split `gate_up`, row-split `down`, then all-reduce the hidden
state (2304 wide), twice per layer.

This is strictly better than assigning whole experts to cards: that routes a
token's 8 active experts *stochastically*, so a 6/2 split leaves you bound by the
busy card and it varies per token. Splitting every expert is deterministic and
perfectly balanced, so the ~N× actually materialises. It also compounds with
batching — every card works every token instead of owning a replica, so aggregate
tok/s rises with concurrency rather than being capped per replica.

**Communication, computed:** `24 layers × 2 reduces × B × 2304 × 2 B`

| B | per reduce | per step | at 200 steps/s |
|---|---|---|---|
| 1 | 4.5 KiB | 216 KiB | 0.04 GB/s |
| 32 | 144 KiB | 6.75 MiB | 1.4 GB/s |
| 128 | 576 KiB | 27 MiB | 5.7 GB/s |

Bandwidth is not the constraint at any batch we would run. The cost is **48 sync
points per token** — and `ld9.14` has now measured what those actually cost on
this hardware. See §5a.

### 5a. Measured reduce cost (first-party, this machine)

The earlier 5–15 µs-per-round-trip estimate was **wrong by 10×**, but its
conclusion survives under a condition it never stated.

| implementation | measured cost/token | % of 9.3 ms |
|---|---|---|
| host-synced per reduce (48 waits) | 48 × ~110 µs = 5.2 ms | **56% — design-killing** |
| **48 chained, one host wait** | **287–578 µs (med ~360)** | **3.1–6.2%, typ 3.9%** |
| 24 chained @ 4.5 KiB | 186–267 µs | 2.0–2.9% |
| 24 fused @ 9 KiB | 181–284 µs | 1.9–3.1% |

A **standalone** round trip costs **~108–112 µs**. Chained device-side behind a
single host wait, the amortized cost falls to **~6 µs** each. **The gap between
those two implementations is 52 points of token budget** — larger than every
other decision in this project. This is the measurement that justifies decision
#6 (program-level transfer contract): it is what allows the whole chain to be
expressed device-side in one submission.

**The ~50 µs floor is not the PCIe link.** A byte-identical copy with *both
buffers on one GPU* costs the same ~55–61 µs at small sizes. Submission is ~3 µs;
all the rest is in the wait. It is **completion-wakeup cost, paid once per host
sync point** — not per byte, not per peer hop. Eight peer copies behind one wait
cost 61 µs total, the same as one; the marginal cost of an extra 4 KiB peer copy
is **~1 µs**.

Consequences, settled by measurement:

- **One-shot, decisively.** Two-shot doubles sync points to halve bytes — the
  wrong trade when bytes are nearly free. 32× the payload (4.5 → 144 KiB) raises
  amortized cost only 6.0 → 11.6 µs, while each extra sync point costs ~6 µs
  outright. The crossover is *above* our entire payload range.
- **Fusing 48 → 24 is second-order**: 3.9% → 2.8%, about one point of budget.
  Worth doing if cheap; not before the pipelining question, which is worth ~50×
  more.
- Link asymptote is **22.8–23.0 GiB/s, only ~39% of the advertised 64 GB/s**.
  Under sustained peer traffic the source GPU showed SDMA at **0%** and Graphics
  Pipe at 77%, suggesting a shader blit rather than the SDMA engines KFD
  recommends. Irrelevant at our sizes; headroom left on the table for bulk
  transfer.
- Everything in our range is **latency-bound**: at 4 KiB we get 0.34% of the
  asymptote; utilisation only reaches 11% at 144 KiB and 34% at 576 KiB.
- **±30–60% run-to-run variance on 8 vCPU.** One run at load 0.57 degraded the
  48-deep median from ~340 to 578 µs. The completion-wakeup path is
  scheduler-sensitive and will contend with the active-wait serving path.

### 5b. RESOLVED — and the first two readings were both wrong

The go/no-go measurement overturned §5a, then a second round overturned that.

**Round 1 — the back-edge, not the compute.** Adding the serial dependency the
decoder actually has (exchange *k+1* waits on *k*'s peer result) raised cost
**15× with no compute in the chain at all**: 8.7 µs → 134 µs. Copies with a
back-edge and zero dispatches cost 134 µs; with a real kernel, 134 µs. The
dispatch contributed nothing. The earlier ~6 µs was an artifact of chain
*shape* — those 48 "chained" round trips had no dependency between them and
simply pipelined.

**Root cause, in our own tree:**
`runtime/src/iree/hal/driver/amd/gpu/queue/semaphore.c:330-341` promotes a wait
to a native in-queue AQL barrier only `if (producer->signal->block->domain ==
domain)`, and that `domain` is `context` — **per-GPU**. Cross-device therefore
always takes `WAIT_HOST`, so the dependent submission waits for the *host* to
observe retirement. Same-device two-queue chain: 14 µs. Cross-device: 126 µs.

**Round 2 — it was never the flag's memory, it was the submission count.**
Replacing the cross-device semaphore with `iree_hal_queue_atomic_wait` on a
peer-written flag gave **22.7 µs**, confirming the diagnosis (ladder: 2
cross-device semaphore edges 123.6 µs, 1 edge 40.7 µs, 0 edges 22.7 µs; and
*locally* `atomic_wait` buys nothing — 49.4 vs 51.4 µs — so it wins only by
replacing a cross-device semaphore). Then collapsing each side's
wait/copy/store into **one reusable command buffer** gave **8.83 µs**.

Moving the flags into device-local VRAM — predicted to be worth ~12 µs — was
worth **1.43 µs**, and ~0.25 µs once submissions collapsed. **The dominant cost
was six serialized submissions per exchange.** Verified device-bound: at depth
48, host submission is 155 µs of the 424 µs total, so 269 µs of device work
remains after the host stops submitting.

| ordering mechanism | per exchange | per token (×48) | share of 9.3 ms |
|---|---|---|---|
| cross-device HAL semaphore | 123.6 µs | 5.93 ms | **63.8%** |
| atomic flag, 6 submissions | 22.25 µs | 1.07 ms | 11.5% |
| **atomic flag, 1 command buffer/side** | **8.83 µs** | **0.42 ms** | **4.6%** |

At 4.6%: `4.65 ms` halved compute `+ 0.42 ms` exchange `= 5.07 ms/token` →
**~197 tok/s, +83% over the 107.5 baseline.**

**Settled by measurement:** one-shot, not two-shot (the crossover is above our
entire payload range). Don't publish the flag with a transfer — `fill_linear` of
4 bytes measured 34.6 µs/exchange, ~22 µs *worse* than the atomic store. Flag
placement is a free choice at 4608 B (8.83 VRAM vs 9.08 host).

**Still a floor, not a shipping number.** The wait is a shader spin
(`zero_compute` queries `0x00` on this flag memory) so it occupies a CU, and
every figure was taken with no concurrent compute. In a real decoder that CU is
taken from the FFN.

### 5c. Two defects in the shipped primitive

Found by code reading after the fact; both are being fixed together.

1. **No in-queue serial chain.** `device.c:945-948` enqueues the producer's copy
   with an **empty wait list**, and submissions are not implicitly FIFO
   (`runtime/src/iree/hal/queue.h:1158`). So 48 back-to-back `submit()` calls are
   48 *unordered* ring steps that all copy into the same target region — the
   payload is racy and unverifiable. **Neither 22.7 nor 8.83 µs was ever this
   primitive's number.** Fix: the producer's copy waits on the *producing
   device's own* `waiter_semaphore` at the value its previous-tick acquire
   signalled — a same-device edge, so the zero-cross-device-semaphore invariant
   survives.
2. **`uint32_t` tick wrap destroys ordering.** The header claims monotonic ticks
   remove any ABA chance, but `tick` is 32-bit and never resets. On wrap it
   returns to 1 while slots hold ~4e9, so an `UNSIGNED_GREATER_EQUAL` wait passes
   **immediately and forever** — silent, total loss of ordering, reachable in
   ~10 days of continuous serving. The command-buffer rework removes it for free:
   recorded buffers carry immediate values, so **sense-reversing parity** on
   `k&1` replaces monotonic ticks.

## 6. State of the multi-GPU substrate

### Already built and working

- **`iree_hal_device_group_t`** (`runtime/src/iree/hal/device_group.h`) — "the
  runtime representation of a set of devices cooperating on a workload", owning
  its devices and an immutable topology matrix built at creation "from cached
  immutable device specs and optional driver-local refinement". Exposes
  group-level allocation: `create_slab_pool()` (`:144`),
  `create_virtual_buffer()` (`:153`), `memory_domain()` (`:206`).
- **Loom already builds N-device groups.**
  `loom/src/loom/runtime/device/device.c` `loom_runtime_device_group_initialize()`
  loops over `device_count`, creates each device by URI, adds every one to the
  builder and finalizes. Never hardcoded to one.
- **The AMD driver participates in topology** —
  `iree_hal_amd_gpu_device_topology_info` / `assign_topology_info`
  (`driver/amd/gpu/device.c:1603-1627`), wired into the vtable at `:1877-1880`;
  `amd/fabric` already consumes `topology_index`.
- **Topology vocabulary matches our hardware.** Link classes (`topology.h:219-239`)
  include `PCIE_SAME_ROOT` — our switched pair. Capabilities include
  `P2P_COPY` (1<<4), `PEER_COHERENT` (1<<2), `REMOTE_DMA` (1<<10), with
  `topology.h:630`: *"NATIVE requires PEER_ADDRESSABLE — not just P2P_COPY."*
- **A ring all-reduce is already authored in Loom IR.**
  `loom/src/loom/ops/channel/test/collective_control.loom-test` contains a reduce
  tree (`@reduce_branch`) and a ring all-reduce forwarding step (`@forward_ring`),
  built purely from existing `channel.*` ops. The algorithm needs no new op.

### Known gaps

- **No HAL collective command.** Zero hits for `collective|channel` in
  `command_buffer.h` / `queue.h`. `iree_hal_channel_t` is identity-only and no
  driver implements it (`driver/amd/gpu/device.c:1746` — "GPU collective channels
  are unavailable"; task `:727`; vulkan `:975`; webgpu `:489`).
- **Serving layer is single-device per deployment.** `model-documents.md`: *"A
  deployment executes on one selected device"*; `device` is a string, not an array.
  `loom-serve/options.c:99-102` rejects multiple `--device` URIs.
- **KV is one pooled arena.** `program/storage.loom`:
  `kv_token_bytes = 32768`, `pool_bytes = pool * kv_token_bytes`,
  `buffer.alloca<private>`.
- **The AMD driver hardcodes one physical device per logical device** —
  `driver/amd/gpu/device.c:348-381` (`physical_device_count = 1`,
  `physical_device_affinity = 1`), repeated at `gpu/queue/family_spec.c:153` and
  `fabric/memory_spec.c:143`. **Note this is a different mechanism from device
  groups** and may not need touching at all.

### Open questions under test

1. Does the AMD driver *refine* topology edges with `P2P_COPY`/`PEER_ADDRESSABLE`
   for our pair, or leave defaults?
2. Does `iree_hal_queue_copy` accept buffers owned by different devices of one
   group? (`queue.h` is silent.)
3. Can group slab-pool / virtual-buffer allocation span both cards?

These decide whether a new collective command is needed at all, or whether the
existing copy + semaphore path over a populated group edge suffices.

## 7. IR constraints (binding)

Governed by `loom/AGENTS.md` and `loom/py/loom/dialect/README.md`.

- **A device bitmask in IR is invalid.** *"An opaque integer or string does not
  create public semantics; `contract_feature_bits` is invalid because generated
  provider bit positions become the authored meaning and a table-layout change
  reinterprets the IR."* HAL affinity bits are *"local to the canonical device
  spec"* — exactly that anti-pattern.
- **A buffer attribute is the wrong carrier**, failing 3 of the 5 review
  conditions — fatally on cloning: `pipeline.compose` builds fresh child storage
  per occurrence and worker materialization clones a worker body per occurrence,
  so a cloned `shard = 0` is wrong in every clone but one. `loom/AGENTS.md`:
  *"Using SSA use lists or ordinary cloning to transport compiler bookkeeping is
  a representation failure."*
- **Strongest governing sentence**, `loom/src/loom/analysis/pipeline/resources.h`:
  *"source analysis never interprets target addresses or treats a target profile
  as a device identity."*
- **The right carrier is an SSA value** — the dormant `group` dialect's
  `group<[N]>` ("shaped participant domains", zero consumers today) or
  `pipeline.strand workers(...)` coordinates. Storage affinity is already a
  **pool value property** (`pool_type`: device and capacity are *"value properties
  rather than type parameters"*), and shard→device already lives in the
  invocation (`loomc_iree_hal_target_options_t.physical_device_affinity`; serve's
  `device_index` — *"Resolved group ordinal… Not authored"*;
  `loom_runtime_pool_binding_t.device_mask` — *"Device bits index the immutable
  application group, not native driver ordinals"*).
- **Do not reuse the word `partition`** — `model-documents.md:232-235` already
  defines partitioned variants, and explicitly *"Names carry no host or device
  assignment."*
- **The memory-space lever is closed** — `loom/src/loom/ir/types.h:359`
  `static_assert(LOOM_VALUE_FACT_MEMORY_SPACE_COUNT_ <= 8)`, all 8 slots taken.

### Governance bar for a shared op (lower than first thought)

`kernel.barrier.arrive`/`wait` ships as a **shared** op with a
`split_barrier.loom-test` fixture in all six arch targets: amdgpu implements it
natively (`s_barrier_signal_all` on gfx12, `lower/sync.c:275-334`, dispatch row
`lower/registry_tables.inl:818`), and the other five carry a byte-identical
structured refusal asserting `TARGET/032`. So *"consumed by every applicable
target"* is discharged by **one real implementor + loud structured refusals + a
fixture per target** — not a working lowering everywhere.

The reason not to add a cross-device exchange op *yet* therefore narrows to: for
`kernel.barrier`, amdgpu had a real instruction to lower onto. For a cross-device
exchange there is no instruction, no HAL command and no driver channel, so the
implementor count would be **zero on every target** — the dormant-contract failure
`loom/AGENTS.md` forbids. Building the HAL path removes exactly this objection.

### Targets (authoritative)

Hand-written source: `loom/py/loom/build_tools/target_presets.py`
(`ARCH_DEFINES` → `ARCHITECTURES`); `loom/config/capabilities.bzl` is **generated,
do not hand-edit**.

`aie2p, amdgpu, spirv, vm, wasm, x86` (default excludes `wasm`). `cmd` is not a
target in the same sense — absent from `LOOM_ARCHITECTURES`, no `contracts/` dir,
never answers a ContractFamily. **`vulkan` and `task` are HAL drivers, not Loom
targets.**

Traps: `cmd` **silently drops** a regionless op carrying `LOOM_TRAIT_PURE`
(`lower/schedule.c`), so any shared op must not be `PURE`. Only amdgpu and spirv
declare a `low_legality_provider_list` (spirv's narrow, `LOOM_DIALECT_FUNC` only).
It is a **generator error** to combine `contracts` with
`SOURCE_STRUCTURE`/`MODULE_METADATA`/`COMPILE_TIME_QUERY` phase
(`loom/py/loom/target/low_legality.py`). Honest-degenerate precedent for a
single-device target: `arch/wasm/records/target_records.c:24-33` sets fields to
`UINT32_MAX` (explicitly unavailable) rather than silently zero.

## 8. The reduce: QuickReduce rejected, uncompressed one-shot indicated

**QuickReduce is a no-go**, on three independent grounds:

1. **Unrunnable.** vLLM hard-gates it to `["gfx94","gfx95"]`
   (`quick_all_reduce.py:331-338`) — gfx1201 is disabled before anything runs.
   gfx12 *renamed* the packed min/max f16 mnemonics, so the reference inline asm
   will not assemble. FP4 is gfx950-only.
2. **Wrong optimization.** AMD's own published crossover: uncompressed
   *"dominates for volumes below about 512 KB"*, QuickReduce overtakes *"at
   roughly 1 MB"*. Our payload spans 4.5 KiB (B=1) to 576 KiB (B=128) — the
   **entire range sits below their own crossover**; B≈228 would be needed.
   Two-shot also *adds* a round trip, and our cost is round trips.
3. **Accuracy.** Accumulation is **FP16, not FP32**; block-scaled quantization
   over 32-element blocks with one fp16 scale; the only published evidence is
   GSM8K recovery — no per-reduce error bound exists anywhere. Error compounds
   48× per token through the residual stream, and AMD states the noise *"can
   easily flip the model's answers."* Our `compare` gate requires greedy output
   matching llama.cpp token by token.

**Reuse instead** — three existing vLLM efforts target gfx1201, all uncompressed:
- **PR #61848** (gfx1200/1201, TP2/4/8, uncompressed one-shot) carries two
  hard-won correctness details we would otherwise rediscover: **4 KiB rounding of
  uncached ROCm IPC buffers**, and an **optional release/acquire start barrier
  because the relaxed barrier caused stale reads over non-coherent PCIe**.
  Measured TP2 decode ~4–6% better; a 2× R9700 user reported ~6%.
- **PR #57767** (native HIP RDNA3/4, shapes `[batch ≤128, hidden ≤8192]` — covers
  our 2304 hidden and whole batch range) RDNA4 TP2 geomean 1.53× over RCCL.
  Useful negative: at `[128, 8192]` it is *slower* (0.685×), confirming one-shot
  wins only while latency-bound. Validated 320 configs against an FP32 reference.
- **RFC #55916 / PR #55917** — FlyDSL RDNA4, measured small-message data.

**Indicated direction:** uncompressed **one-shot** (not two-shot) at TP2, with
**FP32 accumulation** so the reduce can pass the token-equality gate. Then pursue
latency, ranked: fuse the 2 reduces per layer (48 → 24 sync points), fuse
reduce + RMSNorm, graph capture, overlap the reduce behind the next expert GEMM.
Per owner decision, the algorithm is **not committed until `ld9.14` measures this
link**.

Also worth knowing: RCCL on gfx1201 is reportedly unstable (ROCm 7.2.x lacks a
gfx1201 tuning-index mapping, causing AllReduce deadlock; 7.1.1 reported working).
Unverified, but it affects any fallback plan.

## 9. Decisions made

| # | Decision | Rationale |
|---|---|---|
| 1 | Baseline on **source build of main**, not the 0.3.0 wheel | All TP work lands on main; a 0.3.0 baseline would conflate version differences with TP gains |
| 2 | **One logical device spanning N GPUs** (`ld9.3`) | Owner's choice; populates fields the HAL already defines. **Now questionable** — device groups may already provide this without driver surgery |
| 3 | **Add affinity + exchange to the IR** (`ld9.4`) | Owner's choice, accepting the uplift obligation. Carrier must be an SSA value, not a buffer attribute (§7) |
| 4 | **HAL cross-device path first**, before IR work | The genuine prerequisite; nothing to lower onto otherwise |
| 5 | **Measure our own link before choosing the reduce algorithm** | All circulating figures are from someone else's hardware |
| 6 | **Program-level transfer contract**, not host-driven submissions | Vindicated by §5a: host sync per reduce costs 56% of budget, device-side chaining costs 3.9%. Accepts the AGENTS.md narrow schedule-contract exception and the cross-target obligation |
| 7 | **KV split shards global planes only**, local ring stays full-width | 8 rendezvous/token instead of 48; local visits run redundantly and stay bit-identical for free, since `attn_prep` already produces full-width `k_act`/`v_act` on every card. Costs 2.349 GiB of wasted ring per card at N=2 |
| 8 | **Drop the `physical_device_count` driver patch** | No mechanism aggregates capacity (measured: 2-card scope → 31.86 GiB on one card), and cross-device copy works without it |
| 9 | **Defer new IR constructs; build on what exists first** | `queue_copy` + semaphores verified working, and a ring all-reduce is already authored in existing `channel.*` ops |

## 10. Plan

Beads epic `hrx-system-ld9`.

- ✅ `ld9.1` Build from source on the box — **done**, 87s. Needed clang+lld
  installed (BUILDING.md: setup *"does not install a native compiler"*).
  `--parameter_mode=preload` from the package README is **not a valid value**.
- ✅ `ld9.2` Stage 0 oracle — **done**, §1.
- ✅ `ld9.3` / `ld9.4` Core API decisions — **decided**, §9.
- ✅ `ld9.12` QuickReduce evaluation — **closed no-go**, §8.
- 🔄 `ld9.13` HAL cross-device execution path — **in progress**, three questions
  under test (§6).
- `ld9.14` First-party P2P latency/bandwidth curve, 4.5 KiB–576 KiB.
- `ld9.11` Cross-target consumer proof (blocked on `ld9.13`).
- `ld9.5` D2D transfer path; custom kernel authorised by owner if it beats the
  existing fabric path.
- `ld9.6` KV split by head (8 kv_heads → 4+4 or 4×2). Lowest risk, independent of
  weight sharding. Buys context, not speed.
- `ld9.7` **TP within every expert** — the main single-stream win (§5).
- `ld9.8` TP on attention + dense path. After `ld9.7`; attention weights are small
  at hidden 2304.
- `ld9.9` Serving layer: deployment names a device group.
- `ld9.10` Parameterize shard count for N=2 and N=4 — never hardcode 2. Check the
  4-GPU host for XGMI (`p2p_links/*/properties` `type 11`); if present, the TP
  stage becomes considerably more attractive there and the staging order deserves
  revisiting.

## 11. Working notes

- Box: `root@192.102.139.29`. Source `/root/src/hrx-system`. Model
  `/root/loom-r9700`. Two-replica config `/root/twogpu/`. Harness
  `/root/loom-skills/skills/loom-benchmark/scripts/`. Raw results `/root/bench/`.
- Build: `export PATH=/root/src/hrx-system/.venv/bin:$PATH` then
  `iree-bazel-build //loom/src/loom/tools/loom-serve`. Configured
  `--//runtime/config/hal:drivers=amd-gpu,task`.
- `amdgpu_top` is at `/usr/bin/amdgpu_top`, not `~/.local/bin`.
- `pkill -f "tools/loom-serve"` over SSH kills your own shell (the pattern matches
  the command line) — put it in a script file.
- 8 vCPU with `completion_spin_ns` active wait: measurement needs a quiet box. Do
  not benchmark during a build.
