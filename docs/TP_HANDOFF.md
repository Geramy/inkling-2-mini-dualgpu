# Inkling-2-Mini tensor parallelism: model-package handoff

Scope of this document: the MODEL PACKAGE side of running Inkling-2-Mini across
two AMD R9700 cards. The service side (loom-serve, `loom/src/loom/serve/**`) is
owned separately and is deliberately not described here beyond the points where
the two meet.

Working tree: `/root/tp/pkg-tp/` (the package), built from `/root/tp/program.orig`
(pristine) by `/root/tp/rebuild.sh`. Every change is a patch script, idempotent
against `program.orig`; `bash /root/tp/rebuild.sh` reproduces the tree from
scratch. Nothing is edited in place by hand, with one exception recorded below.

Current count: 19 modified files under `program/`, 2 new provider files, and the
weight-residency policy `pkg-tp/weights.loom`.

--------------------------------------------------------------------------------
## 1. STATUS: GATED AT ONE SHARD, N=2 REGISTERS

`pkg-tp` registers and reaches `ready` on the current binary, and **gate 11
passed: core and long digests both token-identical** with the KV pool split and
the conv narrowing in place (section 4).

### A misdiagnosis worth recording, because it will recur

For several hours this package appeared to be rejected by the service with

    stage does not match the token runner bindings

That diagnosis was WRONG, and the reasoning that produced it is the instructive
part. The string has **zero emitters anywhere in the source tree** - grep it and
nothing comes back - yet a running server returned it verbatim on every attempt.

The server had been started before the binary was rebuilt, so it was executing a
**stale in-memory image**. Replacing a binary on disk does not change the code a
running process runs.

The specific error: the binary FILE's mtime was compared against the package's
mtime and the difference read as "the rebuild broke the package", while the test
was being run against a long-lived PROCESS whose image predated both. **A file
mtime says nothing about the code a running process executes.** A control that
rebuilt the package without the newest patches correctly established "not this
patch" - and that correctly-isolated failure was then attributed to the wrong
cause.

**If a service-side error message cannot be found in the source, restart the
server before believing it.**

### Known-good invocation

A fresh server from the current binary, lean config: ready, 144 kernels.
Full-capacity config: see section 5 for the shards=1 versus shards=2 result.

--------------------------------------------------------------------------------
## 2. HOW TO BUILD AND RUN

    bash /root/tp/rebuild.sh        # regenerate pkg-tp from program.orig

    curl -s -X POST http://127.0.0.1:8081/v1/models/register \
      -H "Content-Type: application/json" --data-binary @/root/tp/deploy-tp-n1.json

    curl -s -X POST http://127.0.0.1:8081/v1/models/unregister \
      -H "Content-Type: application/json" -d '{"model":"tp","mode":"abort"}'

The unregister response carries the registration outcome, including the compile
counts and any error. A model that fails preparation vanishes from `/v1/models`
and `GET /v1/models/tp` returns not-found, while `register` still reports the
name as taken — so a failure looks like a missing model. **Always read the
outcome from the unregister response, not from the model list.** That one fact
cost real time.

Shard count and index arrive as deployment options, not card config:

    "definition": {"kind": "text",
                   "options": {"inkling.shards": 1, "inkling.shard": 0}}

Descriptors in `/root/tp/`: `deploy-tp-n1.json`, `deploy-tp-n2.json`,
`deploy-tp-n2s1.json`, `deploy-tp-n4.json`, plus lean variants used for timing.

Environment constraints that apply to anyone working on this box: a second agent
builds here, so bazel serializes on the output-base lock — wait, never
`bazel shutdown`. `kill` and `pkill` are unavailable. The hrx-system tree
carries a large amount of uncommitted work, so no `git stash`, `git reset`, or
`git checkout -- .`. Build via `python3 dev.py bazel ...` (dev.py is not
executable).

--------------------------------------------------------------------------------
## 3. THE REBUILD CHAIN, IN APPLICATION ORDER

Order matters: later patches anchor on text earlier ones produced.

### 3.1 `prepare_patch.py` to `prepare.loom`

Parses `inkling.shards` and `inkling.shard` from the deployment options, derives
every per-card range, declares the three peer storage roots, and validates N.

Three independent constraints on N, each with its own diagnostic rather than one
combined message, because a combined one tells you nothing about which geometry
you broke:

* N must divide the 8 attention KV heads so every card owns whole heads.
* N must divide the 24 query heads.
* `3072 / N` must stay a multiple of 256 for the attention output projection.

Their intersection is {1, 2, 4}.

Three roots are declared via `func.call @storage(...)`: published, adopted,
flags. **They are declared at every shard count, with stub extents at one
shard**, for two reasons that were both learned the hard way:
`preparation.c:766` rejects a zero-byte root; and the control program fetches
storage ordinals before it knows whether the deployment is sharded, so an absent
root yields 503 `storage ordinal exceeds declared capacity`. Linking the
capability makes the import valid — it does not make the call succeed.

### 3.2 inline patch (rebuild.sh line 8)

Small follow-on edit to prepare.loom.

### 3.3 `chat_patch.py` to `control/chat.loom`

`definition.options` is also the input to `@text_request_defaults_v1`, which
validates sampling options and rejected the new members with "sampling options
must be temperature >= 0...". The patch passes over the reserved members.
**This has had to be extended every time an option was added** — it broke again
when `inkling.sampling_decomposable` appeared. If you add an option, extend this.

### 3.4 `split_patch.py`

Expert FFN split: column-split `gate_up`, row-split `down`.

The asymmetry that governs the whole design: **a column split is contiguous in a
row-major tensor and a row split never is.** That is why `ffn_down_exps` needs
7,077,888 ranges where `gate_up` needs 6,144.

**The reduce-side-only rule.** Only the reduce-side kernel must be split for
correctness. An unsplit `gate_up` leaves `act` fully populated and `down` still
sums a disjoint subset, so the result is right; an unsplit `down` doubles the FFN
contribution. Splitting `gate_up` is therefore optimisation, not correctness.

### 3.5 `head_split_patch.py`, 3.6 `ordinal2_patch.py`, 3.7 `heads_patch.py`

Attention head partitioning, the second storage ordinal, and the per-card head
ranges with their diagnostics.

### 3.8 `qkv_patch.py` to `kernel/dense/gemv.loom`

Fused QKV head split. Q, K, V, rel and gate share buffers, so the destination
strides stay the FULL group widths while each card writes only its own lanes.
Passing the per-card row count there instead would be silent corruption, not a
fault, because q, rel and gate are adjacent — gate would land on rel.

**A single-shard run structurally cannot catch a wrong `d_stride` here.** This
was one of three defects invisible to the project's own gates (section 7).

### 3.9 `wmma_patch.py` to `kernel/experts/down_wmma.loom`

K-block slice in both loops. The wmma path is reachable only above 48 prompt
tokens, which is why the oracle grew a long-prompt set (section 4).

### 3.10 `attn_patch.py`

`attn_tile`, `attn_merge`, `attn_kv_append`, `hooks_attn`.

### 3.11 `oproj_patch.py` to `dispatch/hooks_dense.loom`

Attention output projection column slice. Its reduce is correct and token-equal
in practice; it is **not bit-exact**, because floating-point addition is not
associative and a partial-sum reordering changes the last bits. Bit-level claims
in this project are reserved for the NVFP4 block gather and for N=1 inertness.

### 3.12 `install_slice.py`

Installs the two new providers.

**`kernel/peer_sync.loom`** — the peer handshake. Two words per slot (word 0
PUBLISHED, word 1 CONSUMED), four protocol steps as six launches, wrap-safe
signed-difference comparison, and it loops over every peer slot rather than only
the ring successor. System-scope acquire/release atomics.

**The two-word scheme is deliberate.** A one-word flag has a write-after-read
race across consecutive reduces: the producer can overwrite a slot before every
consumer has read it. Found by reasoning about the mirror ordering before it ever
ran. A one-word protocol passes an N=1 gate perfectly, because with one card
there is no second reader.

**Six launches, not five, is a launch-boundary decision**, not an oversight:
`raise_published` and `wait_published` could share a kernel, but merging them
before the two-card arm exists would destroy per-step attribution. Hold the
merge until after that milestone.

**`kernel/weight_slice.loom`** — the residency gather. Its header records why the
preparer command must live in a provider file: `weights.c:525` compiles the
declared stage root against the device JIT, not against the policy program.
**That trap is worth reading before touching the weight policy.**

### 3.13 `wire_patch.py`

`lib/vendor/epoch.loom`, `dispatch/model.loom`, `dispatch/layer.loom`.

`epoch.loom` is widened to `execute_9` with **uniform `hal.buffer`** throughout
and `@buffer(%ordinal: i32) -> (hal.buffer)`. Four type-system facts were
established the hard way and are recorded so nobody repeats them:

1. `ref<hal.buffer>` is invalid — it needs a declared symbol.
2. `ref.borrow` yields `ptr<@HalBuffer>`, which is NOT interchangeable with
   `hal.buffer` at a call site.
3. A **mixed** signature is rejected outright with "incompatible callable type".
   The check is on the whole callable type, not argument by argument — so
   widening one parameter means widening all of them.
4. A `type.decl` must precede its first use.

Resolution: uniform `hal.buffer`, a storage import returning `hal.buffer`, and no
borrow/release at all.

**Binding count is a property of the STAGE, not of a call site.** Widening
`@text_step_v1` was not enough; the `@epoch_once` target path had to widen too,
at both call sites (epoch.loom lines 411 and 488). A related correction: the
service does not drive the stage directly — epoch.loom line 411 calls through.

### 3.14 `unfuse_patch.py` to `hooks_experts.loom`, `hooks_mix.loom`

Un-fuses the `cap == 1` combine, gated so the fused path survives unsharded:
`%fuse = andi(single_row, unsharded)` and
`%w64_allowed = scalar.andi %down_w64, %unsharded`.

`hooks_experts.loom` is GENERATED and its generator is not on this box, so it is
edited directly. **It carries a header recording that it diverges from its
generator and why.** That is the one hand-edited exception to the patch-script
rule.

Both routes deliberately retain their `command.parameter` references. Dropping
one caused "stage parameter counts differ" earlier, because dropping post_ffn
drops `ffn_post_conv.weight` for multi-row shapes only.

### 3.15 `reduce_patch.py` to `dispatch/layer.loom`

Two reduce points, both guarded on `config.get @inkling.shards`, so at one shard
the new code is ABSENT rather than merely inert.

### 3.16 `kv_patch.py` — UNPROVEN, compiles, never gated

KV cache pool split by attention head: a token costs 8 global visits x 8 KV heads
x 128 dims x 2 (K and V) x 2 bytes = 32768, becoming 32768/N.
Files: `lib/vendor/storage.loom`, `storage.loom`, `prepare.loom`,
`kernel/attn/attn_tile.loom`, `kernel/attn/attn_kv_append.loom`.

**The channel.** `@inkling.storage` is called from `@text_prepare_v1`, which
knows the shard count, and from `@text_resize_state_v1`, which receives only a
state buffer and a row count because that signature is the service ABI. The
shard count therefore travels in the control state's recipe.
`@inkling.control_create` writes a `view<8xi64>` recipe into the first 64 bytes
of a 624-byte trailer it zero-fills; the remaining 560 bytes are allocated and
never touched. Four checks were made before using them: `control_resize` reads
the recipe at `state_bytes - 624`; `tagged_feedback_bytes` reads only
`recipe[0]`; the resize `buffer.copy` covers only the region BEFORE the recipe;
and the fill zeroes the whole allocation. The recipe is now `view<9xi64>` with
the shard count at index 8, and `control_resize` returns it as a ninth result.

`shards == 1` is pinned to the original constants explicitly via `scf.select`,
not reached through the division. The values coincide; the pin exists because the
service sizes automatic cache endpoint counts from the pool budget, so a card
with a smaller per-position cost is provisioned MORE endpoints. That is correct
behaviour, but it must not be able to perturb the single-card path.

Only two kernels index the cache by head stride, not four: `attn_tile` reads and
`attn_kv_append` writes. `attn_conv_commit` indexes the conv state by channel,
not by a head-strided page.

### 3.17 `conv_narrow_patch.py` — UNPROVEN, compiles, never gated

Narrows `attn_conv_commit` to this card's heads. See section 6 for the full
conv-partition result; the short version is that the QKV split leaves the raw
K/V buffers valid only for owned heads, so above one shard this kernel was
writing STALE bytes into the conv lanes of heads it does not own.

Those lanes are harmless where they land — the partition is disjoint and nothing
outside attention reads them — but the narrowing was done anyway because it is
unconditionally safe, whereas full coverage is safe only so long as that
partition holds. **Writing stale state that happens to be read by nobody is a
hazard maintained by an invariant three kernels away.** One comparison per
channel removes it.

### 3.18 `pkg-tp/weights.loom` — the weight-residency policy

Two-argument Shape A form, `@prepare_weight(key, options) -> i64`. It returns 0
for every key when options are empty, so N=1 residency is unchanged **by
construction** rather than by measurement. It asserts `attn_output` is the
expected 7,520,256 bytes rather than assuming it.

Contract notes that cost time: the many-ranges requirement applies only in the
absence of a preparer command (branch 3); and the preparer command cannot live
in the policy program (branch 4) — see the header of `kernel/weight_slice.loom`.

--------------------------------------------------------------------------------
## 4. THE GATE: WHAT IT IS AND WHAT IT PROVES

`/root/tp/oracle.py`. There is no tokenizer on this box, so the oracle uses the
fact that **one stream chunk is one token**: the list of chunk strings is an
exact token fingerprint.

    python3 -I oracle.py record  OUT.json --url http://127.0.0.1:8081 --model tp
    python3 -I oracle.py compare REF.json OUT.json

Two digests, deliberately kept separate:

* **core** — `bench_common.PROMPTS[:12]`, measured 23 to 29 prompt tokens each.
  **This definition has not changed since the first recording**, so every gate
  ever taken remains comparable. Do not change it.
* **long** — three prompts straddling the 48-row wmma boundary, at measured 38,
  51 and 329 prompt tokens: one below the boundary and two above. Added because
  the wmma path is unreachable below 48 prompt tokens, so the core set could not
  see it at all.

### Measured gate history

All fourteen records below carry core digest

    8ba2a2ff3ba851ce41adb80a7544d1a458be97986fd75b4f28008ce2c3123026

and the two that carry a long digest agree on

    8815000a7cd5c1daeb820cb8e66a208d30611fccd29e3b8974c0c9694c679473

| record | what it establishes |
|---|---|
| `baseline_1card.json` | the oracle: single card, unmodified package |
| `baseline_1card_rep2.json` | **control** — baseline repeated, proves the oracle is deterministic |
| `card1_unmodified.json` | **control** — unmodified package on the other card, proves the card is not the variable |
| `lean_control.json` | lean config control; first long digest |
| `n1_split.json` | expert FFN split, N=1 inert |
| `n1_heads.json` | head ranges |
| `n1_qkv.json` | fused QKV head split |
| `n1_attn.json` | attention kernels |
| `n1_oproj.json` | output projection column slice |
| `n1_vocab.json` | vocab path |
| `n1_stubs.json` | stub storage roots |
| `n1_explicit.json` | explicit shards-equals-1 options |
| `n1_emptyopts.json` | empty options object |
| `n1_gate10.json` | tenth gate, both digests |
| `n1_kvconv.json` | **gate 11** - KV pool split and conv narrowing together, both digests |

Two controls, eleven gates. The controls matter as much as the gates: without them
an unchanged digest could mean "the change is inert" or "the harness is not
measuring anything".

--------------------------------------------------------------------------------
## 5. MEASURED NUMBERS, AND WHICH ARE NOT MEASUREMENTS

### Measured

**Launch-overhead arms.** Same server, same lean config, differing only in
reduce structure:

    arm A, reduce points absent          6.430 ms/token   155.51 tok/s
    arm B, full structure, waits no-op   7.162 ms/token   139.63 tok/s
    B - A = 0.732 ms/token = 11.4% of the arm A token
      per reduce (96):   7.63 us
      per launch (576):  1.27 us   (derived average; copy and accumulate inside)

**Framing for arm B, which matters.** 0.732 ms looks bad against the copy
exchange's measured 0.939 ms. The comparison is NOT symmetric: the copy
exchange's 0.939 ms does not include the ordering it needs to be correct at all.
The honest statement is "0.732 ms plus waits against 0.939 ms plus an ordering
mechanism that does not exist".

**Gate 11, the KV split and conv narrowing at one shard.** Both digests
token-identical against `lean_control.json`, 12 core prompts and all 3 long
prompts. Registration reached ready, 144 kernels, 6.80 s. Decode at lean
config: 108.19 / 108.45 / 108.33 tok/s, median **108.33**.

**The pool reduction, demonstrated functionally.** Same full-capacity
descriptor, same card, same congestion (card 1 was carrying four servers):

    shards=1  ->  RESOURCE_EXHAUSTED   (after compiling 514 kernels in 10.24 s)
    shards=2  ->  ready                (120 kernels, 3.70 s)

The only geometric difference is the halved per-token KV cost, so the reduction
is the difference between a configuration that does not fit and one that does.
**There is still no byte figure** - see the projections below.

**Weight residency: 97.7% of predicted.**

**Expert share of the model: 89.7%.** An earlier figure of 78% was wrong — it
assumed all 24 layers are NVFP4; four are Q8_0.

**Compile counts.** With the KV split: 78 commands, 150 kernels, 6.87 s. With the
conv narrowing: 72 kernels recompiled, 2.74 s. These prove the IR is valid and
the device JIT accepted every kernel. **They prove nothing about output.**

### Projections, NOT measurements

* **KV pool saving at N=2: 4.50 GiB** of the 9.00 GiB pool (294912 positions x
  32768 bytes). Predicted from the geometry, and corroborated functionally by
  the shards=1 versus shards=2 fit result above - but **still not measured in
  bytes.** There is no instrument for it on this box: pool_backing fixed keeps
  the pool out of the card's mem_info_vram_used counter, which read
  869,240,832 bytes identically with the model registered and with nothing
  registered; the model status exposes no capacity field; and the server log
  reports no allocation sizes. A byte figure needs either a service-side size
  report or a bisection of the pool budget to find the exact fit threshold.
  **Do not infer it from the package's own arithmetic and call it measured.**
* **Local-attention ring saving: 80 MiB a row** of 167,772,160 bytes. Predicted.
* **Attention conv-state saving: about 0.56 MiB a row** at N=2. Predicted, and
  judged not worth taking (section 6).

### Estimates that were wrong, recorded as a caution

Two overhead estimates were wrong in opposite directions: 20 to 50 us against a
real figure near 4 us, and 0.14 ms against a real 0.732 ms. The structural
arguments in this document are sound — they produced the launch boundary, the
ordering asymmetry, the reduce-side-only rule and the four type facts. **Do not
attach figures to them.** Measure instead.

--------------------------------------------------------------------------------
## 6. THE CONV PARTITION (a resolved question, worth keeping)

The per-visit conv block is 79872 bytes at `visit * 79872 + 167772160` within a
row slot. `attn_prep` views the whole of it as `view<19968xf32>`. Attention, the
mixer, the conv residual and the experts all index the same base — it is a
**shared recurrent arena**, not attention's.

Each 6656-lane tap row partitions exactly and disjointly:

| region | site | lanes | width | structure |
|---|---|---|---|---|
| attention K conv | 0 | 0 to 1023 | 1024 | 8 kv_heads x 128 |
| attention V conv | 1024 | 1024 to 2047 | 1024 | 8 kv_heads x 128 |
| post-attention conv | 2048 | 2048 to 4351 | 2304 | embd |
| post-FFN conv | 4352 | 4352 to 6655 | 2304 | embd |

    2048 + 2304 + 2304 = 6656     = row_len
    3 tap rows x 6656  = 19968    = the view extent
    19968 x 4 bytes    = 79872    = conv_visit_bytes
    48 visits x 79872  = 3833856  = conv_bytes

Confirmed independently from both ends:

* **Read side** — the kernel.def of `conv_res.loom` declares its second launch
  argument `%site_in` and bounds it `range(%site_in, 0, 6656)`: it is a site
  offset, not a width. `@inkling_conv_tap` computes
  `tap * row_len + site + c`. The dispatch passes sites 2048 and 4352.
* **Write side** — `attn_conv_commit` line 36 computes
  `%dst0 = index.madd %j, %c6656, %channel` with `%channel` in 0 to 2047.

Reads at 2048 and 4352, writes strictly below 2048. **Disjoint by construction,
so no mixer state is or ever was corrupted**, and the N-above-1 timing arms in
section 5 are not invalidated.

**Leave the conv state unsplit.** The reason is that it is a shared arena, and
secondarily that 0.56 MiB a row does not justify moving the dispatch literals
2048 and 4352.

**A reusable diagnostic learned here.** The claim "79872 does not factor by 8, so
the layout is not per-head" was WRONG, and it was the lead reason for a correct
decision. The error was **factoring a sum of unlike terms**: attention's two
banks factor by 8 KV heads exactly, while the two 2304-wide embd planes have no
head structure at all. When a size refuses to factor, check whether it is one
structure or several sharing a row.

--------------------------------------------------------------------------------
## 7. THE MOST IMPORTANT LESSON

**A byte-identity or token-equality gate bounds only the workload the harness
produces.** Three real defects in this work were invisible to the project's own
gates:

1. `d_stride` in the QKV split — wrong only above one shard.
2. The peer flag protocol's missing step — wrong only across consecutive
   reduces, so only with more than one card.
3. The wmma path — unreachable below 48 prompt tokens, so the core prompt set
   could never touch it. This is why the long digest exists.

Ten passing gates and two controls did not and could not catch any of them. Each
was found by structural reasoning, not by testing. **Treat "all gates pass" as
"the workload I ran is unchanged", never as "the change is correct".**

A related trap in the same family: the conv write discussed in section 6 is
neither load-bearing nor waste. It is **stale** — a third category. Calling it
waste invites reclaiming it; calling it load-bearing invites preserving the
hazard deliberately. Both framings were written down in this project before the
right one was found.

--------------------------------------------------------------------------------
## 7b. THE DESCRIPTOR PATH: TWO DISJOINT HALVES, AND THE ONE THAT UNIFIES THEM

**This is the single most important operational fact in the project and it was
discovered late.** There are two ways to express a sharded deployment, they
exercise disjoint halves of the system, and only one of them is correct.

**The bypass path (WRONG for anything sharded).** Hand-authoring
`inkling.shards` and `inkling.shard` inside `definition.options`. The service's
configuration layer then sees `shard_count = 0`, so there is **no ring, no
qualification, no placement guard, no prime-to-zero and no readiness gate.** The
service treats it as a whole-model deployment and passes the identity straight
through to the package.

The package registers and runs on this path, which is why it was used for
eleven gates and for the arm A and arm B timings — and those remain valid,
because at one shard the reduce is absent and the arms were deliberately
structural. But **the reduce cannot work here.** The handshake polls ordering
words in ordinal 2, and on this path nothing ever reserves or zeroes them, so
the dispatch spins on whatever those pages happened to contain. **There are no
ordering words at all, not merely unprimed ones** — which is exactly why a wrong
initial value presents as a hang rather than an error.

**The unified path (CORRECT).** Top-level `shards` and `shard`, siblings of
`name`, `definition`, `model`, `device` and `pool`. The service synthesizes the
`inkling.*` members into the options object itself, so `prepare.loom` sees the
same object it already parses, while the service also builds the ring, qualifies
placement, reserves the regions and primes the words. One descriptor drives both
halves.

**THE TRAP: adding the top-level fields is not enough — the `definition.options`
block must be DELETED at the same time.** A deployment that both sets
`shards >= 2` and authors the reserved members is rejected at parse:

    configuration.c:164: INVALID_ARGUMENT; model options cannot author the
      service-owned shard key 'inkling.shards'

So the obvious incremental edit fails before anything loads. The conversion is:

    definition.options "inkling.shards": 2             ->  top-level "shards": 2
    definition.options "inkling.shard": i              ->  top-level "shard": i
    definition.options "inkling.sampling_decomposable" ->  top-level "sampling_decomposable": 1
    ...and the entire options block removed

Working pairs: `/root/tp/deploy-ring-s0-service.json` and
`deploy-ring-s1-service.json` (pkg-tp, context_capacity 32768), or
`/root/tp-shard0.json` and `/root/tp-shard1.json` (pkg-stable, lean), both with
`/root/tp-devices.json`.

### The placement guard: shards must be on distinct devices

A two-shard deployment with both shards on one device is refused:

    shards 0 and 1 are both required onto allocation domain 3, so one would
    read the other locally instead of over the link

That is correct behaviour and it forecloses the obvious workaround when one card
is full. **Arm C requires two genuinely distinct devices; there is no
single-card fallback.**

### THE WEIGHT SET IS NOT SHARDED, AND THAT IS WHAT BLOCKS ARM C

This was discovered on the first arm C attempt against a primed ring on a clean
box, and it is the most consequential thing in this section.

**What is split in this project is COMPUTE and the KV CACHE, not the stored
parameters.** `@prepare_weight` in `pkg-tp/weights.loom` returns `0` for every
key except `.attn_output.weight`, which is the one tensor given a real per-card
slice through `declare_slice`. Every other weight tensor is still uploaded whole
to every card.

Measured on a two-shard registration with `context_capacity: 32768`:

    shard 1, placed on gpu1:  15,735 MiB committed on card2
    shard 0, placed on gpu0:     183 MiB committed on card0, then failed

15.7 GiB is essentially the whole 16.4 GiB parameter set. So **each shard needs
the full weight set on its own card**, and the per-card saving from tensor
parallelism so far is the KV cache plus one attention tensor - not the weights.

**Why that kills the run on this devices file.** Because each ring pool spans
both devices (next subsection), both shards' 15.7 GiB uploads can be placed on
the same card: 2 x 15.7 = 31.4 GiB against a 32.5 GiB card, and the fabric
allocator fails with

    iree/hal/driver/amd/fabric/memory.c:538: RESOURCE_EXHAUSTED;
      [memory_create] libamdf ERRNO status 0x0000000C

with no loom-level diagnostic and an EMPTY error string on the failed model's
retirement. The only signal is the driver event in the log.

**Why no one hit this earlier:** the service-side ring tests committed only
about 67 MiB, so the pool budget was never binding and the span never mattered.
A run with real weights is the first thing to exercise it.

**THE FIX IS DEVICE-LOCAL POOLS, AND IT IS CONFIRMED TO WORK.** A pool does not
have to span both devices. With `/root/tp/devices-local.json`, each pool scoped
to its own device:

    shard.0  devices ['gpu0']  placement gpu0  18gib
    shard.1  devices ['gpu1']  placement gpu1  16gib

both shards registered, the ring was established, **zero driver failures**, and
the readiness gate behaved exactly as designed. The peer regions are small -
`prefill_capacity` 2048 gives `2048 * 9216` = 18.9 MB each - so peer visibility
is needed for tens of megabytes, not for the 15.7 GiB parameter set. Spanning
pools are the problem, not a requirement.

### THE RING IS VERIFIED WORKING, AND THE REMAINING BLOCKER IS ONE NUMBER

On that device-local run, the authoritative retirement outcomes were:

    tp0:  preparing   waiting: "1 of 2 shards of this ring have prepared"
    tp1:  failed      "model parameters exceed the physical pool budget
                       of 17179869184 bytes"

Read those together and they settle several things at once:

* **The ring works.** Shard 0 reached `preparing` and sat in the readiness gate
  waiting for its peer, reporting so in the `waiting` field. Publication is
  genuinely held until both shards prime.
* **The apparent "hang" was the gate doing its job.** A request to a shard whose
  peer never prepared waits, with no error and no allocation - static VRAM, zero
  driver failures, GPUs at 3%. That is correct behaviour misread as a fault.
  **A hang with no allocation and no error means check the `waiting` field.**
* **The blocker is a pool budget, stated exactly.** 17,179,869,184 bytes is the
  16 GiB given to `shard.1`, and the parameters exceed it. This is independent
  quantitative confirmation that each shard needs the whole ~16.4 GiB parameter
  set: `shard.0` at 18 GiB raised no budget error, `shard.1` at 16 GiB did.

**So the run needs at least ~18 GiB of pool budget per shard, device-local, with
that much genuinely free on each card.** On the attempt above gpu1 had only
16.9 GiB free because an earlier server of mine still held 15.7 GiB that no
retirement releases - see section 7c. That is the whole of what stands between
this project and the N=2 milestone.

### Ring pools span BOTH devices, so one full card blocks both shards

In `/root/tp-devices.json` each pool lists `devices: ["gpu0", "gpu1"]` and uses
`placement` only as a hint:

    shard.0  devices ['gpu0','gpu1']  placement gpu0  20gib
    shard.1  devices ['gpu0','gpu1']  placement gpu1  20gib

That span is what makes the peer regions mutually addressable, so it is not
incidental - but it means **a pool placed on an empty card still needs headroom
on the other one.** An arm C attempt with gpu0 completely free (32,204 MiB) and
gpu1 nearly full (908 MiB) failed anyway, with 80 events of

    iree/hal/driver/amd/fabric/memory.c:538: RESOURCE_EXHAUSTED;
      [memory_create] libamdf ERRNO status 0x0000000C

the first appearing at log line 3, i.e. at startup rather than at inference.

So freeing one card is not enough for a two-shard run. **Both cards need
headroom, and the budget that matters is the per-pool one on the scarcer card.**

### A status surface that misleads during exhaustion

In that same attempt both shards appeared in `/v1/models` as serving for over a
hundred seconds while those 80 allocation failures were accumulating, and a
later query showed one shard `ready` and the other vanished. **Presence in
`/v1/models` is not evidence that a shard is healthy.** Read the log, and read
the unregister outcome; see section 2.

### Capacity agreement between the two descriptors

`prefill_capacity` defaults from the preset to 2048, making each ring region
`2048 * 9216` = 18.9 MB rather than the 4.7 MB the lean descriptors reserve.
Harmless at these budgets, but **both shards must agree on the extent or
`regions` rejects the second one.** If you change capacities, change both
descriptors identically.

Also: unsharded weights are 16.4 GiB, so a pool budget below that will bind
whenever residency is not active on a run, and the resulting resource-exhausted
registration looks like a correctness problem rather than a budget one.

--------------------------------------------------------------------------------
## 7c. A STANDING HAZARD: SERVERS CANNOT BE STOPPED

**`kill` and `pkill` are unavailable on this box, and there is no HTTP endpoint
that releases a pool** - `/v1/pools`, `/pools`, `/v1/devices` and `/admin` all
return 404. Unregistering a model returns its weights, KV pool and workspace,
but **pool reservations are taken at server startup for the lifetime of the
process** and unregistering does not touch them.

That last point is measured, not inferred. A model that had reached `ready` was
retired with `mode: abort`, and the card's used-VRAM counter read **31,208 MiB
before and 31,208 MiB after - a change of exactly zero.** So retiring even a
fully prepared model reclaims nothing of a startup reservation.

Therefore **every server started is a permanent resource commitment**, and a
server started with a large pool budget spanning both devices is an irreversible
one. This is how gpu1 reached 31.2 GiB of 32.6 GiB used with no models
registered anywhere: accumulated startup reservations, including a server with
two 20 GiB spanning pools and another with two 10 GiB spanning pools.

Rules that follow, learned by getting them wrong:

* **Reuse one server.** Do not start a fresh one to vary a descriptor; only a
  change of devices file requires a new process.
* **Use the smallest pool budget that works**, and prefer pools scoped to one
  device over pools spanning both.
* Before starting a server, read
  `/sys/class/drm/card{0,2}/device/mem_info_vram_used` against
  `mem_info_vram_total` and decide whether the reservation is affordable
  permanently, not just now. Note the DRM numbering: `card0` is `amdgpu://0`
  and **`card2`** is `amdgpu://1`; there is no `card1` counter.

--------------------------------------------------------------------------------
## 8. OPEN ITEMS

Blocked on the service registering the package again:

* **Gate the KV pool split** and report the measured pool drop against the
  predicted 4.50 GiB.
* **Gate the conv narrowing** (expected inert at N=1 by construction).
* **Arm C** and the N=2 token-equality milestone.
* **Rebuild `pkg-stable`** so it serves.

Unblocked, model-side only, but deliberately NOT started — the tree already
holds two unproven changes and a third would turn a gate failure into a bisect:

* `ffn_down_exps` repack, using the mechanism proven on `attn_output`.
* `gate_up_wmma` split (pure optimisation; see the reduce-side-only rule).
* Local-attention ring split, worth a predicted 80 MiB a row. Keep it separate
  from the pool: shrinking the ring moves the conv state and drags the hardcoded
  `167772160` literal plus `conv_origin` and `ring_bytes` with it.
* The 6-to-5 launch merge in `peer_sync.loom`. **Hold until after arm C** to
  preserve per-step attribution.

Service-side, not ours:

* The stage binding check and the descriptor schema, section 1.
* The card-1 park. Shard 0 was reported reaching 26.4 GiB before a second park
  with the same signature. Three blocking-operation-on-owner-turn defects were
  found, each hidden behind the last. Basic registration of `pkg-orig` on card 1
  now succeeds, so that path is at least partly repaired.
