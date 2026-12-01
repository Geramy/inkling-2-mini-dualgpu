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

**The reduce-side-only rule, WITH THE PRECONDITION IT WAS MISSING.** Only the
reduce-side kernel must be split for correctness. An unsplit `gate_up` leaves
`act` fully populated and `down` still sums a disjoint subset, so the result is
right; an unsplit `down` doubles the FFN contribution. Splitting `gate_up` is
therefore optimisation, not correctness -

**...but only while the unsplit column-side kernel can still READ THE WHOLE
WEIGHT. Residency deletes that premise.** The moment a weight becomes per-card
resident, every kernel that reads it must know which slice it holds, and an
unsplit column-side kernel reads rows the card does not have. So "optimisation,
not correctness" flips to a correctness obligation as soon as the weight it
reads is sliced.

This is not hypothetical: it is why `gate_up_wmma` had to be channel-split
before `gate_up` could become resident. That kernel had **no `config.decl` and
no `config.get` at all** and a grid hardcoded to `workgroups(%c18, ...)` - the
full 1152 channels - so it could not be told which blocks it owned. It had been
filed as an optional optimisation for the whole life of the project, on the
strength of this rule as originally stated.

**The rule as first written actively invited that mistake**, and the mistake was
invisible: it needs sharding AND a prompt over 48 tokens simultaneously, which
no gate in this project produced. Whenever you make a weight resident, enumerate
every kernel that reads it before you slice it.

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
was found by structural reasoning, not by testing.

**And a fifth instance, which fired rather than being read.** Two separate KV
bugs - a head-origin underflow in `attn_kv_append` and a page stride left at
the full 262144 - were present and invisible across **gates 11, 12 and 13**.
Recorded in the words that belong in this document: *they were evidence that
N=1 was unchanged, which is all they ever claimed - not evidence the KV split
was correct.* At one shard `kv_heads_first` is 0 and the broken and correct
forms are arithmetically identical. **Treat "all gates pass" as
"the workload I ran is unchanged", never as "the change is correct".**

### REQUIRED, once the ring works: the LONG PROMPT set at N=2

Every gate in this project so far runs at **one shard**. The long digest reaches
the wmma paths, but only unsharded; the sharded runs have only ever been checked
for registration and commit, never for tokens.

That leaves a whole class uncovered, because a defect needs **sharding and a
prompt over 48 tokens at the same time** to appear. The `gate_up_wmma` case is
exactly that shape, and so is any future column-side kernel that is sliced
without being told its range.

**So the acceptance set for the N=2 milestone MUST include the long prompt set,
not just the core set.** The core set tops out at 29 prompt tokens and cannot
enter a wmma path at any shard count. A milestone declared green on the core set
alone would be a milestone that is wrong above 48 tokens, and nothing in the
harness would say so.

This is a requirement, not a suggestion.

### Hedging a conclusion does not rescue stale inputs

Worth stating on its own because it is subtler than the four status-surface
lessons and than the detector-removal category above.

A set of card readings was taken, attributed to the run that had just failed,
and used to support a capacity theory. The readings were **post-termination**:
another party had killed the server and started an unrelated GPU test in the
interval, so the numbers described a world that had changed underneath the
observation. `card2 16,937 MiB` was a different process's working set entirely,
and a 16.9 GiB figure with no process visibly attached was then read as a
memory leak - which it was not.

The conclusion drawn from those readings had been carefully labelled "inference,
not measurement", and **that hedge bought nothing**, because what had gone stale
was the input rather than the reasoning. Qualifying a conclusion protects
against over-claiming from good data; it does nothing about bad data.

So: **when a reading will carry an argument, timestamp it against the actions of
anyone else touching the box, and prefer a reading taken while the thing being
measured was still alive.** On a shared box, "I measured it" needs "and nothing
else changed in between" before it means anything. Checking `/proc/*/fd` for
`/dev/dri` and kfd handles attributes held GPU memory to a live owner and would
have caught this immediately.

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

**DO NOT NARROW A POOL'S `devices` LIST. I did, called it a confirmed fix, and
it was the cause of the next failure.** The reasoning and the correction are both
recorded below because the mistake is an easy one to repeat.

`placement` and membership are **different declarations, and only `placement` is
about capacity:**

* **`placement`** is the required backing domain - which card the memory is
  physically on. This is the capacity-relevant field.
* **`devices`** (membership) feeds the scope's **queue-family list** and the
  allocation queue. It is about **who may bind the buffer**, not where it lives.

So narrowing membership to one card **costs no capacity and buys nothing.** All
it does is remove the peer's ability to bind the region - which is fatal, because
the whole point of a ring region is that the *other* card reads it.

Use full membership with per-card placement:

    shard.0  devices ['gpu0','gpu1']  placement gpu0  18gib
    shard.1  devices ['gpu0','gpu1']  placement gpu1  18gib

that is `/root/tp-devices-span18.json`. **If a spanning run exhausts, raise
`memory_bytes`; never narrow `devices`.** Note `shard.0` peaked at 17.80 GiB
committed against a 19.33 GB limit, so 18 GiB has little headroom.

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

### THE EMPTY USAGE MASK: WHAT IT ACTUALLY MEANS

A run on device-local pools failed with:

    requested usage was not specified when the buffer was allocated;
    buffer allows , operation requires one of STORAGE

**I misread this as a missing usage flag at the allocation site and blamed the
service. That was wrong on both counts.** The correct reading:

* `iree_hal_pool_reservation_request_t` has exactly two fields,
  `allocation_size` and `min_alignment`. Its header states why: *"Memory
  placement and permissions are fixed by the selected pool."* **There is no
  usage lever at the allocation site for any region**, so nothing could have
  been missing there. The flags region did not get its usage from its allocation
  either - it got it from its pool.
* The ordinary pool path already grants it: `device.c:460-473` qualifies every
  member's dispatch family with
  `STORAGE | TRANSFER | DISPATCH_INDIRECT_PARAMETERS`.
* The message comes from `iree_hal_buffer_family_usage`, documented at
  `memory_scope.h:350`: *"Returns this family's captured usage, or zero for a
  foreign/excluded family."* **An empty list is not a weak mask. It means the
  binding card's queue family is not in the buffer's scope at all.**

So the cause was my own devices file: pool `shard.1` listed only gpu1, so its
scope held only gpu1's families; gpu0 adopted shard 1's partial, tried to bind
it, and presented a foreign family. `/v1/status` showed it plainly -
`shard.0 devices [0]`, `shard.1 devices [1]`, while `loom.exchange devices
[0,1]`.

**Why it slipped past review:** `publish_pool` gates `qualify_exchange` on
`member_count > 1`, and that function exists precisely to check STORAGE from
each member's dispatch family. **Narrowing the consumer list to one card is the
single edit that also switches off the check that would have reported it.** One
change removed peer access and the diagnostic for removing it.

Reservation was never the problem - `storage.reserved_bytes: 18874368` appeared
on **both** shard pools, so the 18.9 MB partials reserved fine on both cards.
Binding was the problem. That also explains the varying-shard non-pattern:
whichever shard runs first is the one that binds an adopted region, so the
failure follows execution order rather than a shard index.

There is now a per-card `qualify_regions` check validating the two payload pools
a card binds against its own dispatch family, with a diagnostic naming the
config mistake directly, plus a negative test built on exactly this
misconfiguration. So this cannot recur silently.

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

### THE SPANNING RUN: ONE CARD FILLED, THE OTHER WAS NEVER TOUCHED

The last attempt used full membership with per-card placement at 18 GiB per pool
(`/root/tp-devices-span18.json`) on cards that started at 32,566 MiB free each.
Both shards registered with `waiting: None`, then the run failed before any
request was sent, with 12 occurrences of

    memory.c:538: RESOURCE_EXHAUSTED  /  libamdf ERRNO status 0x0000000C

**Card readings taken while the server was still alive and failing** (measured
by the coordinator immediately before terminating it, not by me - see the
stale-readings note in section 7):

    card0    184 / 32624 MiB
    card2  32615 / 32624 MiB   <- essentially 100% full

So **gpu0 sat untouched while gpu1 filled completely.** That is the solid part
and it is independently measured.

**TWO EXPLANATIONS FIT THAT EVIDENCE EQUALLY WELL. Do not treat either as
settled.**

1. **A spanning pool needs its budget satisfiable on every member device**, not
   only on its placement card. Then two ~17 GiB pools need ~34 GiB per card
   against 32.6 available, the configuration is impossible rather than thin, and
   no budget value fixes it. The fix would be new config surface - see below.
2. **`placement` is simply not honored for a budgeted spanning pool**, so both
   shards' bulk landed on one card. Then the 18 GiB shape asked a single card
   for ~33 GiB, **the failure is arithmetic rather than topology**, and no new
   config surface is needed at all: 16.4 GiB per card fits twice over on a
   32.6 GiB card.

They predict the same symptom, which is exactly why one run cannot separate
them. A device-group sweep was testing explanation 2 at the time of writing.

**If explanation 1 holds, the structural fix is to separate the two concerns:**

    ring pool      full membership ['gpu0','gpu1']   tens of MB   peer-bound
    storage pool   single-card membership            18 GiB       never peer-bound

The division is real rather than a dodge: the 18.9 MB partials genuinely are
peer-bound and tiny, and the weights genuinely are neither. But the coupling is
also real and currently unavoidable - `loom_serve_shard_ring_qualify` is called
with `configuration->pool` (`model_registration.c` ~1402) and
`loom_serve_shard_ring_resolve_pools` (~839) derives the siblings by rewriting
the `.N` suffix, so **one key serves both the bulk and the partials and there is
no second key.** Adding one is new config surface and an owner decision, not a
package change.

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

**CORRECTION: THAT IS WRONG, AND SO WAS THE MEASUREMENT I OFFERED FOR IT.
WHAT RETIREMENT RELEASES DEPENDS ON THE POOL'S BACKING.** Measured both ways:

    pool_backing: fixed          card2  21,770 MiB  ->    154 MiB   (released)
                                 card0  23,261 MiB  ->    834 MiB   (released)
    elastic + memory_bytes       card2  17,518 MiB  -> 17,100 MiB   (RETAINED)

So on fixed backing retirement returns nearly everything, and on an elastic
budgeted pool - which is what the real `shard.N` pools use - the pool keeps it
and only a few hundred MiB come back. **Sequential measurement arms on one
elastic server are therefore contaminated by the previous arm**, which is how
the second arm of the wave 1 commit measurement was spoiled.

My first claim here ("frees nothing") was contaminated evidence; my correction
to it ("releases") was over-broad from a single backing. Both were stated more
confidently than one configuration can support.

The earlier "31,208 MiB before and after, a change of exactly zero" reading was
taken during a window when another agent's `device_group_test` held 16.9 GiB on
that card with no live owner visible to me. The reading was real; the
attribution was not. I had recorded it as an upgrade "from inference to
measurement", which made a contaminated number look like the firmest fact in
the section.

**By extension, treat "startup pool reservations are never released" as
unverified too** - it rests on the same window. Terminating a process certainly
releases; retiring a model also releases; whether an unused pool reservation
lingers is simply not established.

The operational lesson stands and is sharpened: **a reading that will carry an
argument must be attributed to a live owner before it is trusted.** Scan
`/proc/*/fd` for `/dev/dri` and kfd handles.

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
  permanently, not just now. **The device ordinals are INVERTED relative to
  the DRM card numbers**, established by a staged placement probe:

      amdgpu://0  =  DRM card2  =  PCI 08:00.0
      amdgpu://1  =  DRM card0  =  PCI 07:00.0

  and there is no `card1` counter. The same ordinals apply to `rdna://`.
  `placement` IS honored - the declaration is respected exactly, the ordinal
  simply does not mean the DRM number. **This map was recorded backwards for a
  whole session**, which made a correct span18 result look like an anomaly: we
  read "shard.0's placement card sat untouched while the other filled" when in
  fact shard.0 was placed on card2 and filling it was exactly correct. Always
  report the URI and the DRM card together so a reading cannot be misattributed
  later.

--------------------------------------------------------------------------------
## 7e. RESIDENCY WAVE 1: THE MECHANISM, AND FIVE TRAPS IN IT

Wave 1 makes `@prepare_weight` return real per-shard slices instead of 0, for
tensors that slice contiguously and need no repack. The pilot is
`output.weight`; `gate_up` carries the memory and is next. Patch:
`/root/tp/resident_head_patch.py`, in the rebuild chain after the policy copy.

### The two paths, and which applies

`weights.c:365-370` is the contract. With **no** preparer command, the captured
inputs must cover the reflected parameter **exactly and without gaps** - both
`byte_length` and `payload_length`. So the no-command path cannot describe a
subset of what the dispatch declares; it can only cover it. The way to slice a
tensor is therefore to **shrink what the dispatch declares** and have the policy
capture exactly that.

    contiguous slice  ->  shrink the declared view + one @input over this card's
                          range + return that length.  NO @stage call.
    strided slice     ->  @declare_slice, which captures the WHOLE source and
                          lets kernel/weight_slice.loom gather. This is what
                          ffn_down_exps and attn_output need.

A per-card declared view is expressible: `attn_output` already does it with
`view<2304x[%oproj_blocks]x34xi8>`, a config-derived extent.

### Trap 1: `@parameter` reports the SOURCE length, not the reflected one

`@parameter(0, key, ...)` returns the **checkpoint tensor's** byte length. It is
NOT the per-card reflected size, so it is the right thing to assert the file's
geometry against (a requant or changed vocabulary) and the wrong thing to
compare a per-card slice to. The per-card side needs no assertion at all: the
runtime enforces it via the contract above.

### Trap 2: `@key_ends_with` collides on `output.weight`

`"blk.0.attn_output.weight"` **ends with** `"output.weight"`. A suffix match for
the output head therefore claims all 24 attention tensors and slices them to the
vocabulary's geometry. Use `@key_equals` (whole-key equality) for any tensor that
is not layer-qualified. This was caught by the runtime's own range check -
`input range offset 0 length 244870992 exceeds checkpoint tensor length
7520256` - which named the tensor and gave it away.

### Trap 3: the existing `.attn_output.weight` arm has never executed

Its assertion is correct in form - it checks the source length against
7,520,256, which is what `@parameter` reports - but **the branch runs only when
sharded, and no sharded preparation had ever reached it before wave 1.** So it
is unvalidated code that looks like working code. The same is true of the whole
`%sharded` branch of the policy prior to wave 1. Do not assume any of it is
proven just because N=1 gates pass; N=1 never enters that branch at all.

### Trap 4: `output.weight` and `token_embd.weight` are a trap for the reader

Identical shape, identical size (2304 x 201024 Q8_0, 0.4583 GiB each), and only
one of them is splittable:

* `output.weight` - the LM head, a **matmul** over vocab. Splittable.
* `token_embd.weight` - the embedding, a **lookup by token id**, with no vocab
  offset anywhere in the embed path. Every card must embed arbitrary input
  tokens, so a card holding only some rows reads garbage for the rest.
  **NOT splittable** without a cross-card gather that does not exist.

### Trap 5: the head split is conditional, and the policy must agree

`prepare.loom` splits the vocabulary only when `inkling.sampling_decomposable`
is set, because a vocabulary split makes `top_p` wrong otherwise. The residency
policy must read the **same option from the same options object** and gate on it
identically, or it will slice a weight the dispatch still expects whole. Note
also that the split covers the **logical 200058** rows, not the tensor's 201024,
so 966 padding rows are resident on no card once split. Nothing computes them.

### The detector, and why it exists

The N=1 digest gate is **structurally blind** to a wrong slice-and-offset
pairing: at one shard `vocab_first` is 0 and the slice is the whole tensor, so
the correct and broken forms are byte-identical. So the invariant is checked at
startup instead, in `prepare.loom`:

    vocab_weight_first + vocab_count <= vocab_rows_resident

**Demonstrated firing**, not assumed: with the origin deliberately left at
`vocab_first` while the weight was sliced, registration failed with
*"the output head would read past the rows of output.weight resident on this
card, so its weight slice and its row origin disagree"*, and the correct build
reached `ready` immediately afterwards. An assertion never observed to fire is
an assumption, not an instrument.

### Measuring residency: `ready` is NOT residency

**Preparation is lazy.** A model can report `registration: ready` with
`waiting: None` while the cards hold a few hundred MiB; the bulk materializes
only when an inference request is driven to completion. Reading the counters
straight after registration shows a few hundred MiB for every arm and makes any
slice look like it did nothing.

So each measurement arm must: register, **drive at least one request to
completion**, read both counters on both cards, tear down, and confirm the
counters return to baseline before the next arm.

And `pool_backing: fixed` reports no retained memory, so a commit delta must be
measured on **elastic** backing with a `memory_bytes` budget -
`loom_runtime_pool_options_validate` rejects a budget with fixed backing, so the
two come together, which is also what the real `shard.N` pools use.

--------------------------------------------------------------------------------
## 7f. THE TWO-CARD RING: WHAT WORKS, AND THE FAULT THAT REMAINS

### What is established

**The ring runs.** With the two-pool split - single-card `store.N` plus spanning
`ring.N` at 64 MiB - both shards register, reach `ready` with `waiting: None`,
and materialize their weights. Reproduced four times.

**The aperture constraint is gone.** GTT sits at **230-446 MiB of 16,011**
against **~15,984** on the old single-pool shape. Only the partials cross the
link, exactly as the buffer trace predicted: the reduce binds `%ob`/`%y`
(this card's own activations), `%peer_out` (own published), `%peer_in` (the
peer's published, read remotely) and `%flags`. Nothing from the storage pool is
ever peer-bound, so **a single-card storage pool of any size is legal.**

**MEASURED weight residency - the project's first.**

    unsharded commit      17,186 MiB
    shard 0 commit        11,897 MiB
    shard 1 commit        11,897 MiB
    saving                 5,289 MiB per card
    projection            12,047 MiB   ->  96.7% of prediction

Two shards measured independently, agreeing exactly, reproduced four times.
Before this the 4.50 GiB KV figure and the 4.9 GiB `gate_up` figure were both
projections; one of them is now a measurement.

### The remaining fault, precisely characterised

    0000:07:00.0 ONLY (shard 1).  Zero on 08:00.0.
    RW: 0x0 (read)     WALKER_ERROR: 0x0
    MAPPING_ERROR: 0x0     PERMISSION_FAULTS: 0x3
    client 10 (TCP), i.e. an ordinary vector load from a shader
    3 pages, 32,768 apart = exactly one head stride
    the virtual BASE differs every run; the stride and card do not

`MAPPING_ERROR: 0x0` with `PERMISSION_FAULTS` is **not** a read-only mapping -
amdgpu installs no-permission PTEs for unmapped VA, so that pair is the
signature of **out of bounds**. A per-process base with a fixed offset pattern
says a fixed index error into a per-process allocation.

**Eliminated so far:** the write path (the `RW` bit flipped 1 to 0 when the
write bug was fixed); reader/writer local-vs-global mismatch (`attn_tile:438`
and `attn_kv_append:112` both use the local index and agree); the stage block's
global `%kvh` (it feeds an activation column, which is full width by design);
the head-stride sites generally (`32768` appears at exactly those two places
program-wide); and the page stride (a page overrun would be symmetric, and this
is one card).

**Still open.** The faulting read is not at either head-stride site and its
location is unknown. Five candidate origins differ between the shards -
`kv_heads_first`, `heads_first`, `vocab_first`, `expert_block_first`,
`oproj_first_head` - and the fault is shard-1-only, so one of them is consumed
somewhere expecting a global or a zero base.

### The bisection, and why it is blocked

`/root/tp/bisect_origin.py` zeroes one origin; `/root/tp/bisect_run.sh` runs one
validated trial. Zeroing gives wrong output on purpose - the test is only
whether the fault survives.

**Each faulting run costs ~11.9 GiB per card that cannot be reclaimed.** A fault
kills the server's device context; retirement then fails in
`memory_reservation_detach` with `CANCELLED`, and no signal reaches it. Two such
servers consume 23,738 of each 32,624 MiB card, and a shard needs ~11,840, so
**zero further runs fit.** The ~11.9 GiB is almost all weights, which must
materialize for attention to execute, so a smaller `context_capacity` does not
shrink it. The series therefore needs roughly a clean pair of cards per run.

### THE VALIDATION GATE IS NOT OPTIONAL

A bisection trial reported **zero new page faults** - which reads as "zeroing
this origin fixed it" and meant nothing of the kind: the previous run's faults
had killed the server, the registrations returned `ERR`, and no kernel executed.

So `bisect_run.sh` requires **both** registrations to return `registered` **and**
both models to report phase `ready` before it will count anything, and prints
`INVALID RUN - fault count means nothing` otherwise. **A null result is only
evidence if the run demonstrably ran.** This trap appeared twice in one short
series.

--------------------------------------------------------------------------------
## 7g. "I BUILT IT" AND "THE RUNNING IMAGE CONTAINS IT" HAVE DIVERGED THREE WAYS

Collected because each cost real time and each looked like a different problem:

1. **A process older than its binary.** A long-lived server runs the image it
   started with. Replacing the file changes nothing until restart. This produced
   a `stage does not match the token runner bindings` error whose string did not
   exist anywhere in the source - and I diagnosed it as a service regression
   before checking.
2. **A binary older than its source.** `ring_pool` appeared 10 and 15 times in
   `configuration.c` and `model_registration.c` and **zero times in the
   binary**, which was 10.5 hours older. The change had never been compiled.
3. **A build log that says "up-to-date" while relinking.** Bazel printed
   `INFO: Build completed successfully` with 485 action cache hits and
   `Elapsed time: 1.417s`, and it HAD relinked: the artifact moved to a new
   mtime with 55 `ring_pool` occurrences. The summary line described analysis,
   not the link.

**The rule: check the artifact you are executing, not the one you edited.**
`source -> binary -> process` is three links, and an mtime comparison is only
meaningful between adjacent ones. `strings <binary> | grep <new symbol>` settles
link 2 in a second; a restart settles link 3.

--------------------------------------------------------------------------------
## 7h. A DEVICE-LOST IS PER-PROCESS, NOT A HARDWARE WEDGE

When a kernel faults, `gpu.event_wait` reports `DATA_LOSS(15)` with
`backend_result=0x9` = `AMDF_STATUS_CODE_DEVICE_LOST`, every model on that
server drops, and further registrations fail with
`[compute code publisher is closed]`. That looks like a wedged card.

**It is not.** Killing the owning process restores the card, and the GPU memory
test passes immediately afterwards with no reboot. Several reboots were spent
today on the opposite assumption.

The caveat that makes it only half a remedy: a process whose context died
**sometimes cannot be killed** - retirement fails in
`memory_reservation_detach` with `CANCELLED` and it survives repeated SIGTERM.
Those do need a reboot. But try the kill first; it usually works, and it is
minutes against a reboot.

--------------------------------------------------------------------------------
## 7d. A GAP AGAINST THE STATED GOAL: N=3 IS REFUSED BY DESIGN

**The project goal requires that a shard count which splits unevenly be made to
work, and never rejected. The package currently rejects N=3 deliberately.** This
is a gap against the goal, not a documented limitation, and it is recorded that
way on purpose.

`prepare.loom` validates three independent constraints, each with its own
diagnostic (section 3.1). For N=3, exactly **one** of them fails:

| dimension | value | N=3 |
|---|---|---|
| attention KV heads | 8 | **FAILS** - 8 / 3 is not whole, so a card cannot own whole KV heads |
| query heads | 24 | passes - 24 / 3 = 8 |
| attention output projection columns | 3072 | passes - 3072 / 3 = 1024, a multiple of 256 |

**So the binding constraint for N=3 is the 8 KV heads alone.** The intersection
of all three constraints is {1, 2, 4}, and it is the KV-head constraint that
excludes 3, 5, 6 and 7. Anyone attacking this should start there and not be
misled into thinking all three dimensions need work - two of them already
tolerate an uneven count.

**This needs a different split strategy, not a looser validation check.** The
check is not over-strict - it is reporting a real geometric fact, that 8 KV
heads cannot be dealt into 3 equal hands. Making N=3 work requires one of:

* **unequal per-card head counts** - 3, 3, 2 KV heads across three cards, which
  means every kernel that currently derives its range from a uniform
  `kv_heads_count` must instead read a per-card count, and the reduce must
  combine unequal contributions;
* **padding** to a head count divisible by N, which wastes compute and needs the
  padded lanes proven inert in the reduce;
* or **a different decomposition** for attention than head-splitting.

Loosening the check instead would produce silent mis-slicing - a wrong slice of
a weight yields plausible output rather than a failure, which section 3.18 and
section 7 both flag as the dangerous kind.

**Status: not started, not designed, and N=4 has never been run either** - it is
expressible under the current constraints but untested. Both belong on the
critical path to the stated goal.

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

## 7i. The fault is the KV plane geometry, and two cards now serve requests

First two-card chat completions in this project, with zero page faults
(trial FULLKV_NORED, 2026-11-30 18:31 UTC, both shards):

    tp0 -> "rezylial1717.v."
    tp1 -> "держи ( )weasel ( ) ) )"

Both are numerically wrong on purpose: that trial skipped `reduce_patch.py`, so
each card holds only its own partial of the attention output and the expert down
projection. What it proves is that registration, materialization, prefill,
decode, sampling and the HTTP response all run on two cards without faulting.

### What the fault was

`storage.loom:42-52` divides three KV extents by the shard count --
`%kv_token_bytes` (32768 -> 16384), `%page_bytes` (262144 -> 131072) and
`%plane_token_bytes` (4096 -> 2048). The attention kernels walk the UNSHARDED
page. Reading heads 4..7 of a page that now holds four heads overruns by
4 x 32768 = 131072 bytes, which is exactly the observed fault: four distinct
pages at 32768-byte spacing from a 2 MiB-aligned base.

    FULLKV      all three extents forced unsharded ..... 0 page faults
    sharded     (control, x2) ........................... 10 page faults
    kvext:token token alone forced unsharded ............ 10 page faults
    kvext:page / kvext:plane / kvpp ..... INVALID: registered, then not present
                at ready, no error logged -- a page must equal plane x 64 and the
                arena is sized from the token cost, so the three extents are
                mutually constrained and cannot be moved apart.

So the disputed quantity is the KV plane geometry as a unit. The probe is not a
fix: keeping the unsharded extents forfeits the per-card KV saving (~4.50 GiB
per card, still a projection). The fix is to make one side authoritative --
pass the page extent into the kernels from where storage computes it, rather
than deriving it twice from different gates.

### Two beliefs that were wrong

**"Shard 1 only."** Both cards fault, with the identical signature
(`0x00801031`, `WALKER_ERROR:0x0`, `PERMISSION_FAULTS:0x3`, `MAPPING_ERROR:0x0`,
`RW:0x0`, CID 8 TCP). The asymmetry was an artifact of reading only the first
fault block: the kernel decodes the fields once and then prints
`gmc_v12_0_process_interrupt: N callbacks suppressed`. The whole five-origin
bisection was built on this.

**The origin bisection itself.** There are FOUR published per-card origins, not
five -- `oproj` appears in `prepare.loom:158-165` only as a divisor check, and
its column origin derives from `heads_first`. Zeroing each of the four as
published to the kernels (`zero_origin.py`, which patches the `@config_i64`
publish site so residency stays byte-identical between trials) left the fault
present in all four trials, three of them byte-identical to control. The
faulting index is not derived from any per-card origin. `heads_count` and
`kv_heads_count` reach the attention grid correctly: `hooks_attn.loom:130-131`
reads both from config, and `%i24`/`%i8` are named after the old global values
but hold the local ones.

**The reduce is exonerated.** Trial NOREDUCE: two shards, `reduce_patch.py`
skipped, no peer exchange in the instruction stream at all -- still 10 faults,
identical signature. The fault is in the sharded per-card compute.

### What remains

1. The reduce hangs. With it in the stream the request never returns: no fault,
   no device loss, nothing logged past `ready`, and the curl dies on its own
   timeout. Without it, tokens flow. This is now isolatable for the first time,
   because the fault no longer destroys the device first.
2. The KV geometry needs a real fix rather than the FULLKV probe, to recover the
   per-card KV saving.
3. No N=2 token-equality result yet -- it cannot exist until the reduce works,
   since unreduced output is wrong by construction.

### Harness

`trial.sh <port> <label> [probe]` runs one trial end to end and leaves the cards
clean: rebuild, optional probe, start, register both shards, check both reached
`ready`, request both in parallel, count new page faults against a baseline
reset inside the trial, SIGKILL, report card counters. It refuses to report a
fault count when either shard failed to reach `ready`. Probes: `kv` `heads`
`vocab` `expert` (origins), `fullkv`, `kvext:page|plane|token`, `kvpp`;
`SKIP_REDUCE=1` drops the peer exchange. Output is teed to
`/root/tp/out_<LABEL>.txt`.

Two operational notes. Card counters lag a SIGKILL by more than the script's
5-second wait, so a trial can report 8505/7481 MiB and be clean seconds later --
check before calling it a leak. And a wrapper that launches the server as a
background job must `wait` on the request PIDs only: bare `wait` also waits for
the server and the shell never exits. That is what the 07:32-18:08 stall on
2026-11-30 was -- the bisection had finished by 07:34; the wrapper was parked in
`do_wait` for 10.5 hours with its output unflushed. It was never a GPU hang.

## 7j. N=2 tensor parallelism works: correct, identical completions from both shards

MEASURED 2026-11-30 ~19:30 UTC. Two independent verifications by the coordinator
after the fixes landed, plus a control. No `fullkv` probe; clean build.

Prompt "What is 17 * 23?", max_tokens 200, temperature 0 (trial MYCHECK):
both shards returned `"content":"17 * 23 = 391"` with the same
`reasoning_content`, `finish_reason: "stop"`, 93 completion tokens -- bodies
IDENTICAL apart from `"model":"tp0"` vs `"tp1"`. 0 new page faults. Cards back
to 57 MiB.

Unseen prompt (trial NEWPROMPT2, 800 tokens), chosen because the fixes were
developed against the arithmetic one:
  "Name the capital of Australia and explain in one sentence why it is not Sydney."
  -> "Canberra; it was established as a purpose-built national capital in 1908,
      while Sydney is Australia's largest and most prominent city rather than
      its seat of government."
Identical on both shards, `finish_reason: "stop"`, 0 page faults. At 220 tokens
the same prompt returned empty content with `finish_reason: "length"` on BOTH
shards -- the model spends its budget in `reasoning_content` first. That is a
token-budget artifact, not a TP failure, and it is symmetric.

Control (trial NOREDUCE_CTL, `SKIP_REDUCE=1`, same build otherwise, same
prompt): SHARDS DIFFER, both wrong -- tp0 empty at `length`, tp1 degenerate
(`#\n\n" "...` then `##` repeated to the cap). 0 faults. So the correct output
is produced BY the reduce. Neither card can answer alone; the two cards are
genuinely cooperating.

### The two bugs that had to be fixed, both independent

**1. The gate's bounded wait had no early exit.** `bound_await_patch.py`
replaced an unbounded `scf.while` with a counted `scf.for %i = [%c0 to %limit]`.
`scf.for` has no break, so the wait became bounded AND unconditional: once the
peer was seen it set `%done` and skipped the atomic load, but still ran every
remaining iteration. `%limit` stopped being a deadline and became a fixed cost
on every gate. With 2 waits x 2 reduce points x 48 visits = 192 gates per
forward pass, 16,777,216 dead iterations per gate never returned inside the
client timeout; and when a peer had genuinely not arrived, the atomic load ran
every iteration at fabric latency, which is what the watchdog was resetting.
Both symptoms -- "never returns" and "device wedged, but recovered through
reset" -- fall out of the missing break. The bound was real but far longer than
the deadline that preempted it, so it has never once been reached and the
words 8..12 expiry diagnostic has never been produced.
Fixed by `gate_exit_patch.py` (bounded `scf.while` carrying the limit in its
condition region) and `gate_bound_patch.py` (limit settable via `GATE_LIMIT`,
default lowered to 1048576, now a true deadline).

**2. The vocabulary split had no combine.** `deploy-ring2-s{0,1}.json` set
`sampling_decomposable: 1`, splitting the 200,058-token vocabulary, but
`reduce_patch.py` inserts reduce points only for `%ob` and `%y` -- never for
logits or sampling. Each shard argmaxed over its own half. Removed from both
descriptors (backups `*.json.decomp`); every card already holds the whole
matrix, so this costs only the sampling speedup. This is why an intermediate
trial still produced garbage after the gate was fixed: both fixes are required.

**3. The KV plane stride** (section 7i) -- `fix_kvplane_patch.py`, confirmed on
the cards across four trials at 0 faults, `fullkv` retired.

### The reduce protocol itself was correct all along

All four prime suspects were refuted by measurement, not argument:
- FLAG_ROOT IS shared: `loom_serve_shard_ring_regions`
  (`model_registration.c:1221`) allocates `ring->slots` once and hands the same
  `iree_hal_buffer_t*` to every shard; shard N publishes `regions[N]` and
  consumes `regions[(N-1+count)%count]`; `resolve_pools` enforces distinct
  placement domains.
- Priming is fine: `loom_serve_text_shard_prime` zero-fills and `wait_consumed`
  compares a signed difference, so 0==0 passes on a cold start.
- Atomics are qualified: the existing `device_group_test` cases
  `FlagPoolCarriesPeerAtomicsOutsideShardDomains`,
  `ShardTensorsExchangeThroughPeerWrittenFlags` and
  `FlagPoolAndExchangeRejectDeclarationsBeforeStorage` all PASS on these two
  R9700s, and the flag pool reports `system32=0x7f` at `PROGRAM(dispatch)` on
  both members. A specific hypothesis that only `atomics.queue` was qualified
  was measured and WRONG.
- Lockstep is NOT required: the protocol is a blocking rendezvous that works in
  either arrival order. The two HTTP requests start at different moments and
  complete identically. This was never a design problem.

### Honest limits

- Bounded by the workload run: two prompts, temperature 0, N=2. The long prompt
  set has still never run at N=2, and no digest comparison against
  `lean_control.json` has been made -- "identical between shards" is NOT the
  same claim as "identical to the single-card digest".
- The per-iteration atomic cost is a projection. What is measured: 16,777,216
  iterations without early exit never returns; 65,536 without early exit
  returns correctly; 1,048,576 with early exit returns correctly. The watchdog
  margin at the new default is unverified.
- The expiry path is unexercised, and there is still no host-side way to read
  the flag pool, so an expiry would not be directly readable. Real
  observability gap.
- N=4 has never been run and cannot be on this two-card box. `prepare.loom`
  admits {1,2,4}; the 8-KV-head divisor alone rejects N=3. Both gate waits loop
  over every peer rather than a ring successor and use signed-difference
  comparison for wrap, which reads correct for N=4 -- a code read, not a
  measurement.
- Latent, found by reading and deliberately NOT fixed: `shard_prime` zero-fills
  the shared reservation on each shard's own execution and is never joined, so
  one shard's fill is not ordered against the other's. If a fill landed after a
  peer had raised a counter it would zero it mid-protocol and wedge both. The
  observed failure was deterministic and this would be intermittent, so it was
  not the cause -- but it is a real hazard worth closing.

### Uncommitted, needs the owner's decision

Nothing is committed. Beyond the `/root/tp` patch scripts: the service-layer
working tree (the `ring_pool` split, 8 files, +634/-64) and an additive test
case `FlagPoolAtomicSitesReportWhatAKernelMayRelyOn` in
`runtime/device/device_group_test.cc` (passing, public API only; pre-change
backup at `/root/tp/device_group_test.cc.bak`). The box holds the only copy of
some of this.
