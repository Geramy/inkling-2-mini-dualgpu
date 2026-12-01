p = "/root/tp/HANDOFF.md"
s = open(p).read()

old_start = s.index("## 1. STATUS: BLOCKED")
old_end = s.index("--------------------------------------------------------------------------------\n## 2.")
new1 = """## 1. STATUS: GATED AT ONE SHARD, N=2 REGISTERS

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

"""
s = s[:old_start] + new1 + s[old_end:]

a = """| `n1_gate10.json` | tenth gate, both digests |

Two controls, ten gates."""
b = """| `n1_gate10.json` | tenth gate, both digests |
| `n1_kvconv.json` | **gate 11** - KV pool split and conv narrowing together, both digests |

Two controls, eleven gates."""
assert s.count(a) == 1
s = s.replace(a, b, 1)

a = """**Weight residency: 97.7% of predicted.**"""
b = """**Gate 11, the KV split and conv narrowing at one shard.** Both digests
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

**Weight residency: 97.7% of predicted.**"""
assert s.count(a) == 1
s = s.replace(a, b, 1)

a = """  32768 bytes). Predicted from the geometry. **Never measured** — the package has
  not produced a token since the split landed. Report it as a measured drop
  against this prediction once it gates, the way residency was reported."""
b = """  32768 bytes). Predicted from the geometry, and corroborated functionally by
  the shards=1 versus shards=2 fit result above - but **still not measured in
  bytes.** There is no instrument for it on this box: pool_backing fixed keeps
  the pool out of the card's mem_info_vram_used counter, which read
  869,240,832 bytes identically with the model registered and with nothing
  registered; the model status exposes no capacity field; and the server log
  reports no allocation sizes. A byte figure needs either a service-side size
  report or a bisection of the pool budget to find the exact fit threshold.
  **Do not infer it from the package's own arithmetic and call it measured.**"""
assert s.count(a) == 1
s = s.replace(a, b, 1)

open(p, "w").write(s)
print("HANDOFF.md corrected")
