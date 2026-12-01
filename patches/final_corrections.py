p = "/root/tp/HANDOFF.md"
s = open(p).read()

# --- 1. The span18 run, with TWO competing explanations -------------------
a = "### Capacity agreement between the two descriptors"
b = """### THE SPANNING RUN: ONE CARD FILLED, THE OTHER WAS NEVER TOUCHED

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

### Capacity agreement between the two descriptors"""
assert s.count(a) == 1
s = s.replace(a, b, 1)

# --- 2. The stale-readings lesson ----------------------------------------
a2 = """A related trap in the same family: the conv write discussed in section 6 is"""
b2 = """### Hedging a conclusion does not rescue stale inputs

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

A related trap in the same family: the conv write discussed in section 6 is"""
assert s.count(a2) == 1
s = s.replace(a2, b2, 1)

# --- 3. The N=3 gap, as its own section ----------------------------------
a3 = "--------------------------------------------------------------------------------\n## 8. OPEN ITEMS"
b3 = """--------------------------------------------------------------------------------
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
## 8. OPEN ITEMS"""
assert s.count(a3) == 1
s = s.replace(a3, b3, 1)

open(p, "w").write(s)
print("applied: span18 run with two explanations, stale-readings lesson, N=3 gap")
