p = "/root/tp/HANDOFF.md"
s = open(p).read()

# --- 1. Replace the wrong "device-local pools are the fix" claim ----------
a_start = s.index("**THE FIX IS DEVICE-LOCAL POOLS, AND IT IS CONFIRMED TO WORK.**")
a_end = s.index("### THE RING IS VERIFIED WORKING, AND THE REMAINING BLOCKER IS ONE NUMBER")
new_a = """**DO NOT NARROW A POOL'S `devices` LIST. I did, called it a confirmed fix, and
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

"""
s = s[:a_start] + new_a + s[a_end:]

# --- 2. Replace the wrong diagnosis of the usage error --------------------
b_start = s.index("### ARM C's CURRENT BLOCKER: THE PEER REGIONS LACK STORAGE USAGE")
b_end = s.index("### Ring pools span BOTH devices, so one full card blocks both shards")
new_b = """### THE EMPTY USAGE MASK: WHAT IT ACTUALLY MEANS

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

"""
s = s[:b_start] + new_b + s[b_end:]
open(p, "w").write(s)
print("corrected the device-local claim and the usage diagnosis")
