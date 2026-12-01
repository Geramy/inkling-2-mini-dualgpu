p = "/root/tp/HANDOFF.md"
s = open(p).read()

anchor = "--------------------------------------------------------------------------------\n## 7d. A GAP AGAINST THE STATED GOAL"
new = """--------------------------------------------------------------------------------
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
## 7d. A GAP AGAINST THE STATED GOAL"""
assert s.count(anchor) == 1
s = s.replace(anchor, new, 1)

# the coordinator's sentence, recorded verbatim as requested
a2 = """Ten passing gates and two controls did not and could not catch any of them. Each
was found by structural reasoning, not by testing."""
b2 = """Ten passing gates and two controls did not and could not catch any of them. Each
was found by structural reasoning, not by testing.

**And a fifth instance, which fired rather than being read.** Two separate KV
bugs - a head-origin underflow in `attn_kv_append` and a page stride left at
the full 262144 - were present and invisible across **gates 11, 12 and 13**.
Recorded in the words that belong in this document: *they were evidence that
N=1 was unchanged, which is all they ever claimed - not evidence the KV split
was correct.* At one shard `kv_heads_first` is 0 and the broken and correct
forms are arithmetically identical."""
assert s.count(a2) == 1
s = s.replace(a2, b2, 1)
open(p, "w").write(s)
print("recorded: ring status, the open fault, bisection + gate, the three build divergences, device-lost")
