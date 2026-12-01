"""Gives the bounded peer await an early exit.

THIS IS THE BUG, NOT THE BOUND. bound_await_patch.py replaced an unbounded
scf.while with a counted scf.for over %limit iterations. scf.for has no break,
so the rewrite bounded the wait and simultaneously made it UNCONDITIONAL: once
the peer was observed it set %done and skipped the atomic load, but it still
executed every one of the remaining iterations. The bound stopped being a
deadline and became a fixed cost paid on every gate whether the rendezvous
succeeded or not.

That is what made a working protocol look like a broken one. At 16777216
iterations the dead tail alone is tens of milliseconds a gate, and a request
runs two waits at each of two reduce points across 48 visits - 192 gates a
forward pass, 1728 over a prefill and eight decode steps. The request did not
hang on the rendezvous; it was spinning through loop counters that had already
finished their job. And on a gate whose peer genuinely had not arrived yet the
atomic load ran every iteration at fabric latency, which is seconds in one
kernel and is what the GPU watchdog was resetting. Both observed symptoms -
"never returns" and "device wedged, but recovered through reset" - come out of
the missing break.

Lowering %limit hides this: 65536 iterations of dead tail is cheap enough that
correct output appears. It is still a fixed cost per gate and a magic number
tuned against the watchdog, so the loop is restored to a real spin here and the
limit goes back to being what its own comment claims it is.

scf.while carries the bound in its condition region, so the loop leaves on the
iteration the peer is observed. ops/scf/ops.h: the before region's
scf.condition may forward a tuple unrelated to the iteration arguments, and
those values become the loop results on the false edge - so the counter and the
last value seen come out without being carried around the backedge. Expiry is
then exactly "the counter reached the limit", which the diagnostic words still
record.
"""
import sys

root = sys.argv[1]
path = root + "/kernel/peer_sync.loom"
src = open(path).read()

old = '''      // Once %reached is true the atomic load is skipped, so the remaining
      // iterations are cheap rather than a busy re-read of the peer's word.
      %reached, %last = scf.for %i = [%c0 to %limit step %c1](%done = %false : i1, %seen_acc = %zero32 : i32) -> (i1, i32) {
        %next_done, %next_seen = scf.if %done -> (i1, i32) {
          scf.yield %done, %seen_acc : i1, i32
        } else {
          %seen = view.atomic.load %slot[0] {ordering = acquire, scope = system} : view<1xi32> -> i32
          %delta = scalar.subi %seen, %target : i32
          %behind = scalar.cmpi slt, %delta, %zero32 : i32
          %arrived = scalar.xori %behind, %true : i1
          scf.yield %arrived, %seen : i1, i32
        }
        scf.yield %next_done, %next_seen : i1, i32
      }
      %expired = scalar.xori %reached, %true : i1'''

new = '''      // Bounded AND early-exiting: the bound lives in the condition region, so
      // the loop leaves on the iteration the peer is observed instead of
      // running the remainder out. The counted form this replaces had no
      // break, which made %limit a cost paid on every gate rather than a
      // deadline reached only when a peer failed to arrive.
      %final_i, %last = scf.while(%i = %c0 : index) -> (index, i32) {
        %under = index.cmp ult, %i, %limit : index
        %seen = view.atomic.load %slot[0] {ordering = acquire, scope = system} : view<1xi32> -> i32
        %delta = scalar.subi %seen, %target : i32
        %behind = scalar.cmpi slt, %delta, %zero32 : i32
        %more = scalar.andi %under, %behind : i1
        scf.condition %more, %i, %seen : i1, index, i32
      } do(%visited: index, %observed: i32) {
        %next = index.add %visited, %c1 : index
        scf.yield %next : index
      }
      // The counter only reaches the limit when the condition kept finding the
      // peer behind, so this is expiry and nothing else.
      %expired = index.cmp uge, %final_i, %limit : index'''

if src.count(old) != 1:
    raise SystemExit("await loop anchor matched " + str(src.count(old)) + " times, expected 1")
src = src.replace(old, new, 1)

# %false was introduced only as the counted loop's initial accumulator.
dead = "  %false = scalar.constant false : i1\n"
if src.count(dead) == 1 and "%false" not in src.replace(dead, "", 1):
    src = src.replace(dead, "", 1)
    print("removed now-unused %false constant")

open(path, "w").write(src)
print("patched kernel/peer_sync.loom (await exits early; limit is a deadline)")
