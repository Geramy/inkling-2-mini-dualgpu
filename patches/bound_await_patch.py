"""Bounds the peer await spin and gives it a diagnostic channel.

WHY THIS COMES BEFORE ANY PROTOCOL FIX. @inkling_peer_await spun on a system
scope atomic with no deadline. When the peer never raised, the kernel never
retired, the GPU watchdog reset the card, and every pending completion event
reported DEVICE_LOST - which surfaces as DATA_LOSS(15) on gpu.event_wait and
takes both models with it. So the old failure mode destroyed the evidence that
would explain it, and every attempt cost a device reset while telling us
nothing.

Bounded, the same situation produces a kernel that retires and a record of what
it was waiting for. That turns an unbounded wait into a diagnosable one, which
is the fourth unbounded wait in this project to become a permanent one.

THE DIAGNOSTIC LIVES IN SPACE THIS CARD ALREADY OWNS. Each slot is a 4096-byte
page and the protocol uses words 0 (PUBLISHED) and 1 (CONSUMED), so words 8..12
of THIS card's own page are free. On expiry the kernel records that it timed
out, which peer it was watching, which word, the last value it saw and the value
it wanted. A host-side read of the flag pool then distinguishes "the peer never
arrived" from "the peer arrived and the sense or wrap comparison is wrong" -
two different bugs that are indistinguishable today.

THE LIMIT IS A GUESS AND IS MEANT TO BE CALIBRATED. It has to be long enough
not to trip on a slow but healthy peer and short enough to retire before the
watchdog fires, and I have no measurement of either bound on this hardware. The
diagnostic is what makes it self-correcting: a spurious expiry records a last
seen value close to its target, whereas a genuine one records a value far from
it or unchanged from the initial state.
"""
import sys

root = sys.argv[1]
path = root + "/kernel/peer_sync.loom"
src = open(path).read()

old = '''func.def public inline @inkling_peer_await(%flags: buffer, %shard: index, %shards: index, %word: index, %target: i32) {
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %zero32 = scalar.constant 0 : i32
  %true = scalar.constant true : i1
  scf.for %peer = [%c0 to %shards step %c1] {
    %is_self = index.cmp eq, %peer, %shard : index
    %other = scalar.xori %is_self, %true : i1
    scf.if %other {
      %origin = func.call @inkling_peer_slot(%flags, %peer, %word) : (buffer, index, index) -> (offset)
      %slot = buffer.view %flags[%origin] : buffer -> view<1xi32>
      scf.while {
        %seen = view.atomic.load %slot[0] {ordering = acquire, scope = system} : view<1xi32> -> i32
        %delta = scalar.subi %seen, %target : i32
        %behind = scalar.cmpi slt, %delta, %zero32 : i32
        scf.condition %behind : i1
      } do {
        scf.yield
      }
    }
  }
  func.return
}'''

new = '''// Words 8..12 of a card's own slot page carry a timeout record. The protocol
// itself uses words 0 and 1, and a slot is a whole 4096-byte page, so these are
// free space this card already owns rather than new storage.
func.def public inline @inkling_peer_report(%flags: buffer, %shard: index, %word: index, %value: i32) {
  %origin = func.call @inkling_peer_slot(%flags, %shard, %word) : (buffer, index, index) -> (offset)
  %slot = buffer.view %flags[%origin] : buffer -> view<1xi32>
  view.atomic.store %value, %slot[0] {ordering = release, scope = system} : i32, view<1xi32>
  func.return
}

func.def public inline @inkling_peer_await(%flags: buffer, %shard: index, %shards: index, %word: index, %target: i32) {
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %zero32 = scalar.constant 0 : i32
  %one32 = scalar.constant 1 : i32
  %true = scalar.constant true : i1
  %false = scalar.constant false : i1
  // Bounded. See this file's header: the limit is a starting guess, and the
  // record written on expiry is what makes it calibratable.
  %limit = index.constant 16777216 : index
  %w_timeout = index.constant 8 : index
  %w_peer = index.constant 9 : index
  %w_word = index.constant 10 : index
  %w_seen = index.constant 11 : index
  %w_want = index.constant 12 : index
  scf.for %peer = [%c0 to %shards step %c1] {
    %is_self = index.cmp eq, %peer, %shard : index
    %other = scalar.xori %is_self, %true : i1
    scf.if %other {
      %origin = func.call @inkling_peer_slot(%flags, %peer, %word) : (buffer, index, index) -> (offset)
      %slot = buffer.view %flags[%origin] : buffer -> view<1xi32>
      // Once %reached is true the atomic load is skipped, so the remaining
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
      %expired = scalar.xori %reached, %true : i1
      scf.if %expired {
        %peer32 = index.cast %peer : index to i32
        %word32 = index.cast %word : index to i32
        func.call @inkling_peer_report(%flags, %shard, %w_peer, %peer32) : (buffer, index, index, i32)
        func.call @inkling_peer_report(%flags, %shard, %w_word, %word32) : (buffer, index, index, i32)
        func.call @inkling_peer_report(%flags, %shard, %w_seen, %last) : (buffer, index, index, i32)
        func.call @inkling_peer_report(%flags, %shard, %w_want, %target) : (buffer, index, index, i32)
        // Written last so a host reader that sees it knows the four fields
        // above are already settled.
        func.call @inkling_peer_report(%flags, %shard, %w_timeout, %one32) : (buffer, index, index, i32)
      }
    }
  }
  func.return
}'''

assert src.count(old) == 1, "await anchor matched %d times" % src.count(old)
open(path, "w").write(src.replace(old, new, 1))
print("patched kernel/peer_sync.loom (await bounded, timeout record in words 8..12)")
