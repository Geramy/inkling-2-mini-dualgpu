"""Declares the third peer root: the whole cross-card flag reservation."""
import sys

p = sys.argv[1] + "/prepare.loom"
s = open(p).read()

old = '''  %sharded = scalar.cmpi ugt, %shards, %c1_i64 : i64
  scf.if %sharded {
    %lane_bytes = scalar.constant 9216 : i64
    %region_bytes = scalar.muli %packet_capacity, %lane_bytes : i64
    %region_alignment = scalar.constant 256 : i64
    %published = func.call @storage(%region_bytes, %region_alignment) : (i64, i64) -> (i32)
    %adopted = func.call @storage(%region_bytes, %region_alignment) : (i64, i64) -> (i32)
  }
'''

new = '''  // Ordinal 2 is the whole cross-card ordering reservation, one 4096 byte page
  // a shard, adopted at offset 0, so slot i begins at i * 4096. One root rather
  // than a pair keeps the declaration independent of the shard count and leaves
  // the ring direction with this program, which derives both slot offsets from
  // the identity it already receives. A card writes only its own slot and reads
  // only the slots it needs; that is a convention of this program, not a
  // restriction the binding enforces, since a page is wider than the word.
  //
  // The ordering word is a monotonic i32 counter, zero on every slot when the
  // hosting service primes the reservation before admitting traffic. At each
  // reduce a card publishes its partial, raises its own counter with a release
  // store at system scope, then waits on the peer's counter with an acquire
  // load until the peer has reached at least the same count, and only then
  // reads the peer's partial. Both cards run the same reduce points in the same
  // order, so matching counters mean both partials are published. The wait
  // compares the signed difference rather than the values, so it stays correct
  // across the counter's wrap. This program never primes the slots: a store of
  // its own is ordered within a card but not against a peer that has not primed
  // yet, so priming belongs to the service, once, on every card.
  // All three are declared at EVERY shard count, with stub extents at one.
  // That is forced rather than chosen. The control program reaches these roots
  // through import("storage") @buffer, which resolves at LINK time, and
  // serve/service/text/control.c:146 only constructs the storage module when
  // declared_storage.count is non-zero - so with no declarations the import is
  // unresolved at one shard and the program fails to link. Guarding the CALL
  // behind a shard test cannot help, because an unresolved import fails whether
  // or not it is reached, and runtime/program/preparation.c:766 rejects a
  // zero-byte declaration, so a minimum extent is the only option left.
  //
  // At one shard nothing reads them: the reduce is guarded inside the dispatch
  // on inkling.shards, so its launches are not in the instruction stream at all
  // rather than merely operating on small buffers.
  //
  // All three are declared at EVERY shard count, with stub extents at one.
  // Two separate reasons force that, and the second one is easy to miss:
  //
  // 1. import("storage") @buffer resolves at LINK time. The service now links
  //    that capability unconditionally, so this reason alone no longer bites -
  //    but it did, and it is why the capability must stay linked.
  // 2. The CALL still fails. The control program fetches all three ordinals on
  //    every step, before it knows or cares whether this card is sharded, and
  //    @buffer(ordinal) rejects every ordinal against an empty root table with
  //    "storage ordinal exceeds declared capacity". Linking the capability
  //    makes the import valid; it does not make the call succeed.
  //
  // The fetch is unconditional because the control program has no way to learn
  // the shard count: stage config belongs to the dispatch, and the ten-word
  // control state is fully used by lib/vendor/epoch.loom. Deciding in the
  // dispatch is right - that is where inkling.shards already is - but the
  // FETCH has to happen before that decision, so the roots must exist.
  //
  // runtime/program/preparation.c:766 rejects a zero-byte declaration, so the
  // minimum is a stub rather than nothing. At one shard nothing READS them: the
  // reduce is guarded on inkling.shards inside the dispatch, so its launches
  // are absent from the recorded command entirely.
  //
  // The ten-word control state is NOT the channel for any of this: all ten
  // words are read by lib/vendor/epoch.loom, and words 3 through 9 are dead
  // only because this model rejects drafting. "Currently unused" is not "free",
  // so none was taken. The dispatch reads inkling.shards from stage config
  // instead, which is where the information already is.
  %sharded = scalar.cmpi ugt, %shards, %c1_i64 : i64
  %stub_bytes = scalar.constant 256 : i64
  %lane_bytes = scalar.constant 9216 : i64
  %full_region = scalar.muli %packet_capacity, %lane_bytes : i64
  %region_bytes = scf.select %sharded, %full_region, %stub_bytes : i64
  %region_alignment = scalar.constant 256 : i64
  %flag_page = scalar.constant 4096 : i64
  %full_flags = scalar.muli %shards, %flag_page : i64
  %flag_bytes = scf.select %sharded, %full_flags, %stub_bytes : i64
  %flag_alignment = scf.select %sharded, %flag_page, %region_alignment : i64
  %published = func.call @storage(%region_bytes, %region_alignment) : (i64, i64) -> (i32)
  %adopted = func.call @storage(%region_bytes, %region_alignment) : (i64, i64) -> (i32)
  %flags = func.call @storage(%flag_bytes, %flag_alignment) : (i64, i64) -> (i32)
'''

if s.count(old) != 1:
    raise SystemExit("anchor %d/1" % s.count(old))
open(p, "w").write(s.replace(old, new, 1))
print("patched prepare.loom (ordinal 2)")
