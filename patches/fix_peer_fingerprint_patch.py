"""Makes the tensor-parallel reduce FAIL on a packet the shards disagree about,
instead of summing two different requests and emitting plausible text.

THE DEFECT, measured rather than argued (hrx-system-ld9.25). Row selection is a
per-model LRU over arrival order, run independently inside each shard's own
registration, and nothing binds a request to the same row index on every card.
Fire four prompts of four distinct token lengths together and the two shards
build different plans for the same step:

  shard 0  [row0 len=66] [row1 len=52] [row2 len=30] [row3 len=41]
  shard 1  [row0 len=30] [row1 len=41] [row2 len=66] [row3 len=52]

@inkling_peer_copy and @inkling_peer_accumulate index purely by packet
position - row_origin = row * hidden * 4 - so the reduce then sums row r of
card 0, holding one request, with row r of card 1, holding a different one.
Each card's partial is arithmetically CORRECT for the request IT placed in that
row, which is exactly why SKIP_REDUCE=1 shows degraded-but-unspliced output and
why no wrong-arithmetic candidate reproduces it. The result reads like a model
quality problem. That silence is what allowed six wrong diagnoses in one
session, and it is what this patch removes: the scheduler fix is a separate
issue, this one is the detector.

WHAT IS EXCHANGED. @inkling_prep_spans (dispatch/spans.loom:11-97) already
builds a per-step span table on device whose header word 0 is the live span
count and whose eight words a span are {first packed token, length, read slot
lo, read slot hi, write slot lo, write slot hi, causal position, resident row}.
Words 0, 1, 6 and 7 of that record are precisely the plan of record for which
request occupies which row: in the measurement above the two shards' tables
differ in exactly those words. Words 2..5 are DELIBERATELY EXCLUDED - they are
byte offsets into this card's own arena, derived from its own row table, so two
cards may hold the same request at the same row and still disagree there. A
digest including them would fire on every correct sharded run.

The digest folds one @random.philox4x32 term a span - the mixer already in the
tree at lib/vendor/random.loom:14, whose contract is explicitly that its
arithmetic wraps modulo 2^32 - over (first, length, position, row), and adds a
final term over (span count, live tokens). The fold is an ADDITION, so it is
independent of the order in which the spans are enumerated and sensitive only
to the SET of per-row tuples, which is the invariant the position-keyed reduce
actually needs. A separable sum would not do: summing each field independently
is invariant under permuting which row holds which span, which is the one
failure that has to be caught, so the row index has to go THROUGH the mixer
with the rest of the tuple rather than be added beside it.

WHERE IT RIDES. No new launches and no new storage. peer_sync.loom:70-74
already documents words 8..12 of a card's own 4096-byte flag page as free space
it owns, and @inkling_peer_report already writes a five-field record there; this
takes words 16..22 of the same page. The exchange rides the existing four-step
handshake inside @inkling_peer_gate, whose mode argument already serves all four
ordering points:

  mode 0  wait until every peer's CONSUMED reached my PUBLISHED
          + CLEAR this step's fault flag, before anything can set it
  mode 1  publish the digest, THEN raise my PUBLISHED
  mode 2  wait until every peer's PUBLISHED reached my PUBLISHED,
          THEN compare every peer's digest against mine
  mode 3  raise my CONSUMED

The ordering argument is the file header's own, reused: the single release store
that raises PUBLISHED publishes the digest words written before it, and the
acquire that observes a peer's PUBLISHED orders the read of the digest words it
wrote before raising it. And the reason a card cannot overwrite its digest while
a peer is still reading it is step 1 - the same step whose omission the header
calls out as silent corruption rather than a hang. A card reaches the next
reduce's mode 1 only after every peer's CONSUMED has caught up, and a peer
raises CONSUMED only after mode 2 has compared. So the digest words are
protected by exactly the window that protects the payload, and a patch that
published them anywhere other than inside that window would be the same bug the
header warns about.

WHAT FAILURE MEANS. Two words, because they have different lifetimes:

  word 18  STICKY fault code, never cleared: 1 await expiry, 2 digest
           mismatch, 3 span count mismatch. This is the host's record.
  word 22  THIS STEP's fault flag, cleared at mode 0 of every reduce point.
           @inkling_peer_accumulate reads it and writes a quiet NaN instead of
           the sum when it is set.

So a disagreeing step cannot produce plausible text - every row of the packet
becomes NaN and stays NaN through the norms and into the logits - while the
sticky record survives for a host reader. Poisoning rather than skipping the
accumulate is deliberate: skipping gives the SKIP_REDUCE=1 shape, which is
degraded-but-readable output, and readable output is what got misdiagnosed.
Poisoning only the faulting step rather than wedging the ring is also
deliberate: a card that stops raising CONSUMED hangs its peers, and a hang is
the failure mode this project has already spent ten hours misreading.

THE SECOND SILENCE, fixed here too. @inkling_peer_await TODAY writes its
five-field timeout record and then simply returns, so an expiry proceeds to read
a payload the peer never published. It now also sets both fault words, which
routes expiry into the same poison and the same host-visible record.

UNSHARDED RUNS ARE UNTOUCHED. The dispatch guards both reduce points on
inkling.shards (dispatch/layer.loom:132-133 defines %sharded, 186-188 and
222-224 guard the launches), so at one shard none of these launches is in the
instruction stream at all. Everything this patch adds to the kernel file lives
inside @inkling_peer_gate, @inkling_peer_accumulate and @inkling_peer_reduce,
which are reachable only from inside those two guards. The one addition outside
them is a registration-time check in prepare.loom, in the %gu_fits/%vocab_fits/
%kvh_fits style: it changes no config value and no declared extent, and at one
shard it is satisfied by the stub region it is measured against.
"""
import sys

program = sys.argv[1]
peer_path = program + "/kernel/peer_sync.loom"
layer_path = program + "/dispatch/layer.loom"
prepare_path = program + "/prepare.loom"

peer = open(peer_path).read()
layer = open(layer_path).read()
prepare = open(prepare_path).read()


def sub(text, old, new):
    if text.count(old) != 1:
        raise SystemExit("anchor %d/1:\n%s" % (text.count(old), old[:240]))
    return text.replace(old, new, 1)


# --------------------------------------------------------------------------
# kernel/peer_sync.loom
# --------------------------------------------------------------------------

# --- header: document the word map and why the exchange rides the handshake
peer = sub(peer,
"""// Both waits loop over every other slot rather than the ring successor. A
// successor-only wait is correct at two shards and silently wrong at four.
// The waits are sequential inside one dispatch, never concurrent: two atomic
// waiters resident on one device collapse exchange throughput by more than an
// order of magnitude and make it bimodal.
""",
"""// Both waits loop over every other slot rather than the ring successor. A
// successor-only wait is correct at two shards and silently wrong at four.
// The waits are sequential inside one dispatch, never concurrent: two atomic
// waiters resident on one device collapse exchange throughput by more than an
// order of magnitude and make it bimodal.
//
// NOTHING ABOVE CHECKS THAT THE TWO CARDS AGREE ABOUT THE PACKET. The protocol
// pairs this card's Nth reduce with the peer's Nth reduce by counter, and the
// payload kernels index purely by packet position, so correctness rests on both
// shards independently choosing the same row for the same request - which
// nothing in this program or in the host's admission path enforces. Row
// selection is a per-model LRU over arrival order inside each shard's own
// registration, and with several requests admitted together the two shards
// choose different permutations: four prompts of lengths 66/52/30/41 landed as
// rows 0/1/2/3 on one card and 2/3/0/1 on the other. Each card's partial is
// then correct for the request IT placed in that row, the sum is two different
// requests, and the output is spliced text that reads like a model quality
// problem. So the disagreement is checked here, where both plans are already
// addressable.
//
// A card's own 4096-byte slot carries that check. Words 0 and 1 are the
// protocol's; words 8..12 are the await's timeout record; this adds:
//
//   16  plan digest, republished at every reduce point
//   17  live span count, for a readable diagnostic
//   18  STICKY fault code, never cleared: 1 await expiry, 2 digest mismatch,
//       3 span count mismatch. Written last of its record and only once, so
//       the first fault is the one kept and a host reader that sees it knows
//       words 19..21 are settled.
//   19  the peer that disagreed
//   20  this card's digest at the fault
//   21  that peer's digest at the fault
//   22  THIS STEP's fault flag, cleared at mode 0 of every reduce point and
//       read by @inkling_peer_accumulate, which writes NaN instead of the sum
//       while it is set.
//
// THE DIGEST IS PUBLISHED INSIDE THE EXISTING WINDOW, and it has to be. The
// release store that raises PUBLISHED publishes the digest words written before
// it; the acquire that observes a peer's PUBLISHED orders the read of the digest
// words that peer wrote before raising it. And a card cannot overwrite its own
// digest while a peer is still reading it for the same reason it cannot
// overwrite its payload - step 1. Publishing the digest anywhere other than
// between step 1 and step 2b would be precisely the mirror-ordering mistake the
// paragraphs above describe.
//
// THE FAULT POISONS THE STEP RATHER THAN WEDGING THE RING. Not raising CONSUMED
// would hang every peer, and a hang is harder to read than a NaN; skipping the
// accumulate instead would give the SKIP_REDUCE=1 shape, which is
// degraded-but-readable output, and readable output is what gets misdiagnosed.
""")

# --- the mixer already in the tree, and the span capacity the table is sized by
peer = sub(peer,
"""config.decl @inkling.tokens : %value: index where [range(%value, 1, 2147483647)]
""",
"""config.decl @inkling.tokens : %value: index where [range(%value, 1, 2147483647)]

config.decl @inkling.spans : %value: index where [range(%value, 1, 2147483647)]

// The tree's own mixer, from lib/vendor/random.loom. Reused rather than
// reinvented: its contract already states that its arithmetic wraps modulo
// 2^32, which is what a digest needs and what a hand-rolled multiply would
// have had to argue for separately.
template.decl @random.philox4x32(%counter0: i32, %counter1: i32, %counter2: i32, %counter3: i32, %seed0: i32, %seed1: i32) -> (i32, i32, i32, i32)
""")

# --- a reader for a slot word, the mirror of @inkling_peer_report ------------
peer = sub(peer,
"""func.def public inline @inkling_peer_await(%flags: buffer, %shard: index, %shards: index, %word: index, %target: i32) {""",
"""// The mirror of the writer above. Acquire because the interesting case is a
// PEER's word, where this read is what the peer's release store orders; a
// card's own words are only ever written by itself, so the stronger ordering
// costs it nothing.
func.def public inline @inkling_peer_observe(%flags: buffer, %shard: index, %word: index) -> (i32) {
  %origin = func.call @inkling_peer_slot(%flags, %shard, %word) : (buffer, index, index) -> (offset)
  %slot = buffer.view %flags[%origin] : buffer -> view<1xi32>
  %value = view.atomic.load %slot[0] {ordering = acquire, scope = system} : view<1xi32> -> i32
  func.return %value : i32
}

// Records a fault once. The sticky code at word 18 is what a host reader looks
// at and the first fault is the cause, so a later one must not overwrite it;
// the per-step flag at word 22 is set unconditionally because the accumulate
// that must not run reads only that one. One lane runs this, so the read of
// word 18 and the store that follows it need no atomicity between them.
func.def public inline @inkling_peer_fault(%flags: buffer, %shard: index, %code: i32) {
  %zero32 = scalar.constant 0 : i32
  %one32 = scalar.constant 1 : i32
  %w_fault = index.constant 18 : index
  %w_step = index.constant 22 : index
  func.call @inkling_peer_report(%flags, %shard, %w_step, %one32) : (buffer, index, index, i32)
  %already = func.call @inkling_peer_observe(%flags, %shard, %w_fault) : (buffer, index, index) -> (i32)
  %first = scalar.cmpi eq, %already, %zero32 : i32
  scf.if %first {
    func.call @inkling_peer_report(%flags, %shard, %w_fault, %code) : (buffer, index, index, i32)
  }
  func.return
}

// This card's plan of record for this step, as one word. Reads the span table
// @inkling_prep_spans built: header word 0 is the live span count and word 1
// the live token count, then eight words a span at byte 16, of which 0 is the
// first packed token, 1 the length, 6 the causal position and 7 the resident
// row.
//
// WORDS 2..5 ARE EXCLUDED ON PURPOSE. They are read/write byte offsets into
// this card's own arena, derived from its own row table, so two cards holding
// the same request at the same row can legitimately disagree there. Folding
// them in would make this fire on every correct sharded run, which is a worse
// failure than the one it is meant to catch.
//
// The fold is an addition, so the digest depends on the SET of per-row tuples
// and not on the order the spans are enumerated in - which is the invariant a
// position-keyed reduce needs. Each tuple goes through the mixer WHOLE: summing
// the fields separately would be invariant under permuting which row holds
// which span, and that permutation is the entire defect.
//
// Cost is one lane over the live spans, which is the number of requests in the
// packet and not the number of tokens - at most eight in practice, bounded by
// inkling.spans, which prepare.loom caps at 256.
func.def public inline @inkling_peer_plan_digest(%spans: buffer) -> (i32, i32) {
  %origin = index.constant 0 : offset
  %table_origin = index.constant 16 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %zero32 = scalar.constant 0 : i32
  %seed0 = scalar.constant 1737075557 : i32
  %seed1 = scalar.constant -1253254570 : i32
  %capacity = config.get @inkling.spans : index
  // Read exactly as dispatch/spans.loom:120-121 reads it, with no memory-space
  // assumption: the span table is a buffer.alloca<global> that
  // @inkling_prep_spans writes earlier in this same step, so it is not
  // constant storage the way an uploaded epoch metadata buffer is.
  %header = buffer.view %spans[%origin] : buffer -> view<4xi32>
  %count_word = view.load %header[0] : view<4xi32> -> i32
  %tokens_word = view.load %header[1] : view<4xi32> -> i32
  %bounded_count = scalar.assume %count_word [range(%count_word, 0, 2147483646)] : i32
  %count_value = index.cast %bounded_count : i32 to index
  %live = index.min %count_value, %capacity : index
  %table = buffer.view %spans[%table_origin] : buffer -> view<[%capacity]x8xi32>
  %folded = scf.for %i = [%c0 to %live step %c1](%digest = %zero32 : i32) -> (i32) {
    %span = index.assume %i [range(%i, 0, 2147483646), lt(%i, %capacity)] : index
    %first = view.load %table[%span, 0] : view<[%capacity]x8xi32> -> i32
    %length = view.load %table[%span, 1] : view<[%capacity]x8xi32> -> i32
    %position = view.load %table[%span, 6] : view<[%capacity]x8xi32> -> i32
    %row = view.load %table[%span, 7] : view<[%capacity]x8xi32> -> i32
    %term, %unused1, %unused2, %unused3 = template.apply<@random.philox4x32>(%first, %length, %position, %row, %seed0, %seed1) : (i32, i32, i32, i32, i32, i32) -> (i32, i32, i32, i32)
    %next = scalar.addi %digest, %term : i32
    scf.yield %next : i32
  }
  // The header itself, so a packet that agrees span for span and disagrees
  // about how many spans or how many tokens it holds is caught too.
  %head, %hunused1, %hunused2, %hunused3 = template.apply<@random.philox4x32>(%count_word, %tokens_word, %zero32, %zero32, %seed0, %seed1) : (i32, i32, i32, i32, i32, i32) -> (i32, i32, i32, i32)
  %digest = scalar.addi %folded, %head : i32
  func.return %digest, %count_word : i32, i32
}

// Every peer's digest against this card's own, after step 3 has observed that
// peer's PUBLISHED with an acquire and therefore ordered these reads. Loops
// every other slot rather than the ring successor, for the reason the file
// header gives: a successor-only check is correct at two shards and silently
// wrong at four.
func.def public inline @inkling_peer_agree(%flags: buffer, %shard: index, %shards: index) {
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %true = scalar.constant true : i1
  %code_digest = scalar.constant 2 : i32
  %code_count = scalar.constant 3 : i32
  %w_digest = index.constant 16 : index
  %w_spans = index.constant 17 : index
  %w_peer = index.constant 19 : index
  %w_mine = index.constant 20 : index
  %w_theirs = index.constant 21 : index
  %mine = func.call @inkling_peer_observe(%flags, %shard, %w_digest) : (buffer, index, index) -> (i32)
  %mine_spans = func.call @inkling_peer_observe(%flags, %shard, %w_spans) : (buffer, index, index) -> (i32)
  scf.for %peer = [%c0 to %shards step %c1] {
    %is_self = index.cmp eq, %peer, %shard : index
    %other = scalar.xori %is_self, %true : i1
    scf.if %other {
      %theirs = func.call @inkling_peer_observe(%flags, %peer, %w_digest) : (buffer, index, index) -> (i32)
      %their_spans = func.call @inkling_peer_observe(%flags, %peer, %w_spans) : (buffer, index, index) -> (i32)
      %spans_same = scalar.cmpi eq, %their_spans, %mine_spans : i32
      %digest_same = scalar.cmpi eq, %theirs, %mine : i32
      %agree = scalar.andi %spans_same, %digest_same : i1
      %disagree = scalar.xori %agree, %true : i1
      scf.if %disagree {
        // A differing span count is its own code: it says the two hosts staged
        // different packets, where a differing digest at an equal count says
        // they staged the same requests into different rows.
        %code = scf.select %spans_same, %code_digest, %code_count : i32
        %peer32 = index.cast %peer : index to i32
        func.call @inkling_peer_report(%flags, %shard, %w_peer, %peer32) : (buffer, index, index, i32)
        func.call @inkling_peer_report(%flags, %shard, %w_mine, %mine) : (buffer, index, index, i32)
        func.call @inkling_peer_report(%flags, %shard, %w_theirs, %theirs) : (buffer, index, index, i32)
        func.call @inkling_peer_fault(%flags, %shard, %code) : (buffer, index, i32)
      }
    }
  }
  func.return
}

func.def public inline @inkling_peer_await(%flags: buffer, %shard: index, %shards: index, %word: index, %target: i32) {""")

# --- an expiry is a fault, not a note ---------------------------------------
peer = sub(peer,
"""        // Written last so a host reader that sees it knows the four fields
        // above are already settled.
        func.call @inkling_peer_report(%flags, %shard, %w_timeout, %one32) : (buffer, index, index, i32)""",
"""        // Written last so a host reader that sees it knows the four fields
        // above are already settled.
        func.call @inkling_peer_report(%flags, %shard, %w_timeout, %one32) : (buffer, index, index, i32)
        // AND the step fails. This return used to be the whole response to an
        // expiry, so a card whose peer never published went on to read a
        // payload that was never written and sum it as though it had been.
        // That is the same silence as a disagreeing plan and gets the same
        // treatment: the accumulate below writes NaN instead of the sum.
        %code_expiry = scalar.constant 1 : i32
        func.call @inkling_peer_fault(%flags, %shard, %code_expiry) : (buffer, index, i32)""")

# --- the gate carries the exchange, in the modes that already order it -------
peer = sub(peer,
"""kernel.def export("inkling_peer_gate") @inkling_peer_gate(%mode: index) {
  %c1 = index.constant 1 : index
  kernel.launch.config workgroups(%c1, %c1, %c1) workgroup_size(%c1, %c1, %c1) : index
} launch(%mode_in: index, %flags: buffer) {""",
"""kernel.def export("inkling_peer_gate") @inkling_peer_gate(%mode: index) {
  %c1 = index.constant 1 : index
  kernel.launch.config workgroups(%c1, %c1, %c1) workgroup_size(%c1, %c1, %c1) : index
} launch(%mode_in: index, %flags: buffer, %spans: buffer) {""")

peer = sub(peer,
"""  %one32 = scalar.constant 1 : i32
  %shard = config.get @inkling.shard : index
  %shards = config.get @inkling.shards : index
  %published_word = index.constant 0 : index
  %consumed_word = index.constant 1 : index""",
"""  %one32 = scalar.constant 1 : i32
  %zero32 = scalar.constant 0 : i32
  %shard = config.get @inkling.shard : index
  %shards = config.get @inkling.shards : index
  %published_word = index.constant 0 : index
  %consumed_word = index.constant 1 : index
  %step_word = index.constant 22 : index
  %digest_word = index.constant 16 : index
  %spans_word = index.constant 17 : index""")

peer = sub(peer,
"""  scf.if %is_wait_consumed {
    // My own count, which only this card writes, so a relaxed observation is
    // enough to learn the value to wait for.
    %target = view.atomic.load %mine[0] {ordering = relaxed, scope = system} : view<1xi32> -> i32
    func.call @inkling_peer_await(%flags, %shard, %shards, %consumed_word, %target) : (buffer, index, index, index, i32)
  }
  scf.if %is_raise_published {
    %previous = view.atomic.rmw<addi> %one32, %mine[0] {ordering = release, scope = system} : i32, view<1xi32> -> i32
  }
  scf.if %is_wait_published {
    %target = view.atomic.load %mine[0] {ordering = relaxed, scope = system} : view<1xi32> -> i32
    func.call @inkling_peer_await(%flags, %shard, %shards, %published_word, %target) : (buffer, index, index, index, i32)
  }""",
"""  scf.if %is_wait_consumed {
    // Cleared at the FIRST of the four steps, which is the only place it can
    // be: the await just below can itself fail, and so can step 3's, so a
    // clear anywhere later would erase the fault it is supposed to carry to
    // the accumulate. The sticky code at word 18 is never cleared.
    func.call @inkling_peer_report(%flags, %shard, %step_word, %zero32) : (buffer, index, index, i32)
    // My own count, which only this card writes, so a relaxed observation is
    // enough to learn the value to wait for.
    %target = view.atomic.load %mine[0] {ordering = relaxed, scope = system} : view<1xi32> -> i32
    func.call @inkling_peer_await(%flags, %shard, %shards, %consumed_word, %target) : (buffer, index, index, index, i32)
  }
  scf.if %is_raise_published {
    // Published BEFORE the release store that raises PUBLISHED, so that one
    // store advertises the digest and the partial together and a peer that has
    // observed the counter has observed both.
    %digest, %live_spans = func.call @inkling_peer_plan_digest(%spans) : (buffer) -> (i32, i32)
    func.call @inkling_peer_report(%flags, %shard, %digest_word, %digest) : (buffer, index, index, i32)
    func.call @inkling_peer_report(%flags, %shard, %spans_word, %live_spans) : (buffer, index, index, i32)
    %previous = view.atomic.rmw<addi> %one32, %mine[0] {ordering = release, scope = system} : i32, view<1xi32> -> i32
  }
  scf.if %is_wait_published {
    %target = view.atomic.load %mine[0] {ordering = relaxed, scope = system} : view<1xi32> -> i32
    func.call @inkling_peer_await(%flags, %shard, %shards, %published_word, %target) : (buffer, index, index, index, i32)
    // Only reachable with every peer's PUBLISHED observed through an acquire,
    // which is what orders these reads of the digest each peer wrote before
    // raising it. Compared here rather than in its own launch because this
    // kernel is already the step that establishes that ordering.
    func.call @inkling_peer_agree(%flags, %shard, %shards) : (buffer, index, index)
  }""")

# --- the accumulate refuses to sum a packet the cards disagree about ---------
peer = sub(peer,
"""} launch(%partial: buffer, %peer: buffer) {
  %c4 = index.constant 4 : offset
  %threads = index.constant 256 : index
  %hidden = config.get @inkling.hidden : index""",
"""} launch(%partial: buffer, %peer: buffer, %flags: buffer) {
  %c4 = index.constant 4 : offset
  %threads = index.constant 256 : index
  %hidden = config.get @inkling.hidden : index
  %shard = config.get @inkling.shard : index
  %step_word = index.constant 22 : index
  %zero32 = scalar.constant 0 : i32
  // This step's verdict, written by the gate's step 3 or by an await expiry.
  //
  // An ORDINARY load, not the acquire that @inkling_peer_observe uses for a
  // peer's word, and that is the whole point: this is this card's own word,
  // written by this card's own earlier launch, and the launch boundary this
  // file's header relies on for the copy/raise split is what orders it. The
  // acquire form would be an atomic system-scope load issued by every one of
  // the 256 lanes of every workgroup at both reduce points of all 48 visits,
  // which is a measurable cost for a value that is uniform and already
  // ordered. Address is uniform across the launch, so this folds to one
  // scalar load.
  %verdict_origin = func.call @inkling_peer_slot(%flags, %shard, %step_word) : (buffer, index, index) -> (offset)
  %verdict_slot = buffer.view %flags[%verdict_origin] : buffer -> view<1xi32>
  %verdict = view.load %verdict_slot[0] : view<1xi32> -> i32
  %faulted = scalar.cmpi ne, %verdict, %zero32 : i32
  // A quiet NaN, 0x7FC00000. The point is that it cannot be mistaken for a
  // model quality problem: it survives the norms, reaches the logits, and
  // leaves nothing plausible for the sampler to draw from.
  %nan_bits = scalar.constant 2143289344 : i32
  %nan = scalar.bitcast %nan_bits : i32 to f32""")

peer = sub(peer,
"""    %sum = scalar.addf %a, %b : f32
    view.store %sum, %mine[0] : f32, view<1xf32>""",
"""    %sum = scalar.addf %a, %b : f32
    // The whole purpose of this patch is this select. Summing row r of this
    // card with row r of a peer that put a different request there is
    // arithmetically fine and semantically garbage, and garbage that reads
    // well is what cost six diagnoses.
    %value = scf.select %faulted, %nan, %sum : f32
    view.store %value, %mine[0] : f32, view<1xf32>""")

# --- the reduce passes the span table through -------------------------------
peer = sub(peer,
"""// %peer_in is ordinal 1, where this card reads theirs. %flags is ordinal 2.
command.def public target(@inkling_execution) @inkling_peer_reduce() launch(%partial: buffer, %peer_out: buffer, %peer_in: buffer, %flags: buffer) {""",
"""// %peer_in is ordinal 1, where this card reads theirs. %flags is ordinal 2.
// %spans is the dispatch's span_table, this step's plan of record, from which
// the gate derives the digest the cards compare.
command.def public target(@inkling_execution) @inkling_peer_reduce() launch(%partial: buffer, %peer_out: buffer, %peer_in: buffer, %flags: buffer, %spans: buffer) {""")

peer = sub(peer,
"""  kernel.launch @inkling_peer_gate[%wait_consumed](%wait_consumed, %flags) : [index](index, buffer)
  kernel.launch @inkling_peer_copy[%cap](%partial, %peer_out) : [index](buffer, buffer)
  kernel.launch @inkling_peer_gate[%raise_published](%raise_published, %flags) : [index](index, buffer)
  kernel.launch @inkling_peer_gate[%wait_published](%wait_published, %flags) : [index](index, buffer)
  kernel.launch @inkling_peer_accumulate[%cap](%partial, %peer_in) : [index](buffer, buffer)
  kernel.launch @inkling_peer_gate[%raise_consumed](%raise_consumed, %flags) : [index](index, buffer)""",
"""  // Still six launches. The digest is published and compared inside the gates
  // that already establish the ordering it needs, so the exchange costs no
  // launch of its own.
  kernel.launch @inkling_peer_gate[%wait_consumed](%wait_consumed, %flags, %spans) : [index](index, buffer, buffer)
  kernel.launch @inkling_peer_copy[%cap](%partial, %peer_out) : [index](buffer, buffer)
  kernel.launch @inkling_peer_gate[%raise_published](%raise_published, %flags, %spans) : [index](index, buffer, buffer)
  kernel.launch @inkling_peer_gate[%wait_published](%wait_published, %flags, %spans) : [index](index, buffer, buffer)
  kernel.launch @inkling_peer_accumulate[%cap](%partial, %peer_in, %flags) : [index](buffer, buffer, buffer)
  kernel.launch @inkling_peer_gate[%raise_consumed](%raise_consumed, %flags, %spans) : [index](index, buffer, buffer)""")

# --------------------------------------------------------------------------
# dispatch/layer.loom - the declaration and both guarded launches
# --------------------------------------------------------------------------

layer = sub(layer,
"""command.decl @inkling_peer_reduce() launch(%partial: buffer, %peer_out: buffer, %peer_in: buffer, %flags: buffer)""",
"""command.decl @inkling_peer_reduce() launch(%partial: buffer, %peer_out: buffer, %peer_in: buffer, %flags: buffer, %spans: buffer)""")

layer = sub(layer,
"""    scf.if %sharded {
    command.launch @inkling_peer_reduce(%ob, %peer_out, %peer_in, %flags) : (buffer, buffer, buffer, buffer)
    }""",
"""    scf.if %sharded {
    command.launch @inkling_peer_reduce(%ob, %peer_out, %peer_in, %flags, %span_table) : (buffer, buffer, buffer, buffer, buffer)
    }""")

layer = sub(layer,
"""    scf.if %sharded {
    command.launch @inkling_peer_reduce(%y, %peer_out, %peer_in, %flags) : (buffer, buffer, buffer, buffer)
    }""",
"""    scf.if %sharded {
    command.launch @inkling_peer_reduce(%y, %peer_out, %peer_in, %flags, %span_table) : (buffer, buffer, buffer, buffer, buffer)
    }""")

# --------------------------------------------------------------------------
# prepare.loom - the registration invariant, in the %gu_fits style
# --------------------------------------------------------------------------

prepare = sub(prepare,
"""  %flag_alignment = scf.select %sharded, %flag_page, %region_alignment : i64
  %published = func.call @storage(%region_bytes, %region_alignment) : (i64, i64) -> (i32)""",
"""  %flag_alignment = scf.select %sharded, %flag_page, %region_alignment : i64
  // THE DETECTOR for the reduce's own slot layout. A slot is one page and the
  // reduce writes words 0, 1, 8..12 and now 16..22 of this card's own slot, so
  // the highest word it writes has to lie inside a page. Checked here because
  // this is where the page stride is chosen, and for the same reason as
  // %gu_fits and %vocab_fits above: nothing downstream can see the fault. A
  // narrower page would silently move this card's fingerprint into the next
  // card's slot, and the first symptom would be a mismatch report naming a
  // peer that never disagreed - a detector reporting itself.
  %flag_last_word = scalar.constant 22 : i64
  %flag_word_bytes = scalar.constant 4 : i64
  %flag_word_reach = scalar.addi %flag_last_word, %c1_i64 : i64
  %flag_word_bound = scalar.muli %flag_word_reach, %flag_word_bytes : i64
  %flag_words_fit = scalar.cmpi ule, %flag_word_bound, %flag_page : i64
  %flag_words32 = scalar.extui %flag_words_fit : i1 to i32
  %flag_words_error = buffer.constant utf8("the peer reduce writes a slot word past the end of one flag page, so a card would publish its plan fingerprint into another card's slot") : buffer
  func.call @require(%flag_words32, %flag_words_error) : (i32, buffer)
  %published = func.call @storage(%region_bytes, %region_alignment) : (i64, i64) -> (i32)""")

open(peer_path, "w").write(peer)
open(layer_path, "w").write(layer)
open(prepare_path, "w").write(prepare)
print("patched kernel/peer_sync.loom, dispatch/layer.loom, prepare.loom "
      "(the reduce now exchanges a per-row plan digest and refuses to sum a "
      "packet the shards disagree about)")
