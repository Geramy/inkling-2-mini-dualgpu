"""Threads the three declared peer roots from the control program into the visit.

The control program fetches them by ordinal and passes them to the stage
unconditionally, at every shard count. Deciding whether to USE them belongs to
the dispatch, which already has inkling.shards through stage config - so the
control program needs to know nothing about sharding and no new channel into it
is required. At one shard the roots are 256-byte stubs and the dispatch's reduce
is guarded off, so they are never read.
"""
import sys

root = sys.argv[1]


def patch(rel, edits):
    path = root + "/" + rel
    src = open(path).read()
    for old, new in edits:
        if src.count(old) != 1:
            raise SystemExit("%s: anchor %d/1:\n%s" % (rel, src.count(old), old[:200]))
        src = src.replace(old, new, 1)
    open(path, "w").write(src)
    print("patched %s" % rel)


# --- epoch.loom: fetch the roots and widen the stage call -------------------
patch("lib/vendor/epoch.loom", [
    # @epoch_once dispatches the same inkling_model stage for the non-drafting
    # target path, so it widens too. A stage's binding count is a property of
    # the stage rather than of the call site, so a call left at the old arity
    # fails validation with "stage does not match the token runner bindings"
    # even though it type-checks perfectly well on its own.
    ('''    %target_stage = scalar.addi %shape, %target_first : i32
    %completion = func.call @execute_6(%target_stage, %residual, %metadata, %origins, %state, %tokens, %outputs) : (i32, hal.buffer, hal.buffer, hal.buffer, hal.buffer, hal.buffer, hal.buffer) -> (i64)''',
     '''    %target_stage = scalar.addi %shape, %target_first : i32
    %target_published_ordinal = scalar.constant 0 : i32
    %target_adopted_ordinal = scalar.constant 1 : i32
    %target_flags_ordinal = scalar.constant 2 : i32
    %target_published = func.call @buffer(%target_published_ordinal) : (i32) -> (hal.buffer)
    %target_adopted = func.call @buffer(%target_adopted_ordinal) : (i32) -> (hal.buffer)
    %target_flags = func.call @buffer(%target_flags_ordinal) : (i32) -> (hal.buffer)
    %completion = func.call @execute_9(%target_stage, %residual, %metadata, %origins, %state, %tokens, %outputs, %target_published, %target_adopted, %target_flags) : (i32, hal.buffer, hal.buffer, hal.buffer, hal.buffer, hal.buffer, hal.buffer, hal.buffer, hal.buffer, hal.buffer) -> (i64)
    %completion_target_done = scalar.constant 0 : i32'''),
    ('''func.decl import("runner") @execute_7(%stage: i32, %b0: hal.buffer, %b1: hal.buffer, %b2: hal.buffer, %b3: hal.buffer, %b4: hal.buffer, %b5: hal.buffer, %b6: hal.buffer) -> (i64)''',
     '''func.decl import("runner") @execute_7(%stage: i32, %b0: hal.buffer, %b1: hal.buffer, %b2: hal.buffer, %b3: hal.buffer, %b4: hal.buffer, %b5: hal.buffer, %b6: hal.buffer) -> (i64)

// Every slot is spelled hal.buffer, uniformly. The runner's execute_N export
// is checked as a whole callable type, so a signature mixing hal.buffer with
// ptr<@HalBuffer> is rejected as incompatible even though both spellings are
// individually legal and denote the same imported type. The storage import is
// declared to return hal.buffer for the same reason, which also removes the
// ref.borrow and ref.release pair the symbol form would have required.
func.decl import("runner") @execute_9(%stage: i32, %b0: hal.buffer, %b1: hal.buffer, %b2: hal.buffer, %b3: hal.buffer, %b4: hal.buffer, %b5: hal.buffer, %b6: hal.buffer, %b7: hal.buffer, %b8: hal.buffer) -> (i64)

// The model's own declared storage roots, by cold declaration ordinal: 0 is
// this card's published partial, 1 the peer's, 2 the ordering reservation.
// The model's declared storage roots resolve through a capability the service
// links unconditionally, so this import is valid even at one shard where the
// model declares no roots at all and every ordinal is rejected at call time.
func.decl import("storage") @buffer(%ordinal: i32) -> (hal.buffer)'''),
    ('''  %completion = func.call @execute_6(%stage, %residual, %control, %gdn, %attention, %tokens, %progress) : (i32, hal.buffer, hal.buffer, hal.buffer, hal.buffer, hal.buffer, hal.buffer) -> (i64)''',
     '''  // The three peer roots are passed at every shard count; the dispatch decides
  // whether to use them from inkling.shards, which it already has.
  //
  // A stage's binding count is a property of the STAGE, not of a call site, so
  // every call dispatching this stage must use the same arity. @epoch_once's
  // non-drafting target path is the other one; leaving either behind fails
  // validation with "stage does not match the token runner bindings" even
  // though it type-checks in isolation.
  %published_ordinal = scalar.constant 0 : i32
  %adopted_ordinal = scalar.constant 1 : i32
  %flags_ordinal = scalar.constant 2 : i32
  %published = func.call @buffer(%published_ordinal) : (i32) -> (hal.buffer)
  %adopted = func.call @buffer(%adopted_ordinal) : (i32) -> (hal.buffer)
  %flags = func.call @buffer(%flags_ordinal) : (i32) -> (hal.buffer)
  %completion = func.call @execute_9(%stage, %residual, %control, %gdn, %attention, %tokens, %progress, %published, %adopted, %flags) : (i32, hal.buffer, hal.buffer, hal.buffer, hal.buffer, hal.buffer, hal.buffer, hal.buffer, hal.buffer, hal.buffer) -> (i64)
  %completion_step_done = scalar.constant 0 : i32'''),
])

# --- model.loom: the entry and its visit launches gain the three buffers ----
VISIT_ARGS = "%parameters, %span_table, %token_map, %metadata, %origins, %arena, %cur, %blocks, %bank, %x, %xn, %small, %q, %k, %v, %r, %gate, %ab, %ob, %y, %residual"
VISIT_TYPES = "buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer"

edits = [
    ('''command.decl @inkling_visit(%layer: index, %visit: index, %pass: index) launch(%parameters: buffer, %span_table: buffer, %token_map: buffer, %metadata: buffer, %origins: buffer, %arena: buffer, %cur: buffer, %blocks: buffer, %bank: buffer, %x: buffer, %xn: buffer, %small: buffer, %q: buffer, %k: buffer, %v: buffer, %r: buffer, %gate: buffer, %ab: buffer, %ob: buffer, %y: buffer, %residual: buffer)''',
     '''command.decl @inkling_visit(%layer: index, %visit: index, %pass: index) launch(%parameters: buffer, %span_table: buffer, %token_map: buffer, %metadata: buffer, %origins: buffer, %arena: buffer, %cur: buffer, %blocks: buffer, %bank: buffer, %x: buffer, %xn: buffer, %small: buffer, %q: buffer, %k: buffer, %v: buffer, %r: buffer, %gate: buffer, %ab: buffer, %ob: buffer, %y: buffer, %residual: buffer, %peer_out: buffer, %peer_in: buffer, %flags: buffer)'''),
    ('''command.def public target(@inkling_execution) @inkling_model() launch(%parameters: buffer, %residual: buffer, %metadata: buffer, %origins: buffer, %arena: buffer, %tokens: buffer, %outputs: buffer) {''',
     '''command.def public target(@inkling_execution) @inkling_model() launch(%parameters: buffer, %residual: buffer, %metadata: buffer, %origins: buffer, %arena: buffer, %tokens: buffer, %outputs: buffer, %peer_out: buffer, %peer_in: buffer, %flags: buffer) {'''),
]
# three visit launch sites, all identical in their argument list
src = open(root + "/dispatch/model.loom").read()
launch_old = "(%s) : [index, index, index](%s)" % (VISIT_ARGS, VISIT_TYPES)
launch_new = "(%s, %%peer_out, %%peer_in, %%flags) : [index, index, index](%s, buffer, buffer, buffer)" % (VISIT_ARGS, VISIT_TYPES)
count = src.count(launch_old)
if count != 3:
    raise SystemExit("model.loom: %d visit launch sites, expected 3" % count)
src = src.replace(launch_old, launch_new, 3)
open(root + "/dispatch/model.loom", "w").write(src)
patch("dispatch/model.loom", edits)

# --- layer.loom: the visit definition gains them ---------------------------
patch("dispatch/layer.loom", [
    ('''command.def public @inkling_visit(%layer: index, %visit: index, %pass: index) launch(%parameters: buffer, %span_table: buffer, %token_map: buffer, %metadata: buffer, %origins: buffer, %arena: buffer, %cur: buffer, %blocks: buffer, %bank: buffer, %x: buffer, %xn: buffer, %small: buffer, %q: buffer, %k: buffer, %v: buffer, %r: buffer, %gate: buffer, %ab: buffer, %ob: buffer, %y: buffer, %residual: buffer) {''',
     '''command.def public @inkling_visit(%layer: index, %visit: index, %pass: index) launch(%parameters: buffer, %span_table: buffer, %token_map: buffer, %metadata: buffer, %origins: buffer, %arena: buffer, %cur: buffer, %blocks: buffer, %bank: buffer, %x: buffer, %xn: buffer, %small: buffer, %q: buffer, %k: buffer, %v: buffer, %r: buffer, %gate: buffer, %ab: buffer, %ob: buffer, %y: buffer, %residual: buffer, %peer_out: buffer, %peer_in: buffer, %flags: buffer) {'''),
])
print("done")
