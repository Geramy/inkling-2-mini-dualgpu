"""Places the two per-visit reduce points.

A visit reduces twice: once after the attention output projection, whose column
split leaves each card holding a full-width partial sum of the attention output,
and once after the expert down projection, whose K split leaves the same shape.
Both partials are full hidden width on every card regardless of how the split
divided, so one region and one protocol serve both.

Both are guarded on inkling.shards, which this dispatch already receives as
stage config. At one shard neither is in the instruction stream, which is why
the single-shard digest is unaffected by their existence rather than merely
unaffected by their arithmetic.
"""
import sys

p = sys.argv[1] + "/dispatch/layer.loom"
s = open(p).read()


def sub(old, new):
    global s
    if s.count(old) != 1:
        raise SystemExit("anchor %d/1:\n%s" % (s.count(old), old[:220]))
    s = s.replace(old, new, 1)


sub('''config.decl @inkling.capture_id : %value: index where [range(%value, 0, 1024)]''',
    '''config.decl @inkling.shards : %value: index where [range(%value, 1, 8)]

config.decl @inkling.capture_id : %value: index where [range(%value, 0, 1024)]

// One cross-card reduce: publish this card's partial, wait for the peers,
// accumulate theirs. Defined in program/kernel/peer_sync.loom.
command.decl @inkling_peer_reduce() launch(%partial: buffer, %peer_out: buffer, %peer_in: buffer, %flags: buffer)''')

sub('''  %stop = config.get @inkling.stop_after : index
  command.serial {''',
    '''  %stop = config.get @inkling.stop_after : index
  // Whether this card is one of several. At one shard both reduce points below
  // are absent from the recorded command rather than present and inert.
  %shards = config.get @inkling.shards : index
  %sharded = index.cmp ugt, %shards, %k1 : index
  command.serial {''')

# --- reduce point one: the attention output projection's partial ------------
sub('''    command.launch @inkling_hook_oproj[%layer, %visit, %pass](%parameters, %span_table, %token_map, %metadata, %origins, %arena, %cur, %blocks, %bank, %x, %xn, %small, %q, %k, %v, %r, %gate, %ab, %ob, %y) : [index, index, index](buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer)
    command.launch @inkling_capture_point[%k17, %visit, %k2304, %k21784, %k0](%metadata, %ob, %residual) : [index, index, index, index, index](buffer, buffer, buffer)''',
    '''    command.launch @inkling_hook_oproj[%layer, %visit, %pass](%parameters, %span_table, %token_map, %metadata, %origins, %arena, %cur, %blocks, %bank, %x, %xn, %small, %q, %k, %v, %r, %gate, %ab, %ob, %y) : [index, index, index](buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer)
    // The output projection contracted only this card's columns of the
    // attention output, so %ob holds a full-width PARTIAL SUM rather than a
    // slice. Summing the cards' partials completes it.
    scf.if %sharded {
    command.launch @inkling_peer_reduce(%ob, %peer_out, %peer_in, %flags) : (buffer, buffer, buffer, buffer)
    }
    command.launch @inkling_capture_point[%k17, %visit, %k2304, %k21784, %k0](%metadata, %ob, %residual) : [index, index, index, index, index](buffer, buffer, buffer)''')

# --- reduce point two: the expert output's partial --------------------------
sub('''    command.launch @inkling_hook_experts[%layer, %visit, %pass](%parameters, %span_table, %token_map, %metadata, %origins, %arena, %cur, %blocks, %bank, %x, %xn, %small, %q, %k, %v, %r, %gate, %ab, %ob, %y) : [index, index, index](buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer)
    command.launch @inkling_capture_point[%k18, %visit, %k2304, %k28824, %k0](%metadata, %y, %residual) : [index, index, index, index, index](buffer, buffer, buffer)''',
    '''    command.launch @inkling_hook_experts[%layer, %visit, %pass](%parameters, %span_table, %token_map, %metadata, %origins, %arena, %cur, %blocks, %bank, %x, %xn, %small, %q, %k, %v, %r, %gate, %ab, %ob, %y) : [index, index, index](buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer)
    // The expert down projection contracted only this card's blocks of the
    // 1152 expert channels, so %y is likewise a full-width partial sum. This is
    // the reduce point the single-row combine was un-fused to create.
    scf.if %sharded {
    command.launch @inkling_peer_reduce(%y, %peer_out, %peer_in, %flags) : (buffer, buffer, buffer, buffer)
    }
    command.launch @inkling_capture_point[%k18, %visit, %k2304, %k28824, %k0](%metadata, %y, %residual) : [index, index, index, index, index](buffer, buffer, buffer)''')

open(p, "w").write(s)
print("patched dispatch/layer.loom (two reduce points)")
