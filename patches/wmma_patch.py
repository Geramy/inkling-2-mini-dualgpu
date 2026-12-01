"""Splits the prefill expert down projection by K block.

ONLY the reduce-side kernel needs splitting for correctness, and this is the
general rule rather than a convenience here:

  gate_up unsplit  -> act holds every one of the 1152 expert channels on every
                      card; down, reading only its own blocks, still sums over a
                      disjoint subset, so the partials still add to the whole.
                      Redundant compute, correct arithmetic.
  down unsplit     -> every card sums over ALL 1152 channels and produces the
                      COMPLETE result, so the reduce adds two complete results
                      and doubles the feed-forward contribution. Wrong.

So splitting the column-side kernel is an optimisation and splitting the
reduce-side kernel is a correctness obligation. The decode path splits both
because there the compute saving is the point; the prefill path splits only
down, which is why `gate_up_wmma` is untouched.

That also avoids a real obstacle. `gate_up_wmma` launches 18 workgroups of 128
output rows over the 2304 gate-and-up rows, so a workgroup spans two 64-channel
blocks and maps to the gate half for the first nine and the up half for the
last nine. A card owning nine blocks therefore does not align to those
workgroups at all - 9 is odd - and splitting it would mean masking rows inside
the WMMA tile logic. `down_wmma` needs none of that: its K loop already steps
one 64-channel block at a time, 18 iterations, so the slice is a loop bound.
"""
import sys

p = sys.argv[1] + "/kernel/experts/down_wmma.loom"
s = open(p).read()

DECLS = '''config.decl @inkling.expert_block_first : %value: index where [range(%value, 0, 17)]

config.decl @inkling.expert_block_count : %value: index where [range(%value, 1, 18)]

'''

old_head = 'kernel.def export("inkling_experts_down_wmma") @inkling_experts_down_wmma(%n: index) {'
if s.count(old_head) != 1:
    raise SystemExit("head anchor %d/1" % s.count(old_head))
s = s.replace(old_head, DECLS + old_head, 1)

# This card's K blocks, defined once before either accumulation loop.
old_ids = '''  %rec_raw = kernel.workgroup.id<y> : index
  %gx = kernel.workgroup.id<x> : index'''
new_ids = '''  %rec_raw = kernel.workgroup.id<y> : index
  %gx = kernel.workgroup.id<x> : index
  // This card's blocks of the 1152 expert channels. The loops below already
  // step one 64-value block at a time, so the slice is a pair of bounds.
  %block_first = config.get @inkling.expert_block_first : index
  %block_count = config.get @inkling.expert_block_count : index
  %block_end = index.add %block_first, %block_count : index'''
if s.count(old_ids) != 1:
    raise SystemExit("ids anchor %d/1" % s.count(old_ids))
s = s.replace(old_ids, new_ids, 1)

# Both accumulation loops - the pipelined fast path and the staged generic one.
old_loop = 'scf.for %kb = [%c0 to %c18 step %c1]'
count = s.count(old_loop)
if count != 2:
    raise SystemExit("loop anchor %d/2" % count)
s = s.replace(old_loop, 'scf.for %kb = [%block_first to %block_end step %c1]', 2)

open(p, "w").write(s)
print("patched kernel/experts/down_wmma.loom (K block slice, both loops)")
