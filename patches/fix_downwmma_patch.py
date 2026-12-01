"""Fixes the NVFP4 software pipeline in the expert down projection.

The K loop was narrowed to [expert_block_first, expert_block_end) but its
preload and its prefetch clamp still name block 0 and the model's 18 blocks, so
the pipeline is shifted by expert_block_first on every card whose first block is
not zero. Card 0 is correct because its first block IS zero, which is also why
no single-shard run can see this: at one shard first=0 and end=18, and both
forms below produce the same values, so the byte-identity gate passes either
way.

Only reached when the expert hook takes its %wide arm (inkling.tokens >= 48,
hooks_experts.loom:109) and only for NVFP4 layers (visit.loom:23, layers < 20).
A card whose first block is not zero otherwise contracts K blocks it does not
own against activation lanes its own gate_up never wrote.
"""
import sys

path = sys.argv[1] + "/kernel/experts/down_wmma.loom"
src = open(path).read()


def sub(old, new):
    global src
    if src.count(old) != 1:
        raise SystemExit("anchor %d/1:\n%s" % (src.count(old), old[:240]))
    src = src.replace(old, new, 1)


sub(
"""      %pr0, %pr1, %pr2, %pr3, %pr4, %pr5, %pr6, %pr7, %pr8 = func.call @inkling_experts_w_raw(%w, %w_byte, %c72, %c0) : (buffer, offset, index, index) -> (i32, i32, i32, i32, i32, i32, i32, i32, i32)
      %pxl = func.call @inkling_experts_x_load(%act, %routes, %c1152, %xroute, %c0, %xpart) : (buffer, index, index, index, index, index) -> (vector<16xf16>)
      %pxh = func.call @inkling_experts_x_load(%act, %routes, %c1152, %xroute_hi, %c0, %xpart) : (buffer, index, index, index, index, index) -> (vector<16xf16>)""",
"""      // The preload must be THIS CARD'S FIRST BLOCK, not block zero. The loop
      // below runs [block_first, block_end) and consumes the carried words for
      // iteration %kb, so a preload of block 0 shifts every iteration by
      // block_first: the card then contracts blocks it does not own against
      // activation lanes its own gate_up never wrote.
      %pr0, %pr1, %pr2, %pr3, %pr4, %pr5, %pr6, %pr7, %pr8 = func.call @inkling_experts_w_raw(%w, %w_byte, %c72, %block_first) : (buffer, offset, index, index) -> (i32, i32, i32, i32, i32, i32, i32, i32, i32)
      %pxl = func.call @inkling_experts_x_load(%act, %routes, %c1152, %xroute, %block_first, %xpart) : (buffer, index, index, index, index, index) -> (vector<16xf16>)
      %pxh = func.call @inkling_experts_x_load(%act, %routes, %c1152, %xroute_hi, %block_first, %xpart) : (buffer, index, index, index, index, index) -> (vector<16xf16>)""")

sub(
"""        %kb1 = index.add %kb, %c1 : index
        %more = index.cmp ult, %kb1, %c18 : index
        %kn = scf.select %more, %kb1, %c17 : index""",
"""        // Clamp the prefetch to this card's last block rather than the
        // model's seventeenth, for the same reason as the preload.
        %last_own = index.sub %block_end, %c1 : index
        %kb1 = index.add %kb, %c1 : index
        %more = index.cmp ult, %kb1, %block_end : index
        %kn = scf.select %more, %kb1, %last_own : index""")

open(path, "w").write(src)
print("patched kernel/experts/down_wmma.loom (pipeline preload and prefetch clamp follow the card's block range)")
