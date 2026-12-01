"""Residency wave 1, step 2: gate_up per-card resident, plus the wmma split it requires.

gate_up is 9,808 MiB of the model, so half of it per card is the saving that
brings the per-shard commit under the 16,011 MiB GTT aperture and makes the
two-card ring possible at all.

WHY THE WMMA SPLIT IS A PREREQUISITE, NOT AN OPTIMISATION. Two kernels read this
weight. The scalar one is channel-split: its grid is expert_block_count * 4 and
it shifts a card-local workgroup into the whole range. The wmma one had NO
config at all - grid hardcoded to 18 blocks, the full 1152 channels - so it
could not be told which blocks it owns. While the weight is whole that is
harmless, which is exactly what the reduce-side-only rule says. The rule's
unstated precondition is that an unsplit column-side kernel can still READ the
whole weight, and residency deletes that premise. Slice the weight with wmma
unsplit and it reads rows this card does not hold, above 48 prompt tokens, at
two shards - which no gate in this project produces.

THE WEIGHT INDEX GOES CARD-LOCAL WHILE THE act COLUMN STAYS GLOBAL. act is a
shared full-width 1152-channel buffer and each card writes only its own columns,
so the channel index must stay global there. Only the weight row becomes local,
by subtracting gu_channel_first. That keeps the change to three terms per kernel
instead of restructuring the index derivation.

ONE SHARD IS PINNED. gu_expert_rows is the literal 2304 and gu_channel_first is
0 whenever unsharded, so both kernels compute exactly what they computed before
and N=1 is unchanged by construction.
"""
import sys

root = sys.argv[1]


def patch(rel, edits):
    path = root + "/" + rel
    src = open(path).read()
    for old, new in edits:
        if src.count(old) != 1:
            raise SystemExit("%s: anchor %d times:\n%s" % (rel, src.count(old), old[:200]))
        src = src.replace(old, new, 1)
    open(path, "w").write(src)
    print("patched %s" % rel)


# --- prepare.loom: the two keys and the detector ---------------------------
patch("prepare.loom", [
    ('''  %first_key = buffer.constant utf8("inkling.expert_block_first") : buffer''',
     '''  // This card's gate_up geometry. A tensor row is one of 2304 per expert:
  // 1152 gate channels then 1152 up channels. A card owning expert_block_count
  // blocks of 64 holds that many of each, so its resident tensor has
  // 2 * block_count * 64 rows an expert, and its own first channel sits at
  // block_first * 64 in the SOURCE but at zero in what it holds.
  //
  // Unsharded is pinned to the literals: 2304 rows and channel origin zero, so
  // both gate_up kernels compute exactly what they did before.
  %gu_rows_whole = scalar.constant 2304 : i64
  %gu_block_bytes = scalar.constant 64 : i64
  %gu_two = scalar.constant 2 : i64
  %gu_card_chan = scalar.muli %block_count, %gu_block_bytes : i64
  %gu_rows_split = scalar.muli %gu_card_chan, %gu_two : i64
  %gu_src_first = scalar.muli %block_first, %gu_block_bytes : i64
  // Derived locally rather than reusing prepare.loom's %sharded, which is
  // defined further down the function than this point. %shards and %one_block
  // are both already in scope here.
  %gu_sharded = scalar.cmpi ugt, %shards, %one_block : i64
  %gu_expert_rows = scf.select %gu_sharded, %gu_rows_split, %gu_rows_whole : i64
  %gu_channel_first = scf.select %gu_sharded, %gu_src_first, %no_block : i64
  %gu_rows_key = buffer.constant utf8("inkling.gu_expert_rows") : buffer
  func.call @config_i64(%stage, %gu_rows_key, %gu_expert_rows) : (i32, buffer, i64)
  %gu_chan_key = buffer.constant utf8("inkling.gu_channel_first") : buffer
  func.call @config_i64(%stage, %gu_chan_key, %gu_channel_first) : (i32, buffer, i64)
  // THE DETECTOR, covering BOTH gate_up kernels because both read these two
  // values. The channels this card addresses must lie inside the channels it
  // holds. A residency change landing without its matching origin change
  // violates this; the N=1 digest gate cannot, because at one shard the origin
  // is zero and the rows are whole, so correct and broken agree exactly.
  %gu_local_first = scalar.subi %gu_src_first, %gu_channel_first : i64
  %gu_reach = scalar.addi %gu_local_first, %gu_card_chan : i64
  %gu_resident_chan = scalar.divui %gu_expert_rows, %gu_two : i64
  %gu_fits = scalar.cmpi ule, %gu_reach, %gu_resident_chan : i64
  %gu_fits32 = scalar.extui %gu_fits : i1 to i32
  %gu_error = buffer.constant utf8("a gate_up kernel would address expert channels past those resident on this card, so the gate_up weight slice and its channel origin disagree") : buffer
  func.call @require(%gu_fits32, %gu_error) : (i32, buffer)
  %first_key = buffer.constant utf8("inkling.expert_block_first") : buffer'''),
])

# --- the scalar kernel: weight row goes local -----------------------------
patch("kernel/experts/gate_up.loom", [
    ('''config.decl @inkling.expert_block_first : %value: index where [range(%value, 0, 17)]''',
     '''config.decl @inkling.expert_block_first : %value: index where [range(%value, 0, 17)]

config.decl @inkling.gu_expert_rows : %value: index where [range(%value, 2, 2304)]

config.decl @inkling.gu_channel_first : %value: index where [range(%value, 0, 1151)]'''),
    ('''    %expert_rows = index.mul %expert, %c2304 : index
    %gate_row = index.add %expert_rows, %pair : index
    %up_row0 = index.add %gate_row, %c1152 : index''',
     '''    // %pair stays GLOBAL - act is a shared full-width buffer and the column
    // derivation below depends on it. Only the weight row becomes card-local,
    // because the weight now contains this card's channels alone. At one shard
    // the origin is zero and the rows are 2304, so these three terms are
    // identical to what they were.
    %gu_rows = config.get @inkling.gu_expert_rows : index
    %gu_chan0 = config.get @inkling.gu_channel_first : index
    %gu_half = index.div %gu_rows, %c2 : index
    %pair_local = index.sub %pair, %gu_chan0 : index
    %expert_rows = index.mul %expert, %gu_rows : index
    %gate_row = index.add %expert_rows, %pair_local : index
    %up_row0 = index.add %gate_row, %gu_half : index'''),
])

# --- the wmma kernel: channel-split AND residency-ready -------------------
patch("kernel/experts/gate_up_wmma.loom", [
    ('''kernel.def export("inkling_experts_gate_up_wmma") @inkling_experts_gate_up_wmma(%n: index) {''',
     '''config.decl @inkling.expert_block_first : %value: index where [range(%value, 0, 17)]

config.decl @inkling.expert_block_count : %value: index where [range(%value, 1, 18)]

config.decl @inkling.gu_expert_rows : %value: index where [range(%value, 2, 2304)]

config.decl @inkling.gu_channel_first : %value: index where [range(%value, 0, 1151)]

kernel.def export("inkling_experts_gate_up_wmma") @inkling_experts_gate_up_wmma(%n: index) {'''),
    ('''  kernel.launch.config workgroups(%c18, %records, %c1) workgroup_size(%c128, %c1, %c1) : index''',
     '''  // This card's blocks only. Was the literal 18 - the whole 1152 channels -
  // which gave this kernel no concept of ownership at all and is why it had to
  // be split before gate_up could become resident.
  %gu_blocks = config.get @inkling.expert_block_count : index
  kernel.launch.config workgroups(%gu_blocks, %records, %c1) workgroup_size(%c128, %c1, %c1) : index'''),
    ('''    %gx64 = index.mul %gx, %c64 : index''',
     '''    // The grid is card-local now, so shift into the whole range for the act
    // column, exactly as the scalar variant does.
    %gu_bfirst = config.get @inkling.expert_block_first : index
    %gx_global = index.add %gx, %gu_bfirst : index
    %gx64 = index.mul %gx_global, %c64 : index'''),
    ('''    %up_off = scf.select %is_up, %c1152, %c0 : index
    %mrow = index.add %pair, %up_off : index
    %row_bytes = func.call @inkling_experts_row_bytes(%wtype, %c144) : (index, index) -> (offset)
    %expert_rows = index.mul %expert, %c2304 : index''',
     '''    // Weight row card-local, act column global - see the scalar variant.
    %gu_rows = config.get @inkling.gu_expert_rows : index
    %gu_chan0 = config.get @inkling.gu_channel_first : index
    %gu_half = index.div %gu_rows, %c2 : index
    %up_off = scf.select %is_up, %gu_half, %c0 : index
    %pair_local = index.sub %pair, %gu_chan0 : index
    %mrow = index.add %pair_local, %up_off : index
    %row_bytes = func.call @inkling_experts_row_bytes(%wtype, %c144) : (index, index) -> (offset)
    %expert_rows = index.mul %expert, %gu_rows : index'''),
])

# --- the dispatch: per-card flat extents ----------------------------------
patch("dispatch/hooks_experts.loom", [
    ('''kernel.decl @inkling_experts_gate_up(%n: index)''',
     '''config.decl @inkling.gu_expert_rows : %value: index where [range(%value, 2, 2304)]

kernel.decl @inkling_experts_gate_up(%n: index)'''),
    ('''  %w1 = command.parameter %parameters, "blk.{}.exp_probs_b.bias"[%layer] : view<128xf32>''',
     '''  // gate_up's declared extent is this card's share. A row is 1296 bytes in
  // NVFP4, 2448 in Q8_0 and 4608 in BF16, and the card holds gu_expert_rows of
  // them for each of 128 experts. At one shard that is 2304 rows and the three
  // products are the original literals exactly.
  %gu_rows_d = config.get @inkling.gu_expert_rows : index
  %i128e = index.constant 128 : index
  %gu_all_rows = index.mul %gu_rows_d, %i128e : index
  %i1296 = index.constant 1296 : index
  %i2448e = index.constant 2448 : index
  %i4608e = index.constant 4608 : index
  %gu_fp4_bytes = index.mul %gu_all_rows, %i1296 : index
  %gu_q8_bytes = index.mul %gu_all_rows, %i2448e : index
  %gu_bf_bytes = index.mul %gu_all_rows, %i4608e : index
  %w1 = command.parameter %parameters, "blk.{}.exp_probs_b.bias"[%layer] : view<128xf32>'''),
    ('''  %w7 = command.parameter %parameters, "blk.{}.ffn_gate_up_exps.weight"[%layer] : view<382205952xi8>
  %wb8 = command.parameter.base %w7 : view<382205952xi8> -> buffer''',
     '''  %w7 = command.parameter %parameters, "blk.{}.ffn_gate_up_exps.weight"[%layer] : view<[%gu_fp4_bytes]xi8>
  %wb8 = command.parameter.base %w7 : view<[%gu_fp4_bytes]xi8> -> buffer'''),
    ('''  %w15 = command.parameter %parameters, "blk.{}.ffn_gate_up_exps.weight"[%layer] : view<721944576xi8>
  %wb16 = command.parameter.base %w15 : view<721944576xi8> -> buffer''',
     '''  %w15 = command.parameter %parameters, "blk.{}.ffn_gate_up_exps.weight"[%layer] : view<[%gu_q8_bytes]xi8>
  %wb16 = command.parameter.base %w15 : view<[%gu_q8_bytes]xi8> -> buffer'''),
    ('''  %w19 = command.parameter %parameters, "blk.{}.ffn_gate_up_exps.weight"[%layer] : view<1358954496xi8>
  %wb20 = command.parameter.base %w19 : view<1358954496xi8> -> buffer''',
     '''  %w19 = command.parameter %parameters, "blk.{}.ffn_gate_up_exps.weight"[%layer] : view<[%gu_bf_bytes]xi8>
  %wb20 = command.parameter.base %w19 : view<[%gu_bf_bytes]xi8> -> buffer'''),
])

# --- weights.loom: the gate_up arm, 256 ranges ----------------------------
w = root.rsplit("/program", 1)[0] + "/weights.loom"
src = open(w).read()
arm_anchor = '''    %head_name = buffer.constant utf8("output.weight") : buffer'''
arm = '''    // gate_up. 128 experts, each 2304 rows: 1152 gate channels then 1152 up.
    // A card's slice is therefore TWO disjoint ranges per expert - its gate
    // block and its up block - so 256 captured ranges a layer-tensor and 6,144
    // across 24 layers. The no-command path allows that: weights.c:365-370
    // requires the ranges to cover the reflected parameter exactly and without
    // gaps, not to be a single range. They are emitted expert-major with gate
    // before up, which is the order the kernels expect.
    %gu_name = buffer.constant utf8(".ffn_gate_up_exps.weight") : buffer
    %is_gu = func.call @key_ends_with(%key, %gu_name) : (buffer, buffer) -> (i1)
    %gu_result = scf.if %is_gu -> (i64) {
      %experts = scalar.constant 128 : i64
      %rows_per_expert = scalar.constant 2304 : i64
      %chan_per_half = scalar.constant 1152 : i64
      %gu_src = scalar.constant 0 : i32
      %gu_extent = buffer.length %key
      %gu_keylen = index.cast %gu_extent : offset to i64
      %gu_meta, %gu_bytes = func.call @parameter(%gu_src, %key, %zero, %gu_keylen) : (i32, buffer, i64, i64) -> (buffer, i64)
      // The row stride is derived from the source rather than assumed, so the
      // same arm serves NVFP4 at 1296 bytes, Q8_0 at 2448 and BF16 at 4608.
      // Asserted to divide exactly: a quantization this does not describe
      // would otherwise be mis-sliced silently.
      %all_rows = scalar.muli %experts, %rows_per_expert : i64
      %row_bytes = scalar.divui %gu_bytes, %all_rows : i64
      %round = scalar.muli %row_bytes, %all_rows : i64
      %exact = scalar.cmpi eq, %round, %gu_bytes : i64
      %exact32 = scalar.extui %exact : i1 to i32
      %gu_error = buffer.constant utf8("ffn_gate_up_exps.weight is not a whole number of bytes a row over 128 experts of 2304 rows, so its per-card channel slice geometry is unknown") : buffer
      func.call @require(%exact32, %gu_error) : (i32, buffer)
      // The channel split follows prepare.loom's BLOCK split, which is
      // remainder-aware: 18 blocks of 64 across N cards give the low-numbered
      // shards one extra block. An even 1152/shards division would agree at two
      // shards and disagree at four, where 18 blocks go 5,5,4,4 and 1152/4=288
      // is not even a whole number of blocks. Deriving it the same way is what
      // makes this correct at every N the constraints admit.
      %blocks_total = scalar.constant 18 : i64
      %even_blocks = scalar.divui %blocks_total, %shards : i64
      %spare_blocks = scalar.remui %blocks_total, %shards : i64
      %takes_spare = scalar.cmpi ult, %shard, %spare_blocks : i64
      %one_blk = scalar.constant 1 : i64
      %spare_here = scf.select %takes_spare, %one_blk, %zero : i64
      %blk_count = scalar.addi %even_blocks, %spare_here : i64
      %blk_whole_before = scalar.muli %shard, %even_blocks : i64
      %blk_spare_before = scalar.minui %shard, %spare_blocks : i64
      %blk_first = scalar.addi %blk_whole_before, %blk_spare_before : i64
      %chan_per_blk = scalar.constant 64 : i64
      %card_chan = scalar.muli %blk_count, %chan_per_blk : i64
      %chan_first = scalar.muli %blk_first, %chan_per_blk : i64
      %span = scalar.muli %card_chan, %row_bytes : i64
      %c0i = index.constant 0 : index
      %c1i = index.constant 1 : index
      %ecount = index.cast %experts : i64 to index
      %alignment = scalar.constant 32 : i64
      scf.for %e = [%c0i to %ecount step %c1i] {
        %e64 = index.cast %e : index to i64
        %ebase = scalar.muli %e64, %rows_per_expert : i64
        %gate_row = scalar.addi %ebase, %chan_first : i64
        %gate_off = scalar.muli %gate_row, %row_bytes : i64
        %up_row = scalar.addi %gate_row, %chan_per_half : i64
        %up_off = scalar.muli %up_row, %row_bytes : i64
        %got_gate = func.call @input(%gu_src, %key, %zero, %gu_keylen, %gate_off, %span, %alignment) : (i32, buffer, i64, i64, i64, i64, i64) -> (i64)
        %got_up = func.call @input(%gu_src, %key, %zero, %gu_keylen, %up_off, %span, %alignment) : (i32, buffer, i64, i64, i64, i64, i64) -> (i64)
      }
      %per_expert = scalar.muli %span, %two : i64
      %total = scalar.muli %per_expert, %experts : i64
      scf.yield %total : i64
    } else {
      scf.yield %zero : i64
    }
    %head_name = buffer.constant utf8("output.weight") : buffer'''
assert src.count(arm_anchor) == 1
src = src.replace(arm_anchor, arm, 1)

# the head arm's else must fall through to the gate_up result
tail_old = '''      scf.yield %head_bytes : i64
    } else {
      scf.yield %zero : i64
    }'''
tail_new = '''      scf.yield %head_bytes : i64
    } else {
      scf.yield %gu_result : i64
    }'''
assert src.count(tail_old) == 1
src = src.replace(tail_old, tail_new, 1)

# %two is needed in the sharded branch
two_anchor = '''  %bytes = scf.if %sharded -> (i64) {'''
two_new = '''  %two = scalar.constant 2 : i64
  %bytes = scf.if %sharded -> (i64) {'''
assert src.count(two_anchor) == 1
src = src.replace(two_anchor, two_new, 1)
open(w, "w").write(src)
print("patched weights.loom (gate_up arm, 256 ranges a layer-tensor)")
print("done")
