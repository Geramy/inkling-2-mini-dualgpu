"""Splits the decode expert FFN across shards: gate_up by output column block,
down by K block, both in whole NVFP4 blocks of 64 expert channels."""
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


# --- prepare.loom: derive this card's expert block range once, per stage ------
patch("prepare.loom", [(
    '''  %shard_key = buffer.constant utf8("inkling.shard") : buffer
  func.call @config_i64(%stage, %shard_key, %shard) : (i32, buffer, i64)
''',
    '''  %shard_key = buffer.constant utf8("inkling.shard") : buffer
  func.call @config_i64(%stage, %shard_key, %shard) : (i32, buffer, i64)
  // The expert channel blocks this card owns. The 1152 expert channels are 18
  // NVFP4 blocks of 64, spread as 18 / shards blocks a card with the first
  // 18 % shards cards taking one more, so every card owns a whole number of
  // blocks and two cards' counts differ by at most one. The kernels take the
  // range rather than the identity so the division is stated in one place.
  %blocks_total = scalar.constant 18 : i64
  %even_blocks = scalar.divui %blocks_total, %shards : i64
  %spare_blocks = scalar.remui %blocks_total, %shards : i64
  %takes_spare = scalar.cmpi ult, %shard, %spare_blocks : i64
  %one_block = scalar.constant 1 : i64
  %no_block = scalar.constant 0 : i64
  %spare_here = scf.select %takes_spare, %one_block, %no_block : i64
  %block_count = scalar.addi %even_blocks, %spare_here : i64
  %whole_before = scalar.muli %shard, %even_blocks : i64
  %spare_before = scalar.minui %shard, %spare_blocks : i64
  %block_first = scalar.addi %whole_before, %spare_before : i64
  %first_key = buffer.constant utf8("inkling.expert_block_first") : buffer
  func.call @config_i64(%stage, %first_key, %block_first) : (i32, buffer, i64)
  %count_key = buffer.constant utf8("inkling.expert_block_count") : buffer
  func.call @config_i64(%stage, %count_key, %block_count) : (i32, buffer, i64)
''')])

# --- gate_up: own only this card's output column blocks ----------------------
# 1152 output channels are 72 workgroups of 16, so one 64-channel block is
# exactly 4 workgroups and the split is a launch extent plus a base offset.
patch("kernel/experts/gate_up.loom", [
    ('''kernel.def export("inkling_experts_gate_up") @inkling_experts_gate_up(%n: index) {
  %c1 = index.constant 1 : index
  %c72 = index.constant 72 : index
  %c128 = index.constant 128 : index
  %records = func.call pure @inkling_experts_records(%n) : (index) -> (index)
  kernel.launch.config workgroups(%c72, %records, %c1) workgroup_size(%c128, %c1, %c1) : index
}''',
     '''config.decl @inkling.expert_block_first : %value: index where [range(%value, 0, 17)]

config.decl @inkling.expert_block_count : %value: index where [range(%value, 1, 18)]

kernel.def export("inkling_experts_gate_up") @inkling_experts_gate_up(%n: index) {
  %c1 = index.constant 1 : index
  %c4 = index.constant 4 : index
  %c128 = index.constant 128 : index
  // Four workgroups cover one 64-channel block of the 1152 expert channels.
  %blocks = config.get @inkling.expert_block_count : index
  %owned = index.mul %blocks, %c4 : index
  %records = func.call pure @inkling_experts_records(%n) : (index) -> (index)
  kernel.launch.config workgroups(%owned, %records, %c1) workgroup_size(%c128, %c1, %c1) : index
}'''),
    ('''  %rec_raw = kernel.workgroup.id<y> : index
  %gx = kernel.workgroup.id<x> : index
  %wave = kernel.subgroup.id : index''',
     '''  %rec_raw = kernel.workgroup.id<y> : index
  %gx_owned = kernel.workgroup.id<x> : index
  // The launch covers only this card's blocks, so shift into the whole range.
  %block_first = config.get @inkling.expert_block_first : index
  %gx_base = index.mul %block_first, %c4 : index
  %gx = index.add %gx_owned, %gx_base : index
  %wave = kernel.subgroup.id : index'''),
])

# --- down: accumulate only over this card's K blocks ------------------------
# K is the 1152 expert channels as 72 units of 16, so one 64-channel block is
# four units. Lane lr still walks its own units in the same order, which keeps
# the summation order of an unsharded run unchanged.
patch("kernel/experts/down.loom", [
    ('''kernel.def export("inkling_experts_down") @inkling_experts_down(%n: index) {''',
     '''config.decl @inkling.expert_block_first : %value: index where [range(%value, 0, 17)]

config.decl @inkling.expert_block_count : %value: index where [range(%value, 1, 18)]

kernel.def export("inkling_experts_down") @inkling_experts_down(%n: index) {'''),
    ('''    %zero8 = vector.splatf 0.0 : vector<8xf32>
    %av = buffer.view %act[%origin] : buffer -> view<[%routes]x[%c1152]xf16>''',
     '''    %zero8 = vector.splatf 0.0 : vector<8xf32>
    %av = buffer.view %act[%origin] : buffer -> view<[%routes]x[%c1152]xf16>
    // This card's K slice, in units of 16: four units to a 64-channel block.
    %block_first = config.get @inkling.expert_block_first : index
    %block_count = config.get @inkling.expert_block_count : index
    %slice_first = index.mul %block_first, %c4 : index
    %slice_units = index.mul %block_count, %c4 : index
    %c7 = index.constant 7 : index
    %slice_round = index.add %slice_units, %c7 : index
    %iters = index.div %slice_round, %c8 : index
    %slice_end = index.add %slice_first, %slice_units : index
    %slice_last = index.sub %slice_end, %c1 : index'''),
    # Fast path: variable trip count, clamped prefetch, guarded accumulate.
    ('''      %cG = index.constant 1 : index
      %cN = index.constant 9 : index
      %cLast = index.constant 8 : index
      %k8_0 = index.constant 0 : index
      %u0_0 = index.add %lr, %k8_0 : index
      %pre_a0, %pre_b0, %pre_c0 = func.call @inkling_nvfp4_unit_raw(%w, %w_byte, %c72, %u0_0) : (buffer, offset, index, index) -> (i32, i32, i32)
      %ef0 = index.mul %u0_0, %c16 : index''',
     '''      %cG = index.constant 1 : index
      %cN = index.assume %iters [ge(%iters, 1), le(%iters, 9)] : index
      %cLast = index.sub %cN, %c1 : index
      %k8_0 = index.constant 0 : index
      %o0_0 = index.add %lr, %k8_0 : index
      %r0_0 = index.add %slice_first, %o0_0 : index
      %u0_0 = index.min %r0_0, %slice_last : index
      %pre_a0, %pre_b0, %pre_c0 = func.call @inkling_nvfp4_unit_raw(%w, %w_byte, %c72, %u0_0) : (buffer, offset, index, index) -> (i32, i32, i32)
      %ef0 = index.mul %u0_0, %c16 : index'''),
    ('''        %ck0 = index.constant 0 : index
        %ia0 = index.add %ig, %ck0 : index
        %ib0 = index.mul %ia0, %c8 : index
        %unit0 = index.add %ib0, %lr : index
        %na0 = index.add %ing, %ck0 : index
        %nb0 = index.mul %na0, %c8 : index
        %unit_n0 = index.add %nb0, %lr : index
        %n_a0, %n_b0, %n_c0 = func.call @inkling_nvfp4_unit_raw(%w, %w_byte, %c72, %unit_n0) : (buffer, offset, index, index) -> (i32, i32, i32)''',
     '''        %ck0 = index.constant 0 : index
        %ia0 = index.add %ig, %ck0 : index
        %ib0 = index.mul %ia0, %c8 : index
        %off0 = index.add %ib0, %lr : index
        %raw0 = index.add %slice_first, %off0 : index
        %unit0 = index.min %raw0, %slice_last : index
        %holds0 = index.cmp ult, %off0, %slice_units : index
        %na0 = index.add %ing, %ck0 : index
        %nb0 = index.mul %na0, %c8 : index
        %offn0 = index.add %nb0, %lr : index
        %rawn0 = index.add %slice_first, %offn0 : index
        %unit_n0 = index.min %rawn0, %slice_last : index
        %n_a0, %n_b0, %n_c0 = func.call @inkling_nvfp4_unit_raw(%w, %w_byte, %c72, %unit_n0) : (buffer, offset, index, index) -> (i32, i32, i32)'''),
    ('''        %codes0, %scale0 = func.call @inkling_nvfp4_unit_decode(%wa0, %wb0, %wc0, %unit0) : (i32, i32, i32, index) -> (vector<16xf16>, f32)
        %d0 = func.call @inkling_unit_dot(%codes0, %cx0, %scale0) : (vector<16xf16>, vector<16xf16>, f32) -> (f32)
        %s0 = scalar.addf %pa, %d0 : f32
        scf.yield %s0, %n_a0, %n_b0, %n_c0, %xn0 : f32, i32, i32, i32, vector<16xf16>''',
     '''        %codes0, %scale0 = func.call @inkling_nvfp4_unit_decode(%wa0, %wb0, %wc0, %unit0) : (i32, i32, i32, index) -> (vector<16xf16>, f32)
        %d0 = func.call @inkling_unit_dot(%codes0, %cx0, %scale0) : (vector<16xf16>, vector<16xf16>, f32) -> (f32)
        %a0 = scalar.addf %pa, %d0 : f32
        %s0 = scf.select %holds0, %a0, %pa : f32
        scf.yield %s0, %n_a0, %n_b0, %n_c0, %xn0 : f32, i32, i32, i32, vector<16xf16>'''),
    # Generic path: same slice walk.
    ('''      %nacc = scf.for %i = [%c0 to %c9 step %c1](%a = %zero8 : vector<8xf32>) -> (vector<8xf32>) {
        %i8 = index.mul %i, %c8 : index
        %unit = index.add %i8, %lr : index
        %codes, %scale = func.call @inkling_experts_unit_load(%wtype, %w, %w_byte, %c72, %unit) : (index, buffer, offset, index, index) -> (vector<16xf16>, f32)
        %elem_raw = index.mul %unit, %c16 : index
        %elem0 = index.assume %elem_raw [ge(%elem_raw, 0), le(%elem_raw, 1136)] : index
        %next = scf.for %t = [%c0 to %c8 step %c1](%v = %a : vector<8xf32>) -> (vector<8xf32>) unroll schedule(linear) {
          %active = index.cmp ult, %t, %live : index''',
     '''      %nacc = scf.for %i = [%c0 to %iters step %c1](%a = %zero8 : vector<8xf32>) -> (vector<8xf32>) {
        %i8 = index.mul %i, %c8 : index
        %off = index.add %i8, %lr : index
        %raw = index.add %slice_first, %off : index
        %unit = index.min %raw, %slice_last : index
        %holds = index.cmp ult, %off, %slice_units : index
        %codes, %scale = func.call @inkling_experts_unit_load(%wtype, %w, %w_byte, %c72, %unit) : (index, buffer, offset, index, index) -> (vector<16xf16>, f32)
        %elem_raw = index.mul %unit, %c16 : index
        %elem0 = index.assume %elem_raw [ge(%elem_raw, 0), le(%elem_raw, 1136)] : index
        %next = scf.for %t = [%c0 to %c8 step %c1](%v = %a : vector<8xf32>) -> (vector<8xf32>) unroll schedule(linear) {
          %live_route = index.cmp ult, %t, %live : index
          %active = scalar.andi %live_route, %holds : i1'''),
])
print("done")
