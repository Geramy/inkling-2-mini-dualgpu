"""Splits the head vocab projection across shards, behind a safe-by-default gate.

Applies to the already shard-aware prepare.loom plus dispatch/hooks_dense.loom.
"""
import sys

root = sys.argv[1]


def patch(rel, edits):
    path = root + "/" + rel
    src = open(path).read()
    for old, new in edits:
        if src.count(old) != 1:
            raise SystemExit("%s: anchor %d/1:\n%s" % (rel, src.count(old), old[:240]))
        src = src.replace(old, new, 1)
    open(path, "w").write(src)
    print("patched %s" % rel)


# --- prepare.loom ------------------------------------------------------------
# A third, optional option member gates the head split, and @shard_identity
# grows a result for it.
patch("prepare.loom", [
    ('''func.def @shard_identity(%options: buffer, %fields: buffer, %field_count: i64) -> (i64, i64) {''',
     '''func.def @shard_identity(%options: buffer, %fields: buffer, %field_count: i64) -> (i64, i64, i64) {'''),
    ('''    %shards_name = buffer.constant utf8("inkling.shards") : buffer
    %shard_name = buffer.constant utf8("inkling.shard") : buffer''',
     '''    %shards_name = buffer.constant utf8("inkling.shards") : buffer
    %shard_name = buffer.constant utf8("inkling.shard") : buffer
    %decomposable_name = buffer.constant utf8("inkling.sampling_decomposable") : buffer'''),
    ('''  %shards, %shard = scf.if %empty -> (i64, i64) {
    scf.yield %c1_i64, %c0_i64 : i64, i64
  } else {''',
     '''  %shards, %shard, %decomposable = scf.if %empty -> (i64, i64, i64) {
    scf.yield %c1_i64, %c0_i64, %c0_i64 : i64, i64, i64
  } else {'''),
    ('''    %read_shards, %read_shard, %seen_shards, %seen_shard = scf.for %i = [%c0 to %count step %c1](%shards = %c1_i64 : i64, %shard = %c0_i64 : i64, %seen_shards = %false : i1, %seen_shard = %false : i1) -> (i64, i64, i1, i1) {''',
     '''    %read_shards, %read_shard, %read_decomposable, %seen_shards, %seen_shard = scf.for %i = [%c0 to %count step %c1](%shards = %c1_i64 : i64, %shard = %c0_i64 : i64, %decomposable = %c0_i64 : i64, %seen_shards = %false : i1, %seen_shard = %false : i1) -> (i64, i64, i64, i1, i1) {'''),
    ('''      %is_shard = func.call @option_key_equal(%options, %key_offset, %key_length, %shard_name) : (buffer, offset, offset, buffer) -> (i1)
      %known = scalar.ori %is_shards, %is_shard : i1''',
     '''      %is_shard = func.call @option_key_equal(%options, %key_offset, %key_length, %shard_name) : (buffer, offset, offset, buffer) -> (i1)
      %is_decomposable = func.call @option_key_equal(%options, %key_offset, %key_length, %decomposable_name) : (buffer, offset, offset, buffer) -> (i1)
      %identity_member = scalar.ori %is_shards, %is_shard : i1
      %known = scalar.ori %identity_member, %is_decomposable : i1'''),
    ('''      %next_shards = scf.select %is_shards, %value, %shards : i64
      %next_shard = scf.select %is_shard, %value, %shard : i64
      %next_seen_shards = scalar.ori %seen_shards, %is_shards : i1
      %next_seen_shard = scalar.ori %seen_shard, %is_shard : i1
      scf.yield %next_shards, %next_shard, %next_seen_shards, %next_seen_shard : i64, i64, i1, i1
    }''',
     '''      %next_shards = scf.select %is_shards, %value, %shards : i64
      %next_shard = scf.select %is_shard, %value, %shard : i64
      %next_decomposable = scf.select %is_decomposable, %value, %decomposable : i64
      %next_seen_shards = scalar.ori %seen_shards, %is_shards : i1
      %next_seen_shard = scalar.ori %seen_shard, %is_shard : i1
      scf.yield %next_shards, %next_shard, %next_decomposable, %next_seen_shards, %next_seen_shard : i64, i64, i64, i1, i1
    }'''),
    ('''    func.call @require(%both32, %pair_error) : (i32, buffer)
    scf.yield %read_shards, %read_shard : i64, i64
  }''',
     '''    func.call @require(%both32, %pair_error) : (i32, buffer)
    %flag_low = scalar.cmpi uge, %read_decomposable, %c0_i64 : i64
    %flag_high = scalar.cmpi ule, %read_decomposable, %c1_i64 : i64
    %flag_ok = scalar.andi %flag_low, %flag_high : i1
    %flag32 = scalar.extui %flag_ok : i1 to i32
    %flag_error = buffer.constant utf8("inkling.sampling_decomposable must be 0 or 1") : buffer
    func.call @require(%flag32, %flag_error) : (i32, buffer)
    scf.yield %read_shards, %read_shard, %read_decomposable : i64, i64, i64
  }'''),
    ('''  func.call @require(%identity32, %identity_error) : (i32, buffer)
  func.return %shards, %shard : i64, i64
}''',
     '''  func.call @require(%identity32, %identity_error) : (i32, buffer)
  func.return %shards, %shard, %decomposable : i64, i64, i64
}'''),
    # The entry point now carries the flag through to the stages.
    ('''  %shards, %shard = func.call @shard_identity(%options, %fields, %field_count) : (buffer, buffer, i64) -> (i64, i64)''',
     '''  %shards, %shard, %decomposable = func.call @shard_identity(%options, %fields, %field_count) : (buffer, buffer, i64) -> (i64, i64, i64)'''),
    ('''%stage = func.call @declare_stage(%tokens, %spans, %context, %pool, %packet_capacity, %source, %shards, %shard) : (i64, i64, i64, i64, i64, i32, i64, i64) -> (i32)''',
     '''%stage = func.call @declare_stage(%tokens, %spans, %context, %pool, %packet_capacity, %source, %shards, %shard, %decomposable) : (i64, i64, i64, i64, i64, i32, i64, i64, i64) -> (i32)'''),
    ('''func.def @declare_stage(%tokens: i64, %spans: i64, %context: i64, %pool: i64, %packet_capacity: i64, %source: i32, %shards: i64, %shard: i64) -> (i32) {''',
     '''func.def @declare_stage(%tokens: i64, %spans: i64, %context: i64, %pool: i64, %packet_capacity: i64, %source: i32, %shards: i64, %shard: i64, %decomposable: i64) -> (i32) {'''),
    ('''  %count_key = buffer.constant utf8("inkling.expert_block_count") : buffer
  func.call @config_i64(%stage, %count_key, %block_count) : (i32, buffer, i64)
''',
     '''  %count_key = buffer.constant utf8("inkling.expert_block_count") : buffer
  func.call @config_i64(%stage, %count_key, %block_count) : (i32, buffer, i64)
  // This card's slice of the vocabulary, for the head projection.
  //
  // The slice is gated, and the gate is off unless the deployment positively
  // asserts it, because splitting the vocabulary changes what sampling can
  // still compute. program/control/chat_sampler.loom lines 2 to 5 describe the
  // fast paths as per-block maxima, an exponential race per block, and a
  // combine, where the draw depends only on the request seed, the absolute
  // position and the token ID. That race is associative, so an argmax over the
  // whole vocabulary equals the maximum of the per-shard argmaxes. Greedy,
  // top_k == 1 and plain rows (top_k 0, top_p 1) are therefore decomposable
  // across a vocabulary split, needing only an eight byte combine of a race
  // value and a token ID a row. Rows with top_p < 1 or top_k > 1 are not: they
  // run @sampling.categorical_excluding_f32 over the global distribution, and
  // a per-shard slice cannot reproduce it. @text_request_defaults_v1 defaults
  // to temperature 1, top_p 1 and top_k 0, which is the plain decomposable
  // path, so the gate is worth having rather than theoretical.
  //
  // A deployment that says nothing gets a whole vocabulary and correct top_p,
  // never a fast wrong one. Two ways to have both are deliberately left for
  // later. One: keep the split and let every card additionally compute the
  // rows it does not own for non-decomposable requests, which costs nothing in
  // weights because every card already holds the whole matrix, and loses the
  // speedup only on those requests. Two: distributed selection, which keeps
  // the speedup for every mode and stays inside the existing exchange extent
  // rather than gathering whole logit rows. For top_k each shard sends its own
  // local top-k, so only shards times k candidates cross. For top_p the
  // denominator is one scalar reduction of each shard's sum of exponentials,
  // and the nucleus boundary follows from a few rounds of binary search on the
  // threshold, each round another scalar reduction. Gathering a whole
  // 200064-lane logit row is not the price of correctness.
  %decomposable_key = buffer.constant utf8("inkling.sampling_decomposable") : buffer
  func.call @config_i64(%stage, %decomposable_key, %decomposable) : (i32, buffer, i64)
  %split_head = scalar.cmpi ne, %decomposable, %no_block : i64
  %head_shards = scf.select %split_head, %shards, %one_block : i64
  %head_shard = scf.select %split_head, %shard, %no_block : i64
  %vocab_total = scalar.constant 200058 : i64
  %even_vocab = scalar.divui %vocab_total, %head_shards : i64
  %spare_vocab = scalar.remui %vocab_total, %head_shards : i64
  %takes_vocab = scalar.cmpi ult, %head_shard, %spare_vocab : i64
  %vocab_spare_here = scf.select %takes_vocab, %one_block, %no_block : i64
  %vocab_count = scalar.addi %even_vocab, %vocab_spare_here : i64
  %vocab_whole_before = scalar.muli %head_shard, %even_vocab : i64
  %vocab_spare_before = scalar.minui %head_shard, %spare_vocab : i64
  %vocab_first = scalar.addi %vocab_whole_before, %vocab_spare_before : i64
  %vocab_first_key = buffer.constant utf8("inkling.vocab_first") : buffer
  func.call @config_i64(%stage, %vocab_first_key, %vocab_first) : (i32, buffer, i64)
  %vocab_count_key = buffer.constant utf8("inkling.vocab_count") : buffer
  func.call @config_i64(%stage, %vocab_count_key, %vocab_count) : (i32, buffer, i64)
'''),
])

# --- hooks_dense.loom: project only this card's vocabulary rows --------------
patch("dispatch/hooks_dense.loom", [
    ('''config.decl @inkling.dense_type : %value: index where [range(%value, 0, 1)]''',
     '''config.decl @inkling.dense_type : %value: index where [range(%value, 0, 1)]

config.decl @inkling.vocab_first : %value: index where [range(%value, 0, 200057)]

config.decl @inkling.vocab_count : %value: index where [range(%value, 1, 200058)]'''),
    ('''  %pick7 = scf.if %isq86 -> (buffer) {
  %w8 = command.parameter %parameters, "output.weight" : view<201024x72x34xi8>''',
     '''  // This card's vocabulary rows. Rows of output.weight are self contained and
  // contiguous, so the slice is an extent plus a byte origin: a Q8_0 row is 72
  // blocks of 34 bytes and a BF16 row 2304 halves. The logit row keeps its full
  // width and stride, and this card writes only its own columns of it.
  %vocab_first = config.get @inkling.vocab_first : index
  %vocab_count = config.get @inkling.vocab_count : index
  %o2448 = index.constant 2448 : offset
  %o4608 = index.constant 4608 : offset
  %o4 = index.constant 4 : offset
  %wo_q8 = index.scale %vocab_first, %o2448 : index, offset -> offset
  %wo_bf = index.scale %vocab_first, %o4608 : index, offset -> offset
  %logit_org = index.scale %vocab_first, %o4 : index, offset -> offset
  %pick7 = scf.if %isq86 -> (buffer) {
  %w8 = command.parameter %parameters, "output.weight" : view<201024x72x34xi8>'''),
    ('''  kernel.launch @inkling_gemv_q8_0[%i200058, %i2304, %per_unit](%sel, %o0, %i2304, %i200058, %o0, %o0, %i2304, %o0, %i200064, %i2, %c30, %pick7, %xn, %logits) : [index, index, index](buffer, offset, index, index, offset, offset, index, offset, index, index, f32, buffer, buffer, buffer)
    } else {
  kernel.launch @inkling_gemv_bf16[%i200058, %i2304, %per_unit](%sel, %o0, %i2304, %i200058, %o0, %o0, %i2304, %o0, %i200064, %i2, %c30, %pick7, %xn, %logits) : [index, index, index](buffer, offset, index, index, offset, offset, index, offset, index, index, f32, buffer, buffer, buffer)
    }
  } else {
    scf.if %isq86 {
  kernel.launch @inkling_gemm_q8_0[%i200058, %sel_rows](%sel, %o0, %i2304, %i200058, %o0, %o0, %i2304, %o0, %i200064, %i2, %c30, %pick7, %xn, %logits) : [index, index](buffer, offset, index, index, offset, offset, index, offset, index, index, f32, buffer, buffer, buffer)
    } else {
  kernel.launch @inkling_gemm_wmma_bf16[%i200058, %sel_rows](%sel, %o0, %i2304, %i200058, %o0, %o0, %i2304, %o0, %i200064, %i2, %c30, %pick7, %xn, %logits) : [index, index](buffer, offset, index, index, offset, offset, index, offset, index, index, f32, buffer, buffer, buffer)
    }
  }''',
     '''  kernel.launch @inkling_gemv_q8_0[%vocab_count, %i2304, %per_unit](%sel, %o0, %i2304, %vocab_count, %wo_q8, %o0, %i2304, %logit_org, %i200064, %i2, %c30, %pick7, %xn, %logits) : [index, index, index](buffer, offset, index, index, offset, offset, index, offset, index, index, f32, buffer, buffer, buffer)
    } else {
  kernel.launch @inkling_gemv_bf16[%vocab_count, %i2304, %per_unit](%sel, %o0, %i2304, %vocab_count, %wo_bf, %o0, %i2304, %logit_org, %i200064, %i2, %c30, %pick7, %xn, %logits) : [index, index, index](buffer, offset, index, index, offset, offset, index, offset, index, index, f32, buffer, buffer, buffer)
    }
  } else {
    scf.if %isq86 {
  kernel.launch @inkling_gemm_q8_0[%vocab_count, %sel_rows](%sel, %o0, %i2304, %vocab_count, %wo_q8, %o0, %i2304, %logit_org, %i200064, %i2, %c30, %pick7, %xn, %logits) : [index, index](buffer, offset, index, index, offset, offset, index, offset, index, index, f32, buffer, buffer, buffer)
    } else {
  kernel.launch @inkling_gemm_wmma_bf16[%vocab_count, %sel_rows](%sel, %o0, %i2304, %vocab_count, %wo_bf, %o0, %i2304, %logit_org, %i200064, %i2, %c30, %pick7, %xn, %logits) : [index, index](buffer, offset, index, index, offset, offset, index, offset, index, index, f32, buffer, buffer, buffer)
    }
  }'''),
])
print("done")
