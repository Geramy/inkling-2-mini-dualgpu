"""Tightens the legal shard count to {1,2,4} with constraint-naming diagnostics,
and derives this card's attention head ranges."""
import sys

p = sys.argv[1] + "/prepare.loom"
s = open(p).read()


def sub(old, new):
    global s
    if s.count(old) != 1:
        raise SystemExit("anchor %d/1:\n%s" % (s.count(old), old[:240]))
    s = s.replace(old, new, 1)


# --- validation: name the binding constraint, do not just list the set -------
sub('''  %c18 = scalar.constant 18 : i64
  %at_least = scalar.cmpi uge, %shards, %c1_i64 : i64
  %at_most = scalar.cmpi ule, %shards, %c18 : i64
  %shards_ok = scalar.andi %at_least, %at_most : i1
  %index_ok = scalar.cmpi ult, %shard, %shards : i64
  %identity = scalar.andi %shards_ok, %index_ok : i1
  %identity32 = scalar.extui %identity : i1 to i32
  %identity_error = buffer.constant utf8("inkling.shards must be 1 to 18, the NVFP4 block count of the 1152 expert channels, and inkling.shard must be below it") : buffer
  func.call @require(%identity32, %identity_error) : (i32, buffer)
''',
    '''  // Three independent constraints bound the shard count, and their intersection
  // is {1, 2, 4}. Each is checked separately so the diagnostic names the one
  // that rejected the count: a host with different head counts will meet a
  // different binding constraint and the message should say which.
  //
  //   experts   the 1152 expert channels are 18 NVFP4 blocks of 64, so a card
  //             owns whole blocks and the count cannot exceed 18.
  //   attention there are 8 KV heads against 24 query heads, and a card must
  //             own whole heads of both, so the count must divide 8. That also
  //             keeps the grouped-query ratio at exactly 3 on every card.
  //   oproj     the attention output projection contracts 3072 columns, and
  //             kernel/dense/gemv.loom asserts multiple_of(k_size, 256) with
  //             the weight row geometry derived from it, so each card's share
  //             of those columns must be a whole multiple of 256.
  %c18 = scalar.constant 18 : i64
  %positive = scalar.cmpi uge, %shards, %c1_i64 : i64
  %positive32 = scalar.extui %positive : i1 to i32
  %positive_error = buffer.constant utf8("inkling.shards must be at least 1") : buffer
  func.call @require(%positive32, %positive_error) : (i32, buffer)
  %blocks_ok = scalar.cmpi ule, %shards, %c18 : i64
  %blocks32 = scalar.extui %blocks_ok : i1 to i32
  %blocks_error = buffer.constant utf8("inkling.shards exceeds the 18 NVFP4 blocks of the 1152 expert channels") : buffer
  func.call @require(%blocks32, %blocks_error) : (i32, buffer)
  %kv_total = scalar.constant 8 : i64
  %kv_rem = scalar.remui %kv_total, %shards : i64
  %kv_whole = scalar.cmpi eq, %kv_rem, %c0_i64 : i64
  %kv32 = scalar.extui %kv_whole : i1 to i32
  %kv_error = buffer.constant utf8("inkling.shards must divide the 8 attention KV heads so every card owns whole heads") : buffer
  func.call @require(%kv32, %kv_error) : (i32, buffer)
  %oproj_cols = scalar.constant 3072 : i64
  %oproj_share = scalar.divui %oproj_cols, %shards : i64
  %c256_i64 = scalar.constant 256 : i64
  %oproj_rem = scalar.remui %oproj_share, %c256_i64 : i64
  %oproj_ok = scalar.cmpi eq, %oproj_rem, %c0_i64 : i64
  %oproj32 = scalar.extui %oproj_ok : i1 to i32
  %oproj_error = buffer.constant utf8("inkling.shards must leave each card a multiple of 256 of the 3072 attention output projection columns") : buffer
  func.call @require(%oproj32, %oproj_error) : (i32, buffer)
  %index_ok = scalar.cmpi ult, %shard, %shards : i64
  %index32 = scalar.extui %index_ok : i1 to i32
  %index_error = buffer.constant utf8("inkling.shard must be below inkling.shards") : buffer
  func.call @require(%index32, %index_error) : (i32, buffer)
''')

# --- this card's attention head ranges --------------------------------------
sub('''  %vocab_count_key = buffer.constant utf8("inkling.vocab_count") : buffer
  func.call @config_i64(%stage, %vocab_count_key, %vocab_count) : (i32, buffer, i64)
''',
    '''  %vocab_count_key = buffer.constant utf8("inkling.vocab_count") : buffer
  func.call @config_i64(%stage, %vocab_count_key, %vocab_count) : (i32, buffer, i64)
  // This card's attention heads. The shard count divides both head counts
  // exactly, so the ranges are whole heads and the grouped-query ratio stays
  // 24/8 = 3 on every card: at two shards 12 query heads over 4 KV heads, at
  // four shards 6 over 2. Unlike the expert blocks there is no remainder to
  // spread, because a count that did not divide the KV heads was rejected.
  %query_total = scalar.constant 24 : i64
  %query_count = scalar.divui %query_total, %shards : i64
  %query_first = scalar.muli %shard, %query_count : i64
  %query_first_key = buffer.constant utf8("inkling.heads_first") : buffer
  func.call @config_i64(%stage, %query_first_key, %query_first) : (i32, buffer, i64)
  %query_count_key = buffer.constant utf8("inkling.heads_count") : buffer
  func.call @config_i64(%stage, %query_count_key, %query_count) : (i32, buffer, i64)
  %kv_heads_total = scalar.constant 8 : i64
  %kv_count = scalar.divui %kv_heads_total, %shards : i64
  %kv_first = scalar.muli %shard, %kv_count : i64
  %kv_first_key = buffer.constant utf8("inkling.kv_heads_first") : buffer
  func.call @config_i64(%stage, %kv_first_key, %kv_first) : (i32, buffer, i64)
  %kv_count_key = buffer.constant utf8("inkling.kv_heads_count") : buffer
  func.call @config_i64(%stage, %kv_count_key, %kv_count) : (i32, buffer, i64)
''')

open(p, "w").write(s)
print("patched prepare.loom (constraint diagnostics + head ranges)")
