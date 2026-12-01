"""Applies the shard-identity and peer-root changes to a copy of program/prepare.loom."""
import sys

path = sys.argv[1]
src = open(path).read()


def sub(old, new, count=1):
    global src
    if src.count(old) != count:
        raise SystemExit("anchor found %d times, expected %d:\n%s"
                         % (src.count(old), count, old[:200]))
    src = src.replace(old, new, count)


# 1. The two imports the option parse and the peer roots need.
sub('func.decl import("prepare") @config_i64(%stage: i32, %key: buffer, %value: i64)\n',
    'func.decl import("prepare") @config_i64(%stage: i32, %key: buffer, %value: i64)\n'
    '\n'
    'func.decl import("prepare") @storage(%bytes: i64, %alignment: i64) -> (i32)\n'
    '\n'
    'func.decl import("json") @parse_i64(%source: buffer, %offset: i64, %length: i64) -> (i64)\n')

# 2. Option key matching and the shard identity parse, before @declare_stage.
sub('func.def @declare_stage(',
    '''// One JSON member key compared with a literal option name. The offset and
// length come from a json.members record and index the options buffer itself.
func.def @option_key_equal(%options: buffer, %offset: offset, %length: offset, %name: buffer) -> (i1) {
  %name_length = buffer.length %name
  %same_length = index.cmp eq, %length, %name_length : offset
  %equal = scf.if %same_length -> (i1) {
    %origin = index.constant 0 : offset
    %order = buffer.compare %options[%offset], %name[%origin], %length
    %c0 = scalar.constant 0 : i32
    %matches = scalar.cmpi eq, %order, %c0 : i32
    scf.yield %matches : i1
  } else {
    %false = scalar.constant false : i1
    scf.yield %false : i1
  }
  func.return %equal : i1
}

// Shard identity of this card, named by the hosting service in the request
// options as two integer members. Empty options describe the ordinary
// single-card deployment, so one shard at index zero. Every other member, a
// non-integer value and a repeated member are reported rather than ignored.
func.def @shard_identity(%options: buffer, %fields: buffer, %field_count: i64) -> (i64, i64) {
  %c0_i64 = scalar.constant 0 : i64
  %c1_i64 = scalar.constant 1 : i64
  %empty = scalar.cmpi eq, %field_count, %c0_i64 : i64
  %shards, %shard = scf.if %empty -> (i64, i64) {
    scf.yield %c1_i64, %c0_i64 : i64, i64
  } else {
    %origin = index.constant 0 : offset
    %c0 = index.constant 0 : index
    %c1 = index.constant 1 : index
    %false = scalar.constant false : i1
    %number = scalar.constant 1 : i64
    %shards_name = buffer.constant utf8("inkling.shards") : buffer
    %shard_name = buffer.constant utf8("inkling.shard") : buffer
    %member_error = buffer.constant utf8("inkling options accept only the integer members inkling.shards and inkling.shard, each at most once") : buffer
    %bounded_count = scalar.assume %field_count [range(%field_count, 1, 2147483647)] : i64
    %count = index.cast %bounded_count : i64 to index
    %records = buffer.view %fields[%origin] : buffer -> view<[%count]x5xi64>
    %read_shards, %read_shard, %seen_shards, %seen_shard = scf.for %i = [%c0 to %count step %c1](%shards = %c1_i64 : i64, %shard = %c0_i64 : i64, %seen_shards = %false : i1, %seen_shard = %false : i1) -> (i64, i64, i1, i1) {
      %key_offset_w = view.load %records[%i, 0] : view<[%count]x5xi64> -> i64
      %key_length_w = view.load %records[%i, 1] : view<[%count]x5xi64> -> i64
      %value_offset = view.load %records[%i, 2] : view<[%count]x5xi64> -> i64
      %value_length = view.load %records[%i, 3] : view<[%count]x5xi64> -> i64
      %type = view.load %records[%i, 4] : view<[%count]x5xi64> -> i64
      %key_offset_b = scalar.assume %key_offset_w [range(%key_offset_w, 0, 9223372036854775807)] : i64
      %key_length_b = scalar.assume %key_length_w [range(%key_length_w, 0, 9223372036854775807)] : i64
      %key_offset = index.cast %key_offset_b : i64 to offset
      %key_length = index.cast %key_length_b : i64 to offset
      %is_shards = func.call @option_key_equal(%options, %key_offset, %key_length, %shards_name) : (buffer, offset, offset, buffer) -> (i1)
      %is_shard = func.call @option_key_equal(%options, %key_offset, %key_length, %shard_name) : (buffer, offset, offset, buffer) -> (i1)
      %known = scalar.ori %is_shards, %is_shard : i1
      %is_number = scalar.cmpi eq, %type, %number : i64
      %repeat_shards = scalar.andi %is_shards, %seen_shards : i1
      %repeat_shard = scalar.andi %is_shard, %seen_shard : i1
      %repeated = scalar.ori %repeat_shards, %repeat_shard : i1
      %unique = scalar.cmpi eq, %repeated, %false : i1
      %typed = scalar.andi %known, %is_number : i1
      %valid = scalar.andi %typed, %unique : i1
      %valid32 = scalar.extui %valid : i1 to i32
      func.call @require(%valid32, %member_error) : (i32, buffer)
      %value = func.call @parse_i64(%options, %value_offset, %value_length) : (buffer, i64, i64) -> (i64)
      %next_shards = scf.select %is_shards, %value, %shards : i64
      %next_shard = scf.select %is_shard, %value, %shard : i64
      %next_seen_shards = scalar.ori %seen_shards, %is_shards : i1
      %next_seen_shard = scalar.ori %seen_shard, %is_shard : i1
      scf.yield %next_shards, %next_shard, %next_seen_shards, %next_seen_shard : i64, i64, i1, i1
    }
    %both = scalar.andi %seen_shards, %seen_shard : i1
    %both32 = scalar.extui %both : i1 to i32
    %pair_error = buffer.constant utf8("inkling sharded options require both inkling.shards and inkling.shard") : buffer
    func.call @require(%both32, %pair_error) : (i32, buffer)
    scf.yield %read_shards, %read_shard : i64, i64
  }
  // An expert column slice is a whole NVFP4 block of 64 of the 1152 expert
  // channels, so the 18 blocks bound the shard count. Blocks are spread as
  // 18 / shards with the first 18 % shards shards taking one more, which keeps
  // every shard a multiple of 64 channels at any count in range: 9/9 at two
  // shards and 5/5/4/4 at four.
  %c18 = scalar.constant 18 : i64
  %at_least = scalar.cmpi uge, %shards, %c1_i64 : i64
  %at_most = scalar.cmpi ule, %shards, %c18 : i64
  %shards_ok = scalar.andi %at_least, %at_most : i1
  %index_ok = scalar.cmpi ult, %shard, %shards : i64
  %identity = scalar.andi %shards_ok, %index_ok : i1
  %identity32 = scalar.extui %identity : i1 to i32
  %identity_error = buffer.constant utf8("inkling.shards must be 1 to 18, the NVFP4 block count of the 1152 expert channels, and inkling.shard must be below it") : buffer
  func.call @require(%identity32, %identity_error) : (i32, buffer)
  func.return %shards, %shard : i64, i64
}

func.def @declare_stage(''')

# 3. declare_stage forwards the identity to every stage.
sub('func.def @declare_stage(%tokens: i64, %spans: i64, %context: i64, %pool: i64, %packet_capacity: i64, %source: i32) -> (i32) {',
    'func.def @declare_stage(%tokens: i64, %spans: i64, %context: i64, %pool: i64, %packet_capacity: i64, %source: i32, %shards: i64, %shard: i64) -> (i32) {')

sub('''  %packet_key = buffer.constant utf8("inkling.packet_capacity") : buffer
  func.call @config_i64(%stage, %packet_key, %packet_capacity) : (i32, buffer, i64)
''',
    '''  %packet_key = buffer.constant utf8("inkling.packet_capacity") : buffer
  func.call @config_i64(%stage, %packet_key, %packet_capacity) : (i32, buffer, i64)
  %shards_key = buffer.constant utf8("inkling.shards") : buffer
  func.call @config_i64(%stage, %shards_key, %shards) : (i32, buffer, i64)
  %shard_key = buffer.constant utf8("inkling.shard") : buffer
  func.call @config_i64(%stage, %shard_key, %shard) : (i32, buffer, i64)
''')

# 4. Options are now a parsed object rather than a required empty one.
sub('''  %empty_options = scalar.cmpi eq, %field_count, %c0_i64 : i64
  %valid_options = scalar.andi %object, %empty_options : i1
  %valid_shape = scalar.andi %supported_mode, %context_whole : i1
  %supported = scalar.andi %valid_shape, %valid_options : i1
  %supported32 = scalar.extui %supported : i1 to i32
  %error = buffer.constant utf8("inkling requires pooled packed epochs without MTP, context divisible by 64 and empty options") : buffer
  func.call @require(%supported32, %error) : (i32, buffer)
''',
    '''  %valid_shape = scalar.andi %supported_mode, %context_whole : i1
  %supported = scalar.andi %valid_shape, %object : i1
  %supported32 = scalar.extui %supported : i1 to i32
  %error = buffer.constant utf8("inkling requires pooled packed epochs without MTP, context divisible by 64 and a JSON object of options") : buffer
  func.call @require(%supported32, %error) : (i32, buffer)
  %shards, %shard = func.call @shard_identity(%options, %fields, %field_count) : (buffer, buffer, i64) -> (i64, i64)
''')

# 5. The stage loop forwards the identity.
sub('%stage = func.call @declare_stage(%tokens, %spans, %context, %pool, %packet_capacity, %source) : (i64, i64, i64, i64, i64, i32) -> (i32)',
    '%stage = func.call @declare_stage(%tokens, %spans, %context, %pool, %packet_capacity, %source, %shards, %shard) : (i64, i64, i64, i64, i64, i32, i64, i64) -> (i32)')

# 6. The peer exchange roots, declared only by a sharded deployment.
sub('''  %enabled = scalar.constant false : i1
  %state = func.call @inkling.control_create(''',
    '''  // Peer exchange roots in declaration order: ordinal 0 is this card's own
  // published expert partial and ordinal 1 is the region the hosting service
  // adopts from its peer. One packet row of hidden state is 2304 F32 lanes, so
  // a whole packet is 9216 bytes a row; the payload is full hidden width on
  // every card, independent of how the expert channels divide. A single-card
  // deployment declares neither root and keeps an empty storage table, so its
  // preparation is exactly what it was before sharding existed.
  %sharded = scalar.cmpi ugt, %shards, %c1_i64 : i64
  scf.if %sharded {
    %lane_bytes = scalar.constant 9216 : i64
    %region_bytes = scalar.muli %packet_capacity, %lane_bytes : i64
    %region_alignment = scalar.constant 256 : i64
    %published = func.call @storage(%region_bytes, %region_alignment) : (i64, i64) -> (i32)
    %adopted = func.call @storage(%region_bytes, %region_alignment) : (i64, i64) -> (i32)
  }
  %enabled = scalar.constant false : i1
  %state = func.call @inkling.control_create(''')

# %c1_i64 is needed where the roots are declared; the entry already defines it.
if "%c1_i64 = scalar.constant 1 : i64" not in src:
    sub("  %c64 = scalar.constant 64 : i64\n",
        "  %c1_i64 = scalar.constant 1 : i64\n  %c64 = scalar.constant 64 : i64\n")

open(path, "w").write(src)
print("patched %s" % path)
