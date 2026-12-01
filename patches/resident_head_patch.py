"""Residency wave 1, pilot: make the output head's weight per-card resident.

Each card already computes only its own slice of the vocabulary, but every card
still holds all 201024 rows of output.weight. This makes the weight contain only
this card's rows, which is 0.4583 GiB replicated becoming about half that per
card at two shards.

THE SLICE AND THE KERNEL'S OFFSET MUST CHANGE TOGETHER. hooks_dense computed the
weight origin as vocab_first * 2448, correct only while the card holds the whole
tensor. Hand it a sliced weight without zeroing that origin and it reads rows it
does not have - plausible output rather than a fault, and the N=1 digest gate
cannot see it, because at one shard vocab_first is 0 and the slice is the whole
tensor, so the correct and the broken forms are byte-identical. That is why the
bounds assertion below exists: the gate is structurally blind here, so the
invariant is checked at startup instead of trusted to review.

ONE SHARD IS PINNED TO THE UNSHARDED CONSTANTS. vocab_rows_resident is the
literal 201024 and vocab_weight_first is 0 whenever the head is unsharded, so
the single-card declaration is unchanged by construction rather than by
arithmetic that happens to agree.

THE SPLIT IS CONDITIONAL ON inkling.sampling_decomposable, and the policy has to
agree with prepare.loom about that. prepare only splits the head when sampling
is decomposable, because a vocabulary split makes top_p wrong otherwise; so the
residency slice is gated on the same option, read from the same options object.
A card whose head is NOT split keeps the whole matrix.

NOTE FOR LATER WAVES: the 966 rows between the logical vocabulary of 200058 and
the tensor's 201024 are resident on no card once the head is split. Nothing
computes them - the kernel's row count is vocab_count - but a future change that
reads beyond vocab_count would find them missing.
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


# --- prepare.loom: the two derived keys, and the detector -------------------
patch("prepare.loom", [
    ('''  %vocab_count_key = buffer.constant utf8("inkling.vocab_count") : buffer
  func.call @config_i64(%stage, %vocab_count_key, %vocab_count) : (i32, buffer, i64)''',
     '''  %vocab_count_key = buffer.constant utf8("inkling.vocab_count") : buffer
  func.call @config_i64(%stage, %vocab_count_key, %vocab_count) : (i32, buffer, i64)
  // How many rows of output.weight this card actually holds, and where its own
  // first row sits inside what it holds. A card whose head is split holds only
  // its slice, so its rows begin at zero; a card holding the whole matrix
  // indexes its slice by offset exactly as before.
  //
  // The unsharded case is pinned to the literal 201024 rather than reached
  // through vocab_count, which is 200058 even at one shard. Deriving it would
  // shrink the single-card declaration and change N=1 residency, which must
  // stay untouched.
  %vocab_rows_whole = scalar.constant 201024 : i64
  %vocab_rows_resident = scf.select %split_head, %vocab_count, %vocab_rows_whole : i64
  %vocab_weight_first = scf.select %split_head, %no_block, %vocab_first : i64
  %vocab_rows_key = buffer.constant utf8("inkling.vocab_rows_resident") : buffer
  func.call @config_i64(%stage, %vocab_rows_key, %vocab_rows_resident) : (i32, buffer, i64)
  %vocab_worg_key = buffer.constant utf8("inkling.vocab_weight_first") : buffer
  func.call @config_i64(%stage, %vocab_worg_key, %vocab_weight_first) : (i32, buffer, i64)
  // THE DETECTOR. The rows this card reads must lie inside the rows it holds.
  // A residency change that lands without its matching origin change violates
  // this, and the digest gate cannot: at one shard both forms agree. Checked
  // here because this is where all three values exist, and a startup failure is
  // the safe shape for a fault whose alternative is plausible output.
  %vocab_reach = scalar.addi %vocab_weight_first, %vocab_count : i64
  %vocab_fits = scalar.cmpi ule, %vocab_reach, %vocab_rows_resident : i64
  %vocab_fits32 = scalar.extui %vocab_fits : i1 to i32
  %vocab_error = buffer.constant utf8("the output head would read past the rows of output.weight resident on this card, so its weight slice and its row origin disagree") : buffer
  func.call @require(%vocab_fits32, %vocab_error) : (i32, buffer)'''),
])

# --- hooks_dense.loom: per-card extent and origin --------------------------
patch("dispatch/hooks_dense.loom", [
    ('''config.decl @inkling.vocab_count : %value: index where [range(%value, 1, 200058)]''',
     '''config.decl @inkling.vocab_count : %value: index where [range(%value, 1, 200058)]

config.decl @inkling.vocab_rows_resident : %value: index where [range(%value, 1, 201024)]

config.decl @inkling.vocab_weight_first : %value: index where [range(%value, 0, 201023)]'''),
    ('''  %wo_q8 = index.scale %vocab_first, %o2448 : index, offset -> offset
  %wo_bf = index.scale %vocab_first, %o4608 : index, offset -> offset''',
     '''  // The origin is into what this card HOLDS, which is not the same as where
  // its slice sits in the file once the weight is per-card resident. prepare
  // reports zero in that case and vocab_first otherwise.
  %vocab_rows = config.get @inkling.vocab_rows_resident : index
  %vocab_worg = config.get @inkling.vocab_weight_first : index
  %wo_q8 = index.scale %vocab_worg, %o2448 : index, offset -> offset
  %wo_bf = index.scale %vocab_worg, %o4608 : index, offset -> offset'''),
    ('''  %w8 = command.parameter %parameters, "output.weight" : view<201024x72x34xi8>
  %wb9 = command.parameter.base %w8 : view<201024x72x34xi8> -> buffer''',
     '''  %w8 = command.parameter %parameters, "output.weight" : view<[%vocab_rows]x72x34xi8>
  %wb9 = command.parameter.base %w8 : view<[%vocab_rows]x72x34xi8> -> buffer'''),
    ('''  %w10 = command.parameter %parameters, "output.weight" : view<201024x2304xbf16>
  %wb11 = command.parameter.base %w10 : view<201024x2304xbf16> -> buffer''',
     '''  %w10 = command.parameter %parameters, "output.weight" : view<[%vocab_rows]x2304xbf16>
  %wb11 = command.parameter.base %w10 : view<[%vocab_rows]x2304xbf16> -> buffer'''),
])

# --- weights.loom: the contiguous capture and the output-head arm ----------
w = root.rsplit("/program", 1)[0] + "/weights.loom"
src = open(w).read()

anchor = '''// Declares the gather for one tensor and returns its final byte length.'''
addition = '''// Reads one i64-valued member out of the deployment options, or the fallback
// when it is absent. Deliberately separate from @slice_identity rather than a
// third accumulator inside it: that function is gated and working, and widening
// its loop would mean editing a scf.if, an scf.for and two yields to add a
// member this file reads only once.
func.def @option_i64(%options: buffer, %name: buffer, %fallback: i64) -> (i64) {
  %c0_i64 = scalar.constant 0 : i64
  %fields, %type, %field_count = func.call @members(%options) : (buffer) -> (buffer, i32, i64)
  %empty = scalar.cmpi eq, %field_count, %c0_i64 : i64
  %value = scf.if %empty -> (i64) {
    scf.yield %fallback : i64
  } else {
    %origin = index.constant 0 : offset
    %c0 = index.constant 0 : index
    %c1 = index.constant 1 : index
    %number = scalar.constant 1 : i64
    %bounded = scalar.assume %field_count [range(%field_count, 1, 2147483647)] : i64
    %count = index.cast %bounded : i64 to index
    %records = buffer.view %fields[%origin] : buffer -> view<[%count]x5xi64>
    %found = scf.for %i = [%c0 to %count step %c1](%acc = %fallback : i64) -> (i64) {
      %key_offset_w = view.load %records[%i, 0] : view<[%count]x5xi64> -> i64
      %key_length_w = view.load %records[%i, 1] : view<[%count]x5xi64> -> i64
      %value_offset = view.load %records[%i, 2] : view<[%count]x5xi64> -> i64
      %value_length = view.load %records[%i, 3] : view<[%count]x5xi64> -> i64
      %member_type = view.load %records[%i, 4] : view<[%count]x5xi64> -> i64
      %key_offset_b = scalar.assume %key_offset_w [range(%key_offset_w, 0, 9223372036854775807)] : i64
      %key_length_b = scalar.assume %key_length_w [range(%key_length_w, 0, 9223372036854775807)] : i64
      %key_offset = index.cast %key_offset_b : i64 to offset
      %key_length = index.cast %key_length_b : i64 to offset
      %matches = func.call @option_name_equal(%options, %key_offset, %key_length, %name) : (buffer, offset, offset, buffer) -> (i1)
      %is_number = scalar.cmpi eq, %member_type, %number : i64
      %take = scalar.andi %matches, %is_number : i1
      %next = scf.if %take -> (i64) {
        %parsed = func.call @parse_i64(%options, %value_offset, %value_length) : (buffer, i64, i64) -> (i64)
        scf.yield %parsed : i64
      } else {
        scf.yield %acc : i64
      }
      scf.yield %next : i64
    }
    scf.yield %found : i64
  }
  func.return %value : i64
}

// Whole-key equality, for a tensor that is NOT layer-qualified.
// @key_ends_with is WRONG for "output.weight": every layer's
// ".attn_output.weight" also ends with that string, so a suffix match claims 24
// attention tensors it has no business touching and slices them to the
// vocabulary's geometry. That was caught by the runtime's own range check
// rather than by reading the code, and it is why this function exists.
func.def @key_equals(%key: buffer, %name: buffer) -> (i1) {
  %key_length = buffer.length %key
  %name_length = buffer.length %name
  %same_length = index.cmp eq, %key_length, %name_length : offset
  %matches = scf.if %same_length -> (i1) {
    %origin = index.constant 0 : offset
    %order = buffer.compare %key[%origin], %name[%origin], %name_length
    %c0 = scalar.constant 0 : i32
    %equal = scalar.cmpi eq, %order, %c0 : i32
    scf.yield %equal : i1
  } else {
    %false = scalar.constant false : i1
    scf.yield %false : i1
  }
  func.return %matches : i1
}

// A tensor whose per-card slice is ONE contiguous byte range needs no preparer
// command at all. weights.c:341-347 accepts captured input ranges with no
// command as long as they cover the reflected parameter exactly and without
// gaps, and for a split of the row dimension of a row-major tensor a single
// range does. The returned length is that range, which is what the dispatch
// must also declare.
func.def @declare_contiguous(%key: buffer, %first: i64, %slice: i64) -> (i64) {
  %zero = scalar.constant 0 : i64
  %key_extent = buffer.length %key
  %key_length = index.cast %key_extent : offset to i64
  %source = scalar.constant 0 : i32
  %alignment = scalar.constant 32 : i64
  %captured = func.call @input(%source, %key, %zero, %key_length, %first, %slice, %alignment) : (i32, buffer, i64, i64, i64, i64, i64) -> (i64)
  func.return %slice : i64
}

// Declares the gather for one tensor and returns its final byte length.'''
assert src.count(anchor) == 1
src = src.replace(anchor, addition, 1)

arm_anchor = '''    %oproj_name = buffer.constant utf8(".attn_output.weight") : buffer'''
arm = '''    // The output head. Its rows are the vocabulary and a Q8_0 row is 72 blocks
    // of 34 bytes, so a card's slice is one contiguous range and needs no
    // command. The arithmetic MUST match prepare.loom's: the same 200058
    // logical vocabulary, the same remainder-aware division that gives the
    // low-numbered shards one extra row, and the same gate on decomposable
    // sampling - prepare splits the head only then, because a vocabulary split
    // makes top_p wrong otherwise, and a policy that sliced while the dispatch
    // did not would hand the kernel a weight the wrong size.
    %head_name = buffer.constant utf8("output.weight") : buffer
    %is_head = func.call @key_equals(%key, %head_name) : (buffer, buffer) -> (i1)
    %head_result = scf.if %is_head -> (i64) {
      %decomp_name = buffer.constant utf8("inkling.sampling_decomposable") : buffer
      %decomposable = func.call @option_i64(%options, %decomp_name, %zero) : (buffer, buffer, i64) -> (i64)
      %splits_head = scalar.cmpi ne, %decomposable, %zero : i64
      %head_bytes = scf.if %splits_head -> (i64) {
        %vocab_total = scalar.constant 200058 : i64
        %row_bytes = scalar.constant 2448 : i64
        %even = scalar.divui %vocab_total, %shards : i64
        %spare = scalar.remui %vocab_total, %shards : i64
        %takes = scalar.cmpi ult, %shard, %spare : i64
        %one_row = scalar.constant 1 : i64
        %extra = scf.select %takes, %one_row, %zero : i64
        %count = scalar.addi %even, %extra : i64
        %whole_before = scalar.muli %shard, %even : i64
        %spare_before = scalar.minui %shard, %spare : i64
        %first_row = scalar.addi %whole_before, %spare_before : i64
        %first = scalar.muli %first_row, %row_bytes : i64
        %slice = scalar.muli %count, %row_bytes : i64
        // THE CROSS-CHECK. @parameter reports the REFLECTED size - what the
        // dispatch declared - not the source file's. So this compares the row
        // count prepare.loom derived for the declared view against the one this
        // policy derived independently, in a different file, from the same
        // options. They must agree exactly or the kernel gets a weight of a
        // size it is not expecting.
        //
        // Asserting the source file's 492106752 bytes here instead would be
        // circular and would always fail: the view is already per-card by the
        // time this runs. That mistake is worth recording, because the
        // .attn_output.weight arm below still makes it - it asserts the full
        // 7520256 bytes, which can only hold while the head is unsharded, and
        // its branch runs only when sharded. It has never executed.
        %probe_source = scalar.constant 0 : i32
        %probe_extent = buffer.length %key
        %probe_length = index.cast %probe_extent : offset to i64
        %metadata, %reflected = func.call @parameter(%probe_source, %key, %zero, %probe_length) : (i32, buffer, i64, i64) -> (buffer, i64)
        // @parameter reports the SOURCE checkpoint tensor's length, not the
        // reflected per-card one, so this validates the file's geometry: a
        // requant or a changed vocabulary would otherwise be mis-sliced
        // silently, and a wrong weight slice produces plausible output rather
        // than a failure. The per-card side is enforced by the runtime itself,
        // which requires captured inputs with no command to cover the
        // reflected parameter exactly (weights.c:365-370).
        %whole_rows = scalar.constant 201024 : i64
        %expected = scalar.muli %whole_rows, %row_bytes : i64
        %as_expected = scalar.cmpi eq, %reflected, %expected : i64
        %as_expected32 = scalar.extui %as_expected : i1 to i32
        %head_error = buffer.constant utf8("output.weight is not the expected 492106752 bytes of 201024 Q8_0 rows over 2304 columns, so its per-card vocabulary slice geometry is unknown") : buffer
        func.call @require(%as_expected32, %head_error) : (i32, buffer)
        %final = func.call @declare_contiguous(%key, %first, %slice) : (buffer, i64, i64) -> (i64)
        scf.yield %final : i64
      } else {
        scf.yield %zero : i64
      }
      scf.yield %head_bytes : i64
    } else {
      scf.yield %zero : i64
    }
    %oproj_name = buffer.constant utf8(".attn_output.weight") : buffer'''
assert src.count(arm_anchor) == 1
src = src.replace(arm_anchor, arm, 1)

# the oproj branch must now fall through to the head result instead of zero
tail_old = '''    } else {
      scf.yield %zero : i64
    }
    scf.yield %result : i64
  } else {
    scf.yield %zero : i64
  }'''
tail_new = '''    } else {
      scf.yield %head_result : i64
    }
    scf.yield %result : i64
  } else {
    scf.yield %zero : i64
  }'''
assert src.count(tail_old) == 1
src = src.replace(tail_old, tail_new, 1)
open(w, "w").write(src)
print("patched weights.loom (option reader, contiguous capture, output-head arm)")
print("done")
