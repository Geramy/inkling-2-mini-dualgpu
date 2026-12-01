"""Decisive residency probe: declare output.weight as shard 0's vocab prefix.

Shard 0's vocab slice is rows [0, 100029) of 201024, a contiguous PREFIX, so
inputs.h:40-44's implicit source-zero read covers it with no `input` capture
and no preparer command: "A larger entry is valid; only the requested prefix is
read." The policy returns the prefix byte length and the parameter view carries
the matching extent.

output.weight is Q8_0, 2304 columns = 72 blocks of 34 bytes = 2448 B a row.
  whole tensor   201024 rows x 2448 = 492,106,752 B
  shard 0 prefix 100029 rows x 2448 = 244,870,992 B
  expected drop                       247,235,760 B = 235.8 MiB

The shard count is hardcoded here on purpose: this probe answers whether
residency follows the declaration at all, and must not wait on the policy's
missing identity channel. It is reverted afterwards.
"""
import sys

root = sys.argv[1]

# --- weights.loom: return the prefix length for output.weight ---------------
p = root + "/../weights.loom"
s = open(p).read()
old = '''func.def public @prepare_weight(%key: buffer) -> (i64) {
  %bytes = scalar.constant 0 : i64
  func.return %bytes : i64
}'''
new = '''func.def public @prepare_weight(%key: buffer) -> (i64) {
  // RESIDENCY PROBE, temporary. Declares output.weight as the leading half of
  // the vocabulary so the measured effect on resident bytes can be observed.
  // Every other tensor keeps the preserve-file-bytes path by returning zero.
  %zero = scalar.constant 0 : i64
  %name = buffer.constant utf8("output.weight") : buffer
  %key_length = buffer.length %key
  %name_length = buffer.length %name
  %same_length = index.cmp eq, %key_length, %name_length : offset
  %bytes = scf.if %same_length -> (i64) {
    %origin = index.constant 0 : offset
    %order = buffer.compare %key[%origin], %name[%origin], %key_length
    %c0_i32 = scalar.constant 0 : i32
    %matches = scalar.cmpi eq, %order, %c0_i32 : i32
    %chosen = scf.if %matches -> (i64) {
      %prefix = scalar.constant 244870992 : i64
      scf.yield %prefix : i64
    } else {
      scf.yield %zero : i64
    }
    scf.yield %chosen : i64
  } else {
    scf.yield %zero : i64
  }
  func.return %bytes : i64
}'''
if s.count(old) != 1:
    raise SystemExit("weights.loom anchor %d/1" % s.count(old))
open(p, "w").write(s.replace(old, new, 1))
print("patched weights.loom (prefix declaration)")

# --- hooks_dense.loom: matching parameter view extent -----------------------
p = root + "/dispatch/hooks_dense.loom"
s = open(p).read()
old = '''  %w8 = command.parameter %parameters, "output.weight" : view<201024x72x34xi8>
  %wb9 = command.parameter.base %w8 : view<201024x72x34xi8> -> buffer'''
new = '''  %probe_rows = index.constant 100029 : index
  %w8 = command.parameter %parameters, "output.weight" : view<[%probe_rows]x72x34xi8>
  %wb9 = command.parameter.base %w8 : view<[%probe_rows]x72x34xi8> -> buffer'''
if s.count(old) != 1:
    raise SystemExit("hooks_dense.loom anchor %d/1" % s.count(old))
open(p, "w").write(s.replace(old, new, 1))
print("patched hooks_dense.loom (matching view extent)")
