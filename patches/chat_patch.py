"""Lets the chat policy ignore the two reserved shard-identity deployment members."""
import sys

path = sys.argv[1]
src = open(path).read()

old = '''  %sampling = buffer.constant utf8("sampling") : buffer
  %true = scalar.constant true : i1
  %false = scalar.constant false : i1
  %seen = scf.for %i = [%c0 to %extent step %c1](%before = %false : i1) -> (i1) {
    %key_begin = view.load %records[%i, 0] : view<[%extent]x5xi64> -> i64
    %key_length = view.load %records[%i, 1] : view<[%extent]x5xi64> -> i64
    %key = func.call @chat_decode(%options, %key_begin, %key_length) : (buffer, i64, i64) -> (buffer)
    %is_sampling = func.call @chat_equal(%key, %sampling) : (buffer, buffer) -> (i1)
    %unique = scalar.xori %before, %true : i1
    %valid = scalar.andi %is_sampling, %unique : i1
    func.call @chat_sampling_check(%valid) : (i1)
    %value_begin = view.load %records[%i, 2] : view<[%extent]x5xi64> -> i64
    %value_length = view.load %records[%i, 3] : view<[%extent]x5xi64> -> i64
    %value = func.call @chat_range(%options, %value_begin, %value_length) : (buffer, i64, i64) -> (buffer)
    func.call @chat_sampling_overlay(%value, %true, %configuration) : (buffer, i1, buffer)
    scf.yield %true : i1
  }
'''

new = '''  %sampling = buffer.constant utf8("sampling") : buffer
  // The deployment names this card's shard identity in the same options object
  // that carries the sampling defaults. Those two members belong to the
  // preparation program, which reads them itself, so the chat policy passes
  // over them instead of reporting them as unknown sampling options.
  %shards_member = buffer.constant utf8("inkling.shards") : buffer
  %shard_member = buffer.constant utf8("inkling.shard") : buffer
  %decomposable_member = buffer.constant utf8("inkling.sampling_decomposable") : buffer
  %true = scalar.constant true : i1
  %false = scalar.constant false : i1
  %seen = scf.for %i = [%c0 to %extent step %c1](%before = %false : i1) -> (i1) {
    %key_begin = view.load %records[%i, 0] : view<[%extent]x5xi64> -> i64
    %key_length = view.load %records[%i, 1] : view<[%extent]x5xi64> -> i64
    %key = func.call @chat_decode(%options, %key_begin, %key_length) : (buffer, i64, i64) -> (buffer)
    %is_sampling = func.call @chat_equal(%key, %sampling) : (buffer, buffer) -> (i1)
    %is_shards = func.call @chat_equal(%key, %shards_member) : (buffer, buffer) -> (i1)
    %is_shard = func.call @chat_equal(%key, %shard_member) : (buffer, buffer) -> (i1)
    %is_decomposable = func.call @chat_equal(%key, %decomposable_member) : (buffer, buffer) -> (i1)
    %identity_pair = scalar.ori %is_shards, %is_shard : i1
    %reserved = scalar.ori %identity_pair, %is_decomposable : i1
    %unique = scalar.xori %before, %true : i1
    %overlay = scalar.andi %is_sampling, %unique : i1
    %valid = scalar.ori %overlay, %reserved : i1
    func.call @chat_sampling_check(%valid) : (i1)
    %next = scf.if %overlay -> (i1) {
      %value_begin = view.load %records[%i, 2] : view<[%extent]x5xi64> -> i64
      %value_length = view.load %records[%i, 3] : view<[%extent]x5xi64> -> i64
      %value = func.call @chat_range(%options, %value_begin, %value_length) : (buffer, i64, i64) -> (buffer)
      func.call @chat_sampling_overlay(%value, %true, %configuration) : (buffer, i1, buffer)
      scf.yield %true : i1
    } else {
      scf.yield %before : i1
    }
    scf.yield %next : i1
  }
'''

if src.count(old) != 1:
    raise SystemExit("anchor found %d times, expected 1" % src.count(old))
open(path, "w").write(src.replace(old, new, 1))
print("patched %s" % path)
