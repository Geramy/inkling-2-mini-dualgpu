"""Refuses a sharded deployment whose shapes would reach an unsplit expert path.

A dispatch cannot refuse at run time - @require belongs to the "input"
capability the preparation and control programs import, not to a command - so
the refusal has to happen where the shapes are declared, which is here. That is
the better place anyway: a deployment that cannot be correct should fail to load
rather than fail per request.

hooks_experts.loom selects the expert path by row count. The wmma pair is taken
at 48 rows or more and does not yet honour inkling.expert_block_first and
inkling.expert_block_count, so a sharded run reaching it would contract the full
expert channel range on every card and the reduce would then ADD two complete
results rather than completing a partial sum - a doubled feed-forward
contribution, which is plausible-looking output rather than a failure. This
guard converts that into a named refusal.

Remove it when the wmma pair is split, not before: it is the only thing standing
between a long prompt and quietly wrong numbers.

The standing lesson behind it, which is worth more than the guard: a
byte-identity or token-equality gate bounds only the workload the harness
produces. This project has now found three defects invisible to its own gates -
a destination stride wrong only above one shard, a flag protocol step missing
only across consecutive reduces, and this path reachable only above 48 prompt
tokens. Every new code path needs either a workload that reaches it or a guard
that refuses it.
"""
import sys

p = sys.argv[1] + "/prepare.loom"
s = open(p).read()

old = '''  %shards_key = buffer.constant utf8("inkling.shards") : buffer
  func.call @config_i64(%stage, %shards_key, %shards) : (i32, buffer, i64)'''
new = '''  // A shape of 48 rows or more selects the wmma expert pair, which does not
  // honour the per-card expert block range. Refuse rather than double the
  // feed-forward contribution of every token in such a shape.
  %wmma_rows = scalar.constant 48 : i64
  %reaches_wmma = scalar.cmpi uge, %tokens, %wmma_rows : i64
  %many_shards = scalar.cmpi ugt, %shards, %one_block : i64
  %unsplit_path = scalar.andi %reaches_wmma, %many_shards : i1
  %path_true = scalar.constant true : i1
  %path_ok = scalar.xori %unsplit_path, %path_true : i1
  %path_ok32 = scalar.extui %path_ok : i1 to i32
  %path_error = buffer.constant utf8("a packed shape of 48 rows or more selects the wmma expert path, which does not yet honour the per-card expert block range, so it cannot be sharded") : buffer
  func.call @require(%path_ok32, %path_error) : (i32, buffer)
  %shards_key = buffer.constant utf8("inkling.shards") : buffer
  func.call @config_i64(%stage, %shards_key, %shards) : (i32, buffer, i64)'''

if s.count(old) != 1:
    raise SystemExit("anchor %d/1" % s.count(old))
open(p, "w").write(s.replace(old, new, 1))
print("patched prepare.loom (unsplit expert path refusal)")
