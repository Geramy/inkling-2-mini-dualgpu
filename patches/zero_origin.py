"""Zero one per-card origin AS PUBLISHED TO THE KERNELS, leaving every
declaration and residency computation untouched.

Forcing an origin to zero gives wrong output on purpose. The test is only
whether the GPU page fault disappears, which names the origin whose kernel
consumer indexes out of its local allocation. Patching the @config_i64 publish
site rather than the derivation keeps resident bytes byte-identical between
trials, so a vanished fault cannot be explained by a changed residency set.
"""
import sys

which = sys.argv[1]
p = "/root/tp/pkg-tp/program/prepare.loom"
s = open(p).read()

sites = {
    "kv":     "func.call @config_i64(%stage, %kv_first_key, %kv_first)",
    "heads":  "func.call @config_i64(%stage, %query_first_key, %query_first)",
    "vocab":  "func.call @config_i64(%stage, %vocab_first_key, %vocab_first)",
    "expert": "func.call @config_i64(%stage, %first_key, %block_first)",
}
if which not in sites:
    raise SystemExit("unknown origin %r; have %s" % (which, sorted(sites)))

old = sites[which]
if s.count(old) != 1:
    raise SystemExit("anchor for %s matched %d times, expected 1" % (which, s.count(old)))

# Replace only the value argument with %no_block (scalar.constant 0, in scope
# from line ~202 and dominating all four publish sites).
head, _, tail = old.rpartition(", ")
new = head + ", %no_block)"
assert new.endswith(", %no_block)"), new
s = s.replace(old, new, 1)
open(p, "w").write(s)
print("ZEROED published origin %s -> %%no_block (residency unchanged)" % which)
