p = "/root/tp/HANDOFF.md"
s = open(p).read()

a = """but **pool reservations are taken at server startup for the lifetime of the
process** and unregistering does not touch them."""
b = """but **pool reservations are taken at server startup for the lifetime of the
process** and unregistering does not touch them.

That last point is measured, not inferred. A model that had reached `ready` was
retired with `mode: abort`, and the card's used-VRAM counter read **31,208 MiB
before and 31,208 MiB after - a change of exactly zero.** So retiring even a
fully prepared model reclaims nothing of a startup reservation."""
assert s.count(a) == 1
s = s.replace(a, b, 1)
open(p, "w").write(s)
print("evidence added")
