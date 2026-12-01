"""Calibrates the peer-await spin bound so an expiry can actually be observed.

WHY THIS IS THE FIRST THING TO MEASURE. bound_await_patch.py bounded the spin
at 16777216 iterations and wrote a diagnostic on expiry, but that record has
never been produced. The body of the bounded loop performs a system-scope
acquire atomic load, which has to miss this card's caches and reach the fabric,
so one iteration costs on the order of a microsecond. 16777216 of them is
therefore tens of seconds on a single lane, while the amdgpu compute watchdog
fires at ten. The spin is bounded and the bound has never once been reached:
the card is always reset first. That reconciles "a bounded spin should fall
through" with "the GPU stays busy until the watchdog resets it" - the bound is
real, it is simply far longer than the deadline that preempts it.

A bound that cannot be reached is not a bound, and the diagnostic behind it is
unreachable too. GATE_LIMIT sets it from the environment so a trial can pick a
value that retires well inside the watchdog, which turns the hang into a
completed request whose output says whether the rendezvous ever happened.
"""
import os
import sys

root = sys.argv[1]
path = root + "/kernel/peer_sync.loom"
src = open(path).read()

limit = os.environ.get("GATE_LIMIT", "1048576")
old = "  %limit = index.constant 16777216 : index"
new = "  %limit = index.constant " + limit + " : index"

if src.count(old) != 1:
    raise SystemExit("gate bound anchor matched " + str(src.count(old)) + " times, expected 1")
open(path, "w").write(src.replace(old, new, 1))
print("gate await bound = %s iterations" % limit)
