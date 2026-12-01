p = "/root/tp/HANDOFF.md"
s = open(p).read()
a = """**CORRECTION: THAT IS WRONG, AND SO WAS THE MEASUREMENT I OFFERED FOR IT.**
Retiring a model DOES release its memory. Measured cleanly later:

    card2  21,770 MiB  ->    154 MiB   on retiring a prepared model
    card0  23,261 MiB  ->    834 MiB   on retiring a prepared model
"""
b = """**CORRECTION: THAT IS WRONG, AND SO WAS THE MEASUREMENT I OFFERED FOR IT.
WHAT RETIREMENT RELEASES DEPENDS ON THE POOL'S BACKING.** Measured both ways:

    pool_backing: fixed          card2  21,770 MiB  ->    154 MiB   (released)
                                 card0  23,261 MiB  ->    834 MiB   (released)
    elastic + memory_bytes       card2  17,518 MiB  -> 17,100 MiB   (RETAINED)

So on fixed backing retirement returns nearly everything, and on an elastic
budgeted pool - which is what the real `shard.N` pools use - the pool keeps it
and only a few hundred MiB come back. **Sequential measurement arms on one
elastic server are therefore contaminated by the previous arm**, which is how
the second arm of the wave 1 commit measurement was spoiled.

My first claim here ("frees nothing") was contaminated evidence; my correction
to it ("releases") was over-broad from a single backing. Both were stated more
confidently than one configuration can support.
"""
assert s.count(a) == 1
s = s.replace(a, b, 1)
open(p, "w").write(s)
print("retirement claim corrected to be backing-specific")
