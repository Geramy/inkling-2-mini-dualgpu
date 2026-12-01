p = "/root/tp/HANDOFF.md"
s = open(p).read()

# --- 1. the reduce-side-only rule gains its missing precondition ----------
a = """**The reduce-side-only rule.** Only the reduce-side kernel must be split for
correctness. An unsplit `gate_up` leaves `act` fully populated and `down` still
sums a disjoint subset, so the result is right; an unsplit `down` doubles the FFN
contribution. Splitting `gate_up` is therefore optimisation, not correctness."""
b = """**The reduce-side-only rule, WITH THE PRECONDITION IT WAS MISSING.** Only the
reduce-side kernel must be split for correctness. An unsplit `gate_up` leaves
`act` fully populated and `down` still sums a disjoint subset, so the result is
right; an unsplit `down` doubles the FFN contribution. Splitting `gate_up` is
therefore optimisation, not correctness -

**...but only while the unsplit column-side kernel can still READ THE WHOLE
WEIGHT. Residency deletes that premise.** The moment a weight becomes per-card
resident, every kernel that reads it must know which slice it holds, and an
unsplit column-side kernel reads rows the card does not have. So "optimisation,
not correctness" flips to a correctness obligation as soon as the weight it
reads is sliced.

This is not hypothetical: it is why `gate_up_wmma` had to be channel-split
before `gate_up` could become resident. That kernel had **no `config.decl` and
no `config.get` at all** and a grid hardcoded to `workgroups(%c18, ...)` - the
full 1152 channels - so it could not be told which blocks it owned. It had been
filed as an optional optimisation for the whole life of the project, on the
strength of this rule as originally stated.

**The rule as first written actively invited that mistake**, and the mistake was
invisible: it needs sharding AND a prompt over 48 tokens simultaneously, which
no gate in this project produced. Whenever you make a weight resident, enumerate
every kernel that reads it before you slice it."""
assert s.count(a) == 1
s = s.replace(a, b, 1)

# --- 2. long prompts at N=2 as a REQUIRED gate ---------------------------
a2 = """Ten passing gates and two controls did not and could not catch any of them. Each
was found by structural reasoning, not by testing. **Treat "all gates pass" as
"the workload I ran is unchanged", never as "the change is correct".**"""
b2 = """Ten passing gates and two controls did not and could not catch any of them. Each
was found by structural reasoning, not by testing. **Treat "all gates pass" as
"the workload I ran is unchanged", never as "the change is correct".**

### REQUIRED, once the ring works: the LONG PROMPT set at N=2

Every gate in this project so far runs at **one shard**. The long digest reaches
the wmma paths, but only unsharded; the sharded runs have only ever been checked
for registration and commit, never for tokens.

That leaves a whole class uncovered, because a defect needs **sharding and a
prompt over 48 tokens at the same time** to appear. The `gate_up_wmma` case is
exactly that shape, and so is any future column-side kernel that is sliced
without being told its range.

**So the acceptance set for the N=2 milestone MUST include the long prompt set,
not just the core set.** The core set tops out at 29 prompt tokens and cannot
enter a wmma path at any shard count. A milestone declared green on the core set
alone would be a milestone that is wrong above 48 tokens, and nothing in the
harness would say so.

This is a requirement, not a suggestion."""
assert s.count(a2) == 1
s = s.replace(a2, b2, 1)
open(p, "w").write(s)
print("rule precondition and the required N=2 long-prompt gate recorded")
