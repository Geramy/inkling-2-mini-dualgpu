# Start here

**Read [`docs/HANDOFF.md`](docs/HANDOFF.md) before doing anything.** It has access,
hardware, the directory map, how to build, how to run, what is already proven,
what has been refuted, the ranked open work, and the traps.

To turn the server on or off, see [`docs/SERVICE.md`](docs/SERVICE.md).

Then [`docs/HANDOFF-detail.md`](docs/HANDOFF-detail.md) — the long-form
measurement log — to check whether a specific experiment was already tried. Note
it describes a retired patch-script workflow and paths on a deleted VM, so its
mechanics are stale even where its measurements are not.

## What this repo is

A tensor-parallel split of the Inkling-2-Mini Loom program across two AMD Radeon
AI PRO R9700 cards (gfx1201), served by `loom-serve` from the ROCm `hrx-system`
stack. The model's forward pass is **Loom source shipped with the model**, so the
split is implemented by editing kernels, not by configuring a framework.

```
program/           the tensor-parallel program — THE SOURCE OF RECORD
package/           the rest of the served package (weights.loom, model.json, …)
harness/           probes, the acceptance gate, the static scope checker
deploy/            device and deployment descriptors
docs/              start with HANDOFF.md
```

The single-card program it was derived from is on the `upstream` branch:
`git diff upstream main -- program`.

## Task tracking

This project uses beads-rs (`bd`) as the system of record for plans, tasks
and findings. Before substantial work, create the epic and its child tasks with
acceptance criteria; record every finding — including refutations — in the bead
it belongs to, with file:line citations and the arithmetic behind any performance
claim; close a bead with the number or citation that settled it. The database
lives in `.beads/` (issues are exported to a shared store); run `bd list` /
`bd show <id>` to inspect it.

## Rules that are not negotiable

**Nothing** written into this or any repo — code, comments, commit messages, PR
descriptions, changelogs — may reference AI assistance, or name any AI vendor,
model or tool. No co-author trailers, no session or task links, no generated-with
notices, no robot emoji. A commit message is a subject line and a body describing
the change; it ends at the last line of real content.

**Edit `program/` directly. Never write a patch script.** The work was once a
chain of 35 scripts replayed against a pristine copy, which meant the artifact
that actually ran existed nowhere. That is retired; the scripts are in git
history.

**Verification order**, in full, every time:

1. edit `program/…`
2. `python3 -I harness/scopecheck.py <file>` — must pass
3. install (`rebuild.sh` on the host)
4. **one two-shard request** — the program parses *lazily at first request*, so a
   successful registration proves nothing
5. correctness on four distinct prompts of **distinct lengths**, repeated and
   **serialized**
6. `TARGET=1.85 bash gate185.sh`

**One trial per card pair.** The GPU host is shared; two servers each asking a
29 GiB pool on a 32 GiB card produce garbage that looks exactly like a model bug.

**Never reload `amdgpu` or reset a GPU.** Reboot the host to recover a wedged card.

**No option gates on the serving path.** A proven path becomes the default.

**Near-zero comments.** Comment only what the code cannot say for itself — a
constraint a future reader would otherwise undo. Reasoning belongs in the issue
tracker, not the tree.

**State a number only if a run produced it.** Never present an estimate or a
derivation as a measurement, and when a run contradicts an earlier claim, correct
it rather than quietly moving on. Record refutations as carefully as confirmations
— eleven hypotheses have died here, and the record of them is what stops the next
person re-running them.

## Before you trust a ratio

The one-card baseline on this host has drifted down across runs — 105 → 102.5 →
99.9 tok/s and 4,880 → 4,313 → 3,852 pps. Every ratio inflates on a shrinking
denominator, and nobody has explained the drift. **Compare two-card absolutes**
and say so.
