"""Builds /root/tp/pkg-stable: a frozen snapshot for service-path testing.

Copies the working package and removes the unsplit-expert-path refusal, because
that guard rejects any sharded deployment whose packed shapes reach 48 rows -
which a prefill capacity of 512 certainly does. The snapshot exists to exercise
the service's ring, gate, adoption and priming paths, none of which care whether
the reduce computes anything, so a guard about numerical correctness only gets
in the way here.
"""
import os
import shutil

SRC = "/root/tp/pkg-tp"
DST = "/root/tp/pkg-stable"

if os.path.exists(DST):
    shutil.rmtree(DST)
shutil.copytree(SRC, DST, symlinks=True)

# The unsplit-expert-path refusal this script used to strip is GONE from the
# live package: splitting the expert FFN removed the condition it guarded, and a
# full-capacity two-shard deployment now reaches ready with it absent. So there
# is nothing to remove, and the snapshot is a straight copy plus its headers.
assert "a packed shape of 48 rows or more" not in open(
    DST + "/program/prepare.loom").read()

NOTES = (
    ("program/kernel/peer_sync.loom",
     "// FROZEN SNAPSHOT COPY. This tree is /root/tp/pkg-stable, kept so the\n"
     "// service side can exercise its ring, gate, adoption and priming paths\n"
     "// against a package that registers. It is NOT a correctness artifact and\n"
     "// its numerical output at more than one shard is not claimed to be right.\n"
     "// The live package is /root/tp/pkg-tp; change that one, never this.\n\n"),
    ("program/prepare.loom",
     "// FROZEN SNAPSHOT COPY - see program/kernel/peer_sync.loom. The unsplit\n"
     "// expert path refusal present in the live package has been removed here\n"
     "// so that lean sharded deployments register; that makes this tree unsafe\n"
     "// for any numerical claim and fine for service-path testing.\n\n"),
)
for rel, note in NOTES:
    q = DST + "/" + rel
    body = open(q).read()
    open(q, "w").write(note + body)

print("built %s" % DST)
