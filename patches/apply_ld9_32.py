"""Applies the ld9.32 patch set to a repo root, in document order.

File resolution ignores the section headings on purpose: for each old_string we
locate the one file under the serve tree that contains it EXACTLY ONCE. Headings
sometimes name two files for one section ("pending_queue.h / pending_queue.c"),
and a heading is prose while an anchor is ground truth. A pair that matches zero
files, or more than one, is a hard error rather than a guess.
"""
import os, re, sys

ROOT = sys.argv[1].rstrip("/")
PATCHES = sys.argv[2].rstrip("/")
SERVE = os.path.join(ROOT, "loom/src/loom/serve")

CAND = []
for dirpath, _dirs, files in os.walk(SERVE):
    for f in files:
        if f.endswith((".c", ".h", ".cc", ".bazel")):
            CAND.append(os.path.join(dirpath, f))

FENCE = re.compile(r"```(?:[a-z]*)\n(.*?)```", re.S)


def sections(text):
    out, cur, name = [], [], None
    for line in text.split("\n"):
        if line.startswith("## "):
            if name is not None:
                out.append((name, "\n".join(cur)))
            name, cur = line[3:].strip(), []
        else:
            cur.append(line)
    if name is not None:
        out.append((name, "\n".join(cur)))
    return out


def resolve(old):
    hits = [p for p in CAND if open(p, errors="replace").read().count(old) == 1]
    if len(hits) != 1:
        raise SystemExit("  RESOLVE FAILED (%d candidates) for:\n%s" % (len(hits), old[:200]))
    return hits[0]


applied = created = 0
for pf in sorted(os.listdir(PATCHES)):
    if not re.match(r"^0[1-7]-", pf):
        continue
    text = open(os.path.join(PATCHES, pf)).read()
    print("== %s" % pf)
    for name, body in sections(text):
        if name.startswith("Verification"):
            continue
        blocks = FENCE.findall(body)
        if "NEW FILE" in name:
            m = re.search(r"`([^`]+)`", name)
            if not m or not blocks:
                raise SystemExit("  NEW FILE section without path or body: %s" % name)
            dest = os.path.join(ROOT, m.group(1))
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            if os.path.exists(dest):
                print("   skip existing %s" % m.group(1))
            else:
                open(dest, "w").write(blocks[0])
                print("   created %s (%d lines)" % (m.group(1), blocks[0].count("\n")))
                created += 1
            continue
        # pair up old/new markers in document order
        marks = [(mm.start(), mm.group(1)) for mm in re.finditer(r"\*\*(old_string|new_string)\*\*", body)]
        for i in range(len(marks) - 1):
            if marks[i][1] != "old_string" or marks[i + 1][1] != "new_string":
                continue
            # A section may contain a RETRACTED anchor followed by the correct
            # one in prose ("no, that string is in X, use this instead"), so
            # consider every block between the two markers and take the last
            # that resolves. Order matters: prefer the latest correction.
            cands = [mm.group(1) for mm in FENCE.finditer(body[marks[i][0]:marks[i + 1][0]])]
            news = FENCE.search(body, marks[i + 1][0])
            if not cands or not news:
                continue
            new = news.group(1)
            if any(open(p2, errors="replace").read().count(new) >= 1 for p2 in CAND):
                print("   already applied (new_string present), skipping")
                continue
            # A short anchor can be unique WITHIN its file and still occur in
            # several files tree-wide (an include line, for instance). The
            # section heading names the file, so prefer candidates whose
            # basename the heading mentions before falling back to tree-wide
            # uniqueness.
            named = [b for b in re.findall(r"`([^`]+)`", name)]
            bases = {os.path.basename(b) for b in named}
            path = old = None
            for c in reversed(cands):
                hits = [p2 for p2 in CAND if open(p2, errors="replace").read().count(c) == 1]
                if len(hits) > 1 and bases:
                    narrowed = [h for h in hits if os.path.basename(h) in bases]
                    if len(narrowed) == 1:
                        hits = narrowed
                if len(hits) == 1:
                    path, old = hits[0], c
                    break
            if path is None:
                raise SystemExit("  RESOLVE FAILED for every candidate in section %r:\n%s" % (name, cands[-1][:200]))
            src = open(path).read()
            open(path, "w").write(src.replace(old, new, 1))
            print("   patched %s" % os.path.relpath(path, ROOT))
            applied += 1

print("applied %d edits, created %d files" % (applied, created))
