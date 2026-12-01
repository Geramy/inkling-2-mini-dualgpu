"""Reports SSA values used in a .loom region that the region does not define.

A kernel.def's launch-config block and its launch body are SIBLING regions that
do not see each other - which is why peer_sync.loom's accumulate body already
redefines %threads instead of inheriting it, and why a band count declared as a
kernel.def parameter is not visible to the body. That is the error class this
catches: a name defined in one region and used in another.

Regions: func.def bodies, command.def bodies, kernel.def config blocks, and
kernel.def launch bodies. Nested scf blocks are treated as part of the enclosing
region, which is conservative for shadowing but exact for cross-region leaks.

usage: python3 -I scopecheck.py FILE...
exit 1 if anything is undefined or used before its definition.
"""
import re
import sys

NAME = r"%[A-Za-z_][A-Za-z0-9_]*"
DEF_LHS = re.compile(r"^\s*(" + NAME + r"(?:\s*,\s*" + NAME + r")*)\s*=")
LOOP = re.compile(r"\bscf\.(?:for|while)\b")
BOUND = re.compile(r"(" + NAME + r")\s*=")
DO_ARGS = re.compile(r"\bdo\s*\(([^)]*)\)")
CFG_BLOCK = re.compile(r"^\s*\^[A-Za-z0-9_]+\s*\(([^)]*)\)\s*:")
TYPED_ARG = re.compile(r"(" + NAME + r")\s*:")
ANY_NAME = re.compile(NAME)
ATTRS = re.compile(r"\{[^{}]*\}")


def strip_line(line):
    """Drop comments and balanced inline attribute dicts before brace counting."""
    line = line.split("//", 1)[0]
    while True:
        reduced = ATTRS.sub("", line)
        if reduced == line:
            return reduced
        line = reduced


def header_params(text):
    """Typed parameters in a region header's parentheses."""
    return [m.group(1) for m in TYPED_ARG.finditer(text)]


def line_defs(line):
    out = []
    m = DEF_LHS.search(line)
    if m:
        out += ANY_NAME.findall(m.group(1))
    # An scf.for/scf.while header binds its induction variable and every
    # loop-carried value, each written "%name = %initial : type".
    if LOOP.search(line):
        tail = line[LOOP.search(line).start():]
        out += BOUND.findall(tail)
    m = DO_ARGS.search(line)
    if m:
        out += header_params(m.group(1))
    # CFG form: a basic-block label binds its own arguments.
    m = CFG_BLOCK.match(line)
    if m:
        out += header_params(m.group(1))
    return out


def line_uses(line, defs_on_line):
    """Names referenced as operands, minus the ones this line binds."""
    body = line
    m = DEF_LHS.search(line)
    if m:
        body = line[m.end():]
    bound = set(defs_on_line)
    return [n for n in ANY_NAME.findall(body) if n not in bound]


class Region:
    def __init__(self, label, first_line, params):
        self.label = label
        self.first_line = first_line
        self.defs = {}
        for p in params:
            self.defs.setdefault(p, first_line)
        self.uses = []

    def record(self, lineno, line):
        d = line_defs(line)
        for name in d:
            self.defs.setdefault(name, lineno)
        for name in line_uses(line, d):
            self.uses.append((name, lineno))

    def problems(self):
        out = []
        for name, lineno in self.uses:
            if name not in self.defs:
                out.append((lineno, name, "undefined in this region"))
            elif self.defs[name] > lineno:
                out.append((lineno, name,
                            "used before its definition at line %d"
                            % self.defs[name]))
        return out


def regions_of(path):
    lines = open(path).read().split("\n")
    out = []
    current = None
    depth = 0
    for i, raw in enumerate(lines, start=1):
        line = strip_line(raw)
        if current is None:
            kind = None
            if re.match(r"^\s*func\.def\b", line):
                kind = "func.def"
            elif re.match(r"^\s*command\.def\b", line):
                kind = "command.def"
            elif re.match(r"^\s*kernel\.def\b", line):
                kind = "kernel.def"
            if kind is None or "{" not in line:
                continue
            name = re.search(r"@([A-Za-z_][A-Za-z0-9_.]*)", line)
            name = name.group(1) if name else "?"
            label = ("%s @%s config" % (kind, name) if kind == "kernel.def"
                     else "%s @%s" % (kind, name))
            current = Region(label, i, header_params(line))
            current.record(i, line)
            depth = line.count("{") - line.count("}")
            continue
        # A '} launch(' line closes the config region and opens the body.
        if depth == 1 and re.search(r"\}\s*launch\s*\(", line):
            out.append(current)
            args = re.search(r"launch\s*\(([^)]*)\)", line)
            label = current.label.replace(" config", " body")
            current = Region(label, i, header_params(args.group(1) if args else ""))
            depth = 1
            continue
        depth += line.count("{") - line.count("}")
        if depth <= 0:
            out.append(current)
            current = None
            continue
        current.record(i, line)
    if current is not None:
        out.append(current)
    return out


def main(paths):
    bad = 0
    for path in paths:
        regions = regions_of(path)
        total_defs = sum(len(r.defs) for r in regions)
        total_uses = sum(len(r.uses) for r in regions)
        found = []
        for r in regions:
            for lineno, name, why in r.problems():
                found.append((lineno, name, why, r.label))
        print("%s: %d regions, %d definitions, %d operand references"
              % (path, len(regions), total_defs, total_uses))
        for lineno, name, why, label in sorted(found):
            print("  %s:%d: %s %s  [%s]" % (path, lineno, name, why, label))
        if found:
            bad += len(found)
        else:
            print("  OK: every operand is defined in its own region, "
                  "before first use")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
