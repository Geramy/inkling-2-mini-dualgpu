"""Three-way residency classification over the GGUF accounting table."""
import re
import sys

rows = []
for ln in open(sys.argv[1]):
    m = re.match(r"^(\S+)\s+(\S+)\s+(\S+)\s+(\d+)\s+(\d+)\s+([\d.]+)\s*$", ln)
    if m:
        rows.append((m.group(1), m.group(2), int(m.group(5))))

# Column / output-row splits: contiguous in a row-major tensor, one or a few
# ranges, no preparer command beyond assembling them.
NO_REPACK = {
    "blk.ffn_gate_up_exps.weight",  # output rows per expert (gate half + up half)
    "blk.attn_q.weight",            # output rows = 24 heads x 128
    "blk.attn_k.weight",            # output rows = 8 heads x 128
    "blk.attn_v.weight",            # output rows = 8 heads x 128
    "blk.attn_gate.weight",         # output rows = per head, 3072
}
# Vocab split, contiguous, but only when the deployment asserts decomposable
# sampling via inkling.sampling_decomposable.
GATED = {"output.weight"}
# Row / K splits: a byte range WITHIN every row, so strided.
REPACK = {"blk.ffn_down_exps.weight", "blk.attn_output.weight"}

buckets = {"no-repack": 0, "gated-vocab": 0, "needs-repack": 0, "replicated": 0}
detail = {k: {} for k in buckets}
for name, t, b in rows:
    if name in NO_REPACK:
        k = "no-repack"
    elif name in GATED:
        k = "gated-vocab"
    elif name in REPACK:
        k = "needs-repack"
    else:
        k = "replicated"
    buckets[k] += b
    detail[k][name] = detail[k].get(name, 0) + b

tot = sum(buckets.values())
G = float(2 ** 30)
print("TOTAL accounted tensor bytes: %d (%.3f GiB)" % (tot, tot / G))
print("GGUF file size:               17629760736 (%.3f GiB)" % (17629760736 / G))
print("unaccounted (header, metadata, alignment padding): %d B (%.1f MiB)"
      % (17629760736 - tot, (17629760736 - tot) / 2.0 ** 20))
print()
for k in ("no-repack", "gated-vocab", "needs-repack", "replicated"):
    print("%-13s %16d  %8.3f GiB  %5.1f%%"
          % (k, buckets[k], buckets[k] / G, 100.0 * buckets[k] / tot))
    for n, b in sorted(detail[k].items(), key=lambda x: -x[1]):
        print("              %-44s %8.4f GiB" % (n, b / G))
print()

spl = buckets["no-repack"] + buckets["gated-vocab"]
rep = buckets["needs-repack"]
for n in (2, 4):
    w1 = tot - spl * (n - 1) / float(n)
    w2 = tot - (spl + rep) * (n - 1) / float(n)
    print("per-card WEIGHT bytes at N=%d:" % n)
    print("  today                              %8.3f GiB" % (tot / G))
    print("  wave 1, no repack needed           %8.3f GiB   frees %7.3f GiB"
          % (w1 / G, (tot - w1) / G))
    print("  wave 1 + down/attn_output repack   %8.3f GiB   frees %7.3f GiB"
          % (w2 / G, (tot - w2) / G))
    print("  irreducible replicated floor       %8.3f GiB" % (buckets["replicated"] / G))
    print()
