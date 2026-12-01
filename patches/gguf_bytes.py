"""Exact per-tensor byte accounting from a GGUF tensor index."""
import struct
import sys

path = sys.argv[1]
f = open(path, "rb")


def u32():
    return struct.unpack("<I", f.read(4))[0]


def u64():
    return struct.unpack("<Q", f.read(8))[0]


def i64():
    return struct.unpack("<q", f.read(8))[0]


def gstr():
    n = u64()
    return f.read(n).decode("utf-8", "replace")


# GGUF value type ids
T_U8, T_I8, T_U16, T_I16, T_U32, T_I32, T_F32, T_BOOL, T_STR, T_ARR, T_U64, T_I64, T_F64 = range(13)
FIXED = {T_U8: 1, T_I8: 1, T_U16: 2, T_I16: 2, T_U32: 4, T_I32: 4, T_F32: 4,
         T_BOOL: 1, T_U64: 8, T_I64: 8, T_F64: 8}


def skip_value(t):
    if t in FIXED:
        f.read(FIXED[t])
    elif t == T_STR:
        gstr()
    elif t == T_ARR:
        et = u32()
        n = u64()
        if et in FIXED:
            f.read(FIXED[et] * n)
        elif et == T_STR:
            for _ in range(n):
                gstr()
        else:
            raise SystemExit("nested array type %d" % et)
    else:
        raise SystemExit("unknown value type %d" % t)


magic = f.read(4)
assert magic == b"GGUF", magic
version = u32()
n_tensors = u64()
n_kv = u64()
alignment = 32
kv = {}
for _ in range(n_kv):
    key = gstr()
    t = u32()
    if key == "general.alignment" and t == T_U32:
        alignment = u32()
        kv[key] = alignment
    else:
        skip_value(t)

# (block_elems, block_bytes) per ggml type id
TYPES = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50), 20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136), 24: ("I8", 1, 1),
    25: ("I16", 1, 2), 26: ("I32", 1, 4), 27: ("I64", 1, 8), 28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56), 30: ("BF16", 1, 2),
    36: ("TQ1_0", 256, 54), 37: ("TQ2_0", 256, 66),
    38: ("MXFP4", 32, 17), 39: ("NVFP4_16", 16, 9),
    # Four 16-value units share one 36-byte block with a common scale, per
    # program/lib/inkling/experts_common.loom. Checks out exactly against the
    # dispatch views: 2304*2304*128 elements / 64 * 36 = 382,205,952 bytes.
    40: ("NVFP4", 64, 36),
}

rows = []
unknown = {}
for _ in range(n_tensors):
    name = gstr()
    nd = u32()
    dims = [u64() for _ in range(nd)]
    tid = u32()
    off = u64()
    elems = 1
    for d in dims:
        elems *= d
    if tid in TYPES:
        tname, be, bb = TYPES[tid]
        nbytes = elems // be * bb
        if elems % be:
            nbytes += bb
    else:
        tname, nbytes = "TYPE%d" % tid, None
        unknown[tid] = unknown.get(tid, 0) + 1
    rows.append((name, dims, tname, tid, nbytes, off))

print("gguf v%d, %d tensors, alignment %d" % (version, n_tensors, alignment))
if unknown:
    print("UNKNOWN TYPE IDS (bytes not computed):", unknown)

total = sum(r[4] for r in rows if r[4])
print("sum of computed tensor bytes: %d (%.3f GiB)" % (total, total / 2 ** 30))
print()


def family(name):
    parts = name.split(".")
    if parts[0] == "blk":
        return ".".join(["blk"] + parts[2:])
    return name


agg = {}
for name, dims, tname, tid, nbytes, off in rows:
    k = (family(name), tname, tuple(dims))
    a = agg.setdefault(k, [0, 0])
    a[0] += 1
    a[1] += nbytes or 0

print("%-44s %-8s %-22s %5s %16s %10s" % ("tensor", "type", "dims", "count", "total bytes", "GiB"))
for (fam, tname, dims), (cnt, b) in sorted(agg.items(), key=lambda x: -x[1][1]):
    print("%-44s %-8s %-22s %5d %16d %10.4f"
          % (fam, tname, "x".join(str(d) for d in dims), cnt, b, b / 2 ** 30))
