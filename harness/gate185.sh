#!/bin/bash
# The acceptance gate for the full-split work (ld9.43.2).
#
# Measures every phase at two cards and at one, computes the ratio, and exits
# nonzero unless prefill and decode both reach the target. Every timed round is
# gated on a per-row correctness oracle inside the probes before its number is
# allowed to count: several earlier figures in this project were measured on
# corrupt output, and identical prompts cannot detect a bug that permutes rows,
# so the probes use distinct prompts of distinct lengths.
#
# Resident VRAM is reported alongside because it is the LEADING indicator for
# this work - a residency slice that took effect shows up there before it shows
# up in ms/token, and one that silently did nothing leaves it unchanged.
TARGET=${TARGET:-1.85}
cd /home/nexus/tp || exit 1
pgrep -x loom-serve >/dev/null && { echo "GATE ABORT: a server is already running"; exit 1; }
W=/home/nexus/tp/gate_work; rm -rf $W; mkdir -p $W

echo "### shard agreement at full row occupancy ###"
# Every row occupied is the only shape that exposes a shard disagreement: at
# ROWS=8 with four requests both cards agree by coincidence and pass.
SHARDS=2 ROWS=4 NREQ=4 PORT=9609 bash distinct_probe.sh GATE_SAT > $W/sat.txt 2>&1
SATOK=$(grep -c "=OK" /home/nexus/tp/out_GATE_SAT.txt 2>/dev/null)
SATBAD=$(grep -cE "=WRONG|=BROKEN|=FAIL" /home/nexus/tp/out_GATE_SAT.txt 2>/dev/null)
echo "  rows=4 nreq=4: OK=$SATOK BAD=$SATBAD"
if [ "${SATBAD:-1}" != "0" ] || [ "${SATOK:-0}" = "0" ]; then
  echo "GATE ABORT: the shards disagree at full row occupancy; timing from this build would be meaningless"
  exit 1
fi

echo "### two cards ###"
SHARDS=2 ROWS=8 PORT=9601 bash perf_probe.sh GATE_TP   > $W/tp.txt 2>&1
SHARDS=2 ROWS=4 PORT=9602 bash pp_probe.sh   GATE_PPTP > $W/pptp.txt 2>&1
grep -E "^  |resident" $W/tp.txt $W/pptp.txt | sed 's/^[^:]*:/  /'
echo "### one card ###"
SHARDS=1 ROWS=8 PORT=9603 bash perf_probe.sh GATE_N1   > $W/n1.txt 2>&1
SHARDS=1 ROWS=4 PORT=9604 bash pp_probe.sh   GATE_PPN1 > $W/ppn1.txt 2>&1
grep -E "^  |resident" $W/n1.txt $W/ppn1.txt | sed 's/^[^:]*:/  /'

python3 -I - "$TARGET" "$W" <<'PY'
import re,sys,os
target=float(sys.argv[1]); W=sys.argv[2]
def rd(n):
    p=os.path.join(W,n)
    return open(p).read() if os.path.exists(p) else ""
def one(txt,pat):
    m=re.search(pat,txt)
    return float(m.group(1)) if m else None
def oracle_ok(txt):
    # every "N/M ok" the probe printed must be complete; a round that failed
    # its oracle invalidates the number measured in that round
    checked=[l for l in txt.splitlines() if " ok" in l and "warm" not in l]
    bad=[(a,b) for l in checked for a,b in re.findall(r"(\d+)/(\d+) ok",l) if a!=b]
    return not bad, bad
rows=[]
tp,n1,pptp,ppn1 = rd("tp.txt"),rd("n1.txt"),rd("pptp.txt"),rd("ppn1.txt")
for label,t2,t1,pat,unit in (
    ("prefill",             pptp,ppn1,r"->\s*([\d.]+)\s*pp/s",              "pp/s"),
    ("single-stream decode",tp,  n1,  r"single-stream decode\s*:\s*([\d.]+)","tok/s"),
    ("2 concurrent",        tp,  n1,  r"2 concurrent\s*:\s*([\d.]+)",       "tok/s"),
    ("4 concurrent",        tp,  n1,  r"4 concurrent\s*:\s*([\d.]+)",       "tok/s")):
    rows.append((label,one(t2,pat),one(t1,pat),unit))
print("\n%-22s %12s %12s %8s" % ("phase","two cards","one card","ratio"))
print("-"*58)
gated={"prefill","single-stream decode"}
fails=[]; missing=[]
for label,a,b,unit in rows:
    if a is None or b is None:
        print("%-22s %12s %12s %8s" % (label,"-" if a is None else a,"-" if b is None else b,"MISSING"))
        missing.append(label); continue
    r=a/b
    mark=""
    if label in gated:
        mark = "  PASS" if r>=target else "  FAIL"
        if r<target: fails.append((label,r))
    print("%-22s %12.1f %12.1f %7.2fx%s" % (label,a,b,r,mark))
for nm,txt in (("two-card",tp),("one-card",n1)):
    ok,bad=oracle_ok(txt)
    if not ok:
        print("\nORACLE FAILURE in the %s run: %s - those numbers do not count" % (nm,bad))
        fails.append(("oracle:"+nm,0.0))
res=re.findall(r"card\d+=(\d+)MiB.*resident",tp+n1)
if res: print("\nresident: %s" % " ".join(m+"MiB" for m in res))
print()
if missing: print("GATE INCONCLUSIVE: no number for %s" % ", ".join(missing)); sys.exit(2)
if fails:
    print("GATE FAIL (target %.2fx): %s" % (target,", ".join("%s %.2fx"%(n,r) for n,r in fails)))
    sys.exit(1)
print("GATE PASS: prefill and decode both >= %.2fx one card" % target)
PY
