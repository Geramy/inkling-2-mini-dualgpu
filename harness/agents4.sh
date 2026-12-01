#!/bin/bash
# Config + verify N=2 tensor parallelism for R concurrent long-context agents.
# Generates its own descriptors, registers both shards, then runs timed rounds
# on ONE warm server: warm -> A(32) -> B(232) -> concurrent(R pairs).
# Decode rate comes from (B-A)/200 so load and prefill cancel out.
CTX=${1:-262144}; ROWS=${2:-4}; LABEL=${3:-A4}; POOL=${4:-29gib}
NREQ=${NREQ:-$ROWS}; MAXTOK=${MAXTOK:-232}; STAGGER=${STAGGER:-0}
PORT=${PORT:-9993}
BIN=/root/src/hrx-system/bazel-bin/loom/src/loom/tools/loom-serve/loom-serve
cd /root/tp
exec > >(tee /root/tp/out_$LABEL.txt) 2>&1
LOG=/root/tp/t_$LABEL.log
echo "[$LABEL] ctx=$CTX rows=$ROWS pool=$POOL nreq=$NREQ maxtok=$MAXTOK stagger=${STAGGER}s"

python3 -I - "$CTX" "$ROWS" "$POOL" <<'PY'
import json,sys
ctx,rows,pool=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3]
dev={"devices":{"gpu0":{"uri":"amdgpu://0"},"gpu1":{"uri":"amdgpu://1"}},"pools":{}}
for i in (0,1):
    dev["pools"]["store.%d"%i]={"devices":["gpu%d"%i],"placement":{"device":"gpu%d"%i},"memory_bytes":pool}
    dev["pools"]["ring.%d"%i]={"devices":["gpu0","gpu1"],"placement":{"device":"gpu%d"%i},"memory_bytes":"64mib"}
json.dump(dev,open("/root/tp/devices-a4.json","w"),indent=1)
for i in (0,1):
    d={"name":"tp%d"%i,"device":"gpu%d"%i,"pool":"store.%d"%i,"ring_pool":"ring.%d"%i,
       "model":{"path":"/root/tp/pkg-tp/model.json","preset":"chat-r9700"},
       "definition":{"kind":"text","context_capacity":ctx,"rows":rows},
       "shards":2,"shard":i}
    json.dump(d,open("/root/tp/deploy-a4-s%d.json"%i,"w"),indent=1)
print("descriptors written: ctx=%d rows=%d pool=%s"%(ctx,rows,pool))
PY

vram () { for c in card0 card2; do u=$(cat /sys/class/drm/$c/device/mem_info_vram_used); echo -n "$c=$((u/1048576))MiB "; done; echo "[$1]"; }
QS=("Count from 1 to 400, one number per line, nothing else." \
    "List the first 200 prime numbers, comma separated, nothing else." \
    "Write the alphabet 40 times in a row, nothing else." \
    "Count down from 500 to 1, one number per line, nothing else.")

round () {  # $1=name $2=nreq $3=maxtok $4=stagger
  local RN=$1 N=$2 MT=$3 SG=$4 CPIDS="" S E EL TOT=0 AGREE=1 r m
  S=$(date +%s%N)
  for r in $(seq 0 $((N-1))); do
    local Q="${QS[$((r % 4))]}"
    for m in tp0 tp1; do
      ( timeout 1200 curl -s --max-time 1190 -X POST http://127.0.0.1:$PORT/v1/chat/completions \
        -H "Content-Type: application/json" \
        -d "{\"model\":\"$m\",\"messages\":[{\"role\":\"user\",\"content\":\"$Q\"}],\"max_tokens\":$MT,\"temperature\":0}" \
        > /tmp/a4_${LABEL}_${RN}_r${r}_$m 2>&1 ) & CPIDS="$CPIDS $!"
    done
    [ "$SG" != "0" ] && sleep $SG
  done
  wait $CPIDS
  E=$(date +%s%N); EL=$(( (E-S)/1000000 ))
  for r in $(seq 0 $((N-1))); do
    for m in tp0 tp1; do
      python3 -I -c 'import json,sys
try:
  o=json.load(open(sys.argv[1])); u=o.get("usage",{}); c=o["choices"][0]
  print("[%s] %s row%s %s prompt=%s completion=%s finish=%s" % (sys.argv[3],sys.argv[4],sys.argv[2],sys.argv[5],u.get("prompt_tokens"),u.get("completion_tokens"),c.get("finish_reason")))
except Exception as e: print("[%s] %s row%s %s UNPARSEABLE %s" % (sys.argv[3],sys.argv[4],sys.argv[2],sys.argv[5],open(sys.argv[1]).read()[:160]))' \
        /tmp/a4_${LABEL}_${RN}_r${r}_$m $r $LABEL $RN $m
    done
    T=$(python3 -I -c 'import json,sys
try: print(json.load(open(sys.argv[1]))["usage"]["completion_tokens"])
except Exception: print(0)' /tmp/a4_${LABEL}_${RN}_r${r}_tp0)
    TOT=$((TOT+T))
    if diff <(sed 's/"model":"tp[01]"/"model":"X"/' /tmp/a4_${LABEL}_${RN}_r${r}_tp0) \
            <(sed 's/"model":"tp[01]"/"model":"X"/' /tmp/a4_${LABEL}_${RN}_r${r}_tp1) >/dev/null; then
      echo "[$LABEL] $RN row$r SHARDS AGREE"
    else
      echo "[$LABEL] $RN row$r SHARDS DIFFER"; AGREE=0
    fi
  done
  echo "[$LABEL] ROUND $RN nreq=$N maxtok=$MT stagger=$SG elapsed_ms=$EL tokens=$TOT agreement=$([ $AGREE = 1 ] && echo ALL_AGREE || echo MISMATCH)"
  echo "$RN $EL $TOT" >> /tmp/a4_${LABEL}_rounds
}

rm -f /tmp/a4_${LABEL}_rounds
vram before
setsid nohup $BIN --devices=/root/tp/devices-a4.json --workers=8 --listen=127.0.0.1:$PORT > $LOG 2>&1 &
SPID=$!
for i in $(seq 1 40); do sleep 2; timeout 5 curl -s --max-time 4 http://127.0.0.1:$PORT/readyz >/dev/null 2>&1 && break; done
echo "[$LABEL] server pid $SPID readyz after ${i}x2s"
D=$(dmesg 2>/dev/null | wc -l)
OK=1
for i in 0 1; do
  R=$(timeout 600 curl -s --max-time 590 -X POST http://127.0.0.1:$PORT/v1/models/register \
      -H "Content-Type: application/json" --data-binary @deploy-a4-s$i.json)
  S=$(printf '%s' "$R" | python3 -I -c 'import json,sys
t=sys.stdin.read()
try: print(json.loads(t).get("loom",{}).get("registration") or "ERR")
except Exception: print("EMPTY")')
  echo "[$LABEL] reg s$i: $S"
  [ "$S" = "registered" ] || { OK=0; echo "[$LABEL] body: $(printf '%s' "$R" | head -c 700)"; }
done
[ "$OK" = "1" ] || { vram afterfail; kill -9 $SPID 2>/dev/null; sleep 8; vram cleaned; echo "[$LABEL] INVALID - registration refused"; exit 1; }
sleep 20
for m in tp0 tp1; do
  P=$(timeout 15 curl -s --max-time 12 http://127.0.0.1:$PORT/v1/models/$m | python3 -I -c 'import json,sys
t=sys.stdin.read()
try:
  o=json.loads(t); print("GONE" if "error" in o else (o.get("loom",{}).get("registration") or "?"))
except Exception: print("EMPTY")')
  echo "[$LABEL] $m phase: $P"; [ "$P" = "ready" ] || OK=0
done
[ "$OK" = "1" ] || { vram afterfail; kill -9 $SPID 2>/dev/null; sleep 8; vram cleaned; echo "[$LABEL] INVALID - never ready"; exit 1; }

round warm 1 8 0
vram resident_after_load
round A 1 32 0
round B 1 232 0
vram after_single
round conc $NREQ $MAXTOK $STAGGER
vram after_concurrent

python3 -I - < /tmp/a4_${LABEL}_rounds <<'PY'
import sys
d={}
for ln in sys.stdin:
    p=ln.split()
    if len(p)==3: d[p[0]]=(int(p[1]),int(p[2]))
if "A" in d and "B" in d:
    dt=d["B"][0]-d["A"][0]; dn=d["B"][1]-d["A"][1]
    if dt>0 and dn>0:
        print("[DECODE] single-stream %d tokens in %dms -> %.2f tok/s (%.1f ms/token)"%(dn,dt,dn*1000.0/dt,dt*1.0/dn))
if "conc" in d:
    el,tok=d["conc"]
    if el>0: print("[DECODE] concurrent aggregate %d tokens in %dms -> %.2f tok/s"%(tok,el,tok*1000.0/el))
PY
N=$(dmesg 2>/dev/null | tail -n +$((D+1)) | grep -c "page fault")
echo "[$LABEL] new page faults: $N"
kill -9 $SPID 2>/dev/null; sleep 8
vram cleaned
ps -eo pid,args | grep -q "[l]oom-serve" && echo "[$LABEL] WARNING server still alive" || echo "[$LABEL] cards clean"
