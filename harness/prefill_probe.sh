#!/bin/bash
# Is multi-row batching correct? Same known-good prompt on every row, oracle =
# the string 391 appearing in the answer. SHARDS=1 runs one card with no peer
# reduce at all; SHARDS=2 runs tensor parallel. Foreground, teed, killed by PID.
CTX=${CTX:-262144}; ROWS=${ROWS:-4}; LABEL=${1:-BP}; POOL=${POOL:-29gib}
SHARDS=${SHARDS:-2}; NREQ=${NREQ:-4}; MAXTOK=${MAXTOK:-200}; STAGGER=${STAGGER:-0}
PORT=${PORT:-9994}
BIN=/root/src/hrx-system/bazel-bin/loom/src/loom/tools/loom-serve/loom-serve
cd /root/tp
exec > >(tee /root/tp/out_$LABEL.txt) 2>&1
LOG=/root/tp/t_$LABEL.log
Q="What is 17 * 23?"
echo "[$LABEL] shards=$SHARDS ctx=$CTX rows=$ROWS pool=$POOL nreq=$NREQ maxtok=$MAXTOK stagger=${STAGGER}s"

python3 -I - "$CTX" "$ROWS" "$POOL" "$SHARDS" <<'PY'
import json,sys
ctx,rows,pool,shards=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3],int(sys.argv[4])
dev={"devices":{"gpu0":{"uri":"amdgpu://0"},"gpu1":{"uri":"amdgpu://1"}},"pools":{}}
members=range(shards)
for i in members:
    dev["pools"]["store.%d"%i]={"devices":["gpu%d"%i],"placement":{"device":"gpu%d"%i},"memory_bytes":pool}
    if shards>1:
        dev["pools"]["ring.%d"%i]={"devices":["gpu0","gpu1"],"placement":{"device":"gpu%d"%i},"memory_bytes":"64mib"}
json.dump(dev,open("/root/tp/devices-bp.json","w"),indent=1)
for i in members:
    d={"name":"tp%d"%i,"device":"gpu%d"%i,"pool":"store.%d"%i,
       "model":{"path":"/root/tp/pkg-tp/model.json","preset":"chat-r9700"},
       "definition":{"kind":"text","context_capacity":ctx,"rows":rows}}
    if shards>1:
        d["ring_pool"]="ring.%d"%i; d["shards"]=shards; d["shard"]=i
    json.dump(d,open("/root/tp/deploy-bp-s%d.json"%i,"w"),indent=1)
print("descriptors written: shards=%d ctx=%d rows=%d pool=%s"%(shards,ctx,rows,pool))
PY

MODELS=""; for i in $(seq 0 $((SHARDS-1))); do MODELS="$MODELS tp$i"; done
vram () { for c in card0 card2; do u=$(cat /sys/class/drm/$c/device/mem_info_vram_used); echo -n "$c=$((u/1048576))MiB "; done; echo "[$1]"; }

verdict () {  # $1=file -> prints OK / WRONG / DEGENERATE / BROKEN
  python3 -I -c '
import json,sys,re
try:
  o=json.load(open(sys.argv[1])); m=o["choices"][0]["message"]
  c=m.get("content") or ""; r=m.get("reasoning_content") or ""
  both=c+" "+r
  if re.fullmatch(r"(.)\1{19,}", c.strip() or "x"): print("DEGENERATE")
  elif "391" in both: print("OK")
  elif not c.strip() and len(r.strip())>20: print("NOCONTENT_BUT_REASONED")
  else: print("WRONG")
except Exception as e: print("BROKEN:"+str(e)[:40])' "$1"
}

round () {  # $1=name $2=nreq $3=maxtok $4=stagger
  local RN=$1 N=$2 MT=$3 SG=$4 CPIDS="" S E EL TOT=0 r m
  S=$(date +%s%N)
  for r in $(seq 0 $((N-1))); do
    for m in $MODELS; do
      ( timeout 1200 curl -s --max-time 1190 -X POST http://127.0.0.1:$PORT/v1/chat/completions \
        -H "Content-Type: application/json" \
        -d "{\"model\":\"$m\",\"messages\":[{\"role\":\"user\",\"content\":\"$Q\"}],\"max_tokens\":$MT,\"temperature\":0}" \
        > /tmp/bp_${LABEL}_${RN}_r${r}_$m 2>&1 ) & CPIDS="$CPIDS $!"
    done
    [ "$SG" != "0" ] && sleep $SG
  done
  wait $CPIDS
  E=$(date +%s%N); EL=$(( (E-S)/1000000 ))
  local NOK=0
  for r in $(seq 0 $((N-1))); do
    local line="[$LABEL] $RN row$r"
    for m in $MODELS; do
      local V=$(verdict /tmp/bp_${LABEL}_${RN}_r${r}_$m)
      line="$line $m=$V"
      [ "$V" = "OK" ] && NOK=$((NOK+1))
    done
    T=$(python3 -I -c 'import json,sys
try: print(json.load(open(sys.argv[1]))["usage"]["completion_tokens"])
except Exception: print(0)' /tmp/bp_${LABEL}_${RN}_r0_tp0)
    if [ "$SHARDS" = "2" ]; then
      diff <(sed -e "s/\"model\":\"tp[01]\"/M/" -e "s/\"created\":[0-9]*/C/" -e "s/\"id\":\"[^\"]*\"/I/" /tmp/bp_${LABEL}_${RN}_r${r}_tp0) \
           <(sed -e "s/\"model\":\"tp[01]\"/M/" -e "s/\"created\":[0-9]*/C/" -e "s/\"id\":\"[^\"]*\"/I/" /tmp/bp_${LABEL}_${RN}_r${r}_tp1) >/dev/null \
        && line="$line AGREE" || line="$line DIFFER"
    fi
    echo "$line"
    TOT=$((TOT+$(python3 -I -c 'import json,sys
try: print(json.load(open(sys.argv[1]))["usage"]["completion_tokens"])
except Exception: print(0)' /tmp/bp_${LABEL}_${RN}_r${r}_tp0)))
  done
  echo "[$LABEL] ROUND $RN nreq=$N elapsed_ms=$EL tokens=$TOT ok_responses=$NOK/$((N*SHARDS))"
}

vram before
setsid nohup $BIN --devices=/root/tp/devices-bp.json --workers=8 --listen=127.0.0.1:$PORT > $LOG 2>&1 &
SPID=$!
for i in $(seq 1 40); do sleep 2; timeout 5 curl -s --max-time 4 http://127.0.0.1:$PORT/readyz >/dev/null 2>&1 && break; done
echo "[$LABEL] server pid $SPID readyz after ${i}x2s"
D=$(dmesg 2>/dev/null | wc -l)
OK=1
for i in $(seq 0 $((SHARDS-1))); do
  R=$(timeout 600 curl -s --max-time 590 -X POST http://127.0.0.1:$PORT/v1/models/register \
      -H "Content-Type: application/json" --data-binary @deploy-bp-s$i.json)
  S=$(printf '%s' "$R" | python3 -I -c 'import json,sys
t=sys.stdin.read()
try: print(json.loads(t).get("loom",{}).get("registration") or "ERR")
except Exception: print("EMPTY")')
  echo "[$LABEL] reg s$i: $S"
  [ "$S" = "registered" ] || { OK=0; echo "[$LABEL] body: $(printf '%s' "$R" | head -c 700)"; }
done
[ "$OK" = "1" ] || { vram afterfail; kill -9 $SPID 2>/dev/null; sleep 8; vram cleaned; echo "[$LABEL] INVALID - registration refused"; exit 1; }
sleep 20
for m in $MODELS; do
  P=$(timeout 15 curl -s --max-time 12 http://127.0.0.1:$PORT/v1/models/$m | python3 -I -c 'import json,sys
t=sys.stdin.read()
try:
  o=json.loads(t); print("GONE" if "error" in o else (o.get("loom",{}).get("registration") or "?"))
except Exception: print("EMPTY")')
  echo "[$LABEL] $m phase: $P"; [ "$P" = "ready" ] || OK=0
done
[ "$OK" = "1" ] || { vram afterfail; kill -9 $SPID 2>/dev/null; sleep 8; vram cleaned; echo "[$LABEL] INVALID - never ready"; exit 1; }

round single 1 $MAXTOK 0
vram resident
round burst2 2 $MAXTOK 0
round stag2 2 $MAXTOK 2
round burst4 4 $MAXTOK 0
round stag4 4 $MAXTOK 2
round single_again 1 $MAXTOK 0
N=$(dmesg 2>/dev/null | tail -n +$((D+1)) | grep -c "page fault")
echo "[$LABEL] new page faults: $N"
kill -9 $SPID 2>/dev/null; sleep 8
vram cleaned
ps -eo pid,args | grep -q "[l]oom-serve" && echo "[$LABEL] WARNING server still alive" || echo "[$LABEL] cards clean"
