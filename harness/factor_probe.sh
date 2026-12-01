#!/bin/bash
# Separates ROW COUNT from STAGE CAPACITY. Each request is padded so N rows can
# be driven to a chosen packet size. Distinct prompts, per-row oracle.
SHARDS=${SHARDS:-2}; NREQ=${NREQ:-2}; PAD=${PAD:-0}; ROWS=${ROWS:-4}
PORT=${PORT:-9943}; LABEL=${1:-FAC}; MAXTOK=${MAXTOK:-120}
BIN=/root/src/hrx-system/bazel-bin/loom/src/loom/tools/loom-serve/loom-serve
cd /root/tp
exec > >(tee /root/tp/out_$LABEL.txt) 2>&1
python3 -I - "$SHARDS" "$ROWS" <<'PY'
import json,sys
shards,rows=int(sys.argv[1]),int(sys.argv[2])
dev={"devices":{"gpu0":{"uri":"amdgpu://0"},"gpu1":{"uri":"amdgpu://1"}},"pools":{}}
for i in range(shards):
    dev["pools"]["store.%d"%i]={"devices":["gpu%d"%i],"placement":{"device":"gpu%d"%i},"memory_bytes":"29gib"}
    if shards>1:
        dev["pools"]["ring.%d"%i]={"devices":["gpu0","gpu1"],"placement":{"device":"gpu%d"%i},"memory_bytes":"64mib"}
json.dump(dev,open("/root/tp/devices-fac.json","w"),indent=1)
for i in range(shards):
    d={"name":"tp%d"%i,"device":"gpu%d"%i,"pool":"store.%d"%i,
       "model":{"path":"/root/tp/pkg-tp/model.json","preset":"chat-r9700"},
       "definition":{"kind":"text","context_capacity":262144,"rows":rows}}
    if shards>1: d["ring_pool"]="ring.%d"%i; d["shards"]=shards; d["shard"]=i
    json.dump(d,open("/root/tp/deploy-fac-s%d.json"%i,"w"),indent=1)
print("descriptors shards=%d rows=%d"%(shards,rows))
PY
MODELS=""; for i in $(seq 0 $((SHARDS-1))); do MODELS="$MODELS tp$i"; done
setsid nohup $BIN --devices=/root/tp/devices-fac.json --workers=8 --listen=127.0.0.1:$PORT > /root/tp/t_$LABEL.log 2>&1 &
SPID=$!
for i in $(seq 1 40); do sleep 2; timeout 5 curl -s --max-time 4 http://127.0.0.1:$PORT/readyz >/dev/null 2>&1 && break; done
for i in $(seq 0 $((SHARDS-1))); do
  R=$(timeout 600 curl -s --max-time 590 -X POST http://127.0.0.1:$PORT/v1/models/register \
      -H "Content-Type: application/json" --data-binary @deploy-fac-s$i.json)
  echo "[$LABEL] reg s$i: $(printf '%s' "$R" | python3 -I -c 'import json,sys
try: print(json.loads(sys.stdin.read()).get("loom",{}).get("registration") or "ERR")
except Exception: print("EMPTY")')"
done
sleep 20
Q0="What is 17 multiplied by 23? Reply with only the number."; E0=391
Q1="What is the capital city of France? Reply with only the city name."; E1=Paris
Q2="What color is a ripe banana? Reply with only the color."; E2=ellow
Q3="What is 100 divided by 4? Reply with only the number."; E3=25
pids=""
for r in $(seq 0 $((NREQ-1))); do
  eval "BASE=\$Q$r"
  Q=$(python3 -I -c "
pad=$PAD
f=('Background detail number %d that you must ignore entirely. '%(i+1) for i in range(max(0,pad)))
print((''.join(f)+' '+'''$BASE''').strip())")
  for m in $MODELS; do
    ( timeout 300 curl -s --max-time 290 -X POST http://127.0.0.1:$PORT/v1/chat/completions \
      -H "Content-Type: application/json" \
      -d "$(python3 -I -c 'import json,sys;print(json.dumps({"model":sys.argv[1],"messages":[{"role":"user","content":sys.argv[2]}],"max_tokens":'$MAXTOK',"temperature":0}))' "$m" "$Q")" \
      > /tmp/fp_${LABEL}_r${r}_$m 2>&1 ) & pids="$pids $!"
  done
done
wait $pids
OK=0
for r in $(seq 0 $((NREQ-1))); do
  eval "EX=\$E$r"
  for m in $MODELS; do
    V=$(python3 -I -c '
import json,sys
try:
  o=json.load(open(sys.argv[1])); m=o["choices"][0]["message"]; u=o.get("usage",{})
  t=(m.get("content") or "")+" "+(m.get("reasoning_content") or "")
  print(("OK" if sys.argv[2] in t else "WRONG")+" pt="+str(u.get("prompt_tokens")))
except Exception: print("NORESPONSE pt=?")' /tmp/fp_${LABEL}_r${r}_$m "$EX")
    case "$V" in OK*) OK=$((OK+1));; esac
    echo "[$LABEL] row$r $m $V"
  done
done
PT=$(python3 -I -c '
import json,sys
tot=0
for r in range('"$NREQ"'):
    try: tot+=json.load(open("/tmp/fp_'"$LABEL"'_r%d_tp0"%r))["usage"]["prompt_tokens"]
    except Exception: pass
cap=1
while cap<tot: cap*=2
print("packet_tokens=%d stage_cap~%d"%(tot,cap))')
echo "[$LABEL] nreq=$NREQ rows=$ROWS pad=$PAD $PT CORRECT $OK/$((NREQ*SHARDS))"
kill -9 $SPID 2>/dev/null; sleep 8
for c in card0 card2; do echo -n "$c=$(( $(cat /sys/class/drm/$c/device/mem_info_vram_used)/1048576 ))MiB "; done; echo "[cleaned]"
