#!/bin/bash
# Four DISTINCT prompts fired simultaneously, each with its own unambiguous
# answer. Identical prompts cannot detect cross-row contamination; these can.
SHARDS=${SHARDS:-2}; ROWS=${ROWS:-4}; NREQ=${NREQ:-4}; MAXTOK=${MAXTOK:-200}
PORT=${PORT:-9961}; LABEL=${1:-DIST}
BIN=/home/nexus/tp/loom-serve
cd /home/nexus/tp
exec > >(tee /home/nexus/tp/out_$LABEL.txt) 2>&1
python3 -I - "$SHARDS" "$ROWS" <<'PY'
import json,sys
shards,rows=int(sys.argv[1]),int(sys.argv[2])
dev={"devices":{"gpu0":{"uri":"amdgpu://0"},"gpu1":{"uri":"amdgpu://1"}},"pools":{}}
for i in range(shards):
    dev["pools"]["store.%d"%i]={"devices":["gpu%d"%i],"placement":{"device":"gpu%d"%i},"memory_bytes":"29gib"}
    if shards>1:
        dev["pools"]["ring.%d"%i]={"devices":["gpu0","gpu1"],"placement":{"device":"gpu%d"%i},"memory_bytes":"128mib"}
json.dump(dev,open("/home/nexus/tp/devices-dist.json","w"),indent=1)
for i in range(shards):
    d={"name":"tp%d"%i,"device":"gpu%d"%i,"pool":"store.%d"%i,
       "model":{"path":"/home/nexus/tp/pkg-tp/model.json","preset":"chat-r9700"},
       "definition":{"kind":"text","context_capacity":262144,"rows":rows}}
    if shards>1: d["ring_pool"]="ring.%d"%i; d["shards"]=shards; d["shard"]=i; d["sampling_decomposable"]=1
    json.dump(d,open("/home/nexus/tp/deploy-dist-s%d.json"%i,"w"),indent=1)
print("descriptors written shards=%d rows=%d"%(shards,rows))
PY
MODELS=""; for i in $(seq 0 $((SHARDS-1))); do MODELS="$MODELS tp$i"; done
P0="What is 17 multiplied by 23? Reply with only the number."
P1="What is the capital city of France? Reply with only the city name."
P2="What color is a ripe banana? Reply with only the color."
P3="What is 100 divided by 4? Reply with only the number."
P4="What is 12 times 12? Reply with only the number."
P5="What is the largest ocean on Earth? Reply with only the ocean name."
P6="How many days are in a leap year? Reply with only the number."
P7="What is 81 divided by 9? Reply with only the number."
E0=391; E1=Paris; E2=yellow; E3=25; E4=144; E5=Pacific; E6=366; E7=9
setsid nohup $BIN --devices=/home/nexus/tp/devices-dist.json --workers=8 --listen=127.0.0.1:$PORT > /home/nexus/tp/t_$LABEL.log 2>&1 &
SPID=$!
for i in $(seq 1 40); do sleep 2; timeout 5 curl -s --max-time 4 http://127.0.0.1:$PORT/readyz >/dev/null 2>&1 && break; done
echo "[$LABEL] shards=$SHARDS readyz after ${i}x2s"
for i in $(seq 0 $((SHARDS-1))); do
  R=$(timeout 600 curl -s --max-time 590 -X POST http://127.0.0.1:$PORT/v1/models/register \
      -H "Content-Type: application/json" --data-binary @deploy-dist-s$i.json)
  echo "[$LABEL] reg s$i: $(printf '%s' "$R" | python3 -I -c 'import json,sys
try: print(json.loads(sys.stdin.read()).get("loom",{}).get("registration") or "ERR")
except Exception: print("EMPTY")')"
done
sleep 20
D=$(dmesg 2>/dev/null | wc -l)
pids=""
for r in $(seq 0 $((NREQ-1))); do
  eval "Q=\$P$r"
  for m in $MODELS; do
    ( timeout 300 curl -s --max-time 290 -X POST http://127.0.0.1:$PORT/v1/chat/completions \
      -H "Content-Type: application/json" \
      -d "$(python3 -I -c 'import json,sys;print(json.dumps({"model":sys.argv[1],"messages":[{"role":"user","content":sys.argv[2]}],"max_tokens":'"$MAXTOK"',"temperature":0}))' "$m" "$Q")" \
      > /tmp/dp_${LABEL}_r${r}_$m 2>&1 ) & pids="$pids $!"
  done
done
wait $pids
OK=0; TOT=$((NREQ*SHARDS))
for r in $(seq 0 $((NREQ-1))); do
  eval "EX=\$E$r"
  for m in $MODELS; do
    V=$(python3 -I -c '
import json,sys
try:
  o=json.load(open(sys.argv[1])); msg=o["choices"][0]["message"]
  c=(msg.get("content") or ""); rr=(msg.get("reasoning_content") or ""); t=c+" "+rr
  print("OK" if sys.argv[2].lower() in t.lower() else "WRONG")
except Exception: print("BROKEN")' /tmp/dp_${LABEL}_r${r}_$m "$EX")
    [ "$V" = "OK" ] && OK=$((OK+1))
    echo "[$LABEL] row$r($EX) $m=$V"
    python3 -I -c '
import json,sys
try:
  o=json.load(open(sys.argv[1])); m=o["choices"][0]["message"]
  c=(m.get("content") or ""); rr=(m.get("reasoning_content") or "")
  print("      echo: %r"%((c or rr)[:110],))
except Exception: pass' /tmp/dp_${LABEL}_r${r}_$m
  done
done
echo "[$LABEL] CORRECT $OK/$TOT   new page faults: $(dmesg 2>/dev/null | tail -n +$((D+1)) | grep -c 'page fault')"
curl -s --max-time 5 http://127.0.0.1:$PORT/logz > /home/nexus/tp/logz_$LABEL.json 2>/dev/null
echo "[$LABEL] logz bytes: $(wc -c < /home/nexus/tp/logz_$LABEL.json 2>/dev/null)"
kill -9 $SPID 2>/dev/null; sleep 8
for c in card1 card3; do echo -n "$c=$(( $(cat /sys/class/drm/$c/device/mem_info_vram_used)/1048576 ))MiB "; done; echo "[cleaned]"
