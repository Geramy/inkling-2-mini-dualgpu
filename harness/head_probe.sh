#!/bin/bash
# Decode step time with the output head SPLIT versus whole. Correctness is
# expected to be wrong when split (no logits combine exists yet); the question
# is only whether the step gets faster, i.e. whether the unsplit head is what
# stops per-card compute from halving.
SPLIT=${SPLIT:-0}; PORT=${PORT:-9541}; LABEL=${1:-HD}
BIN=/root/src/hrx-system/bazel-bin/loom/src/loom/tools/loom-serve/loom-serve
cd /root/tp
exec > >(tee /root/tp/out_$LABEL.txt) 2>&1
python3 -I - "$SPLIT" <<'PY'
import json,sys
split=int(sys.argv[1])
dev={"devices":{"gpu0":{"uri":"amdgpu://0"},"gpu1":{"uri":"amdgpu://1"}},"pools":{}}
for i in (0,1):
    dev["pools"]["store.%d"%i]={"devices":["gpu%d"%i],"placement":{"device":"gpu%d"%i},"memory_bytes":"29gib"}
    dev["pools"]["ring.%d"%i]={"devices":["gpu0","gpu1"],"placement":{"device":"gpu%d"%i},"memory_bytes":"64mib"}
json.dump(dev,open("/root/tp/devices-hd.json","w"),indent=1)
for i in (0,1):
    d={"name":"tp%d"%i,"device":"gpu%d"%i,"pool":"store.%d"%i,"ring_pool":"ring.%d"%i,
       "model":{"path":"/root/tp/pkg-tp/model.json","preset":"chat-r9700"},
       "definition":{"kind":"text","context_capacity":262144,"rows":4},
       "shards":2,"shard":i}
    # a descriptor FIELD beside shards, not a raw option: the serve layer owns
    # this key and refuses a deployment that tries to author it directly
    if split: d["sampling_decomposable"]=1
    json.dump(d,open("/root/tp/deploy-hd-s%d.json"%i,"w"),indent=1)
print("sampling_decomposable=%d"%split)
PY
setsid nohup $BIN --devices=/root/tp/devices-hd.json --workers=8 --listen=127.0.0.1:$PORT > /root/tp/t_$LABEL.log 2>&1 &
SPID=$!
for i in $(seq 1 40); do sleep 2; timeout 5 curl -s --max-time 4 http://127.0.0.1:$PORT/readyz >/dev/null 2>&1 && break; done
for i in 0 1; do
  R=$(timeout 600 curl -s --max-time 590 -X POST http://127.0.0.1:$PORT/v1/models/register \
      -H "Content-Type: application/json" --data-binary @deploy-hd-s$i.json)
  echo "[$LABEL] reg s$i: $(printf '%s' "$R" | python3 -I -c 'import json,sys
try: print(json.loads(sys.stdin.read()).get("loom",{}).get("registration") or "ERR")
except Exception: print("EMPTY")')"
done
sleep 20
Q="Write the word ALPHA on its own line, then count from 1 to 400, one number per line, nothing else."
run () { # $1=maxtok -> "tokens elapsed_ms"
  local s e
  s=$(date +%s%N)
  timeout 600 curl -s --max-time 590 -X POST http://127.0.0.1:$PORT/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d "$(python3 -I -c 'import json,sys;print(json.dumps({"model":"tp0","messages":[{"role":"user","content":sys.argv[1]}],"max_tokens":int(sys.argv[2]),"temperature":0}))' "$Q" "$1")" \
    > /tmp/hd_out 2>&1
  e=$(date +%s%N)
  python3 -I -c "
import json
try:
  o=json.load(open('/tmp/hd_out')); print(o['usage']['completion_tokens'], $(( (e-s)/1000000 )))
except Exception: print(0, $(( (e-s)/1000000 )))"
}
run 8 >/dev/null
read -r TA MA < <(run 64)
read -r TB MB < <(run 464)
echo "[$LABEL] A: ${TA}tok ${MA}ms   B: ${TB}tok ${MB}ms"
python3 -I -c "
ta,ma,tb,mb = $TA,$MA,$TB,$MB
dt,dn = mb-ma, tb-ta
print('  decode: %.1f tok/s (%.2f ms/token) over %d tokens' % (dn*1000.0/dt, dt/float(dn), dn) if dt>0 and dn>0 else '  decode: unusable sample')"
kill -9 $SPID 2>/dev/null; sleep 8
