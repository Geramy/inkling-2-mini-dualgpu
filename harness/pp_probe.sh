#!/bin/bash
# Prefill rate by subtracting two prompt lengths at max_tokens=1, so decode,
# load and request overhead all cancel and what remains is prefill.
SHARDS=${SHARDS:-2}; PORT=${PORT:-9561}; LABEL=${1:-PP}
BIN=/home/nexus/tp/loom-serve
cd /home/nexus/tp
exec > >(tee /home/nexus/tp/out_$LABEL.txt) 2>&1
python3 -I - "$SHARDS" <<'PY'
import json,sys
shards=int(sys.argv[1])
dev={"devices":{"gpu0":{"uri":"amdgpu://0"},"gpu1":{"uri":"amdgpu://1"}},"pools":{}}
for i in range(shards):
    dev["pools"]["store.%d"%i]={"devices":["gpu%d"%i],"placement":{"device":"gpu%d"%i},"memory_bytes":"29gib"}
    if shards>1:
        dev["pools"]["ring.%d"%i]={"devices":["gpu0","gpu1"],"placement":{"device":"gpu%d"%i},"memory_bytes":"128mib"}
json.dump(dev,open("/home/nexus/tp/devices-pp.json","w"),indent=1)
for i in range(shards):
    d={"name":"tp%d"%i,"device":"gpu%d"%i,"pool":"store.%d"%i,
       "model":{"path":"/home/nexus/tp/pkg-tp/model.json","preset":"chat-r9700"},
       "definition":{"kind":"text","context_capacity":262144,"rows":4}}
    if shards>1: d["ring_pool"]="ring.%d"%i; d["shards"]=shards; d["shard"]=i; d["sampling_decomposable"]=1
    json.dump(d,open("/home/nexus/tp/deploy-pp-s%d.json"%i,"w"),indent=1)
print("shards=%d"%shards)
PY
setsid nohup $BIN --devices=/home/nexus/tp/devices-pp.json --workers=8 --listen=127.0.0.1:$PORT > /home/nexus/tp/t_$LABEL.log 2>&1 &
SPID=$!
for i in $(seq 1 40); do sleep 2; timeout 5 curl -s --max-time 4 http://127.0.0.1:$PORT/readyz >/dev/null 2>&1 && break; done
for i in $(seq 0 $((SHARDS-1))); do
  timeout 600 curl -s --max-time 590 -X POST http://127.0.0.1:$PORT/v1/models/register \
    -H "Content-Type: application/json" --data-binary @deploy-pp-s$i.json >/dev/null
done
sleep 20
one () { # $1=filler sentences -> prints "prompt_tokens elapsed_ms"
  local n=$1
  python3 -I -c "
import json
f='The quick brown fox jumps over the lazy dog near the riverbank at dawn. '*$n
json.dump({'model':'tp0','messages':[{'role':'user','content':f+' Reply with the single word OK.'}],
           'max_tokens':1,'temperature':0}, open('/tmp/pp_body.json','w'))"
  local s e
  s=$(date +%s%N)
  timeout 600 curl -s --max-time 590 -X POST http://127.0.0.1:$PORT/v1/chat/completions \
    -H "Content-Type: application/json" --data-binary @/tmp/pp_body.json > /tmp/pp_out 2>&1
  e=$(date +%s%N)
  python3 -I -c "
import json,sys
try:
  o=json.load(open('/tmp/pp_out')); print(o['usage']['prompt_tokens'], $(( (e-s)/1000000 )))
except Exception: print(0, $(( (e-s)/1000000 )))"
}
# warm the weights first so the first measured call does not pay the load
one 2 >/dev/null
read -r PT_S MS_S < <(one 12)
read -r PT_L MS_L < <(one 110)
echo "[$LABEL] short: ${PT_S} prompt tokens in ${MS_S}ms"
echo "[$LABEL] long : ${PT_L} prompt tokens in ${MS_L}ms"
python3 -I -c "
pt_s,ms_s,pt_l,ms_l = $PT_S,$MS_S,$PT_L,$MS_L
dt,dn = ms_l-ms_s, pt_l-pt_s
print('  prefill: %d tokens in %dms -> %.0f pp/s (%.3f ms/token)' % (dn,dt,dn*1000.0/dt,dt/float(dn)) if dt>0 and dn>0 else '  prefill: unusable sample')"
kill -9 $SPID 2>/dev/null; sleep 8
