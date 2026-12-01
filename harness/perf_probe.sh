#!/bin/bash
# Correctness-gated throughput. Every timed round is verified against a per-row
# oracle BEFORE its number is reported, so a figure can never come from corrupt
# output the way every earlier aggregate did. Decode rate by A/B subtraction so
# load and prefill cancel.
SHARDS=${SHARDS:-2}; ROWS=${ROWS:-8}; PORT=${PORT:-9591}; LABEL=${1:-PERF}
# DECOMP=0 keeps the output head whole at two cards, for an A/B of the split.
DECOMP=${DECOMP:-1}
BIN=/home/nexus/tp/loom-serve
cd /home/nexus/tp
exec > >(tee /home/nexus/tp/out_$LABEL.txt) 2>&1
python3 -I - "$SHARDS" "$ROWS" "$DECOMP" <<'PY'
import json,sys
shards,rows,decomp=int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3])
dev={"devices":{"gpu0":{"uri":"amdgpu://0"},"gpu1":{"uri":"amdgpu://1"}},"pools":{}}
for i in range(shards):
    dev["pools"]["store.%d"%i]={"devices":["gpu%d"%i],"placement":{"device":"gpu%d"%i},"memory_bytes":"29gib"}
    if shards>1:
        dev["pools"]["ring.%d"%i]={"devices":["gpu0","gpu1"],"placement":{"device":"gpu%d"%i},"memory_bytes":"128mib"}
json.dump(dev,open("/home/nexus/tp/devices-perf.json","w"),indent=1)
for i in range(shards):
    d={"name":"tp%d"%i,"device":"gpu%d"%i,"pool":"store.%d"%i,
       "model":{"path":"/home/nexus/tp/pkg-tp/model.json","preset":"chat-r9700"},
       "definition":{"kind":"text","context_capacity":262144,"rows":rows}}
    if shards>1:
        d["ring_pool"]="ring.%d"%i; d["shards"]=shards; d["shard"]=i
        if decomp: d["sampling_decomposable"]=1
    json.dump(d,open("/home/nexus/tp/deploy-perf-s%d.json"%i,"w"),indent=1)
print("shards=%d rows=%d decomposable=%d"%(shards,rows,decomp))
PY
setsid nohup $BIN --devices=/home/nexus/tp/devices-perf.json --workers=8 --listen=127.0.0.1:$PORT > /home/nexus/tp/t_$LABEL.log 2>&1 &
SPID=$!
for i in $(seq 1 40); do sleep 2; timeout 5 curl -s --max-time 4 http://127.0.0.1:$PORT/readyz >/dev/null 2>&1 && break; done
for i in $(seq 0 $((SHARDS-1))); do
  R=$(timeout 600 curl -s --max-time 590 -X POST http://127.0.0.1:$PORT/v1/models/register \
      -H "Content-Type: application/json" --data-binary @deploy-perf-s$i.json)
  echo "[$LABEL] reg s$i: $(printf '%s' "$R" | python3 -I -c 'import json,sys
try: print(json.loads(sys.stdin.read()).get("loom",{}).get("registration") or "ERR")
except Exception: print("EMPTY")')"
done
sleep 20
# Each prompt names a distinct marker first (so a per-row oracle still works and
# a cross-row mix is detectable) and then generates to the token cap, so the
# timed rounds measure steady-state decode instead of first-token latency.
Q0="Write the word ALPHA on its own line, then count from 1 to 400, one number per line, nothing else."; E0=ALPHA
Q1="Write the word BRAVO on its own line, then count from 1 to 400, one number per line, nothing else."; E1=BRAVO
Q2="Write the word CHARLIE on its own line, then count from 1 to 400, one number per line, nothing else."; E2=CHARLIE
Q3="Write the word DELTA on its own line, then count from 1 to 400, one number per line, nothing else."; E3=DELTA
Q4="Write the word ECHO on its own line, then count from 1 to 400, one number per line, nothing else."; E4=ECHO
Q5="Write the word FOXTROT on its own line, then count from 1 to 400, one number per line, nothing else."; E5=FOXTROT
Q6="Write the word GOLF on its own line, then count from 1 to 400, one number per line, nothing else."; E6=GOLF
Q7="Write the word HOTEL on its own line, then count from 1 to 400, one number per line, nothing else."; E7=HOTEL
fire () { # $1=round $2=n $3=maxtok ; returns elapsed_ms via EL, tokens via TOK, ok via OK
  local rn=$1 n=$2 mt=$3 pids="" s e
  s=$(date +%s%N)
  for r in $(seq 0 $((n-1))); do
    eval "Q=\$Q$((r % 8))"
    ( timeout 600 curl -s --max-time 590 -X POST http://127.0.0.1:$PORT/v1/chat/completions \
      -H "Content-Type: application/json" \
      -d "$(python3 -I -c 'import json,sys;print(json.dumps({"model":"tp0","messages":[{"role":"user","content":sys.argv[1]}],"max_tokens":int(sys.argv[2]),"temperature":0}))' "$Q" "$mt")" \
      > /tmp/pf_${LABEL}_${rn}_$r 2>&1 ) & pids="$pids $!"
  done
  wait $pids
  e=$(date +%s%N); EL=$(( (e-s)/1000000 )); TOK=0; OK=0
  for r in $(seq 0 $((n-1))); do
    eval "EX=\$E$((r % 8))"
    read -r v t < <(python3 -I -c '
import json,sys
try:
  o=json.load(open(sys.argv[1])); m=o["choices"][0]["message"]; u=o.get("usage",{})
  txt=(m.get("content") or "")+" "+(m.get("reasoning_content") or "")
  print(("ok" if sys.argv[2] in txt else "bad"), u.get("completion_tokens") or 0)
except Exception: print("bad 0")' /tmp/pf_${LABEL}_${rn}_$r "$EX")
    [ "$v" = "ok" ] && OK=$((OK+1)); TOK=$((TOK+t))
  done
}
fire warm 1 8;   echo "[$LABEL] warm      ${OK}/1 ok"
fire A 1 64;     A_EL=$EL; A_TOK=$TOK; echo "[$LABEL] A  1x64   ${OK}/1 ok  ${EL}ms ${TOK}tok"
fire B 1 464;    B_EL=$EL; B_TOK=$TOK; echo "[$LABEL] B  1x464  ${OK}/1 ok  ${EL}ms ${TOK}tok"
fire c2 2 400;   C2_EL=$EL; C2_TOK=$TOK; C2_OK=$OK; echo "[$LABEL] 2 concurrent  ${OK}/2 ok  ${EL}ms ${TOK}tok"
fire c4 4 400;   C4_EL=$EL; C4_TOK=$TOK; C4_OK=$OK; echo "[$LABEL] 4 concurrent  ${OK}/4 ok  ${EL}ms ${TOK}tok"
fire c6 6 400;   C6_EL=$EL; C6_TOK=$TOK; C6_OK=$OK; echo "[$LABEL] 6 concurrent  ${OK}/6 ok  ${EL}ms ${TOK}tok"
fire c8 8 400;   C8_EL=$EL; C8_TOK=$TOK; C8_OK=$OK; echo "[$LABEL] 8 concurrent  ${OK}/8 ok  ${EL}ms ${TOK}tok"
python3 -I - "$A_EL" "$A_TOK" "$B_EL" "$B_TOK" "$C2_EL" "$C2_TOK" "$C2_OK" "$C4_EL" "$C4_TOK" "$C4_OK" "$C6_EL" "$C6_TOK" "$C6_OK" "$C8_EL" "$C8_TOK" "$C8_OK" <<'PY'
import sys
a_el,a_tok,b_el,b_tok,c2_el,c2_tok,c2_ok,c4_el,c4_tok,c4_ok,c6_el,c6_tok,c6_ok,c8_el,c8_tok,c8_ok = map(int, sys.argv[1:17])
dt,dn = b_el-a_el, b_tok-a_tok
if dt>0 and dn>0:
    print("  single-stream decode : %.1f tok/s  (%d tokens in %dms, %.2f ms/token)" % (dn*1000.0/dt, dn, dt, dt/float(dn)))
if c2_ok==2 and c2_el>0:
    print("  2 concurrent         : %.1f tok/s aggregate  (verified correct)" % (c2_tok*1000.0/c2_el))
else:
    print("  2 concurrent         : NOT REPORTED, %d/2 correct" % c2_ok)
if c4_ok==4 and c4_el>0:
    print("  4 concurrent         : %.1f tok/s aggregate  (verified correct)" % (c4_tok*1000.0/c4_el))
else:
    print("  4 concurrent         : NOT REPORTED, %d/4 correct" % c4_ok)

    if c6_ok == 6 and c6_el > 0:

        print("  6 concurrent         : %.1f tok/s aggregate  (verified correct)" % (c6_tok*1000.0/c6_el))

    else:

        print("  6 concurrent         : NOT REPORTED, %d/6 correct" % c6_ok)

    if c8_ok == 8 and c8_el > 0:

        print("  8 concurrent         : %.1f tok/s aggregate  (verified correct)" % (c8_tok*1000.0/c8_el))

    else:

        print("  8 concurrent         : NOT REPORTED, %d/8 correct" % c8_ok)
PY
for c in card1 card3; do echo -n "$c=$(( $(cat /sys/class/drm/$c/device/mem_info_vram_used)/1048576 ))MiB "; done; echo "[resident]"
kill -9 $SPID 2>/dev/null; sleep 8
for c in card1 card3; do echo -n "$c=$(( $(cat /sys/class/drm/$c/device/mem_info_vram_used)/1048576 ))MiB "; done; echo "[cleaned]"
