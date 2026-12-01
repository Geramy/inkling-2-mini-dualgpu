#!/bin/bash
# The two gates still owed at N=2: the digest comparison against the SINGLE-CARD
# control, and the long prompt set. Teed on the box so a lost pipe never costs
# the result, and waiting on explicit PIDs rather than bare `wait`, which would
# also wait for loom-serve and never return.
exec > >(tee /root/tp/out_n2digest.txt) 2>&1
PORT=$1
cd /root/tp
echo "== baseline =="
for c in 0 2; do d=/sys/class/drm/card$c/device; echo "card$c vram $(( $(cat $d/mem_info_vram_used)/1048576 )) gtt $(( $(cat $d/mem_info_gtt_used)/1048576 ))"; done
D=$(dmesg | wc -l); echo "dmesg baseline $D"
for m in tp0 tp1; do curl -s --max-time 110 -X POST http://127.0.0.1:$PORT/v1/models/unregister -H "Content-Type: application/json" -d "{\"model\":\"$m\",\"mode\":\"abort\"}" -o /dev/null; done
sleep 6
OK=1
for i in 0 1; do
  R=$(curl -s --max-time 480 -X POST http://127.0.0.1:$PORT/v1/models/register -H "Content-Type: application/json" --data-binary @deploy-ring2-s$i.json)
  S=$(printf "%s" "$R" | python3 -I -c "import json,sys
try: print(json.loads(sys.stdin.read()).get(\"loom\",{}).get(\"registration\") or \"ERR\")
except Exception: print(\"EMPTY\")")
  echo "reg s$i: $S"; [ "$S" = "registered" ] || OK=0
done
sleep 30
for m in tp0 tp1; do
  P=$(curl -s --max-time 12 http://127.0.0.1:$PORT/v1/models/$m | python3 -I -c "import json,sys
try:
  o=json.loads(sys.stdin.read()); print(\"GONE\" if \"error\" in o else (o.get(\"loom\",{}).get(\"registration\") or \"?\"))
except Exception: print(\"EMPTY\")")
  echo "$m phase: $P"; [ "$P" = "ready" ] || OK=0
done
if [ "$OK" != "1" ]; then echo "INVALID RUN - shards never reached ready"; exit 0; fi
echo "== full oracle on both shards, core AND long =="
PIDS=""
for m in tp0 tp1; do
  python3 -I oracle.py record n2d_$m.json --url http://127.0.0.1:$PORT --model $m > /root/tp/or_$m.txt 2>&1 &
  PIDS="$PIDS $!"
done
wait $PIDS
for m in tp0 tp1; do echo "--- oracle $m (tail) ---"; tail -6 /root/tp/or_$m.txt; done
echo "== DIGESTS: tp0 vs lean_control (the single-card control) =="
python3 -I oracle.py compare lean_control.json n2d_tp0.json 2>&1 | grep -E "digest|IDENTICAL|DIFF"
echo "== DIGESTS: tp1 vs lean_control =="
python3 -I oracle.py compare lean_control.json n2d_tp1.json 2>&1 | grep -E "digest|IDENTICAL|DIFF"
echo "== faults this run =="
echo "new page faults: $(dmesg | tail -n +$((D+1)) | grep -c "page fault")"
for c in 0 2; do d=/sys/class/drm/card$c/device; echo "card$c vram $(( $(cat $d/mem_info_vram_used)/1048576 )) gtt $(( $(cat $d/mem_info_gtt_used)/1048576 ))"; done
echo "== DONE =="
