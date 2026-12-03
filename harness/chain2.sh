#!/bin/bash
cd /root/tp
echo "################ RECHECK (known-good case, rebuilt package) ################"
bash verify_long.sh 9971 RECHECK 200
echo "RECHECK exit=$?"
if ! grep -q "SHARDS IDENTICAL\|SHARDS BYTE-IDENTICAL" /root/tp/out_RECHECK.txt 2>/dev/null; then
  echo "################ RECHECK FAILED - stopping ################"; exit 1
fi
echo "################ PROBE ctx=131072 rows=4 (resident after first request) ################"
NREQ=1 MAXTOK=32 PORT=9993 bash agents4.sh 131072 4 PROBE131K 29gib
