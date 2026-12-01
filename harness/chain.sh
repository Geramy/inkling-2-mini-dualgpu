#!/bin/bash
cd /root/tp
echo "################ REBUILD ################"
./rebuild.sh 2>&1 | tail -12 || { echo "REBUILD FAILED"; exit 1; }
echo "################ RECHECK (known-good case) ################"
./verify_long.sh 9971 RECHECK 200 2>&1 | grep -E "^\[RECHECK\]|phase|reg s" 
grep -q "SHARDS IDENTICAL\|SHARDS BYTE-IDENTICAL" /root/tp/out_RECHECK.txt || { echo "RECHECK FAILED - not proceeding"; exit 1; }
echo "################ PROBE ctx=131072 rows=4 ################"
NREQ=1 MAXTOK=32 PORT=9993 ./agents4.sh 131072 4 PROBE131K 29gib 2>&1 | grep -E "^\[PROBE131K\]|^card0|descriptors"
