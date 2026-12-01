#!/bin/bash
# Stops the sharded server and confirms both cards gave their memory back.
#
# Kill by PID on purpose: `pkill -f` on a port or script name matches the
# command line of your own ssh session and kills the connection instead.
# A pool reservation is held for the life of the process - unregistering frees
# nothing - and a server on an elastic pool can refuse SIGTERM, so this
# escalates to SIGKILL, which does reclaim.
set -u
PORT=${1:-8080}
vram () { for c in card0 card2; do
  printf '%s=%sMiB ' "$c" "$(( $(cat /sys/class/drm/$c/device/mem_info_vram_used) / 1048576 ))"
done; echo; }

PIDS=$(pgrep -x loom-serve || true)
[ -n "$PIDS" ] || { echo "no loom-serve running"; vram; exit 0; }
echo "stopping: $PIDS"
for p in $PIDS; do kill -TERM "$p" 2>/dev/null || true; done
for i in $(seq 1 10); do sleep 1; pgrep -x loom-serve >/dev/null || break; done
if pgrep -x loom-serve >/dev/null; then
  echo "SIGTERM refused, escalating to SIGKILL"
  for p in $(pgrep -x loom-serve); do kill -9 "$p" 2>/dev/null || true; done
  sleep 8
fi
rm -f /root/tp/serve-$PORT.pid
pgrep -x loom-serve >/dev/null && echo "WARNING: still alive" || echo "stopped"
vram
