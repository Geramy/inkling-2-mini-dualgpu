#!/bin/bash
# Installs the two-replica descriptors and units under $HOME. Nothing is enabled or started.
set -eu
H=$(cd "$(dirname "$0")" && pwd)
UNITS=$HOME/.config/systemd/user

for replica in a b; do
  dir=$HOME/tp/service-$replica
  mkdir -p "$dir" "$dir/spill"
  cp "$H/devices-$replica.json" "$dir/devices.json"
  for shard in 0 1; do
    sed "s#%h#$HOME#g; s#%r#$replica#g" "$H/deploy-s$shard.json" > "$dir/deploy-s$shard.json"
  done
done

cp "$H/router.json" "$HOME/tp/router.json"

mkdir -p "$UNITS"
cp "$H"/loom-serve-a.service "$H"/loom-serve-b.service "$H"/loom-router.service "$UNITS/"
XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR:-/run/user/$(id -u)} systemctl --user daemon-reload
echo "installed; start with: systemctl --user start loom-serve-a loom-serve-b loom-router"
