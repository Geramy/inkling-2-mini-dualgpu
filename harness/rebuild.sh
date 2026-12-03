#!/bin/bash
# Installs the tensor-parallel program from the repo into the served package.
# The repo is the source of record; nothing here edits .loom files.
set -e
cd /root/tp
if [ -n "$SKIP_REDUCE" ]; then
  echo "SKIP_REDUCE arms are gone with the patch chain; branch the repo instead" >&2
  exit 1
fi
rsync -a --delete dualgpu/program/ pkg-tp/program/
echo "INSTALLED $(cd dualgpu && git rev-parse --short HEAD) $(find pkg-tp/program -name '*.loom' | wc -l) loom files"
