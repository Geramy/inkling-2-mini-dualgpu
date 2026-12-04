#!/bin/bash
# Installs the program and the package files from this repo into the served package.
# The repo is the source of record; nothing here edits .loom files.
set -e
REPO=$(cd "$(dirname "$0")/.." && pwd)
PKG=${PKG:-$HOME/tp/pkg-tp}
if [ -n "$SKIP_REDUCE" ]; then
  echo "SKIP_REDUCE arms are gone with the patch chain; branch the repo instead" >&2
  exit 1
fi
rsync -a --delete "$REPO/program/" "$PKG/program/"
cp "$REPO"/package/weights.loom "$REPO"/package/model.json "$REPO"/package/llm_config.json "$REPO"/package/model.json.lock "$PKG/"
echo "INSTALLED $(git -C "$REPO" rev-parse --short HEAD) $(find "$PKG/program" -name '*.loom' | wc -l) loom files and 4 package files into $PKG"
