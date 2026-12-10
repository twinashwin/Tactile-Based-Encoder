#!/usr/bin/env bash
# Frozen frame-level probe, started only once the adapted chain has finished.
#
# Running both at once was a mistake: the probe's BLAS threads took every core
# and extraction dropped from 64 frames/s to 6.1.
#
# Waits for the chain's "done" line, since the json shows up after the first
# fold.
set -u
PY="C:/dev/tactile-gpu/.venv/Scripts/python.exe"
cd "$(dirname "$0")" || exit 1
until grep -q "^=== done ::" ../results/extract_frames_grouped.log 2>/dev/null; do
  sleep 60
done
echo "=== adapted chain finished, starting frozen probe :: $(date '+%H:%M:%S') ==="
"$PY" -u frame_probe_grouped.py --tag frozen \
      --template ../features_dinop9_patch ../features_patch_bg \
      > ../results/frame_probe_grouped_frozen.log 2>&1
echo "  exit $? :: $(date '+%H:%M:%S')"
tail -14 ../results/frame_probe_grouped_frozen.log
