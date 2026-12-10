#!/usr/bin/env bash
# Frozen frame-level probe, all five session-grouped folds.
# Waits for the fusion chain first so they don't fight over CPU cores.
# Frozen features are the same for every fold, so one pair of dirs is used.
set -u
PY="C:/dev/tactile-gpu/.venv/Scripts/python.exe"
cd "$(dirname "$0")" || exit 1
until [ -f ../results/fuse_grouped_f4.json ]; do sleep 30; done
echo "=== fusion done, frozen frame probe :: $(date '+%H:%M:%S') ==="
"$PY" -u frame_probe_grouped.py --tag frozen \
      --template ../features_dinop9_patch ../features_patch_bg \
      > ../results/frame_probe_grouped_frozen.log 2>&1
echo "  exit $? :: $(date '+%H:%M:%S')"
tail -12 ../results/frame_probe_grouped_frozen.log
