#!/usr/bin/env bash
# Frame-level probe on the press-level random split.
# Frozen runs all five folds (features already cached). Adapted only has
# fold 0, since features_ftf_* were extracted with the fold-0 encoder.
set -u
PY="C:/dev/tactile-gpu/.venv/Scripts/python.exe"
cd "$(dirname "$0")" || exit 1
echo "=== frozen, random split, 5 folds :: $(date '+%H:%M:%S') ==="
"$PY" -u frame_probe_grouped.py --tag frozen --random \
      --template ../features_dinop9_patch ../features_patch_bg \
      > ../results/frame_probe_random_frozen.log 2>&1
echo "  exit $? :: $(date '+%H:%M:%S')"
tail -10 ../results/frame_probe_random_frozen.log
echo "=== adapted, random split, fold 0 only :: $(date '+%H:%M:%S') ==="
"$PY" -u frame_probe_grouped.py --tag adapted --random --folds 0 \
      --template ../features_ftf_patch ../features_ftf_bg \
      > ../results/frame_probe_random_adapted.log 2>&1
echo "  exit $? :: $(date '+%H:%M:%S')"
tail -8 ../results/frame_probe_random_adapted.log
echo "=== done :: $(date '+%H:%M:%S') ==="
