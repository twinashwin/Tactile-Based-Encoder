#!/usr/bin/env bash
# Per-frame features from the fine-tuned encoder, for frame_linear_probe.py.
# The published numbers (STT supplementary, Table 6) are per-frame linear
# probes, so ours need to be measured the same way to compare.
set -u
PY="C:/dev/tactile-gpu/.venv/Scripts/python.exe"
CK="../results/ft_ckpt_leaky10/fold0_best.pt"
cd "$(dirname "$0")" || exit 1
for view in patch bg; do
  OUT="../features_ftf_${view}"
  [ -f "$OUT/touch_frames.npy" ] && { echo "$view: cached"; continue; }
  EXTRA=""; [ "$view" = "bg" ] && EXTRA="--bg-subtract"
  echo "=== per-frame extraction, $view :: $(date '+%H:%M:%S') ==="
  "$PY" -u extract_features.py --backbone dinov2_vits14 --frames-per-run 9 \
        --pool-tokens patchmeanstd --embed touch --require both $EXTRA \
        --save-frames --init "$CK" --device directml --out "$OUT" \
        > "../results/extract_ftf_${view}.log" 2>&1
  echo "  exit $? :: $(date '+%H:%M:%S')"
done
echo "=== done :: $(date '+%H:%M:%S') ==="
