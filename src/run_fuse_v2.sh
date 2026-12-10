#!/usr/bin/env bash
# Re-run fusion on both splits after fixing the late-fusion weight selection.
# Only late_fusion should change; the other rows should match the old run.
# Threads are capped so the extraction running alongside isn't starved.
set -u
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
PY="C:/dev/tactile-gpu/.venv/Scripts/python.exe"
cd "$(dirname "$0")" || exit 1
for k in 0 1 2 3 4; do
  echo "=== grouped fold $k :: $(date '+%H:%M:%S') ==="
  "$PY" -u fuse_ft.py --grouped --fold "$k" --vision ../features_dinop9 \
        --touch "../features_ftg${k}_patch" "../features_ftg${k}_bg" \
        --out "../results/fuse_grouped_v2_f${k}.json" \
        > "../results/fuse_grouped_v2_f${k}.log" 2>&1
  grep -E "weight chosen|^concat|^vision|^touch|^late_fusion|^oracle" \
       "../results/fuse_grouped_v2_f${k}.log"
done
for k in 0 1 2 3 4; do
  SUF=""; [ "$k" -gt 0 ] && SUF="$k"
  echo "=== random fold $k :: $(date '+%H:%M:%S') ==="
  "$PY" -u fuse_ft.py --fold "$k" --vision ../features_dinop9 \
        --touch "../features_ftl${SUF}_patch" "../features_ftl${SUF}_bg" \
        --out "../results/fuse_random_v2_f${k}.json" \
        > "../results/fuse_random_v2_f${k}.log" 2>&1
  grep -E "weight chosen|^concat|^vision|^touch|^late_fusion|^oracle" \
       "../results/fuse_random_v2_f${k}.log"
done
echo "=== done :: $(date '+%H:%M:%S') ==="
