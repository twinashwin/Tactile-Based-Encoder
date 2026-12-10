"""Pool saved per-frame embeddings (from --save-frames) into a feature dir.

Much faster than re-running extract_features.py (~55 min) to try a new pooling.

Besides the mean, this can add the std across a press's frames, as a rough
measure of how the gel changed during the press (softer materials should give
more).

Note that presses vary in length (median 27 frames, min 11) and the k frames
are spread evenly, so the gap between sampled frames varies too. Some of the
std is down to press length rather than material.

Usage:
    python pool_features.py --frames ../features_dinop9_patch \
        --recipe meanstd --out ../features_dinop9_patch_ms
"""

import argparse
import shutil
from pathlib import Path

import numpy as np


def grouped_moments(emb: np.ndarray, run_ids: np.ndarray):
    """Mean, std and max per run. Returns (mean, std, max, run order).

    std is sqrt(E[x^2] - E[x]^2), clipped at 0 for rounding error.
    """
    order, inverse = np.unique(run_ids, return_inverse=True)
    n, d = len(order), emb.shape[1]
    counts = np.bincount(inverse, minlength=n)[:, None].astype(np.float64)

    sums = np.zeros((n, d)); np.add.at(sums, inverse, emb.astype(np.float64))
    sqs = np.zeros((n, d)); np.add.at(sqs, inverse, emb.astype(np.float64) ** 2)
    mean = sums / counts
    std = np.sqrt(np.clip(sqs / counts - mean ** 2, 0.0, None))

    mx = np.full((n, d), -np.inf)
    np.maximum.at(mx, inverse, emb.astype(np.float64))
    return (mean.astype(np.float32), std.astype(np.float32),
            mx.astype(np.float32), order)


RECIPES = {
    "mean":       lambda m, s, x: m,
    "meanstd":    lambda m, s, x: np.hstack([m, s]),
    "meanmax":    lambda m, s, x: np.hstack([m, x]),
    "meanstdmax": lambda m, s, x: np.hstack([m, s, x]),
    "std":        lambda m, s, x: s,
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=Path, required=True,
                    help="feature dir written with --save-frames")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--recipe", choices=list(RECIPES), default="meanstd")
    ap.add_argument("--modality", default="touch", choices=["touch", "vision"])
    args = ap.parse_args()

    emb = np.load(args.frames / f"{args.modality}_frames.npy")
    run_ids = np.load(args.frames / "frame_run_ids.npy", allow_pickle=True)
    if len(emb) != len(run_ids):
        raise SystemExit(f"{len(emb)} frames but {len(run_ids)} run ids")

    mean, std, mx, order = grouped_moments(emb, run_ids)
    pooled = RECIPES[args.recipe](mean, std, mx)

    # keep the source dir's row order so the labels still line up
    ref_order = np.load(args.frames / "labels.npy")
    if len(order) != len(ref_order):
        raise SystemExit(f"{len(order)} runs pooled but {len(ref_order)} labels")

    args.out.mkdir(parents=True, exist_ok=True)
    np.save(args.out / f"{args.modality}.npy", pooled)
    for f in ("labels.npy", "groups.npy", "rows.csv"):
        shutil.copy2(args.frames / f, args.out / f)

    frames_per_run = len(emb) / len(order)
    print(f"{len(emb):,} frames -> {len(order):,} presses "
          f"({frames_per_run:.1f} per press)")
    print(f"recipe={args.recipe}  {emb.shape[1]}-d -> {pooled.shape[1]}-d")
    print(f"finite: {np.isfinite(pooled).all()}  -> {args.out}")


if __name__ == "__main__":
    main()
