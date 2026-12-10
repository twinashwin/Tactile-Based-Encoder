"""Compare classifier heads (and preprocessing) on touch-only features.

The MLP head was a default, not a measured choice. With ~4,900 training presses
of 384-d features, SVMs and tree ensembles are reasonable alternatives, and the
tactile papers use them (TaCo-L gets 75.12% on Touch and Go with an SVM on
frozen features).

PCA size, whitening and class_weight are tuned on the inner folds together with
the model's own hyperparameters. In early runs PCA-whitening alone moved touch
accuracy by about 0.02, so choosing it from outer-fold scores would have biased
the result.

To keep the grid small it is tuned in two stages: preprocessing first at a
default model setting, then the model at that preprocessing. Crossing everything
would be 350 SVM fits per inner fold.

--select-on is both the inner-fold objective and the metric used to pick the
best head.

Usage:
    python touch_heads.py --features ../features_dinop9 --out ../results
    python touch_heads.py --features ../features_dinop9 ../features_dinobp9 \
        --select-on accuracy --seed 7
"""

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_class_weight

from common import CLASS_NAMES
from fusion import MlpHead, predict, train_torch_head
from nested_cv import EXCLUDE, INNER_FOLDS, OUTER_FOLDS, SEED

# Stage A picks preprocessing at a default model setting; stage B then tunes the
# model with that preprocessing fixed.

# whiten does nothing without PCA, so pca=None only appears once.
PREP = ([{"pca": None, "whiten": False}] +
        [{"pca": p, "whiten": w} for p in (64, 128, 192) for w in (True, False)])

# These heads don't take class_weight.
NO_CLASS_WEIGHT = {"kNN-cosine", "HistGB"}

STAGE_A_DEFAULT = {
    "Logistic":     {"C": 1.0},
    "SVM-RBF":      {"C": 10.0, "gamma": "scale"},
    "SVM-linear":   {"C": 1.0},
    "kNN-cosine":   {"n_neighbors": 15},
    "RandomForest": {"n_estimators": 500, "min_samples_leaf": 1},
    "HistGB":       {"max_iter": 200, "learning_rate": 0.1},
    "MLP":          {"weight_decay": 1e-4},
}

# A float gamma m means m / n_features. It's resolved at fit time because
# n_features depends on the PCA size chosen in stage A.
STAGE_B = {
    "Logistic":     [{"C": c} for c in (0.03, 0.3, 1.0, 3.0, 10.0)],
    "SVM-RBF":      [{"C": c, "gamma": g} for c in (1.0, 3.0, 10.0, 30.0, 100.0)
                     for g in ("scale", 0.3, 1.0, 3.0, 10.0)],
    "SVM-linear":   [{"C": c} for c in (0.1, 1.0, 10.0)],
    "kNN-cosine":   [{"n_neighbors": k} for k in (5, 15, 30)],
    "RandomForest": [{"n_estimators": 500, "min_samples_leaf": m} for m in (1, 3)],
    "HistGB":       [{"max_iter": 200, "learning_rate": lr} for lr in (0.05, 0.1)],
    "MLP":          [{"weight_decay": w} for w in (1e-4, 1e-2)],
}

HEADS = list(STAGE_B)


def _macro_f1(a, b):
    return f1_score(a, b, average="macro", zero_division=0)


def _acc_f1(a, b):
    """Mean of accuracy and macro-F1.

    Three classes hold 55% of the presses, so accuracy mostly tracks the big
    classes and macro-F1 mostly tracks the tiny ones (Sand has 12 presses).
    Tuning on accuracy alone dropped macro-F1 from 0.365 to 0.33.

    Because macro-F1 is lower and easier to move, a plain average ends up
    favouring the rare classes a little. That's intended.
    """
    return 0.5 * (accuracy_score(a, b) + _macro_f1(a, b))


METRICS = {
    "accuracy": accuracy_score,
    "balanced_accuracy": balanced_accuracy_score,
    "macro_f1": _macro_f1,
    "acc_f1": _acc_f1,
}


def preprocess(Xtr, others, pca=None, whiten=False, blocks=None, seed=SEED):
    """Scale, optionally PCA, then L2-normalise rows. Fit on Xtr only.

    `blocks` holds the widths of stacked feature sets. Each block is divided by
    sqrt(width) so a 1024-d block doesn't swamp a 384-d one after scaling.
    """
    sc = StandardScaler().fit(Xtr)
    out = [sc.transform(X).astype(np.float32) for X in [Xtr, *others]]

    if blocks and len(blocks) > 1:
        scales = np.concatenate([np.full(w, 1.0 / np.sqrt(w)) for w in blocks])
        out = [X * scales.astype(np.float32) for X in out]

    if pca:
        n = min(pca, out[0].shape[0], out[0].shape[1])
        p = PCA(n_components=n, whiten=whiten, random_state=seed).fit(out[0])
        out = [p.transform(X).astype(np.float32) for X in out]

    return [X / np.clip(np.linalg.norm(X, axis=1, keepdims=True), 1e-8, None)
            for X in out]


def build(kind, params, class_weight, n_features, seed=SEED):
    p = dict(params)
    cw = {"class_weight": class_weight} if kind not in NO_CLASS_WEIGHT else {}
    if kind == "Logistic":
        return LogisticRegression(max_iter=2000, **cw, **p)
    if kind in ("SVM-RBF", "SVM-linear"):
        if kind == "SVM-RBF" and p.get("gamma", "scale") != "scale":
            p["gamma"] = float(p["gamma"]) / n_features
        kernel = "rbf" if kind == "SVM-RBF" else "linear"
        return SVC(kernel=kernel, **cw, **p)
    if kind == "kNN-cosine":
        return KNeighborsClassifier(metric="cosine", **p)
    if kind == "RandomForest":
        return RandomForestClassifier(random_state=seed, n_jobs=1, **cw, **p)
    if kind == "HistGB":
        return HistGradientBoostingClassifier(random_state=seed, **p)
    raise ValueError(kind)


def fit_predict(kind, params, class_weight, Xtr, ytr, Xte, n_classes,
                Xva=None, yva=None, epochs=None, seed=SEED):
    """Returns (predictions on Xte, best_epoch or None)."""
    if kind == "MLP":
        cw = (compute_class_weight("balanced", classes=np.arange(n_classes), y=ytr)
              if class_weight == "balanced" else np.ones(n_classes))
        m = MlpHead(Xtr.shape[1], n_classes)
        m, _, ep = train_torch_head(m, Xtr, ytr, Xva, yva, epochs=epochs or 200,
                                    weight_decay=params["weight_decay"],
                                    class_weight=cw, seed=seed)
        return predict(m, Xte), ep
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = build(kind, params, class_weight, Xtr.shape[1], seed).fit(Xtr, ytr)
    return m.predict(Xte), None


# Candidates are averaged over all inner folds, as in nested_cv.py. Scoring on a
# single inner split was noisy enough to pick a bad C (about -0.03 on the SVM).
def score_candidate(kind, prep, params, class_weight, X, y, tr, inner_splits,
                    n_classes, metric, blocks, seed):
    """Mean inner-fold score for one candidate, plus the median best epoch."""
    if kind == "MLP":      # joblib already runs workers in parallel
        import torch
        torch.set_num_threads(1)
    scores, epochs = [], []
    for ia, ib in inner_splits:
        a, b = tr[ia], tr[ib]
        Xa, Xb = preprocess(X[a], [X[b]], blocks=blocks, seed=seed, **prep)
        pred, ep = fit_predict(kind, params, class_weight, Xa, y[a], Xb,
                               n_classes, Xva=Xb, yva=y[b], seed=seed)
        scores.append(METRICS[metric](y[b], pred))
        if ep:
            epochs.append(ep)
    return float(np.mean(scores)), (int(np.median(epochs)) if epochs else None)


def evaluate(X, y, groups, n_classes, label, metric, blocks, seed, n_jobs,
             heads=None):
    outer = StratifiedGroupKFold(OUTER_FOLDS, shuffle=True, random_state=seed)
    outer_splits = list(outer.split(np.zeros(len(y)), y, groups))
    rows = []

    for kind in (heads or HEADS):
        # MLP workers are heavier, so use fewer of them.
        jobs = min(n_jobs, 6) if kind == "MLP" else n_jobs
        cws = [None] if kind in NO_CLASS_WEIGHT else [None, "balanced"]
        pooled = np.full(len(y), -1)
        fold_scores, chosen = [], []

        for tr, te in outer_splits:
            assert not (set(groups[tr]) & set(groups[te]))
            inner = StratifiedGroupKFold(INNER_FOLDS, shuffle=True,
                                         random_state=seed)
            inner_splits = list(inner.split(np.zeros(len(tr)), y[tr], groups[tr]))
            run = lambda prep, params, cw: delayed(score_candidate)(
                kind, prep, params, cw, X, y, tr, inner_splits, n_classes,
                metric, blocks, seed)

            # stage A: preprocessing and class_weight
            grid_a = [(p, c) for p in PREP for c in cws]
            res_a = Parallel(n_jobs=jobs)(
                run(p, STAGE_A_DEFAULT[kind], c) for p, c in grid_a)
            prep, cw = grid_a[int(np.argmax([s for s, _ in res_a]))]

            # stage B: model hyperparameters
            grid_b = STAGE_B[kind]
            res_b = Parallel(n_jobs=jobs)(run(prep, p, cw) for p in grid_b)
            bi = int(np.argmax([s for s, _ in res_b]))
            params, budget = grid_b[bi], res_b[bi][1]

            # refit on the whole outer-train split and score the test fold once
            Xtr, Xte = preprocess(X[tr], [X[te]], blocks=blocks, seed=seed, **prep)
            pred, _ = fit_predict(kind, params, cw, Xtr, y[tr], Xte, n_classes,
                                  epochs=budget, seed=seed)
            pooled[te] = pred
            fold_scores.append(METRICS[metric](y[te], pred))
            chosen.append({**prep, **params, "class_weight": cw,
                           **({"epochs": budget} if budget else {})})

        row = {"features": label, "head": kind,
               "selected_on": metric,
               **{m: round(float(f(y, pooled)), 4) for m, f in METRICS.items()},
               "fold_std": round(float(np.std(fold_scores)), 4),
               "hyperparams": chosen}
        rows.append(row)
        print(f"  {kind:<14}{row['accuracy']:>10.4f}{row['balanced_accuracy']:>10.4f}"
              f"{row['macro_f1']:>10.4f}   +/-{row['fold_std']:.3f}   "
              f"pca={chosen[0]['pca']} cw={chosen[0]['class_weight']}", flush=True)
    return rows


def load_touch(dirs):
    """Load and hstack touch.npy from each dir. Rows must line up."""
    labels = [np.load(d / "labels.npy") for d in dirs]
    for lab in labels[1:]:
        if not np.array_equal(lab, labels[0]):
            raise SystemExit("feature dirs are not row-aligned -- labels differ")
    Ts = [np.load(d / "touch.npy") for d in dirs]
    return (np.hstack(Ts) if len(Ts) > 1 else Ts[0],
            labels[0],
            np.load(dirs[0] / "groups.npy", allow_pickle=True),
            [T.shape[1] for T in Ts])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", type=Path, nargs="+",
                    default=[Path("../features_dinop9")],
                    help="one or more feature dirs; touch.npy is stacked")
    ap.add_argument("--out", type=Path, default=Path("../results"))
    ap.add_argument("--select-on", choices=list(METRICS), default="accuracy",
                    help="inner-fold objective AND the reported headline")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--ungrouped", action="store_true",
                    help="Reproduce the leaky split used by the published "
                         "baselines: random stratified folds, sessions NOT held "
                         "out. For comparability only.")
    ap.add_argument("--n-jobs", type=int, default=12)
    ap.add_argument("--heads", nargs="+", default=None, choices=HEADS,
                    help="restrict the sweep to these heads")
    ap.add_argument("--tag", default="", help="suffix for the output filename")
    args = ap.parse_args()
    np.random.seed(args.seed)

    T, y_raw, groups, blocks = load_touch(args.features)
    if args.ungrouped:
        # One group per press turns this into a plain stratified split, which is
        # what the published Touch and Go numbers use. Presses from the same
        # session end up on both sides, so this is only for comparing with them.
        groups = np.arange(len(y_raw))
        print("*** UNGROUPED (LEAKY) SPLIT -- sessions span train and test ***")
    keep = np.array([CLASS_NAMES[int(c)] not in EXCLUDE for c in y_raw])
    for c in np.unique(y_raw):
        if len(np.unique(groups[y_raw == c])) < 2:
            keep &= y_raw != c
    T, y_raw, groups = T[keep], y_raw[keep], groups[keep]
    kept = sorted(np.unique(y_raw).tolist())
    y = np.array([{c: i for i, c in enumerate(kept)}[c] for c in y_raw])
    n_classes = len(kept)

    label = "+".join(d.name.replace("features_", "") for d in args.features)
    print(f"touch-only, {len(y):,} presses, {n_classes} classes, "
          f"{T.shape[1]}-d frozen features {blocks}")
    print(f"seed {args.seed} | selecting on {args.select_on} | n_jobs {args.n_jobs}")
    print(f"  {'head':<14}{'accuracy':>10}{'bal-acc':>10}{'macro-F1':>10}")
    rows = evaluate(T, y, groups, n_classes, label, args.select_on, blocks,
                    args.seed, args.n_jobs, args.heads)

    args.out.mkdir(parents=True, exist_ok=True)
    name = f"touch_heads{('_' + args.tag) if args.tag else ''}.json"
    (args.out / name).write_text(json.dumps(rows, indent=1))
    best = max(rows, key=lambda r: r[args.select_on])
    print(f"\nbest head: {best['head']}  acc {best['accuracy']:.4f}  "
          f"bal-acc {best['balanced_accuracy']:.4f}  "
          f"macro-F1 {best['macro_f1']:.4f}")
    print(f"wrote {args.out / name}")


if __name__ == "__main__":
    main()
