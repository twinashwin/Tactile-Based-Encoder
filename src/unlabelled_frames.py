"""Read unlabelled gel frames directly from the session videos.

Touch and Go has ~1.42M gelsight frames, but only ~250k are labelled and we
train on 6,115. The rest are useful for pretraining (pretrain_mae.py). Saving
them as JPEGs would take tens of GB, so they are decoded from gelsight.mp4 on
the fly instead, which is much faster than the GPU can train anyway.

Only pretrain on the training sessions of the fold you'll test on.
`sessions_for_fold` gives you those, using the same split as the supervised
runs.

Usage:
    from unlabelled_frames import UnlabelledFrames, sessions_for_fold
    train_sessions, test_sessions = sessions_for_fold(0)
    ds = UnlabelledFrames(train_sessions, stride=8)
"""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from torch.utils.data import IterableDataset, get_worker_info

from common import CLASS_NAMES, select_rows
from nested_cv import EXCLUDE, OUTER_FOLDS, SEED

DATA = Path("C:/datasets/touch_and_go/dataset")


def sessions_for_fold(fold: int, index=Path("../index.csv"),
                      like=Path("../features_dinop9")):
    """(train sessions, held-out sessions) for one outer fold.

    Same split as the supervised runs.
    """
    from sklearn.model_selection import StratifiedGroupKFold

    df = pd.read_csv(index)
    sel = select_rows(df, "run")
    rows = pd.read_csv(like / "rows.csv")
    sel = sel[sel.run_id.isin(set(rows.run_id))]
    sel = sel[[Path(p).exists() for p in sel.gelsight_frame_path]]
    sel = sel[[CLASS_NAMES[int(c)] not in EXCLUDE for c in sel.label]]
    groups = sel.video_id.to_numpy()
    kept = sorted(sel.label.unique().tolist())
    m = {c: i for i, c in enumerate(kept)}
    y = np.array([m[c] for c in sel.label])

    cv = StratifiedGroupKFold(OUTER_FOLDS, shuffle=True, random_state=SEED)
    for k, (tr, te) in enumerate(cv.split(np.zeros(len(y)), y, groups)):
        if k == fold:
            train_s = sorted(set(groups[tr]))
            test_s = sorted(set(groups[te]))
            assert not (set(train_s) & set(test_s))
            return train_s, test_s
    raise ValueError(f"fold {fold} out of range")


def count_frames(sessions):
    """Frame count per session, read from the video header."""
    out = {}
    for s in sessions:
        v = DATA / s / "gelsight.mp4"
        if not v.exists():
            continue
        cap = cv2.VideoCapture(str(v))
        out[s] = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
    return out


class UnlabelledFrames(IterableDataset):
    """Iterate over frames, reading several videos at once.

    Random seeks in an mp4 are slow, so each worker reads a few videos in order
    and takes turns between them. That way batches still mix different gels.

    stride: keep every Nth frame (neighbouring frames are nearly identical).
    """

    def __init__(self, sessions, stride: int = 8, size: int = 224,
                 interleave: int = 8, max_frames: int | None = None):
        self.sessions = list(sessions)
        self.stride = stride
        self.size = size
        self.interleave = interleave
        self.max_frames = max_frames

    def _shard(self):
        wi = get_worker_info()
        if wi is None:
            return self.sessions
        return self.sessions[wi.id::wi.num_workers]

    def __iter__(self):
        rng = np.random.default_rng(SEED)
        mine = list(self._shard())
        rng.shuffle(mine)
        served = 0
        pos = 0
        caps = []

        def open_next():
            nonlocal pos
            while pos < len(mine):
                v = DATA / mine[pos] / "gelsight.mp4"
                pos += 1
                if v.exists():
                    c = cv2.VideoCapture(str(v))
                    if c.isOpened():
                        return c
            return None

        for _ in range(self.interleave):
            c = open_next()
            if c is None:
                break
            caps.append([c, 0])

        while caps:
            for slot in list(caps):
                cap, n = slot
                ok, frame = cap.read()
                if not ok:
                    cap.release()
                    caps.remove(slot)
                    nc = open_next()
                    if nc is not None:
                        caps.append([nc, 0])
                    continue
                slot[1] = n + 1
                if n % self.stride:
                    continue
                g = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                if g.shape[0] != self.size or g.shape[1] != self.size:
                    g = cv2.resize(g, (self.size, self.size),
                                   interpolation=cv2.INTER_AREA)
                yield np.ascontiguousarray(g.transpose(2, 0, 1))
                served += 1
                if self.max_frames and served >= self.max_frames:
                    for c, _ in caps:
                        c.release()
                    return
