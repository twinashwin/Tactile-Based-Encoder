"""Pull the needed frames out of video.mp4 / gelsight.mp4.

The dataset's own extract_frame.py writes every frame and seeks before each
one, which is very slow on H.264. This decodes each video once from start to
end and only writes frames that are in the index.

Output paths are the same as the original script's:

    <session>/video_frame/0000000053.jpg
    <session>/gelsight_frame/0000000053.jpg

Frames that already exist are skipped.

Usage:
    python extract_frames.py --index ../index.csv --frames-per-run 9
"""

import argparse
from collections import defaultdict
from pathlib import Path

import cv2
import pandas as pd
from tqdm import tqdm

from common import select_pool_frames, select_rows


def wanted_from_labels(labels_path: Path) -> dict[str, set[int]]:
    """Every labelled frame, Inconclusive (-1) included."""
    df = pd.read_csv(labels_path, header=None, names=["rel_path", "label"])
    out: dict[str, set[int]] = defaultdict(set)
    for rel in df["rel_path"]:
        session, fname = rel.split("/", 1)
        out[session].add(int(fname.replace(".jpg", "")))
    return dict(out)


def wanted_from_index(index_path: Path, unit: str, k: int) -> dict[str, set[int]]:
    """Just the frames the experiments use.

    k=1 is the middle frame of each press, k>1 is k evenly spaced frames. Uses
    the same helpers as extract_features.py.
    """
    df = pd.read_csv(index_path)
    if unit == "frame":
        sel = df
    elif k == 1:
        sel = select_rows(df, "run")
    else:
        sel = select_pool_frames(df, k)

    out: dict[str, set[int]] = defaultdict(set)
    for session, idx in zip(sel["video_id"], sel["frame_idx"]):
        out[session].add(int(idx))
    return dict(out)


def extract_stream(video_path: Path, out_dir: Path, wanted: set[int]) -> int:
    """Decode video_path in order and write the frames listed in `wanted`."""
    if not video_path.exists():
        return 0

    remaining = {i for i in wanted if not (out_dir / f"{i:010d}.jpg").exists()}
    if not remaining:
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    last = max(remaining)
    written = 0
    idx = 0
    while remaining and idx <= last:
        ok, frame = cap.read()
        if not ok:
            break  # video ended early; the caller reports it
        if idx in remaining:
            cv2.imwrite(str(out_dir / f"{idx:010d}.jpg"), frame)
            remaining.discard(idx)
            written += 1
        idx += 1
    cap.release()
    return written


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=Path, default=None,
                    help="index.csv from build_index.py (recommended)")
    ap.add_argument("--unit", choices=["run", "frame"], default="run")
    ap.add_argument("--frames-per-run", type=int, default=1,
                    help="1: middle frame; k>1: k evenly spaced frames per "
                         "press; 0: every labelled frame")
    ap.add_argument("--labels", type=Path, default=None,
                    help="label.txt; extracts every labelled frame (~45 GB)")
    ap.add_argument("--data-root", type=Path,
                    default=Path(r"C:\datasets\touch_and_go\dataset"))
    args = ap.parse_args()

    if args.index:
        wanted = wanted_from_index(args.index, args.unit, args.frames_per_run)
        source = f"{args.index} (unit={args.unit}, frames/run={args.frames_per_run})"
    elif args.labels:
        wanted = wanted_from_labels(args.labels)
        source = f"{args.labels} (all labeled frames)"
    else:
        ap.error("pass --index (recommended) or --labels")

    total = sum(len(v) for v in wanted.values())
    print(f"source: {source}")
    print(f"{len(wanted):,} sessions; {total:,} frames per stream "
          f"({total * 2:,} JPEGs at ~90 KB = ~{total * 2 * 90 / 1024 / 1024:.1f} GB)")

    complete, partial, absent, written = 0, 0, 0, 0
    for session, frames in tqdm(sorted(wanted.items()), desc="sessions"):
        sess_dir = args.data_root / session
        if not sess_dir.exists():
            absent += 1
            continue

        written += extract_stream(sess_dir / "video.mp4",
                                  sess_dir / "video_frame", frames)
        written += extract_stream(sess_dir / "gelsight.mp4",
                                  sess_dir / "gelsight_frame", frames)

        has_v = (sess_dir / "video.mp4").exists()
        has_g = (sess_dir / "gelsight.mp4").exists()
        if has_v and has_g:
            complete += 1
        elif has_v or has_g:
            partial += 1
        else:
            absent += 1

    print(f"\nwrote {written:,} new JPEGs")
    print(f"sessions with both streams : {complete:,}")
    print(f"sessions with one stream   : {partial:,}")
    print(f"sessions with no video     : {absent:,}")


if __name__ == "__main__":
    main()
