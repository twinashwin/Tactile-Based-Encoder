"""Things shared by the other scripts.

Frame extraction and feature extraction both pick frames with the functions
here, so they always agree on which JPEGs exist.
"""

import pandas as pd

CLASS_NAMES = {
    0: "Concrete", 1: "Plastic", 2: "Glass", 3: "Wood", 4: "Metal",
    5: "Brick", 6: "Tile", 7: "Leather", 8: "Synthetic Fabric",
    9: "Natural Fabric", 10: "Rubber", 11: "Paper", 12: "Tree",
    13: "Grass", 14: "Soil", 15: "Rock", 16: "Gravel", 17: "Sand",
    18: "Plants", 19: "Others",
}


def select_rows(df: pd.DataFrame, unit: str) -> pd.DataFrame:
    """Pick the rows to use.

    unit="frame": every labelled frame (~27x more rows, mostly near-duplicates).
    unit="run": the middle frame of each press, where contact is firmest.
    """
    if unit == "frame":
        return df.reset_index(drop=True)

    # take the middle row by position within the run, not by frame_idx
    df = df.sort_values(["run_id", "frame_idx"]).reset_index(drop=True)
    position = df.groupby("run_id").cumcount()
    run_length = df.groupby("run_id")["frame_idx"].transform("size")
    return df[position == run_length // 2].reset_index(drop=True)


def select_pool_frames(df: pd.DataFrame, k: int) -> pd.DataFrame:
    """Keep up to `k` evenly spaced frames per press, for averaging embeddings.

    k <= 0 keeps every frame. Short presses just give fewer frames, never
    duplicates.
    """
    if k <= 0:
        return df.sort_values(["run_id", "frame_idx"]).reset_index(drop=True)

    df = df.sort_values(["run_id", "frame_idx"]).reset_index(drop=True)
    position = df.groupby("run_id").cumcount()
    run_length = df.groupby("run_id")["frame_idx"].transform("size")
    df = df.assign(_bucket=(position * k // run_length))
    return (df.drop_duplicates(subset=["run_id", "_bucket"])
              .drop(columns="_bucket")
              .reset_index(drop=True))
