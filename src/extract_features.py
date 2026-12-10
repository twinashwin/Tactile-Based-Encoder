"""Cache embeddings from a frozen backbone for the vision and touch streams.

The backbone's head is removed and its weights frozen (a linear-probe setup), so
numbers here compare to linear-probe results, not fine-tuned ones. Vision and
touch each get their own copy of the backbone.

--backbone
    resnet18        512-d, ImageNet. ~68 img/s on CPU.
    resnet50       2048-d, ImageNet. ~22 img/s.
    dinov2_vits14   384-d, self-supervised. ~22 img/s. Keeps more texture than
                           the ImageNet classifiers, which helps on gel images.
    dinov2_vitb14   768-d, about 4x the compute of vits14.

--frames-per-run k
    Average the embeddings of k evenly spaced frames per press (1 = middle
    frame only). Still one row per press, just less noisy.

--tta
    Also embed each frame flipped and average the two.

--pool-tokens (DINOv2 only)
    cls           CLS token, D-d.
    patchmeanstd  mean and std of the patch tokens, 2D-d. Beat cls by 0.032 on
                  a 1-frame probe (0.4839 vs 0.4518), presumably because CLS
                  is built to ignore texture.
    patchmean     mean of the patch tokens, D-d.
    cls_patchstd  CLS plus patch std, 2D-d.

--save-frames
    Also save the per-frame embeddings so pool_features.py can try other
    pooling without re-running extraction.

The 256-resize/224-crop drops ~42% of each 640x480 frame. Feeding the whole
frame at 252x336 was tested and did worse (0.4325 vs 0.4518 for cls), probably
because the texture is fairly uniform and the crop keeps more resolution.

Usage:
    python extract_features.py --index ../index.csv --out ../features_dino9 \
        --backbone dinov2_vits14 --frames-per-run 9
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import (ResNet18_Weights, ResNet50_Weights, resnet18,
                                resnet50)

from common import select_pool_frames, select_rows

# ImageNet stats, which DINOv2 also uses.
NORMALIZE = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
PREPROCESS = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    NORMALIZE,
])


BG_GAIN = float(__import__("os").environ.get("BG_GAIN", 2.0))   # 2.0 clips ~4% of pixels, 1.0 ~0.5%
BG_REF_DIR = Path("C:/datasets/touch_and_go/bg_refs")
BIN_THRESH = 25.0      # same cut as segment_texture.py


def session_references(paths: list[str], ref_dir: Path = BG_REF_DIR) -> dict:
    """Load each session's no-contact reference frame (from make_bg_refs.py).

    Subtracting it removes the gel's own colour, markers and lighting, which
    differ between sessions and so don't help across a session-grouped split.

    The references come from unlabelled frames between presses. An earlier
    version used labelled contact frames, which for single-material sessions
    meant subtracting the material itself.

    Sessions without a reference are left out, and their frames are used as-is.
    """
    refs = {}
    for session in {Path(p).parent.parent.name for p in paths}:
        f = ref_dir / f"{session}.png"
        if f.exists():
            with Image.open(f) as im:
                refs[session] = np.asarray(im.convert("RGB"), dtype=np.float32)
    return refs


class FrameDataset(Dataset):
    def __init__(self, paths: list[str], refs: dict | None = None,
                 binarize: bool = False):
        self.paths = paths
        self.refs = refs
        self.binarize = binarize

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> torch.Tensor:
        path = self.paths[i]
        with Image.open(path) as im:
            im = im.convert("RGB")
            if self.refs is not None:
                ref = self.refs.get(Path(path).parent.parent.name)
                if ref is not None:
                    arr = np.asarray(im, dtype=np.float32)
                    if arr.shape == ref.shape:
                        if self.binarize:
                            # 0/255 contact mask on all 3 channels; only the
                            # contact shape is left
                            d = np.abs(arr - ref).mean(axis=2)
                            m = (d > BIN_THRESH).astype(np.uint8) * 255
                            arr = np.repeat(m[:, :, None], 3, axis=2)
                        else:
                            arr = np.clip((arr - ref) * BG_GAIN + 128.0, 0.0, 255.0)
                        im = Image.fromarray(arr.astype(np.uint8))
            return PREPROCESS(im)


def build_extractor(name: str, init=None) -> nn.Module:
    """Pretrained backbone with the head removed, frozen and in eval mode.

    eval() matters for the ResNets: in train mode BatchNorm would make each
    embedding depend on the rest of the batch.
    """
    if name == "resnet18":
        model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        model.fc = nn.Identity()
    elif name == "resnet50":
        model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        model.fc = nn.Identity()
    elif name.startswith("dinov2_"):
        model = torch.hub.load("facebookresearch/dinov2", name, verbose=False)
    else:
        raise ValueError(f"unknown backbone {name}")

    if init is not None:
        # Backbone fine-tuned by finetune_dino.py, so the 9-frame pooling and
        # other tricks here can run on the adapted encoder.
        st = torch.load(init, map_location="cpu", weights_only=False)
        sd = st.get("encoder", st)
        sd = {k[len("backbone."):]: v for k, v in sd.items()
              if k.startswith("backbone.")} or sd
        missing, unexpected = model.load_state_dict(sd, strict=False)
        assert not unexpected, f"unexpected keys in --init: {unexpected[:5]}"
        print(f"  loaded fine-tuned backbone from {Path(init).name} "
              f"({len(missing)} keys left at pretrained init)")

    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model


def forward_tokens(model, batch: torch.Tensor, mode: str) -> torch.Tensor:
    """Run the model and reduce each image to one vector according to `mode`.

    ResNets have no patch tokens, so main() only allows "cls" for them.
    """
    if mode == "cls":
        return model(batch)
    feats = model.forward_features(batch)
    cls, patches = feats["x_norm_clstoken"], feats["x_norm_patchtokens"]
    if mode == "patchmean":
        return patches.mean(1)
    if mode == "patchmeanstd":
        return torch.cat([patches.mean(1), patches.std(1)], dim=1)
    if mode == "cls_patchstd":
        return torch.cat([cls, patches.std(1)], dim=1)
    raise ValueError(mode)


def pick_device(name: str):
    """CUDA, then DirectML, then CPU.

    DirectML does ~52 img/s here vs ~15 on 8 CPU threads.
    """
    if name == "cpu":
        return torch.device("cpu"), "cpu"
    if name in ("auto", "cuda") and torch.cuda.is_available():
        return torch.device("cuda"), "cuda"
    if name in ("auto", "directml"):
        try:
            import torch_directml
            return torch_directml.device(), "directml"
        except Exception:
            pass
    return torch.device("cpu"), "cpu"


@torch.no_grad()
def embed(paths: list[str], model: nn.Module, batch_size: int, workers: int,
          tta: bool, refs: dict | None = None,
          pool_tokens: str = "cls", binarize: bool = False,
          dev: torch.device | None = None) -> np.ndarray:
    loader = DataLoader(FrameDataset(paths, refs, binarize), batch_size=batch_size,
                        shuffle=False, num_workers=workers)
    chunks = []
    for i, batch in enumerate(loader):
        if dev is not None:
            batch = batch.to(dev)
        out = forward_tokens(model, batch, pool_tokens)
        if tta:
            flipped = forward_tokens(model, torch.flip(batch, dims=[3]),
                                     pool_tokens)
            out = (out + flipped) / 2
        chunks.append(out.detach().cpu().numpy())
        done = min((i + 1) * batch_size, len(paths))
        print("\r  {:,}/{:,}".format(done, len(paths)), end="", flush=True)
    print()
    return np.concatenate(chunks).astype(np.float32)


def pool_by_run(emb: np.ndarray, run_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Average the embeddings of each run. Returns (pooled, run ids in order).

    Done with a grouped sum; a mask per run would be 6k x 56k comparisons.
    """
    order, inverse = np.unique(run_ids, return_inverse=True)
    sums = np.zeros((len(order), emb.shape[1]), dtype=np.float64)
    np.add.at(sums, inverse, emb)
    counts = np.bincount(inverse, minlength=len(order))[:, None]
    return (sums / counts).astype(np.float32), order


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=Path, default=Path("../index.csv"))
    ap.add_argument("--out", type=Path, default=Path("../features"))
    ap.add_argument("--backbone", default="resnet18",
                    choices=["resnet18", "resnet50", "dinov2_vits14",
                             "dinov2_vitb14"])
    ap.add_argument("--frames-per-run", type=int, default=1)
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--pool-tokens", default="cls",
                    choices=["cls", "patchmean", "patchmeanstd", "cls_patchstd"],
                    help="how to reduce a DINOv2 forward pass to one vector")
    ap.add_argument("--binarize", action="store_true",
                    help="embed a binary contact mask instead of the image "
                         "(implies --bg-subtract)")
    ap.add_argument("--save-frames", action="store_true",
                    help="also save per-frame embeddings for pool_features.py")
    ap.add_argument("--embed", choices=["both", "vision", "touch"], default=None,
                    help="which streams to embed (default: same as --require)")
    ap.add_argument("--bg-subtract", action="store_true",
                    help="subtract the per-session reference from the touch "
                         "frames")
    ap.add_argument("--require", choices=["both", "vision", "touch"], default="both",
                    help="'both' keeps only presses that have both streams")
    ap.add_argument("--init", default=None,
                    help="finetune_dino.py checkpoint to load the backbone from")
    ap.add_argument("--device", default="auto",
                    choices=["auto", "directml", "cuda", "cpu"])
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args()

    if args.pool_tokens != "cls" and not args.backbone.startswith("dinov2_"):
        raise SystemExit(f"--pool-tokens {args.pool_tokens} needs patch tokens; "
                         f"{args.backbone} has none. Use --pool-tokens cls.")
    embed_which = args.embed or args.require
    if args.binarize:
        args.bg_subtract = True      # the mask needs the reference

    df = pd.read_csv(args.index)
    k = args.frames_per_run
    sel = select_rows(df, "run") if k == 1 else select_pool_frames(df, k)

    has_v = sel.video_frame_path.map(lambda p: Path(p).exists())
    has_g = sel.gelsight_frame_path.map(lambda p: Path(p).exists())
    keep = {"both": has_v & has_g, "vision": has_v, "touch": has_g}[args.require]
    sel = sel[keep].reset_index(drop=True)
    if sel.empty:
        raise SystemExit(f"No frames satisfy --require {args.require}. "
                         "Run extract_frames.py first.")

    n_runs = sel.run_id.nunique()
    print(f"backbone={args.backbone} frames/run={k} tta={args.tta} "
          f"pool_tokens={args.pool_tokens} embed={embed_which}")
    print(f"{len(sel):,} frames -> {n_runs:,} presses "
          f"({len(sel) / n_runs:.1f} frames pooled per press)")

    args.out.mkdir(parents=True, exist_ok=True)
    run_ids = sel.run_id.to_numpy()
    shapes = {}

    for modality, column in (("vision", "video_frame_path"),
                             ("touch", "gelsight_frame_path")):
        if embed_which not in ("both", modality):
            continue
        paths = sel[column].tolist()
        refs = None
        if args.bg_subtract and modality == "touch":
            print("computing per-session GelSight references...")
            refs = session_references(paths)
            print(f"  {len(refs)} session references")
        print(f"{modality} embeddings:")
        model = build_extractor(args.backbone, args.init)   # per modality
        dev, kind = pick_device(args.device)
        model = model.to(dev)
        print(f"  device: {kind}")
        emb = embed(paths, model, args.batch_size, args.workers, args.tta, refs,
                    args.pool_tokens, args.binarize and modality == "touch", dev=dev)
        pooled, order = pool_by_run(emb, run_ids)
        np.save(args.out / f"{modality}.npy", pooled)
        shapes[modality] = pooled.shape
        if args.save_frames:
            np.save(args.out / f"{modality}_frames.npy", emb)
            np.save(args.out / "frame_run_ids.npy", run_ids)

    # labels and groups follow the pooled run order
    per_run = sel.drop_duplicates("run_id").set_index("run_id").loc[order]
    np.save(args.out / "labels.npy", per_run.label.to_numpy())
    np.save(args.out / "groups.npy", per_run.video_id.to_numpy())
    per_run.reset_index().to_csv(args.out / "rows.csv", index=False)

    print("\n" + " | ".join(f"{k2} {v}" for k2, v in shapes.items())
          + f" -> {args.out}")


if __name__ == "__main__":
    main()
