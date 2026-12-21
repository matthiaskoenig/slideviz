"""Tile descriptions of whole slides for the liver head: 200 um tiles with tissue, described by the frozen encoder.

    uv run --with-editable .. python embed_slides.py --slides <folder of sidecars> --out <folder> \
        [--shard 0/5] [--device cuda:0]

Every slide with a sidecar is read once at the level nearest TARGET_UM and cut into a grid of TILE_UM tiles; tiles
with MIN_TISSUE or more tissue are resized to the encoder input and described by its summary token. Writes
<out>/<stem>.npz per slide: emb (tiles x 384, float16), centre_um (row and column of each tile centre in um from the
top left of the slide's frame), tissue (tissue share per tile) and meta (JSON: slide, file, level, um_per_px, tile_um,
tile_px, grid, model, min_tissue). A slide whose file exists is skipped. --shard i/n takes every n-th slide from the
i-th, one process per GPU.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn.functional as F

from slideviz.analysis.pieces import level_frame, tissue_of
from slideviz.analysis.tiling import pick_level_um
from slideviz.io.reader import open_slide

MODEL = "hf-hub:1aurent/vit_small_patch8_224.lunit_dino"
INPUT_PX = 224
TARGET_UM = 0.9
TILE_UM = 200.0
MIN_TISSUE = 0.2
BATCH = 256
READ_THREADS = 8


def slides_of(folder: Path) -> list[tuple[str, Path]]:
    """(stem, slide path) of every sidecar of the folder that names a file."""
    found = []
    for path in sorted(folder.glob("*.json")):
        data = json.loads(path.read_text())
        if isinstance(data, dict) and "file" in data:
            found.append((path.name.removesuffix(".json").removesuffix(".ome"), folder / data["file"]))
    return found


def read_level(path: Path) -> tuple[np.ndarray, int, float]:
    """The slide's RGB level nearest TARGET_UM, its level index and its um per px."""
    info, levels = open_slide(path, 0)
    shapes = [lv.shape for lv in levels]
    level = pick_level_um(shapes, info.pixel_size_um, TARGET_UM)
    _, (w0, wl) = level_frame(path, level, shapes)
    um = info.pixel_size_um * w0 / wl
    rgb = np.asarray(levels[level][..., :3].compute(scheduler="threads", num_workers=READ_THREADS))
    return rgb, level, um


def embed(encoder, mean: torch.Tensor, std: torch.Tensor, tiles: np.ndarray, device: str) -> np.ndarray:
    """Summary token of every tile (n x px x px x 3 uint8), resized to the encoder input."""
    out = []
    for start in range(0, len(tiles), BATCH):
        x = torch.from_numpy(tiles[start:start + BATCH]).to(device).permute(0, 3, 1, 2).float() / 255.0
        x = F.interpolate(x, size=(INPUT_PX, INPUT_PX), mode="bicubic", antialias=True, align_corners=False)
        x = (x.clamp(0, 1) - mean) / std
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            out.append(encoder(x).float().cpu().numpy())
    return np.concatenate(out).astype(np.float16) if out else np.zeros((0, 384), np.float16)


def describe(stem: str, path: Path, encoder, mean: torch.Tensor, std: torch.Tensor, device: str) -> dict:
    """The arrays and meta of one slide's tissue tiles."""
    rgb, level, um = read_level(path)
    px = max(1, round(TILE_UM / um))
    rows, cols = rgb.shape[0] // px, rgb.shape[1] // px
    tissue = tissue_of(rgb)[:rows * px, :cols * px].reshape(rows, px, cols, px).mean(axis=(1, 3))
    keep = np.argwhere(tissue >= MIN_TISSUE)
    tiles = (np.stack([rgb[r * px:(r + 1) * px, c * px:(c + 1) * px] for r, c in keep]) if len(keep)
             else np.zeros((0, px, px, 3), np.uint8))
    meta = {"slide": stem, "file": str(path), "level": int(level), "um_per_px": um, "tile_um": px * um,
            "tile_px": px, "grid": [rows, cols], "model": MODEL, "min_tissue": MIN_TISSUE}
    return {"emb": embed(encoder, mean, std, tiles, device), "centre_um": ((keep + 0.5) * px * um).astype(np.float32),
            "tissue": tissue[tuple(keep.T)].astype(np.float32), "meta": json.dumps(meta)}


def main() -> None:
    """Describe the shard's slides one after the other."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--slides", type=Path, required=True, help="folder of sidecars beside their slides")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--shard", default="0/1", help="i/n: every n-th slide from the i-th")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    i, n = (int(v) for v in args.shard.split("/"))
    jobs = slides_of(args.slides)[i::n]
    encoder = timm.create_model(MODEL, pretrained=True, num_classes=0).eval().to(args.device)
    config = timm.data.resolve_model_data_config(encoder)
    mean = torch.tensor(config["mean"], device=args.device).view(1, 3, 1, 1)
    std = torch.tensor(config["std"], device=args.device).view(1, 3, 1, 1)
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"shard {args.shard}: {len(jobs)} slides on {args.device}", flush=True)
    for stem, path in jobs:
        target = args.out / f"{stem}.npz"
        if target.exists():
            continue
        start = time.time()
        try:
            arrays = describe(stem, path, encoder, mean, std, args.device)
        except (OSError, RuntimeError, ValueError, KeyError) as error:  # an unreadable slide is named, the rest go on
            print(f"FAILED {stem}: {error}", flush=True)
            continue
        partial = args.out / f"{stem}.npz.partial"
        with partial.open("wb") as handle:
            np.savez(handle, **arrays)
        partial.replace(target)
        print(f"{stem}: {len(arrays['emb'])} tiles, {time.time() - start:.0f} s", flush=True)
    print(f"shard {args.shard} done", flush=True)


if __name__ == "__main__":
    main()
