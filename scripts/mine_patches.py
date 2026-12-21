"""Mine the training patches a necrosis call marks on slides without necrosis, for train_patch_head.py's mined=.

    uv run --no-sync python scripts/mine_patches.py --tiles <export_tiles.py output> --labels <patch_labels.py output> \
        --calls <necrosis_slides.py calls folder> --animals <animal> [<animal> ...] --out <mined.npz>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from patch_labels import GRID, HALF, patch_weights

from slideviz.analysis.prediction import read_calls


def call_share(rows: list[dict], calls: np.ndarray, meta: dict) -> np.ndarray:
    """Per tile and patch the share of the patch inside the call."""
    (level,) = {r["level"] for r in rows}
    (size,) = {r["size_px"] for r in rows}
    if meta["level"] != level:
        raise SystemExit(f"{rows[0]['slide']}: calls on level {meta['level']}, tiles on level {level}")
    top, left = meta["origin_level_rc"]
    height = max(top + calls.shape[0], max(r["y"] for r in rows) + size)
    width = max(left + calls.shape[1], max(r["x"] for r in rows) + size)
    necrotic = np.zeros((height, width), np.float32)
    necrotic[top:top + calls.shape[0], left:left + calls.shape[1]] = calls == 1
    weights = patch_weights(size)
    return np.stack([weights @ necrotic[r["y"]:r["y"] + size, r["x"]:r["x"] + size] @ weights.T for r in rows])


def main() -> None:
    """Write tile, patch and animal of every mined patch of the named animals."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tiles", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--calls", type=Path, required=True)
    parser.add_argument("--animals", nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists")
    rows = json.loads((args.tiles / "manifest.json").read_text())["tiles"]
    listed = (args.labels / "patch_labels_tiles.txt").read_text().split()
    if listed != [r["tile"] for r in rows]:
        raise SystemExit(f"{args.labels} and {args.tiles} list different tiles")
    tissue = np.load(args.labels / "patch_tissue.npy", mmap_mode="r")
    labels = np.load(args.labels / "patch_labels.npy", mmap_mode="r")
    animals = np.array([r["animal"] for r in rows])
    parts = []
    for animal in args.animals:
        index = np.flatnonzero(animals == animal)
        own = [rows[i] for i in index]
        (slide,) = {r["slide"] for r in own}
        calls, meta = read_calls(args.calls / f"{slide}_necrosis.npz")
        share = call_share(own, calls, meta)
        # a patch at least half inside the call, at least half tissue and labelled not necrotic
        mined = (share >= HALF) & (np.asarray(tissue[index], np.float32) >= HALF) & (np.asarray(labels[index]) == 0)
        tile, row, col = np.nonzero(mined)
        parts.append((index[tile], row * GRID + col, np.full(len(tile), animal)))
        print(f"{animal}: {len(own):,} tiles, {len(tile):,} patches mined", flush=True)
    tile, patch, animal = (np.concatenate(column) for column in zip(*parts, strict=True))
    np.savez(args.out, tile=tile, patch=patch, animal=animal)
    print(f"{len(tile):,} patches: {args.out}")


if __name__ == "__main__":
    main()
