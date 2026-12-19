"""Liver-only positive shares and liver-only necrotic shares per H&E lobe of a run, from the checked lobe labels.

    cd ~/Projects/slideviz
    uv run --no-sync python scripts/lobe_liver_shares.py --run <run> --labels <labels> --out <dir>
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

OUTSIDE = 255  # readout position outside the tissue
POSITIVE = 125  # readout position above which a cell is positive


def unpack(stored: np.lib.npyio.NpzFile, key: str, shape: tuple[int, int]) -> np.ndarray:
    """Packed bits to a boolean grid."""
    return np.unpackbits(stored[key], count=shape[0] * shape[1]).reshape(shape).astype(bool)


def map_cells(path: Path, shape: tuple[int, int], down: int) -> np.ndarray:
    """Necrosis map calls summed onto the label grid, as a share of each grid cell."""
    with np.load(path) as stored:
        called = stored["call_E"] == 1
        top, left = (int(v) for v in json.loads(str(stored["meta"]))["origin_level_rc"])
    rr, cc = np.nonzero(called)
    gy, gx = (rr + top) // down, (cc + left) // down
    inside = (gy >= 0) & (gy < shape[0]) & (gx >= 0) & (gx < shape[1])
    counts = np.zeros(shape, np.int64)
    np.add.at(counts, (gy[inside], gx[inside]), 1)
    return counts / float(down * down)


def pct(part: float, whole: float) -> float:
    """Percentage, 0 for an empty whole."""
    return round(100 * float(part) / max(float(whole), 1.0), 3)


def main() -> None:
    """Write positive_liver.tsv (lobe, stain), necrosis_liver.tsv (lobe) and positive_grid.tsv (every readout grid)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True, help="run folder with necrosis/calls and view/predictions")
    parser.add_argument("--labels", type=Path, required=True, help="folder of the checked lobe labels")
    parser.add_argument("--out", type=Path, required=True, help="folder for the three tables")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    predictions = args.run / "view" / "predictions"
    pos_rows, nec_rows, skipped = [], [], []
    for liver_path in sorted((args.labels / "liver").glob("*.npz")):
        lobe = liver_path.stem
        with np.load(liver_path) as stored:
            shape = tuple(int(v) for v in stored["shape"])
            liver = unpack(stored, "liver", shape)
            slide = json.loads(str(stored["meta"]))["slide"]
        with np.load(args.labels / "masks" / f"{lobe}.npz") as stored:
            measured = unpack(stored, "measured", shape)
            down = int(json.loads(str(stored["meta"]))["down"])
        with np.load(args.labels / "lobe_first_checked" / f"{lobe}.npz") as stored:
            first = unpack(stored, "first", shape)
        cells = map_cells(args.run / "necrosis" / "calls" / f"{slide}_necrosis.npz", shape, down)
        tissue, on_liver = measured, measured & liver
        nec_rows.append({"lobe": lobe, "slide": slide,
                         "non_liver_pct": round(100 - pct(on_liver.sum(), tissue.sum()), 3),
                         "map_pct_tissue": pct(cells[tissue].sum(), tissue.sum()),
                         "map_pct_liver": pct(cells[on_liver].sum(), on_liver.sum()),
                         "label_pct_tissue": pct((first & tissue).sum(), tissue.sum()),
                         "label_pct_liver": pct((first & on_liver).sum(), on_liver.sum())})
        for path in sorted(predictions.glob(f"{slide.removesuffix('_he')}_*_readout.npz")):
            with np.load(path) as stored:
                if str(stored["reference"]) != slide:
                    continue
                position = stored["position"]
            stain = path.name.removesuffix("_readout.npz").rsplit("_", 1)[1]
            if position.shape != shape:
                skipped.append(f"{path.name}: grid {position.shape}, mask {shape}")
                continue
            grid_tissue = position != OUTSIDE
            positive = grid_tissue & (position > POSITIVE)
            grid_liver = grid_tissue & liver
            pos_rows.append({"lobe": lobe, "stain": stain, "tissue_cells": int(grid_tissue.sum()),
                             "liver_cells": int(grid_liver.sum()),
                             "positive_pct_tissue": pct(positive.sum(), grid_tissue.sum()),
                             "positive_pct_liver": pct((positive & liver).sum(), grid_liver.sum())})
        print(f"{lobe}: map {nec_rows[-1]['map_pct_tissue']} -> {nec_rows[-1]['map_pct_liver']} %, label "
              f"{nec_rows[-1]['label_pct_liver']} % of liver", flush=True)
    grid_rows = []
    for path in sorted(predictions.glob("*_readout.npz")):
        with np.load(path) as stored:
            position = stored["position"]
            reference = str(stored["reference"])
        grid_tissue = position != OUTSIDE
        grid_rows.append({"slide": path.name.removesuffix("_readout.npz"), "reference": reference,
                          "tissue_cells": int(grid_tissue.sum()),
                          "positive_pct_tissue": pct((grid_tissue & (position > POSITIVE)).sum(), grid_tissue.sum())})
    outputs = (("positive_liver.tsv", pos_rows), ("necrosis_liver.tsv", nec_rows), ("positive_grid.tsv", grid_rows))
    for name, rows in outputs:
        with (args.out / name).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
            writer.writeheader()
            writer.writerows(rows)
    print(f"{len(nec_rows)} lobes, {len(pos_rows)} lobe-stain rows on liver, {len(grid_rows)} readout grids, "
          f"{len(skipped)} skipped")
    for line in skipped:
        print("  skipped", line)


if __name__ == "__main__":
    main()
