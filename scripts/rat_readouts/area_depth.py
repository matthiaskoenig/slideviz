"""Depth of the necrotic areas of a necrosis run: distance from an area's edge to its deepest point, per slide.

    uv run --no-sync python scripts/rat_readouts/area_depth.py --calls <necrosis run>/calls --out <file.tsv> \
        [--workers 8]
"""

from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt, label, maximum

from slideviz.resources import workers

MIN_PX = 100  # smallest necrotic area of a slide that is measured, in map pixels
SLIDE_GB = 96.0  # memory of one rat slide being measured


def slide_depth(path: Path) -> dict | None:
    """Depth numbers of one slide's necrosis call in µm; None below MIN_PX."""
    with np.load(path) as stored:
        call, meta = stored["call_E"], json.loads(str(stored["meta"]))
    um = meta["um_per_px"]
    mask = call == 1
    if mask.sum() < MIN_PX:
        return None
    depth = distance_transform_edt(mask) * um
    areas, count = label(mask)
    deepest = maximum(depth, areas, np.arange(1, count + 1))
    size = np.bincount(areas.ravel())[1:]
    order = np.argsort(deepest)
    share = np.cumsum(size[order]) / size.sum()
    return {"slide": path.name.removesuffix("_necrosis.npz"), "areas": int(count), "um_per_px": round(float(um), 4),
            "pixel_depth_median_um": round(float(np.median(depth[mask])), 1),
            # deepest point of the area that holds the median necrotic pixel, areas sorted by depth
            "area_depth_weighted_median_um": round(float(deepest[order][np.searchsorted(share, 0.5)]), 1),
            "pixel_depth_p95_um": round(float(np.percentile(depth[mask], 95)), 1)}


def main() -> None:
    """Measure every H&E call in the folder, write the table and print the medians over the slides."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--calls", type=Path, required=True, help="folder of <H&E stem>_necrosis.npz")
    parser.add_argument("--out", type=Path, required=True, help="table, one row per slide")
    parser.add_argument("--workers", type=int, default=workers(gb_each=SLIDE_GB),
                        help="slides measured at once (default: from the cores and free memory)")
    args = parser.parse_args()
    paths = sorted(args.calls.glob("*_necrosis.npz"))
    with ProcessPoolExecutor(max(1, min(args.workers, len(paths)))) as pool:
        rows = [row for row in pool.map(slide_depth, paths) if row]
    with args.out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for key in ("pixel_depth_median_um", "area_depth_weighted_median_um", "pixel_depth_p95_um"):
        values = np.array([row[key] for row in rows])
        low, mid, high = np.percentile(values, [25, 50, 75])
        print(f"{key}: median {mid:.0f}, quartiles {low:.0f} to {high:.0f}, max {values.max():.0f}; {len(rows)} slides")


if __name__ == "__main__":
    main()
