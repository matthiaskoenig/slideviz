"""Necrotic regions per slide: their number, sizes and how far they have merged, from the necrosis map's calls.

    uv run --no-sync python scripts/necrosis_regions.py --calls <necrosis_slides.py calls> --out <dir> --workers 10

The calls (call_E: 1 necrotic, 0 not, 255 not measured) are binned to working pixels of about WORK_UM: a working
pixel counts when at least half of it is measured and is necrotic when at least half of its measured pixels are.
A region is a group of necrotic working pixels touching by an edge or a corner; regions under MIN_UM2 are left out.
Writes regions.tsv, one row per slide: measured tissue (mm2), necrotic share in regions (%), regions, regions per
mm2 of tissue, median and 90th percentile region area (um2), share of the necrotic area in the largest region; and
regions.json with the settings and the code version.
"""

from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from scipy import ndimage

from slideviz.analysis.prediction import CALL_NOT_MEASURED
from slideviz.data.provenance import code_version
from slideviz.resources import workers

WORK_UM = 1.77  # side of a working pixel
MIN_UM2 = 500.0  # smallest region counted
SUFFIX = "_necrosis.npz"


def regions(path: Path) -> dict:
    """The region numbers of one slide's calls."""
    with np.load(path) as stored:
        calls, meta = stored["call_E"], json.loads(str(stored["meta"]))
    factor = max(1, round(WORK_UM / meta["um_per_px"]))
    um = meta["um_per_px"] * factor
    height, width = calls.shape[0] // factor * factor, calls.shape[1] // factor * factor
    blocks = calls[:height, :width].reshape(height // factor, factor, width // factor, factor)
    measured = (blocks != CALL_NOT_MEASURED).sum(axis=(1, 3))
    counted = 2 * measured >= factor * factor
    necrotic = counted & (2 * (blocks == 1).sum(axis=(1, 3)) >= measured)
    labels, _ = ndimage.label(necrotic, structure=np.ones((3, 3)))
    areas = np.bincount(labels.ravel())[1:] * um * um
    kept = areas[areas >= MIN_UM2]
    tissue_mm2 = counted.sum() * um * um / 1e6
    some = len(kept) > 0
    return {"slide": meta["slide"], "tissue_mm2": round(float(tissue_mm2), 2),
            "necrotic_pct": round(100 * float(kept.sum()) / 1e6 / tissue_mm2, 2) if tissue_mm2 else None,
            "regions": len(kept), "regions_per_mm2": round(len(kept) / tissue_mm2, 2) if tissue_mm2 else None,
            "median_um2": round(float(np.median(kept))) if some else None,
            "p90_um2": round(float(np.percentile(kept, 90))) if some else None,
            "largest_share": round(float(kept.max() / kept.sum()), 3) if some else None}


def main() -> None:
    """Measure every slide's calls and write the table and its record."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--calls", type=Path, required=True, help="necrosis_slides.py output: <slide>_necrosis.npz")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=workers(), help="slides measured at once")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    paths = sorted(args.calls.glob(f"*{SUFFIX}"))
    if not paths:
        raise SystemExit(f"no *{SUFFIX} in {args.calls}")
    with ProcessPoolExecutor(max(1, min(args.workers, len(paths)))) as pool:
        rows = list(pool.map(regions, paths))
    with (args.out / "regions.tsv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    (args.out / "regions.json").write_text(json.dumps({
        "written": datetime.now(UTC).isoformat(timespec="seconds"), "code": code_version(Path(__file__)),
        "writer": "scripts/necrosis_regions.py", "calls": str(args.calls.resolve()), "slides": len(rows),
        "work_um": WORK_UM, "min_um2": MIN_UM2}, indent=1) + "\n")
    print(f"{len(rows)} slides, written to {args.out / 'regions.tsv'}", flush=True)


if __name__ == "__main__":
    main()
