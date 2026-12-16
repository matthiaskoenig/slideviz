"""Final pre-necrosis call and pre-necrotic share of every Jena H&E lobe beside its necrotic share, from the
pre-necrosis calls and the necrosis calls, run on gpu1 in the slideviz env.

    cd ~/Projects/slideviz && uv run --no-sync python <this file> \
        --pre <pre-necrosis calls> --necrosis <necrosis calls> --slides <run>/view --liver <liver masks> \
        --out <dir> --workers 8

Both call folders are scripts/necrosis_slides.py output on the same tiles' grid (call_E: the map snapped to the H&E,
1 called, 0 not, 255 not measured). The final call: the head's call outside the necrosis map (a pixel called by both
is necrotic), without glass (total stain optical density against the slide's glass colour below dab.GLASS_OD after a
Gaussian of GLASS_SIGMA_UM, the lumen rule's measure at the map's level), opened with a disk of OPEN_UM, pieces of at
least MIN_UM2. On the 8 checked fields the glass cut takes 0.5 % and the shape rule 0.1 % of the hand pre-necrosis
(glass_fields.py). Shares are of the measured tissue of the necrosis calls (covered by a tile, inside the outline,
outside lumina), the denominator of the necrotic share. With --liver (the checked liver masks, one
<animal>_<lobe>.npz per lobe on the label grid) both shares are of the measured liver only: gut, fat, muscle and other
pieces off the liver mask leave the call (255 in the call file) and the denominator; the all-tissue shares stay as
*_all columns. Writes <slide>_prenecrosis.npz (call: 1, 0, 255 as above) and readout.tsv.
"""

from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_opening, gaussian_filter, label
from skimage.morphology import disk

from slideviz.analysis.dab import GLASS_OD, glass_colour, stain_od
from slideviz.analysis.tissue import mask_from_level, pick_level
from slideviz.data.registration import read_sidecar
from slideviz.io.reader import open_slide

NOT_MEASURED = 255
GLASS_SIGMA_UM = 1.0
OPEN_UM = 2.0  # thinner rims than twice this go
MIN_UM2 = 100.0
ROWS = 2048  # level rows per density block


def calls(path: Path) -> tuple[np.ndarray, dict]:
    """The snapped call map and its record."""
    with np.load(path) as stored:
        return stored["call_E"], json.loads(str(stored["meta"]))


def glass(slides: Path, meta: dict, shape: tuple[int, int]) -> np.ndarray:
    """Glass-like pixels of the map's box at its level, in row blocks overlapping by four sigma."""
    _, levels = open_slide(slides / read_sidecar(slides, meta["slide"])["file"])
    coarse = np.asarray(levels[pick_level(levels)])[..., :3]
    glass_rgb = glass_colour(coarse, mask_from_level(coarse))
    level = levels[meta["level"]]
    (r0, c0), (h, w) = meta["origin_level_rc"], shape
    sigma = GLASS_SIGMA_UM / meta["um_per_px"]
    pad = int(np.ceil(4 * sigma))
    out = np.zeros(shape, bool)
    for top in range(0, h, ROWS):
        a, b = max(top - pad, 0), min(top + ROWS + pad, h)
        rgb = np.asarray(level[r0 + a:r0 + b, c0:c0 + w, :3].compute(scheduler="synchronous"))
        density = gaussian_filter(stain_od(rgb, glass_rgb).sum(axis=-1), sigma)
        out[top:min(top + ROWS, h)] = density[top - a:top - a + min(ROWS, h - top)] < GLASS_OD
    return out


def liver_on_grid(liver_dir: Path, slide: str, meta: dict, shape: tuple[int, int]) -> tuple[np.ndarray, str]:
    """The lobe's liver mask moved onto the call grid (label cell = level position // down), and its file."""
    path = liver_dir / (slide.split("_", 2)[2].removesuffix("_he").split("_", 1)[1] + ".npz")
    with np.load(path) as stored:
        cells = tuple(int(v) for v in stored["shape"])
        liver = np.unpackbits(stored["liver"], count=cells[0] * cells[1]).reshape(cells).astype(bool)
        liver_meta = json.loads(str(stored["meta"]))
    if liver_meta["slide"] != slide:
        raise SystemExit(f"{path}: mask of {liver_meta['slide']}, not {slide}")
    down = 2 ** (liver_meta["level"] - meta["level"])
    if down != int(liver_meta["down"]):
        raise SystemExit(f"{path}: down {liver_meta['down']} against levels {meta['level']} -> {liver_meta['level']}")
    rows = (np.arange(shape[0]) + meta["origin_level_rc"][0]) // down
    cols = (np.arange(shape[1]) + meta["origin_level_rc"][1]) // down
    r_in, c_in = rows < cells[0], cols < cells[1]
    out = np.zeros(shape, bool)
    out[np.ix_(r_in, c_in)] = liver[np.ix_(rows[r_in], cols[c_in])]
    return out, str(path)


def one_lobe(job: tuple) -> dict:
    """One lobe's final call written, and its row."""
    pre_path, necrosis, slides, liver_dir, out = job
    pre, pre_meta = calls(pre_path)
    nec, nec_meta = calls(necrosis / pre_path.name)
    if (pre.shape != nec.shape or pre_meta["origin_level_rc"] != nec_meta["origin_level_rc"]
            or pre_meta["level"] != nec_meta["level"]):
        raise SystemExit(f"{pre_path.name}: grids differ, {pre.shape} {pre_meta['origin_level_rc']} against "
                         f"{nec.shape} {nec_meta['origin_level_rc']}")
    um = pre_meta["um_per_px"]
    measured = nec != NOT_MEASURED
    called_nec = measured & (nec == 1)
    head = measured & (pre == 1) & ~called_nec
    no_glass = head & ~glass(slides, pre_meta, pre.shape)
    opened = binary_opening(no_glass, disk(max(1, round(OPEN_UM / um))))
    pieces, _ = label(opened)
    sizes = np.bincount(pieces.ravel()) * um * um
    big = np.flatnonzero(sizes >= MIN_UM2)
    final = np.isin(pieces, big[big > 0])
    slide = pre_meta["slide"]
    liver, liver_file = liver_on_grid(liver_dir, slide, pre_meta, pre.shape) if liver_dir else (measured, "")
    on_liver = measured & liver
    record = {"slide": slide, "level": pre_meta["level"], "um_per_px": um, "origin_level_rc": pre_meta["origin_level_rc"],
              "head_cutoff": pre_meta["cutoff"], "necrosis_file": str(necrosis / pre_path.name),
              "pre_file": str(pre_path), "glass_od": GLASS_OD, "glass_sigma_um": GLASS_SIGMA_UM,
              "open_um": OPEN_UM, "min_um2": MIN_UM2, "liver_file": liver_file,
              "shares_of": "measured liver" if liver_dir else "measured tissue"}
    np.savez_compressed(out / f"{slide}_prenecrosis.npz",
                        call=np.where(on_liver, final, NOT_MEASURED).astype(np.uint8), meta=json.dumps(record))
    n = max(int(measured.sum()), 1)
    n_liver = max(int(on_liver.sum()), 1)
    pct = (lambda a: round(100 * int(a.sum()) / n, 2))
    pct_liver = (lambda a: round(100 * int((a & on_liver).sum()) / n_liver, 2))
    row = {"lobe": slide.removeprefix("mouse_apap_").removesuffix("_he"), "tissue_mm2": nec_meta["tissue_mm2"],
           "liver_pct_of_tissue": pct(on_liver), "necrotic_pct": pct_liver(called_nec), "prenecrotic_pct": pct_liver(final),
           "necrotic_pct_all": pct(called_nec), "prenecrotic_pct_all": pct(final),
           "pre_off_liver_pct": round(100 * int((final & ~on_liver).sum()) / max(int(final.sum()), 1), 1),
           "head_outside_necrosis_pct": pct(head),
           "head_on_necrosis_pct": pct(measured & (pre == 1) & called_nec), "glass_cut_pct": pct(head & ~no_glass),
           "shape_cut_pct": pct(no_glass & ~final), "measured_differ_px": int((measured != (pre != NOT_MEASURED)).sum()),
           "head_cutoff": round(pre_meta["cutoff"], 3)}
    print("  ".join(f"{k} {v}" for k, v in row.items()), flush=True)
    return row


def main() -> None:
    """Every lobe in parallel, then the table and the record."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pre", type=Path, required=True)
    parser.add_argument("--necrosis", type=Path, required=True)
    parser.add_argument("--slides", type=Path, required=True)
    parser.add_argument("--liver", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    paths = sorted(args.pre.glob("*_necrosis.npz"))
    with ProcessPoolExecutor(max(1, min(args.workers, len(paths))), mp_context=get_context("spawn")) as pool:
        rows = list(pool.map(one_lobe, [(p, args.necrosis, args.slides, args.liver, args.out) for p in paths]))
    with (args.out / "readout.tsv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    (args.out / "readout.json").write_text(json.dumps(
        {"written": datetime.now(UTC).isoformat(timespec="seconds"), "rule": __doc__.split("\n\n")[1],
         "inputs": {"pre": str(args.pre), "necrosis": str(args.necrosis), "slides": str(args.slides),
                    "liver": str(args.liver) if args.liver else None},
         "lobes": rows}, indent=1) + "\n")
    print(f"=== {len(rows)} lobes; measured tissue differs on {sum(r['measured_differ_px'] > 0 for r in rows)} ===")


if __name__ == "__main__":
    main()
