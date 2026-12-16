"""Rat readouts of one block on its H&E grid, summed in bands around the necrosis map's edge: red cells, HMGB1, CYP1A2.

    cd ~/Projects/slideviz && uv run --no-sync python scripts/rat_readouts/rat_readout.py --slides <reg>/slides \
        --necrosis <rat necrosis run> --liver <rat_liver_check>/liver --he <H&E stem> --out <out> \
        [--cyp1a2 <dab_readout.py output>] --workers 12

- Red cells: rat_rules.red_cells on the H&E matched onto the mouse colours (the necrosis map's statistics).
- HMGB1: every HMGB1 slide registered to the H&E; rat_rules.nuclei_layers in the HMGB1's own frame, counted per pixel of
  its level nearest GRID_UM and carried onto the H&E grid by the stored registration (rigid plus non-rigid).
- CYP1A2: the stored positions of scripts/dab_readout.py (relative DAB readout, positive at half the local range).
Region: the necrosis map's measured tissue (liver-only crops: the gut is already out; otherwise inside the
rat liver mask); for a stain also its own tissue.
Writes <he>_grid.npz (layers on the H&E grid), <he>_bands.tsv (sums per distance band to the map's edge),
<he>_cells.tsv (100 um cells against the slide's far tissue) and <he>_summary.json.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from multiprocessing import get_context
from pathlib import Path

import common
import dask
import numpy as np
import rat_rules
from common import FAR_UM, MARGIN_PX, TILE_GRID_PX, read_padded, to_grid, to_reference

from slideviz.analysis.dab import POSITION_SCALE, glass_colour
from slideviz.analysis.stain import LabStats, normalise
from slideviz.analysis.tissue import (
    mask_from_level,
    on_level,
    pick_level,
    pyramid_factor,
)
from slideviz.analysis.warp import load_field
from slideviz.data.registration import read_sidecar, sha256
from slideviz.data.schema import Registration
from slideviz.io.reader import open_slide

CELL_UM = 100.0  # cells of the cell table, about 25 hepatocyte nuclei in clean rat liver
CELL_COVER = 0.5  # share of a cell that must be region
OUTSIDE_UM = 150.0  # a cell centred this far outside the map lies wholly outside it
INSIDE_SHARE = 0.5  # a cell whose measured tissue is at least this share necrotic counts as inside (rat calls are thin)
LOSS = 0.5  # a cell with positive nuclei below this share of the far level has lost HMGB1
KEPT = 0.8  # a cell inside the map with positive nuclei at this share of the far level or more has kept it
COVER_MIN = 0.5  # a grid pixel counts for a stain when its own tissue covers this share of it
WORK = {}  # per worker: the slide paths, levels and settings, set before the pool forks
OPEN = {}  # per worker process: the fine levels it opened itself


def level_of(kind: str):
    """The fine level of a kind's slide, opened once per worker process (a forked .ndpi file handle is shared)."""
    key = (os.getpid(), kind)
    if key not in OPEN:
        OPEN[key] = open_slide(WORK[kind]["path"])[1][WORK[kind]["index"]]
    return OPEN[key]


def tile_job(job: tuple) -> tuple:
    """One tile of one slide: the rule's layers summed per grid pixel."""
    kind, r, c = job
    w = WORK[kind]
    f, size = w["factor"], TILE_GRID_PX * w["factor"]
    rgb = read_padded(level_of(kind), r * f - f // 2, c * f - f // 2, size)
    if kind == "he":
        matched = normalise(rgb, w["source"], w["target"])
        cells = rat_rules.red_cells(matched, w["glass"], w["um"])
        tissue = rat_rules.stain_od(matched, w["glass"]).sum(axis=-1) > rat_rules.TISSUE_OD
        layers = {"rbc": cells, "pool": rat_rules.pools(cells, w["um"]), "he_tissue": tissue}
    else:
        layers = rat_rules.nuclei_layers(rgb, w["glass"], w["um"])
    inner = slice(MARGIN_PX, MARGIN_PX + size)
    return kind, r, c, {name: to_grid(layer[inner, inner], f) for name, layer in layers.items()}


def run_tiles(kinds: list[str], outlines: dict[str, np.ndarray], workers: int) -> dict[str, dict[str, np.ndarray]]:
    """The rule layers of each kind's slide on its own grid level, tiles spread over the workers."""
    jobs = [(k, r, c) for k in kinds for r, c in common.tiles(outlines[k])]
    out = {k: {} for k in kinds}
    with ProcessPoolExecutor(workers, mp_context=get_context("fork")) as pool:
        for kind, r, c, layers in pool.map(tile_job, jobs, chunksize=2):
            shape = outlines[kind].shape
            for name, layer in layers.items():
                grid = out[kind].setdefault(name, np.zeros(shape, np.float32))
                h, w = min(layer.shape[0], shape[0] - r), min(layer.shape[1], shape[1] - c)
                grid[r:r + h, c:c + w] = layer[:h, :w]
    return out


def outline_on(levels: list, index: int) -> tuple[np.ndarray, np.ndarray]:
    """Tissue outline of a slide on level `index` (from its overview level) and the glass colour."""
    small_index = pick_level(levels)
    small = np.asarray(levels[small_index])[..., :3]
    mask = mask_from_level(small)
    shape = levels[index].shape[:2]
    factor = pyramid_factor(shape[1], small.shape[1])
    return on_level(mask, factor, 0, 0, shape), glass_colour(small, mask)


def stain_stats(maps: Path, he: str) -> tuple[LabStats, LabStats, str]:
    """Source and target colour statistics of the necrosis map's matching of one H&E, and the map's name."""
    path = maps / f"{he}_patch_slide.npz"
    with np.load(path) as stored:
        stain = json.loads(str(stored["meta"]))["stain"]
    return (LabStats(tuple(stain["source"]["mean"]), tuple(stain["source"]["sd"])),
            LabStats(tuple(stain["target"]["mean"]), tuple(stain["target"]["sd"])), path.name)


def cyp1a2_on_grid(path: Path, he_shapes: list, grid: int) -> tuple[np.ndarray, np.ndarray]:
    """Positive and tissue pixel counts of a stored CYP1A2 readout per H&E grid pixel."""
    with np.load(path) as stored:
        position = stored["position"]
    index = he_shapes.index(position.shape)
    f = pyramid_factor(he_shapes[index][1], he_shapes[grid][1])
    tissue = position != 255
    positive = tissue & (position >= POSITION_SCALE // 2)
    pad = f // 2
    shape = he_shapes[grid]

    def binned(mask: np.ndarray) -> np.ndarray:
        """Fine counts per grid pixel, grid pixel q centred on fine pixel f * q."""
        padded = np.zeros((shape[0] * f, shape[1] * f), bool)
        h, w = min(mask.shape[0] + pad, padded.shape[0]), min(mask.shape[1] + pad, padded.shape[1])
        padded[pad:h, pad:w] = mask[:h - pad, :w - pad]
        return to_grid(padded, f)

    return binned(positive), binned(tissue)


def cell_rows(slide: str, layers: dict[str, np.ndarray], region: np.ndarray, distance: np.ndarray,
              necrotic: np.ndarray, um: float, far: float) -> tuple[list[dict], dict]:
    """100 um cells of one HMGB1 slide with their positive density against the far level, and the two shares."""
    k = max(1, round(CELL_UM / um))
    h, w = (region.shape[0] // k) * k, (region.shape[1] // k) * k

    def summed(a: np.ndarray) -> np.ndarray:
        """Sums over k x k cells, NaN as 0."""
        return np.nan_to_num(a[:h, :w]).reshape(h // k, k, w // k, k).sum(axis=(1, 3))

    cover = summed(region.astype(np.float32)) / k**2
    pos = summed(np.where(region, layers["positive"], 0))
    tissue_mm2 = summed(np.where(region, layers["outline"], 0)) * (um / 1000) ** 2
    dist = distance[k // 2:h:k, k // 2:w:k]
    density = pos / np.maximum(tissue_mm2, 1e-9)
    rel = density / far if far > 0 else np.full(density.shape, np.nan)
    ok = cover >= CELL_COVER
    share = summed((region & necrotic).astype(np.float32)) / np.maximum(summed(region.astype(np.float32)), 1)
    outside, inside = ok & (dist >= OUTSIDE_UM), ok & (share >= INSIDE_SHARE)
    rows = [{"slide": slide, "cell_row": int(i), "cell_col": int(j), "distance_um": round(float(dist[i, j]), 1),
             "necrotic_share": round(float(share[i, j]), 3),
             "positive_per_mm2": round(float(density[i, j]), 1), "relative": round(float(rel[i, j]), 3)}
            for i, j in zip(*np.nonzero(ok), strict=True)]
    shares = {
        "cells_outside": int(outside.sum()), "cells_inside": int(inside.sum()),
        "loss_outside_pct": round(100 * float((rel[outside] < LOSS).mean()), 1) if outside.any() else None,
        "kept_inside_pct": round(100 * float((rel[inside] >= KEPT).mean()), 1) if inside.any() else None,
    }
    return rows, shares


def main() -> None:
    """Measure one block and write its layers, bands, cells and summary."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--slides", type=Path, required=True)
    parser.add_argument("--necrosis", type=Path, required=True, help="run folder with calls/ and maps/")
    parser.add_argument("--liver", type=Path, default=None, help="liver masks; none on liver-only crops")
    parser.add_argument("--he", required=True)
    parser.add_argument("--cyp1a2", type=Path, help="dab_readout.py output folder with <stem>_readout.npz")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    dask.config.set(scheduler="synchronous")
    started = datetime.now(UTC).isoformat(timespec="seconds")

    he_side = read_sidecar(args.slides, args.he)
    he_info, he = open_slide(args.slides / he_side["file"])
    shapes = [level.shape[:2] for level in he]
    fine, grid, factor, um_f, um_g = common.levels_of(shapes, he_info.pixel_size_um)
    calls = args.necrosis / "calls" / f"{args.he}_necrosis.npz"
    necrotic, measured = common.necrosis_on_grid(calls, shapes, grid)
    liver_path = args.liver / f"{args.he}_liver.npz" if args.liver else None
    liver = common.liver_on_grid(liver_path, shapes, grid)
    region = measured & (liver if liver is not None else True)
    distance = common.signed_distance(necrotic, um_g)

    stains = {}
    for path in sorted(args.slides.glob("*.json")):
        side = json.loads(path.read_text())
        reg = side.get("registration") if isinstance(side, dict) else None
        if reg and reg.get("reference") == args.he and side.get("stain") in ("hmgb1", "cyp1a2"):
            stains[path.name.removesuffix(".json").removesuffix(".ome")] = side
    print(f"{args.he}: grid level {grid} ({um_g:.3f} um/px), fine level {fine} ({um_f:.3f} um/px), "
          f"stains {', '.join(stains) or 'none'}", flush=True)

    source, target, map_name = stain_stats(args.necrosis / "maps", args.he)
    he_outline, he_glass = outline_on(he, grid)
    matched_glass = normalise(he_glass.reshape(1, 1, 3).round().astype(np.uint8), source, target).reshape(3)
    WORK["he"] = {"path": args.slides / he_side["file"], "index": fine, "factor": factor, "um": um_f,
                  "glass": matched_glass, "source": source, "target": target}
    outlines = {"he": he_outline & region}
    moving = {}
    for stem, side in stains.items():
        if side["stain"] != "hmgb1":
            continue
        reg = Registration.model_validate(side["registration"])
        field = load_field(args.slides, reg)
        if field is None:
            raise SystemExit(f"{stem}: no valid non-rigid field")
        info, levels = open_slide(args.slides / side["file"])
        s_shapes = [level.shape[:2] for level in levels]
        s_fine, s_grid, s_factor, s_um_f, _ = common.levels_of(s_shapes, info.pixel_size_um)
        outline, glass = outline_on(levels, s_grid)
        WORK[stem] = {"path": args.slides / side["file"], "index": s_fine, "factor": s_factor, "um": s_um_f,
                      "glass": glass}
        outlines[stem] = outline
        moving[stem] = (reg, field, s_shapes[0], s_um_f)

    layers = run_tiles(list(outlines), outlines, args.workers)
    print(f"{args.he}: tiles done {datetime.now(UTC).isoformat(timespec='seconds')}", flush=True)
    he_layers = layers.pop("he")
    on_he = {name: layer for name, layer in he_layers.items()}
    per_slide = {}
    for stem, stain_layers in layers.items():
        reg, field, moving0, s_um_f = moving[stem]
        # the HMGB1 outline (Otsu on its overview) comes along: its share of each H&E grid pixel is the area unit
        warped = to_reference({**stain_layers, "outline": outlines[stem].astype(np.float32)}, moving0, reg.matrix,
                              field, shapes, grid, he_info.pixel_size_um, region)
        cover = warped["outline"]
        per_slide[stem] = {"layers": warped, "region": region & np.isfinite(cover) & (cover >= COVER_MIN),
                           "um_fine": s_um_f}
    for stem, side in stains.items():
        if side["stain"] == "cyp1a2" and args.cyp1a2 and (args.cyp1a2 / f"{stem}_readout.npz").exists():
            positive, tissue = cyp1a2_on_grid(args.cyp1a2 / f"{stem}_readout.npz", shapes, grid)
            per_slide[stem] = {"layers": {"cyp_positive": positive, "cyp_tissue": tissue},
                               "region": region & (tissue >= COVER_MIN * tissue.max()), "um_fine": None}

    band_rows, cell_table, summary = [], [], {}
    he_rows = common.band_sums(distance, region, on_he)
    for row in he_rows:
        band_rows.append({"slide": args.he, "stain": "he", **row})
    far = region & (distance >= FAR_UM)
    summary[args.he] = {
        "stain": "he", "region_mm2": round(float(region.sum()) * (um_g / 1000) ** 2, 2),
        "necrotic_pct": round(100 * float((necrotic & region).sum() / max(region.sum(), 1)), 2),
        "rbc_pct": round(100 * float(on_he["rbc"][region].sum() / max(on_he["he_tissue"][region].sum(), 1)), 2),
        "rbc_pool_pct": round(100 * float(on_he["pool"][region].sum() / max(on_he["he_tissue"][region].sum(), 1)), 2),
        "rbc_far_pct": round(100 * float(on_he["rbc"][far].sum() / max(on_he["he_tissue"][far].sum(), 1)), 2),
        "rbc_in_map_pct": round(100 * float(on_he["rbc"][region & necrotic].sum()
                                            / max(on_he["he_tissue"][region & necrotic].sum(), 1)), 2),
    }
    for stem, item in per_slide.items():
        lay, where = item["layers"], item["region"]
        for row in common.band_sums(distance, where, lay):
            band_rows.append({"slide": stem, "stain": stains[stem]["stain"], **row})
        far_s = where & (distance >= FAR_UM)
        if stains[stem]["stain"] == "hmgb1":
            mm2 = (um_g / 1000) ** 2
            far_density = float(np.nansum(lay["positive"][far_s]) / max(np.nansum(lay["outline"][far_s]) * mm2, 1e-9))
            rows, shares = cell_rows(stem, lay, where, distance, necrotic, um_g, far_density)
            cell_table += rows
            n_pos, n_neg = float(np.nansum(lay["positive"][where])), float(np.nansum(lay["negative"][where]))
            summary[stem] = {
                "stain": "hmgb1", "region_mm2": round(float(where.sum()) * (um_g / 1000) ** 2, 2),
                "positive_nuclei": round(n_pos), "negative_nuclei": round(n_neg),
                "negative_share_pct": round(100 * n_neg / max(n_pos + n_neg, 1), 1),
                "far_positive_per_mm2": round(far_density, 1),
                "far_cytoplasm_dab": round(float(np.nansum(lay["cytoplasm_dab"][far_s])
                                                 / max(np.nansum(lay["cytoplasm"][far_s]), 1)), 4),
                **shares,
            }
        else:
            summary[stem] = {
                "stain": "cyp1a2", "region_mm2": round(float(where.sum()) * (um_g / 1000) ** 2, 2),
                "positive_pct": round(100 * float(lay["cyp_positive"][where].sum()
                                                  / max(lay["cyp_tissue"][where].sum(), 1)), 1),
                "positive_surviving_pct": round(100 * float(lay["cyp_positive"][where & ~necrotic].sum()
                                                            / max(lay["cyp_tissue"][where & ~necrotic].sum(), 1)), 1),
            }

    stem_out = args.out / args.he
    np.savez_compressed(f"{stem_out}_grid.npz", necrotic=necrotic, region=region, distance=distance,
                        um_per_px=um_g, **{f"he__{k}": v.astype(np.uint16) for k, v in on_he.items()},
                        **{f"{s}__{k}": v.astype(np.float32) for s, it in per_slide.items()
                           for k, v in it["layers"].items()},
                        **{f"{s}__region": it["region"] for s, it in per_slide.items()})
    with open(f"{stem_out}_bands.tsv", "w", newline="") as handle:
        names = sorted({k for row in band_rows for k in row}, key=lambda k: (k not in ("slide", "stain"), k))
        writer = csv.DictWriter(handle, names, delimiter="\t", restval="")
        writer.writeheader()
        writer.writerows(band_rows)
    with open(f"{stem_out}_cells.tsv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, ["slide", "cell_row", "cell_col", "distance_um", "necrotic_share",
                                         "positive_per_mm2", "relative"], delimiter="\t")
        writer.writeheader()
        writer.writerows(cell_table)
    record = {
        "he": args.he, "started": started, "written": datetime.now(UTC).isoformat(timespec="seconds"),
        "slides": str(args.slides), "necrosis_calls": str(calls), "necrosis_calls_sha256": sha256(calls),
        "necrosis_map_stain_stats": map_name, "liver_mask": str(liver_path) if liver is not None else None,
        "grid_um_per_px": round(um_g, 4), "fine_um_per_px": round(um_f, 4),
        "sidecars_sha256": {s: sha256(args.slides / f"{s}.json") for s in [args.he, *stains]},
        "rules": {k: getattr(rat_rules, k) for k in dir(rat_rules) if k.isupper()},
        "bands_um": [b for b in common.BANDS_UM if np.isfinite(b)], "far_um": FAR_UM,
        "cells": {"cell_um": CELL_UM, "outside_um": OUTSIDE_UM, "inside_share": INSIDE_SHARE, "loss": LOSS,
                  "kept": KEPT},
        "slides_measured": summary,
    }
    Path(f"{stem_out}_summary.json").write_text(json.dumps(record, indent=1))
    for stem, row in summary.items():
        print(f"{stem}: {row}", flush=True)


if __name__ == "__main__":
    main()
