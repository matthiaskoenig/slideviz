"""DAB readout of the species set on its H&E grid: stained share per slide, GS zones, lobules and stain profiles.

    cd ~/Projects/slideviz && export PYTHONPATH=scripts
    uv run --no-sync python scripts/species_readout.py measure --slides <registration run>/slides --out <run>
    uv run --no-sync python scripts/species_readout.py profiles --out <run>
    uv run --no-sync python scripts/species_readout.py tables --out <run> [--keep <tsv>] [--min-grade Fair]
    uv run --no-sync python scripts/species_readout.py figure --out <run> --png <file>
    uv run --no-sync python scripts/species_readout.py ink --slides <dir> --stems <stem> ... --out <dir>
"""

from __future__ import annotations

import argparse
import csv
import json
import time
import traceback
from datetime import UTC, datetime
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from dab_readout import chosen_slides
from scipy import ndimage

from slideviz.analysis import dab, tissue
from slideviz.analysis.outline import GRADES, grade
from slideviz.analysis.tiling import pick_level_um
from slideviz.analysis.tissue import mask_from_level, pick_level
from slideviz.analysis.warp import load_field, nonrigid_levels
from slideviz.data.provenance import code_version
from slideviz.data.registration import read_sidecar, sha256
from slideviz.data.schema import Registration
from slideviz.io.crop import read_crop
from slideviz.io.reader import open_slide

STAINS = ("gs", "cyp1a2", "cyp2d6", "cyp3a4", "cyp2e1")
INK_DARK = 60  # brightest RGB channel under this: black ink (steatosis_slides.py DARK)
INK_RATIO = 0.6  # darkest channel at least this share of the brightest: grey to black
INK_BROWN = 10  # red minus blue of ink at most this many levels
INK_MIN_UM2 = 500.0  # smallest ink blob
INK_EDGE_UM = 1000.0  # ink counts within this distance of the section outline
INK_GROW_UM = 5.0  # ink grown by this much, square
MARGIN_UM = 150.0  # --liver: liver and other pieces of the H&E probe grown by this much on the DAB slide
FLAT_MAX = 0.5  # share of windows without zonation above which a slide is flagged
# share rule per stain: "window" the relative readout, "slide" Otsu over the measured liver
RULE = {"gs": "slide", "cyp1a2": "window", "cyp2d6": "window", "cyp3a4": "window", "cyp2e1": "window"}
GS_MIN_UM2 = 400.0  # smallest GS-positive piece counted as a central zone, about two hepatocytes
PROFILE_UM = 7.2  # profile grid pixel size
DIST_STEP_UM, DIST_MAX_UM = 25.0, 600.0  # d_c bins after the zone bin
P_BINS = 10  # bins of p from 0 to 1
THUMB_PX = 900  # longest side of the stored thumbnail
ZOOM_UM = 500.0  # side of the ink check window
MIN_BIN_MM2 = 0.25  # smallest measured liver of a drawn profile bin, about one lobule
DAB_SETTINGS = ("WORK_UM", "GLASS_OD", "SMOOTH_UM", "WINDOW_UM", "STEP_UM", "CELL_UM", "LOW_Q", "HIGH_Q",
                "MIDPOINT", "CONTRAST_MIN", "WINDOW_TISSUE_MIN")
TISSUE_SETTINGS = ("LUMEN_OPEN_UM", "LUMEN_MIN_UM2", "RIM_UM")
SETTINGS = ("INK_DARK", "INK_RATIO", "INK_BROWN", "INK_MIN_UM2", "INK_EDGE_UM", "INK_GROW_UM", "MARGIN_UM", "FLAT_MAX",
            "RULE", "GS_MIN_UM2", "PROFILE_UM", "DIST_STEP_UM", "DIST_MAX_UM", "P_BINS", "MIN_BIN_MM2")
RANK = {name: i for i, name in enumerate(GRADES)}  # Excellent 0 to Bad 3
# Okabe-Ito colour, line style and marker per stain
COLOURS = {"gs": "#0072B2", "cyp1a2": "#D55E00", "cyp2d6": "#009E73", "cyp3a4": "#CC79A7", "cyp2e1": "#E69F00"}
STYLES = {"gs": "-", "cyp1a2": "--", "cyp2d6": "-.", "cyp3a4": ":", "cyp2e1": (0, (8, 2, 2, 2, 2, 2))}
MARKERS = {"gs": "o", "cyp1a2": "s", "cyp2d6": "^", "cyp3a4": "D", "cyp2e1": "v"}
NAMES = {"gs": "GS", "cyp1a2": "CYP1A2", "cyp2d6": "CYP2D6", "cyp3a4": "CYP3A4", "cyp2e1": "CYP2E1"}
LIVER_GREY, ZONE_RGB, CYP_RGB = (222, 222, 222), (0, 114, 178), (230, 159, 0)  # Okabe-Ito blue and orange
INK_RGB = (86, 180, 233)  # Okabe-Ito sky blue


def now() -> str:
    """The current UTC time, to the second."""
    return datetime.now(UTC).isoformat(timespec="seconds")


def provenance() -> dict:
    """The repo commit the slideviz package came from and this script's checksum."""
    return {"code": code_version(Path(dab.__file__)), "script": Path(__file__).name,
            "script_sha256": sha256(Path(__file__))}


def pct(part: float, whole: float) -> float | None:
    """Percentage to two places, None for an empty whole."""
    return round(100 * float(part) / float(whole), 2) if whole else None


def on_grid(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """A mask of the same slide's level-0 extent at another pyramid level, nearest pixel."""
    rows = np.minimum(((np.arange(shape[0]) + 0.5) * mask.shape[0] / shape[0]).astype(int), mask.shape[0] - 1)
    cols = np.minimum(((np.arange(shape[1]) + 0.5) * mask.shape[1] / shape[1]).astype(int), mask.shape[1] - 1)
    return mask[np.ix_(rows, cols)]


def liver_mask(liver_dir: Path | None, he_stem: str, level0_shape: tuple[int, int]) -> tuple[np.ndarray | None, int]:
    """Kept area on the H&E probe grid (liver minus other pieces, each grown by MARGIN_UM) and the other count."""
    if liver_dir is None:
        return None, 0
    path = liver_dir / f"{he_stem}_liver.npz"
    if not path.exists():
        return None, 0
    with np.load(path) as stored:
        if tuple(int(v) for v in stored["level0_shape"]) != tuple(level0_shape):
            raise RuntimeError(f"{path.name}: level-0 shape {stored['level0_shape']} is not {level0_shape}")
        liver = stored["liver"].astype(bool)
        other = (stored["labels"] > 0) & ~liver
        level_um = float(stored["level_um"])
        others = len(stored["pieces"]) - len(stored["liver_pieces"])
    kept = ndimage.distance_transform_edt(~liver) * level_um <= MARGIN_UM
    if other.any():
        kept &= ndimage.distance_transform_edt(~other) * level_um > MARGIN_UM
    return kept, int(others)


def ink_mask(rgb: np.ndarray, outline: np.ndarray, coarse_um: float, um: float) -> tuple[np.ndarray, np.ndarray]:
    """Ink on one RGB level (grey to black blobs near the outline, grown) and the plain dark pixels."""
    from skimage.morphology import remove_small_objects

    near_edge = on_grid(ndimage.distance_transform_edt(outline) * coarse_um <= INK_EDGE_UM, rgb.shape[:2])
    top = rgb.max(axis=-1)
    dark = top < INK_DARK
    grey = rgb.min(axis=-1).astype(np.float32) >= INK_RATIO * top
    neutral = rgb[..., 0].astype(np.int16) - rgb[..., 2].astype(np.int16) <= INK_BROWN
    blobs = remove_small_objects(dark & grey & neutral & near_edge, max_size=max(1, round(INK_MIN_UM2 / um**2)))
    grow = 2 * round(INK_GROW_UM / um) + 1
    return ndimage.maximum_filter(blobs.astype(np.uint8), size=grow).astype(bool), dark


def otsu(values: np.ndarray) -> float:
    """Otsu's cutoff on a sample of at most two million values."""
    from skimage.filters import threshold_otsu

    step = max(1, values.size // 2_000_000)
    return float(threshold_otsu(values[::step]))


def measure(job: tuple) -> dict:
    """One DAB slide on its H&E grid: readout, liver and ink masks, numbers; its maps into <out>/maps."""
    stem, slides, liver_dir, out, threads = job
    import dask

    dask.config.set(scheduler="threads", num_workers=threads)
    start = time.time()
    side = read_sidecar(slides, stem)
    registration = Registration.model_validate(side["registration"])
    field = load_field(slides, registration)
    if field is None:
        raise RuntimeError(f"{stem}: no valid non-rigid field")
    he_info, he = open_slide(slides / read_sidecar(slides, registration.reference)["file"])
    _, moving = open_slide(slides / side["file"])
    he_shapes = [level.shape[:2] for level in he]
    warped = nonrigid_levels(moving, he_shapes, registration, field, he_info.pixel_size_um)
    index = pick_level_um([level.shape for level in he], he_info.pixel_size_um, dab.WORK_UM)
    um = he_info.pixel_size_um * he[0].shape[1] / he[index].shape[1]
    coarse = np.asarray(warped[pick_level(warped)])[..., :3]
    outline = mask_from_level(coarse)
    coarse_um = he_info.pixel_size_um * he[0].shape[1] / outline.shape[1]
    # the outline keeps the liver of a liver-only crop
    crop = read_crop(slides / side["file"]) if side["file"].endswith(".crop") else None
    crop_kept = tissue.crop_liver(coarse, crop, coarse_um)
    if crop_kept is not None:
        outline |= crop_kept
    glass = dab.glass_colour(coarse, outline)
    rgb = np.asarray(warped[index])[..., :3]
    inside = on_grid(outline, rgb.shape[:2])
    ink, dark = ink_mask(rgb, outline, coarse_um, um)
    dark_pct = pct((dark & inside).sum(), inside.sum())
    del dark
    found, others = liver_mask(liver_dir, registration.reference, he_shapes[0])
    liver = on_grid(found, inside.shape) if found is not None else np.ones(inside.shape, bool)
    kept = inside & liver & ~ink

    positive, smoothed, levels = dab.relative_readout(rgb, glass, kept, um)
    measured = positive != 2
    hit = positive == 1
    position = dab.relative_position(smoothed, measured, levels)
    white = dab.glass_like(dab.stain_od(rgb, glass)) & measured
    thumb_step = max(1, int(np.ceil(max(rgb.shape[:2]) / THUMB_PX)))
    thumb = rgb[::thumb_step, ::thumb_step].copy()
    del rgb
    cutoff = otsu(smoothed[measured]) if measured.any() else float("nan")
    slide_hit = (smoothed > cutoff) & measured
    del smoothed
    rule = RULE[side["stain"]]
    chosen = slide_hit if rule == "slide" else hit

    area = (um / 1000) ** 2
    dice = registration.outline_dice
    row = {
        "slide": stem, "block": side.get("serial_block"), "species": side.get("species"),
        "animal_id": side.get("animal_id"), "case_id": side.get("case_id"), "condition": side.get("condition"),
        "diet_weeks": side.get("diet_weeks"), "stain": side.get("stain"), "reference": registration.reference,
        "outline_dice": round(dice, 4) if dice is not None else None,
        "grade": grade(dice) if dice is not None else None,
        "liver_checked": found is not None or crop_kept is not None,
        "other_pieces_he": others,
        "tissue_mm2": round(float(inside.sum()) * area, 2),
        "non_liver_pct": pct((inside & ~liver).sum(), inside.sum()),
        "ink_pct": pct((ink & inside).sum(), inside.sum()),
        "dark_pct": dark_pct,
        "measured_mm2": round(float(measured.sum()) * area, 2),
        "measured_pct": pct(measured.sum(), inside.sum()),
        "white_pct": pct(white.sum(), measured.sum()),
        "rule": rule,
        "share_pct": pct((chosen & ~white).sum(), (measured & ~white).sum()),
        "share_pct_all": pct(chosen.sum(), measured.sum()),
        "window_pct": pct(hit.sum(), measured.sum()),
        "slide_rule_pct": pct(slide_hit.sum(), measured.sum()),
        "slide_cutoff_od": round(cutoff, 4),
        "flat_windows": levels.flat_fraction,
        "flagged": "flat" if rule == "window" and levels.flat_fraction > FLAT_MAX else "",
        "um_per_px": round(um, 4),
    }
    if rule == "slide":
        position = np.where(measured, np.where(slide_hit, dab.POSITION_SCALE, 0), dab.NO_TISSUE)
    stored = position.astype(np.uint8)
    what = (f"slide-wide rule: 0 negative, {dab.POSITION_SCALE} positive" if rule == "slide" else
            f"position between the window's low (0) and high ({dab.POSITION_SCALE}) DAB")
    meta = {"slide": stem, "reference": registration.reference, "written": now(), "rule": rule,
            "map": f"{what} on measured liver, {dab.NO_TISSUE} elsewhere (outside tissue or liver, ink)"}
    np.savez_compressed(out / "maps" / f"{stem}_readout.npz", position=stored, um_per_px=um,
                        reference=registration.reference, meta=json.dumps(meta), shape=np.array(measured.shape),
                        positive=np.packbits(chosen), window_positive=np.packbits(hit),
                        measured=np.packbits(measured), thumb=thumb, thumb_step=thumb_step)
    row["seconds"] = round(time.time() - start)
    print(f"{stem}: {row['grade']}, liver {row['measured_mm2']} mm2, share {row['share_pct']} % {rule} rule "
          f"(all liver {row['share_pct_all']} %, window {row['window_pct']} %, slide rule {row['slide_rule_pct']} %), "
          f"ink {row['ink_pct']} % "
          f"(dark {row['dark_pct']} %), non-liver {row['non_liver_pct']} %, white {row['white_pct']} %, "
          f"flat {row['flat_windows']}, {row['seconds']} s", flush=True)
    return row


def measure_or_error(job: tuple) -> dict:
    """measure() on one slide; slide and error text in place of the row when it raises."""
    try:
        return measure(job)
    except Exception as error:  # noqa: BLE001, the failure is recorded in measure.json
        print(f"{job[0]}: FAILED {error!r}\n{traceback.format_exc()}", flush=True)
        return {"slide": job[0], "error": repr(error)}


def measure_step(args: argparse.Namespace) -> None:
    """Measure every registered DAB slide of the chosen blocks in parallel; rows into measure.json."""
    (args.out / "maps").mkdir(parents=True, exist_ok=True)
    chosen = chosen_slides(args.slides, list(STAINS), args.blocks)
    stems = [stem for stem, side in chosen.items() if side.get("registration")]
    unregistered = sorted(set(chosen) - set(stems))
    jobs = [(stem, args.slides, args.liver, args.out, args.threads) for stem in stems]
    with Pool(min(args.workers, len(jobs))) as pool:
        results = pool.map(measure_or_error, jobs, chunksize=1)
    rows = [r for r in results if "error" not in r]
    failed = {r["slide"]: r["error"] for r in results if "error" in r}
    settings = ({name: getattr(dab, name) for name in DAB_SETTINGS}
                | {name: getattr(tissue, name) for name in TISSUE_SETTINGS}
                | {name: globals()[name] for name in SETTINGS})
    (args.out / "measure.json").write_text(json.dumps({
        "written": now(), **provenance(), "slides": str(args.slides),
        "liver": str(args.liver) if args.liver else "liver-only crops (tissue.crop_liver)", "settings": settings,
        "unregistered": unregistered, "failed": failed,
        "rows": rows}, indent=1))
    print(f"{len(rows)} slides measured, {len(failed)} failed: {', '.join(failed) or 'none'}; "
          f"{len(unregistered)} not registered: {', '.join(unregistered) or 'none'}")


def unpack(stored: np.lib.npyio.NpzFile, key: str) -> np.ndarray:
    """Packed bits of a stored map to a boolean grid."""
    shape = tuple(int(v) for v in stored["shape"])
    return np.unpackbits(stored[key], count=shape[0] * shape[1]).reshape(shape).astype(bool)


def pooled(values: np.ndarray, down: int) -> np.ndarray:
    """Sums over down x down squares; the last partial row and column dropped."""
    h, w = (values.shape[0] // down) * down, (values.shape[1] // down) * down
    return values[:h, :w].reshape(h // down, down, w // down, down).sum(axis=(1, 3), dtype=np.float64)


def binned(index: np.ndarray, valid: np.ndarray, weights: np.ndarray, count: int) -> np.ndarray:
    """Sum of weights per bin index over valid pixels."""
    return np.bincount(index[valid], weights=weights[valid], minlength=count)[:count]


def block_profiles(job: tuple) -> dict:
    """One block: GS zones, lobules, d_c and p on the profile grid, and every stain's profiles along both."""
    from skimage.measure import label
    from skimage.morphology import remove_small_objects
    from skimage.segmentation import watershed

    block, rows, out = job
    by_stain = {row["stain"]: row for row in rows}
    gs = by_stain.get("gs")
    if gs is None:
        return {"block": block, "profiles": [], "why": "no registered GS slide"}
    with np.load(out / "maps" / f"{gs['slide']}_readout.npz") as stored:
        um = float(stored["um_per_px"])
        down = max(1, round(PROFILE_UM / um))
        gs_hit = unpack(stored, "positive")
        gs_measured = unpack(stored, "measured")
        reference = str(stored["reference"])
    um_p = um * down
    cells = float(down * down)
    covered = pooled(gs_measured, down) > cells / 2
    zone = (pooled(gs_hit, down) > pooled(gs_measured, down) / 2) & covered
    zone = remove_small_objects(zone, max_size=max(1, round(GS_MIN_UM2 / um_p**2)))
    solid = ndimage.binary_fill_holes(ndimage.binary_closing(covered | zone, iterations=3))
    if not zone.any():
        return {"block": block, "profiles": [], "why": "no GS zone found"}
    d_c = ndimage.distance_transform_edt(~zone) * um_p
    edge = ndimage.distance_transform_edt(solid) * um_p
    markers = label(zone)
    basins = watershed(d_c, markers, mask=solid)
    borders = np.zeros(zone.shape, bool)
    borders[:-1] |= (basins[:-1] != basins[1:]) & (basins[:-1] > 0) & (basins[1:] > 0)
    borders[:, :-1] |= (basins[:, :-1] != basins[:, 1:]) & (basins[:, :-1] > 0) & (basins[:, 1:] > 0)
    d_b = ndimage.distance_transform_edt(~borders) * um_p if borders.any() else np.full(zone.shape, np.inf)
    with np.errstate(invalid="ignore", divide="ignore"):
        p = np.where(zone, 1.0, d_b / (d_b + d_c))
    valid_d = solid & (edge >= d_c) & (d_c <= DIST_MAX_UM)
    valid_p = solid & (edge >= d_c) & (edge >= d_b) & np.isfinite(p)
    dist_edges = np.concatenate([[0.0, 1e-6], np.arange(DIST_STEP_UM, DIST_MAX_UM + DIST_STEP_UM / 2, DIST_STEP_UM)])
    d_index = np.clip(np.digitize(d_c, dist_edges) - 1, 0, len(dist_edges) - 2)
    p_edges = np.linspace(0, 1, P_BINS + 1)
    p_index = np.clip(np.digitize(np.nan_to_num(p), p_edges) - 1, 0, P_BINS - 1)

    inner = basins * (edge > 2 * DIST_MAX_UM)  # lobules away from the section edge, for their areas
    areas = np.bincount(basins.ravel())[1:] * um_p**2 / 1e6
    kept = np.unique(inner[inner > 0]) - 1
    lobule_areas = areas[kept] if kept.size else np.array([])
    block_row = {
        "block": block, "reference": reference, "gs_slide": gs["slide"], "gs_grade": gs["grade"],
        "gs_rule": RULE["gs"], "profile_um_per_px": round(um_p, 3),
        "zone_pct_of_liver": pct(zone.sum(), covered.sum()),
        "zones": int(markers.max()),
        "zones_per_mm2": round(float(markers.max()) / max(float(solid.sum()) * um_p**2 / 1e6, 1e-9), 2),
        "lobules_inner": int(kept.size),
        "lobule_area_median_mm2": round(float(np.median(lobule_areas)), 4) if kept.size else None,
        "d_c_median_um": (round(float(np.median(d_c[valid_d & covered & ~zone])), 1)
                          if (valid_d & covered & ~zone).any() else None),
        "covered_with_d_c_pct": pct((valid_d & covered).sum(), covered.sum()),
        "covered_with_p_pct": pct((valid_p & covered).sum(), covered.sum()),
    }
    profiles = []
    for stain, row in sorted(by_stain.items(), key=lambda item: STAINS.index(item[0])):
        with np.load(out / "maps" / f"{row['slide']}_readout.npz") as stored:
            measured = unpack(stored, "measured")
            hit = unpack(stored, "positive")
            share = np.where(measured, stored["position"], 0).astype(np.float32) / dab.POSITION_SCALE
        m, h, s = pooled(measured, down), pooled(hit, down), pooled(share, down)
        for axis, index, valid, edges in (("distance_um", d_index, valid_d, dist_edges),
                                          ("position", p_index, valid_p, p_edges)):
            n = len(edges) - 1
            cells_in = binned(index, valid, m, n)
            hits_in = binned(index, valid, h, n)
            share_in = binned(index, valid, s, n)
            for k in range(n):
                lo, hi = (0.0, 0.0) if axis == "distance_um" and k == 0 else (edges[k], edges[k + 1])
                profiles.append({
                    "block": block, "slide": row["slide"], "stain": stain, "grade": row["grade"],
                    "gs_grade": gs["grade"], "axis": axis, "bin": "zone" if axis == "distance_um" and k == 0 else k,
                    "lo": round(float(lo), 3), "hi": round(float(hi), 3),
                    "measured_mm2": round(float(cells_in[k]) * um**2 / 1e6, 4),
                    "positive_pct": pct(hits_in[k], cells_in[k]),
                    "local_mean": round(float(share_in[k] / cells_in[k]), 4) if cells_in[k] else None})
    classes = np.zeros(zone.shape, np.uint8)
    classes[borders & solid] = 2
    classes[zone] = 1
    offset = (down - 1) / 2 * um
    np.savez_compressed(out / "maps" / f"{reference}_gs_zone.npz", classes=classes, um_per_px=um_p,
                        offset_um=np.array([offset, offset]), reference=reference,
                        position=np.where(valid_p, np.round(np.nan_to_num(p) * 250), 255).astype(np.uint8),
                        meta=json.dumps({"classes": {"1": "GS central zone", "2": "lobule border (watershed of d_c)"},
                                         "position": "p = d_b / (d_b + d_c) x 250, 255 where not known",
                                         "gs_rule": RULE["gs"], "written": now()}))
    print(f"{block}: {block_row['zones']} GS zones, {block_row['zones_per_mm2']} per mm2, lobule median "
          f"{block_row['lobule_area_median_mm2']} mm2, d_c known on {block_row['covered_with_d_c_pct']} % of liver",
          flush=True)
    return {**block_row, "profiles": profiles}


def profiles_or_error(job: tuple) -> dict:
    """block_profiles() on one block; no profiles and the error text as the reason when it raises."""
    try:
        return block_profiles(job)
    except Exception as error:  # noqa: BLE001, the failure is recorded as the block's reason
        print(f"{job[0]}: FAILED {error!r}\n{traceback.format_exc()}", flush=True)
        return {"block": job[0], "profiles": [], "why": f"failed: {error!r}"}


def profiles_step(args: argparse.Namespace) -> None:
    """Profiles of every measured block in parallel; into profiles.json."""
    rows = json.loads((args.out / "measure.json").read_text())["rows"]
    blocks: dict[str, list[dict]] = {}
    for row in rows:
        blocks.setdefault(row["block"], []).append(row)
    jobs = [(block, block_rows, args.out) for block, block_rows in sorted(blocks.items())]
    with Pool(min(args.workers, len(jobs))) as pool:
        results = pool.map(profiles_or_error, jobs, chunksize=1)
    (args.out / "profiles.json").write_text(json.dumps({"written": now(), **provenance(), "blocks": results},
                                                        indent=1))


def write_tsv(path: Path, rows: list[dict]) -> None:
    """Rows as a TSV with the union of their keys, first row's order first."""
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, delimiter="\t", restval="")
        writer.writeheader()
        writer.writerows(rows)


def read_keep(path: Path | None) -> dict[str, str]:
    """slide_stem -> call ('decision' where filled, else 'proposal') from a keep/drop TSV; empty without one."""
    if path is None:
        return {}
    with path.open() as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    if not rows or "slide_stem" not in rows[0] or not ({"decision", "proposal"} & set(rows[0])):
        raise SystemExit(f"{path}: needs slide_stem and decision or proposal")
    return {r["slide_stem"]: (r.get("decision") or r.get("proposal") or "").strip() for r in rows}


def mean(values: list[float]) -> float | None:
    """Mean to two places, None for no values."""
    return round(float(np.mean(values)), 2) if values else None


def tables_step(args: argparse.Namespace) -> None:
    """slides.tsv, profiles.tsv, blocks.tsv and animals.tsv from the run's records."""
    rows = json.loads((args.out / "measure.json").read_text())["rows"]
    blocks = json.loads((args.out / "profiles.json").read_text())["blocks"]
    keep = read_keep(args.keep)
    limit = RANK[args.min_grade]
    tables = args.tables or args.out
    tables.mkdir(parents=True, exist_ok=True)
    write_tsv(tables / "slides.tsv", sorted(rows, key=lambda r: (r["block"], STAINS.index(r["stain"]))))
    write_tsv(tables / "profiles.tsv", [p for b in blocks for p in b["profiles"]])
    write_tsv(tables / "blocks.tsv", [{k: v for k, v in b.items() if k != "profiles"} for b in blocks])

    by_block: dict[str, list[dict]] = {}
    for row in rows:
        by_block.setdefault(row["block"], []).append(row)
    cases = []
    for block, block_rows in sorted(by_block.items()):
        first = block_rows[0]
        case = {k: first[k] for k in ("species", "animal_id", "case_id", "block", "condition", "diet_weeks")}
        left_out, flags = [], []
        for stain in STAINS:
            row = next((r for r in block_rows if r["stain"] == stain), None)
            value, value_all = None, None
            if row is None:
                left_out.append(f"{stain}: no registered slide")
            elif keep.get(row["slide"]) == "drop":
                left_out.append(f"{stain}: dropped ({args.keep.name})")
            elif row["grade"] is None or RANK[row["grade"]] > limit:
                left_out.append(f"{stain}: grade {row['grade']}")
            else:
                value, value_all = row["share_pct"], row["share_pct_all"]
                if row["flagged"]:
                    flags.append(f"{stain}: {row['flagged']} {row['flat_windows']}")
                if row["grade"] == "Bad":
                    flags.append(f"{stain}: grade Bad")
            case[f"{stain}_pct"] = value
            case[f"{stain}_pct_all"] = value_all
            case[f"{stain}_grade"] = row["grade"] if row else None
        case["left_out"] = "; ".join(left_out)
        case["flags"] = "; ".join(flags)
        cases.append(case)
    animals = []
    for key in sorted({(c["species"], c["animal_id"]) for c in cases}):
        mine = [c for c in cases if (c["species"], c["animal_id"]) == key]
        animal = {"species": key[0], "animal_id": key[1], "case_id": "all", "block": ",".join(c["block"] for c in mine),
                  "condition": mine[0]["condition"], "diet_weeks": mine[0]["diet_weeks"]}
        for stain in STAINS:
            values = [c[f"{stain}_pct"] for c in mine if c[f"{stain}_pct"] is not None]
            animal[f"{stain}_pct"] = mean(values)
            alls = [c[f"{stain}_pct_all"] for c in mine if c[f"{stain}_pct_all"] is not None]
            animal[f"{stain}_pct_all"] = mean(alls)
            animal[f"{stain}_cases"] = len(values)
        animals.append(animal)
    write_tsv(tables / "animals.tsv", cases + animals)
    print(f"{len(rows)} slides, {len(blocks)} blocks, {len(cases)} cases, {len(animals)} animals into {tables}; "
          f"min grade {args.min_grade}, {sum(1 for c in cases for x in c['left_out'].split('; ') if x)} left out")


def overlay(out: Path, block: dict, rows: list[dict]) -> np.ndarray | None:
    """Thumbnail of one block: measured liver grey, CYP2E1 positive orange, GS zones blue on top."""
    cyp = next((r for r in rows if r["stain"] == "cyp2e1"), None)
    if cyp is None or not block.get("reference"):
        return None
    with np.load(out / "maps" / f"{cyp['slide']}_readout.npz") as stored:
        step = int(stored["thumb_step"])
        measured = unpack(stored, "measured")[::step, ::step]
        hit = unpack(stored, "positive")[::step, ::step]
    with np.load(out / "maps" / f"{block['reference']}_gs_zone.npz") as stored:
        zone = on_grid(stored["classes"] == 1, measured.shape)
    picture = np.full((*measured.shape, 3), 255, np.uint8)
    picture[measured] = LIVER_GREY
    picture[hit] = CYP_RGB
    picture[zone] = ZONE_RGB
    return picture


def figure_step(args: argparse.Namespace) -> None:
    """Per block the overlay thumbnail and the profiles along d_c of every stain, one PNG."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = json.loads((args.out / "measure.json").read_text())["rows"]
    blocks = [b for b in json.loads((args.out / "profiles.json").read_text())["blocks"] if b["profiles"]]
    fig, axes = plt.subplots(2, len(blocks), figsize=(5.2 * len(blocks), 9.4), squeeze=False,
                             gridspec_kw={"height_ratios": [1.1, 1]})
    for j, block in enumerate(blocks):
        mine = [r for r in rows if r["block"] == block["block"]]
        first = mine[0]
        weeks = f", {first['diet_weeks']} weeks diet" if first.get("diet_weeks") else ""
        title = f"{first['species']} {first['animal_id'].upper()} ({first['condition']}{weeks})"
        picture = overlay(args.out, block, mine)
        ax = axes[0, j]
        if picture is not None:
            ax.imshow(picture, interpolation="nearest")
        ax.set_title(f"{title}\n{block['zones']} GS zones, lobule median {block['lobule_area_median_mm2']} mm²",
                     fontsize=10)
        ax.axis("off")
        ax = axes[1, j]
        for stain in STAINS:
            points = [p for p in block["profiles"] if p["stain"] == stain and p["axis"] == "distance_um"
                      and p["positive_pct"] is not None and p["measured_mm2"] >= MIN_BIN_MM2]
            if not points:
                continue
            x = [0.0 if p["bin"] == "zone" else (p["lo"] + p["hi"]) / 2 for p in points]
            grade_text = next(r["grade"] for r in mine if r["stain"] == stain)
            ax.plot(x, [p["positive_pct"] for p in points], color=COLOURS[stain], linestyle=STYLES[stain],
                    marker=MARKERS[stain], markersize=4, linewidth=1.8, label=f"{NAMES[stain]} ({grade_text})")
        ax.set_xlabel(f"distance to the nearest GS zone (µm), 0 = inside the zone\n"
                      f"bins with {MIN_BIN_MM2} mm² of liver or more")
        ax.set_ylabel("positive share of measured liver (%)")
        ax.set_ylim(0, 100)
        ax.set_xlim(-10, DIST_MAX_UM)
        ax.grid(color="#dddddd", linewidth=0.6)
        ax.legend(fontsize=8, frameon=False, title="stain (registration grade)", title_fontsize=8)
    fig.suptitle("Species set: GS zones (blue, slide-wide rule) and CYP2E1-positive liver (orange, window rule) on the "
                 "H&E grid; positive share along the distance to GS", fontsize=11)
    fig.tight_layout()
    fig.savefig(args.png, dpi=130)
    print(f"figure {args.png}")


def ink_slide(job: tuple) -> dict:
    """The ink rule on one slide in its own frame at dab.WORK_UM: shares and a PNG with ink in sky blue."""
    from PIL import Image

    stem, slides, out, threads = job
    import dask

    dask.config.set(scheduler="threads", num_workers=threads)
    side = read_sidecar(slides, stem)
    info, levels = open_slide(slides / side["file"])
    index = pick_level_um([level.shape for level in levels], info.pixel_size_um, dab.WORK_UM)
    um = info.pixel_size_um * levels[0].shape[1] / levels[index].shape[1]
    coarse = np.asarray(levels[pick_level(levels)])[..., :3]
    outline = mask_from_level(coarse)
    coarse_um = info.pixel_size_um * levels[0].shape[1] / outline.shape[1]
    rgb = np.asarray(levels[index])[..., :3]
    inside = on_grid(outline, rgb.shape[:2])
    ink, dark = ink_mask(rgb, outline, coarse_um, um)
    step = max(1, int(np.ceil(max(rgb.shape[:2]) / (2 * THUMB_PX))))
    picture = rgb[::step, ::step].copy()
    picture[ink[::step, ::step]] = INK_RGB
    Image.fromarray(picture).save(out / f"{stem}_ink.png")
    # the window of ZOOM_UM with the most ink (else the most dark pixels), raw beside the ink in sky blue
    win, coarse_step = round(ZOOM_UM / um), 4
    density = ndimage.uniform_filter((ink if ink.any() else dark)[::coarse_step, ::coarse_step].astype(np.float32),
                                     size=max(1, win // coarse_step))
    r, c = (int(v) * coarse_step for v in np.unravel_index(np.argmax(density), density.shape))
    r0, c0 = max(0, r - win // 2), max(0, c - win // 2)
    crop = rgb[r0:r0 + win, c0:c0 + win].copy()
    marked = crop.copy()
    marked[ink[r0:r0 + win, c0:c0 + win]] = INK_RGB
    Image.fromarray(np.concatenate([crop, np.full((crop.shape[0], 6, 3), 255, np.uint8), marked], axis=1)).save(
        out / f"{stem}_ink_zoom.png")
    row = {"slide": stem, "stain": side.get("stain"), "condition": side.get("condition"),
           "tissue_mm2": round(float(inside.sum()) * (um / 1000) ** 2, 2),
           "ink_pct": pct((ink & inside).sum(), inside.sum()), "dark_pct": pct((dark & inside).sum(), inside.sum()),
           "ink_mm2": round(float((ink & inside).sum()) * (um / 1000) ** 2, 3), "png": f"{stem}_ink.png"}
    print(f"{stem}: ink {row['ink_pct']} % ({row['ink_mm2']} mm2), dark {row['dark_pct']} %", flush=True)
    return row


def write_ink_sheet(out: Path, rows: list[dict], height: int = 300, columns: int = 2) -> None:
    """ink_sheet.png: every slide's ink check window, raw beside the ink, with its name and ink share."""
    from PIL import Image, ImageDraw

    tiles = []
    for row in rows:
        tile = Image.open(out / f"{row['slide']}_ink_zoom.png")
        tiles.append((row, tile.resize((round(tile.width * height / tile.height), height))))
    width = max(tile.width for _, tile in tiles)
    lines = -(-len(tiles) // columns)
    sheet = Image.new("RGB", (columns * (width + 10), lines * (height + 24)), "white")
    draw = ImageDraw.Draw(sheet)
    for i, (row, tile) in enumerate(tiles):
        x, y = (i % columns) * (width + 10), (i // columns) * (height + 24)
        sheet.paste(tile, (x, y + 22))
        draw.text((x + 2, y + 5), f"{row['slide']}: ink {row['ink_pct']} % of tissue, {ZOOM_UM:.0f} um window",
                  fill=(0, 0, 0))
    sheet.save(out / "ink_sheet.png")


def ink_step(args: argparse.Namespace) -> None:
    """The ink rule on the named slides in parallel; ink.tsv and one PNG per slide in --out."""
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = [(stem, args.slides, args.out, args.threads) for stem in args.stems]
    with Pool(min(args.workers, len(jobs))) as pool:
        rows = pool.map(ink_slide, jobs, chunksize=1)
    write_tsv(args.out / "ink.tsv", rows)
    write_ink_sheet(args.out, rows)
    (args.out / "ink.json").write_text(json.dumps({"written": now(), **provenance(), "slides": str(args.slides),
                                                    "settings": {name: globals()[name] for name in SETTINGS[:5]},
                                                    "rows": rows}, indent=1))


def main() -> None:
    """Run one step: measure, profiles, tables, figure or ink."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=("measure", "profiles", "tables", "figure", "ink"))
    parser.add_argument("--stems", nargs="*", help="ink: slide stems in --slides")
    parser.add_argument("--out", type=Path, required=True, help="run folder: maps/, measure.json, profiles.json")
    parser.add_argument("--slides", type=Path, help="measure: the registration run's slides/ folder")
    parser.add_argument("--liver", type=Path, default=None,
                        help="measure: folder of <H&E stem>_liver.npz liver probes of whole-slide scans")
    parser.add_argument("--blocks", nargs="*", help="measure: only stems containing one of these")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--threads", type=int, default=2, help="measure: dask threads per worker")
    parser.add_argument("--keep", type=Path, help="tables: keep/drop TSV (slide_stem, decision or proposal)")
    parser.add_argument("--min-grade", choices=list(GRADES), default="Fair",
                        help="tables: lowest registration grade in animals.tsv (default Fair: Bad out)")
    parser.add_argument("--tables", type=Path, help="tables: folder for the TSVs (default --out)")
    parser.add_argument("--png", type=Path, help="figure: the PNG to write")
    args = parser.parse_args()
    if args.step == "measure":
        if args.slides is None:
            raise SystemExit("measure needs --slides")
        measure_step(args)
    elif args.step == "profiles":
        profiles_step(args)
    elif args.step == "tables":
        tables_step(args)
    elif args.step == "ink":
        if args.slides is None or not args.stems:
            raise SystemExit("ink needs --slides and --stems")
        ink_step(args)
    else:
        if args.png is None:
            raise SystemExit("figure needs --png")
        figure_step(args)


if __name__ == "__main__":
    main()
