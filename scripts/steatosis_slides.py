"""Fat, macro and micro share of the liver per H&E slide from its fat and micro-in-fat maps, with a focus flag.

    uv run --no-sync python scripts/steatosis_slides.py --slides <H&E slides with sidecars> --fat <fat maps> \
        --micro <micro-in-fat maps> --liver <liver masks> --cutoffs <steatosis_cutoffs.py out>/summary.json \
        --gold <fields.tsv with its field images> --animals <animals.tsv> --out <new folder> --workers 8

Maps are predict_slide_patches.py output of the fat head and the micro-in-fat head, <slide>_patch_slide.npz; every
slide with a fat map is read. Calls on the map grid: fat where the fat mean reaches the fat cutoff, micro inside fat
where the micro-in-fat mean reaches the micro cutoff, macro the rest; the cutoffs are the shared pair of --cutoffs.
Measured liver: covered by a tile, inside the liver mask (slideviz.analysis.pieces), lumen
(necrosis_lumen.slide_lumen) out unless called fat. Percentages are of the measured liver, per slide (region all) and
per liver piece.
Focus flag: the sharpness of a window is the variance of the 4-neighbour Laplacian of the mean-grey image over liver
pixels whose darkest RGB channel is under WHITE. The floor of a group is FOCUS_SHARE of the median sharpness of its
field images in --gold. Level-0 windows of WINDOW_UM on a grid from level-0 (0, 0); a window is read where the liver
mask covers LIVER_SHARE of it and non-white liver NONWHITE_SHARE; it is blurred where its sharpness is under the
group's floor. Windows touching liver that were not read take the flag of the nearest read window; a liver piece with
more than PIECE_SHARE of its read windows blurred is blurred whole. Blurred liver stays in every percentage
(in_focus_pct and fat_pct_blurred report it).
Writes per slide <slide>_steatosis.npz (classes on the map grid, focus and sharpness on the window grid) and
<slide>_steatosis_view.npz (classes on the H&E level the viewer shows a call on, each pixel by the majority of its
block), and steatosis_slides.tsv and steatosis_slides.json. A slide that fails is named in failed.json; the others
are written and the run exits non-zero.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from multiprocessing import get_context
from pathlib import Path

import dask
import numpy as np
from necrosis_lumen import LUMEN_UM, slide_lumen
from PIL import Image
from scipy.ndimage import distance_transform_edt

from slideviz.analysis import dab, pieces, tissue
from slideviz.analysis.prediction import (
    CALL_NOT_MEASURED,
    CALL_SHOWN_MAX_PX,
    CALL_SHOWN_UM,
)
from slideviz.analysis.tiling import pick_level_um
from slideviz.analysis.tissue import on_level, pyramid_factor
from slideviz.data.provenance import code_version
from slideviz.data.registration import read_sidecar
from slideviz.io.reader import open_slide
from slideviz.resources import workers

dask.config.set(scheduler="synchronous")

NONE, MACRO, MICRO = 0, 1, 2
WINDOW_UM = 300.0  # focus window edge, the field images' size
WHITE = 180  # darkest RGB channel from this is white
LIVER_SHARE = 0.5  # liver share of a window for it to be read
NONWHITE_SHARE = 0.2  # non-white liver share of a window for it to be read
PIECE_SHARE = 0.5  # a piece with more than this share of its read windows blurred is blurred whole
FOCUS_SHARE = 0.25  # floor as a share of the group's median field sharpness
NO_LIVER = 255  # focus grid value of windows without liver
LIVER_CALLS = ("liver", "mixed")  # piece calls of the liver mask that count as liver pieces
BAND_ROWS = 256  # viewer level rows binned at once
COLUMNS = ("slide", "animal_id", "case", "species", "group", "region", "liver_mm2", "in_focus_pct", "fat_pct",
           "macro_pct", "micro_pct", "micro_share_of_fat_pct", "grade_lab", "note_lab", "fat_on_lumen_pct",
           "lumen_out_pct", "liver_uncovered_pct", "fat_pct_blurred", "sharpness_median", "focus_floor", "n_windows",
           "windows_read", "blurred_windows", "blurred_pieces", "fat_cutoff", "micro_cutoff", "fat_head", "micro_head")


def group_of(car: dict) -> str:
    """Group name from the sidecar: species and normal, 2 wk, 4 wk or steatotic (droplets.py)."""
    if car.get("condition") != "steatosis":
        return f"{car['species']} normal"
    if car["species"] in ("mouse", "rat"):
        return f"{car['species']} {car['diet_weeks']} wk"
    return f"{car['species']} steatotic"


def join_key(text: str) -> str:
    """Lower case, letters and digits only."""
    return re.sub(r"[^a-z0-9]", "", text.lower())


def sha256(path: Path) -> str:
    """Hex sha256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_tsv(path: Path) -> list[dict]:
    """Rows of a tab-separated file."""
    with path.open() as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_tsv(path: Path, columns: tuple, rows: list[dict]) -> None:
    """Rows to a tab-separated file, empty cells for missing keys."""
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, columns, delimiter="\t", lineterminator="\n", restval="")
        writer.writeheader()
        writer.writerows(rows)


def pct(part: float, whole: float) -> float | str:
    """Percentage rounded to 2 places, empty when the whole is 0."""
    return round(100 * part / whole, 2) if whole else ""


def laplacian(rgb: np.ndarray) -> np.ndarray:
    """4-neighbour Laplacian of the mean-grey image on the interior pixels (gold_fields.py sharpness)."""
    g = rgb[..., :3].astype(np.float32).mean(-1)
    return g[1:-1, :-2] + g[1:-1, 2:] + g[:-2, 1:-1] + g[2:, 1:-1] - 4 * g[1:-1, 1:-1]


def sharpness(rgb: np.ndarray, keep: np.ndarray) -> float:
    """Laplacian variance over keep's interior pixels whose darkest channel is under WHITE, nan without any."""
    inner = (keep & (rgb[..., :3].min(-1) < WHITE))[1:-1, 1:-1]
    return float(laplacian(rgb)[inner].var()) if inner.any() else float("nan")


def focus_floors(gold: Path) -> dict[str, float]:
    """The focus floor per group: FOCUS_SHARE of the median sharpness of the group's field images."""
    values: dict[str, list[float]] = {}
    for row in read_tsv(gold / "fields.tsv"):
        if "normal_b" in row["field"]:
            continue
        rgb = np.asarray(Image.open(gold / row["png"]).convert("RGB"))
        values.setdefault(row["group"], []).append(round(sharpness(rgb, np.ones(rgb.shape[:2], bool)), 2))
    return {group: FOCUS_SHARE * float(np.median(v)) for group, v in sorted(values.items())}


def read_liver(path: Path, name: str, levels: list) -> dict:
    """A slide's liver mask, piece labels and liver piece ids; refused when its grid differs from the reader's."""
    mask = pieces.read_liver(path, name)
    level = levels[int(mask.meta["level"])].shape[:2]
    if mask.liver.shape != tuple(level) or tuple(mask.meta["level0_shape"]) != tuple(levels[0].shape[:2]):
        raise RuntimeError(f"{path.name}: mask shapes {mask.liver.shape}, {mask.meta['level0_shape']} differ from "
                           f"the reader's {level}, {levels[0].shape[:2]}")
    ids = [int(p["id"]) for p in mask.meta["pieces"] if p["call"] in LIVER_CALLS]
    return {"liver": mask.liver, "labels": mask.pieces, "liver_pieces": ids}


def window_index(start: int, length: int, factor: int, window: int, count: int) -> np.ndarray:
    """Window number of `length` level pixels from `start`, level pixel p at level-0 pixel factor * p."""
    return np.minimum((np.arange(start, start + length) * factor) // window, count - 1)


def focus(level0: object, liver: dict, window: int, floor: float) -> dict:
    """Window grids (liver share, sharpness, piece), the focus flag per window and the liver pieces blurred whole."""
    mask, labels, liver_ids = liver["liver"], liver["labels"], liver["liver_pieces"]
    factor = pyramid_factor(level0.shape[1], mask.shape[1])
    rows, cols = -(-level0.shape[0] // window), -(-level0.shape[1] // window)
    area = window * window
    liver_share = np.zeros((rows, cols), np.float32)
    sharp = np.full((rows, cols), np.nan, np.float32)
    piece = np.zeros((rows, cols), np.uint16)
    half = factor // 2
    for i in range(rows):
        for j in range(cols):
            r0, c0 = i * window, j * window
            h, w = min(window, level0.shape[0] - r0), min(window, level0.shape[1] - c0)
            # the mask rows and columns on_level maps into the window
            if not mask[(r0 + half) // factor:(r0 + h - 1 + half) // factor + 1,
                        (c0 + half) // factor:(c0 + w - 1 + half) // factor + 1].any():
                continue
            here = on_level(mask, factor, r0, c0, (h, w))
            liver_share[i, j] = here.sum() / area
            if here.sum() < LIVER_SHARE * area:
                continue
            rgb = np.asarray(level0[r0:r0 + h, c0:c0 + w])[..., :3]
            if int((here & (rgb.min(-1) < WHITE)).sum()) < NONWHITE_SHARE * area:
                continue
            sharp[i, j] = sharpness(rgb, here)
            ids = on_level(labels, factor, r0, c0, (h, w))
            centre = int(ids[h // 2, w // 2])
            piece[i, j] = centre if centre in liver_ids else np.bincount(ids[here]).argmax()
    read = ~np.isnan(sharp)
    touch = liver_share > 0
    blurred = read & (sharp < floor)
    flag = np.full(read.shape, NO_LIVER, np.uint8)
    if read.any():
        nearest = distance_transform_edt(~read, return_indices=True)[1]
        flag[touch] = (~blurred[nearest[0], nearest[1]])[touch]
    else:
        flag[touch] = 0
    blurred_pieces = [p for p in liver_ids if (n := int((read & (piece == p)).sum()))
                      and int((blurred & (piece == p)).sum()) > PIECE_SHARE * n]
    return {"sharpness": sharp, "read": read, "touch": touch, "blurred": blurred, "flag": flag,
            "pieces": blurred_pieces}


def read_map(path: Path) -> tuple[np.ndarray, np.ndarray, dict]:
    """A predict_slide_patches.py slide map: mean, count and meta."""
    with np.load(path) as stored:
        return stored["mean"], stored["count"], json.loads(str(stored["meta"]))


def classes_on_level(classes: np.ndarray, top: int, left: int, factor: int, shape: tuple[int, int]) -> np.ndarray:
    """The classes on a coarser H&E level: 0 clear, 1 macro, 2 micro, each pixel by the majority of its block."""
    height, width = shape
    out = np.zeros((height, width), np.uint8)
    first_col = -(factor // 2)
    c0, c1 = max(first_col - left, 0), min(first_col + width * factor - left, classes.shape[1])
    for q0 in range(0, height, BAND_ROWS):
        q1 = min(q0 + BAND_ROWS, height)
        first_row = q0 * factor - factor // 2
        r0, r1 = max(first_row - top, 0), min(first_row + (q1 - q0) * factor - top, classes.shape[0])
        if r1 <= r0 or c1 <= c0:
            continue
        band = np.full(((q1 - q0) * factor, width * factor), CALL_NOT_MEASURED, np.uint8)
        band[top + r0 - first_row:top + r1 - first_row, left + c0 - first_col:left + c1 - first_col] = \
            classes[r0:r1, c0:c1]
        blocks = band.reshape(q1 - q0, factor, width, factor)
        counted = (blocks != CALL_NOT_MEASURED).sum(axis=(1, 3))
        macro = (blocks == MACRO).sum(axis=(1, 3))
        micro = (blocks == MICRO).sum(axis=(1, 3))
        # measured when half the block is measured, fat when macro and micro reach half the measured part
        fat = (2 * counted >= factor * factor) & (2 * (macro + micro) >= np.maximum(counted, 1))
        out[q0:q1] = np.where(fat, np.where(micro >= macro, MICRO, MACRO), NONE)
    return out


def one_slide(job: dict) -> dict:
    """One slide's classes, readout rows, class file and viewer file."""
    start = time.time()
    name, car, group, out, floor = job["slide"], job["car"], job["group"], job["out"], job["floor"]
    fat_mean, count, fmeta = read_map(job["fat"] / f"{name}_patch_slide.npz")
    micro_mean, micro_count, mmeta = read_map(job["micro"] / f"{name}_patch_slide.npz")
    for key in ("slide", "level", "um_per_px", "origin_level_rc"):
        if fmeta[key] != mmeta[key]:
            raise RuntimeError(f"{name}: maps differ in {key}: {fmeta[key]} vs {mmeta[key]}")
    if fat_mean.shape != micro_mean.shape or not np.array_equal(count, micro_count):
        raise RuntimeError(f"{name}: maps differ in shape or count")
    del micro_count
    info, levels = open_slide(job["slides"] / car["file"])
    liver_path = job["liver"] / f"{name}_liver.npz"
    liver = read_liver(liver_path, name, levels)
    level = levels[fmeta["level"]]
    um, (top, left), shape = fmeta["um_per_px"], fmeta["origin_level_rc"], fat_mean.shape
    fcut, mcut = job["cutoffs"]
    lf = pyramid_factor(levels[0].shape[1], level.shape[1])
    window = round(WINDOW_UM / info.pixel_size_um)

    covered = count > 0
    fat_call = fat_mean >= fcut
    micro_hit = micro_mean >= mcut
    del count, fat_mean, micro_mean

    # measured liver and focus on the map grid
    to_map = pyramid_factor(level.shape[1], liver["liver"].shape[1])
    labels_map = on_level(liver["labels"], to_map, top, left, shape)
    liver_map = on_level(liver["liver"], to_map, top, left, shape)
    lumen, lumen_um, _ = slide_lumen(job["slides"] / car["file"])
    lumen_map = on_level(lumen, pyramid_factor(level.shape[1], lumen.shape[1]), top, left, shape)
    on_liver = covered & liver_map
    liver_whole = int(liver["liver"].sum()) * to_map ** 2  # the whole mask's liver in map pixels
    measured = on_liver & ~(lumen_map & ~fat_call)
    f = focus(levels[0], liver, window, floor)
    rows_w = window_index(top, shape[0], lf, window, f["read"].shape[0])
    cols_w = window_index(left, shape[1], lf, window, f["read"].shape[1])
    focused = (f["flag"][np.ix_(rows_w, cols_w)] == 1) & ~np.isin(labels_map, f["pieces"])
    fat = fat_call & measured
    micro = fat & micro_hit
    n_measured, n_fat, n_micro = int(measured.sum()), int(fat.sum()), int(micro.sum())
    blurred = measured & ~focused

    animal = job["animal"]
    common = {"slide": name, "animal_id": animal["animal_id"], "case": animal["case"], "species": car["species"],
              "group": group, "grade_lab": animal["grade_lab"], "note_lab": animal["note_lab"]}
    mm2 = (um / 1000) ** 2
    values = f["sharpness"][f["read"]]
    row = {**common, "region": "all", "liver_mm2": round(n_measured * mm2, 3),
           "in_focus_pct": pct((measured & focused).sum(), n_measured), "fat_pct": pct(n_fat, n_measured),
           "macro_pct": pct(n_fat - n_micro, n_measured), "micro_pct": pct(n_micro, n_measured),
           "micro_share_of_fat_pct": pct(n_micro, n_fat),
           "fat_on_lumen_pct": pct((fat & lumen_map).sum(), n_fat),
           "lumen_out_pct": pct((on_liver & lumen_map & ~fat_call).sum(), on_liver.sum()),
           "liver_uncovered_pct": pct(max(liver_whole - int(on_liver.sum()), 0), liver_whole),
           "fat_pct_blurred": pct((fat_call & blurred).sum(), blurred.sum()),
           "sharpness_median": round(float(np.median(values)), 2) if values.size else "",
           "focus_floor": round(floor, 2), "n_windows": int(f["touch"].sum()), "windows_read": int(f["read"].sum()),
           "blurred_windows": int(f["blurred"].sum()), "blurred_pieces": " ".join(map(str, f["pieces"])),
           "fat_cutoff": fcut, "micro_cutoff": mcut, "fat_head": fmeta["head"], "micro_head": mmeta["head"]}
    del lumen_map, on_liver
    top_id = int(liver["labels"].max()) + 1
    counts = {k: np.bincount(labels_map[m], minlength=top_id)
              for k, m in (("measured", measured), ("focused", measured & focused), ("fat", fat), ("micro", micro))}
    regions = [{**common, "region": p, "liver_mm2": round(int(counts["measured"][p]) * mm2, 3),
                "in_focus_pct": pct(counts["focused"][p], counts["measured"][p]),
                "fat_pct": pct(counts["fat"][p], counts["measured"][p]),
                "macro_pct": pct(counts["fat"][p] - counts["micro"][p], counts["measured"][p]),
                "micro_pct": pct(counts["micro"][p], counts["measured"][p]),
                "micro_share_of_fat_pct": pct(counts["micro"][p], counts["fat"][p])}
               for p in liver["liver_pieces"]]

    classes = np.full(shape, CALL_NOT_MEASURED, np.uint8)
    classes[measured] = NONE
    classes[fat] = MACRO
    classes[micro] = MICRO
    meta = {"slide": name, "animal": animal["animal_id"], "group": group, "fat_cutoff": fcut, "micro_cutoff": mcut,
            "fat_head": fmeta["head"], "micro_head": mmeta["head"], "level": fmeta["level"], "um_per_px": um,
            "origin_level_rc": [top, left], "focus_grid_origin_l0": [0, 0], "window_px": window,
            "focus_floor": floor, "lumen_um": lumen_um, "blurred_pieces": f["pieces"],
            "maps": {"fat": {"written": fmeta["written"], "code": fmeta["code"]},
                     "micro_in_fat": {"written": mmeta["written"], "code": mmeta["code"]}},
            "liver": str(liver_path), "liver_sha256": sha256(liver_path)}
    np.savez_compressed(out / f"{name}_steatosis.npz", classes=classes, focus=f["flag"], sharpness=f["sharpness"],
                        meta=json.dumps(meta))

    shapes = [tuple(lv.shape[:2]) for lv in levels]
    index = pick_level_um(shapes, info.pixel_size_um, CALL_SHOWN_UM)
    while index + 1 < len(shapes) and shapes[index][0] * shapes[index][1] > CALL_SHOWN_MAX_PX:
        index += 1
    shown = classes_on_level(classes, top, left, pyramid_factor(level.shape[1], shapes[index][1]), shapes[index])
    view_meta = {"source": f"{name}_steatosis.npz", "level": index, "level_shape": shapes[index],
                 "written": datetime.now(UTC).isoformat(timespec="seconds"), "code": job["code"],
                 "classes": {"0": "clear (no fat, not measured, outside)", "1": "macro", "2": "micro"}}
    np.savez_compressed(out / f"{name}_steatosis_view.npz", classes=shown,
                        um_per_px=info.pixel_size_um * pyramid_factor(shapes[0][1], shapes[index][1]),
                        offset_um=np.zeros(2), reference=name, meta=json.dumps(view_meta))

    print(f"{name}: fat {row['fat_pct']} %, macro {row['macro_pct']}, micro {row['micro_pct']}, in focus "
          f"{row['in_focus_pct']} %, {time.time() - start:.0f} s", flush=True)
    return {"rows": [row, *regions], "maps": meta["maps"],
            "heads": {"fat": fmeta["inputs"]["heads"], "micro_in_fat": mmeta["inputs"]["heads"]}}


def main() -> None:
    """Floors from the field images, the readout per slide, then the table and the record."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--slides", type=Path, required=True, help="H&E slides with their sidecars")
    parser.add_argument("--fat", type=Path, required=True, help="fat maps <slide>_patch_slide.npz")
    parser.add_argument("--micro", type=Path, required=True, help="micro-in-fat maps <slide>_patch_slide.npz")
    parser.add_argument("--liver", type=Path, required=True, help="liver masks <slide>_liver.npz")
    parser.add_argument("--cutoffs", type=Path, required=True, help="steatosis_cutoffs.py summary.json")
    parser.add_argument("--gold", type=Path, required=True, help="folder with fields.tsv and its field images")
    parser.add_argument("--animals", type=Path, required=True, help="animals.tsv with the lab grades")
    parser.add_argument("--out", type=Path, required=True, help="a new or empty folder")
    parser.add_argument("--workers", type=int, default=workers(),
                        help="worker processes (default: from the cores and free memory)")
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"{args.out} is not empty; give a new --out")
    names = sorted(p.name.removesuffix("_patch_slide.npz") for p in args.fat.glob("*_patch_slide.npz"))
    missing = [str(path) for n in names for path in (args.micro / f"{n}_patch_slide.npz", args.liver / f"{n}_liver.npz")
               if not path.exists()]
    if missing:
        raise SystemExit(f"missing inputs: {missing}")
    cars = {n: read_sidecar(args.slides, n) for n in names}
    groups = {n: group_of(c) for n, c in cars.items()}
    floors = focus_floors(args.gold)
    lost = sorted({g for g in groups.values() if g not in floors})
    if lost:
        raise SystemExit(f"no focus floor for {lost}")
    animals = {join_key(r["animal_id"]): r for r in read_tsv(args.animals)}
    lost = [n for n in names if join_key(cars[n]["animal_id"]) not in animals]
    if lost:
        raise SystemExit(f"no animals.tsv row for {lost}")
    pair = json.loads(args.cutoffs.read_text())["shared"]["cutoffs_on_all"]["all"]
    code = code_version(Path(__file__))
    args.out.mkdir(parents=True, exist_ok=True)
    started = datetime.now(UTC).isoformat(timespec="seconds")
    jobs = [{"slide": n, "car": cars[n], "group": groups[n], "slides": args.slides, "liver": args.liver,
             "floor": floors[groups[n]], "out": args.out, "fat": args.fat, "micro": args.micro, "code": code,
             "cutoffs": (pair["fat"], pair["micro"]), "animal": animals[join_key(cars[n]["animal_id"])]} for n in names]

    done, failed = [], {}
    with ProcessPoolExecutor(max(1, min(args.workers, len(jobs))), mp_context=get_context("spawn")) as pool:
        futures = {job["slide"]: pool.submit(one_slide, job) for job in jobs}
        for name, future in futures.items():
            try:
                done.append(future.result())
            except Exception as error:  # noqa: BLE001
                failed[name] = f"{type(error).__name__}: {error}"
                print(f"{name}: FAILED\n{''.join(traceback.format_exception(error))}", file=sys.stderr, flush=True)
    if failed:
        (args.out / "failed.json").write_text(json.dumps(failed, indent=1) + "\n")
    rows = [r for d in done for r in d["rows"]]
    write_tsv(args.out / "steatosis_slides.tsv", COLUMNS, rows)
    record = {
        "written": datetime.now(UTC).isoformat(timespec="seconds"), "started": started, "code": code,
        "classes": ("fat where the fat mean reaches the fat cutoff; micro inside fat where the micro-in-fat mean "
                    "reaches its cutoff, macro the rest"),
        "cutoffs": {"file": str(args.cutoffs), "sha256": sha256(args.cutoffs), "fat": pair["fat"],
                    "micro": pair["micro"]},
        "measured": "covered by a tile and inside the liver mask, lumen out unless called fat",
        "lumen": {"rule": "necrosis_lumen.slide_lumen", "settings": {
            "LUMEN_UM": LUMEN_UM, "GLASS_OD": dab.GLASS_OD, "LUMEN_OPEN_UM": tissue.LUMEN_OPEN_UM,
            "LUMEN_MIN_UM2": tissue.LUMEN_MIN_UM2}},
        "focus": {"window_um": WINDOW_UM, "level": 0, "grid_origin_l0": [0, 0], "liver_share": LIVER_SHARE,
                  "nonwhite_share": NONWHITE_SHARE, "white": WHITE, "piece_share": PIECE_SHARE,
                  "focus_share": FOCUS_SHARE, "floors": floors, "gold": str(args.gold)},
        "percentages": ("of the measured liver, blurred included (in_focus_pct, fat_pct_blurred); region rows per "
                        "liver piece; empty where nothing is measured"),
        "class_file": (f"<slide>_steatosis.npz: classes, uint8 on the map grid from origin_level_rc, {NONE} liver "
                       f"without fat, {MACRO} macro, {MICRO} micro, {CALL_NOT_MEASURED} not measured; focus: window "
                       f"grid, 1 in focus, 0 blurred, {NO_LIVER} no liver; meta blurred_pieces: liver pieces blurred "
                       "whole; sharpness: window grid"),
        "inputs": {"fat_maps": str(args.fat), "micro_maps": str(args.micro), "slides": str(args.slides),
                   "maps": {d["rows"][0]["slide"]: d["maps"] for d in done},
                   "heads": sorted({h for d in done for h in d["heads"].values()}),
                   "liver": str(args.liver), "animals": str(args.animals), "animals_sha256": sha256(args.animals)},
        "failed": failed,
        "rows": rows,
    }
    (args.out / "steatosis_slides.json").write_text(json.dumps(record, indent=1) + "\n")
    print(f"=== {len(done)} slides written to {args.out} ===", flush=True)
    if failed:
        raise SystemExit(f"{len(failed)} slides failed: {sorted(failed)}")


if __name__ == "__main__":
    main()
