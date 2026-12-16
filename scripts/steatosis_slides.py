"""Whole-slide fat of the species H&E: round 4's fat and micro-in-fat maps as macro and micro on the measured liver.

Runs on gpu1 in the slideviz env, CPU only:

    cd ~/Projects/slideviz && uv run --no-sync python <this> --focus-only --names <slides> \
        --slides <slides> --liver <liver masks> --gold <gold fields> --out <new folder> --workers 8
    cd ~/Projects/slideviz && uv run --no-sync python <this> [--names <slides>] \
        --slides <slides> --fat <maps_fat> --micro <maps_micro_in_fat> --liver <liver masks> --gold <gold fields> \
        --round4 <round 4 run> --animals <animals.tsv> [--cutoffs <steatosis_cutoffs out>/summary.json \
        --option shared|species] --out <new folder> --workers 3

Focus floors: per gold group FOCUS_SHARE of the median over its 4 gold fields (the PNGs of --gold), for two measures:
plain, the variance of the 4-neighbour Laplacian of the mean-grey image (gold_fields.py sharpness), and non-white,
the same variance over pixels whose darkest RGB channel is under WHITE. The plain floors reproduce gold_fields.json.
Focus per slide: level-0 windows of WINDOW_UM on a grid from level-0 (0, 0); a window is read where the liver mask
covers LIVER_SHARE of it and non-white liver NONWHITE_SHARE; it is blurred where its non-white measure (over liver)
is under the group's non-white floor. Windows touching liver that were not read take the flag of the nearest read
window; a liver piece with more than PIECE_SHARE of its read windows blurred is blurred whole (piece of a window: its
centre pixel's label, else the commonest liver label in it). The plain rule is the same with the plain measure.
Cutoffs: with --cutoffs, the fat and micro cutoffs steatosis_cutoffs.py chose on all gold animals under --option
(species: the slide's species, the shared pair where its species has no gold animal); else each map's own cutoff.
Calls on the map grid: fat where the raw fat mean reaches the fat cutoff (call D; snapped to the H&E with
necrosis_slides.snapped, call E, for comparison); micro inside fat where the micro-in-fat mean reaches the micro
cutoff; macro the rest. Measured liver: covered by a tile, inside the liver mask, lumen (necrosis_lumen.slide_lumen)
out unless called fat. Percentages are of the whole measured liver, blurred or not, per slide and per liver piece;
the focus check is a flag (in_focus_pct, fat_pct_blurred, the veil in the overview).
--focus-only writes focus_floors.json, focus_windows.tsv, focus_slides.tsv and pictures/<slide>_focus.png; the full
run adds <slide>_steatosis.npz, steatosis_slides.tsv, steatosis_slides.json and the overview and close-up pictures.
Close-ups: the typical window (WINDOW_UM on the map level) has a fat share within TYPICAL_SLACK of the closest window's
to the slide's; among those, the in-focus measured liver share within FULL_SLACK of the best; among those, the same
share over the AROUND x AROUND windows centred on it within FULL_SLACK of the best; among those, the non-white
sharpness closest to their median; the first of these with at most DARK_MAX of its pixels ink (under DARK in every
channel, or green over red by more than GREEN_OVER_RED), else the one with the least ink. The most-fat window has
the highest fat share. close_windows.tsv gives each window's place on the map level, level 0 and the overview.
--close-from <readout> redraws only the close-ups and close_windows.tsv from a full run's class files (no maps read);
each slide's fat share recomputed from its class file must equal the run's.
A slide that fails is named in failed.json; the others are written and the run exits non-zero.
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
import necrosis_slides
import numpy as np
from necrosis_lumen import LUMEN_UM, slide_lumen
from necrosis_slides import BLOCK, snapped
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import (
    center_of_mass,
    distance_transform_edt,
    maximum_filter,
    uniform_filter,
)

from slideviz.analysis import dab, tissue
from slideviz.analysis.edge_snap import NECROSIS_EPS, NECROSIS_RADIUS_UM
from slideviz.analysis.prediction import CALL_NOT_MEASURED
from slideviz.analysis.tissue import on_level, pyramid_factor
from slideviz.data.provenance import code_version
from slideviz.data.registration import read_sidecar
from slideviz.io.reader import open_slide

dask.config.set(scheduler="synchronous")

WINDOW_UM = 300.0  # focus window edge, the gold fields' size
WHITE = 180  # darkest RGB channel from this is white (normal_fields.py)
LIVER_SHARE = 0.5  # liver share of a window for it to be read
NONWHITE_SHARE = 0.2  # non-white liver share of a window for it to be read
PIECE_SHARE = 0.5  # a piece with more than this share of its read windows blurred is blurred whole
FOCUS_SHARE = 0.25  # floor as a share of the group's median gold-field measure (gold_fields.py)
RULES = ("nonwhite", "plain")
NO_LIVER = 255  # focus grid value of windows without liver
NONE, MACRO, MICRO = 0, 1, 2
CELL_UM = 10.0  # fat_cell_pct: liver this close to fat
OVERVIEW_PX = 2000  # overview: the coarsest level at least this wide
BLUE, ORANGE = np.array([0, 114, 178.0]), np.array([230, 159, 0.0])  # macro, micro (round4/render.py)
ALPHA, ALPHA_AT = 0.45, 0.5  # overview opacity rises with the fat share up to ALPHA at ALPHA_AT
VEIL, VEIL_ALPHA = np.array([110, 110, 110.0]), 0.35  # blurred liver
FADE = 0.6  # white over non-liver pieces
TYPICAL_SLACK = 0.005  # typical window: fat share within half a point of the closest window's
FULL_SLACK = 0.02  # typical window: in-focus measured liver share within this of the best candidate's
AROUND = 3  # typical window: the in-focus measured liver share is also read over this many windows square around it
DARK = 60  # brightest RGB channel under this: black ink
GREEN_OVER_RED = 10  # green over red by more than this: coloured ink (H&E pixels have green under red)
DARK_MAX = 0.002  # share of ink pixels a typical window may hold
TRIES = 50  # typical windows read for the ink check
# Kuettner 2024 Table S14, surface coverage per WSI, % median (Q1, Q3)
KUETTNER = {"mouse 2 wk": (1.6, 0.7, 3.2), "mouse 4 wk": (8.3, 3.9, 10.5), "rat 2 wk": (11.2, 6.4, 19.1),
            "rat 4 wk": (42.0, 38.7, 42.9), "human steatotic": (7.7, 7.3, 8.6)}
WINDOW_COLUMNS = ("slide", "window", "row", "col", "top_l0", "left_l0", "piece", "liver_share", "nonwhite_share",
                  "read", "sharpness_nonwhite", "sharpness_plain", "floor_nonwhite", "floor_plain",
                  "in_focus_nonwhite", "in_focus_plain")
FOCUS_COLUMNS = ("slide", "group", "window_px", "n_windows", "windows_read", "blurred_windows_nonwhite",
                 "blurred_windows_plain", "blurred_pieces_nonwhite", "blurred_pieces_plain",
                 "sharpness_nonwhite_median", "floor_nonwhite", "sharpness_plain_median", "floor_plain",
                 "gold_field_sharpness", "liver_in_focus_pct_nonwhite", "liver_in_focus_pct_plain", "seconds")
COLUMNS = ("slide", "animal_id", "case", "species", "group", "region", "liver_mm2", "in_focus_pct", "fat_pct",
           "macro_pct", "micro_pct", "micro_share_of_fat_pct", "grade_lab", "note_lab", "fat_pct_E", "fat_cell_pct",
           "fat_on_lumen_pct", "lumen_out_pct", "liver_uncovered_pct", "fat_pct_blurred",
           "sharpness_nonwhite_median", "floor_nonwhite", "sharpness_plain_median", "floor_plain",
           "gold_field_sharpness", "n_windows", "windows_read", "blurred_windows", "blurred_pieces", "fat_cutoff", "micro_cutoff",
           "fat_head", "micro_head", "cutoff_source", "gold_field", "gold_covered_pct", "gold_label_fat_pct", "gold_fat_pct",
           "gold_fat_dsc", "gold_fat_pct_E", "gold_macro_of_fat", "gold_label_macro_of_fat", "evaluate_fat_pct",
           "evaluate_fat_dsc", "kuettner_coverage")
CLOSE_COLUMNS = ("slide", "window", "level", "um_per_px", "r0", "c0", "size", "top_l0", "left_l0", "size_l0",
                 "overview_down", "overview_r0", "overview_c0", "overview_size", "fat_pct", "liver_in_focus_share",
                 "sharpness_nonwhite", "around_share", "ink_share", "candidates", "tried")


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


def measures(rgb: np.ndarray, keep: np.ndarray) -> dict[str, float]:
    """Non-white measure (Laplacian variance over keep's interior pixels under WHITE) and plain measure (over all)."""
    lap = laplacian(rgb)
    inner = (keep & (rgb[..., :3].min(-1) < WHITE))[1:-1, 1:-1]
    return {"nonwhite": float(lap[inner].var()) if inner.any() else float("nan"), "plain": float(lap.var())}


def focus_floors(gold: Path) -> dict:
    """Both measures on the gold PNGs and the floors per group; stops when the plain floors miss gold_fields.json."""
    fields = []
    for row in read_tsv(gold / "fields.tsv"):
        if "normal_b" in row["field"]:
            continue
        rgb = np.asarray(Image.open(gold / row["png"]).convert("RGB"))
        value = measures(rgb, np.ones(rgb.shape[:2], bool))
        fields.append({"field": row["field"], "group": row["group"], "slide": row["slide"],
                       "sharpness_tsv": float(row["sharpness"]),
                       **{rule: round(value[rule], 2) for rule in RULES}})
    groups = sorted({f["group"] for f in fields})
    medians = {rule: {g: float(np.median([f[rule] for f in fields if f["group"] == g])) for g in groups}
               for rule in RULES}
    floors = {rule: {g: FOCUS_SHARE * m for g, m in medians[rule].items()} for rule in RULES}
    stored = json.loads((gold / "gold_fields.json").read_text())["focus_floors"]
    off = max(abs(floors["plain"].get(g, np.inf) - v) for g, v in stored.items())
    if set(stored) != set(groups) or off > 1e-6:
        raise SystemExit(f"plain floors {floors['plain']} miss gold_fields.json {stored} (max off {off})")
    print(f"floors: plain reproduces gold_fields.json (max off {off:.2e}); non-white "
          f"{ {g: round(v, 2) for g, v in floors['nonwhite'].items()} }", flush=True)
    return {"floors": floors, "medians": medians, "fields": fields, "focus_share": FOCUS_SHARE, "white": WHITE,
            "gold": str(gold), "gold_fields_json_sha256": sha256(gold / "gold_fields.json"),
            "plain_max_off_vs_gold_fields_json": off,
            "plain_max_off_vs_fields_tsv": max(abs(f["plain"] - f["sharpness_tsv"]) for f in fields)}


def read_liver(path: Path, levels: list) -> dict:
    """A slide's liver mask file; refused when its level or level-0 shape differs from the reader's."""
    with np.load(path) as stored:
        liver = {k: stored[k] for k in ("liver", "labels", "liver_pieces", "level", "level_shape", "level0_shape")}
    if (tuple(liver["level_shape"]) != levels[int(liver["level"])].shape[:2]
            or tuple(liver["level0_shape"]) != levels[0].shape[:2]):
        raise RuntimeError(f"{path.name}: mask shapes {liver['level_shape']}, {liver['level0_shape']} differ from "
                           f"the reader's {levels[int(liver['level'])].shape[:2]}, {levels[0].shape[:2]}")
    return liver


def window_index(start: int, length: int, factor: int, window: int, count: int) -> np.ndarray:
    """Window number of `length` level pixels from `start`, level pixel p at level-0 pixel factor * p."""
    return np.minimum((np.arange(start, start + length) * factor) // window, count - 1)


def focus(level0: object, liver: dict, window: int, floors: dict[str, float]) -> dict:
    """Window grids (liver share, non-white share, both measures, piece) and both rules' flags and blurred pieces."""
    mask, labels = liver["liver"], liver["labels"]
    liver_ids = [int(p) for p in liver["liver_pieces"]]
    factor = pyramid_factor(level0.shape[1], mask.shape[1])
    rows, cols = -(-level0.shape[0] // window), -(-level0.shape[1] // window)
    area = window * window
    grid = {"liver_share": np.zeros((rows, cols), np.float32),
            **{k: np.full((rows, cols), np.nan, np.float32)
               for k in ("nonwhite_share", "sharpness_nonwhite", "sharpness_plain")}}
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
            grid["liver_share"][i, j] = here.sum() / area
            if here.sum() < LIVER_SHARE * area:
                continue
            rgb = np.asarray(level0[r0:r0 + h, c0:c0 + w])[..., :3]
            kept = int((here & (rgb.min(-1) < WHITE)).sum())
            grid["nonwhite_share"][i, j] = kept / area
            if kept < NONWHITE_SHARE * area:
                continue
            value = measures(rgb, here)
            grid["sharpness_nonwhite"][i, j], grid["sharpness_plain"][i, j] = value["nonwhite"], value["plain"]
            ids = on_level(labels, factor, r0, c0, (h, w))
            centre = int(ids[h // 2, w // 2])
            piece[i, j] = centre if centre in liver_ids else np.bincount(ids[here]).argmax()
    read = ~np.isnan(grid["sharpness_nonwhite"])
    touch = grid["liver_share"] > 0
    out = {**grid, "piece": piece, "read": read, "window": window, "factor": factor}
    nearest = distance_transform_edt(~read, return_indices=True)[1] if read.any() else None
    for rule in RULES:
        blurred = read & (grid[f"sharpness_{rule}"] < floors[rule])
        flag = np.full(read.shape, NO_LIVER, np.uint8)
        flag[touch] = (~blurred[nearest[0], nearest[1]])[touch] if nearest is not None else 0
        out[f"blurred_{rule}"] = blurred
        out[f"flag_{rule}"] = flag
        out[f"pieces_{rule}"] = [p for p in liver_ids if (n := int((read & (piece == p)).sum()))
                                 and int((blurred & (piece == p)).sum()) > PIECE_SHARE * n]
    return out


def in_focus(f: dict, rule: str, labels_on: np.ndarray, rows_w: np.ndarray, cols_w: np.ndarray) -> np.ndarray:
    """In focus under one rule on some level: the window flag is 1 and the piece is not blurred."""
    return (f[f"flag_{rule}"][np.ix_(rows_w, cols_w)] == 1) & ~np.isin(labels_on, f[f"pieces_{rule}"])


def focus_rows(slide: str, f: dict, floors: dict) -> list[dict]:
    """focus_windows.tsv rows, one per window touching liver."""
    rows = []
    for i, j in zip(*np.nonzero(f["liver_share"] > 0), strict=True):
        cell = {k: f[k][i, j] for k in ("liver_share", "nonwhite_share", "sharpness_nonwhite", "sharpness_plain")}
        rows.append({"slide": slide, "window": f"{i}_{j}", "row": int(i), "col": int(j),
                     "top_l0": int(i) * f["window"], "left_l0": int(j) * f["window"],
                     "piece": int(f["piece"][i, j]) or "", "read": int(f["read"][i, j]),
                     **{k: "" if np.isnan(v) else round(float(v), 4 if k.endswith("share") else 2)
                        for k, v in cell.items()},
                     **{f"floor_{r}": round(floors[r], 2) for r in RULES},
                     **{f"in_focus_{r}": int(f[f"flag_{r}"][i, j] == 1
                                             and f["piece"][i, j] not in f[f"pieces_{r}"]) for r in RULES}})
    return rows


def focus_summary(slide: str, group: str, f: dict, liver: dict, floors: dict, gold_value: object) -> dict:
    """One slide's focus numbers: windows, blurred windows and pieces, medians, floors, in-focus liver share."""
    mask = liver["liver"]
    rows_w = window_index(0, mask.shape[0], f["factor"], f["window"], f["read"].shape[0])
    cols_w = window_index(0, mask.shape[1], f["factor"], f["window"], f["read"].shape[1])
    row = {"slide": slide, "group": group, "window_px": f["window"], "n_windows": int((f["liver_share"] > 0).sum()),
           "windows_read": int(f["read"].sum()), "gold_field_sharpness": gold_value}
    for rule in RULES:
        values = f[f"sharpness_{rule}"][f["read"]]
        row[f"blurred_windows_{rule}"] = int(f[f"blurred_{rule}"].sum())
        row[f"blurred_pieces_{rule}"] = " ".join(map(str, f[f"pieces_{rule}"]))
        row[f"sharpness_{rule}_median"] = round(float(np.median(values)), 2) if values.size else ""
        row[f"floor_{rule}"] = round(floors[rule], 2)
        kept = in_focus(f, rule, liver["labels"], rows_w, cols_w) & mask
        row[f"liver_in_focus_pct_{rule}"] = pct(kept.sum(), mask.sum())
    return row


def font(fonts: Path, size: int) -> ImageFont.FreeTypeFont:
    """LM Roman 10 at a size."""
    return ImageFont.truetype(str(fonts / "lmroman10-regular.otf"), size)


def sheet(panels: list[np.ndarray], captions: list[str], title: str, fonts: Path) -> Image.Image:
    """Panels side by side under a title, a caption over each, black text on white."""
    size = max(14, panels[0].shape[1] // 45)
    big, small = font(fonts, size), font(fonts, max(12, size * 4 // 5))
    gap, head = size, 3 * size
    lines = title.split("\n")
    top = len(lines) * (size + 6) + gap
    width = sum(p.shape[1] for p in panels) + gap * (len(panels) + 1)
    out = Image.new("RGB", (width, top + head + max(p.shape[0] for p in panels) + gap), "white")
    draw = ImageDraw.Draw(out)
    for k, line in enumerate(lines):
        draw.text((gap, gap // 2 + k * (size + 6)), line, fill="black", font=big)
    x = gap
    for panel, caption in zip(panels, captions, strict=True):
        draw.text((x, top + size // 2), caption, fill="black", font=small)
        out.paste(Image.fromarray(panel.astype(np.uint8)), (x, top + head))
        x += panel.shape[1] + gap
    return out


def overview_index(levels: list) -> int:
    """The coarsest level at least OVERVIEW_PX wide."""
    return max([i for i, lv in enumerate(levels) if lv.shape[1] >= OVERVIEW_PX] or [0])


def overview(levels: list) -> tuple[int, np.ndarray]:
    """The coarsest level at least OVERVIEW_PX wide, as RGB."""
    index = overview_index(levels)
    return index, np.asarray(levels[index])[..., :3]


def on_overview(a: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """A mask-level array on a finer or coarser level of `shape`; a coarser pixel q takes the mask pixel at k * q."""
    k = pyramid_factor(a.shape[1], shape[1])
    if k >= 2:
        rows = (np.arange(shape[0]) * k).clip(0, a.shape[0] - 1)
        cols = (np.arange(shape[1]) * k).clip(0, a.shape[1] - 1)
        return a[np.ix_(rows, cols)]
    return on_level(a, pyramid_factor(shape[1], a.shape[1]), 0, 0, shape)


def veiled(rgb: np.ndarray, liver_on: np.ndarray, labels_on: np.ndarray, focused: np.ndarray | None) -> np.ndarray:
    """An overview with non-liver pieces faded white and liver outside `focused` under the grey veil."""
    out = rgb.astype(np.float32)
    other = (labels_on > 0) & ~liver_on
    out[other] = (1 - FADE) * out[other] + FADE * 255
    if focused is not None:
        veil = liver_on & ~focused
        out[veil] = (1 - VEIL_ALPHA) * out[veil] + VEIL_ALPHA * VEIL
    return out


def numbered(image: Image.Image, labels_on: np.ndarray, liver_ids: list[int], origin: tuple[int, int],
             fonts: Path) -> None:
    """Liver piece numbers at their centres, drawn on the first panel."""
    draw = ImageDraw.Draw(image)
    size = max(16, labels_on.shape[1] // 40)
    for p in liver_ids:
        if (labels_on == p).any():
            r, c = center_of_mass(labels_on == p)
            draw.text((origin[0] + int(c), origin[1] + int(r)), str(p), fill="black", font=font(fonts, size),
                      stroke_width=2, stroke_fill="white")


def overview_grids(levels: list, liver: dict, f: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, list, list]:
    """Overview RGB, liver and labels on it, and the window rows and columns of its pixels."""
    rgb = overview(levels)[1]
    liver_on = on_overview(liver["liver"], rgb.shape[:2])
    labels_on = on_overview(liver["labels"], rgb.shape[:2])
    down = pyramid_factor(levels[0].shape[1], rgb.shape[1])
    rows_w = window_index(0, rgb.shape[0], down, f["window"], f["read"].shape[0])
    cols_w = window_index(0, rgb.shape[1], down, f["window"], f["read"].shape[1])
    return rgb, liver_on, labels_on, rows_w, cols_w


def focus_slide(job: dict) -> dict:
    """One slide's focus windows, summary row and picture (--focus-only)."""
    start = time.time()
    name, car, group = job["slide"], job["car"], job["group"]
    info, levels = open_slide(job["slides"] / car["file"])
    liver = read_liver(job["liver"] / f"{name}_liver.npz", levels)
    window = round(WINDOW_UM / info.pixel_size_um)
    floors = {rule: job["floors"][rule][group] for rule in RULES}
    f = focus(levels[0], liver, window, floors)
    summary = focus_summary(name, group, f, liver, floors, job["gold_value"])
    rgb, liver_on, labels_on, rows_w, cols_w = overview_grids(levels, liver, f)
    panels = [veiled(rgb, liver_on, labels_on, None)]
    panels += [veiled(rgb, liver_on, labels_on, in_focus(f, rule, labels_on, rows_w, cols_w)) for rule in RULES]
    captions = ["plain H&E, liver pieces numbered", "grey veil: blurred under the non-white rule (the readout's)",
                "grey veil: blurred under the plain rule"]
    title = (f"{name} ({group}): {summary['windows_read']} of {summary['n_windows']} windows of {WINDOW_UM:.0f} um read\n"
             + "; ".join(f"{rule}: floor {summary[f'floor_{rule}']}, median {summary[f'sharpness_{rule}_median']}, "
                         f"blurred windows {summary[f'blurred_windows_{rule}']}, "
                         f"pieces [{summary[f'blurred_pieces_{rule}']}], "
                         f"liver in focus {summary[f'liver_in_focus_pct_{rule}']} %" for rule in RULES)
             + f"\ngold field (plain): {job['gold_value'] or 'none'}; non-liver pieces faded white")
    image = sheet(panels, captions, title, job["fonts"])
    gap = max(14, rgb.shape[1] // 45)
    numbered(image, labels_on, [int(p) for p in liver["liver_pieces"]],
             (gap, image.height - rgb.shape[0] - gap), job["fonts"])
    image.save(job["out"] / "pictures" / f"{name}_focus.png", optimize=True)
    summary["seconds"] = round(time.time() - start, 1)
    print(f"{name}: {summary}", flush=True)
    return {"summary": summary, "windows": focus_rows(name, f, floors)}


def block_sums(mask: np.ndarray, step: int, top: int, left: int, offset: int = 0) -> tuple[np.ndarray, int, int]:
    """True pixels of a map-grid mask per block of step level pixels (block q from level pixel q * step - offset)."""
    # with the first block's row and column
    pr, pc = (top + offset) % step, (left + offset) % step
    h, w = -(-(mask.shape[0] + pr) // step), -(-(mask.shape[1] + pc) // step)
    out = np.zeros((h, w), np.int64)
    band = np.zeros((step, w * step), bool)
    for i in range(h):
        r0, r1 = max(i * step - pr, 0), min((i + 1) * step - pr, mask.shape[0])
        band[:] = False
        band[r0 + pr - i * step:r1 + pr - i * step, pc:pc + mask.shape[1]] = mask[r0:r1]
        out[i] = band.reshape(step, w, step).sum(axis=(0, 2))
    return out, (top + offset) // step, (left + offset) // step


def placed(sums: tuple[np.ndarray, int, int], shape: tuple[int, int]) -> np.ndarray:
    """Block sums placed on a grid of `shape`, clipped at its edges."""
    values, fr, fc = sums
    out = np.zeros(shape, values.dtype)
    r0, c0 = max(fr, 0), max(fc, 0)
    r1, c1 = min(fr + values.shape[0], shape[0]), min(fc + values.shape[1], shape[1])
    if r1 > r0 and c1 > c0:
        out[r0:r1, c0:c1] = values[r0 - fr:r1 - fr, c0 - fc:c1 - fc]
    return out


def box(a: np.ndarray, top: int, left: int, r0: int, c0: int, size: int, fill: int) -> np.ndarray:
    """A size x size box of a map-grid array at level pixel (r0, c0), filled outside the frame."""
    out = np.full((size, size), fill, a.dtype)
    rs, cs = r0 - top, c0 - left
    a0, b0 = max(rs, 0), max(cs, 0)
    a1, b1 = min(rs + size, a.shape[0]), min(cs + size, a.shape[1])
    if a1 > a0 and b1 > b0:
        out[a0 - rs:a1 - rs, b0 - cs:b1 - cs] = a[a0:a1, b0:b1]
    return out


def laid_on(rgb: np.ndarray, classes: np.ndarray) -> np.ndarray:
    """The H&E with macro and micro as translucent areas (round4/render.py), classes cut to the H&E read."""
    out = rgb.astype(np.float32).copy()
    classes = classes[:rgb.shape[0], :rgb.shape[1]]
    for value, colour in ((MACRO, BLUE), (MICRO, ORANGE)):
        hit = classes == value
        out[hit] = (1 - ALPHA) * out[hit] + ALPHA * colour
    return out


def dsc(a: np.ndarray, b: np.ndarray) -> float | str:
    """Dice of two boolean arrays, empty where both are empty."""
    total = int(a.sum() + b.sum())
    return round(2 * int((a & b).sum()) / total, 3) if total else ""


def blocked_max(mask: np.ndarray, size: int) -> np.ndarray:
    """Square maximum filter of `size` px in BLOCK px blocks overlapping by half the size."""
    out = np.zeros_like(mask)
    pad = size // 2
    for r0 in range(0, mask.shape[0], BLOCK):
        for c0 in range(0, mask.shape[1], BLOCK):
            r1, c1 = min(r0 + BLOCK, mask.shape[0]), min(c0 + BLOCK, mask.shape[1])
            er0, ec0 = max(r0 - pad, 0), max(c0 - pad, 0)
            part = maximum_filter(mask[er0:min(r1 + pad, mask.shape[0]), ec0:min(c1 + pad, mask.shape[1])], size)
            out[r0:r1, c0:c1] = part[r0 - er0:r1 - er0, c0 - ec0:c1 - ec0]
    return out


def read_map(path: Path) -> tuple[np.ndarray, np.ndarray, dict]:
    """A predict_slide_patches.py slide map: mean, count and meta."""
    with np.load(path) as stored:
        return stored["mean"], stored["count"], json.loads(str(stored["meta"]))


def gold_field_box(job: dict, lf: int) -> dict | None:
    """The slide's gold field on the map level (r0, c0, size) with its macro and micro labels, for the close-up."""
    # the labels on level 0 and on the map level
    field = job["gold_field"]
    if field is None:
        return None
    with np.load(job["round4"] / "labels" / f"{field['field']}.npz") as stored:
        shape = tuple(int(v) for v in stored["shape"])
        lab = {c: np.unpackbits(stored[c], count=shape[0] * shape[1]).reshape(shape).astype(bool)
               for c in ("macro", "micro")}
    label = np.where(lab["micro"], MICRO, np.where(lab["macro"], MACRO, NONE))[::lf, ::lf]
    return {"field": field["field"], "r0": int(field["top_l0"]) // lf, "c0": int(field["left_l0"]) // lf,
            "size": int(field["size_px_l0"]) // lf, "lab": lab, "label": label}


def gold_check(job: dict, fat_e: np.ndarray, fat_d: np.ndarray, micro_hit: np.ndarray, covered: np.ndarray,
               top: int, left: int, lf: int) -> tuple[dict, dict | None]:
    """Gold-field columns over the whole 1320 px level-0 field, and the field's boxes for the close-up."""
    # each map pixel doubled, no measured mask, with the field's tile cover
    gold = gold_field_box(job, lf)
    if gold is None:
        return {}, None
    field, lab, r0, c0, size = job["gold_field"], gold["lab"], gold["r0"], gold["c0"], gold["size"]
    up = {k: np.repeat(np.repeat(box(a, top, left, r0, c0, size, 0), lf, 0), lf, 1)
          for k, a in (("E", fat_e), ("D", fat_d), ("micro", micro_hit))}
    lab_fat = lab["macro"] | lab["micro"]
    area = lab_fat.size
    old = job["evaluate"] or {}
    row = {"gold_field": field["field"],
           "gold_covered_pct": pct(box(covered, top, left, r0, c0, size, False).sum(), size * size),
           "gold_label_fat_pct": pct(lab_fat.sum(), area),
           "gold_fat_pct": pct(up["D"].sum(), area), "gold_fat_dsc": dsc(lab_fat, up["D"]),
           "gold_fat_pct_E": pct(up["E"].sum(), area),
           "gold_macro_of_fat": pct((up["D"] & ~up["micro"]).sum(), up["D"].sum()),
           "gold_label_macro_of_fat": pct(lab["macro"].sum(), lab_fat.sum()),
           "evaluate_fat_pct": old.get("model_fat_pct", ""), "evaluate_fat_dsc": old.get("fat_dsc", "")}
    return row, gold


def window_sharpness(sharp: np.ndarray, fr: int, fc: int, shape: tuple[int, int], wstep: int, lf: int,
                     window: int) -> np.ndarray:
    """The focus grid's non-white measure at the centre of each close-up window (block q from level pixel q * wstep)."""
    rows = np.minimum(((fr + np.arange(shape[0])) * wstep + wstep // 2) * lf // window, sharp.shape[0] - 1)
    cols = np.minimum(((fc + np.arange(shape[1])) * wstep + wstep // 2) * lf // window, sharp.shape[1] - 1)
    return sharp[np.ix_(rows, cols)]


def typical_window(level: object, ratio: np.ndarray, target: float, share: np.ndarray, sharp: np.ndarray, fr: int,
                   fc: int, wstep: int) -> tuple[tuple[int, int], dict]:
    """The typical close-up window by the rule of the module docstring, with its share, candidates, tries and ink."""
    # the share is the surround share, the ink the ink share
    gap = np.abs(ratio - target)
    near = gap <= np.nanmin(gap) + TYPICAL_SLACK
    best = float(share[near].max())
    near &= share >= best - FULL_SLACK
    around = uniform_filter(share.astype(np.float64), AROUND, mode="constant", cval=0.0)
    best_around = float(around[near].max())
    pool = np.argwhere(near & (around >= best_around - FULL_SLACK))
    values = sharp[pool[:, 0], pool[:, 1]]
    middle = float(np.nanmedian(values)) if np.isfinite(values).any() else 0.0
    order = np.argsort(np.where(np.isfinite(values), np.abs(values - middle), np.inf), kind="stable")
    chosen, least, tried = None, None, 0
    for k in order[:TRIES]:
        tried += 1
        i, j = (int(v) for v in pool[k])
        r0, c0 = (fr + i) * wstep, (fc + j) * wstep
        rgb = np.asarray(level[r0:r0 + wstep, c0:c0 + wstep])[..., :3].astype(np.int16)
        ink = float(((rgb.max(-1) < DARK) | (rgb[..., 1] - rgb[..., 0] > GREEN_OVER_RED)).mean())
        if least is None or ink < least[1]:
            least = ((i, j), ink)
        if ink <= DARK_MAX:
            chosen = ((i, j), ink)
            break
    (i, j), ink = chosen or least
    return (i, j), {"around_share": round(float(around[i, j]), 4), "candidates": len(pool), "tried": tried,
                    "ink_share": round(ink, 4)}


def close_ups(name: str, level: object, cls: np.ndarray, focused: np.ndarray, sharp: np.ndarray, top: int, left: int,
              lf: int, window: int, um: float, target: float, down: int, gold: dict | None) -> tuple[list, list, list]:
    """Close-up panels and captions (typical and most-fat window, the gold field) and close_windows.tsv rows."""
    wstep = window // lf
    base = cls != CALL_NOT_MEASURED
    fat = (cls == MACRO) | (cls == MICRO)
    base_w, fr, fc = block_sums(base, wstep, top, left)
    fat_w = block_sums(fat, wstep, top, left)[0]
    sure_w = block_sums(base & focused, wstep, top, left)[0]
    ok = base_w >= LIVER_SHARE * wstep * wstep
    pics, caps, rows = [], [], []
    if ok.any():
        ratio = np.where(ok, fat_w / np.maximum(base_w, 1), np.nan)
        share = sure_w / (wstep * wstep)
        sharp_w = window_sharpness(sharp, fr, fc, ratio.shape, wstep, lf, window)
        typical, info = typical_window(level, ratio, target, share, sharp_w, fr, fc, wstep)
        fattest = tuple(int(v) for v in np.unravel_index(np.nanargmax(ratio), ratio.shape))
        for label, (i, j), extra in (("typical", typical, info), ("most fat", fattest, {})):
            r0, c0 = (fr + i) * wstep, (fc + j) * wstep
            plain = np.asarray(level[r0:r0 + wstep, c0:c0 + wstep])[..., :3]
            pics.append([plain, laid_on(plain, box(cls, top, left, r0, c0, wstep, CALL_NOT_MEASURED))])
            caps.append([f"{label} window, fat {100 * ratio[i, j]:.1f} %", "whole-slide classes"])
            sharpness = float(sharp_w[i, j])
            rows.append({"slide": name, "window": label, "um_per_px": um, "r0": r0, "c0": c0, "size": wstep,
                         "top_l0": r0 * lf, "left_l0": c0 * lf, "size_l0": wstep * lf, "overview_down": down,
                         "overview_r0": r0 // down, "overview_c0": c0 // down, "overview_size": max(1, wstep // down),
                         "fat_pct": round(100 * float(ratio[i, j]), 2),
                         "liver_in_focus_share": round(float(share[i, j]), 4),
                         "sharpness_nonwhite": "" if np.isnan(sharpness) else round(sharpness, 2), **extra})
    if gold:
        r0, c0, size = gold["r0"], gold["c0"], gold["size"]
        plain = np.asarray(level[r0:r0 + size, c0:c0 + size])[..., :3]
        pics.append([plain, laid_on(plain, gold["label"]), laid_on(plain, box(cls, top, left, r0, c0, size,
                                                                               CALL_NOT_MEASURED))])
        caps.append([f"gold field {gold['field']}", "hand label", "whole-slide classes"])
    return pics, caps, rows


def save_close(name: str, pics: list, caps: list, fonts: Path, path: Path) -> None:
    """The close-up parts one under the other in one picture."""
    if not pics:
        return
    parts = [sheet(p, c, name if k == 0 else "", fonts) for k, (p, c) in enumerate(zip(pics, caps, strict=True))]
    close = Image.new("RGB", (max(p.width for p in parts), sum(p.height for p in parts)), "white")
    y = 0
    for part in parts:
        close.paste(part, (0, y))
        y += part.height
    close.save(path, optimize=True)


def close_slide(job: dict) -> dict:
    """One slide's close-ups redrawn from a full run's class file (--close-from)."""
    start = time.time()
    name, car = job["slide"], job["car"]
    with np.load(job["readout"] / f"{name}_steatosis.npz") as stored:
        cls, flag, sharp = stored["class_D"], stored["focus"], stored["sharpness_nonwhite"]
        meta = json.loads(str(stored["meta"]))
    _, levels = open_slide(job["slides"] / car["file"])
    liver = read_liver(job["liver"] / f"{name}_liver.npz", levels)
    level = levels[meta["level"]]
    (top, left), shape, window = meta["origin_level_rc"], cls.shape, meta["window_px"]
    lf = pyramid_factor(levels[0].shape[1], level.shape[1])
    labels_map = on_level(liver["labels"], pyramid_factor(level.shape[1], liver["liver"].shape[1]), top, left, shape)
    f = {"flag_nonwhite": flag, "pieces_nonwhite": meta["blurred_pieces"]["nonwhite"]}
    focused = in_focus(f, "nonwhite", labels_map, window_index(top, shape[0], lf, window, flag.shape[0]),
                       window_index(left, shape[1], lf, window, flag.shape[1]))
    base, fat = cls != CALL_NOT_MEASURED, (cls == MACRO) | (cls == MICRO)
    fat_pct = pct(int(fat.sum()), int(base.sum()))
    if fat_pct != job["fat_pct"]:
        raise RuntimeError(f"{name}: fat {fat_pct} % from the class file, {job['fat_pct']} % in the run")
    down = pyramid_factor(level.shape[1], levels[overview_index(levels)].shape[1])
    pics, caps, rows = close_ups(name, level, cls, focused, sharp, top, left, lf, window, meta["um_per_px"],
                                 (fat_pct or 0) / 100, down, gold_field_box(job, lf))
    for row in rows:
        row["level"] = meta["level"]
    save_close(name, pics, caps, job["fonts"], job["out"] / "pictures" / f"{name}_close.png")
    said = []
    for r in rows:
        text = f"{r['window']} at l0 {r['top_l0']}, {r['left_l0']}: fat {r['fat_pct']} %, in focus {r['liver_in_focus_share']}"
        if r["window"] == "typical":
            text += f", ink {r['ink_share']}, {r['candidates']} candidates, {r['tried']} read"
        said.append(text)
    print(f"{name}: {'; '.join(said)}; {time.time() - start:.0f} s", flush=True)
    return {"close": rows}


def one_slide(job: dict) -> dict:
    """One slide's classes, readout rows, class file and pictures."""
    start = time.time()
    name, car, group, out = job["slide"], job["car"], job["group"], job["out"]
    fat_mean, count, fmeta = read_map(job["fat"] / f"{name}_patch_slide.npz")
    micro_mean, micro_count, mmeta = read_map(job["micro"] / f"{name}_patch_slide.npz")
    for key in ("slide", "level", "um_per_px", "origin_level_rc"):
        if fmeta[key] != mmeta[key]:
            raise RuntimeError(f"{name}: maps differ in {key}: {fmeta[key]} vs {mmeta[key]}")
    if fat_mean.shape != micro_mean.shape or not np.array_equal(count, micro_count):
        raise RuntimeError(f"{name}: maps differ in shape or count")
    del micro_count
    info, levels = open_slide(job["slides"] / car["file"])
    liver = read_liver(job["liver"] / f"{name}_liver.npz", levels)
    level = levels[fmeta["level"]]
    um, (top, left), shape = fmeta["um_per_px"], fmeta["origin_level_rc"], fat_mean.shape
    fcut, mcut, source = job["cutoffs"] if job["cutoffs"] else (fmeta["cutoff"], mmeta["cutoff"], "map")
    lf = pyramid_factor(levels[0].shape[1], level.shape[1])
    radius = round(NECROSIS_RADIUS_UM / um)
    window = round(WINDOW_UM / info.pixel_size_um)
    floors = {rule: job["floors"][rule][group] for rule in RULES}

    # calls on the map grid
    covered = count > 0
    del count
    fat_e = snapped(np.nan_to_num(fat_mean, nan=0.0), level, (top, left), radius) >= fcut
    fat_d = fat_mean >= fcut
    del fat_mean
    micro_hit = micro_mean >= mcut
    del micro_mean
    gold_row, gold_box = gold_check(job, fat_e, fat_d, micro_hit, covered, top, left, lf)

    # measured liver and focus on the map grid
    to_map = pyramid_factor(level.shape[1], liver["liver"].shape[1])
    labels_map = on_level(liver["labels"], to_map, top, left, shape)
    liver_map = on_level(liver["liver"], to_map, top, left, shape)
    lumen, lumen_um, _ = slide_lumen(job["slides"] / car["file"])
    lumen_map = on_level(lumen, pyramid_factor(level.shape[1], lumen.shape[1]), top, left, shape)
    on_liver = covered & liver_map
    liver_whole = int(liver["liver"].sum()) * to_map ** 2  # the whole mask's liver in map pixels
    measured = on_liver & ~(lumen_map & ~fat_d)
    f = focus(levels[0], liver, window, floors)
    rows_w = window_index(top, shape[0], lf, window, f["read"].shape[0])
    cols_w = window_index(left, shape[1], lf, window, f["read"].shape[1])
    focused = in_focus(f, "nonwhite", labels_map, rows_w, cols_w)
    base = measured
    fat = fat_d & base
    micro = fat & micro_hit
    n_base, n_fat, n_micro = int(base.sum()), int(fat.sum()), int(micro.sum())
    blurred = measured & ~focused
    near = blocked_max(fat_d, 2 * round(CELL_UM / um) + 1)

    animal = job["animal"]
    common = {"slide": name, "animal_id": animal["animal_id"], "case": animal["case"], "species": car["species"],
              "group": group, "grade_lab": animal["grade_lab"], "note_lab": animal["note_lab"]}
    mm2 = (um / 1000) ** 2
    summary = focus_summary(name, group, f, liver, floors, job["gold_value"])
    kq = KUETTNER.get(group)
    row = {**common, "region": "all", "liver_mm2": round(int(measured.sum()) * mm2, 3),
           "in_focus_pct": pct((measured & focused).sum(), measured.sum()), "fat_pct": pct(n_fat, n_base),
           "macro_pct": pct(n_fat - n_micro, n_base), "micro_pct": pct(n_micro, n_base),
           "micro_share_of_fat_pct": pct(n_micro, n_fat), "fat_pct_E": pct((fat_e & base).sum(), n_base),
           "fat_cell_pct": pct((near & base).sum(), n_base),
           "fat_on_lumen_pct": pct((fat & lumen_map).sum(), n_fat),
           "lumen_out_pct": pct((on_liver & lumen_map & ~fat_d).sum(), on_liver.sum()),
           "liver_uncovered_pct": pct(max(liver_whole - int(on_liver.sum()), 0), liver_whole),
           "fat_pct_blurred": pct((fat_d & blurred).sum(), blurred.sum()),
           "sharpness_nonwhite_median": summary["sharpness_nonwhite_median"],
           "floor_nonwhite": summary["floor_nonwhite"], "sharpness_plain_median": summary["sharpness_plain_median"],
           "floor_plain": summary["floor_plain"], "gold_field_sharpness": job["gold_value"],
           "n_windows": summary["n_windows"], "windows_read": summary["windows_read"], "blurred_windows": summary["blurred_windows_nonwhite"],
           "blurred_pieces": summary["blurred_pieces_nonwhite"], "fat_cutoff": fcut, "micro_cutoff": mcut,
           "fat_head": fmeta["head"], "micro_head": mmeta["head"], "cutoff_source": source, **gold_row,
           "kuettner_coverage": f"{kq[0]} ({kq[1]} to {kq[2]})" if kq else ""}
    del near, lumen_map, on_liver
    top_id = int(liver["labels"].max()) + 1
    counts = {k: np.bincount(labels_map[m], minlength=top_id)
              for k, m in (("measured", measured), ("base", measured & focused), ("fat", fat), ("micro", micro))}
    regions = [{**common, "region": p, "liver_mm2": round(int(counts["measured"][p]) * mm2, 3),
                "in_focus_pct": pct(counts["base"][p], counts["measured"][p]),
                "fat_pct": pct(counts["fat"][p], counts["measured"][p]),
                "macro_pct": pct(counts["fat"][p] - counts["micro"][p], counts["measured"][p]),
                "micro_pct": pct(counts["micro"][p], counts["measured"][p]),
                "micro_share_of_fat_pct": pct(counts["micro"][p], counts["fat"][p])}
               for p in (int(q) for q in liver["liver_pieces"])]

    # class file
    classes = {}
    for code, call in (("E", fat_e), ("D", fat_d)):
        cls = np.full(shape, CALL_NOT_MEASURED, np.uint8)
        cls[measured] = NONE
        hit = measured & call
        cls[hit] = MACRO
        hit &= micro_hit
        cls[hit] = MICRO
        classes[code] = cls
    del fat_d, micro_hit, hit, cls
    meta = {"slide": name, "animal": animal["animal_id"], "group": group, "fat_cutoff": fcut, "micro_cutoff": mcut,
            "cutoff_source": source, "main_call": "D",
            "fat_head": fmeta["head"], "micro_head": mmeta["head"], "level": fmeta["level"], "um_per_px": um,
            "origin_level_rc": [top, left], "radius_px": radius, "focus_grid_origin_l0": [0, 0],
            "window_px": window, "floors": floors, "lumen_um": lumen_um,
            "blurred_pieces": {rule: f[f"pieces_{rule}"] for rule in RULES},
            "maps": {"fat": {"written": fmeta["written"], "code": fmeta["code"]},
                     "micro_in_fat": {"written": mmeta["written"], "code": mmeta["code"]}},
            "liver": str(job["liver"] / f"{name}_liver.npz")}
    np.savez_compressed(out / f"{name}_steatosis.npz", class_E=classes["E"], class_D=classes["D"],
                        focus=f["flag_nonwhite"], sharpness_nonwhite=f["sharpness_nonwhite"],
                        sharpness_plain=f["sharpness_plain"], meta=json.dumps(meta))

    # overview: plain | classes by the larger fat type, opacity by fat share, veil, fade
    rgb, liver_on, labels_on, ow, oc = overview_grids(levels, liver, f)
    step = pyramid_factor(level.shape[1], rgb.shape[1])
    cls = classes["D"]
    sums = {k: placed(block_sums(m, step, top, left, step // 2), rgb.shape[:2])
            for k, m in (("measured", cls != CALL_NOT_MEASURED), ("macro", cls == MACRO), ("micro", cls == MICRO))}
    share = (sums["macro"] + sums["micro"]) / np.maximum(sums["measured"], 1)
    alpha = (np.minimum(ALPHA, ALPHA * share / ALPHA_AT))[..., None]
    colour = np.where((sums["macro"] >= sums["micro"])[..., None], BLUE, ORANGE)
    right = (1 - alpha) * rgb + alpha * colour
    right = veiled(right, liver_on, labels_on, in_focus(f, "nonwhite", labels_on, ow, oc))
    shown = [t for t, s in (("macro (blue)", sums["macro"]), ("micro (orange)", sums["micro"])) if s.any()]
    title = (f"{name} ({group}), lab grade: {animal['grade_lab'] or 'none'}\n"
             f"fat {row['fat_pct']} %, macro {row['macro_pct']} %, micro {row['micro_pct']} % of measured "
             f"liver; in focus {row['in_focus_pct']} % (flag)")
    caption = ", ".join(shown + ["blurred liver (flag) under grey veil", "non-liver faded"])
    (out / "pictures").mkdir(exist_ok=True)
    sheet([veiled(rgb, liver_on, labels_on, None), right], ["plain H&E", caption], title,
          job["fonts"]).save(out / "pictures" / f"{name}_overview.png", optimize=True)

    # close-ups: typical and most-fat window on the map level, and the gold field
    pics, caps, close = close_ups(name, level, cls, focused, f["sharpness_nonwhite"], top, left, lf, window, um,
                                  (row["fat_pct"] or 0) / 100, step, gold_box)
    for r in close:
        r["level"] = fmeta["level"]
    save_close(name, pics, caps, job["fonts"], out / "pictures" / f"{name}_close.png")

    print(f"{name}: fat {row['fat_pct']} % (E {row['fat_pct_E']}), macro {row['macro_pct']}, micro "
          f"{row['micro_pct']}, in focus {row['in_focus_pct']} %, {time.time() - start:.0f} s", flush=True)
    return {"rows": [row, *regions], "summary": summary, "windows": focus_rows(name, f, floors), "close": close,
            "maps": meta["maps"], "heads": {"fat": fmeta["inputs"]["heads"], "micro_in_fat": mmeta["inputs"]["heads"]}}


def close_redraw(args: argparse.Namespace) -> None:
    """--close-from: every slide's close-ups and close_windows.tsv from a full run's class files, and close.json."""
    readout = args.close_from
    runs = {r["slide"]: r for r in read_tsv(readout / "steatosis_slides.tsv") if r["region"] == "all"}
    names = args.names or sorted(runs)
    cars = {n: read_sidecar(args.slides, n) for n in names}
    missing = [str(f) for n in names for f in (readout / f"{n}_steatosis.npz", args.liver / f"{n}_liver.npz")
               if not f.exists()] + [n for n in names if n not in runs]
    if missing:
        raise SystemExit(f"missing inputs: {missing}")
    (args.out / "pictures").mkdir(parents=True, exist_ok=True)
    started = datetime.now(UTC).isoformat(timespec="seconds")
    gold_fields = {}
    for row in read_tsv(args.round4 / "gold" / "fields.tsv"):
        gold_fields.setdefault(row["slide"], row)
    jobs = [{"slide": n, "car": cars[n], "slides": args.slides, "liver": args.liver, "readout": readout,
             "round4": args.round4, "gold_field": gold_fields.get(n), "out": args.out, "fonts": args.round4 / "fonts",
             "fat_pct": float(runs[n]["fat_pct"]) if runs[n]["fat_pct"] else ""} for n in names]
    done, failed = [], {}
    with ProcessPoolExecutor(max(1, min(args.workers, len(jobs))), mp_context=get_context("spawn")) as pool:
        futures = {job["slide"]: pool.submit(close_slide, job) for job in jobs}
        for name, future in futures.items():
            try:
                done.append(future.result())
            except Exception as error:  # noqa: BLE001
                failed[name] = f"{type(error).__name__}: {error}"
                print(f"{name}: FAILED\n{''.join(traceback.format_exception(error))}", file=sys.stderr, flush=True)
    write_tsv(args.out / "close_windows.tsv", CLOSE_COLUMNS, [r for d in done for r in d["close"]])
    record = {"written": datetime.now(UTC).isoformat(timespec="seconds"), "started": started,
              "code": code_version(Path(necrosis_slides.__file__)), "script": str(Path(__file__).resolve()),
              "script_sha256": sha256(Path(__file__)), "readout": str(readout),
              "readout_json_sha256": sha256(readout / "steatosis_slides.json"),
              "rule": {"window_um": WINDOW_UM, "liver_share": LIVER_SHARE, "typical_slack": TYPICAL_SLACK,
                       "full_slack": FULL_SLACK, "dark": DARK, "dark_max": DARK_MAX, "tries": TRIES,
                       "text": __doc__.split("Close-ups: ")[1].split("\n--close-from")[0].replace("\n", " ")},
              "slides": len(done), "failed": failed}
    (args.out / "close.json").write_text(json.dumps(record, indent=1) + "\n")
    if failed:
        (args.out / "failed.json").write_text(json.dumps(failed, indent=1) + "\n")
        raise SystemExit(f"{len(failed)} slides failed: {sorted(failed)}")
    print(f"=== close-ups of {len(done)} slides written to {args.out} ===", flush=True)


def main() -> None:
    """Floors from the gold fields, then the focus check or the full readout per slide, then the tables and record."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--focus-only", action="store_true", help="focus floors, windows and pictures only")
    parser.add_argument("--names", nargs="*", default=None, help="slides; default every liver mask in --liver")
    parser.add_argument("--slides", type=Path, required=True, help="H&E slides with their sidecars")
    parser.add_argument("--liver", type=Path, required=True, help="liver masks <slide>_liver.npz")
    parser.add_argument("--gold", type=Path, required=True, help="the steatosis gold run (fields.tsv, images)")
    parser.add_argument("--fat", type=Path, help="fat maps <slide>_patch_slide.npz")
    parser.add_argument("--micro", type=Path, help="micro-in-fat maps <slide>_patch_slide.npz")
    parser.add_argument("--round4", type=Path, required=True, help="round 4 run: gold/, labels/, fields.tsv, fonts/")
    parser.add_argument("--animals", type=Path, help="animals.tsv with the lab grades")
    parser.add_argument("--cutoffs", type=Path, help="steatosis_cutoffs.py summary.json")
    parser.add_argument("--option", choices=("shared", "species"), default="shared")
    parser.add_argument("--close-from", type=Path, help="a full run's out folder: redraw only its close-ups")
    parser.add_argument("--out", type=Path, required=True, help="a new or empty folder")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"{args.out} is not empty; give a new --out")
    if args.close_from:
        close_redraw(args)
        return
    if not args.focus_only and not (args.fat and args.micro and args.animals):
        raise SystemExit("the full readout needs --fat, --micro and --animals")
    names = args.names or sorted(p.name.removesuffix("_liver.npz") for p in args.liver.glob("*_liver.npz"))
    cars = {n: read_sidecar(args.slides, n) for n in names}
    groups = {n: group_of(c) for n, c in cars.items()}
    missing = [n for n in names if not (args.liver / f"{n}_liver.npz").exists()]
    if not args.focus_only:
        missing += [str(d / f"{n}_patch_slide.npz") for n in names for d in (args.fat, args.micro)
                    if not (d / f"{n}_patch_slide.npz").exists()]
    if missing:
        raise SystemExit(f"missing inputs: {missing}")
    (args.out / "pictures").mkdir(parents=True, exist_ok=True)

    started = datetime.now(UTC).isoformat(timespec="seconds")
    floors = focus_floors(args.gold)
    (args.out / "focus_floors.json").write_text(json.dumps(floors, indent=1) + "\n")
    lost = sorted({g for g in groups.values() if g not in floors["floors"]["nonwhite"]})
    if lost:
        raise SystemExit(f"no focus floor for {lost}")
    gold_value = {}
    for row in read_tsv(args.gold / "fields.tsv"):
        gold_value.setdefault(row["slide"], float(row["sharpness"]))
    jobs = [{"slide": n, "car": cars[n], "group": groups[n], "slides": args.slides, "liver": args.liver,
             "floors": floors["floors"], "gold_value": gold_value.get(n, ""), "out": args.out,
             "fonts": args.round4 / "fonts"} for n in names]
    if not args.focus_only:
        animals = {join_key(r["animal_id"]): r for r in read_tsv(args.animals)}
        lost = [n for n in names if join_key(cars[n]["animal_id"]) not in animals]
        if lost:
            raise SystemExit(f"no animals.tsv row for {lost}")
        gold_fields, evaluated = {}, {r["field"]: r for r in read_tsv(args.round4 / "fields.tsv")}
        for row in read_tsv(args.round4 / "gold" / "fields.tsv"):
            gold_fields.setdefault(row["slide"], row)
        chosen = json.loads(args.cutoffs.read_text()) if args.cutoffs else None
        for job in jobs:
            field = gold_fields.get(job["slide"])
            job["cutoffs"] = None
            if chosen:
                pairs = chosen[args.option]["cutoffs_on_all"]
                key = job["car"]["species"] if args.option == "species" and job["car"]["species"] in pairs else None
                pair = pairs[key] if key else chosen["shared"]["cutoffs_on_all"]["all"]
                job["cutoffs"] = (pair["fat"], pair["micro"], f"{args.option}:{key}" if key else "shared:all")
            job |= {"fat": args.fat, "micro": args.micro, "round4": args.round4, "gold_field": field,
                    "evaluate": evaluated.get(field["field"]) if field else None,
                    "animal": animals[join_key(job["car"]["animal_id"])]}

    work = focus_slide if args.focus_only else one_slide
    done, failed = [], {}
    with ProcessPoolExecutor(max(1, min(args.workers, len(jobs))), mp_context=get_context("spawn")) as pool:
        futures = {job["slide"]: pool.submit(work, job) for job in jobs}
        for name, future in futures.items():
            try:
                done.append(future.result())
            except Exception as error:  # noqa: BLE001
                failed[name] = f"{type(error).__name__}: {error}"
                print(f"{name}: FAILED\n{''.join(traceback.format_exception(error))}", file=sys.stderr, flush=True)
    write_tsv(args.out / "focus_windows.tsv", WINDOW_COLUMNS, [w for d in done for w in d["windows"]])
    write_tsv(args.out / "focus_slides.tsv", FOCUS_COLUMNS, [d["summary"] for d in done])
    if failed:
        (args.out / "failed.json").write_text(json.dumps(failed, indent=1) + "\n")
    if args.focus_only:
        print(f"=== focus check of {len(done)} slides written to {args.out} ===", flush=True)
        if failed:
            raise SystemExit(f"{len(failed)} slides failed: {sorted(failed)}")
        return

    rows = [r for d in done for r in d["rows"]]
    write_tsv(args.out / "steatosis_slides.tsv", COLUMNS, rows)
    write_tsv(args.out / "close_windows.tsv", CLOSE_COLUMNS, [r for d in done for r in d["close"]])
    record = {
        "written": datetime.now(UTC).isoformat(timespec="seconds"), "started": started,
        "code": code_version(Path(necrosis_slides.__file__)), "script": str(Path(__file__).resolve()),
        "script_sha256": sha256(Path(__file__)),
        "classes": ("fat (call D) where the raw fat mean reaches the fat cutoff, call E snapped to the H&E for "
                    "comparison; micro inside fat where the micro-in-fat mean reaches its cutoff, macro the rest"),
        "cutoffs": {"file": str(args.cutoffs) if args.cutoffs else None,
                    "sha256": sha256(args.cutoffs) if args.cutoffs else None, "option": args.option},
        "edge_snap": {"function": "necrosis_slides.snapped", "radius_um": NECROSIS_RADIUS_UM, "eps": NECROSIS_EPS,
                      "block_px": BLOCK, "guide": "the H&E's own map level"},
        "measured": "covered by a tile and inside the liver mask, lumen out unless called fat (call D)",
        "lumen": {"rule": "necrosis_lumen.slide_lumen", "settings": {
            "LUMEN_UM": LUMEN_UM, "GLASS_OD": dab.GLASS_OD, "LUMEN_OPEN_UM": tissue.LUMEN_OPEN_UM,
            "LUMEN_MIN_UM2": tissue.LUMEN_MIN_UM2}},
        "focus": {"window_um": WINDOW_UM, "level": 0, "grid_origin_l0": [0, 0], "liver_share": LIVER_SHARE,
                  "nonwhite_share": NONWHITE_SHARE, "white": WHITE, "piece_share": PIECE_SHARE,
                  "focus_share": FOCUS_SHARE, "rule": "non-white measure under the group's non-white floor",
                  "floors": floors["floors"], "gold": str(args.gold),
                  "gold_fields_json_sha256": floors["gold_fields_json_sha256"]},
        "percentages": ("of the measured liver, blurred included (focus is a flag: in_focus_pct, fat_pct_blurred); "
                        "region rows per liver piece; empty where nothing is measured"),
        "fat_cell_pct": f"measured liver within {CELL_UM} um of call D fat (square maximum filter)",
        "gold_check": "whole 1320 px level-0 field, each map pixel doubled, no measured mask (evaluate.py)",
        "close_ups": __doc__.split("Close-ups: ")[1].split("\n--close-from")[0].replace("\n", " "),
        "kuettner": "Kuettner 2024 Table S14 surface coverage, % median (Q1 to Q3), his whole-tissue denominator",
        "class_file": (f"<slide>_steatosis.npz: class_E and class_D, uint8 on the map grid from origin_level_rc, "
                       f"{NONE} liver without fat, {MACRO} macro, {MICRO} micro, {CALL_NOT_MEASURED} not measured; "
                       f"blurred liver keeps its classes; focus: window grid, 1 in focus, 0 blurred, {NO_LIVER} no "
                       f"liver; meta blurred_pieces: liver pieces (labels of the liver file) blurred whole, the "
                       f"readout's under nonwhite; in focus = focus 1 and the piece not in blurred_pieces.nonwhite; "
                       f"sharpness_nonwhite, sharpness_plain: window grids"),
        "inputs": {"fat_maps": str(args.fat), "micro_maps": str(args.micro), "slides": str(args.slides),
                   "maps": {d["rows"][0]["slide"]: d["maps"] for d in done},
                   "heads": sorted({h for d in done for h in d["heads"].values()}),
                   "liver": str(args.liver), "round4": str(args.round4), "animals": str(args.animals),
                   "animals_sha256": sha256(args.animals)},
        "failed": failed,
        "rows": rows,
    }
    (args.out / "steatosis_slides.json").write_text(json.dumps(record, indent=1) + "\n")
    print(f"=== {len(done)} slides written to {args.out} ===", flush=True)
    if failed:
        raise SystemExit(f"{len(failed)} slides failed: {sorted(failed)}")


if __name__ == "__main__":
    main()
