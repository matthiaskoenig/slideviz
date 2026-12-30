"""The necrosis map on whole slides: per-patch scores snapped to the H&E's edges, on tissue without lumina; the areas.

    uv run python scripts/necrosis_slides.py --slides <slides> \
        --maps <predict_slide_patches.py output> --out <dir> --workers 5 \
        [--lumen <lumen>] [--liver <folder of liver masks>]

The necrosis map is the per-patch mean score smoothed with the guided filter on the H&E, at the settings of
slideviz.analysis.edge_snap, run in blocks that overlap by twice the window. A pixel is necrotic where its
score reaches the map's cutoff. Areas count tissue the tiles cover: the outline without lumina
(necrosis_lumen.slide_lumen on the H&E), levels mapped by their exact factors. The map is stored as call_E and
area_E, the map before edge snapping as call_D and area_D; the snapped score itself as score_E (0 to SCORE_SCALE for
0 to 1) in <slide>_necrosis_score.npz. With --lumen, a necrosis_lumen.py run, the tile
model's and the drawn polygons' areas (lumina out) of its animals are added as area_A_tiles and area_drawn. With
--liver (one mask file per slide, packed bits on a grid of `down` level px, the slide named in its meta) the table
adds the measured liver's share of measured tissue and the necrotic share of measured liver.

Slides open through their sidecars in --slides. Writes one call-map file per slide and map, named by the slide, and a
table.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from necrosis_lumen import LUMEN_UM, slide_lumen

from slideviz.analysis import dab, tissue
from slideviz.analysis.edge_snap import NECROSIS_EPS, NECROSIS_RADIUS_UM, guided_filter
from slideviz.analysis.prediction import CALL_NOT_MEASURED, NECROSIS_RECORD
from slideviz.analysis.tissue import (
    mask_from_level,
    on_level,
    pick_level,
    pyramid_factor,
)
from slideviz.data.provenance import code_version
from slideviz.data.registration import read_sidecar, sha256
from slideviz.io.reader import open_slide
from slideviz.resources import workers

BLOCK = 4096  # level px per side of one filtering block
SCORE_SCALE = 250  # stored score for 1.0


def snapped(score: np.ndarray, level: object, origin: tuple[int, int], radius: int) -> np.ndarray:
    """The score map filtered with the H&E as guide, block by block, each block reading twice the window around it."""
    out = np.zeros_like(score)
    pad = 2 * radius
    height, width = score.shape
    for r0 in range(0, height, BLOCK):
        for c0 in range(0, width, BLOCK):
            r1, c1 = min(r0 + BLOCK, height), min(c0 + BLOCK, width)
            er0, ec0, er1, ec1 = max(r0 - pad, 0), max(c0 - pad, 0), min(r1 + pad, height), min(c1 + pad, width)
            guide = np.asarray(level[origin[0] + er0:origin[0] + er1, origin[1] + ec0:origin[1] + ec1])[..., :3] / 255
            filtered = guided_filter(guide, score[er0:er1, ec0:ec1], radius, NECROSIS_EPS)
            out[r0:r1, c0:c1] = filtered[r0 - er0:r1 - er0, c0 - ec0:c1 - ec0]
    return out


def share(mask: np.ndarray, n: int) -> float:
    """The share of n pixels set in mask, rounded to four places."""
    return round(float(mask.sum() / n), 4)


def liver_files(folder: Path) -> dict[str, Path]:
    """Every liver mask file in the folder by the slide its meta names; stops when two name the same slide."""
    found: dict[str, Path] = {}
    for path in sorted(folder.glob("*.npz")):
        with np.load(path) as stored:
            if "meta" not in stored.files:
                raise SystemExit(f"{path} holds no meta, so it is no liver mask file; --liver takes only those")
            slide = json.loads(str(stored["meta"]))["slide"]
        if slide in found:
            raise SystemExit(f"{path} and {found[slide]} both hold the liver of {slide}")
        found[slide] = path
    return found


def liver_on_grid(path: Path, slide: str, meta: dict, shape: tuple[int, int]) -> np.ndarray:
    """A slide's liver mask on the map's grid, a mask cell being `down` level px (cell = level position // down)."""
    with np.load(path) as stored:
        cells = tuple(int(v) for v in stored["shape"])
        liver = np.unpackbits(stored["liver"], count=cells[0] * cells[1]).reshape(cells).astype(bool)
        liver_meta = json.loads(str(stored["meta"]))
    if liver_meta["slide"] != slide:
        raise SystemExit(f"{path}: mask of {liver_meta['slide']}, not {slide}")
    down = int(liver_meta["down"])
    if down != 2 ** (int(liver_meta["level"]) - meta["level"]):
        raise SystemExit(f"{path}: down {down} against levels {meta['level']} -> {liver_meta['level']}")
    rows = (np.arange(shape[0]) + meta["origin_level_rc"][0]) // down
    cols = (np.arange(shape[1]) + meta["origin_level_rc"][1]) // down
    r_in, c_in = rows < cells[0], cols < cells[1]
    out = np.zeros(shape, bool)
    out[np.ix_(r_in, c_in)] = liver[np.ix_(rows[r_in], cols[c_in])]
    return out


def one_slide(job: tuple) -> dict:
    """One slide's record with the areas of the necrosis map and the unsnapped map; writes both call maps."""
    path, slides, out, liver_path, version = job
    stored = np.load(path)
    meta = json.loads(str(stored["meta"]))
    slide, cutoff, origin = meta["slide"], meta["cutoff"], meta["origin_level_rc"]
    image = slides / read_sidecar(slides, slide)["file"]
    _, levels = open_slide(image)
    level = levels[meta["level"]]
    width = level.shape[1]
    radius = round(NECROSIS_RADIUS_UM / meta["um_per_px"])

    score = np.nan_to_num(stored["mean"], nan=0.0)
    covered = stored["count"] > 0
    coarse = np.asarray(levels[pick_level(levels)])
    outline = mask_from_level(coarse)
    lumen, lumen_um, _ = slide_lumen(image)
    measured = (covered & on_level(outline, pyramid_factor(width, outline.shape[1]), *origin, score.shape)
                & ~on_level(lumen, pyramid_factor(width, lumen.shape[1]), *origin, score.shape))

    snapped_score = snapped(score, level, origin, radius)
    calls = {"E": snapped_score >= cutoff, "D": score >= cutoff}
    n = max(1, int(measured.sum()))
    area = {code: round(float((call & measured).sum() / n), 4) for code, call in calls.items()}
    maps = {f"call_{code}": np.where(measured, call, CALL_NOT_MEASURED).astype(np.uint8)
            for code, call in calls.items()}
    record = {"slide": slide, "animal": meta["animal"], "cutoff": cutoff, "level": meta["level"],
              "um_per_px": meta["um_per_px"], "origin_level_rc": origin, "radius_px": radius, "lumen_um": lumen_um,
              "measured_px": int(measured.sum()), "tissue_mm2": round(n * (meta["um_per_px"] / 1000) ** 2, 3),
              "area_E": area["E"], "area_D": area["D"],
              "map": {"written": meta["written"], "code": meta["code"], "file": path.name},
              "writer": "scripts/necrosis_slides.py", "code": version,
              "written": datetime.now(UTC).isoformat(timespec="seconds"), "parents": {"patch_map": sha256(path)}}
    np.savez_compressed(out / f"{slide}_necrosis.npz", **maps, meta=json.dumps(record))
    stored_score = np.where(measured, np.round(np.clip(snapped_score, 0, 1) * SCORE_SCALE), CALL_NOT_MEASURED)
    np.savez_compressed(out / f"{slide}_necrosis_score.npz", score_E=stored_score.astype(np.uint8),
                        meta=json.dumps(record | {"score_scale": SCORE_SCALE}))
    text = f"{slide}: E {area['E']:.1%}, D {area['D']:.1%} of {record['tissue_mm2']} mm2"

    row = dict(record)
    necrotic = calls["E"] & measured
    if liver_path is not None:
        liver = measured & liver_on_grid(liver_path, slide, meta, measured.shape)
        n_liver = max(1, int(liver.sum()))
        row |= {"liver_file": str(liver_path), "liver_share": share(liver, n),
                "area_E_liver": share(necrotic & liver, n_liver)}
        text += f"; liver {row['liver_share']:.1%} of it"
    print(text, flush=True)
    return row


def map_header(path: Path) -> tuple[str, int]:
    """The slide a map file names and the level it is on."""
    with np.load(path) as stored:
        meta = json.loads(str(stored["meta"]))
    return meta["slide"], int(meta["level"])


def check_liver(path: Path, level: int) -> None:
    """Stops unless a liver mask file holds liver, shape and meta and its down matches the map's level."""
    with np.load(path) as stored:
        keys, liver_meta = set(stored.files), json.loads(str(stored["meta"]))
    if not {"liver", "shape"} <= keys:
        raise SystemExit(f"{path}: needs liver and shape, holds {sorted(keys)}")
    if "down" not in liver_meta:
        raise SystemExit(f"{path}: meta holds no down; --liver takes masks with meta slide, level and down")
    if int(liver_meta["down"]) != 2 ** (int(liver_meta["level"]) - level):
        raise SystemExit(f"{path}: down {liver_meta['down']} against levels {level} -> {liver_meta['level']}")


def main() -> None:
    """Call necrosis on every slide map; write the call maps and the table."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--slides", type=Path, required=True, help="H&E slides with their sidecars")
    parser.add_argument("--maps", type=Path, required=True, help="predict_slide_patches.py output")
    parser.add_argument("--lumen", type=Path, default=None,
                        help="a necrosis_lumen.py run, for the tile model's and drawn areas of its animals")
    parser.add_argument("--liver", type=Path, default=None,
                        help="liver masks, one file per slide (liver, shape, meta with slide, level, down)")
    parser.add_argument("--out", type=Path, required=True, help="a new or empty folder")
    parser.add_argument("--workers", type=int, default=workers(),
                        help="worker processes (default: from the cores and free memory)")
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"{args.out} is not empty; give a new --out")
    paths = sorted(args.maps.glob("*_patch_slide.npz"))
    if not paths:
        raise SystemExit(f"no slide maps in {args.maps}")
    if args.lumen and not (args.lumen / "necrosis_lumen.json").exists():
        raise SystemExit(f"no necrosis_lumen.json in {args.lumen}")
    headers = {path: map_header(path) for path in paths}
    livers = liver_files(args.liver) if args.liver else {}
    missing = [slide for slide, _ in headers.values() if args.liver and slide not in livers]
    if missing:
        raise SystemExit(f"no liver mask in {args.liver} for {len(missing)} slides: {', '.join(missing)}")
    for slide, level in headers.values():
        if slide in livers:
            check_liver(livers[slide], level)
    args.out.mkdir(parents=True, exist_ok=True)

    version = code_version(Path(__file__))
    jobs = [(p, args.slides, args.out, livers.get(headers[p][0]), version) for p in paths]
    with ProcessPoolExecutor(max(1, min(args.workers, len(paths))), mp_context=get_context("spawn")) as pool:
        rows = list(pool.map(one_slide, jobs))

    # the tile model's and the drawn polygons' areas, lumina out, from the lumen run
    before = ({r["animal"]: r for r in json.loads((args.lumen / "necrosis_lumen.json").read_text())["slides_areas"]}
              if args.lumen else {})
    for row in rows:
        old = before.get(row["animal"], {})
        row["area_A_tiles"] = old.get("area_predicted_no_lumen")
        row["area_drawn"] = old.get("area_annotated_no_lumen")
    drawn = [r for r in rows if r["area_drawn"]]
    error = {code: round(float(np.mean([abs(r[key] - r["area_drawn"]) for r in drawn])), 4) if drawn else None
             for code, key in (("E", "area_E"), ("D", "area_D"), ("A", "area_A_tiles"))}
    record = {
        "written": datetime.now(UTC).isoformat(timespec="seconds"),
        "code": version,
        "readout": ("the necrosis map (call_E, area_E): per-patch mean score, guided filter on the H&E, "
                    "at the head's cutoff; call_D, area_D: the map before edge snapping"),
        "edge_snap": {"radius_um": NECROSIS_RADIUS_UM, "eps": NECROSIS_EPS, "block_px": BLOCK,
                      "overlap": "twice the radius on every side"},
        "area": "necrotic share of measured tissue: covered by a tile, inside the outline, outside lumina",
        "lumen": {"rule": "necrosis_lumen.slide_lumen: tissue.lumen_mask on dab.glass_like inside the tissue outline",
                  "settings": {"LUMEN_UM": LUMEN_UM, "GLASS_OD": dab.GLASS_OD,
                               "LUMEN_OPEN_UM": tissue.LUMEN_OPEN_UM, "LUMEN_MIN_UM2": tissue.LUMEN_MIN_UM2}},
        "call_maps": f"<slide>_necrosis.npz: call_E and call_D, uint8 on the map's level from origin_level_rc; "
                     f"1 necrotic, 0 not, {CALL_NOT_MEASURED} not measured",
        "score_maps": f"<slide>_necrosis_score.npz: score_E, the snapped score on the same grid, "
                      f"uint8 0 to {SCORE_SCALE} "
                      f"for 0 to 1, {CALL_NOT_MEASURED} not measured; necrotic where it reaches the slide's cutoff",
        "mean_abs_area_error_vs_drawn": {"n": len(drawn), **error},
        "error_caveat": "against polygons that stop short of the necrosis edge and include pooled blood; information",
        "slides": rows,
        "inputs": {"maps": str(args.maps), "lumen": str(args.lumen) if args.lumen else None,
                   "slides": str(args.slides)},
    }
    if args.liver:
        record["liver"] = {"masks": str(args.liver),
                           "rule": "measured tissue on the slide's liver mask (mask cell = level position // down); "
                                   "liver_share of measured tissue, area_E_liver of measured liver"}
        record["inputs"]["liver"] = str(args.liver)
    (args.out / NECROSIS_RECORD).write_text(json.dumps(record, indent=1) + "\n")
    print(f"=== {len(rows)} slides; mean |area - drawn| over {len(drawn)} drawn slides: {error} ===")


if __name__ == "__main__":
    main()
