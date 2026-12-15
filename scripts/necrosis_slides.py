"""The necrosis map on whole slides: per-patch scores snapped to the H&E's edges, on tissue without lumina, and the areas.

    uv run python scripts/necrosis_slides.py --slides /data/michelle/slides \
        --maps <predict_slide_patches.py output> --out <dir> --workers 5 \
        [--lumen /data/michelle/necrosis_lumen_2026-10-11] [--liver <folder of liver masks>]

The necrosis map is the per-patch mean score smoothed with the guided filter on the H&E, at the settings of
slideviz.analysis.edge_snap, run in blocks that overlap by twice the window. A pixel is necrotic where its
score reaches the map's cutoff. Areas count tissue the tiles cover: the outline without lumina
(necrosis_lumen.slide_lumen on the H&E), levels mapped by their exact factors. The map is stored as call_E and
area_E, the map before edge snapping as call_D and area_D; the snapped score itself as score_E (0 to SCORE_SCALE for
0 to 1) in <slide>_necrosis_score.npz. With --lumen, a necrosis_lumen.py run, the tile
model's and the drawn polygons' areas (lumina out) of its animals are added as area_A_tiles and area_drawn.

A map holding mean_pre (the pre-necrosis score of a two-stage heads.npz, on the same grid as mean) adds the
pre-necrosis map: mean_pre snapped as the necrosis score and called where it reaches the map's pre-necrosis cutoff
(meta stage_cutoff), then, in this order, kept only on measured tissue where call_E is 0, cleared of glass (total
stain optical density against the slide's glass below dab.GLASS_OD after a Gaussian of GLASS_SIGMA_UM), opened with a
disk of OPEN_UM and kept in pieces of at least MIN_UM2. It is stored as call_P in <slide>_prenecrosis.npz (1
pre-necrotic, 0 not, CALL_NOT_MEASURED not measured) and its snapped score as score_P in
<slide>_prenecrosis_score.npz, both on call_E's grid, their meta cutoff the pre-necrosis cutoff (cutoff_N the
necrosis cutoff); area_P is its share of measured tissue. With --liver (one mask
file per slide, packed bits on a grid of `down` level px, the slide named in its meta) the table adds the measured
liver's share of measured tissue and the necrotic and pre-necrotic shares of measured liver. Maps without mean_pre
give the necrosis map's outputs alone.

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
from scipy.ndimage import binary_opening, gaussian_filter, label
from skimage.morphology import disk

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

BLOCK = 4096  # level px per side of one filtering block
SCORE_SCALE = 250  # stored score for 1.0
PRE_SCORE = "mean_pre"  # the pre-necrosis score in a map file
PRE_STAGE = "P"  # the pre-necrosis stage in the map's meta stages
NECROSIS_STAGE = "N"
GLASS_SIGMA_UM = 1.0  # Gaussian on the total stain density before the glass cut
GLASS_ROWS = 2048  # level rows per density block
OPEN_UM = 2.0  # disk radius of the opening; pre-necrosis thinner than twice this goes
MIN_UM2 = 100.0  # smallest pre-necrosis piece kept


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


def stage_cutoff(meta: dict, stage: str) -> float:
    """The cutoff a two-stage map used for one stage: meta stage_cutoff in meta stages order, or keyed by stage."""
    cutoffs = meta["stage_cutoff"]
    return float(cutoffs[stage] if isinstance(cutoffs, dict) else cutoffs[meta["stages"].index(stage)])


def glass_like(coarse: np.ndarray, level: object, origin: tuple[int, int], shape: tuple[int, int],
               um_per_px: float) -> np.ndarray:
    """Glass-like pixels of the map's box at its level, in row blocks overlapping by four sigma."""
    rgb_coarse = coarse[..., :3]
    glass_rgb = dab.glass_colour(rgb_coarse, mask_from_level(rgb_coarse))
    (r0, c0), (height, width) = origin, shape
    sigma = GLASS_SIGMA_UM / um_per_px
    pad = int(np.ceil(4 * sigma))
    out = np.zeros(shape, bool)
    for top in range(0, height, GLASS_ROWS):
        a, b = max(top - pad, 0), min(top + GLASS_ROWS + pad, height)
        rgb = np.asarray(level[r0 + a:r0 + b, c0:c0 + width, :3].compute(scheduler="synchronous"))
        density = gaussian_filter(dab.stain_od(rgb, glass_rgb).sum(axis=-1), sigma)
        rows = min(GLASS_ROWS, height - top)
        out[top:top + rows] = density[top - a:top - a + rows] < dab.GLASS_OD
    return out


def kept_pieces(mask: np.ndarray, um_per_px: float) -> np.ndarray:
    """The mask opened with a disk of OPEN_UM, then only its pieces (4-connected) of at least MIN_UM2."""
    pieces, _ = label(binary_opening(mask, disk(max(1, round(OPEN_UM / um_per_px)))))
    keep = np.bincount(pieces.ravel()) * um_per_px * um_per_px >= MIN_UM2
    keep[0] = False
    return keep[pieces]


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


def prenecrosis(stored: np.lib.npyio.NpzFile, meta: dict, record: dict, coarse: np.ndarray, level: object,
                measured: np.ndarray, necrotic: np.ndarray, out: Path) -> tuple[dict, np.ndarray]:
    """One slide's pre-necrosis map and score written beside its necrosis map; its table entries and its call."""
    slide, origin, um, stages = meta["slide"], meta["origin_level_rc"], meta["um_per_px"], meta["stages"]
    cutoff = stage_cutoff(meta, PRE_STAGE)
    score = snapped(np.nan_to_num(stored[PRE_SCORE], nan=0.0), level, origin, record["radius_px"])
    head = measured & (score >= cutoff)
    outside = head & ~necrotic
    no_glass = outside & ~glass_like(coarse, level, origin, score.shape, um)
    final = kept_pieces(no_glass, um)
    n = max(1, int(measured.sum()))
    entries = {"cutoff_P": cutoff, "area_P": share(final, n), "area_P_head": share(head, n),
               "area_P_on_necrosis": share(head & necrotic, n), "area_P_glass_cut": share(outside & ~no_glass, n),
               "area_P_shape_cut": share(no_glass & ~final, n)}
    labels = meta.get("stage_label") or []
    written = record | entries | {
        "cutoff": cutoff, "cutoff_N": record["cutoff"], "stage": PRE_STAGE,
        "stage_label": labels[stages.index(PRE_STAGE)] if len(labels) == len(stages) else None,
        "glass_od": dab.GLASS_OD, "glass_sigma_um": GLASS_SIGMA_UM, "open_um": OPEN_UM, "min_um2": MIN_UM2}
    np.savez_compressed(out / f"{slide}_prenecrosis.npz",
                        call_P=np.where(measured, final, CALL_NOT_MEASURED).astype(np.uint8),
                        meta=json.dumps(written))
    stored_score = np.where(measured, np.round(np.clip(score, 0, 1) * SCORE_SCALE), CALL_NOT_MEASURED)
    np.savez_compressed(out / f"{slide}_prenecrosis_score.npz", score_P=stored_score.astype(np.uint8),
                        meta=json.dumps(written | {"score_scale": SCORE_SCALE}))
    return entries, final


def one_slide(job: tuple) -> dict:
    """One slide's record with the areas of the necrosis map and of the map before edge snapping; writes both call maps."""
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
    maps = {f"call_{code}": np.where(measured, call, CALL_NOT_MEASURED).astype(np.uint8) for code, call in calls.items()}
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

    row, final = dict(record), None
    necrotic = calls["E"] & measured
    del score, snapped_score, stored_score, maps, calls
    if PRE_SCORE in stored.files:
        entries, final = prenecrosis(stored, meta, record, coarse, level, measured, necrotic, out)
        row |= entries
        text += f", P {entries['area_P']:.1%}"
    if liver_path is not None:
        liver = measured & liver_on_grid(liver_path, slide, meta, measured.shape)
        n_liver = max(1, int(liver.sum()))
        row |= {"liver_file": str(liver_path), "liver_share": share(liver, n),
                "area_E_liver": share(necrotic & liver, n_liver)}
        if final is not None:
            row["area_P_liver"] = share(final & liver, n_liver)
        text += f"; liver {row['liver_share']:.1%} of it"
    print(text, flush=True)
    return row


def map_header(path: Path) -> tuple[str, bool]:
    """The slide a map file names and whether it holds the pre-necrosis score; stops on a two-stage map's bad meta."""
    with np.load(path) as stored:
        meta, pre = json.loads(str(stored["meta"])), PRE_SCORE in stored.files
    if pre:
        stages = meta.get("stages") or []
        if PRE_STAGE not in stages or NECROSIS_STAGE not in stages or "stage_cutoff" not in meta:
            raise SystemExit(f"{path.name} holds {PRE_SCORE} but its meta stages are {stages}, stage_cutoff "
                             f"{meta.get('stage_cutoff')}")
        try:
            cutoffs = {stage: stage_cutoff(meta, stage) for stage in (NECROSIS_STAGE, PRE_STAGE)}
        except (IndexError, KeyError, TypeError, ValueError):
            raise SystemExit(f"{path.name}: no {NECROSIS_STAGE} and {PRE_STAGE} cutoffs in stage_cutoff "
                             f"{meta['stage_cutoff']} for stages {stages}") from None
        if cutoffs[NECROSIS_STAGE] != float(meta["cutoff"]):
            raise SystemExit(f"{path.name}: stage {NECROSIS_STAGE} cutoff {cutoffs[NECROSIS_STAGE]} "
                             f"differs from the map's cutoff {meta['cutoff']}")
    return meta["slide"], pre, int(meta["level"])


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
    """Call necrosis, and pre-necrosis when the maps hold it, on every slide map; write the call maps and the table."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--slides", type=Path, required=True, help="H&E slides with their sidecars")
    parser.add_argument("--maps", type=Path, required=True, help="predict_slide_patches.py output")
    parser.add_argument("--lumen", type=Path, default=None,
                        help="a necrosis_lumen.py run, for the tile model's and drawn areas of its animals")
    parser.add_argument("--liver", type=Path, default=None,
                        help="liver masks, one file per slide (liver, shape, meta with slide, level, down)")
    parser.add_argument("--out", type=Path, required=True, help="a new or empty folder")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"{args.out} is not empty; give a new --out")
    paths = sorted(args.maps.glob("*_patch_slide.npz"))
    if not paths:
        raise SystemExit(f"no slide maps in {args.maps}")
    if args.lumen and not (args.lumen / "necrosis_lumen.json").exists():
        raise SystemExit(f"no necrosis_lumen.json in {args.lumen}")
    headers = {path: map_header(path) for path in paths}
    staged = [path.name for path, (_, pre, _) in headers.items() if pre]
    if staged and len(staged) != len(paths):
        raise SystemExit(f"{len(staged)} of {len(paths)} maps hold {PRE_SCORE}; give maps of one run")
    livers = liver_files(args.liver) if args.liver else {}
    missing = [slide for slide, _, _ in headers.values() if args.liver and slide not in livers]
    if missing:
        raise SystemExit(f"no liver mask in {args.liver} for {len(missing)} slides: {', '.join(missing)}")
    for slide, _, level in headers.values():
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
        "score_maps": f"<slide>_necrosis_score.npz: score_E, the snapped score on the same grid, uint8 0 to {SCORE_SCALE} "
                      f"for 0 to 1, {CALL_NOT_MEASURED} not measured; necrotic where it reaches the slide's cutoff",
        "mean_abs_area_error_vs_drawn": {"n": len(drawn), **error},
        "error_caveat": "against polygons that stop short of the necrosis edge and include pooled blood; information",
        "slides": rows,
        "inputs": {"maps": str(args.maps), "lumen": str(args.lumen) if args.lumen else None,
                   "slides": str(args.slides)},
    }
    if staged:
        record["prenecrosis"] = {
            "readout": f"the pre-necrosis map (call_P, area_P): {PRE_SCORE} snapped as the necrosis score, at the "
                       "map's pre-necrosis cutoff (cutoff_P), kept where call_E is 0, glass out, opened, large pieces",
            "order": ["edge snapping as for call_E", "score at least cutoff_P on measured tissue", "call_E is 0",
                      "glass out", "opening", "pieces of at least MIN_UM2"],
            "glass": {"rule": "total stain optical density (dab.stain_od against dab.glass_colour on the outline "
                              "level) after a Gaussian of GLASS_SIGMA_UM below GLASS_OD, at the map's level",
                      "GLASS_OD": dab.GLASS_OD, "GLASS_SIGMA_UM": GLASS_SIGMA_UM, "block_rows": GLASS_ROWS},
            "opening": {"OPEN_UM": OPEN_UM, "disk_px": "max(1, round(OPEN_UM / um_per_px))"},
            "pieces": {"MIN_UM2": MIN_UM2, "connectivity": "4, scipy.ndimage.label's default"},
            "area": "pre-necrotic share of measured tissue, the denominator of area_E; area_P_head before the "
                    "cascade, area_P_on_necrosis the head's call under call_E, area_P_glass_cut and area_P_shape_cut "
                    "what the glass and shape rules took",
            "call_maps": f"<slide>_prenecrosis.npz: call_P, uint8 on call_E's grid; 1 pre-necrotic, 0 not (necrotic "
                         f"pixels included), {CALL_NOT_MEASURED} not measured; its meta cutoff is cutoff_P, the "
                         "necrosis cutoff is cutoff_N",
            "score_maps": f"<slide>_prenecrosis_score.npz: score_P, the snapped pre-necrosis score on all measured "
                          f"tissue, uint8 0 to {SCORE_SCALE} for 0 to 1, {CALL_NOT_MEASURED} not measured",
        }
    if args.liver:
        record["liver"] = {"masks": str(args.liver),
                           "rule": "measured tissue on the slide's liver mask (mask cell = level position // down); "
                                   "liver_share of measured tissue, area_E_liver and area_P_liver of measured liver"}
        record["inputs"]["liver"] = str(args.liver)
    (args.out / NECROSIS_RECORD).write_text(json.dumps(record, indent=1) + "\n")
    print(f"=== {len(rows)} slides; mean |area - drawn| over {len(drawn)} drawn slides: {error} ===")
    if staged:
        print(f"=== pre-necrosis: area_P {min(r['area_P'] for r in rows):.2%} to "
              f"{max(r['area_P'] for r in rows):.2%} of measured tissue ===")


if __name__ == "__main__":
    main()
