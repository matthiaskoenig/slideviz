"""Write one liver-only slide per scan: a crop of its working slide showing only the grown liver, and a sidecar copy.

Every slide sidecar in --slides (a project's working slides, <project>/slideviz/: <stem>.crop of a scan in
lab_originals/ beside <stem>.json) whose stem matches --pattern is cut by its liver mask <stem>_liver.npz
(slideviz.analysis.pieces), found in the --masks folders by the working-slide stem; masks made under earlier stems are
carried onto the working stems first.

1. Mask: it names the slide, lies on the slide's level 0 and on the shape of the slide's level it names, at that
   level's pixel size within UM_TOL, and holds liver. A slide without a mask is listed in missing.tsv. Refused and
   listed: a mask on another grid, a mask without liver ("no liver"), a working crop that already carries a mask, a
   registration fitted on another level 0, a non-rigid field missing or changed. None of these gets a crop.
2. Grow: the liver grown up to --grow-um into glass, never into other tissue (pieces.grow, every other piece as the
   block: pieces not called liver, the part that is not liver of a mixed or split piece, another lobe's pieces). Free
   crumbs lie farther than the rule's attach distance from every piece, beyond the grow.
3. Glass colour: the per-channel median of the mask level's pixels up to --glass-band-um beyond the grown liver and
   farther than --glass-gap-um from tissue (the mask's own piece rule on that level, and its pieces), neither white on
   every channel nor dark (brightest channel under DARK). A median whose grey (mean of the channels) reaches
   pieces.SYNTHETIC_GREY is lowered on every channel to grey SYNTHETIC_GREY - 1, so every tissue rule counts the fill
   as glass and never as synthetic white. Refused: fewer than MIN_GLASS_PX such pixels, glass that bright beside more
   pure white than glass in the band, or a colour the piece rule reads as stained tissue on the crop's mask level.
4. Crop: --out/<stem>.crop with the working crop's parent, box, scene, label and other keys (a slide in another format:
   its whole glass, label "liver"), method "<old method>; liver only (scripts/liver_slides.py)", the grown liver as
   mask on the mask level and the glass colour as fill (slideviz.io.crop), and `liver`: the mask file relative to the
   crop, its sha256, the grow and glass distances, writer, code and time. Read back: the crop's mask equals the grown
   liver and its levels have the working slide's shapes, else the crop is removed and the slide fails.
   A stain mask names the reference slide its pieces were called on; a reference mask carried onto a working stem is
   found by the stem it was called under (meta source old_stem).
5. Sidecar copy under the working sidecar's name: `file` the new crop, `layers` dropped (maps read from the whole
   slide), `registration` kept and its non-rigid field linked as --out/<path> to the working one; validated as a Slide
   before anything is written.

Writes into --out: the crops, the sidecar copies and the field links; liver_slides.tsv (one row per slide: source,
box, level, um per px, mask, the writer and method that called its pieces, liver, grown, the pieces not called liver
and the tissue on them by the mask's rule, free crumbs mm2, glass colour, crop sha256, outcome), missing.tsv (slides
without a mask) and liver_slides.json (inputs with
sha256, code, settings, the slides without a crop by outcome with reasons, times). An existing crop or sidecar copy
stops that slide; tables of a repeated run carry its start time. Exit status 1 when a slide failed, stopped or lacks
its slide file, or when no crop was written.

Runs in the slideviz venv from the repo root (the variables before nice):

    CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 NUMPY_MADVISE_HUGEPAGE=0 nice -n 5 .venv/bin/python \
        scripts/liver_slides.py --slides <project>/slideviz --masks <folder> [--masks <folder> ...] --out <dir> \
        [--pattern '*'] [--grow-um 60] [--glass-gap-um 50] [--glass-band-um 100] [--workers 8]
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import socket
import sys
import time
import traceback
import zipfile
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from fnmatch import fnmatch
from multiprocessing import get_context
from pathlib import Path

import numpy as np

import slideviz
from slideviz.analysis.pieces import (
    SUFFIX,
    SYNTHETIC_GREY,
    LiverMask,
    Rule,
    black_joined,
    find_liver,
    grey_tissue,
    grow,
    level_frame,
    read_liver,
    tissue_of,
)
from slideviz.data.provenance import code_version, file_meta
from slideviz.data.registration import find_sidecar, sha256
from slideviz.data.schema import Registration, Slide
from slideviz.io import crop
from slideviz.io.reader import open_slide

WRITER = "scripts/liver_slides.py"
GROW_UM = 60.0  # the liver grown this far into glass
GLASS_GAP_UM = 50.0  # glass pixels lie farther than this from tissue
GLASS_BAND_UM = 100.0  # glass pixels lie up to this far beyond the grown liver
DARK = 50  # glass pixels reach this or more in their brightest channel
MIN_GLASS_PX = 1000  # a slide with fewer glass pixels is refused
UM_TOL = 0.01  # a mask whose pixel size differs from the slide level's by this share or more is refused
MISSING_KEYS = ("stem", "sidecar", "slide", "reason")
SETTINGS = {"grow_um": GROW_UM, "glass_gap_um": GLASS_GAP_UM, "glass_band_um": GLASS_BAND_UM, "dark": DARK,
            "min_glass_px": MIN_GLASS_PX, "synthetic_grey": SYNTHETIC_GREY, "um_tol": UM_TOL}


class Refused(Exception):
    """A slide that gets no crop, for the reason its row names."""


def now() -> str:
    """The current UTC time, to the second."""
    return datetime.now(UTC).isoformat(timespec="seconds")


def write_tsv(path: Path, rows: list[dict], keys: tuple[str, ...] = ()) -> None:
    """Rows as a tab-separated table, the columns in order of first appearance (`keys` when there are no rows)."""
    columns = list(dict.fromkeys(k for r in rows for k in r)) or list(keys)
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, delimiter="\t", restval="", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_sidecars(folder: Path, pattern: str) -> dict[str, tuple[Path, dict]]:
    """{stem: (sidecar path, data)} of the slide sidecars in a folder whose stem matches `pattern`."""
    found = {}
    for path in sorted(folder.glob("*.json")):
        stem = path.name.removesuffix(".json").removesuffix(".ome")
        if not fnmatch(stem, pattern) or find_sidecar(folder, stem) != path:  # <stem>.json over <stem>.ome.json
            continue
        data = json.loads(path.read_text())
        if isinstance(data, dict) and "file" in data:
            found[stem] = (path, data)
    return found


def source_slide(folder: Path, data: dict) -> Path:
    """The slide the sidecar names, links resolved."""
    return (Path(folder) / data["file"]).resolve()


def check_mask(mask: LiverMask, source: Path, shapes: list[tuple[int, ...]], pixel_size_um: float) -> float:
    """The slide's um per px on the mask level; Refused when the mask lies on another grid or holds no liver."""
    level, level0 = int(mask.meta["level"]), [int(v) for v in mask.meta["level0_shape"]]
    if list(shapes[0][:2]) != level0:
        raise Refused(f"mask on level 0 {level0}, the slide's level 0 is {list(shapes[0][:2])}")
    if level >= len(shapes) or tuple(shapes[level][:2]) != mask.liver.shape:
        found = list(shapes[level][:2]) if level < len(shapes) else f"missing ({len(shapes)} levels)"
        raise Refused(f"mask on level {level} {list(mask.liver.shape)}, the slide's level {level} is {found}")
    _, (w0, wl) = level_frame(source, level, shapes)
    um = pixel_size_um * w0 / wl
    if abs(um - float(mask.meta["um_per_px"])) >= UM_TOL * um:
        raise Refused(f"mask at {float(mask.meta['um_per_px']):.4f} um per px, the slide's level {level} at {um:.4f}")
    if not mask.liver.any():
        raise Refused("no liver")
    return um


def rule_tissue(rgb: np.ndarray, um: float, rule: Rule) -> np.ndarray:
    """Tissue on a level by a piece rule before closing: saturated, with the rule's grey and black tissue."""
    tissue = tissue_of(rgb, rule.saturation)
    if rule.grey_open_um > 0:
        tissue |= grey_tissue(rgb, um, rule.grey_open_um)
    if rule.black_um > 0:
        tissue |= black_joined(rgb, tissue, um, rule.black_um)
    return tissue


def glass_colour(rgb: np.ndarray, tissue: np.ndarray, grown: np.ndarray, um: float, gap_um: float,
                 band_um: float) -> tuple[tuple[int, int, int], int]:
    """Median and count of the glass up to `band_um` beyond the grown liver, its grey kept under SYNTHETIC_GREY."""
    from scipy import ndimage

    rgb = rgb[..., :3]
    beyond = ndimage.distance_transform_edt(~grown) * um
    far = ndimage.distance_transform_edt(~tissue) * um > gap_um
    band = (beyond > 0) & (beyond <= band_um) & far
    white = (rgb == crop.WHITE).all(-1)
    glass = band & ~white & (rgb.max(-1) >= DARK)
    count = int(glass.sum())
    if count < MIN_GLASS_PX:
        raise Refused(f"{count} glass px up to {band_um:g} um beyond the grown liver and farther than {gap_um:g} um "
                      f"from tissue, fewer than {MIN_GLASS_PX}")
    median = np.median(rgb[glass], axis=0)
    grey = float(median.mean())
    if grey >= SYNTHETIC_GREY:
        white_px = int((band & white).sum())
        if white_px > count:
            raise Refused(f"glass beside the grown liver at grey {grey:.1f} (synthetic white from {SYNTHETIC_GREY}) "
                          f"and {white_px} of {white_px + count} px in the band pure white")
        median = median - (grey - (SYNTHETIC_GREY - 1))  # every channel lowered by the same amount
    return tuple(int(v) for v in np.clip(np.round(median), 0, 255)), count


def fill_check(rgb: np.ndarray, grown: np.ndarray, colour: tuple[int, int, int], rule: Rule) -> None:
    """Refused when the piece rule reads the fill as stained tissue on the crop's mask level."""
    rgb = rgb[..., :3]
    outside = ~grown & ~(rgb == crop.WHITE).all(-1)
    shown = rgb.copy()
    shown[outside] = colour
    if outside.any() and tissue_of(shown, rule.saturation)[outside].any():
        f = np.array(colour, float) / 255
        raise Refused(f"glass colour {list(colour)} at saturation {(f.max() - f.min()) / max(f.max(), 1e-6):.3f} "
                      f"reads as stained tissue to the piece rule (saturation {rule.saturation:g})")


def box_of(source: Path, scene: int = 0) -> tuple[Path, tuple[int, int, int, int], dict]:
    """The parent, level-0 box and other fields of the crop to write: a crop's own, else the slide's whole glass."""
    if source.suffix == crop.SUFFIX:
        found = crop.read_crop(source)
        if "mask" in found:
            raise Refused(f"{source.name} already carries a mask")
        fields = {k: v for k, v in found.items() if k not in ("parent", "box_level0", "mask", "fill", "liver")}
        return found["parent"], tuple(found["box_level0"]), fields
    _, levels = open_slide(source, scene)
    rows, cols = (int(v) for v in levels[0].shape[:2])
    return source, (0, 0, rows, cols), {"scene": scene, "label": "liver", "method": ""}


def field_of(data: dict, source_dir: Path) -> tuple[Path, str] | None:
    """The working non-rigid field file and its path from the sidecar; Refused when it is missing or changed."""
    if not (data.get("registration") or {}).get("nonrigid"):
        return None
    nonrigid = Registration.model_validate(data["registration"]).nonrigid
    path = source_dir / nonrigid.path
    if not path.exists():
        raise Refused(f"non-rigid field {path} missing")
    if sha256(path) != nonrigid.sha256:
        raise Refused(f"non-rigid field {path} differs from the sha256 its sidecar holds")
    return path.resolve(), nonrigid.path


def sidecar_copy(data: dict, stem: str) -> dict:
    """The working sidecar with `file` the liver-only crop and `layers` dropped, validated as a Slide."""
    copy = {k: v for k, v in data.items() if k != "layers"}
    copy["file"] = f"{stem}{crop.SUFFIX}"
    Slide.model_validate(copy)
    return copy


def link(path: Path, target: Path) -> None:
    """Point `path` at `target`, replacing an older link and never a file."""
    if path.is_symlink():
        path.unlink()
    elif path.exists():
        raise RuntimeError(f"{path} is a file, not a link, so it stays")
    path.symlink_to(target)


def mask_method(meta: dict, reference: str | None = None) -> tuple[str, str]:
    """The writer that called a mask's pieces and how: a stain call's reference, else its largest liver piece's how."""
    source = meta.get("source")
    writer = (source.get("before_writer") if isinstance(source, dict) else None) or meta["writer"]
    if meta.get("reference"):
        named = reference or meta["reference"]
        called = f" (called as {meta['reference']})" if named != meta["reference"] else ""
        return writer, f"liver call on the reference {named}{called}"
    liver = sorted((e for e in meta["pieces"] if e["call"] == "liver"), key=lambda e: -float(e["area_mm2"]))
    return writer, liver[0]["how"].split(":")[0].strip() if liver else "no piece called liver"


def carried_stems(masks: list[Path]) -> dict[str, list[str]]:
    """{earlier stem: mask files} of the readable masks in the folders carried from that stem (meta source old_stem)."""
    found: dict[str, list[str]] = {}
    for folder in masks:
        for path in sorted(folder.glob(f"*{SUFFIX}")):
            try:
                source = file_meta(path).get("source")
            except (OSError, EOFError, KeyError, ValueError, zipfile.BadZipFile):
                continue
            if isinstance(source, dict) and source.get("old_stem"):
                found.setdefault(source["old_stem"], []).append(str(path))
    return found


def reference_mask(masks: list[Path], carried: dict[str, list[str]], reference: str) -> Path | None:
    """The reference's mask file under its own stem, else the one carried from it; ValueError for two files."""
    found = find_liver(masks, reference)
    if found is not None:
        return found
    paths = carried.get(reference, [])
    if len(paths) > 1:
        raise ValueError(f"{reference}: carried into more than one mask: {', '.join(paths)}")
    return Path(paths[0]) if paths else None


def liver_slide(job: dict) -> dict:
    """One slide: mask checked, liver grown, glass colour, crop and sidecar copy written and read back; its row."""
    start = time.time()
    stem, source, out, row = job["stem"], Path(job["slide"]), Path(job["out"]), job["row"]
    data, mask_path = job["data"], Path(job["mask"])
    mask = read_liver(mask_path, slide=stem)
    row["mask_sha256"] = job["mask_sha256"]
    row["mask_writer"], row["call_method"] = mask_method(mask.meta)
    reference = mask.meta.get("reference")
    if reference:
        try:
            found = reference_mask([Path(m) for m in job["masks"]], job["carried"], reference)
        except ValueError as error:
            found, row["reference_method"] = None, str(error)
        if found is None:
            row.setdefault("reference_method", f"no mask of the reference {reference} in the --masks folders")
        else:
            meta = file_meta(found)
            row["reference_mask"] = str(found)
            row["call_method"] = mask_method(mask.meta, meta["slide"])[1]
            row["reference_method"] = mask_method(meta)[1]
    scene = int(data.get("scene", 0))
    parent, box, fields = box_of(source, scene)
    row.update(parent=str(parent), box_level0=list(box), label=fields.get("label", ""))
    info, levels = open_slide(source, scene)
    shapes = [tuple(int(v) for v in lv.shape) for lv in levels]
    level, um = int(mask.meta["level"]), float(mask.meta["um_per_px"])
    row.update(level=level, um_per_px=round(um, 4))
    row["um_slide"] = round(check_mask(mask, source, shapes, info.pixel_size_um), 6)
    registration = data.get("registration")
    if registration and list(registration["slide_shape_rc"]) != list(shapes[0][:2]):
        raise Refused(f"registration fitted on level 0 {registration['slide_shape_rc']}, the slide's is "
                      f"{list(shapes[0][:2])}")
    field = field_of(data, Path(job["sidecar"]).parent)
    copy = sidecar_copy(data, stem)
    rule = Rule(**mask.meta["rule"])
    rgb = np.asarray(levels[level][..., :3].compute(scheduler="synchronous"))
    if rgb.shape[:2] != mask.liver.shape:
        raise ValueError(f"level {level} read as {rgb.shape[:2]}, the mask is {mask.liver.shape}")
    tissue = rule_tissue(rgb, um, rule)
    block = (mask.pieces > 0) & ~mask.liver
    grown = grow(mask.liver, block, um, job["grow_um"])
    colour, glass_px = glass_colour(rgb, tissue | (mask.pieces > 0), grown, um, job["glass_gap_um"],
                                    job["glass_band_um"])
    fill_check(rgb, grown, colour, rule)
    mm2 = um**2 / 1e6
    row.update(pieces=len(mask.meta["pieces"]), liver_pieces=sum(e["call"] == "liver" for e in mask.meta["pieces"]),
               liver_mm2=round(float(mask.liver.sum() * mm2), 3), grown_mm2=round(float(grown.sum() * mm2), 3),
               other_pieces_mm2=round(float(block.sum() * mm2), 3),
               other_tissue_mm2=round(float((tissue & block).sum() * mm2), 3),
               free_crumbs_mm2=round(float(mask.meta["free_crumbs_mm2"]), 3), glass_rgb=list(colour),
               glass_px=glass_px, reference=registration["reference"] if registration else "",
               field=field[1] if field else "", layers_dropped=len(data.get("layers") or []))
    crop_path = out / f"{stem}{crop.SUFFIX}"
    extra = {k: v for k, v in fields.items() if k not in crop.OWN_KEYS}
    extra["liver"] = {"mask": os.path.relpath(mask_path.resolve(), out.resolve()), "sha256": row["mask_sha256"],
                      "grow_um": job["grow_um"], "glass_gap_um": job["glass_gap_um"],
                      "glass_band_um": job["glass_band_um"], "writer": WRITER, "code": job["code"], "written": now()}
    method = "; ".join(m for m in (fields.get("method", ""), f"liver only ({WRITER})") if m)
    crop.write_crop(crop_path, parent, box, fields.get("label") or "liver", method, scene=int(fields.get("scene", 0)),
                    mask=grown, mask_level=level, fill=colour, extra=extra)
    try:
        back = crop.read_mask(crop.read_crop(crop_path), crop_path)
        if back is None or back[0] != level or not np.array_equal(back[1], grown):
            raise ValueError(f"{crop_path.name}: the mask read back differs from the grown liver")
        _, cut = open_slide(crop_path)
        if [tuple(int(v) for v in c.shape[:2]) for c in cut] != [s[:2] for s in shapes]:
            raise ValueError(f"{crop_path.name}: level shapes {[c.shape[:2] for c in cut]} differ from the working "
                             f"slide's {[s[:2] for s in shapes]}")
    except Exception:
        crop_path.unlink(missing_ok=True)
        raise
    if field is not None:
        (out / field[1]).parent.mkdir(parents=True, exist_ok=True)
        link(out / field[1], field[0])
    sidecar = out / Path(job["sidecar"]).name
    sidecar.write_text(json.dumps(copy, indent=2) + "\n")
    row.update(crop=str(crop_path), crop_sha256=sha256(crop_path), sidecar_copy=str(sidecar), outcome="written",
               written="yes", seconds=round(time.time() - start, 1))
    return row


def guarded(job: dict) -> dict:
    """Run one slide, a refusal or an exception turned into its row."""
    try:
        return liver_slide(job)
    except Refused as why:
        return {**job["row"], "outcome": "no liver" if str(why) == "no liver" else "refused", "written": f"no: {why}"}
    except Exception as error:  # noqa: BLE001, the failure is this slide's, recorded in its row
        return {**job["row"], "outcome": "failed", "written": f"no: {type(error).__name__}: {error}",
                "traceback": traceback.format_exc().replace("\n", " | ")}


def jobs_of(args: argparse.Namespace, run_code: str) -> tuple[list[dict], list[dict], list[dict], dict]:
    """One job per slide with a mask; rows of the slides without a job; missing.tsv rows; input sha256."""
    folder, out = args.slides.resolve(), args.out.resolve()
    masks = [m.resolve() for m in args.masks]
    carried = carried_stems(masks)
    jobs, rows, missing, inputs = [], [], [], {}
    for stem, (path, data) in sorted(read_sidecars(folder, args.pattern).items()):
        source = source_slide(folder, data)
        row = {"stem": stem, "sidecar": str(path), "source": str(source)}
        try:
            mask = find_liver(masks, stem)
        except ValueError as error:
            rows.append({**row, "outcome": "failed", "written": f"no: {error}"})
            continue
        if mask is None:
            why = f"no {stem}_liver.npz in {', '.join(str(m) for m in masks)}"
            if data.get("excluded"):
                rows.append({**row, "outcome": "excluded", "written": f"no: excluded ({data['excluded']}); {why}"})
            else:
                missing.append({"stem": stem, "sidecar": str(path), "slide": str(source), "reason": why})
                rows.append({**row, "outcome": "missing", "written": f"no: {why}"})
            continue
        row["mask"] = str(mask)
        if not source.exists():
            rows.append({**row, "outcome": "failed", "written": f"no: slide file missing: {source}"})
            continue
        there = [p.name for p in (out / f"{stem}{crop.SUFFIX}", out / path.name) if p.exists() or p.is_symlink()]
        if there:
            rows.append({**row, "outcome": "stopped", "written": f"no: stopped, {', '.join(there)} exists in {out}"})
            continue
        inputs[str(path)] = sha256(path)
        inputs[str(mask)] = sha256(mask)
        if source.suffix == crop.SUFFIX:
            inputs[str(source)] = sha256(source)
        jobs.append({"stem": stem, "sidecar": str(path), "data": data, "slide": str(source), "mask": str(mask),
                     "mask_sha256": inputs[str(mask)], "masks": [str(m) for m in masks], "carried": carried,
                     "out": str(out), "code": run_code, "grow_um": args.grow_um, "glass_gap_um": args.glass_gap_um,
                     "glass_band_um": args.glass_band_um, "row": row})
    return jobs, rows, missing, inputs


def table_name(out: Path, name: str, started: str) -> str:
    """A table's name, carrying the run's start time when an earlier run's table is in the folder."""
    if any((out / f"{name}{suffix}").exists() for suffix in (".tsv", ".json")):
        return f"{name}_{started.replace(':', '').replace('-', '')[:15]}"
    return name


def main() -> None:
    """Write the liver-only crop and sidecar copy of every working slide in --slides that has a liver mask."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--slides", type=Path, required=True, help="the working slides: <stem>.crop and <stem>.json")
    parser.add_argument("--masks", type=Path, action="append", required=True,
                        help="a folder of <stem>_liver.npz; repeat for more folders")
    parser.add_argument("--out", type=Path, required=True, help="output folder")
    parser.add_argument("--pattern", default="*", help="only slides whose stem matches this pattern")
    parser.add_argument("--grow-um", type=float, default=GROW_UM, help="the liver grown this far into glass, um")
    parser.add_argument("--glass-gap-um", type=float, default=GLASS_GAP_UM,
                        help="glass colour from pixels this far from tissue, um")
    parser.add_argument("--glass-band-um", type=float, default=GLASS_BAND_UM,
                        help="glass colour from pixels up to this far beyond the grown liver, um")
    parser.add_argument("--workers", type=int, default=8, help="slides written at once")
    args = parser.parse_args()
    started = now()
    for folder in (args.slides, *args.masks):
        if not folder.is_dir():
            raise SystemExit(f"no folder {folder}")
    out = args.out.resolve()
    if out == args.slides.resolve():
        raise SystemExit(f"--out {out} is the working-slide folder")
    out.mkdir(parents=True, exist_ok=True)
    run_code = code_version(Path(__file__))
    print(f"liver_slides {Path(__file__).resolve()}, slideviz from {Path(slideviz.__file__).resolve()}, "
          f"crop from {Path(crop.__file__).resolve()}, code {run_code}", flush=True)
    jobs, rows, missing, inputs = jobs_of(args, run_code)
    for row in rows:
        print(f"{row['stem']}: {row['written']}", flush=True)
    with ProcessPoolExecutor(max(1, args.workers), mp_context=get_context("spawn")) as pool:
        for row in pool.map(guarded, jobs):
            rows.append(row)
            if row["written"] == "yes":
                print(f"{row['stem']}: liver {row['liver_mm2']} mm2, grown {row['grown_mm2']} mm2, pieces not liver "
                      f"{row['other_pieces_mm2']} mm2 (tissue {row['other_tissue_mm2']} mm2), glass "
                      f"{row['glass_rgb']} ({row['seconds']} s)", flush=True)
            else:
                print(f"{row['stem']}: {row['written']}", flush=True)
    rows.sort(key=lambda r: r["stem"])
    names = {name: table_name(out, name, started) for name in ("liver_slides", "missing")}
    write_tsv(out / f"{names['liver_slides']}.tsv", rows)
    write_tsv(out / f"{names['missing']}.tsv", missing, MISSING_KEYS)
    by = {outcome: {r["stem"]: r["written"] for r in rows if r["outcome"] == outcome}
          for outcome in ("missing", "excluded", "no liver", "refused", "stopped", "failed")}
    settings = {**SETTINGS, "grow_um": args.grow_um, "glass_gap_um": args.glass_gap_um,
                "glass_band_um": args.glass_band_um}
    record = {"started": started, "finished": now(), "host": socket.gethostname(), "command": sys.argv,
              "code": run_code, "script": str(Path(__file__).resolve()),
              "slideviz": str(Path(slideviz.__file__).resolve()), "settings": settings,
              "slides_folder": str(args.slides.resolve()), "masks": [str(m.resolve()) for m in args.masks],
              "out": str(out), "pattern": args.pattern, "inputs": inputs, **by,
              "counts": {"slides": len(rows), "written": sum(r["outcome"] == "written" for r in rows),
                         **{outcome: len(found) for outcome, found in by.items()}},
              "slides": rows}
    (out / f"{names['liver_slides']}.json").write_text(json.dumps(record, indent=1) + "\n")
    counts = record["counts"]
    print(f"{counts['slides']} slides, {counts['written']} crops written, missing {counts['missing']}, excluded "
          f"{counts['excluded']}, no liver {counts['no liver']}, refused {counts['refused']}, stopped "
          f"{counts['stopped']}, failed {counts['failed']}; record in {out}", flush=True)
    if by["failed"] or by["stopped"] or not counts["written"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
