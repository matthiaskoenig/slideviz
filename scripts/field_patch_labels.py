"""Tiles and per-patch labels from fully labelled square fields (a CVAT mask export), for a patch head on a new label.

    uv run python scripts/field_patch_labels.py --slides <dir of the slides and their sidecars> \
        --fields <fields.tsv> --export <CVAT for images 1.1 zip> --label pre-necrosis --out <new dir> \
        [--tile-um 75 --target-um-per-px 0.5 --tile-um-per-px 0.4421 --stride-um 15 --band-um 3]

fields.tsv holds one row per field: field, slide (sidecar stem), level (0), r0_level, c0_level (the frame's top-left
corner in level-0 px) and size_px; the export holds each field as the frame <field>.png, labelled with masks over
every cell of the label in the frame. Tiles are cut by export_field_tiles.export_field, as the whole-slide map cuts
them (--tile-um, --target-um-per-px, --tile-um-per-px as given there), every --stride-um, their edges inside the
frame; each field's tiles go to tiles/<field>/. A patch of the encoder's 28 x 28 grid is labelled 1 when at least
HALF of it lies in the label's masks, 0 when it lies wholly inside the frame, is at least HALF tissue (inside the
slide's tissue outline) and its centre lies more than --band-um from every mask pixel, and -1 (left out) otherwise.
Writes manifest.json for embed_tiles.py and labels/ for train_patch_head.py (patch_labels.npy, patch_tissue.npy,
patch_inside.npy, patch_known.npy, patch_distance_um.npy, patch_labels_tiles.txt, patch_labels_meta.json).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from export_field_tiles import STRIDE_UM, export_field, he_slide
from patch_labels import GRID, HALF, LEFT_OUT, STORED, patch_weights
from scipy.ndimage import distance_transform_edt

from slideviz.analysis.tiling import MIN_TISSUE, TARGET_UM_PER_PX, TILE_UM, resampled
from slideviz.analysis.tissue import mask_from_level, pick_level
from slideviz.data.provenance import code_version
from slideviz.io.reader import open_slide

BAND_UM = 3.0  # about one patch: the brush edge of a mask drawn cell by cell
KNOWN = 1 - 1e-6  # a patch counts as inside the frame when this share of it is


def decode(runs: list[int], width: int, height: int) -> np.ndarray:
    """A width x height mask from CVAT run lengths, row by row, starting with a run of zeros."""
    flat = np.zeros(width * height, bool)
    pos, value = 0, False
    for count in runs:
        if value:
            flat[pos:pos + count] = True
        pos += count
        value = not value
    if pos > flat.size:
        raise ValueError(f"run lengths cover {pos} px, the box holds {flat.size}")
    return flat.reshape(height, width)


def frame_masks(export: Path, label: str) -> dict[str, np.ndarray]:
    """The label's mask per frame name of a CVAT for images 1.1 export; stops on the label drawn as another shape."""
    with zipfile.ZipFile(export) as archive:
        root = ET.fromstring(archive.read("annotations.xml"))
    if label not in {node.findtext("name") for node in root.iter("label")}:
        raise SystemExit(f"{export} defines no label {label!r}")
    masks = {}
    for image in root.iter("image"):
        mask = np.zeros((int(image.get("height")), int(image.get("width"))), bool)
        for shape in image:
            if shape.get("label") != label:
                continue
            if shape.tag != "mask":
                raise SystemExit(f"{image.get('name')}: {label} drawn as a {shape.tag}; only masks are read")
            left, top, width, height = (int(shape.get(k)) for k in ("left", "top", "width", "height"))
            mask[top:top + height, left:left + width] |= decode([int(v) for v in shape.get("rle").split(",")],
                                                                width, height)
        masks[image.get("name")] = mask
    return masks


def field_patches(slides: Path, field: dict, mask: np.ndarray, rows: list[dict], band_um: float) -> dict:
    """Per tile of one field: the share of each patch inside the masks, inside the frame and tissue, and its
    centre's distance to the masks in um."""
    path, _ = he_slide(slides, field["slide"])
    info, levels = open_slide(path)
    (level,) = {r["level"] for r in rows}
    (size,) = {r["size_px"] for r in rows}
    shape = levels[level].shape[:2]
    factor = levels[0].shape[1] / shape[1]  # level px to level-0 px, as export_field cuts finer levels
    side = round(size * factor)
    r0, c0 = int(field["r0_level"]), int(field["c0_level"])
    distance = (distance_transform_edt(~mask) * info.pixel_size_um if mask.any()
                else np.full(mask.shape, np.inf, np.float32))
    outline = mask_from_level(np.asarray(levels[pick_level(levels)]))
    fine, coarse = patch_weights(side), patch_weights(size)
    centres = ((np.arange(GRID) + 0.5) * side / GRID).astype(int)
    out = {k: np.zeros((len(rows), GRID, GRID), np.float32) for k in ("inside", "known", "tissue")}
    out["distance"] = np.full((len(rows), GRID, GRID), np.inf, np.float32)
    for i, row in enumerate(rows):
        top, left = round(row["y"] * factor) - r0, round(row["x"] * factor) - c0
        ys, xs = np.arange(top, top + side), np.arange(left, left + side)
        in_rows = (ys >= 0) & (ys < mask.shape[0])
        in_cols = (xs >= 0) & (xs < mask.shape[1])
        known = np.outer(in_rows, in_cols).astype(np.float32)
        window = np.zeros((side, side), np.float32)
        window[np.ix_(in_rows, in_cols)] = mask[np.ix_(ys[in_rows], xs[in_cols])]
        out["inside"][i] = fine @ window @ fine.T
        out["known"][i] = fine @ known @ fine.T
        out["tissue"][i] = coarse @ resampled(outline, shape, row["y"], row["x"], size).astype(np.float32) @ coarse.T
        cy, cx = (top + centres).clip(0, mask.shape[0] - 1), (left + centres).clip(0, mask.shape[1] - 1)
        out["distance"][i] = distance[np.ix_(cy, cx)]
    labels = np.full((len(rows), GRID, GRID), LEFT_OUT, np.int8)
    stored = {k: v.astype(STORED) for k, v in out.items()}
    whole = stored["known"] >= KNOWN
    labels[whole & (stored["tissue"] >= HALF) & (stored["distance"] > band_um)] = 0
    labels[stored["inside"] >= HALF] = 1
    print(f"{field['field']}: {len(rows)} tiles, {int((labels == 1).sum()):,} patches labelled, "
          f"{int((labels == 0).sum()):,} not, {int((labels == LEFT_OUT).sum()):,} left out", flush=True)
    return {"labels": labels, **stored, "level": level, "size_px": size, "factor": factor}


def sha256(path: Path) -> str:
    """The sha256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    """Cut every field's tiles, label their patches from the masks, and write the manifest and the label files."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--slides", type=Path, required=True, help="directory of slides with their sidecars")
    parser.add_argument("--fields", type=Path, required=True, help="fields.tsv: field, slide, level, r0_level, "
                        "c0_level, size_px")
    parser.add_argument("--export", type=Path, required=True, help="CVAT for images 1.1 zip with the frames' masks")
    parser.add_argument("--label", required=True, help="the CVAT label the head learns")
    parser.add_argument("--out", type=Path, required=True, help="a new or empty folder")
    parser.add_argument("--tile-um", type=float, default=TILE_UM)
    parser.add_argument("--target-um-per-px", type=float, default=TARGET_UM_PER_PX)
    parser.add_argument("--tile-um-per-px", type=float, help="as given to export_field_tiles.py")
    parser.add_argument("--stride-um", type=float, default=STRIDE_UM)
    parser.add_argument("--band-um", type=float, default=BAND_UM)
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"{args.out} is not empty; give a new --out")

    with args.fields.open() as handle:
        fields = list(csv.DictReader(handle, delimiter="\t"))
    masks = frame_masks(args.export, args.label)
    rows, geometry, parts = [], {}, []
    for field in fields:
        name = f"{field['field']}.png"
        size = int(field["size_px"])
        if name not in masks:
            raise SystemExit(f"{args.export} holds no frame {name}")
        if masks[name].shape != (size, size) or int(field["level"]) != 0:
            raise SystemExit(f"{name}: frame {masks[name].shape} at level {field['level']}; fields.tsv says "
                             f"{size} px, and only level-0 frames are read")
        info, _ = open_slide(he_slide(args.slides, field["slide"])[0])
        centre = (int(field["r0_level"]) + size // 2, int(field["c0_level"]) + size // 2)
        frame_um = size * info.pixel_size_um
        found, geo = export_field(args.slides, field["slide"], centre, frame_um - args.tile_um, args.stride_um,
                                  args.out / "tiles" / field["field"], args.tile_um, args.target_um_per_px,
                                  args.tile_um_per_px)
        for row in found:
            row["tile"] = f"{field['field']}/tiles/{row['tile']}"
            row["field"] = field["field"]
        part = field_patches(args.slides, field, masks[name], found, args.band_um)
        for row, inside, known in zip(found, part["inside"], part["known"], strict=True):
            row["label_share"] = round(float(inside.astype(np.float32).sum() / max(known.astype(np.float32).sum(), 1)),
                                       4)
        rows += found
        parts.append(part)
        geometry[field["field"]] = {**geo, "frame_r0_c0_level0": [int(field["r0_level"]), int(field["c0_level"])],
                                    "frame_px": size, "frame_um": frame_um, "mask_px": int(masks[name].sum())}
    if not rows:
        raise SystemExit("no tile holds enough tissue")

    animals = sorted({r["animal"] for r in rows})
    manifest = {
        "written": datetime.now(UTC).isoformat(timespec="seconds"),
        "slide_dir": str(args.slides),
        "n_tiles": len(rows),
        "slides": sorted({r["slide"] for r in rows}),
        "animals": animals,
        "label": args.label,
        "label_is_fraction": True,
        "label_note": "label_share: share of the tile's frame pixels in the masks; necrosis: 0.0, unannotated, "
                      "the field embed_tiles.py expects",
        "tile_um": args.tile_um,
        "target_um_per_px": args.target_um_per_px,
        "tile_um_per_px": args.tile_um_per_px,
        "stride_um": args.stride_um,
        "min_tissue": MIN_TISSUE,
        "fields": geometry,
        "tiles": rows,
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1))

    labels_dir = args.out / "labels"
    labels_dir.mkdir()
    labels = np.concatenate([p["labels"] for p in parts])
    np.save(labels_dir / "patch_labels.npy", labels)
    for key in ("inside", "known", "tissue", "distance"):
        np.save(labels_dir / f"patch_{key}{'_um' if key == 'distance' else ''}.npy",
                np.concatenate([p[key] for p in parts]))
    (labels_dir / "patch_labels_tiles.txt").write_text("\n".join(r["tile"] for r in rows) + "\n")
    counts: dict[str, Counter] = {a: Counter() for a in animals}
    for row, tile in zip(rows, labels, strict=True):
        values, n = np.unique(tile, return_counts=True)
        counts[row["animal"]].update(dict(zip(values.tolist(), n.tolist(), strict=True)))
    named = {1: args.label, 0: f"not {args.label}", LEFT_OUT: "left out"}
    written = {g["written_um_per_px"] for g in geometry.values()}
    written_px = {g["written_px"] for g in geometry.values()}
    meta = {
        "written": datetime.now(UTC).isoformat(timespec="seconds"),
        "code": code_version(Path(__file__)),
        "label": args.label,
        "rule": (f"{args.label}: at least {HALF} of the patch inside the masks; not: the patch wholly inside the "
                 f"frame, at least {HALF} tissue (inside the slide's tissue outline) and its centre more than "
                 f"{args.band_um} um from every mask pixel; left out: everything else. Set from the stored float16 "
                 f"files."),
        "band_um": args.band_um,
        "grid": [GRID, GRID],
        "values": {"1": args.label, "0": f"not {args.label}", str(LEFT_OUT): "left out"},
        "files": {
            "patch_labels.npy": "int8, tiles x row x col, the rule above",
            "patch_inside.npy": "float16, share of the patch inside the masks",
            "patch_known.npy": "float16, share of the patch inside the labelled frame",
            "patch_tissue.npy": "float16, share of the patch inside the slide's tissue outline",
            "patch_distance_um.npy": "float16, patch centre to the nearest mask pixel in um, 0 inside, inf in a frame "
                                     "without masks",
            "patch_labels_tiles.txt": "the manifest's tile order, which embeddings.npy and patches.npy share",
        },
        "geometry": {
            "patch_order": "row r from the tile's top, column c from its left, edges at r * size_px / 28",
            "input": "the whole tile resized to the encoder input, no crop, as embed_tiles.py does",
            "level": sorted({p["level"] for p in parts}),
            "size_px": sorted(written_px),  # the tile images as written, which predict_slide_patches.py compares
            "um_per_px": {r["slide"]: next(iter(written)) for r in rows},
            "cut": {"level_size_px": sorted({p["size_px"] for p in parts}),
                    "written_um_per_px": sorted(written)},
        },
        "n_tiles": len(rows),
        "counts": {named[k]: int((labels == k).sum()) for k in named},
        "counts_per_animal": {a: {named[k]: c.get(k, 0) for k in named} for a, c in counts.items()},
        "inputs": {
            "manifest": str(args.out / "manifest.json"),
            "fields": str(args.fields),
            "fields_sha256": sha256(args.fields),
            "export": str(args.export),
            "export_sha256": sha256(args.export),
            "slides": str(args.slides),
        },
    }
    if len(written) != 1 or len(written_px) != 1:
        raise SystemExit(f"fields cut at different pixel sizes {sorted(written)} or edges {sorted(written_px)}")
    (labels_dir / "patch_labels_meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(f"{len(rows):,} tiles from {len(fields)} fields of {len(animals)} animals to {args.out}; "
          f"{meta['counts']}", flush=True)


if __name__ == "__main__":
    main()
