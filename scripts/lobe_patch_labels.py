"""Per-patch necrosis labels on whole-lobe tiles from the checked lobe labels, and the tiles kept for embedding.

    uv run python scripts/lobe_patch_labels.py --tiles <export_field_tiles.py --slide output> \
        --labels <lobe label folder> --out <new dir> [--leave-out apap-06_cl apap-06_ml ct-01_cl] \
        [--band-um 10 --rest 0.25]

--tiles holds every lobe's non-overlapping tiles (export_field_tiles.py --slide, stride the tile edge). --labels holds
one <animal>_<lobe>.npz per lobe in lobe_first_checked/ (first: necrosis), masks/ (measured: inside the outline,
outside lumina) and liver/ (the liver mask), all on one grid per lobe, a cell being `down` px of the tiles' level.
Each tile slide is joined to its lobe by its sidecar (apap-01 and LLL give apap-01_lll); the run stops when a
label file names another slide or grid, a lobe has no tiles, or tiles have no lobe. A patch of the encoder's 28 x 28
grid is 1 when at least HALF of it lies inside the label, 0 when at least HALF is measured liver outside the label,
-1 (left out) otherwise; a patch whose centre lies within --band-um of the label's edge is -1. Lobes in --leave-out
are left out whole. Kept tiles: every tile holding a patch at 1, plus --rest of the others per lobe (seed 0). Writes
manifest.json (the kept tiles, for embed_tiles.py; tiles/ links to the export's tiles) and labels/ for
train_patch_head.py (patch_labels.npy, patch_tissue.npy, patch_inside.npy, patch_edge_um.npy, patch_labels_tiles.txt,
patch_labels_meta.json).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from export_field_tiles import he_slide
from patch_labels import GRID, HALF, LEFT_OUT, STORED, patch_weights
from scipy.ndimage import distance_transform_edt

from slideviz.analysis.tiling import resampled
from slideviz.data.provenance import code_version
from slideviz.io.reader import open_slide

BAND_UM = 10.0  # about two patches either side of the label edge, drawn on a 2.2 um grid
REST = 0.25
SEED = 0
FOLDERS = {"first": "lobe_first_checked", "measured": "masks", "liver": "liver"}
GRID_TOLERANCE = 0.01  # relative, the label cell against the tiles' level px times down


def lobe_of(slides: Path, slide: str) -> str:
    """The lobe file stem of a slide from its sidecar: <animal_id>_<lobe>, the lobe in lower case."""
    sidecar = he_slide(slides, slide)[1]
    return f"{sidecar['animal_id']}_{sidecar['lobe'].lower()}"


def sha256(path: Path) -> str:
    """The sha256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_lobe(labels: Path, lobe: str, slide: str) -> tuple[dict[str, np.ndarray], dict]:
    """The lobe's label, measured tissue and liver on its grid, and the label's meta; stops on another slide or grid."""
    masks, meta, shape = {}, None, None
    for key, folder in FOLDERS.items():
        path = labels / folder / f"{lobe}.npz"
        if not path.exists():
            raise SystemExit(f"{path} is missing")
        with np.load(path) as stored:
            here = tuple(int(v) for v in stored["shape"])
            found = json.loads(str(stored["meta"]))
            masks[key] = np.unpackbits(stored[key], count=here[0] * here[1]).reshape(here).astype(bool)
        if found["slide"] != slide:
            raise SystemExit(f"{path} labels {found['slide']}, not {slide}")
        if shape is not None and (here != shape or int(found["down"]) != int(meta["down"])
                                  or int(found["level"]) != int(meta["level"])):
            raise SystemExit(f"{path}: grid {here} at level {found['level']}, down {found['down']}; "
                             f"{FOLDERS['first']} has {shape} at level {meta['level']}, down {meta['down']}")
        shape = here
        meta = meta or found
    return masks, meta


def lobe_patches(slides: Path, slide: str, rows: list[dict], masks: dict[str, np.ndarray], meta: dict,
                 band_um: float) -> dict[str, np.ndarray]:
    """Per tile of one lobe: each patch's share inside the label and in measured liver, edge distance and label."""
    # the edge distance is the patch centre's distance to the label's edge in um
    (level,) = {r["level"] for r in rows}
    (size,) = {r["size_px"] for r in rows}
    down = int(meta["down"])
    if 2 ** (int(meta["level"]) - level) != down:
        raise SystemExit(f"{slide}: label grid at level {meta['level']} with down {down}, tiles at level {level}")
    info, levels = open_slide(he_slide(slides, slide)[0])
    shape = masks["first"].shape
    tile_shape = levels[level].shape[:2]
    if any(abs(-(-t // down) - s) > 1 for t, s in zip(tile_shape, shape, strict=True)):
        raise SystemExit(f"{slide}: label grid {shape} does not cover level {level} {tile_shape} at down {down}")
    um_per_px = info.pixel_size_um * levels[0].shape[1] / tile_shape[1]
    if abs(um_per_px * down / float(meta["um_per_px"]) - 1) > GRID_TOLERANCE:
        raise SystemExit(f"{slide}: label cell {meta['um_per_px']} um, tiles' level {um_per_px} um x {down}")

    first = masks["first"]
    liver = masks["measured"] & masks["liver"]
    cell_um = um_per_px * down
    if first.any():
        edge = np.where(first, distance_transform_edt(first), distance_transform_edt(~first)) * cell_um
    else:
        edge = np.full(shape, np.inf)
    full = (shape[0] * down, shape[1] * down)  # resampled maps tile px y to cell y // down
    weights = patch_weights(size)
    centres = ((np.arange(GRID) + 0.5) * size / GRID).astype(int)
    out = {k: np.zeros((len(rows), GRID, GRID), np.float32) for k in ("inside", "tissue", "outside")}
    out["edge"] = np.zeros((len(rows), GRID, GRID), np.float32)
    for i, row in enumerate(rows):
        y, x = row["y"], row["x"]
        inside = resampled(first, full, y, x, size).astype(np.float32)
        tissue = resampled(liver, full, y, x, size).astype(np.float32)
        out["inside"][i] = weights @ inside @ weights.T
        out["tissue"][i] = weights @ tissue @ weights.T
        out["outside"][i] = weights @ (tissue * (1 - inside)) @ weights.T
        cy = ((y + centres) // down).clip(0, shape[0] - 1)
        cx = ((x + centres) // down).clip(0, shape[1] - 1)
        out["edge"][i] = edge[np.ix_(cy, cx)]
    stored = {k: v.astype(STORED) for k, v in out.items()}
    labels = np.full((len(rows), GRID, GRID), LEFT_OUT, np.int8)
    labels[stored["outside"] >= HALF] = 0
    labels[stored["inside"] >= HALF] = 1
    labels[stored["edge"] < band_um] = LEFT_OUT
    return {"labels": labels, **stored, "level": level, "size_px": size, "um_per_px": um_per_px}


def main() -> None:
    """Label every lobe's tiles from its checked label, keep the tiles to embed, and write the manifest and labels."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tiles", type=Path, required=True, help="export_field_tiles.py --slide output")
    parser.add_argument("--labels", type=Path, required=True, help="the lobe label folder: lobe_first_checked/, "
                        "masks/, liver/")
    parser.add_argument("--out", type=Path, required=True, help="a new or empty folder")
    parser.add_argument("--leave-out", nargs="*", default=[], metavar="LOBE", help="lobes left out whole")
    parser.add_argument("--band-um", type=float, default=BAND_UM)
    parser.add_argument("--rest", type=float, default=REST, help="share of the tiles without a 1 kept per lobe")
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"{args.out} is not empty; give a new --out")

    source = args.tiles / "manifest.json"
    manifest = json.loads(source.read_text())
    slides = Path(manifest["slide_dir"])
    by_slide: dict[str, list[dict]] = {}
    for row in manifest["tiles"]:
        by_slide.setdefault(row["slide"], []).append(row)
    lobes = {lobe_of(slides, s): s for s in by_slide}
    if len(lobes) != len(by_slide):
        raise SystemExit("two tile slides give the same lobe name")
    files = {p.stem for p in (args.labels / FOLDERS["first"]).glob("*.npz")}
    if files != set(lobes):
        raise SystemExit(f"label files without tiles: {sorted(files - set(lobes))}; "
                         f"tiles without a label file: {sorted(set(lobes) - files)}")
    unknown = sorted(set(args.leave_out) - files)
    if unknown:
        raise SystemExit(f"--leave-out names no lobe: {unknown}")

    rng_note = f"numpy default_rng({SEED}) per lobe, choice without replacement, round({args.rest} x the others)"
    kept, parts, summary, inputs = [], [], {}, {}
    for lobe in sorted(lobes):
        slide = lobes[lobe]
        rows = by_slide[slide]
        masks, meta = read_lobe(args.labels, lobe, slide)
        inputs[lobe] = {k: sha256(args.labels / f / f"{lobe}.npz") for k, f in FOLDERS.items()}
        part = lobe_patches(slides, slide, rows, masks, meta, args.band_um)
        labels = part["labels"]
        left_out = lobe in args.leave_out
        if left_out:
            labels[:] = LEFT_OUT
        necrotic = (labels == 1).any(axis=(1, 2))
        others = np.flatnonzero(~necrotic)
        rng = np.random.default_rng(SEED)
        chosen = (np.array([], int) if left_out
                  else rng.choice(others, round(args.rest * len(others)), replace=False))
        keep = np.zeros(len(rows), bool)
        keep[np.flatnonzero(necrotic)] = True
        keep[chosen] = True
        kept += [rows[i] for i in np.flatnonzero(keep)]
        parts.append({k: v[keep] for k, v in part.items() if isinstance(v, np.ndarray)})
        values = {name: int((labels == value).sum()) for value, name in ((1, "necrosis"), (0, "not"),
                                                                         (LEFT_OUT, "left out"))}
        summary[lobe] = {
            "slide": slide, "animal": rows[0]["animal"], "left_out": left_out, "tiles": len(rows),
            "tiles_with_necrosis": int(necrotic.sum()), "tiles_kept": int(keep.sum()),
            "label_cells": int(masks["first"].sum()),
            "measured_liver_cells": int((masks["measured"] & masks["liver"]).sum()),
            "patches_all_tiles": values,
            "necrotic_pct_all_tiles": round(100 * values["necrosis"] / max(1, values["necrosis"] + values["not"]), 3),
            "patches_kept_tiles": {name: int((labels[keep] == value).sum()) for value, name in
                                   ((1, "necrosis"), (0, "not"), (LEFT_OUT, "left out"))},
        }
        s = summary[lobe]
        print(f"{lobe}: {s['tiles']:,} tiles, {s['tiles_with_necrosis']:,} with necrosis, {s['tiles_kept']:,} kept; "
              f"patches {values}{' (left out whole)' if left_out else ''}", flush=True)
    if not kept:
        raise SystemExit("no tile kept")

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "tiles").symlink_to((args.tiles / "tiles").resolve(), target_is_directory=True)
    animals = sorted({r["animal"] for r in kept})
    out_manifest = {
        **{k: v for k, v in manifest.items() if k not in ("tiles", "n_tiles", "fields", "slides")},
        "written": datetime.now(UTC).isoformat(timespec="seconds"),
        "n_tiles": len(kept),
        "slides": sorted({r["slide"] for r in kept}),
        "animals": animals,
        "fields": {s: g for s, g in manifest["fields"].items() if any(r["slide"] == s for r in kept)},
        "kept": f"every tile holding a necrosis patch, plus {args.rest} of the others per lobe ({rng_note}); "
                f"lobes left out whole: {sorted(args.leave_out)}",
        "source_manifest": str(source.resolve()),
        "source_manifest_sha256": sha256(source),
        "tiles": kept,
    }
    (args.out / "manifest.json").write_text(json.dumps(out_manifest, indent=1))

    labels_dir = args.out / "labels"
    labels_dir.mkdir()
    labels = np.concatenate([p["labels"] for p in parts])
    np.save(labels_dir / "patch_labels.npy", labels)
    np.save(labels_dir / "patch_tissue.npy", np.concatenate([p["tissue"] for p in parts]))
    np.save(labels_dir / "patch_inside.npy", np.concatenate([p["inside"] for p in parts]))
    np.save(labels_dir / "patch_edge_um.npy", np.concatenate([p["edge"] for p in parts]))
    (labels_dir / "patch_labels_tiles.txt").write_text("\n".join(r["tile"] for r in kept) + "\n")
    counts: dict[str, Counter] = {a: Counter() for a in animals}
    for row, tile in zip(kept, labels, strict=True):
        values, n = np.unique(tile, return_counts=True)
        counts[row["animal"]].update(dict(zip(values.tolist(), n.tolist(), strict=True)))
    named = {1: "necrosis", 0: "not necrosis", LEFT_OUT: "left out"}
    level = {r["level"] for r in kept}
    size = {r["size_px"] for r in kept}
    written = {g["written_um_per_px"] for g in out_manifest["fields"].values()}
    written_px = {g["written_px"] for g in out_manifest["fields"].values()}
    if len(level) != 1 or len(size) != 1 or len(written) != 1 or len(written_px) != 1:
        raise SystemExit(f"tiles at levels {sorted(level)}, {sorted(size)} px, written at {sorted(written)} um "
                         f"and {sorted(written_px)} px")
    meta = {
        "written": datetime.now(UTC).isoformat(timespec="seconds"),
        "code": code_version(Path(__file__)),
        "label": "necrosis",
        "rule": (f"necrosis: at least {HALF} of the patch inside the checked lobe label; not: at least {HALF} of the "
                 f"patch measured liver (inside the outline, outside lumina, on the liver mask) outside the label; "
                 f"left out: everything else, every patch whose centre lies within {args.band_um} um of the label's "
                 f"edge, and the lobes {sorted(args.leave_out)} whole. Set from the stored float16 files."),
        "band_um": args.band_um,
        "rest": args.rest,
        "seed": SEED,
        "leave_out": sorted(args.leave_out),
        "grid": [GRID, GRID],
        "values": {str(k): v for k, v in named.items()},
        "files": {
            "patch_labels.npy": "int8, tiles x row x col, the rule above",
            "patch_tissue.npy": "float16, share of the patch in measured liver",
            "patch_inside.npy": "float16, share of the patch inside the checked lobe label",
            "patch_edge_um.npy": "float16, patch centre to the label's edge in um (inside or outside), inf in a lobe "
                                 "without label",
            "patch_labels_tiles.txt": "the manifest's tile order, which embeddings.npy and patches.npy share",
        },
        "geometry": {
            "patch_order": "row r from the tile's top, column c from its left, edges at r * size_px / 28",
            "input": "the whole tile resized to the encoder input, no crop, as embed_tiles.py does",
            "level": sorted(level),
            "size_px": sorted(written_px),  # the tile images as written, which predict_slide_patches.py compares
            "um_per_px": {r["slide"]: next(iter(written)) for r in kept},
            "cut": {"level_size_px": sorted(size), "written_um_per_px": sorted(written)},
        },
        "n_tiles": len(kept),
        "counts": {named[k]: int((labels == k).sum()) for k in named},
        "counts_per_animal": {a: {named[k]: c.get(k, 0) for k in named} for a, c in counts.items()},
        "lobes": summary,
        "inputs": {
            "manifest": str(args.out / "manifest.json"),
            "tiles": str(source.resolve()),
            "tiles_sha256": sha256(source),
            "labels": str(args.labels.resolve()),
            "labels_sha256": inputs,
        },
    }
    (labels_dir / "patch_labels_meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(f"{len(kept):,} of {len(manifest['tiles']):,} tiles kept from {len(lobes)} lobes of {len(animals)} animals "
          f"to {args.out}; {meta['counts']}", flush=True)


if __name__ == "__main__":
    main()
