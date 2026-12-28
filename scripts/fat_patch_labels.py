"""Patch labels of the fat head and the micro-in-fat head from the checked macro, micro and vessel masks of the fields.

    uv run --no-sync python scripts/fat_patch_labels.py --tiles <export_field_tiles.py output> --fields <fields.tsv> \
        --masks <folder of <field>.npz> --embeddings <embed_tiles.py --patches output> --out <folder>

--fields has one row per field: field, slide, animal_id, top_l0, left_l0, um_per_px_l0. --masks holds <field>.npz with
macro, micro and vessel as packed bits and shape, on the field's level-0 pixels. Macro and micro keep their
8-connected pieces of at least MIN_UM2. A level-1 pixel is the mean of its 2 x 2 level-0 pixels; patch shares by
patch_labels.patch_weights. Writes into --out:
- fat/: label 1 where at least HALF of the patch is macro or micro, else 0; every patch counted;
- micro_in_fat/: the tiles of the fields with at least MICRO_MIN_UM2 fat; on fat patches 1 where the patch holds more
  micro than macro, else 0; other patches -1 and not counted;
- both with patch_macro.npy and patch_micro.npy (class shares per patch) and the tile geometry;
- embeddings_fat/ and embeddings_micro_in_fat/: the labelled tiles of --embeddings in the labels' tile order;
- vessels_mined.npz: tile, patch and animal of every patch at least HALF vessel and labelled not fat, for
  train_patch_head.py's mined=;
- masks/<field>.npz: the kept macro and micro masks.
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from patch_labels import GRID, HALF, patch_weights
from scipy.ndimage import label

from slideviz.data.provenance import code_version

MIN_UM2 = 20.0  # smallest macro or micro piece kept
MICRO_MIN_UM2 = 1000.0  # fat a field needs to enter the micro-in-fat labels
CONNECTIVITY = np.ones((3, 3), bool)
CLASSES = ("macro", "micro")


def to_level1(a: np.ndarray) -> np.ndarray:
    """Level-0 array as level-1 2 x 2 means (float32)."""
    h, w = a.shape[0] // 2, a.shape[1] // 2
    return a[:2 * h, :2 * w].reshape(h, 2, w, 2).astype(np.float32).mean(axis=(1, 3))


def kept(mask: np.ndarray, um: float) -> np.ndarray:
    """The mask without its 8-connected pieces under MIN_UM2."""
    labelled, n = label(mask, structure=CONNECTIVITY)
    small = np.bincount(labelled.ravel(), minlength=n + 1) * um * um < MIN_UM2
    small[0] = False
    return mask & ~small[labelled]


def read_mask(path: Path, key: str) -> np.ndarray:
    """One packed mask of a field file as a boolean array."""
    with np.load(path) as stored:
        shape = tuple(int(v) for v in stored["shape"])
        return np.unpackbits(stored[key], count=shape[0] * shape[1]).reshape(shape).astype(bool)


def patch_shares(mask: np.ndarray, rows: list[dict], fields: dict, weights: np.ndarray) -> np.ndarray:
    """Share of each patch of each tile covered by a field mask."""
    out = []
    for row in rows:
        field, size = fields[row["slide"]], row["size_px"]
        r0, c0 = 2 * row["y"] - int(field["top_l0"]), 2 * row["x"] - int(field["left_l0"])
        if r0 % (2 * size) or c0 % (2 * size) or r0 < 0 or c0 < 0:
            raise SystemExit(f"{row['tile']}: tile at level-0 offset {r0, c0}, off the field's tile grid")
        window = to_level1(mask[field["field"]][r0:r0 + 2 * size, c0:c0 + 2 * size])
        out.append(weights @ window @ weights.T)
    return np.stack(out).astype(np.float32)


def write_labels(out: Path, labels: np.ndarray, tissue: np.ndarray, shares: dict, rows: list[dict], fields: dict,
                 rule: str, values: dict, geometry: dict, script: Path) -> None:
    """One patch label folder as train_patch_head.py and predict_slide_patches.py read it."""
    out.mkdir(parents=True)
    np.save(out / "patch_labels.npy", labels.astype(np.int8))
    np.save(out / "patch_tissue.npy", tissue.astype(np.float16))
    for c in CLASSES:
        np.save(out / f"patch_{c}.npy", shares[c].astype(np.float16))
    (out / "patch_labels_tiles.txt").write_text("\n".join(r["tile"] for r in rows) + "\n")
    counts = {}
    for slide in dict.fromkeys(r["slide"] for r in rows):
        part = [k for k, r in enumerate(rows) if r["slide"] == slide]
        counted = tissue[part] >= HALF
        counts[fields[slide]["field"]] = {"animal": fields[slide]["animal_id"], "tiles": len(part),
                                          "counted": int(counted.sum()),
                                          **{str(v): int(((labels[part] == v) & counted).sum()) for v in (0, 1)}}
    meta = {"written": datetime.now(UTC).isoformat(timespec="seconds"), "code": code_version(script), "rule": rule,
            "band_um": 0.0, "grid": [GRID, GRID], "values": values, "geometry": geometry, "counts": counts}
    (out / "patch_labels_meta.json").write_text(json.dumps(meta, indent=1) + "\n")


def write_subset(cache: Path, labels: Path, out: Path) -> None:
    """The labelled tiles of an embedding cache, in the labels' tile order, as a cache of its own."""
    names = (cache / "tiles.txt").read_text().split()
    wanted = (labels / "patch_labels_tiles.txt").read_text().split()
    index = np.array([names.index(t) for t in wanted])
    animals = np.array((cache / "animals.txt").read_text().split())[index]
    meta = json.loads((cache / "embeddings_meta.json").read_text())
    out.mkdir(parents=True)
    np.save(out / "patches.npy", np.load(cache / "patches.npy", mmap_mode="r")[index])
    np.save(out / "embeddings.npy", np.load(cache / "embeddings.npy")[index])
    (out / "animals.txt").write_text("\n".join(animals) + "\n")
    (out / "tiles.txt").write_text("\n".join(wanted) + "\n")
    listed = list(dict.fromkeys(animals.tolist()))
    meta |= {"n_tiles": len(index), "animals": listed,
             "tiles_per_animal": {a: int((animals == a).sum()) for a in listed},
             "subset_of": str(cache), "subset_rule": f"the tiles listed in {labels}"}
    (out / "embeddings_meta.json").write_text(json.dumps(meta, indent=2) + "\n")


def main() -> None:
    """Write the kept masks, both label folders, their embedding caches and the mined vessel patches."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tiles", type=Path, required=True)
    parser.add_argument("--fields", type=Path, required=True)
    parser.add_argument("--masks", type=Path, required=True)
    parser.add_argument("--embeddings", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists")
    manifest = json.loads((args.tiles / "manifest.json").read_text())
    rows = manifest["tiles"]
    with args.fields.open() as handle:
        fields = {r["slide"]: r for r in csv.DictReader(handle, delimiter="\t")}
    tile_fields = manifest["fields"].values()
    geometry = {"patch_order": "row r from the tile's top, column c from its left, edges at r * size_px / 28",
                "input": "the whole tile resized to the encoder input, no crop, as embed_tiles.py does",
                "level": sorted({g["level"] for g in tile_fields}),
                "size_px": sorted({g["size_px"] for g in tile_fields}),
                "um_per_px": {g["slide"]: g["um_per_px"] for g in tile_fields}}
    (size,) = geometry["size_px"]

    (args.out / "masks").mkdir(parents=True)
    masks, vessels, fat_um2 = {c: {} for c in CLASSES}, {}, {}
    for field in fields.values():
        name, um = field["field"], float(field["um_per_px_l0"])
        path = args.masks / f"{name}.npz"
        for c in CLASSES:
            masks[c][name] = kept(read_mask(path, c), um)
        if (masks["macro"][name] & masks["micro"][name]).any():
            raise SystemExit(f"{name}: macro and micro overlap")
        vessels[name] = read_mask(path, "vessel")
        fat_um2[name] = float((masks["macro"][name] | masks["micro"][name]).sum()) * um * um
        np.savez_compressed(args.out / "masks" / f"{name}.npz", macro=np.packbits(masks["macro"][name]),
                            micro=np.packbits(masks["micro"][name]), shape=np.array(masks["macro"][name].shape))

    weights = patch_weights(size)
    shares = {c: patch_shares(masks[c], rows, fields, weights) for c in CLASSES}
    is_fat = shares["macro"] + shares["micro"] >= HALF
    fat = is_fat.astype(np.int8)
    script = Path(__file__)
    write_labels(args.out / "fat", fat, np.ones(fat.shape, np.float32), shares, rows, fields,
                 f"fat: at least {HALF} of the patch is macro or micro (pieces of at least {MIN_UM2} um2); every patch "
                 "counted", {"1": "fat", "0": "not fat"}, geometry, script)

    chosen = [i for i, r in enumerate(rows) if fat_um2[fields[r["slide"]]["field"]] >= MICRO_MIN_UM2]
    sub = {c: shares[c][chosen] for c in CLASSES}
    micro = np.where(is_fat[chosen], (sub["micro"] > sub["macro"]).astype(np.int8), -1).astype(np.int8)
    write_labels(args.out / "micro_in_fat", micro, is_fat[chosen].astype(np.float32), sub, [rows[i] for i in chosen],
                 fields, f"on fat patches of fields with at least {MICRO_MIN_UM2} um2 fat: 1 when the patch holds more "
                 "micro than macro, 0 otherwise; other patches -1 and not counted",
                 {"1": "micro", "0": "macro", "-1": "not fat"}, geometry, script)
    for rule in ("fat", "micro_in_fat"):
        write_subset(args.embeddings, args.out / rule, args.out / f"embeddings_{rule}")

    mined = (patch_shares(vessels, rows, fields, weights) >= HALF) & (fat == 0)
    tile, row, col = np.nonzero(mined)
    np.savez(args.out / "vessels_mined.npz", tile=tile, patch=row * GRID + col,
             animal=np.array([rows[t]["animal"] for t in tile]))
    print(f"{len(rows):,} tiles, {int(is_fat.sum()):,} fat patches; micro-in-fat: {len(chosen):,} tiles of "
          f"{len({rows[i]['slide'] for i in chosen})} fields, micro {int((micro == 1).sum()):,}, macro "
          f"{int((micro == 0).sum()):,}; {len(tile):,} vessel patches mined")


if __name__ == "__main__":
    main()
