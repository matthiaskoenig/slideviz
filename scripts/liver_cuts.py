"""Liver masks after the hand calls: whole reference pieces called by hand, and the liver head's checked cuts.

    uv run python scripts/liver_cuts.py pieces --answers <hand answers.tsv> --masks <reference liver masks> \
        --out <masks>
    uv run python scripts/liver_cuts.py cuts --reference <reference liver masks> [--stains <liver_call.py masks>] \
        --head <liver_head.py output> --answers <cut answers.tsv> [...] --out <dir>

pieces: every mask of --masks is copied to --out; an answer row of the reference sheet (columns id, ds, slide, piece,
answer; ds ref) with liver or not liver sets that piece's call and its pixels in the liver. Writes
<out>/reference_calls.json.

cuts: writes <out>/masks/<stem>_liver.npz for every reference mask and every stain mask, a stain mask taking the place
of a reference mask of the same stem. On a slide with rows answered cut (columns id, slide, piece, answer), the liver
leaves where the head's filled score, interpolated onto the mask grid, is under THRESHOLD, inside the head's cut cells
grown by one cell and inside the row's piece. The piece's call becomes mixed, or not liver when no liver is left.
Writes <out>/head_cuts.json (per cut piece: mm2 removed, liver left, answer rows).
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from slideviz.analysis.pieces import LiverMask, read_liver, write_liver

THRESHOLD = 0.5


def read_tsv(path: Path) -> list[dict]:
    """Rows of a tab-separated file."""
    with path.open() as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def call_pieces(args: argparse.Namespace) -> None:
    """Copy the reference masks and apply the hand calls on whole pieces."""
    args.out.mkdir(parents=True, exist_ok=False)
    for path in sorted(args.masks.glob("*_liver.npz")):
        shutil.copy2(path, args.out / path.name)
    log = []
    for row in read_tsv(args.answers):
        path = args.out / f"{row['slide']}_liver.npz"
        if row["ds"] != "ref" or not path.exists():
            continue
        entry = {"id": row["id"], "slide": row["slide"], "piece": int(row["piece"]), "answer": row["answer"]}
        if row["answer"] not in ("liver", "not liver"):
            log.append({**entry, "applied": False})
            continue
        mask = read_liver(path, row["slide"])
        liver, meta = mask.liver.copy(), json.loads(json.dumps(mask.meta))
        piece = next(p for p in meta["pieces"] if p["id"] == int(row["piece"]))
        inside = mask.pieces == piece["id"]
        log.append({**entry, "applied": True, "was": piece["call"], "was_in_liver": bool(liver[inside].any()),
                    "area_mm2": piece["area_mm2"]})
        liver[inside] = row["answer"] == "liver"
        piece["how"] = f"hand call (sheet {row['id']}); was {piece['call']}: {piece['how']}"
        piece["call"] = row["answer"]
        write_liver(path, LiverMask(liver, mask.pieces, meta))
    (args.out / "reference_calls.json").write_text(json.dumps(log, indent=1) + "\n")
    print(f"{sum(e['applied'] for e in log)} of {len(log)} reference rows applied", flush=True)


def refined_cut(tiles: dict, mask: LiverMask, pieces: set[int]) -> np.ndarray:
    """Liver px to remove: interpolated score under THRESHOLD within the cut cells grown by one, in the given pieces."""
    tile_um, mask_um = json.loads(str(tiles["meta"]))["tile_um"], mask.meta["um_per_px"]
    score = np.where(np.isnan(tiles["filled"]), 1.0, tiles["filled"])
    area = ndi.binary_dilation(tiles["cut"], structure=np.ones((3, 3)))
    rows, cols = mask.liver.shape
    cell_y = (np.arange(rows) + 0.5) * mask_um / tile_um
    cell_x = (np.arange(cols) + 0.5) * mask_um / tile_um
    grid_y, grid_x = np.meshgrid(cell_y - 0.5, cell_x - 0.5, indexing="ij")
    interpolated = ndi.map_coordinates(score, [grid_y, grid_x], order=1, mode="nearest")
    region = area[np.ix_(np.clip(cell_y.astype(int), 0, area.shape[0] - 1),
                         np.clip(cell_x.astype(int), 0, area.shape[1] - 1))]
    return region & (interpolated < THRESHOLD) & mask.liver & np.isin(mask.pieces, list(pieces))


def apply_cuts(args: argparse.Namespace) -> None:
    """Gather the masks and take the approved cuts out of the liver."""
    approved: dict[str, dict[int, list[str]]] = {}
    for answers in args.answers:
        for row in read_tsv(answers):
            if row["answer"] == "cut":
                approved.setdefault(row["slide"], {}).setdefault(int(row["piece"]), []).append(row["id"])
    out = args.out / "masks"
    out.mkdir(parents=True, exist_ok=False)
    sources = {path.name: path for path in sorted(args.reference.glob("*_liver.npz"))}
    stains = {path.name: path for path in sorted(args.stains.glob("*_liver.npz"))} if args.stains else {}
    replaced = sorted(set(sources) & set(stains))
    sources.update(stains)
    for name, path in sources.items():
        shutil.copy2(path, out / name)
    log = {"sources": {"reference": str(args.reference), "stains": str(args.stains) if args.stains else None},
           "head": str(args.head), "masks": len(sources), "stain_over_reference": replaced, "cuts": []}
    for stem, pieces in approved.items():
        target = out / f"{stem}_liver.npz"
        if not target.exists():
            continue
        mask = read_liver(target, stem)
        with np.load(args.head / "tiles" / f"{stem}.npz") as stored:
            tiles = {key: stored[key] for key in stored.files}
        cut = refined_cut(tiles, mask, set(pieces))
        liver = mask.liver & ~cut
        meta = json.loads(json.dumps(mask.meta))
        px_mm2 = (mask.meta["um_per_px"] / 1000) ** 2
        for entry in meta["pieces"]:
            if entry["id"] not in pieces:
                continue
            inside = mask.pieces == entry["id"]
            removed, left = float((cut & inside).sum() * px_mm2), bool((liver & inside).any())
            entry["call"] = "mixed" if left else "not liver"
            entry["how"] = (f"{entry['how']}; liver head cut {removed:.2f} mm2 (cut answers "
                            f"{', '.join(pieces[entry['id']])}, checked by eye)")
            log["cuts"].append({"slide": stem, "piece": entry["id"], "removed_mm2": round(removed, 3),
                                "liver_left": left, "rows": pieces[entry["id"]]})
        write_liver(target, LiverMask(liver, mask.pieces, meta))
    (args.out / "head_cuts.json").write_text(json.dumps(log, indent=1) + "\n")
    print(f"{len(sources)} masks, {len(replaced)} stain over reference, "
          f"{len({c['slide'] for c in log['cuts']})} slides cut, "
          f"{sum(c['removed_mm2'] for c in log['cuts']):.2f} mm2", flush=True)


def main() -> None:
    """Run one of the two steps."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    steps = parser.add_subparsers(dest="step", required=True)
    pieces = steps.add_parser("pieces", help="hand calls on whole reference pieces")
    pieces.add_argument("--answers", type=Path, required=True)
    pieces.add_argument("--masks", type=Path, required=True)
    pieces.add_argument("--out", type=Path, required=True)
    pieces.set_defaults(run=call_pieces)
    cuts = steps.add_parser("cuts", help="final masks with the checked cuts of the liver head")
    cuts.add_argument("--reference", type=Path, required=True)
    cuts.add_argument("--stains", type=Path, default=None)
    cuts.add_argument("--head", type=Path, required=True)
    cuts.add_argument("--answers", type=Path, nargs="+", required=True)
    cuts.add_argument("--out", type=Path, required=True)
    cuts.set_defaults(run=apply_cuts)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
