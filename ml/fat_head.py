"""Fat head: the held-out scores of train_patch_head.py per field, one head on every labelled animal, and its map of all gold fields.

AUROC is left empty on a field whose patch labels hold one class. False fat (model fat where the hand labels hold
none) and missed fat (hand-labelled fat the model leaves out) are shares of the field, on level-0 pixels and on
patches, for the held-out heads and for the head on all. --run reads tiles and embeddings through the run's links.

    cd ~/Projects/slideviz/ml && uv run --no-sync python fat_head.py --run <run> --heads <run>/heads_<name> \
        --labels <run>/patch_labels/fat_union --gold <gold fields> --out <run>/fat_head_<name>

Held out: each labelled field scored by the head fitted without its animal (train_patch_head.py), at that head's
cutoff. One head on all labelled animals: train_patch_head.fit on its whole training sample; its cutoff is the one
whose mean absolute fat area error over the held-out animals, each scored by the head without it, is lowest (the
nested rule one level up). Patch calls become level-0 pixels as the necrosis map places them (pixel_patch), each
level-1 pixel covering 2 x 2 level-0 pixels. DSC and IoU per field on patches (against the patch labels) and on
level-0 pixels (against the hand pixel labels). Writes scores.npz (per field 112 x 112 patch scores: all_<field> for the
one head on all, held_<field> for the held-out heads), fields.tsv and fat_head.json.
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from predict_slide_patches import pixel_patch
from sklearn.metrics import roc_auc_score
from train_necrosis import CUTOFFS, area_error
from train_patch_head import fit, overlap, patch_score

FIELD_PX = 1320
GRID = 28


def read_bits(path: Path, keys: tuple[str, ...]) -> dict[str, np.ndarray]:
    """Named packed-bit level-0 masks from an npz with a meta shape."""
    with np.load(path) as stored:
        h, w = json.loads(str(stored["meta"]))["shape"]
        return {k: np.unpackbits(stored[k], count=h * w).reshape(h, w).astype(bool) for k in keys}


def field_map(scores: np.ndarray, rows: list[dict], offsets: dict) -> np.ndarray:
    """A field's 112 x 112 patch scores from its 16 tiles' 28 x 28, placed by their offsets."""
    out = np.full((4 * GRID, 4 * GRID), np.nan, np.float32)
    size = rows[0]["size_px"]
    for s, row in zip(scores, rows, strict=True):
        r0, c0 = offsets[row["tile"]]
        i, j = r0 // (2 * size), c0 // (2 * size)
        out[i * GRID:(i + 1) * GRID, j * GRID:(j + 1) * GRID] = s
    return out


def to_pixels(patch_map: np.ndarray, size: int) -> np.ndarray:
    """A field's patch map on level-0 pixels: tile by tile, each level-0 pixel takes its level-1 pixel's patch."""
    pick = pixel_patch(size, GRID)[np.arange(2 * size) // 2]
    tiles = FIELD_PX // (2 * size)
    out = np.empty((FIELD_PX, FIELD_PX), patch_map.dtype)
    for i in range(tiles):
        for j in range(tiles):
            block = patch_map[i * GRID:(i + 1) * GRID, j * GRID:(j + 1) * GRID]
            out[i * 2 * size:(i + 1) * 2 * size, j * 2 * size:(j + 1) * 2 * size] = block[np.ix_(pick, pick)]
    return out


def main() -> None:
    """Score held out per field, fit the head on all, map every field and write the tables."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--heads", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--gold", type=Path, required=True, help="gold fields: fields.tsv and masks/")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=16)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((args.run / "tiles" / "manifest.json").read_text())
    rows = manifest["tiles"]
    (size,) = {r["size_px"] for r in rows}
    offsets = json.loads((args.run / "patch_labels" / "offsets.json").read_text())
    with (args.gold / "fields.tsv").open() as handle:
        fields = {r["slide"]: r for r in csv.DictReader(handle, delimiter="\t")}
    results = json.loads((args.heads / "patch_head_results.json").read_text())
    heads = np.load(args.heads / "heads.npz")
    names = heads["animals"].tolist()
    labelled_meta = json.loads((Path(results["inputs"]["embeddings"]) / "embeddings_meta.json").read_text())
    labelled_dir = Path(results["inputs"]["embeddings"])
    lab_patches = np.load(labelled_dir / "patches.npy", mmap_mode="r")
    lab_animals = np.array((labelled_dir / "animals.txt").read_text().split())
    lab_tiles = (labelled_dir / "tiles.txt").read_text().split()
    labels = np.load(args.labels / "patch_labels.npy")

    # held out: each animal's tiles by the head without it, in float32
    held = np.zeros(labels.shape, np.float32)
    for k, a in enumerate(names):
        part = np.flatnonzero(lab_animals == a)
        held[part] = patch_score(lab_patches[part], heads["mean"][k], heads["scale"][k], heads["coef"][k],
                                 heads["intercept"][k])
    stored = np.load(args.heads / "patch_scores.npy")
    differ = int((held.astype(np.float16) != stored).sum())
    if differ:
        raise SystemExit(f"held-out scores differ from train_patch_head.py's stored ones on {differ} patches")

    # one head on all labelled animals, its cutoff from the held-out animals
    trace = np.array([[area_error(held[lab_animals == a].ravel(), labels[lab_animals == a].ravel() == 1, c)
                       for c in CUTOFFS] for a in names])
    cutoff = float(CUTOFFS[int(np.argmin(trace.mean(axis=0)))])
    head = fit((args.heads, (), args.threads))
    all_patches = np.load(args.run / "embeddings" / "patches.npy", mmap_mode="r")
    all_tiles = (args.run / "embeddings" / "tiles.txt").read_text().split()
    if [r["tile"] for r in rows] != all_tiles:
        raise SystemExit("the embedding cache lists other tiles than the tile manifest")
    scores = np.zeros((len(rows), GRID, GRID), np.float32)
    for start in range(0, len(rows), 64):
        scores[start:start + 64] = patch_score(all_patches[start:start + 64], head["mean"], head["scale"],
                                               head["coef"], head["intercept"])

    maps, table = {}, []
    for slide, field in fields.items():
        index = [i for i, r in enumerate(rows) if r["slide"] == slide]
        part_rows = [rows[i] for i in index]
        all_map = field_map(scores[index], part_rows, offsets)
        maps[f"all_{field['field']}"] = all_map
        called = to_pixels(all_map >= cutoff, size)
        pre = read_bits(args.gold / "masks" / f"{field['field']}.npz", ("droplet",))["droplet"]
        row = {"field": field["field"], "group": field["group"], "animal": field["animal_id"],
               "grade_lab": field["grade_lab"], "model_all_pct": round(100 * float(called.mean()), 2),
               "model_all_patches_pct": round(100 * float((all_map >= cutoff).mean()), 2),
               "droplet_rule_pct": round(100 * float(pre.mean()), 2),
               "model_on_rule_pct": round(100 * float((called & pre).sum() / max(pre.sum(), 1)), 1),
               "model_off_rule_pct": round(100 * float((called & ~pre).sum() / max(called.sum(), 1)), 1)}
        hand_path = args.run / "labels" / f"{field['field']}.npz"
        if hand_path.exists():
            k = names.index(field["animal_id"])
            lab_index = [lab_tiles.index(r["tile"]) for r in part_rows]
            held_map = field_map(held[lab_index], part_rows, offsets)
            label_map = field_map(labels[lab_index].astype(np.float32), part_rows, offsets) == 1
            maps[f"held_{field['field']}"] = held_map
            fold_cut = float(heads["cutoff"][k])
            held_px = to_pixels(held_map >= fold_cut, size)
            hand = read_bits(hand_path, ("fat_union",))["fat_union"]
            dsc_p, iou_p = overlap(label_map, held_map >= fold_cut)
            dsc_x, iou_x = overlap(hand, held_px)
            dsc_a, iou_a = overlap(hand, called)
            held_call = held_map >= fold_cut
            two_classes = len(np.unique(label_map)) == 2
            row |= {"held_cutoff": fold_cut, "hand_pct": round(100 * float(hand.mean()), 2),
                    "patch_label_pct": round(100 * float(label_map.mean()), 2),
                    "held_pct": round(100 * float(held_px.mean()), 2),
                    "held_patches_pct": round(100 * float(held_call.mean()), 2),
                    "held_dsc_patch": dsc_p, "held_iou_patch": iou_p, "held_dsc_px": dsc_x, "held_iou_px": iou_x,
                    "held_false_fat_px_pct": round(100 * float((held_px & ~hand).mean()), 2),
                    "held_missed_fat_px_pct": round(100 * float((hand & ~held_px).mean()), 2),
                    "held_false_fat_patch_pct": round(100 * float((held_call & ~label_map).mean()), 2),
                    "held_missed_fat_patch_pct": round(100 * float((label_map & ~held_call).mean()), 2),
                    "all_dsc_px_seen": dsc_a, "all_iou_px_seen": iou_a,
                    "all_false_fat_px_pct_seen": round(100 * float((called & ~hand).mean()), 2),
                    "held_auroc_patch": (round(float(roc_auc_score(label_map.ravel(), held_map.ravel())), 4)
                                         if two_classes else "")}
        table.append(row)
        print({k: v for k, v in row.items() if k not in ("grade_lab",)}, flush=True)

    np.savez_compressed(args.out / "scores.npz", **maps)
    keys = list(dict.fromkeys(k for r in table for k in r))
    with (args.out / "fields.tsv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, keys, delimiter="\t", restval="")
        writer.writeheader()
        writer.writerows(table)
    np.savez(args.out / "head_all.npz", mean=head["mean"], scale=head["scale"], coef=head["coef"],
             intercept=head["intercept"], cutoff=cutoff, animals=np.array(names))
    record = {
        "written": datetime.now(UTC).isoformat(timespec="seconds"),
        "heads": str(args.heads), "labels": str(args.labels), "embeddings": str(args.run / "embeddings"),
        "labelled_embeddings_written": labelled_meta["written"],
        "held_scores_match_stored": True,
        "head_all": {"animals": names, "n_train": head["n_train"], "n_iter": head["n_iter"], "cutoff": cutoff,
                     "cutoff_rule": "lowest mean absolute fat area error over the held-out animals, each scored "
                                    "by the head without it, on all its patches",
                     "cutoff_trace": [{"cutoff": float(c), "mean_abs_area_error": round(float(m), 4)}
                                      for c, m in zip(CUTOFFS, trace.mean(axis=0), strict=True)]},
        "held_cutoffs": dict(zip(names, heads["cutoff"].tolist(), strict=True)),
        "fields": table,
    }
    (args.out / "fat_head.json").write_text(json.dumps(record, indent=1) + "\n")


if __name__ == "__main__":
    main()
