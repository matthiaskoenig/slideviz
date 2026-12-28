"""Fat and micro cutoffs of the whole-slide fat maps from the labelled fields, each animal held out.

    uv run --no-sync python scripts/steatosis_cutoffs.py --fat <fat maps> --micro <micro-in-fat maps> \
        --fields <fields.tsv> --masks <fat_patch_labels.py out>/masks --out <folder>

Per field: the fat label (macro or micro) and the micro label, and the fat map's and the micro map's mean scores on
the field, each map pixel repeated onto the field's level-0 pixels (each map from the head fitted without the field's
animal). Fat call: fat score at or above the fat cutoff. Micro call: a fat call with the micro score at or above the
micro cutoff. Shares are of the field. Each animal in turn is held out: the fat cutoff with the least mean absolute
fat-share error on the other animals, then the micro cutoff with the least mean absolute micro-share error there at
that fat cutoff, both scored on the held animal. Two options: one cutoff pair for all species ("shared"), and one per
species chosen on the other animals of that species ("species"). Writes grid.tsv (field x cutoff), held_out.tsv
(animal x option) and summary.json (errors per option, the cutoffs chosen on all animals).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

CUTOFFS = np.round(np.arange(0.30, 0.8751, 0.025), 3)


def read_mask(path: Path, key: str) -> np.ndarray:
    """One packed mask of a field file as a boolean array."""
    with np.load(path) as stored:
        shape = tuple(int(v) for v in stored["shape"])
        return np.unpackbits(stored[key], count=shape[0] * shape[1]).reshape(shape).astype(bool)


def field_scores(path: Path, top_l0: int, left_l0: int, size_l0: int) -> tuple[np.ndarray, float]:
    """A map's mean scores on a field, repeated onto level-0 pixels, and the map's own cutoff."""
    with np.load(path) as stored:
        meta = json.loads(str(stored["meta"]))
        factor = round(2 ** meta["level"])
        top, left = meta["origin_level_rc"]
        r0, c0, size = top_l0 // factor - top, left_l0 // factor - left, size_l0 // factor
        part = stored["mean"][r0:r0 + size, c0:c0 + size]
    if part.shape != (size, size):
        raise SystemExit(f"{path.name}: the field leaves the map frame")
    return np.repeat(np.repeat(np.nan_to_num(part), factor, 0), factor, 1), float(meta["cutoff"])


def field_table(fat: np.ndarray, micro: np.ndarray, label: np.ndarray, label_micro: np.ndarray) -> dict:
    """Fat share and Dice per fat cutoff, micro share per fat and micro cutoff, all in % of the field."""
    fat_pct, dice = [], []
    micro_pct = np.zeros((len(CUTOFFS), len(CUTOFFS)))
    for i, cut in enumerate(CUTOFFS):
        call = fat >= cut
        fat_pct.append(100 * call.mean())
        dice.append(2 * (call & label).sum() / max(call.sum() + label.sum(), 1))
        inside = micro[call]
        micro_pct[i] = [100 * (inside >= m).sum() / call.size for m in CUTOFFS]
    return {"fat_pct": np.array(fat_pct), "dice": np.array(dice), "micro_pct": micro_pct,
            "label_fat_pct": 100 * label.mean(), "label_micro_pct": 100 * label_micro.mean()}


def pick(tables: list[dict]) -> tuple[int, int]:
    """Fat cutoff index with the least mean absolute fat error, then micro index with the least micro error there."""
    fat_error = np.mean([np.abs(t["fat_pct"] - t["label_fat_pct"]) for t in tables], axis=0)
    i = int(np.argmin(fat_error))
    micro_error = np.mean([np.abs(t["micro_pct"][i] - t["label_micro_pct"]) for t in tables], axis=0)
    return i, int(np.argmin(micro_error))


def main() -> None:
    """Score every field over the cutoff grid, hold out each animal under both options, write the tables."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fat", type=Path, required=True)
    parser.add_argument("--micro", type=Path, required=True)
    parser.add_argument("--fields", type=Path, required=True)
    parser.add_argument("--masks", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with args.fields.open() as handle:
        fields = list(csv.DictReader(handle, delimiter="\t"))
    if len({f["animal_id"] for f in fields}) != len(fields):
        raise SystemExit("an animal has more than one field")
    tables, missing, grid = {}, [], []
    for f in fields:
        paths = [d / f"{f['slide']}_patch_slide.npz" for d in (args.fat, args.micro)]
        if not all(p.exists() for p in paths):
            missing.append(f["slide"])
            continue
        box = int(f["top_l0"]), int(f["left_l0"]), int(f["size_px_l0"])
        (fat, own_fat), (micro, own_micro) = (field_scores(p, *box) for p in paths)
        mask = args.masks / f"{f['field']}.npz"
        micro_label = read_mask(mask, "micro")
        t = field_table(fat, micro, read_mask(mask, "macro") | micro_label, micro_label)
        t |= {"field": f["field"], "slide": f["slide"], "species": f["species"], "group": f["group"],
              "own": (own_fat, own_micro)}
        tables[f["animal_id"]] = t
        for i, cut in enumerate(CUTOFFS):
            grid.append({"animal": f["animal_id"], "field": f["field"], "species": f["species"], "cutoff": cut,
                         "label_fat_pct": round(t["label_fat_pct"], 2), "map_fat_pct": round(t["fat_pct"][i], 2),
                         "dice": round(t["dice"][i], 3)})
        print(f"{f['field']}: label fat {t['label_fat_pct']:.1f} %, micro {t['label_micro_pct']:.1f} %", flush=True)
    if missing:
        print(f"no maps for {len(missing)} field slides: {' '.join(missing)}", flush=True)

    held, summary = [], {"cutoff_grid": CUTOFFS.tolist(), "fields_scored": len(tables), "missing": missing}
    for option in ("shared", "species"):
        for animal, t in tables.items():
            others = [u for a, u in tables.items()
                      if a != animal and (option == "shared" or u["species"] == t["species"])]
            if not others:
                continue
            i, m = pick(others)
            held.append({"option": option, "animal": animal, "field": t["field"], "species": t["species"],
                         "fat_cutoff": CUTOFFS[i], "micro_cutoff": CUTOFFS[m],
                         "label_fat_pct": round(t["label_fat_pct"], 2), "map_fat_pct": round(t["fat_pct"][i], 2),
                         "fat_error": round(t["fat_pct"][i] - t["label_fat_pct"], 2), "dice": round(t["dice"][i], 3),
                         "label_micro_pct": round(t["label_micro_pct"], 2),
                         "map_micro_pct": round(t["micro_pct"][i, m], 2),
                         "micro_error": round(t["micro_pct"][i, m] - t["label_micro_pct"], 2)})
        rows = [r for r in held if r["option"] == option]
        fatty = [r for r in rows if r["label_fat_pct"] >= 1]
        groups = {"shared": {"all": list(tables.values())}}.get(option) or \
            {s: [t for t in tables.values() if t["species"] == s]
             for s in sorted({t["species"] for t in tables.values()})}
        summary[option] = {
            "held_out_animals": len(rows),
            "mean_abs_fat_error": round(float(np.mean([abs(r["fat_error"]) for r in rows])), 2) if rows else None,
            "mean_abs_micro_error": round(float(np.mean([abs(r["micro_error"]) for r in rows])), 2) if rows else None,
            "mean_dice_fatty_fields": round(float(np.mean([r["dice"] for r in fatty])), 3) if fatty else None,
            "per_species_abs_fat_error": {s: round(float(np.mean([abs(r["fat_error"]) for r in rows
                                                                   if r["species"] == s])), 2)
                                          for s in sorted({r["species"] for r in rows})},
            "cutoffs_on_all": {g: dict(zip(("fat", "micro"), (float(CUTOFFS[k]) for k in pick(ts)), strict=True))
                               for g, ts in groups.items()}}
        print(option, json.dumps(summary[option]), flush=True)
    for name, rows in (("grid.tsv", grid), ("held_out.tsv", held)):
        with (args.out / name).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
            writer.writeheader()
            writer.writerows(rows)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")


if __name__ == "__main__":
    main()
