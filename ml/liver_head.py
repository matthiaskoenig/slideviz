"""Liver head: a liver-or-not probe on the tile descriptions of whole slides, and the areas it cuts out of liver pieces.

    uv run --with-editable .. python liver_head.py \
        --set <name> tiles=<embed_slides.py output> sidecars=<folder> reference=<reference liver masks> \
            [stains=<liver_call.py masks>] [calls=<liver_call.tsv>] [answer_other=0.3] \
        [--set ...] --answers <hand answers.tsv> [--test <answer id> ...] --out <dir>

Label of a tile: the liver mask and piece under its centre. On a reference slide, liver pixels of pieces called liver
are liver and other pixels of pieces called not liver are not liver. On a stain slide (masks and call table of
liver_call.py), a piece called liver that lands LIVER_SHARE or more on reference liver and under LIVER_OTHER on other
reference tissue is liver; a piece called not liver that lands NOT_LIVER_OTHER or more on other reference tissue is
not liver. A hand answer (columns id, slide, piece, answer) of liver or not liver sets the label of its piece; with
answer_other a not-liver answer on a stain piece counts only from that share on other tissue. Pieces answered part
and the pieces of --test carry no label. At most PER_PIECE tiles per piece and label train the probe, a scaled
logistic regression. Every tile is scored by the probe fitted without its animal (FOLDS groups of animals, an animal
being its set name and the sidecar's animal_id or serial_block).

Cut areas, on the tile grid: liver and piece of a cell from the mask at its centre; the score is the mean of the
scored tiles over 3 x 3 cells, liver cells without a value filled from their neighbours FILL times. Connected cells
(8 neighbours) of one piece with a score under THRESHOLD form an area. It is cut when it covers CUT_MM2 or more, its
tiles' mean score is under MEAN_P and EDGE_SHARE or more of the cells around it hold no tissue.

Writes <out>/tiles/<stem>.npz (p, filled, cut, liver, piece, meta), <out>/cuts.tsv (one row per area of CUT_MM2 or
more, cut or not, with the reason) and <out>/head.json (counts, folds, agreement on the labelled tiles).
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from slideviz.analysis.pieces import read_liver

SET_KEYS = ("tiles", "sidecars", "reference", "stains", "calls", "answer_other")
FOLDS = 5
C = 0.05
MAX_ITER = 3000
PER_PIECE = 300
SEED = 0
LIVER_SHARE = 0.8
LIVER_OTHER = 0.05
NOT_LIVER_OTHER = 0.5
THRESHOLD = 0.5
CUT_MM2 = 0.5
MEAN_P = 0.15
EDGE_SHARE = 0.15
TISSUE_SHARE = 0.2
FILL = 3
NEIGHBOURS = np.ones((3, 3))


def read_tsv(path: Path) -> list[dict]:
    """Rows of a tab-separated file."""
    with path.open() as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def parse_set(spec: list[str]) -> dict:
    """One --set: its name and its folders, files and share."""
    name, options = spec[0], dict(item.split("=", 1) for item in spec[1:])
    if set(options) - set(SET_KEYS) or not {"tiles", "sidecars", "reference"} <= set(options):
        raise SystemExit(f"--set {' '.join(spec)}: NAME tiles= sidecars= reference= [stains=] [calls=] [answer_other=]")
    paths = {key: Path(options[key]) if key in options else None for key in SET_KEYS[:-1]}
    return {"name": name, **paths, "answer_other": float(options.get("answer_other", 0.0))}


def masks_of(group: dict) -> dict[str, tuple[Path, bool]]:
    """{stem: (mask path, is reference)}: the stain masks over the reference masks."""
    found = {}
    for folder, is_reference in ((group["reference"], True), (group["stains"], False)):
        for path in sorted(folder.glob("*_liver.npz")) if folder else []:
            found[path.name.removesuffix("_liver.npz")] = (path, is_reference)
    return found


def calls_of(group: dict) -> dict[tuple[str, int], dict]:
    """(slide, piece) -> its row of the call table."""
    if group["calls"] is None or not group["calls"].exists():
        return {}
    return {(row["slide"], int(row["piece"])): row for row in read_tsv(group["calls"])}


def animal_of(group: dict, stem: str) -> str:
    """Set name and animal of a slide, from its sidecar."""
    data = json.loads((group["sidecars"] / f"{stem}.json").read_text())
    return f"{group['name']}:{data.get('animal_id') or data.get('serial_block') or stem}"


def share(row: dict, key: str) -> float:
    """A share column as a float, 0 when empty."""
    return float(row.get(key) or 0.0)


def stain_label(row: dict | None, answer: dict | None, answer_other: float) -> int | None:
    """1 liver, 0 not liver, None no label, for a piece of a stain slide."""
    if answer is not None:
        if answer["answer"] == "liver":
            return 1
        if answer["answer"] == "not liver":
            return None if row is not None and share(row, "other_share") < answer_other else 0
        return None
    if row is None:
        return None
    if row["call"] == "liver" and share(row, "liver_share") >= LIVER_SHARE and share(row, "other_share") < LIVER_OTHER:
        return 1
    if row["call"] == "not liver" and share(row, "other_share") >= NOT_LIVER_OTHER:
        return 0
    return None


def load_slide(group: dict, path: Path, masks: dict, calls: dict, answers: dict, test: set) -> dict | None:
    """One slide's tile descriptions, labels (-1 none, 0 not liver, 1 liver) and mask, None without mask or tiles."""
    stem = path.name.removesuffix(".npz")
    with np.load(path) as stored:
        emb, centre, meta = stored["emb"], stored["centre_um"], json.loads(str(stored["meta"]))
    if stem not in masks or not len(emb):
        return None
    mask_path, is_reference = masks[stem]
    mask = read_liver(mask_path, stem)
    um = mask.meta["um_per_px"]
    rows = np.clip((centre[:, 0] / um).astype(int), 0, mask.liver.shape[0] - 1)
    cols = np.clip((centre[:, 1] / um).astype(int), 0, mask.liver.shape[1] - 1)
    piece, in_liver = mask.pieces[rows, cols].astype(int), mask.liver[rows, cols]
    called = {entry["id"]: entry.get("call") for entry in mask.meta["pieces"]}
    label = np.full(len(emb), -1, np.int8)
    for pid in np.unique(piece[piece > 0]):
        at, key = piece == pid, (stem, int(pid))
        if key in test:
            continue
        if not is_reference:
            value = stain_label(calls.get(key), answers.get(key), group["answer_other"])
            if value is not None:
                label[at] = value
        elif key in answers and answers[key]["answer"] in ("liver", "not liver"):
            label[at] = answers[key]["answer"] == "liver"
        elif called.get(int(pid)) == "liver":
            label[at & in_liver] = 1
        elif called.get(int(pid)) == "not liver":
            label[at & ~in_liver] = 0
    return {"stem": stem, "set": group["name"], "reference": is_reference, "meta": meta, "emb": emb.astype(np.float32),
            "label": label, "piece": piece, "centre": centre, "mask": mask, "animal": animal_of(group, stem)}


def training_pick(slides: list[dict]) -> np.ndarray:
    """True on the tiles that train: at most PER_PIECE per piece and label, drawn with SEED."""
    rng = np.random.default_rng(SEED)
    pick = np.zeros(sum(len(s["label"]) for s in slides), bool)
    start = 0
    for s in slides:
        for pid in np.unique(s["piece"]):
            for value in (0, 1):
                index = np.flatnonzero((s["piece"] == pid) & (s["label"] == value))
                if len(index):
                    pick[start + rng.choice(index, min(PER_PIECE, len(index)), replace=False)] = True
        start += len(s["label"])
    return pick


def held_out_scores(x: np.ndarray, y: np.ndarray, pick: np.ndarray, fold: np.ndarray) -> tuple[np.ndarray, list[dict]]:
    """Every tile's score from the probe fitted without its fold, and each fold's agreement on its labelled tiles."""
    p = np.full(len(x), np.nan, np.float32)
    folds = []
    for k in range(FOLDS):
        train, held = pick & (fold != k), fold == k
        probe = make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=MAX_ITER))
        p[held] = probe.fit(x[train], y[train]).predict_proba(x[held])[:, 1]
        labelled = held & (y >= 0)
        right = (p[labelled] >= THRESHOLD) == (y[labelled] == 1)
        folds.append({"fold": k, "train": int(train.sum()), "held": int(held.sum()),
                      "agree_liver": float(right[y[labelled] == 1].mean()),
                      "agree_not_liver": float(right[y[labelled] == 0].mean())})
        print(folds[-1], flush=True)
    return p, folds


def tissue_cells(pieces: np.ndarray, mask_um: float, tile_um: float, shape: tuple[int, int]) -> np.ndarray:
    """Tile cells holding TISSUE_SHARE or more tissue of the mask."""
    step = tile_um / mask_um
    rows = np.minimum((np.arange(pieces.shape[0]) / step).astype(int), shape[0] - 1)
    cols = np.minimum((np.arange(pieces.shape[1]) / step).astype(int), shape[1] - 1)
    index = (rows[:, None] * shape[1] + cols[None, :]).ravel()
    total = np.bincount(index, weights=(pieces > 0).ravel(), minlength=shape[0] * shape[1])
    count = np.bincount(index, minlength=shape[0] * shape[1])
    return (total / np.maximum(count, 1) >= TISSUE_SHARE).reshape(shape)


def at_cells(grid: np.ndarray, mask_um: float, tile_um: float, shape: tuple[int, int]) -> np.ndarray:
    """A mask grid sampled at the centres of the tile cells."""
    rows = np.clip(((np.arange(shape[0]) + 0.5) * tile_um / mask_um).astype(int), 0, grid.shape[0] - 1)
    cols = np.clip(((np.arange(shape[1]) + 0.5) * tile_um / mask_um).astype(int), 0, grid.shape[1] - 1)
    return grid[np.ix_(rows, cols)]


def filled(p: np.ndarray, liver: np.ndarray) -> np.ndarray:
    """The 3 x 3 mean of the scored tiles, then liver cells without a value filled from their neighbours FILL times."""
    have = ~np.isnan(p)
    count = ndi.uniform_filter(have.astype(float), 3, mode="constant")
    total = ndi.uniform_filter(np.where(have, p, 0.0), 3, mode="constant")
    out = np.where(count > 0, total / np.maximum(count, 1e-9), np.nan)
    for _ in range(FILL):
        gap = liver & np.isnan(out)
        if not gap.any():
            break
        known = ~np.isnan(out)
        total = ndi.uniform_filter(np.where(known, out, 0.0), 3, mode="constant")
        count = ndi.uniform_filter(known.astype(float), 3, mode="constant")
        out = np.where(gap & (count > 0), total / np.maximum(count, 1e-9), out)
    return out


def cut_areas(s: dict, scores: np.ndarray) -> tuple[dict, list[dict]]:
    """One slide's tile grids (p, filled, cut, liver, piece) and a row per area of CUT_MM2 or more."""
    tile_um, mask_um = s["meta"]["tile_um"], s["mask"].meta["um_per_px"]
    shape = tuple(s["meta"]["grid"])
    p = np.full(shape, np.nan, np.float32)
    p[(s["centre"][:, 0] / tile_um).astype(int), (s["centre"][:, 1] / tile_um).astype(int)] = scores
    tissue = tissue_cells(s["mask"].pieces, mask_um, tile_um, shape)
    liver = at_cells(s["mask"].liver, mask_um, tile_um, shape)
    piece = at_cells(s["mask"].pieces, mask_um, tile_um, shape)
    score = filled(p, liver)
    low = liver & ~np.isnan(score) & (score < THRESHOLD)
    cut = np.zeros(shape, bool)
    rows = []
    for pid in np.unique(piece[low]):
        parts, n = ndi.label(low & (piece == pid), structure=NEIGHBOURS)
        for k in range(1, n + 1):
            area = parts == k
            mm2 = area.sum() * (tile_um / 1000) ** 2
            if mm2 < CUT_MM2:
                continue
            ring = ndi.binary_dilation(area, structure=NEIGHBOURS, border_value=0) & ~area
            edge = float((~tissue[ring]).mean()) if ring.any() else 1.0
            scored = p[area][~np.isnan(p[area])]
            mean_p = float(scored.mean()) if len(scored) else float("nan")
            why = []
            if not len(scored):
                why.append("no scored tile")
            elif mean_p >= MEAN_P:
                why.append(f"mean score {mean_p:.2f} (from {MEAN_P})")
            if edge < EDGE_SHARE:
                why.append(f"enclosed: {edge:.2f} of its rim on glass (under {EDGE_SHARE})")
            if not why:
                cut |= area
            rr, cc = np.nonzero(area)
            box = [round(float(v) * tile_um) for v in (rr.min(), cc.min(), rr.max() + 1, cc.max() + 1)]
            rows.append({"slide": s["stem"], "piece": int(pid), "area_mm2": round(mm2, 3), "mean_p": round(mean_p, 3),
                         "edge": round(edge, 2), "cut": not why, "why": "; ".join(why) or "cut",
                         "box_um": json.dumps(box)})
    return {"p": p, "filled": score, "cut": cut, "liver": liver, "piece": piece, "meta": json.dumps(s["meta"])}, rows


def main() -> None:
    """Labels, grouped fits, held-out scores and cut areas."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--set", nargs="+", action="append", required=True, dest="sets",
                        metavar="NAME tiles=DIR sidecars=DIR reference=DIR [stains=DIR] [calls=TSV] [answer_other=N]")
    parser.add_argument("--answers", type=Path, required=True, help="hand answers: id, slide, piece, answer")
    parser.add_argument("--test", nargs="*", default=[], help="answer ids whose pieces carry no label")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    groups = [parse_set(spec) for spec in args.sets]
    (args.out / "tiles").mkdir(parents=True, exist_ok=False)
    start = time.time()
    answers = {(row["slide"], int(row["piece"])): row for row in read_tsv(args.answers)}
    test = {key for key, row in answers.items() if row["answer"] == "part" or row["id"] in args.test}
    slides, skipped = [], 0
    for group in groups:
        masks, calls = masks_of(group), calls_of(group)
        for path in sorted(group["tiles"].glob("*.npz")):
            slide = load_slide(group, path, masks, calls, answers, test)
            skipped += slide is None
            if slide is not None:
                slides.append(slide)
    x = np.concatenate([s.pop("emb") for s in slides])
    y = np.concatenate([s["label"] for s in slides])
    animals = sorted({s["animal"] for s in slides})
    fold_of = {animal: i % FOLDS for i, animal in enumerate(animals)}
    fold = np.concatenate([np.full(len(s["label"]), fold_of[s["animal"]], np.int8) for s in slides])
    print(f"{len(slides)} slides, {len(x)} tiles, labelled liver {(y == 1).sum()}, not liver {(y == 0).sum()}, "
          f"{len(animals)} animals, {time.time() - start:.0f} s", flush=True)
    pick = training_pick(slides)
    p, folds = held_out_scores(x, y, pick, fold)
    rows, first = [], 0
    for s in slides:
        grids, areas = cut_areas(s, p[first:first + len(s["label"])])
        first += len(s["label"])
        rows += areas
        np.savez_compressed(args.out / "tiles" / f"{s['stem']}.npz", **grids)
    rows.sort(key=lambda row: row["slide"])
    keys = ["slide", "piece", "area_mm2", "mean_p", "edge", "cut", "why", "box_um"]
    with (args.out / "cuts.tsv").open("w") as handle:
        handle.write("\t".join(keys) + "\n")
        handle.writelines("\t".join(str(row[key]) for key in keys) + "\n" for row in rows)
    kept = [row for row in rows if row["cut"]]
    summary = {"slides": len(slides), "without_mask_or_tiles": skipped, "tiles": len(x), "liver": int((y == 1).sum()),
               "not_liver": int((y == 0).sum()), "picked": int(pick.sum()), "animals": len(animals), "C": C,
               "folds": folds, "areas": len(rows), "cuts": len(kept), "cut_slides": len({row["slide"] for row in kept}),
               "cut_mm2": round(sum(row["area_mm2"] for row in kept), 2),
               "test": sorted(f"{slide}|{piece}" for slide, piece in test),
               "sets": [{key: None if value is None else str(value) for key, value in group.items()}
                        for group in groups], "answers": str(args.answers)}
    (args.out / "head.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(f"{len(rows)} areas, {len(kept)} cut on {summary['cut_slides']} slides, {summary['cut_mm2']} mm2", flush=True)


if __name__ == "__main__":
    main()
