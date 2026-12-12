"""Train the per-patch necrosis head: the tile head's classifier, fitted on the encoder's patch descriptions.

    uv run python train_patch_head.py --embeddings <embed_tiles.py --patches output> \
        --labels <patch_labels.py output> --out <dir> --workers 40

The encoder describes every 2.7 um patch of a tile (patches.npy); the head is train_necrosis.py's logistic
regression fitted on those descriptions with patch_labels.py's labels, one necrosis call per patch. Each
animal's head is fitted on all other animals, its cutoff chosen on those by the tile head's rule (each one
left out in turn, lowest mean area error). With --cutoff-from others, each animal's cutoff is the one with the
lowest mean area error over the other animals, each scored by the head fitted without it, for a label carried by
fewer than three animals; those heads saw the animal, so its own results carry that leak. Training uses a fixed
random sample of --per-tile tissue patches per tile; then every patch of every training tile is scored by the head
fitted without its animal.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from itertools import combinations
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from train_necrosis import CLASS_WEIGHT, CUTOFFS, MAX_ITER, area_error, code_version

# a tile's patches overlap in what they see, so a few per tile carry most of what the tile can teach
PER_TILE = 16
SEED = 0
TISSUE = 0.5  # patch_labels.py's HALF: a patch at least half tissue
THREADS = 4  # per worker, so 40 workers stay inside gpu1's 256 cores
CHUNK = 256  # tiles read from patches.npy at once, about 150 MB


def draw_sample(patches: np.ndarray, labels: np.ndarray, tissue: np.ndarray, animals: np.ndarray,
                per_tile: int, out: Path) -> int:
    """Write a fixed random set of tissue patches per tile: their descriptions, labels, animals and weights."""
    rng = np.random.default_rng(SEED)
    picks, weights = [], []
    for i in range(len(labels)):
        candidates = np.flatnonzero(tissue[i].ravel() >= TISSUE)
        chosen = rng.choice(candidates, min(per_tile, len(candidates)), replace=False)
        picks.append(np.stack([np.full(len(chosen), i), np.sort(chosen)], axis=1))
        # each sampled patch stands for its tile's tissue patches, so a sampled area is an area of patches
        weights.append(np.full(len(chosen), len(candidates) / max(1, len(chosen)), np.float32))
    index = np.concatenate(picks)

    flat = patches.reshape(len(patches), -1, patches.shape[-1])
    x = np.lib.format.open_memmap(out / "sample_x.npy", mode="w+", dtype=patches.dtype,
                                  shape=(len(index), patches.shape[-1]))
    for start in range(0, len(labels), CHUNK):
        rows = (index[:, 0] >= start) & (index[:, 0] < start + CHUNK)
        block = np.asarray(flat[start:start + CHUNK])
        x[rows] = block[index[rows, 0] - start, index[rows, 1]]
    x.flush()
    np.savez(out / "sample.npz", tile=index[:, 0], patch=index[:, 1],
             label=labels.reshape(len(labels), -1)[index[:, 0], index[:, 1]], animal=animals[index[:, 0]],
             weight=np.concatenate(weights))
    return len(index)


def patch_score(x: np.ndarray, mean: np.ndarray, scale: np.ndarray, coef: np.ndarray, intercept: float) -> np.ndarray:
    """Necrosis score per patch description: sigmoid of the standardised float32 description dotted with coef plus intercept, as float32."""
    x = np.asarray(x, dtype=np.float32)
    logit = ((x - mean) / scale) @ coef + intercept
    return (1 / (1 + np.exp(-logit))).astype(np.float32)


def fit(job: tuple) -> dict:
    """One head on the sample rows of every animal but the held ones; area errors on each held animal."""
    sample_dir, held, threads = job
    sample = np.load(sample_dir / "sample.npz")
    x = np.load(sample_dir / "sample_x.npy", mmap_mode="r")
    animal, label, weight = sample["animal"], sample["label"], sample["weight"]
    train = ~np.isin(animal, held) & (label >= 0)
    with threadpool_limits(threads):
        features = np.asarray(x[train], dtype=np.float32)
        scaler = StandardScaler().fit(features)
        head = LogisticRegression(max_iter=MAX_ITER, class_weight=CLASS_WEIGHT)
        head.fit(scaler.transform(features, copy=False), label[train] == 1)
        errors = {}
        for validation in held:
            # every sampled tissue patch, the band included, as the tile rule counts every tile
            check = animal == validation
            scores = head.predict_proba(scaler.transform(np.asarray(x[check], dtype=np.float32)))[:, 1]
            errors[validation] = [area_error(scores, label[check] == 1, c, weight[check]) for c in CUTOFFS]
    return {"held": list(held), "errors": errors, "mean": scaler.mean_, "scale": scaler.scale_,
            "coef": head.coef_[0], "intercept": float(head.intercept_[0]), "n_iter": int(head.n_iter_[0]),
            "n_train": int(train.sum())}


def overlap(truth: np.ndarray, called: np.ndarray) -> tuple[float | None, float | None]:
    """DSC and IoU of two boolean arrays, None where neither holds a positive."""
    both, drawn, kept = int((truth & called).sum()), int(truth.sum()), int(called.sum())
    if not drawn + kept:
        return None, None
    return round(2 * both / (drawn + kept), 4), round(both / (drawn + kept - both), 4)


def main() -> None:
    """Sample, fit every head and cutoff, score every patch held out, and write heads, scores and metrics."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--embeddings", type=Path, required=True, help="embed_tiles.py --patches output")
    parser.add_argument("--labels", type=Path, required=True, help="patch_labels.py output")
    parser.add_argument("--out", type=Path, required=True, help="a new or empty folder")
    parser.add_argument("--per-tile", type=int, default=PER_TILE)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--threads", type=int, default=THREADS)
    parser.add_argument("--cutoff-from", choices=("inner", "others"), default="inner",
                        help="inner: on heads fitted without the held-out animal and each other animal in turn; "
                             "others: on the other animals, each scored by the head fitted without it")
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"{args.out} is not empty, which a running or finished run leaves; give a new --out")

    meta = json.loads((args.embeddings / "embeddings_meta.json").read_text())
    label_meta = json.loads((args.labels / "patch_labels_meta.json").read_text())
    if not meta.get("patches") or meta["patches"]["grid"] != label_meta["grid"]:
        raise SystemExit(f"{args.embeddings} holds no patch descriptions on the labels' grid")
    if (args.embeddings / "tiles.txt").read_text() != (args.labels / "patch_labels_tiles.txt").read_text():
        raise SystemExit("the labels and the descriptions list different tiles")
    patches = np.load(args.embeddings / "patches.npy", mmap_mode="r")
    labels = np.load(args.labels / "patch_labels.npy")
    tissue = np.load(args.labels / "patch_tissue.npy")
    animals = np.array((args.embeddings / "animals.txt").read_text().split())
    if not len(patches) == len(labels) == len(animals) == meta["n_tiles"]:
        raise SystemExit("descriptions, labels and animals differ in length")
    names = list(meta["animals"])

    args.out.mkdir(parents=True, exist_ok=True)
    n_sample = draw_sample(patches, labels, tissue, animals, args.per_tile, args.out)
    print(f"=== {n_sample:,} patches sampled, {args.per_tile} per tile ===", flush=True)

    # the head without animals a and b checks the cutoff for a held out (on b) and for b held out (on a)
    inner_rule = args.cutoff_from == "inner"
    jobs = [(args.out, pair, args.threads) for pair in combinations(names, 2)] if inner_rule else []
    jobs += [(args.out, (a,), args.threads) for a in names]
    inner: dict[str, dict[str, list[float]]] = {a: {} for a in names}
    final: dict[str, dict] = {}
    # spawned workers, each starting with fresh BLAS thread state
    with ProcessPoolExecutor(max(1, args.workers), mp_context=get_context("spawn")) as pool:
        for done, result in enumerate(pool.map(fit, jobs), 1):
            if len(result["held"]) == 2:
                a, b = result["held"]
                inner[a][b], inner[b][a] = result["errors"][b], result["errors"][a]
            else:
                final[result["held"][0]] = result
            if done % 20 == 0 or done == len(jobs):
                print(f"  {done}/{len(jobs)} heads fitted", flush=True)

    scores = np.lib.format.open_memmap(args.out / "patch_scores.npy", mode="w+", dtype=np.float16,
                                       shape=labels.shape)
    folds = []
    for a in names:
        source = inner[a] if inner_rule else {b: final[b]["errors"][b] for b in names}
        mean = np.mean([source[b] for b in names if b != a], axis=0)  # over animals first
        cutoff = float(CUTOFFS[int(np.argmin(mean))])
        head = final[a]
        tiles = np.flatnonzero(animals == a)
        own_scores = np.zeros((len(tiles), *labels.shape[1:]), np.float32)
        for start in range(0, len(tiles), CHUNK):
            part = tiles[start:start + CHUNK]
            own_scores[start:start + CHUNK] = patch_score(patches[part], head["mean"], head["scale"],
                                                          head["coef"], head["intercept"])
        scores[tiles] = own_scores  # stored in half precision; the metrics below use the full scores

        own_labels = labels[tiles]
        counted = tissue[tiles] >= TISSUE
        called, truth = own_scores >= cutoff, own_labels == 1
        labelled = own_labels >= 0
        dsc, iou = overlap(truth[labelled], called[labelled])
        dsc_all, iou_all = overlap(truth[counted], called[counted])
        single = len(np.unique(truth[labelled])) < 2
        folds.append({
            "held_out": a,
            "cutoff": cutoff,
            "cutoff_trace": [{"cutoff": float(c), "mean_absolute_area_error": round(float(m), 4)}
                             for c, m in zip(CUTOFFS, mean, strict=True)],
            "n_train_patches": head["n_train"],
            "n_iter": head["n_iter"],
            "hit_max_iter": head["n_iter"] >= MAX_ITER,
            "n_tissue_patches": int(counted.sum()),
            "n_labelled_patches": int(labelled.sum()),
            # the readout: necrotic share of tissue patches, the band counted as the polygons leave it
            "area_true": round(float(truth[counted].mean()), 4),
            "area_predicted": round(float(called[counted].mean()), 4),
            # for information, on the labelled patches only (the band left out)
            "dsc": dsc,
            "iou": iou,
            # over every tissue patch, the band as not necrotic: the area's population, as the tile head counts tiles
            "dsc_all": dsc_all,
            "iou_all": iou_all,
            "balanced_accuracy": round(float(balanced_accuracy_score(truth[labelled], called[labelled])), 4),
            "auroc": None if single else round(float(roc_auc_score(truth[labelled], own_scores[labelled])), 4),
        })
        f = folds[-1]
        print(f"{a}: cutoff {cutoff:.3f}, area {f['area_true']:.1%} drawn, {f['area_predicted']:.1%} called, "
              f"DSC {f['dsc']} ({f['dsc_all']} with the band), IoU {f['iou']} ({f['iou_all']}), "
              f"{f['n_iter']} iterations", flush=True)
    scores.flush()

    np.savez(args.out / "heads.npz", animals=np.array(names), cutoff=[f["cutoff"] for f in folds],
             mean=np.stack([final[a]["mean"] for a in names]), scale=np.stack([final[a]["scale"] for a in names]),
             coef=np.stack([final[a]["coef"] for a in names]), intercept=[final[a]["intercept"] for a in names],
             encoder=meta["model"], grid=meta["patches"]["grid"], code=code_version(Path(__file__).name, "train_necrosis.py"),
             note=("score = sigmoid(((x - mean) / scale) @ coef + intercept) on a float16 patch description cast "
                   "to float32; the cutoff was chosen on one pass over whole training-grid tiles, on patches "
                   f"with at least {TISSUE} tissue"))

    necrotic = [f for f in folds if f["area_true"] > 0]
    results = {
        "written": datetime.now(UTC).isoformat(timespec="seconds"),
        "code": code_version(Path(__file__).name, "train_necrosis.py"),
        "head": "LogisticRegression on standardised patch descriptions, as train_necrosis.py on tiles",
        "class_weight": CLASS_WEIGHT,
        "max_iter": MAX_ITER,
        "label": label_meta.get("label", "necrosis"),
        "cutoff_from": args.cutoff_from,
        "split": (f"leave one animal out; the cutoff chosen on the {len(names) - 1} training animals, each left out in turn"
                  if inner_rule else f"leave one animal out; the cutoff chosen on the other {len(names) - 1} "
                  "animals, each scored by the head fitted without it (heads that saw the held-out animal)"),
        "cutoff_objective": (f"mean absolute area error over the {'inner' if inner_rule else 'other'} animals, on "
                             "their sampled tissue patches, each weighted by its tile's tissue patches over those "
                             "sampled"),
        "cutoff_grid": [float(c) for c in CUTOFFS],
        "sample": {"per_tile": args.per_tile, "seed": SEED, "n_patches": n_sample,
                   "rule": f"random patches with at least {TISSUE} tissue; trained on those labelled 0 or 1"},
        "area": "necrotic share of the tissue patches of the held-out slide (at least half tissue, lumina out)",
        "metric_caveat": ("DSC and IoU against labels from polygons that stop short of the necrosis edge; dsc and "
                          f"iou leave the {label_meta['band_um']} um band out, dsc_all and iou_all count it as not "
                          "necrotic; for information only"),
        "mean_absolute_area_error": round(float(np.mean([abs(f["area_predicted"] - f["area_true"])
                                                         for f in necrotic])), 4),
        "mean_signed_area_error": round(float(np.mean([f["area_predicted"] - f["area_true"] for f in necrotic])), 4),
        "mean_dsc_necrotic": round(float(np.mean([f["dsc"] for f in necrotic])), 4),
        "mean_iou_necrotic": round(float(np.mean([f["iou"] for f in necrotic])), 4),
        "mean_dsc_all_necrotic": round(float(np.mean([f["dsc_all"] for f in necrotic])), 4),
        "mean_iou_all_necrotic": round(float(np.mean([f["iou_all"] for f in necrotic])), 4),
        "n_necrotic_slides": len(necrotic),
        "folds": folds,
        "files": {
            "heads.npz": "per animal (animals order): scaler mean and scale, coef, intercept, cutoff; its note "
                         "says what the cutoff applies to",
            "patch_scores.npy": "float16, tiles x row x col: each training tile's patches scored by the head "
                                "fitted without its animal",
            "sample_x.npy, sample.npz": (f"the training sample: descriptions, tile, patch (row * {meta['patches']['grid'][1]} + col), label, "
                                         "animal, weight"),
        },
        "inputs": {
            "embeddings": str(args.embeddings),
            "embeddings_written": meta["written"],
            "encoder": meta["model"],
            "labels": str(args.labels),
            "labels_written": label_meta["written"],
            "labels_code": label_meta["code"],
            "labels_rule": label_meta["rule"],
        },
    }
    (args.out / "patch_head_results.json").write_text(json.dumps(results, indent=1) + "\n")
    print(f"=== {len(necrotic)} necrotic slides: area error {results['mean_absolute_area_error']:.2%}, "
          f"DSC {results['mean_dsc_necrotic']} ({results['mean_dsc_all_necrotic']} with the band), "
          f"IoU {results['mean_iou_necrotic']} ({results['mean_iou_all_necrotic']}); written to {args.out} ===")


if __name__ == "__main__":
    main()
