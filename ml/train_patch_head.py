"""Train the per-patch head: the tile head's classifier, fitted on the patch descriptions of one or more caches.

    uv run python train_patch_head.py --cache mouse <embed_tiles.py --patches output> <labels folder> \
        [mined=<mined.npz>] [copies=3] [per_tile=16] [file=patch_classes.npy] [gate=<head_scores.py output>] \
        [--cache jena ...] --out <dir> --workers 40

The encoder describes every 2.7 um patch of a tile (patches.npy); the head is train_necrosis.py's logistic
regression fitted on those descriptions with each cache's labels (patch_labels.py or
field_patch_labels.py output), one call per patch. A cache is a study key, its descriptions and its labels; an animal
name belongs to one study and is held out of every cache at once. Each animal's head is fitted on all other animals,
its cutoff chosen on those by the tile head's rule (each one left out in turn, lowest mean area error, an animal's
error being the mean over the caches that hold it). With --cutoff-from others, each animal's cutoff is the one with
the lowest mean area error over the other animals, each scored by the head fitted without it, for a label carried by
fewer than three animals; those heads saw the animal, so its own results carry that leak. Training uses a fixed
random sample of per_tile tissue patches per tile, drawn per cache in --cache order, each from a fresh seed; a cache's
mined patches (mined.npz: tile, patch, animal, all labelled 0) follow its random rows until each appears copies times,
train every head not held out on their animal and stay out of the area errors. Then every patch of every training
tile is scored by the head fitted without its animal. file= names the labels folder's file that holds the labels
(values -1, 0, 1). gate= names another head's scores on the cache's tiles (head_scores.py): a patch that head calls is
never called by this one, in the cutoff's area errors and in the metrics; the stored scores stay as fitted. heads.npz
holds each animal's dose where the tile manifests give one.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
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

# tissue patches sampled per tile
PER_TILE = 16
SEED = 0
TISSUE = 0.5  # patch_labels.py's HALF: a patch at least half tissue
THREADS = 4  # per worker
CHUNK = 256  # tiles read from patches.npy at once, about 150 MB
COPIES = 3  # times a mined patch appears in the sample
PIXEL_TOLERANCE = 0.05  # relative, predict_slide_patches.py's TILE_TOLERANCE
STUDY = re.compile(r"[a-z0-9_]+")
OPTIONS = ("mined", "copies", "per_tile", "file", "gate")
LABEL_FILES = ("patch_labels.npy", "patch_classes.npy")



def sha256(path: Path) -> str:
    """The sha256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_cache(spec: list[str], per_tile: int) -> dict:
    """One --cache: its study, folders, mined file, copies, patches per tile, label file and gate."""
    usage = ("give STUDY EMBEDDINGS LABELS [mined=PATH] [copies=N] [per_tile=N] [file=NAME] [gate=PATH], the study in "
             "a-z, 0-9 and _")
    if len(spec) < 3 or not STUDY.fullmatch(spec[0]):
        raise SystemExit(f"--cache {' '.join(spec)}: {usage}")
    options = dict(o.split("=", 1) if "=" in o else (o, "") for o in spec[3:])
    if set(options) - set(OPTIONS) or not all(options.values()) or len(options) < len(spec) - 3:
        raise SystemExit(f"--cache {' '.join(spec)}: {usage}")
    try:
        copies, per = int(options.get("copies", COPIES)), int(options.get("per_tile", per_tile))
    except ValueError:
        raise SystemExit(f"--cache {' '.join(spec)}: copies and per_tile are whole numbers") from None
    if copies < 0 or per < 1 or ("copies" in options and "mined" not in options):
        raise SystemExit(f"--cache {' '.join(spec)}: copies at least 0 and only with mined=, per_tile at least 1")
    if options.get("file", LABEL_FILES[0]) not in LABEL_FILES:
        raise SystemExit(f"--cache {' '.join(spec)}: file= is one of {', '.join(LABEL_FILES)}")
    return {"study": spec[0], "embeddings": Path(spec[1]), "labels_dir": Path(spec[2]),
            "mined": Path(options["mined"]) if "mined" in options else None, "copies": copies, "per_tile": per,
            "labels_file": options.get("file", LABEL_FILES[0]),
            "gate": Path(options["gate"]) if "gate" in options else None}


def load_cache(cache: dict) -> dict:
    """The cache's descriptions, labels, tissue and animals, checked against each other."""
    embeddings, labels_dir = cache["embeddings"], cache["labels_dir"]
    meta = json.loads((embeddings / "embeddings_meta.json").read_text())
    label_meta = json.loads((labels_dir / "patch_labels_meta.json").read_text())
    if not meta.get("patches") or meta["patches"]["grid"] != label_meta["grid"]:
        raise SystemExit(f"{embeddings} holds no patch descriptions on the labels' grid")
    tiles = (embeddings / "tiles.txt").read_text()
    if tiles != (labels_dir / "patch_labels_tiles.txt").read_text():
        raise SystemExit(f"the labels {labels_dir} and the descriptions {embeddings} list different tiles")
    patches = np.load(embeddings / "patches.npy", mmap_mode="r")
    labels = np.load(labels_dir / "patch_labels.npy")
    tissue = np.load(labels_dir / "patch_tissue.npy")
    animals = np.array((embeddings / "animals.txt").read_text().split())
    if not len(patches) == len(labels) == len(animals) == meta["n_tiles"] or tissue.shape != labels.shape:
        raise SystemExit(f"{embeddings}: descriptions, labels, tissue and animals differ in length")
    if labels.min() < -1 or labels.max() > 1:
        raise SystemExit(f"{labels_dir}: patch_labels.npy holds values other than -1, 0 and 1")
    if set(animals.tolist()) != set(meta["animals"]):
        raise SystemExit(f"{embeddings}: animals.txt and the meta's animals differ")
    return {**cache, "meta": meta, "label_meta": label_meta, "tiles": tiles, "patches": patches, "labels": labels,
            "tissue": tissue, "animals": animals,
            "labels_sha256": sha256(labels_dir / "patch_labels.npy")}


def load_gated_cache(cache: dict) -> dict:
    """load_cache, then the label file named by file= and, with gate=, the patches the gate's head calls."""
    cache = load_cache(cache)
    path = cache["labels_dir"] / cache["labels_file"]
    if path.name != LABEL_FILES[0]:
        labels = np.load(path)
        if labels.shape != cache["labels"].shape or labels.min() < -1 or labels.max() > 1:
            raise SystemExit(f"{path}: not one value of -1, 0, 1 per patch of patch_labels.npy")
        cache.update(labels=labels, labels_sha256=sha256(path))
    called, record = None, None
    if cache["gate"] is not None:
        with np.load(cache["gate"]) as stored:
            score, cutoff, tiles = stored["score"], float(stored["cutoff"]), str(stored["tiles_sha256"])
        if score.shape != cache["labels"].shape or tiles != hashlib.sha256(cache["tiles"].encode()).hexdigest():
            raise SystemExit(f"{cache['gate']} was scored on other tiles than {cache['embeddings']}")
        called = score >= cutoff
        record = {"file": str(cache["gate"]), "sha256": sha256(cache["gate"]), "cutoff": cutoff,
                  "patches_called": int(called.sum()),
                  "rule": "a patch the gate's head calls (score at or above its cutoff) is never called by this head"}
    return {**cache, "gate_called": called, "gate_record": record}


def head_doses(caches: list[dict], names: list[str]) -> list[float] | None:
    """Each animal's dose in mg/kg from the caches' tile manifests; None when a manifest or a dose is missing."""
    found: dict[str, set[float]] = {a: set() for a in names}
    for c in caches:
        manifest = c["meta"].get("source_manifest")
        if not manifest or not Path(manifest).exists():
            return None
        for row in json.loads(Path(manifest).read_text())["tiles"]:
            if row["animal"] in found and row.get("dose_mg") is not None:
                found[row["animal"]].add(float(row["dose_mg"]))
    if any(len(doses) != 1 for doses in found.values()):
        return None
    return [next(iter(found[a])) for a in names]


def described(cache: dict) -> tuple:
    """What caches trained together share: encoder, input, normalisation, and the descriptions' layer, grid and size."""
    meta, p = cache["meta"], cache["meta"]["patches"]
    return (meta["model"], meta.get("input_px"), meta.get("transform"), json.dumps(meta.get("normalize")),
            tuple(p["grid"]), p.get("dim"), p.get("layer"), p.get("prefix_tokens_dropped"), str(cache["patches"].dtype))


def median_um(cache: dict) -> float:
    """Median pixel size in um of the cache's tiles, from its labels meta."""
    return float(np.median(list(cache["label_meta"]["geometry"]["um_per_px"].values())))


def check_together(caches: list[dict], same_label: bool = True) -> dict[str, str]:
    """Stop on caches that cannot train one head; return each animal's study, caches and meta order, first kept."""
    first = caches[0]
    label = first["label_meta"].get("label", "necrosis")
    for c in caches[1:]:
        if described(c) != described(first):
            raise SystemExit(f"{c['embeddings']} was described unlike {first['embeddings']}")
        if same_label and c["label_meta"].get("label", "necrosis") != label:
            raise SystemExit(f"{c['labels_dir']} labels {c['label_meta'].get('label', 'necrosis')}, not {label}")
        if (c["label_meta"]["geometry"]["size_px"] != first["label_meta"]["geometry"]["size_px"]
                or abs(median_um(c) / median_um(first) - 1) > PIXEL_TOLERANCE):
            raise SystemExit(f"{c['labels_dir']} tiles are cut unlike {first['labels_dir']}")
    if len({c["tiles"] for c in caches}) < len(caches):
        raise SystemExit("two caches list the same tiles")
    study_of: dict[str, str] = {}
    for c in caches:
        for a in c["meta"]["animals"]:
            if study_of.setdefault(a, c["study"]) != c["study"]:
                raise SystemExit(f"animal {a} is in study {study_of[a]} and in study {c['study']}")
    return study_of


def pick(tissue: np.ndarray, per_tile: int) -> tuple[np.ndarray, np.ndarray]:
    """A fixed random set of tissue patches per tile: tile and patch per row, and the tissue patches each stands for."""
    rng = np.random.default_rng(SEED)
    picks, weights = [], []
    for i in range(len(tissue)):
        candidates = np.flatnonzero(tissue[i].ravel() >= TISSUE)
        chosen = rng.choice(candidates, min(per_tile, len(candidates)), replace=False)
        picks.append(np.stack([np.full(len(chosen), i), np.sort(chosen)], axis=1))
        # each sampled patch stands for its tile's tissue patches, so a sampled area is an area of patches
        weights.append(np.full(len(chosen), len(candidates) / max(1, len(chosen)), np.float32))
    return np.concatenate(picks), np.concatenate(weights)


def add_mined(cache: dict, index: np.ndarray) -> tuple[np.ndarray, dict]:
    """The cache's mined patches as tile and patch rows, each repeated until it appears copies times in the sample."""
    labels, tissue, animals, path, copies = (cache[k] for k in ("labels", "tissue", "animals", "mined", "copies"))
    mined = np.load(path)
    cells = labels.shape[1] * labels.shape[2]
    if (mined["tile"] < 0).any() or (mined["tile"] >= len(labels)).any() or (mined["patch"] < 0).any() \
            or (mined["patch"] >= cells).any():
        raise SystemExit(f"{path} names tiles or patches outside {cache['embeddings']}")
    key = index[:, 0].astype(np.int64) * cells + index[:, 1]
    mined_key = mined["tile"].astype(np.int64) * cells + mined["patch"]
    if len(np.unique(mined_key)) != len(mined_key):
        raise SystemExit(f"{path}: a mined patch is listed twice")
    if not np.array_equal(animals[mined["tile"]], mined["animal"]):
        raise SystemExit(f"{path}: the mined patches' animals differ from the embeddings' animals")
    present = np.isin(mined_key, key)
    extra = np.clip(copies - present.astype(int), 0, None)
    tile, patch = np.repeat(mined["tile"], extra), np.repeat(mined["patch"], extra)
    label = labels.reshape(len(labels), -1)[tile, patch]
    if (label != 0).any():
        raise SystemExit(f"{path}: {int((label != 0).sum())} mined rows are not labelled 0")
    if (tissue.reshape(len(tissue), -1)[tile, patch] < TISSUE).any():
        raise SystemExit(f"{path}: a mined patch is less than half tissue")
    names, counts = np.unique(animals[tile], return_counts=True)
    record = {"copies": copies, "mined_file": str(path), "mined_sha256": sha256(path), "random_rows": len(index),
              "mined_patches": len(mined_key), "mined_in_random_sample": int(present.sum()), "appended_rows": len(tile),
              "appended_per_animal": dict(zip(names.tolist(), counts.tolist(), strict=True)),
              "rule": (f"every mined patch appears {copies} times in the sample; appended rows keep label 0, have "
                       "weight 0 and are left out of the cutoff's area errors")}
    return np.stack([tile, patch], axis=1), record


def draw_rows(cache: dict) -> None:
    """Keep on the cache its random rows (tile, patch, area weight), then its mined rows at weight 0."""
    index, weights = pick(cache["tissue"], cache["per_tile"])
    extra, record = add_mined(cache, index) if cache["mined"] else (np.zeros((0, 2), np.int64), None)
    cache.update(rows=np.concatenate([index, extra]),
                 weights=np.concatenate([weights, np.zeros(len(extra), np.float32)]),
                 n_random=len(index), hard_negatives=record)


def check_rows(caches: list[dict], names: list[str], inner_rule: bool) -> None:
    """Stop when an animal has no random rows, or label 1 or 0 sits on fewer animals than the cutoff rule needs."""
    drawn: set[str] = set()
    holders: dict[int, set[str]] = {0: set(), 1: set()}
    for c in caches:
        animal = c["animals"][c["rows"][:, 0]]
        label = c["labels"].reshape(len(c["labels"]), -1)[c["rows"][:, 0], c["rows"][:, 1]]
        drawn |= set(animal[:c["n_random"]].tolist())
        for value in holders:
            holders[value] |= set(animal[label == value].tolist())
    missing = sorted(set(names) - drawn)
    if missing:
        raise SystemExit(f"no sampled tissue patch of {', '.join(missing)}")
    need = 3 if inner_rule else 2
    for value, held in holders.items():
        if len(held) < need:
            raise SystemExit(f"label {value} sits on {len(held)} animals; the cutoff rule needs at least {need}")


def gather(patches: np.ndarray, rows: np.ndarray, x: np.ndarray) -> None:
    """Copy the description of each tile and patch row into x, CHUNK tiles of patches.npy at a time."""
    flat = patches.reshape(len(patches), -1, patches.shape[-1])
    for start in range(0, len(patches), CHUNK):
        take = (rows[:, 0] >= start) & (rows[:, 0] < start + CHUNK)
        block = np.asarray(flat[start:start + CHUNK])
        x[take] = block[rows[take, 0] - start, rows[take, 1]]


def write_sample(caches: list[dict], out: Path) -> int:
    """Write every cache's rows in --cache order: descriptions and the sample columns (tile to gated)."""
    total = sum(len(c["rows"]) for c in caches)
    x = np.lib.format.open_memmap(out / "sample_x.npy", mode="w+", dtype=caches[0]["patches"].dtype,
                                  shape=(total, caches[0]["patches"].shape[-1]))
    names = ("tile", "patch", "label", "animal", "weight", "mined", "cache", "gated")
    columns: dict[str, list] = {k: [] for k in names}
    start = 0
    for k, c in enumerate(caches):
        rows = c["rows"]
        gather(c["patches"], rows, x[start:start + len(rows)])
        start += len(rows)
        columns["tile"].append(rows[:, 0])
        columns["patch"].append(rows[:, 1])
        columns["label"].append(c["labels"].reshape(len(c["labels"]), -1)[rows[:, 0], rows[:, 1]])
        columns["animal"].append(c["animals"][rows[:, 0]])
        columns["weight"].append(c["weights"])
        columns["mined"].append(np.arange(len(rows)) >= c["n_random"])
        columns["cache"].append(np.full(len(rows), k, np.int16))
        called = c.get("gate_called")
        columns["gated"].append(np.zeros(len(rows), bool) if called is None
                                else called.reshape(len(called), -1)[rows[:, 0], rows[:, 1]])
    x.flush()
    np.savez(out / "sample.npz", **{k: np.concatenate(v) for k, v in columns.items()})
    return total


def patch_score(x: np.ndarray, mean: np.ndarray, scale: np.ndarray, coef: np.ndarray, intercept: float) -> np.ndarray:
    """Necrosis score per patch: sigmoid of the standardised float32 description dotted with coef plus intercept."""
    x = np.asarray(x, dtype=np.float32)
    logit = ((x - mean) / scale) @ coef + intercept
    return (1 / (1 + np.exp(-logit))).astype(np.float32)


def fit(job: tuple) -> dict:
    """One head on every row of the animals not held, mined rows included; area errors per held animal and cache."""
    sample_dir, held, threads = job
    sample = np.load(sample_dir / "sample.npz")
    x = np.load(sample_dir / "sample_x.npy", mmap_mode="r")
    animal, label, weight, mined, cache = (sample[k] for k in ("animal", "label", "weight", "mined", "cache"))
    gated = sample["gated"]
    train = ~np.isin(animal, held) & (label >= 0)
    used, counts = np.unique(animal[train & mined], return_counts=True)
    with threadpool_limits(threads):
        features = np.asarray(x[train], dtype=np.float32)
        scaler = StandardScaler().fit(features)
        head = LogisticRegression(max_iter=MAX_ITER, class_weight=CLASS_WEIGHT)
        head.fit(scaler.transform(features, copy=False), label[train] == 1)
        errors: dict[str, dict[int, list[float]]] = {}
        checked: dict[str, dict[int, int]] = {}
        for validation in held:
            # every sampled tissue patch, the band included, as the tile rule counts every tile; mined rows left out
            own = (animal == validation) & ~mined
            errors[validation], checked[validation] = {}, {}
            for k in np.unique(cache[own]).tolist():
                check = own & (cache == k)
                scores = head.predict_proba(scaler.transform(np.asarray(x[check], dtype=np.float32)))[:, 1]
                if gated[check].any():
                    scores = np.where(gated[check], 0.0, scores)  # below every cutoff
                errors[validation][k] = [area_error(scores, label[check] == 1, c, weight[check]) for c in CUTOFFS]
                checked[validation][k] = int(check.sum())
    (sample_dir / "fits" / f"{'+'.join(held)}.json").write_text(json.dumps({
        "held": list(held), "n_train": int(train.sum()), "mined_rows_used": int((train & mined).sum()),
        "mined_used_per_animal": dict(zip(used.tolist(), counts.tolist(), strict=True)),
        "checked_rows": {v: sum(checked[v].values()) for v in held}}) + "\n")
    return {"held": list(held), "errors": errors, "checked": checked, "mean": scaler.mean_, "scale": scaler.scale_,
            "coef": head.coef_[0], "intercept": float(head.intercept_[0]), "n_iter": int(head.n_iter_[0]),
            "n_train": int(train.sum()), "n_train_mined": int((train & mined).sum())}


def key_errors(per_cache: dict[int, list[float]]) -> np.ndarray:
    """An animal's area error per cutoff: the mean over the caches it was checked on, in cache order."""
    return np.mean([per_cache[k] for k in sorted(per_cache)], axis=0)


def overlap(truth: np.ndarray, called: np.ndarray) -> tuple[float | None, float | None]:
    """DSC and IoU of two boolean arrays, None where neither holds a positive."""
    both, drawn, kept = int((truth & called).sum()), int(truth.sum()), int(called.sum())
    if not drawn + kept:
        return None, None
    return round(2 * both / (drawn + kept), 4), round(both / (drawn + kept - both), 4)


def fold_numbers(own_scores: np.ndarray, own_labels: np.ndarray, counted: np.ndarray, cutoff: float) -> dict:
    """Areas, DSC, IoU, balanced accuracy and AUROC of one held-out animal in one cache."""
    called, truth = own_scores >= cutoff, own_labels == 1
    labelled = own_labels >= 0
    single = len(np.unique(truth[labelled])) < 2
    dsc, iou = overlap(truth[labelled], called[labelled])
    dsc_all, iou_all = overlap(truth[counted], called[counted])
    area_true, area_predicted = float(truth[counted].mean()), float(called[counted].mean())
    balanced = balanced_accuracy_score(truth[labelled], called[labelled])
    auroc = None if single else roc_auc_score(truth[labelled], own_scores[labelled])
    return {
        # the readout: necrotic share of tissue patches, the band counted as the polygons leave it
        "area_true": round(area_true, 4),
        "area_predicted": round(area_predicted, 4),
        # for information, on the labelled patches only (the band left out)
        "dsc": dsc,
        "iou": iou,
        # over every tissue patch, the band as not necrotic: the area's population, as the tile head counts tiles
        "dsc_all": dsc_all,
        "iou_all": iou_all,
        "balanced_accuracy": round(float(balanced), 4),
        "auroc": None if auroc is None else round(float(auroc), 4),
    }


def summarise(folds: list[dict]) -> dict:
    """Mean area errors, DSC and IoU over the folds whose animal carries the label; None where none does."""
    necrotic = [f for f in folds if f["area_true"] > 0]

    def mean(values: list) -> float | None:
        """Mean of the values over the necrotic folds, rounded to 4 places."""
        return round(float(np.mean(values)), 4) if necrotic else None

    return {
        "mean_absolute_area_error": mean([abs(f["area_predicted"] - f["area_true"]) for f in necrotic]),
        "mean_signed_area_error": mean([f["area_predicted"] - f["area_true"] for f in necrotic]),
        "mean_dsc_necrotic": mean([f["dsc"] for f in necrotic]),
        "mean_iou_necrotic": mean([f["iou"] for f in necrotic]),
        "mean_dsc_all_necrotic": mean([f["dsc_all"] for f in necrotic]),
        "mean_iou_all_necrotic": mean([f["iou_all"] for f in necrotic]),
        "n_necrotic_slides": len(necrotic),
    }


def main() -> None:
    """Sample, fit every head and cutoff, score every patch held out, and write heads, scores and metrics."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache", nargs="+", action="append", required=True,
                        metavar="STUDY EMBEDDINGS LABELS [mined=PATH] [copies=N] [per_tile=N]",
                        help="a study key, embed_tiles.py --patches output and its labels folder, optionally a "
                             "mined.npz on its tiles; repeat for more caches")
    parser.add_argument("--out", type=Path, required=True, help="a new or empty folder")
    parser.add_argument("--per-tile", type=int, default=PER_TILE, help="patches per tile where a cache gives none")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--threads", type=int, default=THREADS)
    parser.add_argument("--cutoff-from", choices=("inner", "others"), default="inner",
                        help="inner: on heads fitted without the held-out animal and each other animal in turn; "
                             "others: on the other animals, each scored by the head fitted without it")
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"{args.out} is not empty, which a running or finished run leaves; give a new --out")
    caches = [load_gated_cache(parse_cache(spec, args.per_tile)) for spec in args.cache]
    study_of = check_together(caches)
    names = list(study_of)
    meta, label_meta = caches[0]["meta"], caches[0]["label_meta"]
    inner_rule = args.cutoff_from == "inner"
    for c in caches:
        draw_rows(c)
    check_rows(caches, names, inner_rule)

    (args.out / "fits").mkdir(parents=True, exist_ok=True)
    n_sample = write_sample(caches, args.out)
    print(f"=== {n_sample:,} patches sampled, {', '.join(str(c['per_tile']) for c in caches)} per tile, "
          f"{sum(len(c['rows']) - c['n_random'] for c in caches):,} of them mined ===", flush=True)

    # the head without animals a and b checks the cutoff for a held out (on b) and for b held out (on a)
    jobs = [(args.out, pair, args.threads) for pair in combinations(names, 2)] if inner_rule else []
    jobs += [(args.out, (a,), args.threads) for a in names]
    inner: dict[str, dict[str, np.ndarray]] = {a: {} for a in names}
    final: dict[str, dict] = {}
    fit_errors = []
    # spawned workers, each starting with fresh BLAS thread state
    with ProcessPoolExecutor(max(1, args.workers), mp_context=get_context("spawn")) as pool:
        for done, result in enumerate(pool.map(fit, jobs), 1):
            if len(result["held"]) == 2:
                a, b = result["held"]
                inner[a][b], inner[b][a] = key_errors(result["errors"][b]), key_errors(result["errors"][a])
            else:
                final[result["held"][0]] = result
            fit_errors.append({"held": result["held"], "n_iter": result["n_iter"], "n_train": result["n_train"],
                               "errors": {v: {str(k): e for k, e in per.items()}
                                          for v, per in result["errors"].items()},
                               "checked_rows": {v: {str(k): n for k, n in per.items()}
                                                for v, per in result["checked"].items()}})
            if done % 20 == 0 or done == len(jobs):
                print(f"  {done}/{len(jobs)} heads fitted", flush=True)
    (args.out / "fit_errors.json").write_text(json.dumps(fit_errors) + "\n")

    cutoffs, traces = {}, {}
    for a in names:
        source = inner[a] if inner_rule else {b: key_errors(final[b]["errors"][b]) for b in names}
        traces[a] = np.mean([source[b] for b in names if b != a], axis=0)  # over animals first
        cutoffs[a] = float(CUTOFFS[int(np.argmin(traces[a]))])

    folds: list[dict] = []
    for k, cache in enumerate(caches):
        labels, tissue, animals, patches = cache["labels"], cache["tissue"], cache["animals"], cache["patches"]
        cache["scores_file"] = "patch_scores.npy" if k == 0 else f"patch_scores_{k}.npy"
        scores = np.lib.format.open_memmap(args.out / cache["scores_file"], mode="w+", dtype=np.float16,
                                           shape=labels.shape)
        cache["folds"] = []
        for a in names:
            tiles = np.flatnonzero(animals == a)
            if not tiles.size:
                continue
            head = final[a]
            own_scores = np.zeros((len(tiles), *labels.shape[1:]), np.float32)
            for start in range(0, len(tiles), CHUNK):
                part = tiles[start:start + CHUNK]
                own_scores[start:start + CHUNK] = patch_score(patches[part], head["mean"], head["scale"],
                                                              head["coef"], head["intercept"])
            scores[tiles] = own_scores  # stored in half precision; the metrics below use the full scores
            if cache["gate_called"] is not None:
                own_scores = np.where(cache["gate_called"][tiles], np.float32(0), own_scores)
            own_labels = labels[tiles]
            counted = tissue[tiles] >= TISSUE
            if not counted.any():
                continue
            fold = {
                "held_out": a,
                "cache": k,
                "cutoff": cutoffs[a],
                "cutoff_trace": [{"cutoff": float(c), "mean_absolute_area_error": round(float(m), 4)}
                                 for c, m in zip(CUTOFFS, traces[a], strict=True)],
                "n_train_patches": head["n_train"],
                "n_train_mined": head["n_train_mined"],
                "n_iter": head["n_iter"],
                "hit_max_iter": head["n_iter"] >= MAX_ITER,
                "n_tissue_patches": int(counted.sum()),
                "n_labelled_patches": int((own_labels >= 0).sum()),
                **fold_numbers(own_scores, own_labels, counted, cutoffs[a]),
            }
            cache["folds"].append(fold)
            folds.append(fold)
            print(f"{a} ({cache['study']}, cache {k}): cutoff {fold['cutoff']:.3f}, "
                  f"area {fold['area_true']:.1%} drawn, "
                  f"{fold['area_predicted']:.1%} called, DSC {fold['dsc']} ({fold['dsc_all']} with the band), "
                  f"IoU {fold['iou']} ({fold['iou_all']}), {fold['n_iter']} iterations", flush=True)
        scores.flush()

    code = code_version(Path(__file__).name, "train_necrosis.py")
    doses = head_doses(caches, names)
    gated = any(c["gate_called"] is not None for c in caches)
    np.savez(args.out / "heads.npz", animals=np.array(names), cutoff=[cutoffs[a] for a in names],
             mean=np.stack([final[a]["mean"] for a in names]), scale=np.stack([final[a]["scale"] for a in names]),
             coef=np.stack([final[a]["coef"] for a in names]), intercept=[final[a]["intercept"] for a in names],
             encoder=meta["model"], grid=meta["patches"]["grid"], code=code,
             note=("score = sigmoid(((x - mean) / scale) @ coef + intercept) on a float16 patch description cast "
                   "to float32; the cutoff was chosen on one pass over whole training-grid tiles, on patches "
                   f"with at least {TISSUE} tissue" + (", the gate's called patches never called" if gated else "")),
             study=np.array([study_of[a] for a in names]), **({} if doses is None else {"dose_mg": np.array(doses)}))

    summary = summarise(caches[0]["folds"])
    results = {
        "written": datetime.now(UTC).isoformat(timespec="seconds"),
        "code": code,
        "head": "LogisticRegression on standardised patch descriptions, as train_necrosis.py on tiles",
        "class_weight": CLASS_WEIGHT,
        "max_iter": MAX_ITER,
        "label": label_meta.get("label", "necrosis"),
        "cutoff_from": args.cutoff_from,
        "split": (f"leave one animal out; the cutoff chosen on the {len(names) - 1} training animals, "
                  "each left out in turn"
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
        **summary,
        "folds": caches[0]["folds"],
        "files": {
            "heads.npz": "per animal (animals order): scaler mean and scale, coef, intercept, cutoff, study, dose_mg; "
                         "its note says what the cutoff applies to",
            "patch_scores.npy": "float16, tiles x row x col: each training tile's patches scored by the head "
                                "fitted without its animal; patch_scores_<k>.npy for cache k after the first",
            "sample_x.npy, sample.npz": ("the training sample: descriptions, tile, patch "
                                         f"(row * {meta['patches']['grid'][1]} + col), label, "
                                         "animal, weight (area only, 0 on mined rows), mined, cache"),
            "fits/": "per fit: held animals, training rows, mined rows used per animal, rows checked",
            "fit_errors.json": "per fit in job order: area error per held animal, cache and cutoff, unrounded",
        },
        "inputs": {
            "embeddings": str(caches[0]["embeddings"]),
            "embeddings_written": meta["written"],
            "encoder": meta["model"],
            "labels": str(caches[0]["labels_dir"]),
            "labels_written": label_meta["written"],
            "labels_code": label_meta["code"],
            "labels_rule": label_meta["rule"],
        },
        "caches": [{
            "study": c["study"],
            "embeddings": str(c["embeddings"]),
            "embeddings_written": c["meta"]["written"],
            "stain_matched": c["meta"].get("stain_matched"),
            "stain_reference": c["meta"].get("stain_reference"),
            "labels": str(c["labels_dir"]),
            "labels_written": c["label_meta"]["written"],
            "labels_code": c["label_meta"]["code"],
            "labels_rule": c["label_meta"]["rule"],
            "labels_sha256": c["labels_sha256"],
            "labels_file": c["labels_file"],
            "gate": c["gate_record"],
            "n_tiles": len(c["labels"]),
            "per_tile": c["per_tile"],
            "seed": SEED,
            "rows": {"random": c["n_random"], "mined": len(c["rows"]) - c["n_random"]},
            "scores": c["scores_file"],
            "hard_negatives": c["hard_negatives"],
            "summary": summarise(c["folds"]),
            "folds": c["folds"] if k else "the top-level folds",
        } for k, c in enumerate(caches)],
        "animals": {a: {"study": study_of[a], "caches": {
            str(k): {"tiles": int((c["animals"] == a).sum()),
                     "random_rows": int((c["animals"][c["rows"][:c["n_random"], 0]] == a).sum()),
                     "mined_rows": int((c["animals"][c["rows"][c["n_random"]:, 0]] == a).sum())}
            for k, c in enumerate(caches) if (c["animals"] == a).any()}} for a in names},
    }
    (args.out / "patch_head_results.json").write_text(json.dumps(results, indent=1) + "\n")
    error = summary["mean_absolute_area_error"]
    print(f"=== {summary['n_necrotic_slides']} necrotic slides in cache 0: area error "
          f"{'none' if error is None else f'{error:.2%}'}, DSC {summary['mean_dsc_necrotic']} "
          f"({summary['mean_dsc_all_necrotic']} with the band), IoU {summary['mean_iou_necrotic']} "
          f"({summary['mean_iou_all_necrotic']}); written to {args.out} ===")


if __name__ == "__main__":
    main()
