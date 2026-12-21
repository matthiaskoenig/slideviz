"""Train the per-patch head: the tile head's classifier, fitted on the encoder's patch descriptions of one or more caches.

    uv run python train_patch_head.py --cache mouse <embed_tiles.py --patches output> <labels folder> \
        [mined=<mined.npz>] [copies=3] [per_tile=16] [file=patch_classes.npy] [gate=<head_scores.py output>] \
        [--cache jena ...] --out <dir> --workers 40
    uv run python train_patch_head.py --stages --cache mouse <embeddings> <labels> [truth=<labels folder>] \
        [mined=<mined.npz>] --cache jena <embeddings> <lobe labels> [truth=<labels folder>] \
        --cache jena <embeddings> <field labels> file=patch_classes.npy [necrosis=out] per_tile=64 \
        [--p-exclude 158mg_m4] [--clean-dose 89] [--ceiling N=0.005 P=off] [--grid 0.05 0.975 0.025] \
        [--inner-folds 5] [--min-cell-rows 1000] --out <dir> --workers 25

The encoder describes every 2.7 um patch of a tile (patches.npy); the head is train_necrosis.py's logistic
regression fitted on those descriptions with each cache's labels (patch_labels.py, field_patch_labels.py or
lobe_patch_labels.py output), one call per patch. A cache is a study key, its descriptions and its labels; an animal
name belongs to one study and is held out of every cache at once. Each animal's head is fitted on all other animals,
its cutoff chosen on those by the tile head's rule (each one left out in turn, lowest mean area error, an animal's
error being the mean over the caches that hold it). With --cutoff-from others, each animal's cutoff is the one with
the lowest mean area error over the other animals, each scored by the head fitted without it, for a label carried by
fewer than three animals; those heads saw the animal, so its own results carry that leak. Training uses a fixed
random sample of per_tile tissue patches per tile, drawn per cache in --cache order, each from a fresh seed; a cache's
mined patches (mined.npz: tile, patch, animal, all labelled 0) follow its random rows until each appears copies times,
train every head not held out on their animal and stay out of the area errors. Labels written with `rest`
(lobe_patch_labels.py: every tile holding a 1 kept, a share `rest` of the others) count each other tile 1 / rest times
in the area errors and the metrics. Then every patch of every training tile is scored by the head fitted without its
animal. file= names the labels folder's file that holds the labels (values -1, 0, 1). gate= names another head's
scores on the cache's tiles (head_scores.py): a patch that head calls is never called by this one, in the cutoff's area
errors and in the metrics; the stored scores stay as fitted. heads.npz holds each animal's dose where the tile
manifests give one.

With --stages the same rows train two heads per held set: stage N, necrosis or not, and stage P, pre-necrosis or
neither, which a map applies only where N calls no necrosis. Each cache trains the stages its labels answer
(STAGE_TABLES, chosen from the labels meta): whole-slide or lobe necrosis labels train N, and P as neither on clean
animals only (dose at most --clean-dose in the tile manifests), their mined rows likewise; field pre-necrosis labels
train P; field classes (file=patch_classes.npy) train both, N's necrosis from class 2 unless necrosis=out leaves
class 2 out of N. truth= names whole-slide labels whose necrosis is the area and the metrics' truth (the untrimmed
polygons beside core-trimmed training labels, lobe labels without their edge band). Animals in --p-exclude never
enter P. P is fitted only when some row is pre-necrosis. Each fit weighs its rows so that each class carries half
the weight and, within a class, every study holding at least --min-cell-rows of its rows an equal share, thinner
studies' rows the plain balanced weight (cell_weights); the area weights stay out of the fit. Cutoffs come from
--inner-folds folds grouped by animal over the other animals (inner_groups): N's is the grid value with the lowest
area error, averaged over each study's animals that carry necrosis on whole slides and then over the studies, among
the values at which no clean animal's whole slides are called above N's --ceiling; P's the same over the field
animals with P applied where N's cutoff calls no necrosis, P's ceiling (off by default) on the clean animals' whole
slides. With no ceiling, or none met, the clean animals join the average with their called share as their error,
and an unmet ceiling is flagged. A held-out animal whose inner animals carry no pre-necrosis takes the lower median
of the other animals' P cutoffs, marked as a leak. Both stages are written along a stage axis in heads.npz; its
one-stage keys hold stage N.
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

# a tile's patches overlap in what they see, so a few per tile carry most of what the tile can teach
PER_TILE = 16
SEED = 0
TISSUE = 0.5  # patch_labels.py's HALF: a patch at least half tissue
THREADS = 4  # per worker, so 40 workers stay inside gpu1's 256 cores
CHUNK = 256  # tiles read from patches.npy at once, about 150 MB
COPIES = 3  # times a mined patch appears in the sample
PIXEL_TOLERANCE = 0.05  # relative, predict_slide_patches.py's TILE_TOLERANCE
STUDY = re.compile(r"[a-z0-9_]+")
OPTIONS = ("mined", "copies", "per_tile", "file", "gate")

STAGES = ("necrosis", "pre-necrosis")  # stage N, stage P
STAGE_KEYS = ("N", "P")
SCORE_STEMS = ("patch_scores", "patch_scores_pre")  # cache 0's score files per stage, _<k> added for cache k
STAGE_OPTIONS = ("truth", "necrosis")
STAGE_FILES = ("patch_labels.npy", "patch_classes.npy")
GRID = (0.05, 0.975, 0.025)  # low, high, step of the stage cutoff grid
# per stage the largest share of a clean animal's sampled whole-slide tissue a cutoff may call; None: no ceiling
CEILING = {"N": 0.005, "P": None}
CLEAN_DOSE = 89.0  # mg/kg; an animal at or below it is clean
INNER_FOLDS = 5
MIN_CELL_ROWS = 1000  # a study's rows of one class below this count get the plain balanced weight
CLASSES_VALUES = {"2": "necrosis", "1": "pre-necrosis", "0": "neither", "-1": "left out"}
# row: raw label + 1; columns: N target, P target, N truth, P truth; 1 trains or counts as the stage's class, 0 as
# its other class, -1 neither; the slide P columns hold a clean animal's values, the slide N truth is read from truth=
STAGE_TABLES = {
    "slide": np.array([[-1, -1, 0, 0], [0, 0, 0, 0], [1, -1, 1, 0]], np.int8),
    "field pre-necrosis": np.array([[-1, -1, -1, 0], [-1, 0, -1, 0], [-1, 1, -1, 1]], np.int8),
    "field classes": np.array([[-1, -1, 0, 0], [0, 0, 0, 0], [0, 1, 0, 1], [1, -1, 1, 0]], np.int8),
    "field classes, necrosis out": np.array([[-1, -1, 0, 0], [0, 0, 0, 0], [0, 1, 0, 1], [-1, -1, 1, 0]], np.int8),
}
MINED_ROW = (0, 0, -1, -1)  # not necrosis, neither (clean animals only), out of both areas


def sha256(path: Path) -> str:
    """The sha256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_cache(spec: list[str], per_tile: int, staged: bool = False) -> dict:
    """One --cache: its study, folders, mined file, copies, patches per tile, label file, truth and necrosis choice."""
    usage = ("give STUDY EMBEDDINGS LABELS [mined=PATH] [copies=N] [per_tile=N] [file=NAME] [gate=PATH], the study in "
             "a-z, 0-9 and _")
    if staged:
        usage = usage.replace(" [gate=PATH]", " [truth=PATH] [necrosis=train|out]")
    if len(spec) < 3 or not STUDY.fullmatch(spec[0]):
        raise SystemExit(f"--cache {' '.join(spec)}: {usage}")
    options = dict(o.split("=", 1) if "=" in o else (o, "") for o in spec[3:])
    allowed = OPTIONS + STAGE_OPTIONS if staged else OPTIONS
    if set(options) - set(allowed) or not all(options.values()) or len(options) < len(spec) - 3:
        raise SystemExit(f"--cache {' '.join(spec)}: {usage}")
    try:
        copies, per = int(options.get("copies", COPIES)), int(options.get("per_tile", per_tile))
    except ValueError:
        raise SystemExit(f"--cache {' '.join(spec)}: copies and per_tile are whole numbers") from None
    if copies < 0 or per < 1 or ("copies" in options and "mined" not in options):
        raise SystemExit(f"--cache {' '.join(spec)}: copies at least 0 and only with mined=, per_tile at least 1")
    if options.get("file", STAGE_FILES[0]) not in STAGE_FILES:
        raise SystemExit(f"--cache {' '.join(spec)}: file= is one of {', '.join(STAGE_FILES)}")
    if staged and "gate" in options:
        raise SystemExit(f"--cache {' '.join(spec)}: gate= goes without --stages")
    if options.get("necrosis", "train") not in ("train", "out"):
        raise SystemExit(f"--cache {' '.join(spec)}: necrosis= is train or out")
    return {"study": spec[0], "embeddings": Path(spec[1]), "labels_dir": Path(spec[2]),
            "mined": Path(options["mined"]) if "mined" in options else None, "copies": copies, "per_tile": per,
            "labels_file": options.get("file", STAGE_FILES[0]),
            "gate": Path(options["gate"]) if "gate" in options else None,
            "truth_dir": Path(options["truth"]) if "truth" in options else None,
            "necrosis": options.get("necrosis", "train")}


def tile_weights(labels: np.ndarray, label_meta: dict, labels_dir: Path) -> np.ndarray | None:
    """Per tile 1 when it holds a 1, else 1 / rest for labels that kept only a share rest of those tiles; else None."""
    rest = label_meta.get("rest")
    if rest is None:
        return None
    holding = (labels == 1).any(axis=(1, 2))
    lobes = list(label_meta.get("lobes", {}).values())
    expected = (sum(s["tiles_with_necrosis"] for s in lobes), sum(s["tiles_kept"] for s in lobes))
    if (int(holding.sum()), len(labels)) != expected:
        raise SystemExit(f"{labels_dir}: {int(holding.sum()):,} of {len(labels):,} tiles hold a 1, the meta's lobes "
                         f"say {expected[0]:,} of {expected[1]:,}")
    return np.where(holding, 1, 1 / rest).astype(np.float32)


def load_cache(cache: dict) -> dict:
    """The cache's descriptions, labels, tissue, animals and tile weights, checked against each other."""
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
            "tissue": tissue, "animals": animals, "tile_weight": tile_weights(labels, label_meta, labels_dir),
            "labels_sha256": sha256(labels_dir / "patch_labels.npy")}


def load_gated_cache(cache: dict) -> dict:
    """load_cache, then the label file named by file= and, with gate=, the patches the gate's head calls."""
    cache = load_cache(cache)
    path = cache["labels_dir"] / cache["labels_file"]
    if path.name != STAGE_FILES[0]:
        labels = np.load(path)
        if labels.shape != cache["labels"].shape or labels.min() < -1 or labels.max() > 1:
            raise SystemExit(f"{path}: not one value of -1, 0, 1 per patch of patch_labels.npy")
        cache.update(labels=labels, labels_sha256=sha256(path),
                     tile_weight=tile_weights(labels, cache["label_meta"], cache["labels_dir"]))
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
    if cache["tile_weight"] is not None:
        weights = weights * cache["tile_weight"][index[:, 0]]
    extra, record = add_mined(cache, index) if cache["mined"] else (np.zeros((0, 2), np.int64), None)
    cache.update(rows=np.concatenate([index, extra]), weights=np.concatenate([weights, np.zeros(len(extra), np.float32)]),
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
    """Necrosis score per patch description: sigmoid of the standardised float32 description dotted with coef plus intercept, as float32."""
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


def overlap(truth: np.ndarray, called: np.ndarray, weight: np.ndarray | None = None) -> tuple[float | None, float | None]:
    """DSC and IoU of two boolean arrays, each element counted weight times, None where neither holds a positive."""
    if weight is None:
        both, drawn, kept = int((truth & called).sum()), int(truth.sum()), int(called.sum())
    else:
        both, drawn, kept = (float(weight[m].sum()) for m in (truth & called, truth, called))
    if not drawn + kept:
        return None, None
    return round(2 * both / (drawn + kept), 4), round(both / (drawn + kept - both), 4)


def fold_numbers(own_scores: np.ndarray, own_labels: np.ndarray, counted: np.ndarray, cutoff: float,
                 weight: np.ndarray | None) -> dict:
    """Areas, DSC, IoU, balanced accuracy and AUROC of one held-out animal in one cache, each patch counted weight times."""
    called, truth = own_scores >= cutoff, own_labels == 1
    labelled = own_labels >= 0
    single = len(np.unique(truth[labelled])) < 2
    if weight is None:
        dsc, iou = overlap(truth[labelled], called[labelled])
        dsc_all, iou_all = overlap(truth[counted], called[counted])
        area_true, area_predicted = float(truth[counted].mean()), float(called[counted].mean())
        balanced = balanced_accuracy_score(truth[labelled], called[labelled])
        auroc = None if single else roc_auc_score(truth[labelled], own_scores[labelled])
    else:
        dsc, iou = overlap(truth[labelled], called[labelled], weight[labelled])
        dsc_all, iou_all = overlap(truth[counted], called[counted], weight[counted])
        area_true = float(np.average(truth[counted], weights=weight[counted]))
        area_predicted = float(np.average(called[counted], weights=weight[counted]))
        balanced = balanced_accuracy_score(truth[labelled], called[labelled], sample_weight=weight[labelled])
        auroc = None if single else roc_auc_score(truth[labelled], own_scores[labelled], sample_weight=weight[labelled])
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


def stage_kind(cache: dict) -> str:
    """The cache's row table name: slide for whole-slide or lobe necrosis labels, else one of the field tables."""
    label_meta = cache["label_meta"]
    field = "fields" in label_meta.get("inputs", {})
    label = label_meta.get("label", "necrosis")
    if cache["labels_file"] == "patch_classes.npy":
        if not field or (label_meta.get("classes") or {}).get("values") != CLASSES_VALUES:
            raise SystemExit(f"{cache['labels_dir']}: patch_classes.npy needs field labels whose classes are "
                             f"{CLASSES_VALUES}")
        return "field classes" if cache["necrosis"] == "train" else "field classes, necrosis out"
    if cache["necrosis"] != "train":
        raise SystemExit(f"{cache['labels_dir']}: necrosis=out goes with file=patch_classes.npy only")
    if field and label == "pre-necrosis":
        return "field pre-necrosis"
    if not field and label == "necrosis":
        return "slide"
    raise SystemExit(f"{cache['labels_dir']}: {label} labels on {'fields' if field else 'whole slides'} train no stage")


def animal_doses(cache: dict) -> dict[str, set[float]]:
    """Each animal's doses in mg/kg in the tile manifest its descriptions were made from; rows without one add none."""
    manifest = cache["meta"].get("source_manifest")
    if not manifest or not Path(manifest).exists():
        raise SystemExit(f"{cache['embeddings']}: the tile manifest {manifest} is missing")
    found: dict[str, set[float]] = {a: set() for a in cache["meta"]["animals"]}
    for row in json.loads(Path(manifest).read_text())["tiles"]:
        if row["animal"] in found and row.get("dose_mg") is not None:
            found[row["animal"]].add(float(row["dose_mg"]))
    return found


def load_stage_cache(cache: dict) -> dict:
    """load_cache, then the stage label file, the truth labels, the row table, the doses and the stain reference."""
    cache = load_cache(cache)
    if cache["labels_file"] == "patch_classes.npy":
        path = cache["labels_dir"] / "patch_classes.npy"
        if not path.exists():
            raise SystemExit(f"{cache['labels_dir']} holds no patch_classes.npy (field_patch_labels.py writes it with "
                             "--necrosis-label)")
        classes = np.load(path)
        if classes.shape != cache["labels"].shape or classes.min() < -1 or classes.max() > 2:
            raise SystemExit(f"{path}: not one value of -1 to 2 per patch of patch_labels.npy")
        cache.update(labels=classes, labels_sha256=sha256(path))
    kind = stage_kind(cache)
    truth, truth_meta = cache["labels"], None
    if cache["truth_dir"] is not None:
        truth_dir = cache["truth_dir"]
        truth_meta = json.loads((truth_dir / "patch_labels_meta.json").read_text())
        if kind != "slide" or truth_meta.get("label", "necrosis") != "necrosis":
            raise SystemExit(f"{truth_dir}: truth= takes whole-slide necrosis labels for whole-slide necrosis labels")
        if (truth_dir / "patch_labels_tiles.txt").read_text() != cache["tiles"]:
            raise SystemExit(f"the truth labels {truth_dir} and the descriptions {cache['embeddings']} list different "
                             "tiles")
        truth = np.load(truth_dir / "patch_labels.npy")
        if truth.shape != cache["labels"].shape or truth.min() < -1 or truth.max() > 1:
            raise SystemExit(f"{truth_dir}: patch_labels.npy is not one value of -1, 0, 1 per patch of the labels")
    if cache["mined"] is not None and kind != "slide":
        raise SystemExit(f"{cache['labels_dir']}: mined rows go with whole-slide necrosis labels only")
    reference = cache["meta"].get("stain_reference")
    return {**cache, "kind": kind, "table": STAGE_TABLES[kind], "truth": truth, "truth_meta": truth_meta,
            "doses": animal_doses(cache),
            "truth_sha256": None if cache["truth_dir"] is None else sha256(cache["truth_dir"] / "patch_labels.npy"),
            "stain_reference_sha256": sha256(Path(reference)) if reference and Path(reference).exists() else None}


def stage_columns(cache: dict, clean: set[str], excluded: set[str]) -> None:
    """Keep on the cache each row's target and truth per stage from its row table, the clean animals and --p-exclude."""
    rows, n_random, table = cache["rows"], cache["n_random"], cache["table"]
    flat = cache["labels"].reshape(len(cache["labels"]), -1)
    columns = table[flat[rows[:, 0], rows[:, 1]].astype(np.int16) + 1]  # int16 before the offset
    animal = cache["animals"][rows[:, 0]]
    if cache["kind"] == "slide":
        truth = cache["truth"].reshape(len(cache["truth"]), -1)[rows[:, 0], rows[:, 1]].astype(np.int16) + 1
        columns[:, 2] = table[truth, 2]
        columns[n_random:] = MINED_ROW
        unclean = ~np.isin(animal, sorted(clean))
        columns[unclean, 1] = -1
        columns[unclean, 3] = -1
    out = np.isin(animal, sorted(excluded))
    columns[out, 1] = -1
    columns[out, 3] = -1
    cache.update(target=columns[:, :2].copy(), truth_rows=columns[:, 2:].copy())


def check_stage_rows(caches: list[dict], names: list[str], clean: set[str]) -> dict:
    """Stages to fit, class holders, carriers and P's checked animals; stops on rows the stage fits cannot use."""
    drawn: set[str] = set()
    holders = {(s, v): set() for s in range(len(STAGES)) for v in (0, 1)}
    carriers: dict[int, set[str]] = {0: set(), 1: set()}  # necrosis on whole slides, pre-necrosis on fields
    p_checked: set[str] = set()  # animals with random rows that count in a P area
    for c in caches:
        animal = c["animals"][c["rows"][:, 0]]
        random = np.arange(len(animal)) < c["n_random"]
        drawn |= set(animal[random].tolist())
        for (s, v), held in holders.items():
            held |= set(animal[c["target"][:, s] == v].tolist())
        p_checked |= set(animal[random & (c["truth_rows"][:, 1] >= 0)].tolist())
        if c["kind"] == "slide":
            marked = (c["target"][:, 0] == 1) | (c["truth_rows"][:, 0] == 1)
            wrong = sorted(set(animal[marked].tolist()) & clean)
            if wrong:
                raise SystemExit(f"{c['labels_dir']}: clean animals {', '.join(wrong)} hold necrosis labels")
            carriers[0] |= set(animal[c["truth_rows"][:, 0] == 1].tolist())
        else:
            carriers[1] |= set(animal[c["truth_rows"][:, 1] == 1].tolist())
    missing = sorted(set(names) - drawn)
    if missing:
        raise SystemExit(f"no sampled tissue patch of {', '.join(missing)}")
    stages = [0, 1] if holders[(1, 1)] else [0]
    for s in stages:
        for v in (0, 1):
            if len(holders[(s, v)]) < 2:
                raise SystemExit(f"stage {STAGES[s]}: class {v} sits on {len(holders[(s, v)])} animals; held-out "
                                 "fits need 2")
    if len(carriers[0]) < 2:
        raise SystemExit(f"necrosis is measured on whole slides of {len(carriers[0])} animals; the cutoffs need 2")
    return {"stages": stages, "holders": holders, "carriers": carriers, "p_checked": p_checked}


def inner_groups(outer: str, names: list[str], study_of: dict[str, str], carriers: dict[int, set[str]],
                 folds: int) -> list[list[str]]:
    """The other animals dealt round robin into folds groups, study after study, carriers of N then of P first."""
    others = [b for b in names if b != outer]
    order: list[str] = []
    for study in dict.fromkeys(study_of[b] for b in names):
        members = [b for b in others if study_of[b] == study]
        order += sorted(members, key=lambda b: (b not in carriers[0], b not in carriers[1], names.index(b)))
    groups: list[list[str]] = [[] for _ in range(min(folds, len(others)))]
    for i, b in enumerate(order):
        groups[i % len(groups)].append(b)
    return groups


def job_stages(held: tuple[str, ...], group: tuple[str, ...], rows: dict) -> list[int]:
    """Stages a held set fits: both classes kept outside it, P in an inner job only with a P-checked group animal."""
    out = set(held)
    fitted = [s for s in rows["stages"] if rows["holders"][(s, 0)] - out and rows["holders"][(s, 1)] - out]
    if group and not set(group) & rows["p_checked"]:
        fitted = [s for s in fitted if s != 1]
    return fitted


def cell_weights(y: np.ndarray, study: np.ndarray, min_rows: int) -> tuple[np.ndarray, list[dict]]:
    """Fit weight per row: each class half of the total, split equally over its studies of at least min_rows rows."""
    n = len(y)
    weights = np.zeros(n, np.float64)
    cells = []
    for value in (False, True):
        members = y == value
        n_class = int(members.sum())
        counts = {int(s): int((members & (study == s)).sum()) for s in np.unique(study[members])}
        thick = [s for s, k in counts.items() if k >= min_rows]
        thin = sum(k for s, k in counts.items() if s not in thick)
        for s, k in counts.items():
            # thin cells keep sklearn's balanced weight; with one study every row gets it
            w = n / (2 * n_class) if s not in thick else n * (n_class - thin) / (2 * n_class * len(thick) * k)
            weights[members & (study == s)] = w
            cells.append({"class": int(value), "study": s, "rows": k, "weight": w, "share": w * k / n})
    return weights, cells


def called_shares(s_n: np.ndarray, s_p: np.ndarray | None, truth: np.ndarray, weight: np.ndarray,
                  grid: np.ndarray) -> tuple[np.ndarray, float]:
    """Weighted share N calls per grid cutoff, or with P scores the share P calls per (N, P) cutoff; the truth share."""
    g, total = len(grid), float(weight.sum())
    b_n = np.searchsorted(grid, s_n, side="right")  # grid values at or below each score: N calls at grid[i] when > i
    if s_p is None:
        hist = np.bincount(b_n, weights=weight, minlength=g + 1)
        called = hist[::-1].cumsum()[::-1][1:] / total
    else:
        b_p = np.searchsorted(grid, s_p, side="right")
        hist = np.bincount(b_n * (g + 1) + b_p, weights=weight, minlength=(g + 1) ** 2).reshape(g + 1, g + 1)
        left = hist.cumsum(axis=0)[:g]  # row i: N scores below grid[i]
        called = left[:, ::-1].cumsum(axis=1)[:, ::-1][:, 1:] / total  # column j: P scores at or above grid[j]
    return called, float(np.dot(weight, truth) / total)


def fit_stages(job: tuple) -> dict:
    """The stage heads of one held set on the rows of the animals not held; with a group, its animals' call tables."""
    out, outer, group, threads, cfg, fitted = job
    held = (outer, *group)
    sample = np.load(out / "sample.npz")
    stages = np.load(out / "sample_stages.npz")
    x = np.load(out / "sample_x.npy", mmap_mode="r")
    animal, weight, mined, cache = (sample[k] for k in ("animal", "weight", "mined", "cache"))
    target, truth = stages["target"], stages["truth"]
    study = np.asarray(cfg["cache_study"])[cache]
    grid = np.asarray(cfg["grid"])
    free = ~np.isin(animal, held)
    heads: dict[int, tuple] = {}
    record: dict = {"held": list(held), "stages": {}}
    entries, checked = [], {}
    with threadpool_limits(threads):
        for s in cfg["stages"]:
            train = free & (target[:, s] >= 0)
            y = target[train, s] == 1
            if s not in fitted:
                record["stages"][STAGES[s]] = {
                    "fitted": False, "n_train": int(train.sum()), "positives": int(y.sum()),
                    "reason": "one class only" if y.all() or not y.any() else "no group animal is checked on it"}
                continue
            fit_weight, cells = cell_weights(y, study[train], cfg["min_cell_rows"])
            features = np.asarray(x[train], dtype=np.float32)
            scaler = StandardScaler().fit(features)
            head = LogisticRegression(max_iter=MAX_ITER, class_weight=None)
            head.fit(scaler.transform(features, copy=False), y, sample_weight=fit_weight)
            del features
            heads[s] = (scaler, head)
            used, counts = np.unique(animal[train & mined], return_counts=True)
            record["stages"][STAGES[s]] = {
                "fitted": True, "n_train": int(train.sum()), "positives": int(y.sum()), "n_iter": int(head.n_iter_[0]),
                "weight_sum": float(fit_weight.sum()), "cells": cells,
                "mined_used_per_animal": dict(zip(used.tolist(), counts.tolist(), strict=True))}
        for v in group:
            own = (animal == v) & ~mined
            checked[v] = int(own.sum())
            for k in np.unique(cache[own]).tolist():
                check = own & (cache == k)
                rows = np.asarray(x[check], dtype=np.float32)
                scores = {s: h.predict_proba(sc.transform(rows))[:, 1] for s, (sc, h) in heads.items()}
                w = weight[check].astype(np.float64)
                entry = {"animal": v, "cache": k, "rows": int(check.sum()), "n_called": None, "n_truth": None,
                         "p_called": None, "p_truth": None}
                m = truth[check, 0] >= 0
                if 0 in scores and cfg["kinds"][k] == "slide" and m.any():
                    entry["n_called"], entry["n_truth"] = called_shares(scores[0][m], None, truth[check, 0][m] == 1,
                                                                        w[m], grid)
                m = truth[check, 1] >= 0
                if 0 in scores and 1 in scores and m.any():
                    entry["p_called"], entry["p_truth"] = called_shares(scores[0][m], scores[1][m],
                                                                        truth[check, 1][m] == 1, w[m], grid)
                entries.append(entry)
    (out / "fits" / f"{'+'.join(held)}.json").write_text(json.dumps({**record, "checked_rows": checked}) + "\n")
    final = None
    if not group:
        final = {s: {"mean": sc.mean_, "scale": sc.scale_, "coef": h.coef_[0], "intercept": float(h.intercept_[0]),
                     "n_iter": int(h.n_iter_[0]), "n_train": record["stages"][STAGES[s]]["n_train"]}
                 for s, (sc, h) in heads.items()}
    return {"outer": outer, "group": list(group), "record": record, "entries": entries, "heads": final}


def study_mean(errors: dict[str, tuple[str, np.ndarray]],
               studies: list[str]) -> tuple[np.ndarray | None, dict[str, np.ndarray]]:
    """The mean error per cutoff over each study's members, then over the studies holding any; None without members."""
    per = {}
    for study in studies:
        values = [e for s, e in errors.values() if s == study]
        if values:
            per[study] = np.mean(values, axis=0)
    return (np.mean(list(per.values()), axis=0) if per else None), per


def pick_cutoff(members: dict[str, tuple[str, np.ndarray]], clean: dict[str, tuple[str, np.ndarray]],
                grid: np.ndarray, ceiling: float | None, studies: list[str]) -> dict:
    """Least member error where no clean animal is called above the ceiling, else least error with the clean added."""
    feasible = np.zeros(len(grid), bool) if ceiling is None else np.ones(len(grid), bool)
    if ceiling is not None and clean:
        feasible = np.all([c <= ceiling for _, c in clean.values()], axis=0)
    if feasible.any():
        objective, per_study = study_mean(members, studies)
        allowed, source = np.flatnonzero(feasible), "nested: least error under the clean ceiling"
    else:
        # a clean animal's error is its called share
        objective, per_study = study_mean({**members, **{f"{b} clean": v for b, v in clean.items()}}, studies)
        allowed = np.arange(len(grid))
        source = ("nested: least error with the clean animals added" if ceiling is None else
                  "nested, ceiling unmet: least error with the clean animals added")
    index = int(allowed[np.argmin(objective[allowed])])
    worst = np.max([c for _, c in clean.values()], axis=0) if clean else np.zeros(len(grid))
    return {
        "index": index, "cutoff": float(grid[index]), "source": source, "ceiling": ceiling,
        "ceiling_met": None if ceiling is None else bool(feasible[index]), "end_hit": index in (0, len(grid) - 1),
        "study_minimum": {s: float(grid[allowed[np.argmin(e[allowed])]]) for s, e in per_study.items()},
        "trace": [{"cutoff": float(c), "error": round(float(objective[i]), 5),
                   "study_error": {s: round(float(e[i]), 5) for s, e in per_study.items()},
                   "clean_max_called": round(float(worst[i]), 5), "allowed": bool(feasible[i])}
                  for i, c in enumerate(grid)],
    }


def parse_ceiling(specs: list[str] | None) -> dict[str, float | None]:
    """Per stage key the ceiling from N=VALUE or P=VALUE (off for none), the defaults for the stages not named."""
    ceiling = dict(CEILING)
    for spec in specs or []:
        key, _, value = spec.partition("=")
        usage = f"--ceiling {spec}: give N=VALUE or P=VALUE, a share between 0 and 1 or off"
        try:
            number = None if value == "off" else float(value)
        except ValueError:
            raise SystemExit(usage) from None
        if key not in STAGE_KEYS or (number is not None and not 0 < number < 1):
            raise SystemExit(usage)
        ceiling[key] = number
    return ceiling


def share(called: np.ndarray, counted: np.ndarray, weight: np.ndarray | None) -> float:
    """The called share of the counted patches, each counted weight times, rounded to 4 places."""
    if weight is None:
        return round(float(called[counted].mean()), 4)
    return round(float(np.average(called[counted], weights=weight[counted])), 4)


def stage_numbers(called: np.ndarray, scores: np.ndarray | None, labels: np.ndarray, counted: np.ndarray,
                  weight: np.ndarray | None) -> dict:
    """fold_numbers for a call given as a mask: areas on the counted patches, overlaps and AUROC on the labelled."""
    truth, labelled = labels == 1, labels >= 0
    w = np.ones(labels.shape, np.float64) if weight is None else weight
    lw = None if weight is None else w[labelled]
    dsc, iou = overlap(truth[labelled], called[labelled], lw)
    dsc_all, iou_all = overlap(truth[counted], called[counted], None if weight is None else w[counted])
    single = len(np.unique(truth[labelled])) < 2
    balanced = None if single else balanced_accuracy_score(truth[labelled], called[labelled], sample_weight=lw)
    auroc = None if single or scores is None else roc_auc_score(truth[labelled], scores[labelled], sample_weight=lw)
    return {
        "area_true": round(float(np.average(truth[counted], weights=w[counted])), 4),
        "area_predicted": round(float(np.average(called[counted], weights=w[counted])), 4),
        "dsc": dsc, "iou": iou, "dsc_all": dsc_all, "iou_all": iou_all,
        "balanced_accuracy": None if balanced is None else round(float(balanced), 4),
        "auroc": None if auroc is None else round(float(auroc), 4),
    }


def cache_folds(cache: dict, k: int, a: str, tiles: np.ndarray, own: dict[int, np.ndarray], cut: dict[int, float],
                common: dict) -> tuple[list[dict], np.ndarray | None]:
    """The held-out folds of one animal in one cache per stage, the union on slides, and the 3x3 counts on fields."""
    counted = cache["tissue"][tiles] >= TISSUE
    weight = None
    if cache["tile_weight"] is not None:
        weight = np.broadcast_to(cache["tile_weight"][tiles, None, None], counted.shape).astype(np.float64)
    pre = 1 in own
    called_n = own[0] >= cut[0]
    alone = own[1] >= cut[1] if pre else np.zeros(counted.shape, bool)  # P without the cascade, a diagnostic
    called_p = ~called_n & alone
    base = {**common, "held_out": a, "cache": k, "study": cache["study"], "kind": cache["kind"],
            "n_tissue_patches": int(counted.sum())}
    raw = cache["labels"][tiles].astype(np.int16)
    folds: list[dict] = []
    if cache["kind"] == "slide":
        truth = cache["truth"][tiles]
        folds.append({**base, "stage": STAGES[0], "n_labelled_patches": int((truth >= 0).sum()),
                      **fold_numbers(own[0], truth, counted, cut[0], weight)})
        if pre:
            folds.append({**base, "stage": "necrosis or pre-necrosis", "n_labelled_patches": int((truth >= 0).sum()),
                          **stage_numbers(called_n | called_p, None, truth, counted, weight)})
            folds.append({**base, "stage": STAGES[1], "area_true": 0.0 if common["p_truth_known"] else None,
                          "area_predicted": share(called_p, counted, weight),
                          "area_predicted_alone": share(alone, counted, weight)})
        return folds, None
    if cache["kind"].startswith("field classes"):
        n_labels = np.where(raw < 0, -1, raw == 2).astype(np.int8)
        p_labels = np.where(raw < 0, -1, raw == 1).astype(np.int8)
        folds.append({**base, "stage": STAGES[0], "n_labelled_patches": int((n_labels >= 0).sum()),
                      **fold_numbers(own[0], n_labels, counted, cut[0], weight)})
    else:
        p_labels = raw.astype(np.int8)
        folds.append({**base, "stage": STAGES[0], "area_true": None,
                      "area_predicted": share(called_n, counted, weight)})
    if pre:
        folds.append({**base, "stage": STAGES[1], "n_labelled_patches": int((p_labels >= 0).sum()),
                      **stage_numbers(called_p, own[1], p_labels, counted, weight),
                      "area_predicted_alone": share(alone, counted, weight)})
    call = np.where(called_n, 2, np.where(called_p, 1, 0))
    labelled = raw >= 0  # the hand class: 2 necrosis, 1 pre-necrosis, 0 neither (field pre-necrosis labels: 1 or 0)
    confusion = np.bincount(raw[labelled] * 3 + call[labelled], minlength=9).reshape(3, 3)
    return folds, confusion


def run_stages(args: argparse.Namespace) -> None:
    """The two-stage run: sample with stage columns, fit the stage heads per held set, choose cutoffs, score, report."""
    if args.cutoff_from != "inner":
        raise SystemExit("--stages chooses cutoffs on grouped inner folds; --cutoff-from others is one-stage only")
    low, high, step = args.grid or GRID
    grid = np.round(np.arange(low, high + step / 2, step), 3)
    if not 0 < grid[0] < grid[-1] < 1:
        raise SystemExit(f"--grid {low} {high} {step}: cutoffs between 0 and 1, low below high")
    ceiling = parse_ceiling(args.ceiling)
    clean_dose = CLEAN_DOSE if args.clean_dose is None else args.clean_dose
    folds_k = INNER_FOLDS if args.inner_folds is None else args.inner_folds
    min_rows = MIN_CELL_ROWS if args.min_cell_rows is None else args.min_cell_rows
    if folds_k < 2 or min_rows < 1:
        raise SystemExit("--inner-folds at least 2, --min-cell-rows at least 1")

    caches = [load_stage_cache(parse_cache(spec, args.per_tile, staged=True)) for spec in args.cache]
    study_of = check_together(caches, same_label=False)
    names = list(study_of)
    studies = list(dict.fromkeys(c["study"] for c in caches))
    found: dict[str, set[float]] = {a: set() for a in names}
    for c in caches:
        for a, values in c["doses"].items():
            found[a] |= values
    unclear = {a: sorted(v) for a, v in found.items() if len(v) != 1}
    if unclear:
        raise SystemExit(f"animals without exactly one dose in the caches' tile manifests: {unclear}")
    dose = {a: next(iter(found[a])) for a in names}
    clean = {a for a in names if dose[a] <= clean_dose}
    excluded = set(args.p_exclude or [])
    if excluded - set(names):
        raise SystemExit(f"--p-exclude names no animal: {sorted(excluded - set(names))}")
    for c in caches:
        draw_rows(c)
        stage_columns(c, clean, excluded)
    rows = check_stage_rows(caches, names, clean)
    stages, carriers = rows["stages"], rows["carriers"]
    field_animals = sorted({a for c in caches if c["kind"] != "slide"
                            for a in c["animals"][c["rows"][c["truth_rows"][:, 1] >= 0, 0]].tolist()})
    groups = {a: inner_groups(a, names, study_of, carriers, folds_k) for a in names}
    plan = {(a, tuple(g)): job_stages((a, *g), tuple(g), rows) for a in names for g in [[], *groups[a]]}
    for a in names:
        if plan[(a, ())] != stages:
            raise SystemExit(f"{a}: the final head of a stage would see one class only")
        if not any(0 in plan[(a, tuple(g))] and set(g) & carriers[0] for g in groups[a]):
            raise SystemExit(f"{a}: no inner animal carries necrosis on a whole slide")
    if 1 in stages and not any(1 in plan[(a, tuple(g))] and set(g) & carriers[1] for a in names for g in groups[a]):
        raise SystemExit("no held-out animal has an inner animal carrying pre-necrosis on a field")

    (args.out / "fits").mkdir(parents=True, exist_ok=True)
    n_sample = write_sample(caches, args.out)
    target = np.concatenate([c["target"] for c in caches])
    truth_rows = np.concatenate([c["truth_rows"] for c in caches])
    np.savez(args.out / "sample_stages.npz", target=target, truth=truth_rows, stages=np.array(STAGES))
    fitted_count = {STAGES[s]: sum(s in v for v in plan.values()) for s in stages}
    print(f"=== {n_sample:,} patches sampled, {sum(len(c['rows']) - c['n_random'] for c in caches):,} of them mined; "
          f"N trains on {int((target[:, 0] >= 0).sum()):,} rows, P on {int((target[:, 1] >= 0).sum()):,}; "
          f"{len(plan)} held sets, fits per stage {fitted_count} ===", flush=True)

    cfg = {"grid": grid, "min_cell_rows": min_rows, "cache_study": [studies.index(c["study"]) for c in caches],
           "kinds": [c["kind"] for c in caches], "stages": stages}
    jobs = [(args.out, a, tuple(g), args.threads, cfg, plan[(a, tuple(g))]) for a in names for g in [[], *groups[a]]]
    final: dict[str, dict] = {}
    entries: dict[str, list[dict]] = {a: [] for a in names}
    fit_errors, table_rows = [], []
    # spawned workers, each starting with fresh BLAS thread state
    with ProcessPoolExecutor(max(1, args.workers), mp_context=get_context("spawn")) as pool:
        for done, result in enumerate(pool.map(fit_stages, jobs), 1):
            if result["group"]:
                entries[result["outer"]] += result["entries"]
            else:
                final[result["outer"]] = result
            fit_errors.append({**result["record"], "entries": [
                {"animal": e["animal"], "cache": e["cache"], "rows": e["rows"], "n_truth": e["n_truth"],
                 "n_called": None if e["n_called"] is None else e["n_called"].tolist(), "p_truth": e["p_truth"]}
                for e in result["entries"]]})
            table_rows += [(done - 1, e) for e in result["entries"] if e["p_called"] is not None]
            if done % 20 == 0 or done == len(jobs):
                print(f"  {done}/{len(jobs)} held sets fitted", flush=True)
    (args.out / "fit_errors.json").write_text(json.dumps(fit_errors) + "\n")
    g = len(grid)
    np.savez(args.out / "fit_tables.npz", job=np.array([j for j, _ in table_rows], np.int32),
             animal=np.array([e["animal"] for _, e in table_rows]), cache=np.array([e["cache"] for _, e in table_rows]),
             p_truth=np.array([e["p_truth"] for _, e in table_rows]),
             p_called=np.stack([e["p_called"] for _, e in table_rows]) if table_rows else np.zeros((0, g, g)),
             grid=grid)

    cutoffs: dict[str, dict] = {}
    for a in names:
        n_error, n_clean, p_error, p_clean = {}, {}, {}, {}
        for b in names:
            mine = [e for e in entries[a] if e["animal"] == b and e["n_called"] is not None]
            if mine and b in carriers[0]:
                n_error[b] = (study_of[b], np.mean([np.abs(e["n_called"] - e["n_truth"]) for e in mine], axis=0))
            if mine and b in clean:
                n_clean[b] = (study_of[b], np.mean([e["n_called"] for e in mine], axis=0))
        n_pick = pick_cutoff(n_error, n_clean, grid, ceiling["N"], studies)
        p_pick = None
        if 1 in stages:
            i = n_pick["index"]
            for b in names:
                mine = [e for e in entries[a] if e["animal"] == b and e["p_called"] is not None]
                on_fields = [e for e in mine if cfg["kinds"][e["cache"]] != "slide"]
                on_slides = [e for e in mine if cfg["kinds"][e["cache"]] == "slide"]
                if on_fields:
                    p_error[b] = (study_of[b], np.mean([np.abs(e["p_called"][i] - e["p_truth"]) for e in on_fields],
                                                       axis=0))
                if on_slides and b in clean:
                    p_clean[b] = (study_of[b], np.mean([e["p_called"][i] for e in on_slides], axis=0))
            if set(p_error) & carriers[1]:
                p_pick = pick_cutoff(p_error, p_clean, grid, ceiling["P"], studies)
        cutoffs[a] = {"necrosis": n_pick, "pre-necrosis": p_pick, "groups": groups[a]}
    if 1 in stages:
        nested = sorted(c["pre-necrosis"]["cutoff"] for c in cutoffs.values() if c["pre-necrosis"] is not None)
        borrowed = nested[(len(nested) - 1) // 2]
        for c in cutoffs.values():
            if c["pre-necrosis"] is None:
                index = int(np.argmin(np.abs(grid - borrowed)))
                c["pre-necrosis"] = {"index": index, "cutoff": borrowed, "ceiling": ceiling["P"], "ceiling_met": None,
                                     "end_hit": index in (0, g - 1), "study_minimum": None, "trace": None,
                                     "source": "borrowed: lower median of the nested P cutoffs, chosen with this "
                                               "animal's labels (leak)"}
    cut = {a: {s: cutoffs[a][STAGES[s]]["cutoff"] for s in stages} for a in names}

    folds: list[dict] = []
    confusion: dict[str, dict[str, np.ndarray]] = {}
    for k, cache in enumerate(caches):
        labels, animals, patches = cache["labels"], cache["animals"], cache["patches"]
        cache["scores_files"] = [SCORE_STEMS[s] + ("" if k == 0 else f"_{k}") + ".npy" for s in stages]
        maps = [np.lib.format.open_memmap(args.out / f, mode="w+", dtype=np.float16, shape=labels.shape)
                for f in cache["scores_files"]]
        for a in names:
            tiles = np.flatnonzero(animals == a)
            if not tiles.size:
                continue
            heads = final[a]["heads"]
            own = np.zeros((len(stages), len(tiles), *labels.shape[1:]), np.float32)
            for start in range(0, len(tiles), CHUNK):
                block = np.asarray(patches[tiles[start:start + CHUNK]])
                for i, s in enumerate(stages):
                    h = heads[s]
                    own[i, start:start + CHUNK] = patch_score(block, h["mean"], h["scale"], h["coef"], h["intercept"])
            for i, scores in enumerate(maps):
                scores[tiles] = own[i]  # half precision; the numbers below use the full scores
            if not (cache["tissue"][tiles] >= TISSUE).any():
                continue
            common = {"cutoff_necrosis": cut[a][0], "cutoff_pre_necrosis": cut[a].get(1),
                      "cutoff_source_pre_necrosis": cutoffs[a]["pre-necrosis"]["source"] if 1 in stages else None,
                      "n_iter": {STAGES[s]: h["n_iter"] for s, h in heads.items()},
                      "n_train_patches": {STAGES[s]: h["n_train"] for s, h in heads.items()},
                      "hit_max_iter": any(h["n_iter"] >= MAX_ITER for h in heads.values()),
                      "dose_mg": dose[a], "clean": a in clean, "p_excluded": a in excluded,
                      "p_truth_known": a in clean and a not in excluded}
            got, table = cache_folds(cache, k, a, tiles, dict(zip(stages, own, strict=True)), cut[a], common)
            folds += got
            if table is not None:
                per = confusion.setdefault(cache["study"], {})
                per[a] = per.get(a, np.zeros((3, 3), np.int64)) + table
            for f in got:
                if f.get("dsc") is not None or f.get("area_true") is not None:
                    print(f"{a} ({cache['study']}, cache {k}, {f['stage']}): area {f['area_true']} labelled, "
                          f"{f['area_predicted']} called, DSC {f.get('dsc')}", flush=True)
        for scores in maps:
            scores.flush()

    def nested_only(f: dict) -> bool:
        """The fold's P cutoff was chosen without its animal's labels."""
        return not (f["cutoff_source_pre_necrosis"] or "").startswith("borrowed")

    summary = {}
    for study in studies:
        mine = [f for f in folds if f["study"] == study]
        summary[study] = {
            "necrosis on whole slides": summarise([f for f in mine if f["stage"] == STAGES[0]
                                                   and f["kind"] == "slide"]),
            "necrosis or pre-necrosis on whole slides, against the necrosis truth": summarise(
                [f for f in mine if f["stage"] == "necrosis or pre-necrosis" and nested_only(f)]),
            "necrosis on fields": summarise([f for f in mine if f["stage"] == STAGES[0]
                                             and f["kind"].startswith("field classes")]),
            "pre-necrosis on fields": summarise([f for f in mine if f["stage"] == STAGES[1] and f["kind"] != "slide"
                                                 and nested_only(f)]),
            "pre-necrosis on fields, borrowed cutoffs (leak)": summarise(
                [f for f in mine if f["stage"] == STAGES[1] and f["kind"] != "slide" and not nested_only(f)]),
        }
    slide_folds = [f for f in folds if f["kind"] == "slide"]
    per_dose: dict[str, dict] = {}
    for f in slide_folds:
        cell = per_dose.setdefault(f["study"], {}).setdefault(f"{f['dose_mg']:g}", {})
        cell.setdefault(f["stage"], {"true": [], "called": [], "animals": []})
        cell[f["stage"]]["true"].append(f["area_true"])
        cell[f["stage"]]["called"].append(f["area_predicted"])
        cell[f["stage"]]["animals"].append(f["held_out"])
    area_per_dose = {study: {d: {stage: {
        "animals": v["animals"],
        "mean_area_true": None if None in v["true"] else round(float(np.mean(v["true"])), 4),
        "mean_area_called": round(float(np.mean(v["called"])), 4)} for stage, v in cells.items()}
        for d, cells in doses.items()} for study, doses in per_dose.items()}

    def slide_calls(a: str) -> dict:
        """Per whole-slide cache the held-out animal's called share per stage, P also without the cascade."""
        calls: dict[str, dict] = {}
        for f in slide_folds:
            if f["held_out"] == a:
                cell = calls.setdefault(str(f["cache"]), {})
                cell[f["stage"]] = f["area_predicted"]
                if "area_predicted_alone" in f:
                    cell["pre-necrosis without the cascade"] = f["area_predicted_alone"]
        return calls

    clean_calls = {a: slide_calls(a) for a in names if a in clean}
    check_calls = {a: slide_calls(a) for a in names if a in excluded}

    code = code_version(Path(__file__).name, "train_necrosis.py")
    meta, label_meta = caches[0]["meta"], caches[0]["label_meta"]
    stacked = {key: np.stack([np.stack([final[a]["heads"][s][key] for a in names]) for s in stages])
               for key in ("mean", "scale", "coef")}
    intercepts = np.array([[final[a]["heads"][s]["intercept"] for a in names] for s in stages])
    stage_cutoff = np.array([[cut[a][s] for a in names] for s in stages])
    np.savez(args.out / "heads.npz", animals=np.array(names), cutoff=stage_cutoff[0], mean=stacked["mean"][0],
             scale=stacked["scale"][0], coef=stacked["coef"][0], intercept=intercepts[0],
             encoder=meta["model"], grid=meta["patches"]["grid"], code=code,
             note=("score = sigmoid(((x - mean) / scale) @ coef + intercept) on a float16 patch description cast "
                   "to float32; the cutoff was chosen on one pass over whole training-grid tiles, on patches "
                   f"with at least {TISSUE} tissue; these keys hold stage {STAGE_KEYS[0]} ({STAGES[0]}), the stage_* "
                   "keys every stage along their first axis in stages order"),
             study=np.array([study_of[a] for a in names]), stages=np.array([STAGE_KEYS[s] for s in stages]),
             stage_label=np.array([STAGES[s] for s in stages]), stage_cutoff=stage_cutoff,
             stage_mean=stacked["mean"], stage_scale=stacked["scale"], stage_coef=stacked["coef"],
             stage_intercept=intercepts, stage_scores=np.array([SCORE_STEMS[s] for s in stages]),
             clean=np.array([a in clean for a in names]), dose_mg=np.array([dose[a] for a in names]),
             cascade=(f"{STAGES[0]} where its score is at or above its cutoff; else {STAGES[1]} where its score is at "
                      "or above its cutoff; else neither"))

    results = {
        "written": datetime.now(UTC).isoformat(timespec="seconds"),
        "code": code,
        "head": ("per stage LogisticRegression on standardised patch descriptions, class_weight None, sample_weight "
                 "from cell_weights"),
        "stages": {STAGES[s]: ("stage N: necrosis or not" if s == 0 else "stage P: pre-necrosis or neither, applied "
                               "where N calls no necrosis") for s in stages},
        "max_iter": MAX_ITER,
        "weights": {"rule": ("per fit and stage: each class half of the summed weight; within a class each study "
                             f"with at least {min_rows} rows an equal share, rows of thinner studies "
                             "n / (2 n_class); mean weight 1; area weights not used in the fit"),
                    "min_cell_rows": min_rows},
        "cutoff_rule": (f"outer: leave one animal out; inner: the other animals in {folds_k} groups (inner_groups), "
                        "each fitted without the held-out animal and the group; N: lowest grid value of least "
                        "absolute area error, averaged over each study's animals carrying necrosis on whole slides, "
                        "then over the studies, among values where no clean animal's whole slides are called above "
                        "N's ceiling; P: the same over the field animals with P applied where N's cutoff calls no "
                        "necrosis, P's ceiling on clean animals' whole slides; no ceiling, or none met: the clean "
                        "animals join the average with their called share as their error (an unmet ceiling flagged); "
                        "no inner animal carrying pre-necrosis: the lower median of the nested P cutoffs (leak)"),
        "cutoff_grid": [float(c) for c in grid],
        "ceiling": {STAGE_KEYS[s]: ceiling[STAGE_KEYS[s]] for s in stages},
        "clean_dose_mg": clean_dose,
        "clean": sorted(clean),
        "p_exclude": sorted(excluded),
        "carriers": {STAGES[s]: sorted(carriers[s]) for s in stages},
        "field_animals": field_animals,
        "fits": {"held_sets": len(plan), "per_stage": fitted_count},
        "cutoffs": cutoffs,
        "flags": {STAGES[s]: {
            "ceiling_unmet": [a for a in names if cutoffs[a][STAGES[s]]["ceiling_met"] is False],
            "grid_end": [a for a in names if cutoffs[a][STAGES[s]]["end_hit"]],
            "borrowed": [a for a in names if cutoffs[a][STAGES[s]]["source"].startswith("borrowed")]}
            for s in stages},
        "summary": summary,
        "area_per_dose": area_per_dose,
        "clean_calls": clean_calls,
        "check_calls": check_calls,
        "confusion_fields": {"rows": "hand class 0 neither, 1 pre-necrosis, 2 necrosis", "columns": "the call",
                             "counts": {s: {a: m.tolist() for a, m in per.items()} for s, per in confusion.items()},
                             "study_totals": {s: sum(per.values()).tolist() for s, per in confusion.items()}},
        "folds": folds,
        "sample": {"seed": SEED, "n_patches": n_sample,
                   "per_tile": {str(k): c["per_tile"] for k, c in enumerate(caches)},
                   "rows_stage": {STAGES[s]: {"1": int((target[:, s] == 1).sum()), "0": int((target[:, s] == 0).sum())}
                                  for s in range(len(STAGES))}},
        "files": {
            "heads.npz": ("one-stage keys (animals order) hold stage N; stages (N, P), stage_label, stage_mean, "
                          "stage_scale, stage_coef (stage, animal, dim), stage_intercept and stage_cutoff (stage, "
                          "animal), stage_scores (cache 0's score file per stage), clean, dose_mg, study"),
            "patch_scores.npy, patch_scores_pre.npy": ("float16, tiles x row x col: cache 0's patches scored by the "
                                                       "N and P heads fitted without their animal; _<k> for cache k"),
            "sample_x.npy, sample.npz": "the training rows, as a one-stage run writes them",
            "sample_stages.npz": "target and truth per row and stage (1, 0, -1), stage order as in stages",
            "fits/": "per held set: rows, positives, iterations, weight cells and mined rows per stage; rows checked",
            "fit_errors.json": "per held set in job order: the stage records and, per group animal and cache, N's "
                               "called share per grid cutoff and the truth share",
            "fit_tables.npz": "per group animal and cache: P's called share per (N cutoff, P cutoff) and its truth",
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
            "kind": c["kind"],
            "embeddings": str(c["embeddings"]),
            "embeddings_written": c["meta"]["written"],
            "source_manifest": c["meta"].get("source_manifest"),
            "animals": sorted(set(c["animals"].tolist())),
            "stain_matched": c["meta"].get("stain_matched"),
            "stain_reference": c["meta"].get("stain_reference"),
            "stain_reference_sha256": c["stain_reference_sha256"],
            "labels": str(c["labels_dir"]),
            "labels_file": c["labels_file"],
            "necrosis": c["necrosis"],
            "labels_written": c["label_meta"]["written"],
            "labels_code": c["label_meta"]["code"],
            "labels_rule": c["label_meta"]["rule"],
            "labels_sha256": c["labels_sha256"],
            "truth": None if c["truth_dir"] is None else {"labels": str(c["truth_dir"]), "sha256": c["truth_sha256"],
                                                          "rule": c["truth_meta"]["rule"]},
            "stage_table": c["table"].tolist(),
            "n_tiles": len(c["labels"]),
            "per_tile": c["per_tile"],
            "rows": {"random": c["n_random"], "mined": len(c["rows"]) - c["n_random"],
                     "target": {STAGES[s]: {"1": int((c["target"][:, s] == 1).sum()),
                                            "0": int((c["target"][:, s] == 0).sum())} for s in range(len(STAGES))}},
            "scores": c["scores_files"],
            "tile_weight": None if c["tile_weight"] is None else {
                "rest": c["label_meta"]["rest"], "tiles_at_1": int((c["tile_weight"] == 1).sum()),
                "tiles_weighted": int((c["tile_weight"] != 1).sum()), "weight": float(1 / c["label_meta"]["rest"])},
            "hard_negatives": c["hard_negatives"],
        } for c in caches],
        "animals": {a: {"study": study_of[a], "dose_mg": dose[a], "clean": a in clean, "p_excluded": a in excluded,
                        "caches": {str(k): {STAGES[s]: {
                            "1": int(((c["animals"][c["rows"][:, 0]] == a) & (c["target"][:, s] == 1)).sum()),
                            "0": int(((c["animals"][c["rows"][:, 0]] == a) & (c["target"][:, s] == 0)).sum())}
                            for s in range(len(STAGES))}
                            for k, c in enumerate(caches) if (c["animals"] == a).any()}} for a in names},
    }
    (args.out / "patch_head_results.json").write_text(json.dumps(results, indent=1) + "\n")
    for study, parts in summary.items():
        print(f"=== {study}: " + "; ".join(f"{name}: area error {s['mean_absolute_area_error']}, DSC "
                                         f"{s['mean_dsc_necrotic']} over {s['n_necrotic_slides']}"
                                         for name, s in parts.items() if s["n_necrotic_slides"]) + " ===")
    print(f"=== flags {results['flags']}; written to {args.out} ===")


def main() -> None:
    """Sample, fit every head and cutoff, score every patch held out, and write heads, scores and metrics."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache", nargs="+", action="append", required=True,
                        metavar="STUDY EMBEDDINGS LABELS [mined=PATH] [copies=N] [per_tile=N]",
                        help="a study key, embed_tiles.py --patches output and its labels folder, optionally a "
                             "mined.npz on its tiles; repeat for more caches; with --stages also file=, truth= and "
                             "necrosis=")
    parser.add_argument("--out", type=Path, required=True, help="a new or empty folder")
    parser.add_argument("--per-tile", type=int, default=PER_TILE, help="patches per tile where a cache gives none")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--threads", type=int, default=THREADS)
    parser.add_argument("--cutoff-from", choices=("inner", "others"), default="inner",
                        help="inner: on heads fitted without the held-out animal and each other animal in turn; "
                             "others: on the other animals, each scored by the head fitted without it")
    parser.add_argument("--stages", action="store_true",
                        help="fit stage N (necrosis or not) and stage P (pre-necrosis or neither) per animal")
    parser.add_argument("--clean-dose", type=float, help=f"with --stages: clean animals' highest dose, {CLEAN_DOSE}")
    parser.add_argument("--p-exclude", nargs="+", metavar="ANIMAL", help="with --stages: animals kept out of stage P")
    parser.add_argument("--ceiling", nargs="+", metavar="STAGE=SHARE",
                        help=f"with --stages: per stage (N, P) clean animals' largest called share or off, {CEILING}")
    parser.add_argument("--grid", type=float, nargs=3, metavar=("LOW", "HIGH", "STEP"),
                        help=f"with --stages: the cutoff grid, {GRID}")
    parser.add_argument("--inner-folds", type=int, help=f"with --stages: inner groups, {INNER_FOLDS}")
    parser.add_argument("--min-cell-rows", type=int,
                        help=f"with --stages: rows a study needs in a class for its equal share, {MIN_CELL_ROWS}")
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"{args.out} is not empty, which a running or finished run leaves; give a new --out")
    if args.stages:
        run_stages(args)
        return
    staged_only = [name for name, value in (("--clean-dose", args.clean_dose), ("--p-exclude", args.p_exclude),
                                            ("--ceiling", args.ceiling), ("--grid", args.grid),
                                            ("--inner-folds", args.inner_folds),
                                            ("--min-cell-rows", args.min_cell_rows)) if value is not None]
    if staged_only:
        raise SystemExit(f"{', '.join(staged_only)}: only with --stages")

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
    print(f"=== {n_sample:,} patches sampled, {args.per_tile} per tile, "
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
                               "errors": {v: {str(k): e for k, e in per.items()} for v, per in result["errors"].items()},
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
            weight = None
            if cache["tile_weight"] is not None:
                weight = np.broadcast_to(cache["tile_weight"][tiles, None, None], own_labels.shape).astype(np.float64)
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
                **fold_numbers(own_scores, own_labels, counted, cutoffs[a], weight),
            }
            cache["folds"].append(fold)
            folds.append(fold)
            print(f"{a} ({cache['study']}, cache {k}): cutoff {fold['cutoff']:.3f}, area {fold['area_true']:.1%} drawn, "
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
        **summary,
        "folds": caches[0]["folds"],
        "files": {
            "heads.npz": "per animal (animals order): scaler mean and scale, coef, intercept, cutoff, study, dose_mg; "
                         "its note says what the cutoff applies to",
            "patch_scores.npy": "float16, tiles x row x col: each training tile's patches scored by the head "
                                "fitted without its animal; patch_scores_<k>.npy for cache k after the first",
            "sample_x.npy, sample.npz": (f"the training sample: descriptions, tile, patch (row * {meta['patches']['grid'][1]} + col), label, "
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
            "tile_weight": None if c["tile_weight"] is None else {
                "rest": c["label_meta"]["rest"], "tiles_at_1": int((c["tile_weight"] == 1).sum()),
                "tiles_weighted": int((c["tile_weight"] != 1).sum()), "weight": float(1 / c["label_meta"]["rest"])},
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
