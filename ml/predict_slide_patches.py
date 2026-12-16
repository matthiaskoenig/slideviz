"""Per-patch necrosis map over a whole slide, from overlapping tiles embedded and scored on the fly; with stage heads
also the pre-necrosis map from the same pass.

    uv run python predict_slide_patches.py --heads <train_patch_head.py output> \
        [--embeddings <its training cache>] --tiles <export_field_tiles.py --slide output> \
        --out <dir> --device cuda:0 [--stain-reference <stain_stats.py output>]
    HF_HUB_CACHE=<model>/hf HF_HUB_OFFLINE=1 uv run python predict_slide_patches.py --heads <model folder> \
        --tiles <...> --out <dir> --device cuda:0

Heads whose record lists no caches (one training cache, as the heads of necrosis_map_2026-11-22) need --embeddings: a slide
in that cache's tile manifest is a training slide, and the heads must have been fitted on raw tiles. Heads whose
record lists their caches (train_patch_head.py with several caches or --stages) need no --embeddings (one given must
be one of the caches): a slide in any cache's tile manifest is a training slide of the animal named there, and its
head is checked in every cache listing the slide. A slide in no cache whose own tiles name a training animal at the
dose heads.npz records for it (stage heads: another lobe of a training animal) is scored and checked as that animal's,
in the caches holding the animal. For any other slide each head is checked in the first cache holding its animal.

A model folder (model.json beside heads.npz, built by make_model_folder.py) needs no training cache: the tile
geometry and encoder settings come from model.json and heads.npz must match its recorded sha256. A folder whose
model.json lists no caches scores every slide as outside training; one listing them looks the slide up in the
slides listed per cache. Its stain_reference.json is the reference wherever tiles are matched, unless
--stain-reference names another.

Colour. Heads without a cache list take raw tiles, or tiles matched with --stain-reference (or the folder's
reference). Heads with a cache list: a training slide's tiles are treated as its caches' tiles were (raw: no
reference allowed; matched: the reference must have the sha256 the cache recorded); a slide outside training needs
the matched caches' reference when any cache was matched, else it is treated as for heads without a cache list.

With a reference, each tile's colours are matched onto its target before the encoder (Reinhard in LAB), from the
slide's statistics in the reference, or from a fixed sample of its tiles when it is not listed. Every tile passes
the frozen encoder once, its patch descriptions are rounded to half precision as the training ones were and scored
on the CPU while the GPU embeds the next batch, and each pixel's map value is the mean of the scores of the tiles
covering it. A training slide is scored by the head fitted without its animal, against that head's cutoff; a slide
outside training (another animal or species) by the mean of every head's score, against the mean of their cutoffs.
The descriptions (about 90 GB a slide) are discarded after scoring. Each head used must first reproduce its stored
training scores bit for bit. Tiles must match the training tiles in pixel size and edge in um within TILE_TOLERANCE.

Stage heads (heads.npz with stages, from train_patch_head.py --stages): stage N (necrosis) from the one-stage keys,
stage P (pre-necrosis) from the stage_* keys at index 1, both from the same descriptions and averaged the same way;
the map file holds "mean" (N) and "mean_pre" (P), and its meta the stages, their labels and the cutoff used per
stage. Applying P only where N calls no necrosis is scripts/necrosis_slides.py's step.

The same pass keeps the encoder's attention: in its last block, the summary token's (CLS) attention to each patch,
averaged over the heads and multiplied by the number of patches (1 = an even spread over the tile). A hook recomputes
only that row of the attention weights from the block's input, so the forward pass and the patch descriptions stay
as they are. Each pixel's attention is the mean over the tiles covering it, as for the scores; it is stored as the
mean over patch-sized blocks, log2 as uint8 codes, in <slide>_attention.npz beside the map, for the viewer. The
heads never see these weights.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import timm
import torch
from embed_tiles import (
    BATCH,
    DTYPE,
    INPUT_PX,
    MODEL,
    PATCH_DTYPE,
    WORKERS,
    TileSet,
    build_transform,
)
from stain_norm import read_reference, tile_stats
from torch.utils.data import DataLoader
from train_necrosis import code_version
from train_patch_head import CHUNK, patch_score  # check_head scores by this chunk

TILE_TOLERANCE = 0.05  # relative; rat level 1 is 0.4546 um/px, the mouse training tiles' 0.4421
QUEUE = 2  # batches copied off the GPU and waiting for the scoring thread
ATTENTION_SUFFIX = "_attention.npz"
ATTENTION_LOG2 = (-4.0, 4.0)  # log2 attention spanned by the uint8 codes 1 to 255; code 0: no tile covers the block
HEAD_KEYS = ("mean", "scale", "coef", "intercept", "cutoff")  # per animal; stage_<key> holds them per stage
STAGE_LETTERS = ("N", "P")  # the stages this script maps, in heads.npz stages order


def sha256(path: Path) -> str:
    """The sha256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def score(patches: np.ndarray, part: np.ndarray, view: dict, k: int) -> np.ndarray:
    """One stage's scores per patch for the tiles in part, by head k, in train_patch_head.py's arithmetic."""
    return patch_score(patches[part], view["mean"][k], view["scale"][k], view["coef"][k], view["intercept"][k])


def mean_score(patches: np.ndarray, view: dict, chosen: list[int]) -> np.ndarray:
    """Mean score per patch over the chosen heads of one stage, each folded into one weight column and offset."""
    coef, scale, mean = view["coef"][chosen], view["scale"][chosen], view["mean"][chosen]
    weight = (coef / scale).T.astype(np.float32)  # (dim, heads)
    offset = (view["intercept"][chosen] - (mean / scale * coef).sum(axis=1)).astype(np.float32)
    logit = np.asarray(patches, np.float32) @ weight + offset
    return (1 / (1 + np.exp(-logit))).mean(axis=-1, dtype=np.float32)


def slide_scores(patches: np.ndarray, view: dict, chosen: list[int]) -> np.ndarray:
    """One stage's scores per patch: by one head in the training arithmetic, or the mean over several."""
    if len(chosen) == 1:
        return score(patches, np.arange(len(patches)), view, chosen[0])
    return mean_score(patches, view, chosen)


def check_head(view: dict, k: int, animal: str, train_patches: np.ndarray,
               train_animals: np.ndarray, stored: np.ndarray) -> dict:
    """Head k on its animal's first training chunk, scored in one piece in training; stops unless bit for bit."""
    part = np.flatnonzero(train_animals == animal)[:CHUNK]
    if not part.size:
        raise SystemExit(f"the training cache holds no tiles of {animal} to check its head on")
    differ = int((score(train_patches, part, view, k).astype(stored.dtype) != stored[part]).sum())
    if differ:
        raise SystemExit(f"{animal}: the head reproduces its stored scores on {part.size} tiles with {differ} "
                         "patches different, nothing written")
    return {"tiles": int(part.size), "patches_different": differ}


def stage_views(heads: np.lib.npyio.NpzFile) -> tuple[list[str], list[str], list[dict]]:
    """Stage letters, labels and per stage the heads by HEAD_KEYS: N from the one-stage keys, P from stage_*[1]."""
    views = [{key: heads[key] for key in HEAD_KEYS}]
    if "stages" not in heads.files:
        return ["N"], [], views
    letters = [str(s) for s in heads["stages"]]
    if tuple(letters) != STAGE_LETTERS[:len(letters)]:
        raise SystemExit(f"heads.npz stages {letters}; this script maps {', '.join(STAGE_LETTERS)} in that order")
    if "stage_label" not in heads.files or len(heads["stage_label"]) != len(letters):
        raise SystemExit(f"heads.npz stages {letters} need one stage_label each")
    labels = [str(s) for s in heads["stage_label"]]
    for s in range(len(letters)):
        view = {key: heads[f"stage_{key}"][s] for key in HEAD_KEYS}
        if s == 0:
            if not all(np.array_equal(view[key], views[0][key]) for key in HEAD_KEYS):
                raise SystemExit("heads.npz: stage N in the stage_* keys differs from the one-stage keys")
            continue
        views.append(view)
    return letters, labels, views


def load_heads(heads_dir: Path) -> tuple[np.lib.npyio.NpzFile, dict, list[str], dict]:
    """The heads, their record (or model.json), animal names, and pixel size and tile edge in um of their labels."""
    heads = np.load(heads_dir / "heads.npz")
    if (heads_dir / "model.json").exists():
        model = json.loads((heads_dir / "model.json").read_text())
        tile = model["tile"]
        return heads, model, heads["animals"].tolist(), {"um_per_px": tile["um_per_px"], "tile_um": tile["tile_um"]}
    results = json.loads((heads_dir / "patch_head_results.json").read_text())
    geometry = json.loads((Path(results["inputs"]["labels"]) / "patch_labels_meta.json").read_text())["geometry"]
    um_per_px = float(np.median(list(geometry["um_per_px"].values())))
    (size_px,) = geometry["size_px"]
    return heads, results, heads["animals"].tolist(), {"um_per_px": um_per_px, "tile_um": size_px * um_per_px}


def cache_records(results: dict, folder: bool, n_stages: int) -> list[dict] | None:
    """Per listed training cache: slides, animals, colour, (record) descriptions and score files; None if unlisted."""
    if "caches" not in results:
        return None
    dtype = str(PATCH_DTYPE).removeprefix("torch.")
    records = []
    for k, c in enumerate(results["caches"]):
        if folder:
            records.append({"study": c["study"], "slides": c["slides"], "animals": set(c["animals"]),
                            "matched": bool(c["stain_matched"]), "reference_sha256": c["stain_reference_sha256"],
                            "embeddings": None, "scores": None})
            continue
        embeddings = Path(c["embeddings"])
        meta = json.loads((embeddings / "embeddings_meta.json").read_text())
        if meta["input_px"] != INPUT_PX or (meta.get("patches") or {}).get("dtype") != dtype:
            raise SystemExit(f"cache {k} ({embeddings}) holds descriptions made differently from this script's")
        manifest = Path(c.get("source_manifest") or meta["source_manifest"])
        if not manifest.exists():
            raise SystemExit(f"cache {k}: its tile manifest {manifest} is missing, so its training slides are unknown")
        slides: dict[str, str] = {}
        for row in json.loads(manifest.read_text())["tiles"]:
            if slides.setdefault(row["slide"], row["animal"]) != row["animal"]:
                raise SystemExit(f"{manifest} names two animals for {row['slide']}")
        scores = c["scores"] if isinstance(c["scores"], list) else [c["scores"]]
        if len(scores) != n_stages:
            raise SystemExit(f"cache {k} lists {len(scores)} score files for {n_stages} stages")
        matched, reference = bool(meta.get("stain_matched")), meta.get("stain_reference")
        found = sha256(Path(reference)) if reference and Path(reference).exists() else None
        recorded = c.get("stain_reference_sha256") or found
        if matched and recorded is None:
            raise SystemExit(f"cache {k} was matched onto {reference}, which is missing, and its record holds no "
                             "sha256 of it")
        if matched and found is not None and found != recorded:
            raise SystemExit(f"cache {k}: {reference} differs from the sha256 its record holds")
        records.append({"study": c["study"], "slides": slides, "animals": set(c.get("animals") or meta["animals"]),
                        "matched": matched, "reference_sha256": recorded if matched else None,
                        "embeddings": embeddings, "scores": scores})
    return records


def find_training(caches: list[dict], slide: str, names: list[str], rows: list[dict],
                  doses: np.ndarray | None) -> tuple[str | None, list[int], str | None]:
    """The slide's training animal, the caches it is found in and how (slide or animal); (None, [], None) if none."""
    found = [k for k, c in enumerate(caches) if slide in c["slides"]]
    animals = sorted({caches[k]["slides"][slide] for k in found})
    if len(animals) > 1:
        raise SystemExit(f"{slide} is listed as {' and as '.join(animals)} in the caches {found}")
    if animals:
        return (animals[0], found, "slide") if animals[0] in names else (None, [], None)
    # an unlisted slide of a training animal: the animal its tiles name, at the dose heads.npz records for it
    named, given = {r.get("animal") for r in rows}, {r.get("dose_mg") for r in rows}
    if doses is None or len(named) != 1 or len(given) != 1 or None in named or None in given:
        return None, [], None
    ((animal,), (dose,)) = named, given
    # the animal as its tiles name it, or with the dose in front as the mouse cache names it (m3 at 281 is 281mg_m3)
    animal = next((a for a in (str(animal), f"{round(float(dose)):03d}mg_{animal}") if a in names), None)
    if animal is None or float(dose) != float(doses[names.index(animal)]):
        return None, [], None
    return animal, [k for k, c in enumerate(caches) if animal in c["animals"]], "animal"


def tile_reference(caches: list[dict], found: list[int], slide: str, given: Path | None,
                   default: Path | None) -> Path | None:
    """The reference the slide's tiles are matched onto (None: raw), as its caches' tiles or the matched caches'."""
    used = found or list(range(len(caches)))
    treatments = {caches[k]["reference_sha256"] if caches[k]["matched"] else None for k in used}
    if found and len(treatments) > 1:
        raise SystemExit(f"{slide} is listed in caches {found} whose tiles were coloured differently")
    matched = sorted(t for t in treatments if t is not None)
    if len(matched) > 1:
        raise SystemExit("the caches were matched onto different references, so no one colour fits a slide outside "
                         "training")
    if not matched:
        if found and given is not None:
            raise SystemExit(f"{slide} trained on raw tiles (caches {found}); run it without --stain-reference")
        return None if found else given or default
    reference = given or default
    reference_sha256 = None if reference is None else sha256(reference)
    if reference_sha256 != matched[0]:
        other = "" if reference is None else f", not {reference} (sha256 {reference_sha256[:16]}...)"
        raise SystemExit(f"{slide}: the heads were fitted on tiles matched onto a reference with sha256 "
                         f"{matched[0][:16]}...{other}; give that reference as --stain-reference")
    return reference


def check_caches(caches: list[dict], views: list[dict], letters: list[str], names: list[str], chosen: list[int],
                 found: list[int], heads_dir: Path) -> dict:
    """check_head per chosen head and stage: in each cache found for the slide, else the first holding the animal."""
    check: dict[str, dict] = {}
    opened: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for k in chosen:
        animal = names[k]
        where = found or [next((j for j, c in enumerate(caches) if animal in c["animals"]), -1)]
        if where == [-1]:
            raise SystemExit(f"no cache holds tiles of {animal} to check its head on")
        for j in where:
            if j not in opened:
                embeddings = caches[j]["embeddings"]
                opened[j] = (np.load(embeddings / "patches.npy", mmap_mode="r"),
                             np.array((embeddings / "animals.txt").read_text().split()))
            patches, animals = opened[j]
            entry = check.setdefault(animal, {}).setdefault(f"cache {j}", {})
            for s, (letter, view) in enumerate(zip(letters, views, strict=True)):
                stored = np.load(heads_dir / caches[j]["scores"][s], mmap_mode="r")
                try:
                    entry[letter] = check_head(view, k, animal, patches, animals, stored)
                except SystemExit as stop:
                    raise SystemExit(f"cache {j}, stage {letter}: {stop}") from None
    return check


def unlike_training(geometry: dict, trained: dict) -> str | None:
    """How the tiles' pixel size or edge differs from the training tiles' beyond TILE_TOLERANCE, or None."""
    edge = geometry["size_px"] * geometry["um_per_px"]
    written_um = geometry.get("written_um_per_px", geometry["um_per_px"])  # tiles shrunk from a finer level
    for name, value, train in (("pixel size", written_um, trained["um_per_px"]),
                               ("tile edge", edge, trained["tile_um"])):
        if abs(value / train - 1) > TILE_TOLERANCE:
            return f"{name} {value:.4f} um is {value / train - 1:+.1%} off the training tiles' {train:.4f} um"
    return None


def training_animal(embeddings_meta: dict, slide: str, names: list[str]) -> str | None:
    """A training slide's animal from the embeddings' tile manifest; None outside training or without its head."""
    rows = json.loads(Path(embeddings_meta["source_manifest"]).read_text())["tiles"]
    animal = next((r["animal"] for r in rows if r["slide"] == slide), None)
    return animal if animal in names else None


def map_frame(rows: list[dict]) -> tuple[int, int, tuple[int, int], int]:
    """Top, left, shape and tile size of the map covering these tile rows."""
    size = rows[0]["size_px"]
    top, left = min(r["y"] for r in rows), min(r["x"] for r in rows)
    shape = (max(r["y"] for r in rows) + size - top, max(r["x"] for r in rows) + size - left)
    return top, left, shape, size


def mean_map(total: np.ndarray, count: np.ndarray) -> np.ndarray:
    """total / count per pixel as float32, NaN where count is 0."""
    return np.where(count > 0, total / np.maximum(count, 1), np.nan).astype(np.float32)


def pixel_patch(size_px: int, grid: int) -> np.ndarray:
    """The patch row (or column) each tile pixel's centre falls in, with patch edges at r * size_px / grid."""
    return ((np.arange(size_px) + 0.5) * grid / size_px).astype(int)


def summary_attention(module: torch.nn.Module, x: torch.Tensor, prefix: int) -> torch.Tensor:
    """The summary token's attention to each patch in a timm attention block, mean over heads; 1 = an even spread."""
    batch, tokens, _ = x.shape
    qkv = module.qkv(x).reshape(batch, tokens, 3, module.num_heads, module.head_dim).permute(2, 0, 3, 1, 4)
    q, k = module.q_norm(qkv[0]), module.k_norm(qkv[1])
    # the block's explicit path: softmax(q * scale @ k^T), here for the summary token's row only
    weights = ((q[:, :, :1] * module.scale) @ k.transpose(-2, -1)).softmax(dim=-1)
    return weights[:, :, 0, prefix:].float().mean(dim=1) * (tokens - prefix)


def attention_codes(mean: np.ndarray, factor: int) -> np.ndarray:
    """A level map averaged over factor x factor blocks from its first pixel as uint8 log2 codes; 0: no tile covers."""
    rows, cols = -(-mean.shape[0] // factor), -(-mean.shape[1] // factor)
    padded = np.full((rows * factor, cols * factor), np.nan, np.float32)
    padded[:mean.shape[0], :mean.shape[1]] = mean
    blocks = padded.reshape(rows, factor, cols, factor)
    seen = np.isfinite(blocks)
    covered = seen.sum(axis=(1, 3))
    total = np.where(seen, blocks, 0.0).sum(axis=(1, 3), dtype=np.float64)
    low, high = ATTENTION_LOG2
    with np.errstate(divide="ignore", invalid="ignore"):
        log2 = np.log2(total / covered)
    codes = np.clip(np.round((log2 - low) / (high - low) * 254) + 1, 1, 255)
    return np.where(covered > 0, codes, 0).astype(np.uint8)


def main() -> None:
    """Check the slide's heads, embed and score every tile per stage, average onto the slide, and write the maps."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--heads", type=Path, required=True,
                        help="train_patch_head.py output, or a model folder (model.json beside heads.npz)")
    parser.add_argument("--embeddings", type=Path, default=None,
                        help="the training cache of heads whose record lists no caches; not needed otherwise")
    parser.add_argument("--tiles", type=Path, required=True, help="export_field_tiles.py --slide output, one slide")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch", type=int, default=BATCH)
    parser.add_argument("--workers", type=int, default=WORKERS)
    parser.add_argument("--stain-reference", type=Path, default=None,
                        help="stain_stats.py output: match each tile onto its target before the encoder")
    args = parser.parse_args()

    heads, results, names, trained = load_heads(args.heads)
    folder = (args.heads / "model.json").exists()
    letters, labels, views = stage_views(heads)
    staged = "stages" in heads.files
    caches = cache_records(results, folder, len(views))
    folder_reference = args.heads / "stain_reference.json" if folder else None
    if folder_reference is not None and not folder_reference.exists():
        folder_reference = None
    dtype = str(PATCH_DTYPE).removeprefix("torch.")
    if caches is not None:
        if str(heads["encoder"]) != MODEL or (folder and (results["input_px"] != INPUT_PX
                                                          or results["patch_dtype"] != dtype)):
            raise SystemExit("the heads were fitted on descriptions made differently from this script's")
        if not folder and args.embeddings is not None and args.embeddings.resolve() not in {
                c["embeddings"].resolve() for c in caches}:
            raise SystemExit(f"--embeddings {args.embeddings} is none of the caches the heads were fitted on")
    elif folder:
        if staged:
            raise SystemExit(f"{args.heads}: stage heads in a model folder whose model.json lists no caches; "
                             "rebuild it with make_model_folder.py")
        train_meta = {"input_px": results["input_px"], "stain_matched": results["stain_matched_training"],
                      "patches": {"dtype": results["patch_dtype"]}}
        if args.stain_reference is None and folder_reference is not None:
            args.stain_reference = folder_reference
    elif staged:
        raise SystemExit(f"{args.heads}: stage heads whose record lists no caches cannot be checked per stage")
    elif args.embeddings is None:
        raise SystemExit(f"{args.heads} is no model folder (no model.json) and its record lists no caches, so "
                         "--embeddings is needed")
    else:
        train_meta = json.loads((args.embeddings / "embeddings_meta.json").read_text())
    manifest = json.loads((args.tiles / "manifest.json").read_text())
    rows = manifest["tiles"]
    ((_, geometry),) = manifest["fields"].items()
    slide = geometry["slide"]
    if not geometry.get("whole_slide"):
        raise SystemExit(f"{args.tiles} holds a field, not a whole slide")
    if caches is None and (str(heads["encoder"]) != MODEL or train_meta["input_px"] != INPUT_PX
                           or train_meta.get("stain_matched")
                           or (train_meta.get("patches") or {}).get("dtype") != dtype):
        raise SystemExit("the heads were fitted on descriptions made differently from this script's")
    unlike = unlike_training(geometry, trained)
    if unlike:
        raise SystemExit(f"tiles are not cut like the training tiles: {unlike}")
    out = args.out / f"{slide}_patch_slide.npz"
    attention_out = args.out / f"{slide}{ATTENTION_SUFFIX}"
    for path in (out, attention_out):
        if path.exists():
            raise SystemExit(f"{path} exists; give a new --out")

    if caches is None:
        animal, found, how = (None if folder else training_animal(train_meta, slide, names)), [], None
    else:
        animal, found, how = find_training(caches, slide, names, rows,
                                           heads["dose_mg"] if "dose_mg" in heads.files else None)
    chosen = [names.index(animal)] if animal is not None else list(range(len(names)))
    cutoffs = [float(np.mean(view["cutoff"][chosen])) for view in views]
    cutoff = cutoffs[0]
    reference = args.stain_reference if caches is None else tile_reference(
        caches, found, slide, args.stain_reference, folder_reference)
    heads_sha256 = sha256(args.heads / "heads.npz")
    if folder:
        if heads_sha256 != results["files"]["heads.npz"]:
            raise SystemExit(f"{args.heads / 'heads.npz'} differs from the sha256 in model.json")
        check = {"heads_sha256": heads_sha256}
    elif caches is None:
        train_patches = np.load(args.embeddings / "patches.npy", mmap_mode="r")
        train_animals = np.array((args.embeddings / "animals.txt").read_text().split())
        stored = np.load(args.heads / "patch_scores.npy", mmap_mode="r")
        check = {names[k]: check_head(views[0], k, names[k], train_patches, train_animals, stored) for k in chosen}
    else:
        check = check_caches(caches, views, letters, names, chosen, found, args.heads)
    head = (f"heads.npz index {chosen[0]}, fitted without {animal}" if animal is not None else
            f"mean score of all {len(chosen)} heads in heads.npz, the slide being outside training; "
            "cutoff the mean of theirs")
    if how == "slide":
        head += f"; the slide is in the tiles of cache {', '.join(str(k) for k in found)}"
    elif how == "animal":
        head += (f"; the slide is in no cache, its tiles name {animal} at the dose heads.npz records, whose tiles are "
                 f"in cache {', '.join(str(k) for k in found)}")
    if staged and len(letters) > 1:
        head += f"; the same for every stage ({', '.join(letters)}), each with its own cutoffs"
    stain = None
    if reference:
        target, per_slide = read_reference(reference)
        listed = slide in per_slide
        stain = {"reference": str(reference), "target": target,
                 "source": per_slide[slide] if listed else tile_stats(args.tiles, rows),
                 "source_from": "the reference" if listed else "a sample of this slide's tiles"}
    checked = ("heads.npz matches model.json" if folder else
               f"{len(chosen)} head(s) reproduce their stored scores bit for bit")
    print(f"=== {slide}: {head}; {checked}; "
          f"{len(rows):,} tiles; {'stain matched, statistics from ' + stain['source_from'] if stain else 'raw'} ===",
          flush=True)

    encoder = timm.create_model(MODEL, pretrained=True, num_classes=0).eval().to(args.device, dtype=DTYPE)
    config = timm.data.resolve_model_data_config(encoder)
    prefix, grid, dim = encoder.num_prefix_tokens, tuple(encoder.patch_embed.grid_size), encoder.num_features
    if list(grid) != heads["grid"].tolist():
        raise SystemExit("the encoder's patch grid differs from the heads'")
    tiles = TileSet(args.tiles, rows, build_transform(config["mean"], config["std"]),
                    target=stain["target"] if stain else None, per_slide={slide: stain["source"]} if stain else None)
    loader = DataLoader(tiles,
                        batch_size=args.batch, shuffle=False, num_workers=args.workers, pin_memory=True,
                        prefetch_factor=4 if args.workers else None)

    top, left, shape, size = map_frame(rows)
    totals = [np.zeros(shape, np.float64) for _ in views]  # per stage
    count = np.zeros(shape, np.uint16)
    attention_total = np.zeros(shape, np.float64)
    expand = pixel_patch(size, grid[0])
    spread = np.ix_(expand, expand)
    kept: dict[str, torch.Tensor] = {}
    hook = encoder.blocks[-1].attn.register_forward_hook(
        lambda module, inputs, _output: kept.__setitem__("attention", summary_attention(module, inputs[0], prefix)))

    def add_batch(ready: torch.cuda.Event, patches: torch.Tensor, attention: torch.Tensor, index: torch.Tensor) -> None:
        """Score one batch per stage once its copy has arrived and add its tiles onto the maps, in manifest order."""
        ready.synchronize()
        described = patches.numpy()
        # stages scored side by side in threads; numpy releases the GIL in the arithmetic
        scored = ([slide_scores(described, views[0], chosen)] if len(views) == 1 else
                  list(stagers.map(lambda view: slide_scores(described, view, chosen), views)))
        for j, (i, tile_attention) in enumerate(zip(index.tolist(), attention.numpy(), strict=True)):
            y, x = rows[i]["y"] - top, rows[i]["x"] - left
            for total, tile_scores in zip(totals, scored, strict=True):
                total[y:y + size, x:x + size] += tile_scores[j][spread]
            attention_total[y:y + size, x:x + size] += tile_attention[spread]
            count[y:y + size, x:x + size] += 1

    start, done, pending = time.time(), 0, deque()
    # one scoring thread adds the batches onto the maps in loader order, one thread per stage scores them
    with (torch.inference_mode(), ThreadPoolExecutor(max_workers=1) as scorer,
          ThreadPoolExecutor(max_workers=len(views)) as stagers):
        for batch, index in loader:
            tokens = encoder.forward_features(batch.to(args.device, dtype=DTYPE, non_blocking=True))
            # rounded to half precision as embed_tiles.py --patches stores the training descriptions, widened to
            # float32 and copied into pinned memory without waiting for the GPU
            patches = (tokens[:, prefix:].reshape(len(batch), *grid, dim).to(PATCH_DTYPE).float()
                       .to("cpu", non_blocking=True))
            attention = kept.pop("attention").reshape(len(batch), *grid).to("cpu", non_blocking=True)
            ready = torch.cuda.Event()
            ready.record(torch.cuda.current_stream(args.device))
            if len(pending) == QUEUE:
                pending.popleft().result()
            pending.append(scorer.submit(add_batch, ready, patches, attention, index))
            done += len(batch)
            if done % (args.batch * 40) < args.batch or done == len(rows):
                print(f"  {done:>8,}/{len(rows):,}  {done / (time.time() - start):.0f} tiles/s", flush=True)
        for job in pending:
            job.result()
    hook.remove()

    seen = count > 0
    means = [mean_map(total, count) for total in totals]
    mean = means[0]
    meta = {
        "written": datetime.now(UTC).isoformat(timespec="seconds"),
        "code": code_version(Path(__file__).name),
        "writer": "ml/predict_slide_patches.py",
        "parents": {"model": heads_sha256},  # the heads file the scores come from
        "animal": animal,  # the training animal; None outside training
        "slide": slide,
        "head": head,
        "cutoff": cutoff,
        "stain": stain,  # None: raw tiles
        "check": check,
        "level": rows[0]["level"],
        "um_per_px": geometry["um_per_px"],
        "origin_level_rc": [int(top), int(left)],
        "field": geometry,
        "n_tiles": len(rows),
        "tiles_per_pixel_max": int(count.max()),
        "called_share_of_covered": round(float((mean[seen] >= cutoff).mean()), 4),
        "seconds": round(time.time() - start, 1),
        "map": "per level pixel, the mean patch score of every tile covering it; NaN where none does",
        "inputs": {"heads": str(args.heads), "heads_code": str(heads["code"]),
                   "heads_written": results.get("written") or results.get("built"),
                   "embeddings": str(args.embeddings) if args.embeddings else None, "tiles": str(args.tiles),
                   "tiles_written": manifest["written"], "device": args.device, "batch": args.batch,
                   "cudnn_tf32": torch.backends.cudnn.allow_tf32, "torch": torch.__version__,
                   "timm": timm.__version__},
    }
    arrays = {"mean": mean, "count": count.astype(np.uint8)}
    if caches is not None:
        meta["inputs"]["caches"] = [str(c["embeddings"]) if c["embeddings"] else c["study"] for c in caches]
    if staged:
        meta.update(stages=letters, stage_label=labels, stage_cutoff=cutoffs)
        if len(views) > 1:
            arrays["mean_pre"] = means[1]
            meta["map"] = ("per level pixel and stage, the mean patch score of every tile covering it (mean: stage N, "
                           "mean_pre: stage P); NaN where none does")
            meta["called_share_of_covered_pre"] = round(float(
                ((mean[seen] < cutoff) & (means[1][seen] >= cutoffs[1])).mean()), 4)  # P where N calls nothing
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **arrays, meta=json.dumps(meta))

    # attention per patch-sized block; block (i, j) covers level pixels top + factor * i onward, centred at
    # factor * i + (factor - 1) / 2, and level pixel p is centred at p * um_per_px in the slide's level-0 frame
    factor = max(1, round(size / grid[0]))
    um = geometry["um_per_px"]
    codes = attention_codes(mean_map(attention_total, count), factor)
    attention_meta = {
        "written": meta["written"], "code": meta["code"], "writer": meta["writer"], "parents": meta["parents"],
        "slide": slide,
        "what": "last-block attention of the summary token to each patch, mean over heads, times the number of "
                "patches (1 = even); per level pixel the mean over the tiles covering it; stored as the mean over "
                "factor x factor level pixels, log2 as uint8 codes 1 to 255 over log2_range, 0 where no tile covers",
        "block": len(encoder.blocks) - 1, "factor": factor, "level": meta["level"], "level_um_per_px": um,
        "origin_level_rc": meta["origin_level_rc"], "stain": stain, "n_tiles": len(rows),
        "necrosis_map": out.name,
    }
    np.savez_compressed(attention_out, code=codes, um_per_px=np.float64(um * factor),
                        offset_um=np.array([um * (top + (factor - 1) / 2), um * (left + (factor - 1) / 2)]),
                        log2_range=np.array(ATTENTION_LOG2), reference=slide, meta=json.dumps(attention_meta))
    pre = (f", pre-necrosis {meta['called_share_of_covered_pre']:.1%} where necrosis is not called"
           if "mean_pre" in arrays else "")
    print(f"=== {slide}: {meta['called_share_of_covered']:.1%} of covered pixels called{pre}, "
          f"{meta['seconds']:.0f} s, written to {out}; attention to {attention_out.name} ===")


if __name__ == "__main__":
    main()
