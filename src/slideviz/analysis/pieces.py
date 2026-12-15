"""Tissue pieces of a slide by one shared rule, and the liver mask file every dataset uses.

Pieces: stained tissue on the level nearest `Rule.target_um` (with `grey_open_um` above 0 also tissue darker than
the glass, closed and opened by that radius; with `black_um` above 0 also every connected bit of black pixels coming
within `black_um` of that tissue), closed and with holes filled; parts closer than `group_um` form one piece, or parts
touching along a neck narrower than twice `split_um` are split; parts under `min_piece_um2` are crumbs. With
`attach_um` above 0, each connected bit of crumbs of `min_piece_um2` or more becomes a piece of its own, and each
smaller bit within `attach_um` of a piece (edge to edge, at its pixel closest to a piece) takes the id of that nearest
piece; bits farther away are free and lie in no piece. `STAIN_RULE` is the rule of every slide, reference or stain,
called by registration/liver_call.py or converted for it, where pale, grey and overstained tissue is not saturated.
Stained tissue is more saturated than `saturation` and, with `glass_margin` above 0, than the glass's most common
saturation plus `glass_margin`.
A crop's level lies in its parent's frame: µm per px from the parent's level, its pixels placed through the cut.

    <stem>_liver.npz (np.savez_compressed):
        liver   uint8, np.packbits of the liver mask on the mask level
        shape   int64 (2,), rows and columns of the mask level
        pieces  uint16 (rows, cols), piece ids (0 none; crumbs carry their piece's id)
        meta    JSON: slide, level, um_per_px, level0_shape, rule, pieces (per id: id, area_mm2, crumbs_mm2, call,
                how, optional by_eye and unsure), free_crumbs_mm2, writer, code, written, parents, optional source

The same format with the suffix `_region.npz` holds a region of a slide instead of its liver.
"""

from __future__ import annotations

import json
import math
import zipfile
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from slideviz.data.registration import sha256

SUFFIX = "_liver.npz"
REGION_SUFFIX = "_region.npz"
ROUND_PX = 2  # a level's rows and columns lie within this many px of level 0 shrunk by its factor
SYNTHETIC_GREY = 250  # grey from this up is synthetic white outside the scan grid (the registration's tissue rule)
BLACK = 0.25  # tissue is brighter than this in its brightest channel
GLASS_MARGIN = 0.02  # stained tissue is at least this much more saturated than the glass
GLASS_MAX_SATURATION = 0.2  # glass is less saturated than this
GLASS_BIN = 0.005  # bin width of the glass saturation histogram
FILE_KEYS = ("liver", "shape", "pieces", "meta")
META_KEYS = ("slide", "level", "um_per_px", "level0_shape", "rule", "pieces", "free_crumbs_mm2", "writer", "code",
             "written", "parents")
PIECE_KEYS = ("id", "area_mm2", "crumbs_mm2", "call", "how")


@dataclass(frozen=True)
class Rule:
    """Settings of the piece rule, in µm."""

    target_um: float = 8.0  # mask level: the level closest to this
    saturation: float = 0.08  # stained tissue is at least this saturated
    glass_margin: float = GLASS_MARGIN  # above 0: and at least this much more saturated than the glass
    close_um: float = 25.0  # closing radius before holes are filled
    group_um: float = 0.0  # parts closer than this are one piece
    split_um: float = 40.0  # parts touching along a neck narrower than twice this are split
    min_piece_um2: float = 100_000.0  # smaller parts are crumbs
    attach_um: float = 100.0  # a crumb bit this close to a piece (edge to edge) belongs to it
    grey_open_um: float = 0.0  # above 0: also tissue darker than the glass, closed and opened by this radius
    black_um: float = 0.0  # above 0: also each connected bit of black pixels coming this close to the tissue


# the opening drops lines thinner than about 32 um (guess); black bits within one closing radius join
STAIN_RULE = Rule(grey_open_um=16.0, black_um=25.0)


@dataclass
class Pieces:
    """The pieces of one slide on its mask level."""

    labels: np.ndarray
    tissue: np.ndarray
    level: int
    um_per_px: float
    level0_shape: tuple[int, int]
    info: dict
    rgb: np.ndarray | None = None
    body: np.ndarray | None = None  # piece ids without the attached crumbs
    to_level0: np.ndarray | None = None  # x/y matrix from mask pixel corners to level-0 pixels


@dataclass
class LiverMask:
    """A liver (or region) mask with the piece ids it was called on and its meta."""

    liver: np.ndarray
    pieces: np.ndarray
    meta: dict


def glass_saturation(rgb: np.ndarray, sat: np.ndarray | None = None) -> float:
    """Most common glass saturation on a coarse RGB level (scanned, at or above the Otsu grey); 0 without glass."""
    from skimage.filters import threshold_otsu

    if sat is None:
        f = rgb.astype(np.float32) / 255
        mx = f.max(-1)
        sat = (mx - f.min(-1)) / np.maximum(mx, 1e-6)
    grey = rgb[..., :3].astype(np.float32).mean(-1)
    scanned = grey < SYNTHETIC_GREY
    if scanned.sum() < 2 or np.ptp(grey[scanned]) == 0:
        return 0.0
    glass = sat[scanned & (grey >= threshold_otsu(grey[scanned])) & (sat < GLASS_MAX_SATURATION)]
    if not glass.size:
        return 0.0
    bins = round(GLASS_MAX_SATURATION / GLASS_BIN)
    hist, edges = np.histogram(glass, bins=bins, range=(0, GLASS_MAX_SATURATION))
    return float(edges[np.argmax(hist)] + GLASS_BIN / 2)


def tissue_of(rgb: np.ndarray, saturation: float = 0.08, glass_margin: float = GLASS_MARGIN) -> np.ndarray:
    """Stained tissue on a coarse RGB level: saturated, above the glass by `glass_margin`, neither white nor black."""
    f = rgb.astype(np.float32) / 255
    mx, mn = f.max(-1), f.min(-1)
    sat = (mx - mn) / np.maximum(mx, 1e-6)
    if glass_margin > 0:
        saturation = max(saturation, glass_saturation(rgb, sat) + glass_margin)
    return (sat > saturation) & (mx > BLACK) & (mn < 0.92)


def grey_tissue(rgb: np.ndarray, um: float, open_um: float) -> np.ndarray:
    """Tissue darker than the glass: grey under the Otsu threshold of the scanned pixels, not black, closed, opened."""
    from scipy import ndimage
    from skimage.filters import threshold_otsu
    from skimage.morphology import disk

    f = rgb[..., :3].astype(np.float32)
    grey = f.mean(-1)
    scanned = grey < SYNTHETIC_GREY
    if not scanned.any():
        return np.zeros(grey.shape, bool)
    dark = scanned & (grey < threshold_otsu(grey[scanned])) & (f.max(-1) > BLACK * 255)
    shape = disk(max(1, round(open_um / um)))
    return ndimage.binary_opening(ndimage.binary_closing(dark, shape), shape)


def black_joined(rgb: np.ndarray, tissue: np.ndarray, um: float, reach_um: float) -> np.ndarray:
    """Black pixels (brightest channel at most BLACK) of each connected black bit coming within `reach_um` of tissue."""
    from scipy import ndimage
    from skimage.morphology import disk

    black = rgb[..., :3].max(-1) <= BLACK * 255
    if not black.any() or not tissue.any():
        return np.zeros(black.shape, bool)
    near = ndimage.binary_dilation(tissue, disk(max(1, round(reach_um / um))))
    bits, _ = ndimage.label(black)
    hit = np.unique(bits[near & black])
    return np.isin(bits, hit[hit > 0])


def _grouped(solid: np.ndarray, um: float, group_um: float) -> np.ndarray:
    """Part labels of a solid mask, parts closer than `group_um` under one label."""
    from scipy import ndimage
    from skimage.morphology import dilation, disk

    grouped, _ = ndimage.label(dilation(solid, disk(max(1, round(group_um / 2 / um)))))
    return np.where(solid, grouped, 0)


def _split(solid: np.ndarray, um: float, split_um: float) -> np.ndarray:
    """Part labels of a solid mask, parts touching along a neck narrower than 2 x `split_um` apart."""
    from scipy import ndimage
    from skimage.morphology import disk

    part, _ = ndimage.label(solid)
    core, n = ndimage.label(ndimage.binary_erosion(solid, disk(max(1, round(split_um / um)))))
    part_of_core = np.zeros(n + 1, np.int64)
    part_of_core[core[core > 0]] = part[core > 0]
    _, (iy, ix) = ndimage.distance_transform_edt(core == 0, return_indices=True)
    near = core[iy, ix]
    own = solid & (near > 0) & (part_of_core[near] == part)
    return np.where(own, near, 0) + np.where(solid & ~own, n + part, 0)


def _attach(pieces: np.ndarray, parts: np.ndarray, um: float, attach_um: float) -> tuple[np.ndarray, np.ndarray]:
    """Piece ids with each connected crumb bit within `attach_um` of a piece given the nearest one's id; free crumbs."""
    from scipy import ndimage

    crumbs = (parts > 0) & (pieces == 0)
    if not crumbs.any() or attach_um <= 0 or not (pieces > 0).any():
        return pieces, crumbs
    bits, n = ndimage.label(crumbs)
    dist, (iy, ix) = ndimage.distance_transform_edt(pieces == 0, return_indices=True)
    flat = np.flatnonzero(crumbs)
    bit = bits.ravel()[flat]
    order = np.lexsort((dist.ravel()[flat], bit))
    first = order[np.r_[True, np.diff(bit[order]) != 0]]
    closest = flat[first]
    near = (dist.ravel()[closest] - 1) * um <= attach_um
    target = np.zeros(n + 1, pieces.dtype)
    target[bit[first][near]] = pieces[iy.ravel()[closest[near]], ix.ravel()[closest[near]]]
    taken = target[bits]
    return np.where(crumbs, taken, pieces), crumbs & (taken == 0)


def _crumb_pieces(pieces: np.ndarray, parts: np.ndarray, um: float, min_um2: float) -> tuple[np.ndarray, list[float]]:
    """Piece ids with each connected crumb bit of `min_um2` or more given the next id; those bits' areas in um2."""
    from scipy import ndimage

    crumbs = (parts > 0) & (pieces == 0)
    if not crumbs.any():
        return pieces, []
    bits, n = ndimage.label(crumbs)
    areas = np.bincount(bits.ravel()) * um**2
    big = [b for b in range(1, n + 1) if areas[b] >= min_um2]
    if not big:
        return pieces, []
    first = int(pieces.max()) + 1
    ids = np.zeros(n + 1, pieces.dtype)
    ids[big] = np.arange(first, first + len(big))
    return np.where(ids[bits] > 0, ids[bits], pieces), [float(areas[b]) for b in big]


def piece_parts(tissue: np.ndarray, um: float, rule: Rule = Rule()) -> tuple[np.ndarray, np.ndarray, dict]:
    """Piece ids 1..n with their crumbs, the same ids without the crumbs, and the areas (see piece_labels)."""
    from scipy import ndimage
    from skimage.morphology import closing, disk

    if rule.group_um > 0 and rule.split_um > 0:
        raise ValueError(f"rule {rule}: group_um and split_um exclude each other")
    solid = ndimage.binary_fill_holes(closing(tissue, disk(max(1, round(rule.close_um / um)))))
    if rule.group_um > 0:
        labels = _grouped(solid, um, rule.group_um)
    elif rule.split_um > 0:
        labels = _split(solid, um, rule.split_um)
    else:
        labels = ndimage.label(solid)[0]
    areas = np.bincount(labels.ravel()) * um**2
    keep = [k for k in range(1, len(areas)) if areas[k] >= rule.min_piece_um2]
    lookup = np.zeros(len(areas), np.uint16)
    lookup[keep] = np.arange(1, len(keep) + 1)
    dropped = float(areas[1:].sum() - areas[keep].sum())
    pieces = lookup[labels]
    bit_areas = []
    if rule.attach_um > 0:
        pieces, bit_areas = _crumb_pieces(pieces, labels, um, rule.min_piece_um2)
        dropped -= sum(bit_areas)
    attached, free = _attach(pieces, labels, um, rule.attach_um)
    mm2 = um**2 / 1e6
    n = len(keep) + len(bit_areas) + 1
    crumbs = np.bincount(attached.ravel(), minlength=n) - np.bincount(pieces.ravel(), minlength=n)
    entries = [{"id": k, "area_mm2": float(areas[old] / 1e6), "crumbs_mm2": float(crumbs[k] * mm2)}
               for k, old in enumerate(keep, start=1)]
    entries += [{"id": k, "area_mm2": a / 1e6, "crumbs_mm2": float(crumbs[k] * mm2), "crumb_bit": True}
                for k, a in enumerate(bit_areas, start=len(keep) + 1)]
    info = {"pieces": entries, "free_crumbs_mm2": float(free.sum() * mm2), "dropped_mm2": dropped / 1e6}
    return attached, pieces, info


def piece_labels(tissue: np.ndarray, um: float, rule: Rule = Rule()) -> tuple[np.ndarray, dict]:
    """Piece ids 1..n (crumbs carry their piece's id); areas of each piece and its crumbs, free crumbs, all crumbs."""
    attached, _, info = piece_parts(tissue, um, rule)
    return attached, info


def level_frame(path: Path, level: int, shapes: list[tuple[int, ...]]) -> tuple[np.ndarray, tuple[int, int]]:
    """A level's x/y matrix from pixel corners to level-0 pixels and its frame's widths (a crop's from its parent)."""
    from slideviz.io import crop

    if Path(path).suffix == crop.SUFFIX:
        matrix, full, shape = crop.cut_frame(Path(path), level)
        return matrix, (full[1], shape[1])
    (h0, w0), (hl, wl) = shapes[0][:2], shapes[level][:2]
    return np.diag([w0 / wl, h0 / hl, 1.0]), (int(w0), int(wl))


def slide_pieces(path: Path, rule: Rule = Rule(), scene: int = 0, keep_rgb: bool = False) -> Pieces:
    """The pieces of a slide on its level nearest `rule.target_um`, read through the slide reader."""
    from slideviz.analysis.tiling import pick_level_um
    from slideviz.io.reader import open_slide

    info, levels = open_slide(Path(path), scene)
    shapes = [lv.shape for lv in levels]
    level = pick_level_um(shapes, info.pixel_size_um, rule.target_um)
    to_level0, (w0, wl) = level_frame(Path(path), level, shapes)
    um = info.pixel_size_um * w0 / wl
    rgb = np.asarray(levels[level][..., :3].compute(scheduler="synchronous"))
    tissue = tissue_of(rgb, rule.saturation, rule.glass_margin)
    if rule.grey_open_um > 0:
        tissue |= grey_tissue(rgb, um, rule.grey_open_um)
    if rule.black_um > 0:
        tissue |= black_joined(rgb, tissue, um, rule.black_um)
    labels, body, found = piece_parts(tissue, um, rule)
    return Pieces(labels=labels, tissue=tissue, level=level, um_per_px=um,
                  level0_shape=(int(shapes[0][0]), int(shapes[0][1])), info=found, rgb=rgb if keep_rgb else None,
                  body=body, to_level0=to_level0)


def grow(liver: np.ndarray, block: np.ndarray, um: float, grow_um: float) -> np.ndarray:
    """The liver grown up to `grow_um` (Euclidean) along edge-connected paths through pixels outside `block` only."""
    from scipy import ndimage

    if not liver.any() or grow_um <= 0:
        return liver.copy()
    disc = ndimage.distance_transform_edt(~liver) * um <= grow_um
    steps = int(np.ceil(np.sqrt(2) * grow_um / um))  # edge steps to the disc's diagonal rim
    reached = ndimage.binary_dilation(liver, ndimage.generate_binary_structure(2, 1), iterations=steps,
                                      mask=~block | liver)
    return liver | (reached & disc & ~block)


def liver_path(folder: Path, stem: str, suffix: str = SUFFIX) -> Path:
    """The mask file of a slide stem in a folder."""
    return Path(folder) / f"{stem}{suffix}"


def find_liver(folders: list[Path], stem: str, suffix: str = SUFFIX) -> Path | None:
    """The one folder's mask file of a slide stem, None when no folder holds it."""
    found = [liver_path(folder, stem, suffix) for folder in folders if liver_path(folder, stem, suffix).exists()]
    if len(found) > 1:
        raise ValueError(f"{stem}: mask in more than one folder: {', '.join(str(p) for p in found)}")
    return found[0] if found else None


def _check(path: Path, mask: LiverMask) -> None:
    """ValueError naming the file when the mask, the piece ids and the meta do not fit together."""
    if mask.pieces.ndim != 2 or mask.liver.shape != mask.pieces.shape:
        raise ValueError(f"{path}: liver {mask.liver.shape} and pieces {mask.pieces.shape} are not one 2-D shape")
    missing = [key for key in META_KEYS if key not in mask.meta] if isinstance(mask.meta, dict) else list(META_KEYS)
    if missing:
        raise ValueError(f"{path}: meta lacks {missing}")
    entries = mask.meta["pieces"]
    for entry in entries:
        lacking = [key for key in PIECE_KEYS if key not in entry]
        if lacking:
            raise ValueError(f"{path}: piece entry {entry.get('id')} lacks {lacking}")
    ids = [int(entry["id"]) for entry in entries]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: piece ids listed twice in meta")
    unlisted = sorted(set(np.unique(mask.pieces).tolist()) - {0} - set(ids))
    if unlisted:
        raise ValueError(f"{path}: piece ids {unlisted} have no entry in meta")
    level0, level, um = mask.meta["level0_shape"], mask.meta["level"], mask.meta["um_per_px"]
    if len(level0) != 2 or min(level0) < 1:
        raise ValueError(f"{path}: level0_shape {level0} is not (rows, cols)")
    if not isinstance(level, int) or isinstance(level, bool) or level < 0:
        raise ValueError(f"{path}: level {level!r} is not a level number")
    if not isinstance(um, (int, float)) or isinstance(um, bool) or not 0 < um < math.inf:
        raise ValueError(f"{path}: um_per_px {um!r} is not a pixel size")
    rows, cols = mask.pieces.shape
    if rows < 1 or cols < 1:
        raise ValueError(f"{path}: mask shape {mask.pieces.shape} is empty")
    f_rows, f_cols = level0[0] / rows, level0[1] / cols
    if abs(f_rows - f_cols) > max(f_rows, f_cols) * (ROUND_PX / rows + ROUND_PX / cols):
        raise ValueError(f"{path}: shape {mask.pieces.shape} is not level0_shape {level0} shrunk by one factor")
    if (mask.liver & (mask.pieces == 0)).any():
        raise ValueError(f"{path}: {int((mask.liver & (mask.pieces == 0)).sum())} liver px outside the pieces")


def write_liver(path: Path, mask: LiverMask) -> str:
    """Write a mask file after checking it, through a temporary file renamed at the end; returns its sha256."""
    path = Path(path)
    liver = np.asarray(mask.liver, dtype=bool)
    pieces = np.asarray(mask.pieces)
    if pieces.dtype != np.uint16:
        if pieces.size and (pieces.min() < 0 or pieces.max() > np.iinfo(np.uint16).max):
            raise ValueError(f"{path}: piece ids outside uint16")
        pieces = pieces.astype(np.uint16)
    _check(path, LiverMask(liver, pieces, mask.meta))
    try:
        meta = json.dumps(mask.meta)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{path}: meta is not JSON ({error})") from error
    partial = path.with_name(path.name + ".partial")
    try:
        with partial.open("wb") as handle:
            np.savez_compressed(handle, liver=np.packbits(liver.ravel()), shape=np.array(liver.shape, np.int64),
                                pieces=pieces, meta=meta)
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)
    return sha256(path)


def read_liver(path: Path, slide: str | None = None) -> LiverMask:
    """A mask file unpacked and checked; `slide` must equal the slide the file names."""
    try:
        with np.load(path) as stored:
            raw = {key: stored[key] for key in FILE_KEYS if key in stored.files}
        meta = json.loads(str(raw["meta"])) if "meta" in raw else None
    except FileNotFoundError:
        raise
    except (EOFError, OSError, ValueError, zipfile.BadZipFile, zlib.error) as error:
        raise ValueError(f"{path}: not a readable mask file ({type(error).__name__}: {error})") from error
    lacking = [key for key in FILE_KEYS if key not in raw]
    if lacking:
        raise ValueError(f"{path}: file lacks {lacking}")
    shape = tuple(int(v) for v in raw["shape"])
    packed, pieces = raw["liver"], raw["pieces"]
    if len(shape) != 2 or tuple(pieces.shape) != shape:
        raise ValueError(f"{path}: shape {shape} differs from pieces {tuple(pieces.shape)}")
    if packed.size != -(-shape[0] * shape[1] // 8):
        raise ValueError(f"{path}: liver holds {packed.size} bytes, shape {shape} needs {-(-shape[0] * shape[1] // 8)}")
    liver = np.unpackbits(packed, count=shape[0] * shape[1]).reshape(shape).astype(bool)
    mask = LiverMask(liver, pieces, meta)
    _check(Path(path), mask)
    if slide is not None and meta["slide"] != slide:
        raise ValueError(f"{path}: names slide {meta['slide']}, not {slide}")
    return mask
