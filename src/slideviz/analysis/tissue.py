"""Tissue masks for whole-slide images."""

from __future__ import annotations

import logging
from pathlib import Path

import dask.array as da
import numpy as np
from scipy.ndimage import binary_erosion, binary_opening, distance_transform_edt
from skimage.filters import threshold_otsu
from skimage.measure import label
from skimage.morphology import closing, disk, remove_small_holes, remove_small_objects
from skimage.transform import resize

from slideviz.io.reader import open_slide

log = logging.getLogger(__name__)

# Work on a level near this edge length: big enough to resolve the tissue
# border, small enough to hold in memory and threshold in well under a second.
TARGET_EDGE_PX = 600

CLOSING_RADIUS = 3  # bridges the gaps torn sections leave along their edge
SPECKLE_PX = 2000  # dust and pen marks, at the working level
HOLE_PX = 2000  # vessel lumina and tears up to this size, filled
KEEP_FRACTION = 0.05  # a piece this much of the largest is a real fragment

# Working-resolution mask, sizes in um
LUMEN_OPEN_UM = 4  # nucleus-sized gaps in pale tissue open away, lumina survive
LUMEN_MIN_UM2 = 500  # smaller glass-like patches stay tissue
RIM_UM = 50  # the section edge carries a staining artefact


def pick_level(levels: list[da.Array], target_edge_px: int = TARGET_EDGE_PX) -> int:
    """Index of the level whose longest edge is closest to the target."""
    edges = [max(level.shape[0], level.shape[1]) for level in levels]
    return min(range(len(edges)), key=lambda i: abs(edges[i] - target_edge_px))


def mask_from_level(level: np.ndarray) -> np.ndarray:
    """Boolean tissue mask for one RGB zoom level."""
    if level.ndim != 3 or level.shape[-1] not in (3, 4) or level.dtype != np.uint8:
        raise ValueError(f"a {level.dtype} level of shape {level.shape} is not RGB brightfield; tissue masks read "
                         "8-bit RGB")
    white = (level == 255).all(axis=-1)  # synthetic, written where the grid was not scanned
    rest = ~white
    if not rest.any():
        raise ValueError("level is entirely synthetic white, nothing was scanned")

    grey = level.mean(axis=-1)
    # glass and tissue are two well-separated modes, so Otsu finds the valley
    threshold = threshold_otsu(grey[rest])
    mask = rest & (grey < threshold)

    mask = closing(mask, disk(CLOSING_RADIUS))
    mask = remove_small_holes(mask, max_size=HOLE_PX)
    mask = remove_small_objects(mask, max_size=SPECKLE_PX)
    return keep_large_components(mask)


def crop_liver(level: np.ndarray, crop: dict | None, um_per_px: float) -> np.ndarray | None:
    """A liver-only crop's liver on one RGB level, neither its fill nor synthetic white, shrunk by its grow; else None."""
    if not crop or "fill" not in crop:
        return None
    # the fill is exact on a registered level too: the warp rounds
    rgb = level[..., :3]
    kept = ~(rgb == np.asarray(crop["fill"], dtype=rgb.dtype)).all(axis=-1) & ~(rgb == 255).all(axis=-1)
    radius = round(float(crop.get("liver", {}).get("grow_um", 0.0)) / um_per_px)
    return binary_erosion(kept, structure=disk(radius)) if radius > 0 else kept


def keep_large_components(mask: np.ndarray) -> np.ndarray:
    """Drop components far smaller than the largest, keeping genuinely torn pieces."""
    labelled = label(mask)
    sizes = np.bincount(labelled.ravel())
    sizes[0] = 0  # label 0 is background
    if not sizes.any():
        return mask

    keep = np.flatnonzero(sizes >= sizes.max() * KEEP_FRACTION)
    return np.isin(labelled, keep)


def lumen_mask(glass_like: np.ndarray, um_per_px: float) -> np.ndarray:
    """Glass-like regions inside the tissue smooth and large enough to be lumina or tears."""
    radius = max(1, round(LUMEN_OPEN_UM / um_per_px))
    opened = binary_opening(glass_like, structure=disk(radius))
    return remove_small_objects(opened, max_size=int(LUMEN_MIN_UM2 / um_per_px**2))


def working_mask(
    outline: np.ndarray, glass_like: np.ndarray, um_per_px: float, rim_um: float = RIM_UM
) -> np.ndarray:
    """Tissue at a working level: the coarse outline minus lumina and an edge band."""
    outline = resize(outline, glass_like.shape, order=0).astype(bool)
    inside = distance_transform_edt(outline) * um_per_px >= rim_um
    return inside & ~lumen_mask(glass_like, um_per_px)


def tissue_mask(
    path: Path, scene: int = 0, target_edge_px: int = TARGET_EDGE_PX
) -> tuple[np.ndarray, int, float]:
    """Tissue mask for one slide as (mask, level, um_per_mask_pixel)."""
    info, levels = open_slide(path, scene)
    index = pick_level(levels, target_edge_px)

    level = np.asarray(levels[index])  # the only read; every finer level stays on disk
    mask = mask_from_level(level)

    # the level's own scale, so areas convert without knowing the pyramid
    um_per_px = info.pixel_size_um * (info.width / mask.shape[1])
    log.info("%s scene %d: level %d, tissue %.1f%%", path.name, scene, index, mask.mean() * 100)
    return mask, index, um_per_px


def pyramid_factor(fine_width: int, coarse_width: int) -> int:
    """The power of two between two pyramid levels: each level halves the one above."""
    return 2 ** round(np.log2(fine_width / coarse_width))


# a coarser level's pixel q is centred on fine pixel factor * q, as pyrDown halving places it
def on_level(mask: np.ndarray, factor: int, top: int, left: int, shape_rc: tuple[int, int]) -> np.ndarray:
    """A level's pixels from (top, left) over shape_rc on a coarser level's mask, coarse pixel q centred on factor * q."""
    rows = ((np.arange(top, top + shape_rc[0]) + factor // 2) // factor).clip(0, mask.shape[0] - 1)
    cols = ((np.arange(left, left + shape_rc[1]) + factor // 2) // factor).clip(0, mask.shape[1] - 1)
    return mask[np.ix_(rows, cols)]
