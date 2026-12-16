"""Shared steps of the rat readouts: tiled pixel rules onto a coarse grid, the warp onto the H&E grid, distance bands.

Grid: the slide's pyramid level nearest GRID_UM (3.64 um/px on rat), each grid pixel the sum of its fine pixels; the
fine level is the one nearest FINE_UM (0.45 um/px). A coarse pixel q is centred on fine pixel factor * q, as in
slideviz.analysis.tissue.on_level.
"""

from __future__ import annotations

from itertools import pairwise
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates

from slideviz.analysis.prediction import calls_on_level
from slideviz.analysis.tiling import pick_level_um
from slideviz.analysis.tissue import on_level, pyramid_factor
from slideviz.analysis.warp import Field

FINE_UM = 0.45
GRID_UM = 3.6
TILE_GRID_PX = 256  # grid pixels per tile side
MARGIN_PX = 128  # fine pixels read around each tile, more than four of the rules' widest Gaussian
CELL_UM = 50.0  # cell size of the stored cell maps and the loss rule
# signed distance to the necrosis map's edge in um, negative inside; band edges
BANDS_UM = (-np.inf, -200, -100, -50, -25, 0, 25, 50, 100, 200, 400, np.inf)
FAR_UM = 400.0  # tissue at least this far outside any call is the slide's own reference level
POINTS = 4_000_000  # grid pixels warped at a time


def levels_of(shapes: list[tuple[int, int]], um0: float) -> tuple[int, int, int, float, float]:
    """Fine level, grid level, the factor between them and both um/px."""
    fine = pick_level_um(shapes, um0, FINE_UM)
    grid = pick_level_um(shapes, um0, GRID_UM)
    factor = pyramid_factor(shapes[fine][1], shapes[grid][1])
    return fine, grid, factor, um0 * shapes[0][1] / shapes[fine][1], um0 * shapes[0][1] / shapes[grid][1]


def tiles(outline_grid: np.ndarray) -> list[tuple[int, int]]:
    """Grid-pixel origins of the tiles that hold tissue of the outline."""
    out = []
    for r in range(0, outline_grid.shape[0], TILE_GRID_PX):
        for c in range(0, outline_grid.shape[1], TILE_GRID_PX):
            if outline_grid[r:r + TILE_GRID_PX, c:c + TILE_GRID_PX].any():
                out.append((r, c))
    return out


def read_padded(level, r0: int, c0: int, size: int) -> np.ndarray:
    """A fine-level RGB crop from (r0, c0) of size + 2 * MARGIN_PX, white beyond the level."""
    out = np.full((size + 2 * MARGIN_PX, size + 2 * MARGIN_PX, 3), 255, np.uint8)
    top, left = r0 - MARGIN_PX, c0 - MARGIN_PX
    a, b = max(top, 0), max(left, 0)
    e, f = min(top + out.shape[0], level.shape[0]), min(left + out.shape[1], level.shape[1])
    if e > a and f > b:
        out[a - top:e - top, b - left:f - left] = np.asarray(level[a:e, b:f])[..., :3]
    return out


def to_grid(mask: np.ndarray, factor: int) -> np.ndarray:
    """Fine-pixel counts of a fine mask per grid pixel; the mask starts on the first fine pixel of grid pixel 0."""
    h, w = mask.shape[0] // factor, mask.shape[1] // factor
    return mask[:h * factor, :w * factor].reshape(h, factor, w, factor).sum(axis=(1, 3), dtype=np.float32)


def to_reference(images: dict[str, np.ndarray], moving0: tuple[int, int], matrix: list, field: Field,
                 ref_shapes: list[tuple[int, int]], index: int, ref_um0: float,
                 where: np.ndarray) -> dict[str, np.ndarray]:
    """Moving-frame grid images (one shape) on reference level `index` at the pixels in `where`, NaN elsewhere."""
    # pixels map as warp.nonrigid_levels maps them: reference level 0, plus the field, through the inverse matrix
    shape = ref_shapes[index]
    first = next(iter(images.values()))
    rf = (ref_shapes[0][0] / shape[0], ref_shapes[0][1] / shape[1])
    mf = (moving0[0] / first.shape[0], moving0[1] / first.shape[1])
    inverse = np.linalg.inv(np.array(matrix, float))
    step = ref_um0 / field.grid_um_per_px
    out = {name: np.full(shape, np.nan, np.float32) for name in images}
    rows, cols = np.nonzero(where)
    for i in range(0, len(rows), POINTS):
        y, x = rows[i:i + POINTS] * rf[0], cols[i:i + POINTS] * rf[1]
        grid = [y * step, x * step]
        x = x + map_coordinates(field.dx_um, grid, order=1, mode="nearest") / ref_um0
        y = y + map_coordinates(field.dy_um, grid, order=1, mode="nearest") / ref_um0
        qx = (inverse[0, 0] * x + inverse[0, 1] * y + inverse[0, 2]) / mf[1]
        qy = (inverse[1, 0] * x + inverse[1, 1] * y + inverse[1, 2]) / mf[0]
        for name, image in images.items():
            out[name][rows[i:i + POINTS], cols[i:i + POINTS]] = map_coordinates(
                image, [qy, qx], order=1, mode="constant", cval=np.nan)
    return out


def necrosis_on_grid(calls: Path, he_shapes: list[tuple[int, int]], grid: int) -> tuple[np.ndarray, np.ndarray]:
    """Necrotic and measured masks of a necrosis map on H&E level `grid`."""
    necrotic, measured, _ = calls_on_level(calls, he_shapes, grid)
    return necrotic, measured


def liver_on_grid(path: Path | None, he_shapes: list[tuple[int, int]], grid: int) -> np.ndarray | None:
    """The rat probe's liver mask (rat_liver_check_2026-11-30) on H&E level `grid`, None without a mask."""
    if path is None or not path.exists():
        return None
    with np.load(path) as stored:
        liver = stored["liver"].astype(bool)
    if he_shapes.index(liver.shape) < grid:
        raise ValueError(f"{path.name}: liver mask finer than the grid")
    return on_level(liver, pyramid_factor(he_shapes[grid][1], liver.shape[1]), 0, 0, he_shapes[grid])


def signed_distance(necrotic: np.ndarray, um: float) -> np.ndarray:
    """Distance to the necrosis map's edge in um, negative inside the calls."""
    if not necrotic.any():
        return np.full(necrotic.shape, np.inf, np.float32)
    outside = distance_transform_edt(~necrotic) * um
    inside = distance_transform_edt(necrotic) * um
    return np.where(necrotic, -inside, outside).astype(np.float32)


def band_sums(distance: np.ndarray, region: np.ndarray, layers: dict[str, np.ndarray]) -> list[dict]:
    """Per distance band: the region's grid pixels and the sum of each layer over them."""
    rows = []
    for lo, hi in pairwise(BANDS_UM):
        where = region & (distance >= lo) & (distance < hi)
        rows.append({"band_lo_um": lo, "band_hi_um": hi, "grid_px": int(where.sum()),
                     **{name: float(np.nansum(layer[where])) for name, layer in layers.items()}})
    return rows


def cells(layer: np.ndarray, um: float) -> np.ndarray:
    """Sums of a grid layer over square cells of about CELL_UM, NaN treated as 0."""
    k = max(1, round(CELL_UM / um))
    h, w = (layer.shape[0] // k) * k, (layer.shape[1] // k) * k
    return np.nan_to_num(layer[:h, :w]).reshape(h // k, k, w // k, k).sum(axis=(1, 3))
