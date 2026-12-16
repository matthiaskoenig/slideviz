"""A tile grid over a slide, sized in micrometres and filtered to tissue; tiles hold coordinates and are read lazily."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import dask.array as da
import numpy as np
from scipy.ndimage import convolve1d

from slideviz.analysis.tissue import mask_from_level, pick_level
from slideviz.io.reader import open_slide

log = logging.getLogger(__name__)

# Tissue at 20x, the magnification the HepatoQuant paper tiles at
TARGET_UM_PER_PX = 0.5

# 75 um is the paper's 150 px at 20x, in physical units so it survives a rescan
TILE_UM = 75.0

# a tile below this much tissue is glass or a torn edge
MIN_TISSUE = 0.5

# OpenCV pyrDown's taps per axis (sum 16), the halving bioformats2raw --downsample-type GAUSSIAN used for the
# pyramids the necrosis heads were trained on
GAUSS_TAPS = np.array([1, 4, 6, 4, 1], dtype=np.int32)

# output rows per strip of a halved region, so a 9 Gpx slide's level 0 is never held whole
HALVED_STRIP = 512


@dataclass(frozen=True)
class Tile:
    """One tile's position on its level, with the provenance to find it again."""

    slide: str
    scene: int
    level: int
    row: int  # tile-grid index
    col: int
    y: int  # top-left pixel on `level`
    x: int
    size_px: int
    tissue: float  # fraction of the tile covered by tissue


@dataclass(frozen=True)
class Grid:
    """Every tile of one slide, with what produced them."""

    slide: str
    scene: int
    level: int
    size_px: int
    size_um: float
    um_per_px: float
    tiles: list[Tile]


def pick_level_um(
    shapes: list[tuple[int, ...]], px_um: float, target: float = TARGET_UM_PER_PX
) -> int:
    """Index of the level shape whose pixel size is closest to `target`, in micrometres."""
    scales = [px_um * (shapes[0][1] / shape[1]) for shape in shapes]
    return min(range(len(scales)), key=lambda i: abs(scales[i] - target))


def halved_shape(shape_rc: tuple[int, int], times: int) -> tuple[int, int]:
    """Rows and columns of level 0 halved `times` times, each halving rounding up as pyrDown does."""
    rows, cols = shape_rc
    for _ in range(times):
        rows, cols = (rows + 1) // 2, (cols + 1) // 2
    return rows, cols


def halved_block(level0: da.Array, times: int, rows: tuple[int, int], cols: tuple[int, int]) -> np.ndarray:
    """A block of level 0 halved `times` times by OpenCV pyrDown (5-tap Gaussian, reflect-101 border, even pixels)."""
    if times == 0:
        return np.asarray(level0[rows[0]:rows[1], cols[0]:cols[1]])
    above = halved_shape(level0.shape[:2], times - 1)
    # pixel q is centred on pixel 2q above and reads 2q - 2 to 2q + 2
    r0, r1 = max(0, 2 * rows[0] - 2), min(above[0], 2 * rows[1] + 1)
    c0, c1 = max(0, 2 * cols[0] - 2), min(above[1], 2 * cols[1] + 1)
    pixels = halved_block(level0, times - 1, (r0, r1), (c0, c1)).astype(np.int32)
    pixels = convolve1d(convolve1d(pixels, GAUSS_TAPS, axis=0, mode="mirror"), GAUSS_TAPS, axis=1, mode="mirror")
    pixels = pixels[2 * rows[0] - r0:2 * rows[1] - r0:2, 2 * cols[0] - c0:2 * cols[1] - c0:2]
    return ((pixels + 128) >> 8).astype(np.uint8)


def halved_region(level0: da.Array, times: int, rows: tuple[int, int], cols: tuple[int, int]) -> np.ndarray:
    """halved_block in strips of HALVED_STRIP output rows."""
    strips = [halved_block(level0, times, (top, min(top + HALVED_STRIP, rows[1])), cols)
              for top in range(rows[0], rows[1], HALVED_STRIP)]
    return np.concatenate(strips, axis=0)


def resampled(mask: np.ndarray, shape_rc: tuple[int, int], y: int, x: int, size: int) -> np.ndarray:
    """A tile's footprint on a mask held at another scale, one value per tile pixel."""
    rows = (np.arange(y, y + size) * mask.shape[0] // shape_rc[0]).clip(0, mask.shape[0] - 1)
    cols = (np.arange(x, x + size) * mask.shape[1] // shape_rc[1]).clip(0, mask.shape[1] - 1)
    return mask[np.ix_(rows, cols)]


def coverage(
    mask: np.ndarray, shape_rc: tuple[int, int], y: int, x: int, size: int
) -> float:
    """Fraction of one tile's footprint covered by a mask held at a coarser scale."""
    return float(resampled(mask, shape_rc, y, x, size).mean())


def build_grid(
    path: Path,
    scene: int = 0,
    tile_um: float = TILE_UM,
    target_um_per_px: float = TARGET_UM_PER_PX,
    min_tissue: float = MIN_TISSUE,
) -> Grid:
    """Tile one slide, keeping the tiles that hold enough tissue."""
    info, levels = open_slide(path, scene)
    level = pick_level_um([level.shape for level in levels], info.pixel_size_um, target_um_per_px)

    height, width = levels[level].shape[:2]
    um_per_px = info.pixel_size_um * (levels[0].shape[1] / width)
    size_px = round(tile_um / um_per_px)
    if size_px < 1:
        raise ValueError(f"{tile_um} um is under one pixel at {um_per_px:.4f} um/px")

    mask = mask_from_level(np.asarray(levels[pick_level(levels)]))

    tiles = []
    for row, y in enumerate(range(0, height - size_px + 1, size_px)):
        for col, x in enumerate(range(0, width - size_px + 1, size_px)):
            tissue = coverage(mask, (height, width), y, x, size_px)
            if tissue >= min_tissue:
                tiles.append(
                    Tile(path.name, scene, level, row, col, y, x, size_px, tissue)
                )

    log.info(
        "%s scene %d: level %d, %d px tiles of %.1f um, %d kept",
        path.name,
        scene,
        level,
        size_px,
        tile_um,
        len(tiles),
    )
    return Grid(path.name, scene, level, size_px, tile_um, um_per_px, tiles)


def read_tile(levels: list[da.Array], tile: Tile) -> np.ndarray:
    """One tile's pixels, read from its level."""
    level = levels[tile.level]
    return np.asarray(
        level[tile.y : tile.y + tile.size_px, tile.x : tile.x + tile.size_px]
    )
