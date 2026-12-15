"""A slide that is one box of another slide (a liver lobe of a slide holding several), named by a small JSON file.

    <stem>.crop: {"parent": "<parent file, relative to this file>", "scene": 0,
                  "box_level0": [top, left, height, width], "label": "L1", "method": "...",
                  "liver": {"mask": "<relative path to <stem>_liver.npz>", "sha256": "...", ...},
                  "mask": {"level": 5, "shape": [rows, cols], "bits": "<base64 of zlib(packbits(mask))>"},
                  "fill": [r, g, b]}

Every pyramid level of the parent is cut to the box at that level's scale; no pixels are copied, so every step that
opens slides through slideviz.io.reader sees the lobe as a slide of its own. The suffix is not .json, so the catalog
never takes the file for a sidecar. The slide's level-0 grid is the box: its pixel (0, 0) is the parent's pixel
(top, left), and its stage origin is the parent's moved by the box's corner.

`liver`, `mask` and `fill` are optional. `liver` names the liver mask file the crop's mask came from and its sha256;
the reader never opens it. `mask` lies on the cut level `level`, pixel for pixel; every other level looks up the mask
pixel under each of its pixel centres. Every pixel outside the mask shows `fill` (the slide's glass colour, three
integers in 0 to 255; a fourth channel gets 255), except pixels at 255 on every colour channel (the reader's white
outside the scan grid), which stay white. A mask needs 8-bit colour levels. A crop without `mask` shows the whole box.
"""

from __future__ import annotations

import base64
import binascii
import json
import math
import os
import zlib
from dataclasses import replace
from pathlib import Path

import dask.array as da
import numpy as np

from slideviz.io.czi import SlideInfo

SUFFIX = ".crop"
OWN_KEYS = ("parent", "scene", "box_level0", "label", "method", "mask", "fill")
WHITE = 255


def read_crop(path: Path) -> dict:
    """The crop file's fields, with the parent as a path and the box checked."""
    real = Path(path).resolve()  # a linked crop file names its parent relative to where the file really lies
    crop = json.loads(real.read_text())
    top, left, height, width = (int(v) for v in crop["box_level0"])
    if min(top, left) < 0 or min(height, width) <= 0:
        raise ValueError(f"{path}: box {crop['box_level0']} is not a box")
    return {**crop, "parent": (real.parent / crop["parent"]).resolve(), "box_level0": (top, left, height, width)}


def write_crop(path: Path, parent: Path, box_level0: tuple[int, int, int, int], label: str, method: str,
               scene: int = 0, mask: np.ndarray | None = None, mask_level: int | None = None,
               fill: tuple[int, int, int] | None = None, extra: dict | None = None) -> None:
    """Write a crop file for a box of `parent`, the parent named relative to the crop file, optional keys and mask."""
    relative = os.path.relpath(Path(parent).resolve(), Path(path).parent.resolve())
    crop = {"parent": relative, "scene": scene, "box_level0": [int(v) for v in box_level0],
            "label": label, "method": method}
    if extra:
        clash = sorted(set(extra) & set(OWN_KEYS))
        if clash:
            raise ValueError(f"{path}: extra keys {clash} are the crop's own keys")
        crop.update(extra)
    if mask is not None or mask_level is not None or fill is not None:
        if mask is None or mask_level is None or fill is None:
            raise ValueError(f"{path}: a mask needs mask, mask_level and fill together")
        mask = np.asarray(mask, dtype=bool)
        if mask.ndim != 2:
            raise ValueError(f"{path}: mask has {mask.ndim} dimensions, not 2")
        fill = check_fill(path, fill)
        bits = base64.b64encode(zlib.compress(np.packbits(mask.ravel()).tobytes())).decode("ascii")
        crop["mask"] = {"level": int(mask_level), "shape": [int(v) for v in mask.shape], "bits": bits}
        crop["fill"] = fill
    Path(path).write_text(json.dumps(crop, indent=1) + "\n")


def check_fill(path: Path, fill) -> list[int]:
    """The fill as three integers in 0 to 255; ValueError naming the crop otherwise."""
    values = list(fill) if isinstance(fill, (list, tuple, np.ndarray)) else None
    if values is None or len(values) != 3 or not all(
            isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_)) and 0 <= v <= WHITE
            for v in values):
        raise ValueError(f"{path}: fill {fill!r} is not one colour [r, g, b] of three integers in 0 to {WHITE}")
    return [int(v) for v in values]


def read_mask(crop: dict, path: Path | None = None) -> tuple[int, np.ndarray] | None:
    """The crop's mask level and boolean mask, None when the crop has no mask; ValueError naming the crop."""
    if "mask" not in crop:
        return None
    rows, cols = (int(v) for v in crop["mask"]["shape"])
    try:
        raw = zlib.decompress(base64.b64decode(crop["mask"]["bits"], validate=True))
    except (binascii.Error, zlib.error, ValueError, TypeError) as error:
        raise ValueError(f"{path}: mask bits unreadable ({type(error).__name__}: {error})") from error
    packed = np.frombuffer(raw, dtype=np.uint8)
    if packed.size != -(-rows * cols // 8):
        raise ValueError(f"{path}: mask bits hold {packed.size} bytes, shape {rows} x {cols} needs "
                         f"{-(-rows * cols // 8)}")
    return int(crop["mask"]["level"]), np.unpackbits(packed, count=rows * cols).reshape(rows, cols).astype(bool)


def mask_index(n: int, start: int, f: float, start_mask: int, f_mask: float) -> np.ndarray:
    """For each of a cut level's `n` rows (or columns), the mask row under its centre."""
    return np.floor((start + np.arange(n) + 0.5) / f * f_mask).astype(np.int64) - start_mask


def _mask_block(values: np.ndarray, mask: np.ndarray, rows: np.ndarray, cols: np.ndarray, fill: np.ndarray,
                block_info: dict | None = None) -> np.ndarray:
    """One dask block of a cut level with every pixel outside the mask set to `fill`, pure white kept."""
    (r0, r1), (c0, c1) = block_info[None]["array-location"][:2]
    r, c = rows[r0:r1], cols[c0:c1]
    ok_r = (r >= 0) & (r < mask.shape[0])
    ok_c = (c >= 0) & (c < mask.shape[1])
    inside = np.zeros((r1 - r0, c1 - c0), dtype=bool)
    inside[np.ix_(ok_r, ok_c)] = mask[np.ix_(r[ok_r], c[ok_c])]
    if inside.all():
        return values
    at = np.flatnonzero(~inside)
    flat = values.reshape(-1, values.shape[-1])
    at = at[~(flat[at, :3] == WHITE).all(axis=-1)]
    if not at.size:
        return values
    shown = values.copy()
    shown.reshape(-1, values.shape[-1])[at] = fill
    return shown


def _masked(cut: da.Array, mask: np.ndarray, rows: np.ndarray, cols: np.ndarray, fill: np.ndarray) -> da.Array:
    """The cut level with every pixel outside the mask set to `fill`, except pixels white on every colour channel."""
    if len(cut.chunks[2]) > 1:
        cut = cut.rechunk({2: -1})
    return cut.map_blocks(_mask_block, mask=mask, rows=rows, cols=cols, fill=fill, dtype=cut.dtype)


def _fill_pixel(fill: list[int], channels: int, dtype: np.dtype) -> np.ndarray:
    """The fill colour with one value per channel, 255 beyond the third."""
    return np.array([*fill, *[WHITE] * (channels - len(fill))][:channels], dtype=dtype)


def _parent_info(crop: dict) -> SlideInfo:
    """The parent slide's header."""
    from slideviz.io.reader import slide_info

    return slide_info(crop["parent"], int(crop.get("scene", 0)))


def _boxed(info: SlideInfo, path: Path, crop: dict) -> SlideInfo:
    """The parent's header turned into the box's: its size, its origin, this file as path."""
    top, left, height, width = crop["box_level0"]
    if top + height > info.height or left + width > info.width:
        raise ValueError(f"{path}: box {crop['box_level0']} leaves the parent ({info.height} x {info.width})")
    return replace(info, path=Path(path), x0=info.x0 + left, y0=info.y0 + top, width=width, height=height)


def read_info(path: Path, scene: int = 0) -> SlideInfo:
    """The box's geometry and the parent's pixel size, from the parent's header."""
    crop = read_crop(path)
    return _boxed(_parent_info(crop), path, crop)


def _masked_levels(path: Path, crop: dict, cut: list[da.Array], frames: list[tuple[float, float, int, int]],
                   level: int, mask: np.ndarray) -> list[da.Array]:
    """The cut levels masked and filled; `frames` holds each level's scale and first row and column."""
    if not 0 <= level < len(cut):
        raise ValueError(f"{path}: mask on level {level}, the slide has levels 0 to {len(cut) - 1}")
    if tuple(cut[level].shape[:2]) != mask.shape:
        raise ValueError(f"{path}: mask shape {mask.shape} differs from cut level {level} shape "
                         f"{tuple(cut[level].shape[:2])}")
    if "fill" not in crop:
        raise ValueError(f"{path}: mask without fill")
    fill = check_fill(path, crop["fill"])
    fy_mask, fx_mask, r0_mask, c0_mask = frames[level]
    out = []
    for part, (fy, fx, r0, c0) in zip(cut, frames, strict=True):
        if part.ndim != 3 or part.shape[2] < 3:
            raise ValueError(f"{path}: a mask needs colour levels (rows, columns, 3 or more), not {part.shape}")
        if part.dtype != np.uint8:
            raise ValueError(f"{path}: a mask needs 8-bit levels, a level holds {part.dtype}")
        rows = mask_index(part.shape[0], r0, fy, r0_mask, fy_mask)
        cols = mask_index(part.shape[1], c0, fx, c0_mask, fx_mask)
        out.append(_masked(part, mask, rows, cols, _fill_pixel(fill, part.shape[2], part.dtype)))
    return out


def _cut(shape: tuple[int, ...], full: tuple[int, ...], box: tuple[int, int, int, int]) -> tuple:
    """A level's scale (rows, columns) against level 0 and the box's first and end row and column on it."""
    top, left, height, width = box
    fy, fx = shape[0] / full[0], shape[1] / full[1]
    r0, c0 = math.floor(top * fy), math.floor(left * fx)
    r1 = min(shape[0], math.ceil((top + height) * fy))
    c1 = min(shape[1], math.ceil((left + width) * fx))
    return fy, fx, r0, c0, r1, c1


def cut_frame(path: Path, level: int) -> tuple[np.ndarray, tuple[int, int], tuple[int, int]]:
    """The x/y matrix from cut level `level`'s pixel corners to the box's level-0 pixels; the parent's two shapes."""
    from slideviz.io.reader import open_slide

    crop = read_crop(path)
    _, levels = open_slide(crop["parent"], int(crop.get("scene", 0)))
    full, shape = tuple(levels[0].shape[:2]), tuple(levels[level].shape[:2])
    _, _, r0, c0, _, _ = _cut(shape, full, crop["box_level0"])
    top, left = crop["box_level0"][:2]
    sy, sx = full[0] / shape[0], full[1] / shape[1]
    matrix = np.array([[sx, 0.0, c0 * sx - left], [0.0, sy, r0 * sy - top], [0.0, 0.0, 1.0]])
    return matrix, (int(full[0]), int(full[1])), (int(shape[0]), int(shape[1]))


def read_pyramid(path: Path, scene: int = 0) -> tuple[SlideInfo, list[da.Array]]:
    """The parent's levels, each cut to the box at its scale (rows and columns rounded outwards), masked if asked."""
    from slideviz.io.reader import open_slide

    crop = read_crop(path)
    info, levels = open_slide(crop["parent"], int(crop.get("scene", 0)))
    boxed = _boxed(info, path, crop)
    full = levels[0].shape[:2]
    cut, frames = [], []
    for level in levels:
        fy, fx, r0, c0, r1, c1 = _cut(level.shape, full, crop["box_level0"])
        cut.append(level[r0:r1, c0:c1])
        frames.append((fy, fx, r0, c0))
    found = read_mask(crop, path)
    if found is None:
        return boxed, cut
    return boxed, _masked_levels(path, crop, cut, frames, *found)
