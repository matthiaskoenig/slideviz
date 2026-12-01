"""A slide that is one box of another slide (a liver lobe of a slide holding several), named by a small JSON file.

    <stem>.crop: {"parent": "<parent file, relative to this file>", "scene": 0,
                  "box_level0": [top, left, height, width], "label": "L1", "method": "..."}

Every pyramid level of the parent is cut to the box at that level's scale; no pixels are copied, so every step that
opens slides through slideviz.io.reader sees the lobe as a slide of its own. The suffix is not .json, so the catalog
never takes the file for a sidecar. The slide's level-0 grid is the box: its pixel (0, 0) is the parent's pixel
(top, left), and its stage origin is the parent's moved by the box's corner.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import replace
from pathlib import Path

import dask.array as da

from slideviz.io.czi import SlideInfo

SUFFIX = ".crop"


def read_crop(path: Path) -> dict:
    """The crop file's fields, with the parent as a path and the box checked."""
    real = Path(path).resolve()  # a linked crop file names its parent relative to where the file really lies
    crop = json.loads(real.read_text())
    top, left, height, width = (int(v) for v in crop["box_level0"])
    if min(top, left) < 0 or min(height, width) <= 0:
        raise ValueError(f"{path}: box {crop['box_level0']} is not a box")
    return {**crop, "parent": (real.parent / crop["parent"]).resolve(), "box_level0": (top, left, height, width)}


def write_crop(path: Path, parent: Path, box_level0: tuple[int, int, int, int], label: str, method: str,
               scene: int = 0) -> None:
    """Write a crop file for a box of `parent`, the parent named relative to the crop file."""
    relative = os.path.relpath(Path(parent).resolve(), Path(path).parent.resolve())
    Path(path).write_text(json.dumps({"parent": relative, "scene": scene, "box_level0": [int(v) for v in box_level0],
                                      "label": label, "method": method}, indent=1) + "\n")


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


def read_pyramid(path: Path, scene: int = 0) -> tuple[SlideInfo, list[da.Array]]:
    """The parent's levels, each cut to the box at its scale (rows and columns rounded outwards)."""
    from slideviz.io.reader import open_slide

    crop = read_crop(path)
    info, levels = open_slide(crop["parent"], int(crop.get("scene", 0)))
    boxed = _boxed(info, path, crop)
    top, left, height, width = crop["box_level0"]
    full_h, full_w = levels[0].shape[:2]
    cut = []
    for level in levels:
        fy, fx = level.shape[0] / full_h, level.shape[1] / full_w
        r0, c0 = math.floor(top * fy), math.floor(left * fx)
        r1 = min(level.shape[0], math.ceil((top + height) * fy))
        c1 = min(level.shape[1], math.ceil((left + width) * fx))
        cut.append(level[r0:r1, c0:c1])
    return boxed, cut
