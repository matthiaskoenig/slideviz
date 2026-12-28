"""Lazy reading of Leica SCN whole-slide images.

SCN is a BigTIFF whose XML describes a collection: an overview of the whole slide (the macro) and one or more
scanned regions, each with its own stage position and pixel size. tifffile reads every image as a series. Regions
scanned coarser than the finest (overview passes, low-magnification rescans) are left out with a warning. One region
is read as it is stored; several are placed on one white canvas at their stage positions, each canvas pixel taking
the nearest stored pixel.
"""

from __future__ import annotations

import logging
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import dask.array as da
import numpy as np
import tifffile
import zarr

from slideviz.io.czi import SlideInfo
from slideviz.io.ndpi import complete_pyramid, series_arrays, series_levels, tile_chunks

log = logging.getLogger(__name__)

# canvas value where no region was scanned
WHITE = 255


@dataclass(frozen=True)
class Region:
    """One scanned image of the collection, its stage offset and extent in nm and its level-0 size in px."""

    name: str
    offset_x_nm: int
    offset_y_nm: int
    size_x_nm: int
    size_y_nm: int
    width: int
    height: int

    @property
    def pixel_nm(self) -> float:
        """Level-0 pixel width in nm."""
        return self.size_x_nm / self.width


@dataclass(frozen=True)
class Placement:
    """One stored region level on one canvas level: region px = floor((canvas px + 0.5) * scale + start)."""

    array: zarr.Array
    height: int
    width: int
    scale_y: float
    scale_x: float
    start_y: float
    start_x: float


def regions(slide: tifffile.TiffFile) -> list[Region]:
    """The brightfield regions at the finest pixel size; the macro (the view spanning the collection) left out."""
    if not slide.is_scn:
        raise ValueError(f"{Path(slide.filename).name} is not a Leica SCN file")
    root = ET.fromstring(slide.pages[0].description)
    ns = root.tag[: root.tag.index("}") + 1] if root.tag.startswith("{") else ""
    collections = root.findall(f"{ns}collection")
    if len(collections) != 1:
        raise ValueError(f"{Path(slide.filename).name}: {len(collections)} image collections, expected 1")
    collection = collections[0]
    extent = (collection.get("sizeX"), collection.get("sizeY"))

    found = []
    for image in collection.findall(f"{ns}image"):
        view, pixels = image.find(f"{ns}view"), image.find(f"{ns}pixels")
        if view is None or pixels is None or (view.get("sizeX"), view.get("sizeY")) == extent:
            continue
        light = image.findtext(f"{ns}scanSettings/{ns}illuminationSettings/{ns}illuminationSource")
        if light not in (None, "brightfield"):
            raise ValueError(
                f"{Path(slide.filename).name}: region {image.get('name')} is {light}, only brightfield is read"
            )
        found.append(Region(
            name=image.get("name", ""),
            offset_x_nm=int(view.get("offsetX", 0)),
            offset_y_nm=int(view.get("offsetY", 0)),
            size_x_nm=int(view.get("sizeX")),
            size_y_nm=int(view.get("sizeY")),
            width=int(pixels.get("sizeX")),
            height=int(pixels.get("sizeY")),
        ))
    if not found:
        raise ValueError(f"{Path(slide.filename).name} holds no scanned region besides the macro")
    finest = min(r.pixel_nm for r in found)
    coarser = [r for r in found if r.pixel_nm > finest * 1.01]
    if coarser:
        log.warning("%s: %d regions scanned coarser than %.1f nm/px left out: %s", Path(slide.filename).name,
                    len(coarser), finest, ", ".join(f"{r.name} ({r.pixel_nm:.1f} nm/px)" for r in coarser))
    found = [r for r in found if r not in coarser]
    for r in found:
        pixel_y = r.size_y_nm / r.height
        if abs(r.pixel_nm - pixel_y) > 1e-3 * r.pixel_nm:
            log.warning("anisotropic pixels in region %s, X=%.2f nm Y=%.2f nm; using X", r.name, r.pixel_nm, pixel_y)
    return found


def canvas(found: list[Region]) -> tuple[int, int, float, float, float]:
    """Level-0 canvas (height, width, pixel nm, origin x nm, origin y nm) holding every region."""
    if len(found) == 1:
        r = found[0]
        return r.height, r.width, r.pixel_nm, r.offset_x_nm, r.offset_y_nm
    pixel = min(r.pixel_nm for r in found)
    left, top = min(r.offset_x_nm for r in found), min(r.offset_y_nm for r in found)
    right = max(r.offset_x_nm + r.size_x_nm for r in found)
    bottom = max(r.offset_y_nm + r.size_y_nm for r in found)
    return math.ceil((bottom - top) / pixel - 1e-6), math.ceil((right - left) / pixel - 1e-6), pixel, left, top


def series_by_name(slide: tifffile.TiffFile, found: list[Region]) -> list[tifffile.TiffPageSeries]:
    """The tifffile series of each region, matched by image name and checked as RGB of the stated size."""
    series = {s.name: s for s in slide.series}
    picked = []
    for r in found:
        s = series.get(r.name)
        if s is None:
            raise ValueError(f"{Path(slide.filename).name}: no image series named {r.name}")
        if s.shape != (r.height, r.width, 3):
            raise ValueError(f"{Path(slide.filename).name}: region {r.name} has shape {s.shape}, expected "
                             f"({r.height}, {r.width}, 3)")
        picked.append(s)
    return picked


def read_info(path: Path, scene: int = 0) -> SlideInfo:
    """The slide's canvas size and pixel size from the XML, without decoding any image data."""
    if scene != 0:
        raise ValueError(f"{path.name} has no scene {scene}, only [0]: its regions share one canvas")
    with tifffile.TiffFile(path) as slide:
        found = regions(slide)
        series_by_name(slide, found)
    height, width, pixel, _, _ = canvas(found)
    return SlideInfo(path=path, scene=0, n_scenes=1, x0=0, y0=0, width=width, height=height,
                     pixel_size_um=pixel / 1000)


def _compose(placements: tuple[Placement, ...], block_info: dict | None = None) -> np.ndarray:
    """The canvas block at the array location dask passes in, white where no region lies."""
    (y0, y1), (x0, x1), _ = block_info[None]["array-location"]
    out = np.full((y1 - y0, x1 - x0, 3), WHITE, np.uint8)
    for p in placements:
        rows = np.floor((np.arange(y0, y1) + 0.5) * p.scale_y + p.start_y).astype(np.int64)
        cols = np.floor((np.arange(x0, x1) + 0.5) * p.scale_x + p.start_x).astype(np.int64)
        row_in, col_in = (rows >= 0) & (rows < p.height), (cols >= 0) & (cols < p.width)
        if not row_in.any() or not col_in.any():
            continue
        rows, cols = rows[row_in], cols[col_in]
        window = np.asarray(p.array[rows.min(): rows.max() + 1, cols.min(): cols.max() + 1])
        out[np.ix_(np.flatnonzero(row_in), np.flatnonzero(col_in))] = window[np.ix_(rows - rows.min(),
                                                                                    cols - cols.min())]
    return out


def canvas_levels(found: list[Region], arrays: list[list[zarr.Array]]) -> list[da.Array]:
    """A canvas level per stored level, each region read from its level of the same pixel size; later regions on top."""
    height, width, pixel, left, top = canvas(found)
    # the region with the most stored levels sets the canvas levels
    deepest = max(range(len(found)), key=lambda i: len(arrays[i]))

    levels = []
    for stored in arrays[deepest]:
        down = 2 ** round(math.log2(arrays[deepest][0].shape[1] / stored.shape[1]))
        shape = (max(1, height // down), max(1, width // down), 3)
        size = pixel * down
        placements = []
        for r, region_arrays in zip(found, arrays, strict=True):
            # the coarsest stored level still at least as fine as this canvas level, else level 0
            fine_enough = [a for a in region_arrays if r.size_x_nm / a.shape[1] <= size * 1.01]
            array = fine_enough[-1] if fine_enough else region_arrays[0]
            pixel_y, pixel_x = r.size_y_nm / array.shape[0], r.size_x_nm / array.shape[1]
            placements.append(Placement(
                array=array, height=array.shape[0], width=array.shape[1],
                scale_y=size / pixel_y, scale_x=size / pixel_x,
                start_y=(top - r.offset_y_nm) / pixel_y, start_x=(left - r.offset_x_nm) / pixel_x,
            ))
        levels.append(da.map_blocks(_compose, placements=tuple(placements), dtype=np.uint8, chunks=tile_chunks(shape)))
    return levels


def read_pyramid(path: Path, scene: int = 0) -> tuple[SlideInfo, list[da.Array]]:
    """Return (info, zoom levels) with level 0 at the finest region's resolution."""
    info = read_info(path, scene)
    with tifffile.TiffFile(path) as slide:
        found = regions(slide)
        picked = series_by_name(slide, found)
        if len(found) == 1:
            return info, complete_pyramid(series_levels(picked[0]))
        arrays = [series_arrays(s) for s in picked]
    return info, complete_pyramid(canvas_levels(found, arrays))
