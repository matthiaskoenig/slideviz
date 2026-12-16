"""Annotated tiles written as PNGs plus one manifest with each tile's animal, the input of the embedding stage in ml/."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from PIL import Image

from slideviz.analysis.annotation import cvat_polygons, label_grid, read_overview
from slideviz.analysis.tiling import TARGET_UM_PER_PX, TILE_UM, build_grid, read_tile
from slideviz.data.registration import read_sidecar
from slideviz.io.reader import find_slide, open_slide, slide_stem

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Row:
    """One written tile: where it came from, and what it is labelled."""

    tile: str  # filename, relative to the tile directory
    slide: str
    animal: str  # split key
    dose_mg: float | None
    row: int
    col: int
    y: int  # top-left pixel on `level`
    x: int
    level: int
    size_px: int
    tissue: float
    necrosis: float  # fraction of the tile inside an annotation polygon


def animal_key(sidecar: dict) -> str:
    """A slide's animal from its sidecar: <dose>mg_<animal_id>, or the animal id alone for a slide without a dose."""
    dose = sidecar.get("dose_mg_per_kg")
    return sidecar["animal_id"] if dose is None else f"{dose:g}mg_{sidecar['animal_id']}"


def export_slide(
    slide_path: Path,
    polygons: list[np.ndarray],
    overview: dict,
    out_dir: Path,
    scene: int = 0,
    rewrite: bool = False,
    tile_um: float = TILE_UM,
    target_um_per_px: float = TARGET_UM_PER_PX,
) -> list[Row]:
    """Write each tissue tile of one slide as a PNG and return its rows with the annotated fraction; PNGs on disk are reused unless `rewrite`, which a grid change needs."""
    grid = build_grid(slide_path, scene, tile_um=tile_um, target_um_per_px=target_um_per_px)
    labels = label_grid(grid, polygons, overview)

    slide = slide_stem(slide_path)
    sidecar = read_sidecar(slide_path.parent, slide)
    animal, dose = animal_key(sidecar), sidecar.get("dose_mg_per_kg")
    tile_dir = out_dir / "tiles" / animal
    tile_dir.mkdir(parents=True, exist_ok=True)

    names = [f"{animal}_r{c.row:04d}_c{c.col:04d}.png" for c in labels.tiles]
    cached = not rewrite and all((tile_dir / n).exists() for n in names)
    levels = None if cached else open_slide(slide_path, scene)[1]

    rows = []
    for coverage, tile, name in zip(labels.tiles, grid.tiles, names, strict=True):
        if levels is not None:
            Image.fromarray(read_tile(levels, tile)).save(tile_dir / name)
        rows.append(
            Row(
                tile=f"{animal}/{name}",
                slide=slide,
                animal=animal,
                dose_mg=dose,
                row=coverage.row,
                col=coverage.col,
                y=coverage.y,
                x=coverage.x,
                level=grid.level,
                size_px=coverage.size_px,
                tissue=round(coverage.tissue, 4),
                necrosis=round(coverage.necrosis, 4),
            )
        )

    log.info(
        "%s: %d tiles %s %s",
        slide,
        len(rows),
        "reused from" if cached else "written to",
        tile_dir,
    )
    return rows


def read_confirmed_empty(path: Path | None) -> list[str]:
    """Slide keys checked and found free of necrosis, the only polygon-free slides used as negatives."""
    if path is None or not path.exists():
        return []
    return list(json.loads(path.read_text())["slides"])


def export_annotated(
    annotations: Path,
    slide_dir: Path,
    overview_dir: Path,
    out_dir: Path,
    confirmed_empty: Path | None = None,
    rewrite: bool = False,
    tile_um: float = TILE_UM,
    target_um_per_px: float = TARGET_UM_PER_PX,
) -> dict:
    """Write tiles for every slide in the annotation export, plus one manifest."""
    export = json.loads(annotations.read_text())
    out_dir.mkdir(parents=True, exist_ok=True)

    empty = read_confirmed_empty(confirmed_empty)
    for key in empty:
        if key in export:
            raise ValueError(f"{key} is listed as confirmed empty but carries polygons")
        stem = key.removesuffix(".png")
        overview = read_overview(overview_dir / f"{stem}.json")
        export[key] = {
            "width": overview["width"],
            "height": overview["height"],
            "polygons": [],
        }
    if empty:
        log.info("%d slides confirmed empty, used as negatives: %s", len(empty), ", ".join(empty))

    rows: list[Row] = []
    for key, record in export.items():
        stem = key.removesuffix(".png")
        slide = stem.removesuffix("_s0")
        overview = read_overview(overview_dir / f"{stem}.json")
        if (overview["width"], overview["height"]) != (record["width"], record["height"]):
            raise ValueError(
                f"{stem}: CVAT saw {record['width']}x{record['height']}, "
                f"sidecar records {overview['width']}x{overview['height']}"
            )
        polygons = [cvat_polygons(p["points"]) for p in record["polygons"]]
        rows += export_slide(
            find_slide(slide_dir, slide), polygons, overview, out_dir, rewrite=rewrite,
            tile_um=tile_um, target_um_per_px=target_um_per_px,
        )

    necrosis = np.array([r.necrosis for r in rows])
    manifest = {
        "written": datetime.now(UTC).isoformat(timespec="seconds"),
        "annotations": str(annotations),
        "slide_dir": str(slide_dir),
        "n_tiles": len(rows),
        "tile_um": tile_um,  # a score is only comparable to another at the same tile size
        "target_um_per_px": target_um_per_px,
        "level": rows[0].level if rows else None,
        "size_px": rows[0].size_px if rows else None,
        "animals": sorted({r.animal for r in rows}),
        "label": "necrosis",
        "label_is_fraction": True,  # the training stage sets the threshold
        "confirmed_empty": empty,  # slides checked and found free of necrosis
        "necrotic_over_half": int((necrosis > 0.5).sum()),
        "clean": int((necrosis == 0).sum()),
        "boundary_0.1_to_0.9": int(((necrosis > 0.1) & (necrosis < 0.9)).sum()),
        "tiles": [asdict(r) for r in rows],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    log.info("%d tiles across %d animals", len(rows), len(manifest["animals"]))
    return manifest
