"""A synthetic OME-Zarr slide store for the scene tests: header and zeros only."""

from __future__ import annotations

import json
from pathlib import Path

import zarr

LEVEL0_UM = 0.2210677572676025  # level-0 pixel size of the synthetic slide, that of the APAP slides


def make_slides(tmp_path: Path, name: str) -> Path:
    """A folder with a tiny OME-Zarr slide `name` (bioformats2raw layout) of pixel size LEVEL0_UM, header and zeros only."""
    root = tmp_path / "slides" / f"{name}.zarr"
    (root / "OME").mkdir(parents=True, exist_ok=True)
    (root / "OME" / ".zattrs").write_text(json.dumps({"series": ["0"]}))
    zarr.open_array(root / "0" / "0", mode="w", shape=(1, 3, 1, 8, 8), chunks=(1, 3, 1, 8, 8), dtype="u1",
                    zarr_format=2)
    axes = [{"name": n, "type": t} for n, t in (("t", "time"), ("c", "channel"), ("z", "space"), ("y", "space"),
                                                ("x", "space"))]
    axes[3]["unit"] = axes[4]["unit"] = "micrometer"
    (root / "0" / ".zattrs").write_text(json.dumps({"multiscales": [{"axes": axes, "datasets": [
        {"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [1, 1, 1, LEVEL0_UM, LEVEL0_UM]}]}]}]}))
    return root.parent
