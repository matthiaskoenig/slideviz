"""Registration transforms: from a run's transforms.json into the sidecars, and out to a viewer."""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from slideviz.analysis.outline import SWAP_XY
from slideviz.data.schema import NonRigid, Registration

FIELD_DIR = "transforms"  # beside the sidecars; NonRigid.path points into it
DEFAULT_REFERENCE = ("he",)  # stains tried in order for a block's reference


def reference_of(stains: dict[str, str], order: Sequence[str] = DEFAULT_REFERENCE) -> str:
    """The stem of a block's reference from {stem: stain}: its one slide of the first stain in `order` it holds; ValueError when it holds none of them, several of that stain, or nothing else."""
    stain = next((s for s in order if s in stains.values()), None)
    if stain is None:
        raise ValueError(f"no {' or '.join(order)} slide not excluded, so no reference")
    found = sorted(stem for stem, s in stains.items() if s == stain)
    name = "H&E" if stain == "he" else stain.upper()
    if len(found) > 1:
        raise ValueError(f"{len(found)} {name} slides not excluded ({', '.join(found)}), "
                         "so no reference")
    if len(stains) == 1:
        raise ValueError(f"only the {name} {found[0]}, nothing to register")
    return found[0]


def block_references(blocks: dict[str, dict[str, str]],
                     order: Sequence[str] = DEFAULT_REFERENCE) -> dict[str, str]:
    """{block: reference stem} for the blocks of {block: {stem: stain}} that have one by reference_of."""
    found = {}
    for block, stains in blocks.items():
        try:
            found[block] = reference_of(stains, order)
        except ValueError:
            continue
    return found


def napari_affine(registration: Registration, pixel_size_um: float = 1.0,
                  moving_um: float | None = None) -> np.ndarray:
    """The transform as napari wants it: row/column order, in world um, for a moving layer scaled by `moving_um` (default the reference's `pixel_size_um`)."""
    matrix = SWAP_XY @ np.array(registration.matrix, float) @ SWAP_XY
    # the matrix maps moving px to reference px; the layer's scale already turned moving px into moving um
    matrix[:2, :2] *= pixel_size_um / (moving_um or pixel_size_um)
    matrix[:2, 2] *= pixel_size_um
    return matrix


def from_valis_run(run_dir: Path, method: str, code: str | None = None) -> dict[str, Registration]:
    """A run's transforms.json as Registrations by slide stem, reference excluded; `method` and `code` record what produced it."""
    data = json.loads((run_dir / "transforms.json").read_text())
    reference = Path(data["reference"]).name.split(".")[0]

    found = {}
    for name, entry in data["slides"].items():
        if name == reference:
            continue
        found[name] = Registration(
            reference=reference,
            matrix=entry["matrix"],
            slide_shape_rc=entry["slide_shape_rc"],
            method=method,
            # how exactly the affine fit the full warp
            residual_px=entry.get("residual_px"),
            outline_dice=entry.get("outline_dice"),
            registered=datetime.now(UTC).date().isoformat(),  # UTC, for provenance
            code=code,
        )
    return found


def find_sidecar(directory: Path, stem: str) -> Path | None:
    """A slide's sidecar in `directory`, named <stem>.json or <stem>.ome.json."""
    for name in (f"{stem}.json", f"{stem}.ome.json"):
        if (directory / name).exists():
            return directory / name
    return None


def read_sidecar(directory: Path, stem: str) -> dict:
    """A slide's sidecar JSON from `directory`."""
    path = find_sidecar(directory, stem)
    if path is None:
        raise FileNotFoundError(f"no sidecar for {stem} in {directory}")
    return json.loads(path.read_text())


def write_to_sidecars(registrations: dict[str, Registration], slide_dir: Path) -> None:
    """Merge registrations into the sidecars of `slide_dir`, matching on file stem."""
    for name, registration in registrations.items():
        sidecar = find_sidecar(slide_dir, name)
        if sidecar is None:
            print(f"  ! no sidecar for {name}")
            continue

        data = json.loads(sidecar.read_text())
        data["registration"] = registration.model_dump(exclude_none=True)
        print(f"  {name}: registered to {registration.reference}")
        sidecar.write_text(json.dumps(data, indent=2) + "\n")


def sha256(path: Path) -> str:
    """Hex digest of a file, read in chunks."""
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def attach_nonrigid(summary_path: Path, slide_dir: Path) -> NonRigid:
    """Point a sidecar at its non-rigid field, refusing one computed on another matrix."""
    import shutil

    summary = json.loads(summary_path.read_text())
    field = summary_path.parent / summary["field"]
    sidecar = find_sidecar(slide_dir, summary["slide"])
    if sidecar is None:
        raise FileNotFoundError(f"no sidecar for {summary['slide']} in {slide_dir}")

    data = json.loads(sidecar.read_text())
    registration = Registration(**data["registration"])
    with np.load(field) as stored:
        if not np.allclose(stored["matrix"], registration.matrix):
            raise ValueError(f"{summary['slide']}: the field was computed on a different matrix "
                             "than the sidecar carries")

    nonrigid = NonRigid(
        path=f"{FIELD_DIR}/{field.name}",
        sha256=sha256(field),
        grid_um_per_px=summary["grid_um_per_px"],
        grid_shape_rc=summary["grid_shape_rc"],
        method=summary["method"],
        median_um=summary["median_um"],
        p95_um=summary["p95_um"],
        registered=summary["registered"],
        code=summary.get("code"),
    )
    print(f"  {summary['slide']}: {nonrigid.path}, median {nonrigid.median_um} µm")
    (slide_dir / FIELD_DIR).mkdir(exist_ok=True)
    shutil.copy2(field, slide_dir / nonrigid.path)
    data["registration"]["nonrigid"] = nonrigid.model_dump(exclude_none=True)
    sidecar.write_text(json.dumps(data, indent=2) + "\n")
    return nonrigid

