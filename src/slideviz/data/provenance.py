"""The git commit a script ran from, for run records, and the derived-layer entries of the sidecars."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import numpy as np

from slideviz.data.registration import sha256
from slideviz.data.schema import Layer, LayerKind, Slide, layer_id, layer_kind

# the script that writes each kind, where the file names none
WRITERS = {
    LayerKind.NECROSIS_MAP: "scripts/necrosis_slides.py",
    LayerKind.NECROSIS_SCORE: "scripts/necrosis_slides.py",
    LayerKind.PRENECROSIS_MAP: "scripts/lobe_readout.py",
    LayerKind.PRENECROSIS_SCORE: "scripts/necrosis_slides.py",
    LayerKind.PATCH_MAP: "ml/predict_slide_patches.py",
    LayerKind.ATTENTION: "ml/predict_slide_patches.py",
    LayerKind.DAB_READOUT: "scripts/dab_readout.py",
    LayerKind.LOBULES: "scripts/zonation_layers.py",
    LayerKind.SIMULATED_NECROSIS: "spt_viewer_layers.py",
    LayerKind.FAT_MAP: "scripts/steatosis_slides.py",
    LayerKind.NECROSIS_LABEL: "necrosis label export",
    LayerKind.NOT_LIVER: "liver check probe",
    LayerKind.LUMEN: "scripts/necrosis_lumen.py",
    LayerKind.GS_ZONE: "scripts/species_readout.py",
}

# the meta keys copied into a layer's parameters, per kind
PARAMETERS = {
    LayerKind.NECROSIS_MAP: ("cutoff", "level", "um_per_px", "origin_level_rc", "radius_px", "lumen_um"),
    LayerKind.NECROSIS_SCORE: ("cutoff", "level", "um_per_px", "origin_level_rc", "radius_px", "score_scale"),
    LayerKind.PRENECROSIS_MAP: ("cutoff", "cutoff_N", "level", "um_per_px", "origin_level_rc", "radius_px",
                                "lumen_um", "glass_od", "glass_sigma_um", "open_um", "min_um2"),
    LayerKind.PRENECROSIS_SCORE: ("cutoff", "cutoff_N", "level", "um_per_px", "origin_level_rc", "radius_px",
                                  "score_scale"),
    LayerKind.PATCH_MAP: ("head", "cutoff", "stages", "stage_label", "stage_cutoff", "level", "um_per_px",
                          "origin_level_rc"),
    LayerKind.ATTENTION: ("block", "factor", "level", "level_um_per_px", "origin_level_rc"),
    LayerKind.DAB_READOUT: ("registration", "settings"),
    LayerKind.LOBULES: ("registration", "settings"),
    LayerKind.FAT_MAP: ("key", "level", "classes"),
    LayerKind.LUMEN: ("rule", "settings"),
    LayerKind.GS_ZONE: ("classes", "position", "gs_rule"),
}


def code_version(script: Path) -> str:
    """The commit `script` ran from, marked dirty for a changed tree and untracked for a script outside git."""
    here = script.resolve().parent
    found = subprocess.run(["git", "describe", "--always", "--dirty"], capture_output=True,
                           text=True, check=False, cwd=here)
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", script.name],
                             capture_output=True, check=False, cwd=here).returncode == 0
    version = found.stdout.strip()
    return "unknown" if not version else version if tracked else f"{version}-untracked"


def file_meta(path: Path) -> dict:
    """The JSON record a map file carries under `meta`, empty when it carries none."""
    with np.load(path) as stored:
        return json.loads(str(stored["meta"])) if "meta" in stored.files else {}


def describe_layer(path: Path, root: Path, meta: dict | None = None) -> Layer:
    """A map file's layer entry from its name, checksum and meta (`meta` replaces the file's own); path from `root`."""
    kind = layer_kind(path.name)
    if kind is None:
        raise ValueError(f"{path.name}: no layer kind ends this name")
    meta = file_meta(path) if meta is None else meta
    digest = sha256(path)
    slides = [meta[key] for key in ("slide", "reference") if meta.get(key)]
    parents = [f"slide:{stem}" for stem in dict.fromkeys(slides)]
    parents += [layer_id(name, value) for name, value in (meta.get("parents") or {}).items()]
    return Layer(
        id=layer_id(kind, digest),
        kind=kind,
        path=Path(os.path.relpath(path, root)).as_posix(),  # a link in a run's view/ folder stays a path inside it
        sha256=digest,
        writer=meta.get("writer") or WRITERS[kind],
        code=meta.get("code") or "unknown",
        written=meta.get("written"),
        parameters={key: meta[key] for key in PARAMETERS.get(kind, ()) if key in meta},
        parents=parents,
    )


def attach_layers(sidecar: Path, layers: list[Layer]) -> dict:
    """Merge layers into a sidecar, one per path, newer over older, checked as a Slide before writing; returns it."""
    data = json.loads(sidecar.read_text())
    kept = {entry["path"]: entry for entry in data.get("layers") or []}
    for layer in layers:
        kept[layer.path] = layer.model_dump(exclude_none=True)
    data["layers"] = sorted(kept.values(), key=lambda entry: entry["path"])
    Slide.model_validate(data)
    sidecar.write_text(json.dumps(data, indent=2) + "\n")
    return data


def check_layers(sidecar: Path) -> list[str]:
    """Problems of a sidecar's layer entries: a listed file missing, or its checksum changed since it was listed."""
    data = json.loads(sidecar.read_text())
    problems = []
    if not isinstance(data, dict):  # run records beside the sidecars hold lists too
        return problems
    for entry in data.get("layers") or []:
        path = sidecar.parent / entry["path"]
        if not path.exists():
            problems.append(f"{entry['id']}: {entry['path']} missing")
        elif sha256(path) != entry["sha256"]:
            problems.append(f"{entry['id']}: {entry['path']} changed since it was listed")
    return problems
