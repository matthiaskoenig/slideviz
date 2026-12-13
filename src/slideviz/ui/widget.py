"""napari dock widget listing the indexed slides."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from napari.layers import Image, Surface, Vectors
from napari.qt.threading import thread_worker
from napari.utils.colormaps import Colormap
from qtpy.QtCore import Qt, QTimer
from qtpy.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from slideviz.analysis.dab import (
    POSITION_SCALE,
    STEP_ALPHA,
    STEP_OPACITY,
    STEP_RGB,
    STEPS,
    gradient_steps,
)
from slideviz.analysis.flatten import DAB_STAINS, FLATTEN_DIR, flatten_levels
from slideviz.analysis.flatten import load as load_flattening
from slideviz.analysis.masked import to_rgba
from slideviz.analysis.outline import grade
from slideviz.analysis.prediction import (
    CALL_LOOK,
    NECROSIS_RECORD,
    add_call_layer,
    call_level,
)
from slideviz.analysis.stain import normalise_levels
from slideviz.analysis.stain_stats import read as read_stain_reference
from slideviz.analysis.tissue import mask_from_level, pick_level
from slideviz.analysis.warp import load_field, nonrigid_levels
from slideviz.data.catalog import query, slide_path
from slideviz.data.registration import find_sidecar, napari_affine
from slideviz.data.schema import LOBE_ORDER, Registration, Slide, lobe_rank
from slideviz.io.reader import open_slide
from slideviz.settings import settings

SELECT_SQL = "SELECT * FROM slides"
ORDER_SQL = "ORDER BY species, substance, dose_mg_per_kg, animal_id, stain, scene"

# One row per serial block; a block's slides share these fields, MAX picks the one a slide carries
BLOCK_SQL = """
SELECT directory, serial_block, study, species, condition, substance, dose_mg_per_kg, animal_id,
       MAX(case_id) AS case_id, MAX(lobe) AS lobe, MAX(diet) AS diet, MAX(diet_weeks) AS diet_weeks
FROM slides
"""
# lobes in LOBE_ORDER, then any other lobe by name
LOBE_RANK_SQL = ("CASE lobe " + " ".join(f"WHEN '{name}' THEN {i}" for i, name in enumerate(LOBE_ORDER))
                 + f" ELSE {len(LOBE_ORDER)} END")
BLOCK_GROUP_SQL = f"""
GROUP BY directory, serial_block
ORDER BY study, species, condition != 'control', condition, dose_mg_per_kg, diet_weeks, animal_id, {LOBE_RANK_SQL},
         lobe, serial_block
"""

# the stain that every other one is registered to, so it goes in first and untransformed
REFERENCE_STAIN = "he"

# where a layer keeps its unmasked pyramids, raw and evened, so the toggles can swap data
SOURCE_LEVELS = "slideviz_levels"
EVENED_LEVELS = "slideviz_evened_levels"

# how a stain is written in layer names, the info panel and the activity line
STAIN_NAMES = {"he": "H&E", "cyp2e1": "CYP2E1", "cyp1a2": "CYP1A2", "hmgb1": "HMGB1"}

# where a layer keeps its own placement (its registration, or none), so turning the view composes on top of it
BASE_AFFINE = "slideviz_base_affine"
TURN_STEP = 90  # degrees per press of a turn button

# separates the parts of a layer name: animal, then what it shows
NAME_SEPARATOR = " · "

# what the necrosis map's layer is called, naming the model that drew it
NECROSIS_NAME = "necrosis (transformer)"

# what a DAB slide's stored gradient map is called after its stain
READOUT_NAME = "readout"

# stains whose stored readout is shown; a nuclear stain is marked so in its layer name and info line
READOUT_STAINS = (*DAB_STAINS, "hmgb1")
NUCLEAR_STAINS = ("hmgb1",)

# stored gradient map of a DAB slide, from scripts/cyp2e1_readout.py
READOUT_SUFFIX = "_readout.npz"

# that run's per-slide numbers, beside the maps; a rerun is added under a dated name, and the newest is shown
READOUT_RECORDS = "cyp2e1_readout*.json"

# necrosis_slides.py output beside the predictions: the necrosis map per slide or animal and the run's areas
NECROSIS_SUFFIX = "_necrosis.npz"

# the runs' area records; a rerun is added under a dated name, and the newest record holding a slide is shown
NECROSIS_RECORDS = f"{Path(NECROSIS_RECORD).stem}*.json"

# the share of necrotic tissue that is DAB positive is shown from this much necrosis on, as reported
NECROTIC_SHOWN_PCT = 5.0

# the gradient steps' colours (analysis/dab.py) as a napari colormap, one colour per step
STEP_COLOURS = Colormap(
    [[0.0, 0.0, 0.0, 0.0]]
    + [[c / 255 for c in rgb] + [alpha] for rgb, alpha in zip(STEP_RGB, STEP_ALPHA, strict=True)]
    + [[0.0, 0.0, 0.0, 0.0]],
    controls=[0.0] + [(i + 0.5) / STEPS for i in range(STEPS)] + [1.0],
    interpolation="zero",
    name="dab gradient",
)

# the output of the retired gmsh meshes in the mesh directory (mesh/fields.py and mesh/build_mesh.py of slideviz up to
# 98b30a7; slidesim meshes the polygons since), per mesh: the corners, triangles and values, with its record (.json)
# and the view file (named edges) beside it
MESH_FIELDS = "_fields.npz"
MESH_VIEW = "_view.npz"

# CYP2E1 on a mesh, clear at the low end to the top step's gold; vispy colours each corner and blends the colours
# across a triangle, which equals the colour of the blended value on a straight ramp
MESH_CYP2E1 = Colormap(
    [[*(c / 255 for c in STEP_RGB[0]), 0.0], [*(c / 255 for c in STEP_RGB[-1]), 1.0]],
    name="mesh cyp2e1",
)
MESH_LINE_RGB = (90 / 255, 90 / 255, 90 / 255)  # triangle sides, as in the mesh pictures
MESH_LINE_PX = 1  # the wireframe width is in screen pixels

# the edge tags of those meshes: vessel wall, section edge, cut side, necrosis border, coloured as in the mesh pictures
MESH_EDGE_RGB = {11: (30, 90, 220), 12: (240, 140, 0), 13: (60, 160, 60), 14: (0, 0, 0)}
# napari draws a vector's width in data units (um), so the width is reset to this many screen pixels on every zoom
MESH_EDGE_PX = 2
MESH_EDGES = "slideviz_mesh_edges"  # metadata key of a mesh's named edge layer

# a flat view needs no depth test; with one, layers on the same plane can hide each other's lines
MESH_BLENDING = "translucent_no_depth"

# spt_viewer_layers.py output beside the predictions, per H&E slide, on the CYP2E1 readout's grid: per lobule position
# the SPT simulated necrosis (0 to SIMULATED_SCALE for 0 to 1) and the pattern-6 CYP2E1 (the healthy CYP2E1 of
# pattern 6, the model's input, at the position, stored as a readout position); the run's record holds each slide's simulated share per layer
SIMULATED_SUFFIX = "_simulated_necrosis.npz"
SIMULATED_RECORDS = "simulated_necrosis*.json"
SIMULATED_NAME = "necrosis (SPT simulation)"
PATTERN_NAME = "CYP2E1 pattern 6 (SPT input)"
SIMULATED_SCALE = 250
SIMULATED_RGB = (230 / 255, 159 / 255, 0.0)  # Okabe-Ito orange, the simulation's colour in the SPT report
# opacity follows the value: clear at 0, the layer's opacity at 1
SIMULATED_LOOK = {
    "colormap": {"colors": [[0.0, 0.0, 0.0, 0.0], [*SIMULATED_RGB, 1.0]], "controls": [0.0, 1.0],
                 "interpolation": "linear", "name": SIMULATED_NAME},
    "contrast_limits": (0.0, float(SIMULATED_SCALE)),
    "opacity": CALL_LOOK["opacity"],
    "blending": "translucent_no_depth",
    "interpolation2d": "nearest",
}

# ml/predict_slide_patches.py output beside the predictions, per H&E slide: where the frozen encoder's summary token
# looks, per patch-sized block, log2 as uint8 codes (0: no tile); shown from ATTENTION_SHOWN_LOG2[0] to [1]
ATTENTION_SUFFIX = "_attention.npz"
ATTENTION_NAME = "attention (transformer)"
ATTENTION_SHOWN_LOG2 = (-2.0, 2.0)  # a quarter to four times an even spread over the tile
ATTENTION_OPACITY = 0.8

# class maps beside the predictions, per H&E slide on one of its pyramid levels (classes: 0 clear, k in colour k):
# suffix -> (what the layer shows, RGB per class); the fat map of the steatosis readout, her checked necrosis label
# and the not-liver tissue of the liver check
CLASS_MAPS = {
    "_steatosis_view.npz": ("fat, blue macro, orange micro (transformer)", [(0, 114, 178), (230, 159, 0)]),
    "_necrosis_label.npz": ("necrosis label (checked)", [(213, 94, 0)]),
    "_not_liver.npz": ("not liver (probe)", [(110, 110, 110)]),
}
CLASS_OPACITY = 0.42

# scripts/zonation_layers.py output beside the predictions, per DAB slide: the CYP2E1 landscape and its lobule borders
LOBULES_SUFFIX = "_lobules.npz"
BORDERS_NAME = "lobule borders (from CYP2E1)"
BORDER_COLOURS = Colormap([[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]], interpolation="zero", name="lobule borders")

# Filter label to the column it restricts, top to bottom; each offers the values left by the picks above it.
# Has stain lists the blocks holding a slide of that stain; a block loads with all its stains
FILTERS = {"Study": "study", "Species": "species", "Condition": "condition", "Dose (mg/kg)": "dose_mg_per_kg",
           "Lobe": "lobe", "Has stain": "stain"}

ANY = "All"

PIXEL_POLL_MS = 200

log = logging.getLogger(__name__)


def slide_stem(row) -> str:
    """A slide's sidecar name up to the first dot (an index without it: the file's), the key its maps share."""
    if "stem" in row.keys() and row["stem"]:  # noqa: SIM118, a sqlite3.Row's `in` looks at its values
        return row["stem"]
    return Path(row["file"]).name.split(".")[0]


def scan_label(row) -> str:
    """The slide name after its stain, which tells a block's scans of one stain apart (run130_20260402); else empty."""
    marker = f"_{row['stain']}_"
    stem = slide_stem(row)
    return stem.split(marker, 1)[1] if marker in stem else ""


def stain_name(stain: str) -> str:
    """How a stain is written in layer names and the info panel."""
    return STAIN_NAMES.get(stain, stain.upper())


def readout_label(stain: str) -> str:
    """How a slide's readout is named after its stain, with (nuclear) for a nuclear stain."""
    return f"{stain_name(stain)} (nuclear)" if stain in NUCLEAR_STAINS else stain_name(stain)


def _column(name: str) -> str:
    """The column name, checked against the filter columns before it is written into SQL text."""
    if name not in FILTERS.values():
        raise ValueError(f"not a filter column: {name}")
    return name


def filter_text(column: str, value) -> str:
    """How a filter value is written in its box: stains by name, lobes with the word lobe, the rest as stored."""
    if column == "stain":
        return stain_name(value)
    if column == "lobe":
        return f"lobe {value}"
    return str(value)


def condition_text(row) -> str:
    """A block's condition, with the diet and its weeks for a special diet."""
    if row["diet"] and row["diet"] != "standard":
        weeks = f" {row['diet_weeks']} wk" if row["diet_weeks"] is not None else ""
        return f"{row['condition']}, {row['diet']}{weeks}"
    return row["condition"]


def block_part(row) -> str:
    """The block name after the animal, which tells one animal's cases and cutting rounds apart; empty without a case."""
    return row["serial_block"].removeprefix(f"{row['animal_id']}_") if row["case_id"] else ""


def dose_text(row) -> str:
    """A block's dose in mg/kg, unknown for a treated block without one, empty without a substance."""
    if row["substance"] is None:
        return ""
    return f"{row['dose_mg_per_kg']} mg/kg" if row["dose_mg_per_kg"] is not None else "dose unknown"


def block_title(row) -> str:
    """A block as species, condition, dose, animal, case and lobe, each where the slides carry one."""
    animal = " ".join(part for part in (row["animal_id"], block_part(row)) if part)
    lobe = filter_text("lobe", row["lobe"]) if row["lobe"] else ""
    return ", ".join(part for part in (row["species"], condition_text(row), dose_text(row), animal, lobe) if part)


def turned(angle: float):
    """The 2D affine that turns the view by `angle` degrees clockwise on screen about the world origin."""
    import numpy as np

    c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    # world axes are (row, col) with rows running down the screen
    return np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])


def animal_name(block: str, substance: str | None) -> str:
    """A block's animal as prediction files name it: the block minus its substance prefix, apap_281mg_m1 to 281mg_m1."""
    return block.removeprefix(f"{substance}_") if substance else block


def layer_name(animal: str, what: str) -> str:
    """A layer name from the animal and what the layer shows: a stain, or a readout such as necrosis."""
    return NAME_SEPARATOR.join([animal, what])


def registration_lines(registration: Registration) -> list[str]:
    """Rigid method with its score, pose, and the non-rigid shift when there is one."""
    import numpy as np

    matrix = np.array(registration.matrix, float)
    rotation = np.degrees(np.arctan2(matrix[1, 0], matrix[0, 0]))
    scale = np.sqrt(abs(np.linalg.det(matrix[:2, :2])))
    method = registration.method
    for prefix, short in (("outline", "outline"), ("valis", "VALIS")):
        if method.startswith(prefix):
            method = short
    score = ""
    if registration.error_um is not None:
        score = f", {registration.error_um:.0f} um"
    elif registration.outline_dice is not None:
        score = f", Dice {registration.outline_dice:.4f}, {grade(registration.outline_dice)}"
    lines = [f"rigid: {method}{score}", f"rotation {rotation:.1f} deg, scale {scale:.3f}"]
    nonrigid = registration.nonrigid
    if nonrigid is None:
        lines.append("non-rigid: none")
    else:
        parts = [f"{label} {value:.0f} um" for label, value in
                 (("median", nonrigid.median_um), ("p95", nonrigid.p95_um)) if value is not None]
        lines.append("non-rigid: " + (", ".join(parts) or nonrigid.method))
    return lines


def mesh_layers(fields_path: Path, animal: str) -> list:
    """One stored mesh as layers: CYP2E1 at the corners with the triangle sides, necrotic triangles, named edges."""
    import numpy as np

    record = json.loads(fields_path.with_suffix(".json").read_text())
    size = record["mesh"]["size_um"]
    mesh = f"mesh {record['mesh']['variant']} {size['small']:g}-{size['large']:g} um"
    with np.load(fields_path) as stored:
        corners = stored["corner_xy_um"][:, ::-1]  # (x, y) to napari's (row, col), um in the H&E frame
        triangles, cyp2e1, necrotic = stored["triangle_corners"], stored["cyp2e1_corners"], stored["necrotic"]
    with np.load(fields_path.with_name(fields_path.name.removesuffix(MESH_FIELDS) + MESH_VIEW)) as stored:
        points, edges, tags = stored["points_um"][:, ::-1], stored["edges"], stored["edge_tag"]
    shown = {"units": "um", "blending": MESH_BLENDING}
    return [
        Surface((corners, triangles, cyp2e1), name=layer_name(animal, NAME_SEPARATOR.join([mesh, "CYP2E1"])),
                colormap=MESH_CYP2E1, contrast_limits=(0, POSITION_SCALE), opacity=STEP_OPACITY,
                wireframe={"visible": True, "color": MESH_LINE_RGB, "width": MESH_LINE_PX}, **shown),
        Surface((corners, triangles[necrotic], np.ones(len(corners))),
                name=layer_name(animal, NAME_SEPARATOR.join([mesh, NECROSIS_NAME])),
                colormap=CALL_LOOK["colormap"], contrast_limits=CALL_LOOK["contrast_limits"],
                opacity=CALL_LOOK["opacity"], **shown),
        Vectors(np.stack([points[edges[:, 0]], points[edges[:, 1]] - points[edges[:, 0]]], axis=1),
                name=layer_name(animal, NAME_SEPARATOR.join([mesh, "edges"])), vector_style="line",
                edge_color=np.array([MESH_EDGE_RGB[int(t)] for t in tags]) / 255, opacity=1.0,
                metadata={MESH_EDGES: True}, **shown),
    ]


def lobule_borders(path: Path, animal: str, sha256: str | None) -> Image:
    """The stored lobule borders of one slide as a layer of black lines, on its H&E partner's grid."""
    import numpy as np

    with np.load(path) as stored:
        if sha256 is not None and str(stored["nonrigid_sha256"]) != sha256:
            raise ValueError("measured on another registration")
        border = stored["border"]
        um, offset = float(stored["um_per_px"]), float(stored["offset_um"])
    # border pixel (r, c) is centred at offset + (r, c) * um in the H&E frame
    return Image(border, name=layer_name(animal, BORDERS_NAME), colormap=BORDER_COLOURS, contrast_limits=(0, 1),
                 scale=(um, um), translate=(offset, offset), units="um", interpolation2d="nearest",
                 blending=MESH_BLENDING)


def attention_layer(path: Path, animal: str, reference: str) -> Image:
    """The stored attention of one H&E slide as a hidden layer on its grid, magma over ATTENTION_SHOWN_LOG2, clear where no tile was."""
    import numpy as np
    from matplotlib import colormaps

    with np.load(path) as stored:
        if str(stored["reference"]) != reference:
            raise ValueError(f"drawn on {stored['reference']}, not on {reference}")
        codes = stored["code"]
        um = float(stored["um_per_px"])
        offset = tuple(float(v) for v in stored["offset_um"])
        low, high = (float(v) for v in stored["log2_range"])
    # code c (1 to 255) is log2 attention low + (c - 1) * (high - low) / 254; each code gets its magma colour
    log2 = low + (np.arange(256) - 1) * (high - low) / 254
    shown_low, shown_high = ATTENTION_SHOWN_LOG2
    colours = colormaps["magma"](np.clip((log2 - shown_low) / (shown_high - shown_low), 0, 1))
    colours[0] = (0.0, 0.0, 0.0, 0.0)
    colormap = Colormap(colours, controls=np.linspace(0, 1, 257)[:-1].tolist() + [1.0], interpolation="zero",
                        name=ATTENTION_NAME)
    # block (i, j) is centred at offset + (i, j) * um in the H&E frame
    return Image(codes, name=layer_name(animal, ATTENTION_NAME), colormap=colormap, contrast_limits=(0, 256),
                 scale=(um, um), translate=offset, units="um", interpolation2d="nearest", opacity=ATTENTION_OPACITY,
                 blending="translucent_no_depth", visible=False)


def class_layer(path: Path, animal: str, reference: str, what: str, colours: list) -> Image:
    """A stored class map of one H&E slide as a hidden layer on its grid: class k in colour k, 0 clear."""
    import numpy as np

    with np.load(path) as stored:
        if str(stored["reference"]) != reference:
            raise ValueError(f"drawn on {stored['reference']}, not on {reference}")
        classes = stored["classes"]
        um = float(stored["um_per_px"])
        offset = tuple(float(v) for v in stored["offset_um"])
    rgba = [(0.0, 0.0, 0.0, 0.0)] + [(r / 255, g / 255, b / 255, 1.0) for r, g, b in colours]
    colormap = Colormap(rgba, controls=np.linspace(0, 1, len(rgba) + 1).tolist(), interpolation="zero", name=what)
    # class k lands in the middle of colour k's step; on a step edge vispy's float32 lookup shows colour k - 1
    limits = (-0.5, len(rgba) - 0.5)
    # a pyramid level's pixel q is centred on level-0 pixel factor * q, where napari puts it with no shift
    return Image(classes, name=layer_name(animal, what), colormap=colormap, contrast_limits=limits,
                 scale=(um, um), translate=offset, units="um", interpolation2d="nearest", opacity=CLASS_OPACITY,
                 blending="translucent_no_depth", visible=False)


def sidecar_folder(row) -> Path:
    """The folder of a slide's sidecar: beside its image, or the indexed folder itself when the image lies outside it."""
    file = Path(row["file"])
    return Path(row["directory"]) if file.parts[:1] == ("..",) else (Path(row["directory"]) / file).parent


def simulated_layers(path: Path, animal: str, reference: str) -> list[Image]:
    """The stored SPT layers of one H&E slide, hidden: per lobule position the simulated necrosis and the pattern-6 CYP2E1."""
    import numpy as np

    with np.load(path) as stored:
        if str(stored["reference"]) != reference:
            raise ValueError(f"drawn on {stored['reference']}, not on {reference}")
        shape = tuple(int(v) for v in stored["shape"])
        um = float(stored["um_per_px"])
        labels, kinds = json.loads(str(stored["labels"])), json.loads(str(stored["kinds"]))
        values = {key: stored[key] for key in labels}
    # the lobule position joins the name only when the file holds more than one
    several = len(set(labels.values())) > 1
    layers = []
    for key, value in values.items():
        if value.shape != shape:
            raise ValueError(f"{key} is {value.shape}, not {shape}")
        # a pyramid level's pixel q is centred on level-0 pixel factor * q, where napari puts it with no shift
        place = {"scale": (um, um), "units": "um", "visible": False}
        if kinds[key] == "necrosis":
            what = f"{SIMULATED_NAME}, {labels[key]}" if several else SIMULATED_NAME
            layers.append(Image(value, name=layer_name(animal, what), **place, **SIMULATED_LOOK))
        else:
            what = f"{PATTERN_NAME}, {labels[key]}" if several else PATTERN_NAME
            layers.append(Image(gradient_steps(value), name=layer_name(animal, what), **place, colormap=STEP_COLOURS,
                                opacity=STEP_OPACITY, contrast_limits=(0, STEPS), interpolation2d="nearest"))
    return layers


@thread_worker
def placed_maps(maps: list[tuple[Path, list[tuple[int, int]], float, str]]):
    """Each necrosis map on its H&E slide's pyramid level it is shown on, off the UI thread, with its layer name."""
    for path, level_shapes, level0_um, name in maps:
        yield (*call_level(path, level_shapes, level0_um), name)


class SlideList(QWidget):
    """Slide picker docked into the napari window."""

    def __init__(self, viewer, directories: list[Path] | None = None) -> None:
        """Build the slide picker for the slides indexed under `directories`, or every indexed slide when None."""
        super().__init__()
        self.viewer = viewer
        self.directories = [str(d.resolve()) for d in directories] if directories else None
        # per data folder, read on first use, then kept: stain reference, readout run, necrosis runs' areas
        self._stain: dict[str, tuple] = {}
        self._readout: dict[str, dict] = {}
        self._necrosis_areas: dict[str, dict] = {}
        self._simulated: dict[str, dict] = {}
        self._map_worker = None  # the necrosis map being placed on the H&E pyramid
        # level shapes of the block's reference slide, the grid a non-rigid layer is drawn on
        self._reference_shapes: list[tuple[int, int]] = []

        self.boxes = {}
        filters = QFormLayout()
        self.filters = filters
        for label, column in FILTERS.items():
            box = QComboBox()
            box.currentIndexChanged.connect(self._filter_changed)  # re-offer the other boxes, then re-query
            self.boxes[column] = box
            filters.addRow(label, box)

        self.list = QListWidget()
        self.list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.list.itemDoubleClicked.connect(self._replace)  # second route to Load
        self.list.currentItemChanged.connect(self._show_info)

        self.info = QLabel()
        self.info.setWordWrap(True)
        self.info.setTextFormat(Qt.TextFormat.RichText)
        self.info.setAlignment(Qt.AlignmentFlag.AlignTop)

        self.hide_background = QCheckBox("Hide background")
        self.hide_background.setChecked(True)
        self.hide_background.setToolTip(
            "Make the white scan area and the staircase transparent, leaving tissue"
        )
        self.hide_background.toggled.connect(self._apply_display)

        self.even_staining = QCheckBox("Even out staining")
        self.even_staining.setChecked(True)
        self.even_staining.setToolTip(
            "Divide out slide-wide staining gradients for display; measurements use the raw pixels"
        )
        self.even_staining.toggled.connect(self._apply_display)

        load = QPushButton("Load")
        load.clicked.connect(self._replace)
        add = QPushButton("Add")
        add.clicked.connect(self._add)
        clear = QPushButton("Clear")
        clear.clicked.connect(self._clear)

        self.status = QLabel()
        self.status.setWordWrap(True)  # long messages wrap within the dock width
        # the busy line and bar share one row whose room stays reserved when idle, so nothing above moves
        self.activity = QLabel()
        self.activity.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)  # cut at the dock width
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.setMaximumWidth(120)
        for part in (self.activity, self.progress):
            policy = part.sizePolicy()
            policy.setRetainSizeWhenHidden(True)
            part.setSizePolicy(policy)
        self._show_activity(None)
        self._buttons = (load, add, clear)
        self._worker = None  # the block being opened, one at a time

        buttons = QHBoxLayout()
        for button in (load, add, clear):
            buttons.addWidget(button)

        # the 2D camera keeps its orientation, so every layer turns about the world origin and the camera centre follows
        self._angle = 0
        self.angle = QSlider(Qt.Orientation.Horizontal)
        self.angle.setRange(-180, 180)
        self.angle.setTickPosition(QSlider.TickPosition.TicksBelow)
        self.angle.setTickInterval(TURN_STEP)
        self.angle.setToolTip("Turn the view clockwise by this angle; the pixels stay as stored")
        self.angle.valueChanged.connect(self._turn_to)
        self.angle_shown = QLabel("0\u00b0")
        self.angle_shown.setMinimumWidth(40)
        left, right = QPushButton("\u27f2 90"), QPushButton("\u27f3 90")
        left.setToolTip("Turn the view 90 degrees counterclockwise")
        right.setToolTip("Turn the view 90 degrees clockwise")
        left.clicked.connect(lambda: self._turn_by(-TURN_STEP))
        right.clicked.connect(lambda: self._turn_by(TURN_STEP))
        turn = QHBoxLayout()
        turn.addWidget(QLabel("Turn"))
        for control in (left, self.angle, right, self.angle_shown):
            turn.addWidget(control)
        self.viewer.layers.events.inserted.connect(self._place_new)
        self.viewer.camera.events.zoom.connect(self._fit_mesh_edges)

        layout = QVBoxLayout(self)  # passing self installs it as this widget's layout
        layout.addLayout(filters)
        layout.addWidget(self.list)
        layout.addWidget(self.info)
        layout.addWidget(self.hide_background)
        layout.addWidget(self.even_staining)
        layout.addLayout(turn)
        layout.addLayout(buttons)
        busy = QHBoxLayout()
        busy.addWidget(self.activity, stretch=1)
        busy.addWidget(self.progress)
        layout.addLayout(busy)
        layout.addWidget(self.status)

        self._pixels = QTimer(self)
        self._pixels.timeout.connect(self._poll_pixels)
        self._pixels.start(PIXEL_POLL_MS)

        self._fill_boxes()
        self.refresh()

    def _fill_boxes(self) -> None:
        """Offer in each box, top to bottom, the values left by the picks above it, keeping a pick still offered."""
        for column, box in self.boxes.items():
            picked = box.currentData()
            where, params = self._where(above=column)
            values = [row[0] for row in query(
                f"SELECT DISTINCT {_column(column)} FROM slides {where} ORDER BY 1", params) if row[0] is not None]
            if column == "lobe":
                values.sort(key=lobe_rank)
            box.blockSignals(True)  # silent during the refill; refresh() runs once after
            box.clear()
            box.addItem(ANY, None)
            for value in values:
                box.addItem(filter_text(column, value), value)
            box.setCurrentIndex(max(box.findData(picked), 0) if picked is not None else 0)
            box.blockSignals(False)
            # a box with nothing to offer hides; a pick changes only the boxes below it, so none above it moves
            self.filters.setRowVisible(box, bool(values))

    def _scope(self) -> tuple[list[str], list]:
        """The collection clause: the listed folders; empty when the widget lists everything."""
        if self.directories is None:
            return [], []
        return [f"directory IN ({', '.join('?' * len(self.directories))})"], list(self.directories)

    def _filter_changed(self) -> None:
        """Offer the boxes the values left by the picks above them and list the blocks."""
        self._fill_boxes()
        self.refresh()

    def _where(self, above: str | None = None) -> tuple[str, tuple]:
        """The WHERE clause from the collection and the picks, only those of the boxes above column `above` if given."""
        clauses, params = self._scope()
        for column, box in self.boxes.items():
            if column == above:
                break
            if box.currentData() is not None:
                clauses.append(f"{_column(column)} = ?")
                params.append(box.currentData())
        return ("WHERE " + " AND ".join(clauses) if clauses else "", tuple(params))

    def refresh(self) -> None:
        """Reload the list from the index, honouring the filters."""
        self.list.clear()
        where, params = self._where()
        rows = query(f"{BLOCK_SQL} {where} {BLOCK_GROUP_SQL}", params)
        for row in rows:
            item = QListWidgetItem(self._label(row))
            # the block key rides on the item, so loading needs no second lookup
            item.setData(
                Qt.ItemDataRole.UserRole, (row["directory"], row["serial_block"])
            )
            self.list.addItem(item)

    @classmethod
    def _block_slides(cls, directory: str, block: str) -> list:
        """Every slide of one block, the slide its registrations name as reference first (else the H&E), so it is layer zero."""
        rows = query(
            f"{SELECT_SQL} WHERE directory = ? AND serial_block = ? {ORDER_SQL}",
            (directory, block),
        )
        named = set(map(cls._named_reference, rows))
        return sorted(rows, key=lambda r: (slide_stem(r) not in named, r["stain"] != REFERENCE_STAIN))

    @classmethod
    def _named_reference(cls, row) -> str | None:
        """The reference a slide's registration names, or None without one or with an unreadable sidecar."""
        try:
            registration = cls._registration(row)
        except (ValueError, OSError):  # opening the slide reports the unreadable sidecar
            return None
        return registration.reference if registration is not None else None

    @staticmethod
    def _block_row(directory: str, block: str):
        """The block's list row: the fields its slides share."""
        return query(f"{BLOCK_SQL} WHERE directory = ? AND serial_block = ? {BLOCK_GROUP_SQL}", (directory, block))[0]

    @staticmethod
    def _sidecar(row) -> Slide | None:
        """A slide's full sidecar with its nested fields such as the registration, or None when absent."""
        sidecar = find_sidecar(sidecar_folder(row), slide_stem(row))
        return Slide(**json.loads(sidecar.read_text())) if sidecar else None

    @classmethod
    def _registration(cls, row) -> Registration | None:
        """The transform from a slide's sidecar."""
        slide = cls._sidecar(row)
        return slide.registration if slide is not None else None

    @staticmethod
    def _label(row) -> str:
        """One list entry per block: species, condition, dose, animal, case and lobe, each where present."""
        parts = [condition_text(row), dose_text(row), " ".join(part for part in (row["animal_id"], block_part(row)) if part),
                 filter_text("lobe", row["lobe"]) if row["lobe"] else ""]
        return f"{row['species']:<6} " + "  ".join(part for part in parts if part)

    def _show_info(self) -> None:
        """Fill the info panel with what the sidecars and predictions hold for a block."""
        selected = self._selected()
        if selected is None:
            self.info.setText("")
            return
        directory, block = selected
        slides = self._block_slides(directory, block)
        if not slides:
            self.info.setText("")
            return

        block_row = self._block_row(directory, block)
        lines = [f"<b>{block_title(block_row)}</b>", f"study: {block_row['study']}",
                 f"folder: {'/'.join(Path(directory).parts[-2:])}"]
        sidecars = [sidecar for sidecar in map(self._sidecar, slides) if sidecar is not None]
        pieces = {sidecar.pieces_lab for sidecar in sidecars if sidecar.pieces_lab}
        lines.extend(f"pieces on the section (lab label): {label}" for label in sorted(pieces))
        grades = {sidecar.grade_lab for sidecar in sidecars if sidecar.grade_lab}
        lines.extend(f"lab grade: {grade}" for grade in sorted(grades))
        named = set(map(self._named_reference, slides))
        for row in slides:
            sidecar = self._sidecar(row)
            if sidecar is None:
                continue
            details = [f"ID corrected: {sidecar.animal_id_corrected}"] if sidecar.animal_id_corrected else []
            if sidecar.registration is not None:
                details.extend(registration_lines(sidecar.registration))
            elif slide_stem(row) not in named and row["stain"] != REFERENCE_STAIN:
                details.append("not registered")
            # a stain gets a heading only when something is said about it
            if details:
                lines.append(f"<br><b>{stain_name(row['stain'])}</b>")
                lines.extend(details)

        lines.extend(self._necrosis_lines(directory, animal_name(block, slides[0]["substance"]), slides))
        lines.extend(self._simulated_lines(directory, slides))
        lines.extend(self._readout_lines(directory, slides))
        self.info.setText("<br>".join(lines))

    def _necrosis_lines(self, directory: str, animal: str, slides: list) -> list[str]:
        """Info lines with each H&E slide's necrotic share from the necrosis run's record of its data folder."""
        record = self._necrosis_record(directory)
        he = [row for row in slides if row["stain"] == REFERENCE_STAIN]
        found = [(row, record.get(slide_stem(row))) for row in he]
        if len(he) == 1 and found[0][1] is None:  # the mouse runs keyed their rows by animal
            found = [(he[0], record.get(animal))]
        lines = []
        for row, mapped in found:
            if mapped is None:
                continue
            scan = scan_label(row)
            lines.append(f"<br><b>Necrosis{' ' + scan if scan else ''}</b> (necrosis map, {mapped['written'][:10]})")
            drawn = f", drawn {mapped['area_drawn']:.1%}" if mapped.get("area_drawn") is not None else ""
            lines.append(f"{mapped['area_E']:.1%} of tissue without lumina{drawn}")
        return lines

    def _readout_record(self, data: str) -> dict:
        """The newest CYP2E1 readout run's record beside a data folder, read once and kept."""
        if data not in self._readout:
            newest: dict = {}
            directory = settings.predictions_dir(Path(data))
            paths = sorted(directory.glob(READOUT_RECORDS)) if directory is not None and directory.is_dir() else []
            for path in paths:
                try:
                    record = json.loads(path.read_text())
                except (OSError, ValueError) as exc:
                    log.warning("unreadable readout record %s: %s", path, exc)
                    continue
                if record.get("written", "") > newest.get("written", ""):
                    newest = record
            self._readout[data] = newest
        return self._readout[data]

    def _necrosis_record(self, data: str) -> dict:
        """Areas per slide and per animal from the newest necrosis run record beside a data folder, read once."""
        if data not in self._necrosis_areas:
            areas: dict = {}
            self._necrosis_areas[data] = areas
            directory = settings.predictions_dir(Path(data))
            paths = sorted(directory.glob(NECROSIS_RECORDS)) if directory is not None and directory.is_dir() else []
            records = []
            for path in paths:
                try:
                    record = json.loads(path.read_text())
                    written, rows = record["written"], record["slides"]
                    if not isinstance(written, str) or not all(isinstance(row, dict) for row in rows):
                        raise ValueError("'written' is not text or 'slides' holds no rows")
                    records.append((written, rows))
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    log.warning("unreadable necrosis record %s: %s", path, exc)
            for written, rows in sorted(records, key=lambda r: r[0], reverse=True):
                for row in rows:
                    # rows name their slide; the mouse runs' rows name their animal, None outside training
                    for key in (row.get("slide"), row.get("animal")):
                        if key:
                            areas.setdefault(key, row | {"written": written})
        return self._necrosis_areas[data]

    def _simulated_lines(self, directory: str, slides: list) -> list[str]:
        """Info lines with each H&E slide's simulated necrotic share per lobule position, from the newest run record."""
        record = self._simulated_record(directory)
        lines = []
        for row in slides:
            shares = record.get("slides", {}).get(slide_stem(row))
            if row["stain"] != REFERENCE_STAIN or not shares:
                continue
            lines.append(f"<br><b>Simulated necrosis</b> (SPT, best fit, {record['written'][:10]})")
            lines.extend(f"{record['layers'][key]['label']}: {share:.0f}%" for key, share in shares.items())
        return lines

    def _simulated_record(self, data: str) -> dict:
        """The newest simulated necrosis run record beside a data folder, read once and kept."""
        if data not in self._simulated:
            newest: dict = {}
            directory = settings.predictions_dir(Path(data))
            paths = sorted(directory.glob(SIMULATED_RECORDS)) if directory is not None and directory.is_dir() else []
            for path in paths:
                try:
                    record = json.loads(path.read_text())
                except (OSError, ValueError) as exc:
                    log.warning("unreadable simulated necrosis record %s: %s", path, exc)
                    continue
                if record.get("written", "") > newest.get("written", ""):
                    newest = record
            self._simulated[data] = newest
        return self._simulated[data]

    def _readout_lines(self, directory: str, slides: list) -> list[str]:
        """Info lines with the DAB-positive share of each measured DAB slide in the block."""
        record = self._readout_record(directory)
        measured = record.get("slides_measured", {})
        lines = []
        for row in slides:
            found = measured.get(slide_stem(row))
            if row["stain"] not in READOUT_STAINS or found is None:
                continue
            stain = readout_label(row["stain"])
            lines.append(f"<br><b>{stain} positive</b> (readout, {record.get('written', '')[:10]})")
            if found.get("positive_surviving_pct") is not None:
                lines.append(f"{found['positive_surviving_pct']:.1f}% of surviving tissue")
            if (found.get("positive_necrotic_pct") is not None
                    and found.get("necrotic_pct", 0) >= NECROTIC_SHOWN_PCT):
                lines.append(f"{found['positive_necrotic_pct']:.1f}% of necrotic tissue")
            lines.append(f"{found['positive_pct']:.1f}% of all tissue")
        return lines

    def _selected(self) -> tuple[str, str] | None:
        """Directory and block of the highlighted entry, or None when nothing is selected."""
        item = self.list.currentItem()
        if not item:
            return None
        return item.data(Qt.ItemDataRole.UserRole)

    def _open(self, row, reference_um: float | None = None) -> dict:
        """Open one slide and build its lazy layer data; touches no widget."""
        path, scene = slide_path(row), row["scene"]
        registration = self._registration(row)
        info, levels = open_slide(path, scene)  # lazy, pixels arrive when napari draws
        slide_key = slide_stem(row)
        pyramids = {SOURCE_LEVELS: levels}
        # fields are fitted on a file's only scene, on its own pixel grid, so they go in before the warp
        flat = self._flattening(path.parent, slide_key) if info.n_scenes == 1 else None
        if flat is not None:
            pyramids[EVENED_LEVELS] = flatten_levels(levels, flat, info.pixel_size_um)
        # applied always, so one slide has one appearance for everyone who opens it
        pyramids = {key: self._matched(p, slide_key, row["directory"]) for key, p in pyramids.items()}
        stain = stain_name(row["stain"])
        # a scene number only means something on the files that hold more than one
        what = f"{stain} stain s{scene}" if info.n_scenes > 1 else f"{stain} stain"
        scan = scan_label(row)
        name = layer_name(animal_name(row["serial_block"], row["substance"]), f"{what} {scan}" if scan else what)
        if reference_um is None:
            self._reference_shapes = [level.shape[:2] for level in levels]
        affine = None
        if registration is not None:
            affine = napari_affine(registration, reference_um or info.pixel_size_um, info.pixel_size_um)
        field = None
        if registration is not None and reference_um and self._reference_shapes:
            field = load_field(sidecar_folder(row), registration)

        shown_um = info.pixel_size_um
        if field is not None:
            pyramids = {key: nonrigid_levels(p, self._reference_shapes, registration, field, reference_um)
                        for key, p in pyramids.items()}
            shown_um, affine = reference_um, None
        return {"row": row, "pyramids": pyramids, "name": name, "shown_um": shown_um,
                "affine": affine, "pixel_size_um": info.pixel_size_um,
                "level_shapes": [level.shape[:2] for level in levels],
                "registered": registration is not None}

    @staticmethod
    def _flattening(directory: Path, slide_key: str):
        """A slide's flattening fields from the folder beside it, or None when absent or unreadable."""
        path = directory / FLATTEN_DIR / f"{slide_key}_flatten.npz"
        if not path.exists():
            log.debug("no flattening fields for %s", slide_key)
            return None
        try:
            return load_flattening(path)
        except (OSError, ValueError, KeyError) as exc:
            log.warning("unreadable flattening fields %s: %s", path, exc)
            return None

    def _show(self, opened: dict, visible: bool) -> bool:
        """Add an opened slide's layers, shown or hidden; False when napari rejects them."""
        row = opened["row"]
        try:
            self._add_stain(row, opened["pyramids"], opened["name"], opened["shown_um"],
                            opened["affine"], visible)
        except (RuntimeError, ValueError, KeyError) as exc:
            log.exception("could not show %s", opened["name"])
            self.status.setText(f"{opened['name']}: {type(exc).__name__}: {exc}")
            return False
        return True

    def _add_stain(self, row, pyramids: dict, name: str, pixel_size_um: float, affine, visible: bool) -> None:
        """Add one stain as an RGB layer, placed by `affine` when given, shown or hidden."""
        self.viewer.add_image(
            self._levels_for(pyramids),
            name=name,
            rgb=True,
            multiscale=True,  # levels is a pyramid, napari picks one per zoom
            scale=(pixel_size_um, pixel_size_um),
            units="um",  # makes the scale bar read in micrometres
            affine=affine,
            opacity=0.7,
            blending="additive",  # so the stains show through each other
            visible=visible,  # napari fetches no pixels for a hidden layer until it is switched on
            # keep the unmasked pyramids, so the toggles can swap the layer's data without opening the slide again
            metadata=dict(pyramids),
        )

    def _stain_reference(self, data: str) -> tuple[object, dict] | None:
        """The stain target and per-slide statistics beside a data folder, read once and kept."""
        if data not in self._stain:
            path = settings.stain_reference_file(Path(data))
            self._stain[data] = ()
            if path is not None:
                try:
                    self._stain[data] = read_stain_reference(path)
                    log.debug("stain reference: %d slides from %s", len(self._stain[data][1]), path)
                except (OSError, ValueError, KeyError) as exc:
                    log.warning("unreadable stain reference %s: %s", path, exc)
        return self._stain[data] or None

    def _matched(self, levels: list, slide_key: str, data: str) -> list:
        """The pyramid matched onto its data folder's stain target, when the slide has statistics."""
        reference = self._stain_reference(data)
        if reference is None:
            return levels
        target, per_slide = reference
        stats = per_slide.get(slide_key)
        if stats is None:
            log.debug("no stain statistics for %s", slide_key)
            return levels
        return normalise_levels(levels, stats, target)

    def _levels_for(self, pyramids: dict) -> list:
        """The pyramid as the checkboxes currently want it: evened or raw, masked or untouched."""
        levels = pyramids[SOURCE_LEVELS]
        if self.even_staining.isChecked() and EVENED_LEVELS in pyramids:
            levels = pyramids[EVENED_LEVELS]
        if not self.hide_background.isChecked():
            return levels
        import numpy as np

        # the mask comes from the uncorrected pixels: evening out pales the stained edge, which Otsu then drops
        source = pyramids[SOURCE_LEVELS]
        mask = mask_from_level(np.asarray(source[pick_level(source)]))
        # stays lazy: an alpha chunk is built only for the level being drawn
        return to_rgba(levels, mask)

    def _apply_display(self) -> None:
        """Re-pick every open layer's pyramid, so the checkboxes act on what is already shown."""
        for layer in self.viewer.layers:
            if SOURCE_LEVELS not in layer.metadata:  # a layer this widget did not load
                continue
            layer.data = self._levels_for(layer.metadata)

    @staticmethod
    def _necrosis_map(data: str, name: str) -> Path | None:
        """The necrosis map for one slide or animal, when the prediction directory beside `data` holds one."""
        directory = settings.predictions_dir(Path(data))
        path = directory / f"{name}{NECROSIS_SUFFIX}" if directory is not None else None
        return path if path is not None and path.exists() else None

    def _load_necrosis(self, animal: str, shown: list[dict]) -> None:
        """Add each H&E slide's necrosis map, when one exists, placed on that slide's pyramid off the UI thread."""
        maps = []
        for opened in shown:
            row = opened["row"]
            path = self._necrosis_map(row["directory"], slide_stem(row))
            if path is None and len(shown) == 1:  # the mouse runs named their maps by animal
                path = self._necrosis_map(row["directory"], animal)
            if path is not None:
                scan = scan_label(row)
                maps.append((path, opened["level_shapes"], opened["pixel_size_um"],
                             layer_name(animal, f"{NECROSIS_NAME} {scan}" if scan else NECROSIS_NAME)))
        if not maps:
            return
        self._set_busy(True)  # Load, Add, Clear and the list stay locked until the maps arrive
        self._show_activity(f"{animal}: placing {len(maps)} necrosis map{'s' if len(maps) > 1 else ''}")
        worker = placed_maps(maps)
        worker.yielded.connect(lambda placed: add_call_layer(self.viewer, placed[0], placed[1], name=placed[2]))
        worker.errored.connect(lambda exc: self.status.setText(f"{animal} necrosis map: {type(exc).__name__}: {exc}"))
        worker.finished.connect(self._map_done)  # emitted after an error too
        self._map_worker = worker
        worker.start()

    def _map_done(self) -> None:
        """Free the controls once the necrosis map is in."""
        self._map_worker = None
        self._set_busy(False)

    def _load_readouts(self, slides: list) -> None:
        """Add the stored gradient map of each DAB slide, on its reference's grid."""
        import numpy as np

        directory = settings.predictions_dir(Path(slides[0]["directory"]))
        if directory is None or not directory.is_dir():
            return
        references = {slide_stem(slides[0])}
        for row in slides:
            if row["stain"] not in READOUT_STAINS:
                continue
            path = directory / f"{slide_stem(row)}{READOUT_SUFFIX}"
            if not path.exists():
                continue
            try:
                with np.load(path) as stored:
                    steps = gradient_steps(stored["position"])
                    pixel_um = float(stored["um_per_px"])
                    reference = str(stored["reference"])
            except (OSError, ValueError, KeyError) as exc:
                log.exception("could not load readout %s", path)
                self.status.setText(f"{path.name}: {type(exc).__name__}: {exc}")
                continue
            # the map is drawn in the reference's frame, so it only fits that reference slide
            if reference not in references:
                log.warning("%s is on %s, not on this block's reference", path.name, reference)
                continue
            self.viewer.add_image(
                steps,
                name=layer_name(animal_name(row["serial_block"], row["substance"]),
                                f"{readout_label(row['stain'])} {READOUT_NAME}"),
                # a pyramid level's pixel q is centred on level-0 pixel factor * q, where napari puts it with no shift
                scale=(pixel_um, pixel_um),
                units="um",
                colormap=STEP_COLOURS,
                opacity=STEP_OPACITY,
                contrast_limits=(0, STEPS),
                interpolation2d="nearest",  # steps are classes, a blend between two would be a third
                visible=False,
            )

    def _load_simulated(self, slides: list) -> None:
        """Add each H&E slide's stored SPT layers, hidden, on that slide's grid."""
        directory = settings.predictions_dir(Path(slides[0]["directory"]))
        if directory is None or not directory.is_dir():
            return
        for row in slides:
            path = directory / f"{slide_stem(row)}{SIMULATED_SUFFIX}"
            if row["stain"] != REFERENCE_STAIN or not path.exists():
                continue
            try:
                layers = simulated_layers(path, animal_name(row["serial_block"], row["substance"]), slide_stem(row))
            except (OSError, ValueError, KeyError) as exc:
                log.exception("could not load simulated necrosis %s", path)
                self.status.setText(f"{path.name}: {type(exc).__name__}: {exc}")
                continue
            for layer in layers:
                self.viewer.add_layer(layer)

    def _load_classes(self, shown: list[dict]) -> None:
        """Add each class map of the H&E slides shown in their own frame, hidden, on that slide's grid."""
        for opened in shown:
            row = opened["row"]
            directory = settings.predictions_dir(Path(row["directory"]))
            if directory is None or not directory.is_dir():
                continue
            for suffix, (what, colours) in CLASS_MAPS.items():
                path = directory / f"{slide_stem(row)}{suffix}"
                if not path.exists():
                    continue
                scan = scan_label(row)
                try:
                    layer = class_layer(path, animal_name(row["serial_block"], row["substance"]), slide_stem(row),
                                        f"{what} {scan}" if scan else what, colours)
                except (OSError, ValueError, KeyError) as exc:
                    log.exception("could not load %s", path)
                    self.status.setText(f"{path.name}: {type(exc).__name__}: {exc}")
                    continue
                self.viewer.add_layer(layer)

    def _load_attention(self, slides: list) -> None:
        """Add each H&E slide's stored attention, hidden, on that slide's grid."""
        directory = settings.predictions_dir(Path(slides[0]["directory"]))
        if directory is None or not directory.is_dir():
            return
        for row in slides:
            path = directory / f"{slide_stem(row)}{ATTENTION_SUFFIX}"
            if row["stain"] != REFERENCE_STAIN or not path.exists():
                continue
            try:
                layer = attention_layer(path, animal_name(row["serial_block"], row["substance"]), slide_stem(row))
            except (OSError, ValueError, KeyError) as exc:
                log.exception("could not load attention %s", path)
                self.status.setText(f"{path.name}: {type(exc).__name__}: {exc}")
                continue
            self.viewer.add_layer(layer)

    def _load_lobules(self, slides: list) -> None:
        """Add the stored lobule borders of each DAB slide, hidden, on its H&E partner's grid."""
        directory = settings.predictions_dir(Path(slides[0]["directory"]))
        if directory is None or not directory.is_dir():
            return
        for row in slides:
            path = directory / f"{slide_stem(row)}{LOBULES_SUFFIX}"
            if row["stain"] not in DAB_STAINS or not path.exists():
                continue
            try:
                registration = self._registration(row)
                sha256 = registration.nonrigid.sha256 if registration and registration.nonrigid else None
                layer = lobule_borders(path, animal_name(row["serial_block"], row["substance"]), sha256)
            except (OSError, ValueError, KeyError) as exc:
                log.exception("could not load lobules %s", path)
                self.status.setText(f"{path.name}: {type(exc).__name__}: {exc}")
                continue
            self.viewer.add_layer(layer)
            layer.visible = False

    def _load_meshes(self, animal: str, data: str) -> None:
        """Add each mesh stored for the animal beside its data folder, in the H&E frame, edges at a fixed width."""
        directory = settings.meshes_dir(Path(data))
        if directory is None or not directory.is_dir():
            return
        for path in sorted(directory.glob(f"{animal}_*{MESH_FIELDS}")):
            try:
                layers = mesh_layers(path, animal)
            except (OSError, ValueError, KeyError) as exc:
                log.exception("could not load mesh %s", path)
                self.status.setText(f"{path.name}: {type(exc).__name__}: {exc}")
                continue
            for layer in layers:
                # under async slicing (view.py) napari slices a Surface or Vectors layer only when it is added
                # visible; one added hidden stays empty when switched on
                self.viewer.add_layer(layer)
                layer.visible = False
        self._fit_mesh_edges()

    def _fit_mesh_edges(self, event=None) -> None:
        """Set every mesh edge layer's width to MESH_EDGE_PX screen pixels; the camera zoom is screen pixels per um."""
        width = MESH_EDGE_PX / self.viewer.camera.zoom
        for layer in self.viewer.layers:
            if MESH_EDGES in layer.metadata:
                layer.edge_width = width

    @thread_worker
    def _open_block(self, slides: list):
        """Open a block's slides in order, yielding (row, opened or error) for each."""
        reference_um = None
        for row in slides:
            try:
                opened = self._open(row, reference_um)
            # unreadable file, unsupported suffix, missing sidecar field
            except (RuntimeError, ValueError, OSError, KeyError) as exc:
                log.exception("could not open %s", slide_path(row))
                yield row, exc
                continue
            if reference_um is None:  # the reference stain sorts first
                reference_um = opened["pixel_size_um"]
            yield row, opened

    def _load_block(self, directory: str, block: str) -> None:
        """Open every stain of one block off the UI thread, adding each as it is ready."""
        slides = self._block_slides(directory, block)
        if not slides or self._worker is not None or self._map_worker is not None:
            return

        animal = animal_name(block, slides[0]["substance"])
        # "he": the opened H&E slides shown on their own pixel grid, where their necrosis maps are drawn
        state = {"reference_um": None, "unaligned": [], "done": 0, "he": []}
        self._reference_shapes = []  # filled from this block's reference as it opens
        self.status.setText("")  # the status line only carries this load's problems
        self._set_busy(True)
        self._step(animal, slides[0], 0, len(slides))

        def arrived(item) -> None:
            """Add one opened slide and move the bar on."""
            row, opened = item
            state["done"] += 1
            if isinstance(opened, Exception):
                self.status.setText(f"{slide_path(row).name}: {type(opened).__name__}: {opened}")
            # only the first slide that opens is shown: the reference, which is the H&E when the block has one
            elif self._show(opened, visible=state["reference_um"] is None):
                if state["reference_um"] is None:
                    state["reference_um"] = opened["pixel_size_um"]
                elif not opened["registered"]:
                    state["unaligned"].append(row["stain"])
                if (row["stain"] == REFERENCE_STAIN and opened["affine"] is None
                        and opened["shown_um"] == opened["pixel_size_um"]):
                    state["he"].append(opened)
            if state["done"] < len(slides):
                self._step(animal, slides[state["done"]], state["done"], len(slides))

        def finished() -> None:
            """Add the prediction maps and warn about slides shown without registration."""
            self._worker = None
            self._set_busy(False)
            # CYP2E1 first, so the see-through necrosis lies on top and their overlap mixes
            self._load_readouts(slides)
            self._load_lobules(slides)
            self._load_simulated(slides)
            self._load_meshes(animal, directory)
            self._load_classes(state["he"])
            self._load_attention(slides)
            self._load_necrosis(animal, state["he"])
            log.info("opened %s", block_title(slides[0]))
            if state["unaligned"]:
                self.status.setText(f"{block}: overlaid, not registered: {', '.join(state['unaligned'])}")

        self._worker = self._open_block(slides)
        self._worker.yielded.connect(arrived)
        self._worker.errored.connect(
            lambda exc: self.status.setText(f"{block}: {type(exc).__name__}: {exc}"))
        self._worker.finished.connect(finished)  # emitted after an error too
        self._worker.start()

    def _step(self, animal: str, row, done: int, total: int) -> None:
        """Show which slide is being opened."""
        stain = stain_name(row["stain"])
        self.progress.setRange(0, total)
        self.progress.setValue(done)
        self._show_activity(f"{animal}: opening {stain} ({done + 1}/{total})")

    def _set_busy(self, busy: bool) -> None:
        """Lock the controls while a block opens."""
        for control in (*self._buttons, self.list):
            control.setEnabled(not busy)
        if not busy:
            self._show_activity(None)

    def _poll_pixels(self) -> None:
        """Show a busy bar while napari is still fetching pixels for any layer."""
        if self._worker is not None or self._map_worker is not None:
            return
        waiting = [layer for layer in self.viewer.layers if not layer.loaded]
        if not waiting:
            self._show_activity(None)
            return
        self.progress.setRange(0, 0)  # busy indicator, the tile count is unknown
        self._show_activity(f"loading pixels: {len(waiting)} of {len(self.viewer.layers)} layers")

    def _show_activity(self, text: str | None) -> None:
        """Show the activity line and bar with `text`, or hide both for None."""
        self.activity.setVisible(text is not None)
        self.progress.setVisible(text is not None)
        if text is not None:
            self.activity.setText(text)

    def _turn_by(self, step: int) -> None:
        """Turn the view by a number of degrees clockwise, through the slider so both stay in step."""
        self.angle.setValue((self.angle.value() + step + 180) % 360 - 180)

    def _turn_to(self, angle: int) -> None:
        """Turn every layer to `angle` and the camera with them, so the spot in the middle stays there."""
        import numpy as np

        step = turned(angle - self._angle)
        self._angle = angle
        self.angle_shown.setText(f"{angle}\u00b0")
        for layer in self.viewer.layers:
            if BASE_AFFINE in layer.metadata:  # layers from before this widget keep their place
                self._place(layer)
        centre = list(self.viewer.camera.center)
        centre[-2:] = (step @ np.array([*centre[-2:], 1.0]))[:2]
        self.viewer.camera.center = tuple(centre)

    def _place(self, layer) -> None:
        """Lay the view's turn over a layer's own placement."""
        layer.affine = turned(self._angle) @ layer.metadata[BASE_AFFINE]

    def _place_new(self, event) -> None:
        """Keep a new layer's own placement, then turn it with the view."""
        layer = event.value
        if layer.ndim != 2:  # the turn is 2D; anything else is left as it comes
            return
        layer.metadata[BASE_AFFINE] = layer.affine.affine_matrix.copy()
        if self._angle:
            self._place(layer)

    def _replace(self) -> None:
        """Drop the open layers and show the selected block on its own."""
        selected = self._selected()
        if selected and self._worker is None:
            self.viewer.layers.clear()
            self._load_block(*selected)

    def _add(self) -> None:
        """Show the selected block alongside the blocks already open."""
        selected = self._selected()
        if selected:
            self._load_block(*selected)

    def _clear(self) -> None:
        """Empty the viewer and the status line."""
        self.viewer.layers.clear()
        self.status.setText("")
