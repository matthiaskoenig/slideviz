"""What a slide sidecar contains, as one declaration."""

from __future__ import annotations

from datetime import date, datetime
from enum import StrEnum
from typing import Annotated, Any

import numpy as np
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PlainSerializer,
    field_validator,
    model_validator,
)

# unknown fields are a validation error; enum fields hold the plain string value
STRICT = ConfigDict(extra="forbid", use_enum_values=True)

# a name the pipeline reads back; empty strings are rejected
Name = Annotated[str, Field(min_length=1)]

# parsed on input, serialized as ISO text
Date = Annotated[date, PlainSerializer(lambda d: d.isoformat(), return_type=str)]
Timestamp = Annotated[datetime, PlainSerializer(lambda d: d.isoformat(), return_type=str)]


class Species(StrEnum):
    """Common name, matching the filename prefix."""

    MOUSE = "mouse"
    RAT = "rat"
    PIG = "pig"
    HUMAN = "human"


class Stain(StrEnum):
    """The stain on the section."""

    HE = "he"
    CYP2E1 = "cyp2e1"  # mouse pericentral zonation marker
    CYP1A2 = "cyp1a2"  # the rat analogue of CYP2E1
    HMGB1 = "hmgb1"  # nuclear-integrity loss, reads out necrosis
    GS = "gs"  # glutamine synthetase, the ring of cells around central veins
    CYP2D6 = "cyp2d6"
    CYP3A4 = "cyp3a4"


# the chromogen of each IHC stain, and the stains that mark nuclei; H&E has no chromogen
CHROMOGEN = {Stain.CYP2E1: "dab", Stain.CYP1A2: "dab", Stain.HMGB1: "dab", Stain.GS: "dab", Stain.CYP2D6: "dab",
             Stain.CYP3A4: "dab"}
NUCLEAR = (Stain.HMGB1,)
# cytoplasmic DAB stains, the stains the flattening fields and the zonation readouts take
DAB_STAINS = tuple(s.value for s, c in CHROMOGEN.items() if c == "dab" and s not in NUCLEAR)


def stain_label(stain: str) -> str:
    """How a stain is written for people: H&E, else its name in capitals."""
    return "H&E" if stain == Stain.HE.value else stain.upper()


class Condition(StrEnum):
    """What the study did to the animal or the liver, one word set across studies."""

    CONTROL = "control"  # untreated, a dose of 0, standard feed or normal liver (the lab's sheets say normal)
    APAP = "APAP"
    STEATOSIS = "steatosis"
    MACHINE_PERFUSION = "machine perfusion"


# conditions that require a substance
SUBSTANCES = {Condition.APAP}


class Modality(StrEnum):
    """How the slide was imaged."""

    BRIGHTFIELD = "brightfield"
    FLUORESCENCE = "fluorescence"


class Scene(BaseModel):
    """One independently scanned region. Fields left out fall back to the slide's."""

    model_config = ConfigDict(extra="allow")  # per-scene overrides of any slide field

    scene: int | None = None  # None means take the position in the list


class NonRigid(BaseModel):
    """A displacement field applied after the matrix, stored as its own file."""

    model_config = STRICT

    path: Name  # relative to the sidecar's directory
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")  # detects a swapped or damaged field file
    # grid on the reference slide from its origin; dx, dy in um, sampled at reference
    # point p, give where the matrix-transformed moving slide is read: p + (dx, dy)
    grid_um_per_px: float = Field(gt=0.0)
    grid_shape_rc: list[int] = Field(min_length=2, max_length=2)
    method: Name  # software, settings and input image, an evaluation criterion
    median_um: float | None = Field(default=None, ge=0.0)
    p95_um: float | None = Field(default=None, ge=0.0)
    registered: Date | None = None
    code: Name | None = None  # git commit of the code that computed the field


class Registration(BaseModel):
    """How this slide maps onto another one. The reference slide carries none."""

    model_config = STRICT

    reference: Name  # serial_block partner this was aligned to, the parent artifact
    matrix: list[list[float]]  # 3x3, x/y at full resolution, onto the reference's grid
    slide_shape_rc: list[int] = Field(min_length=2, max_length=2)  # the resolution the matrix is in
    method: Name  # software and settings, an evaluation criterion
    error_um: float | None = Field(default=None, ge=0.0)  # residual, in physical units
    residual_px: float | None = Field(default=None, ge=0.0)  # how exactly the affine fit the warp
    # tissue-outline overlap after the transform, 0 to 1, for methods reporting no um
    outline_dice: float | None = Field(default=None, ge=0.0, le=1.0)
    registered: Date | None = None
    code: Name | None = None  # git commit of the code that computed the matrix
    nonrigid: NonRigid | None = None  # absent means the matrix is the whole transform

    @field_validator("matrix")
    @classmethod
    def _affine(cls, matrix: list[list[float]]) -> list[list[float]]:
        """3x3, bottom row [0,0,1], and invertible."""
        if len(matrix) != 3 or any(len(row) != 3 for row in matrix):
            raise ValueError(f"must be 3x3, got {len(matrix)}x{[len(r) for r in matrix]}")
        if matrix[2] != [0.0, 0.0, 1.0]:
            raise ValueError(f"bottom row must be [0, 0, 1], got {matrix[2]}")
        if abs(float(np.linalg.det(np.array(matrix, float)))) < 1e-12:
            raise ValueError("singular, so it maps the slide onto a line")
        return matrix

    @field_validator("slide_shape_rc")
    @classmethod
    def _positive(cls, shape: list[int]) -> list[int]:
        """The shape, checked for positive pixel dimensions."""
        if any(v <= 0 for v in shape):
            raise ValueError(f"pixel dimensions must be positive, got {shape}")
        return shape


# liver lobes in the order of the Jena lab's sample sheet (A left lateral, B median, C right, D caudate)
LOBE_ORDER = ("LLL", "ML", "RL", "CL")


def lobe_rank(lobe: str) -> tuple[int, str]:
    """Sort key of a lobe name: LOBE_ORDER first, any other name after them alphabetically."""
    return (LOBE_ORDER.index(lobe), "") if lobe in LOBE_ORDER else (len(LOBE_ORDER), lobe)


class LayerKind(StrEnum):
    """What a map computed from a slide shows, one kind per file name ending."""

    NECROSIS_MAP = "necrosis_map"  # scripts/necrosis_slides.py call maps, the necrosis map is call_E
    NECROSIS_SCORE = "necrosis_score"  # scripts/necrosis_slides.py edge-snapped score
    PRENECROSIS_MAP = "prenecrosis_map"  # scripts/necrosis_slides.py pre-necrosis call call_P, where call_E is 0
    PRENECROSIS_SCORE = "prenecrosis_score"  # scripts/necrosis_slides.py edge-snapped pre-necrosis score
    PATCH_MAP = "patch_map"  # ml/predict_slide_patches.py mean patch score per stage, the call maps' input
    ATTENTION = "attention"  # ml/predict_slide_patches.py encoder attention, same pass as the patch map
    DAB_READOUT = "dab_readout"  # scripts/dab_readout.py gradient of a DAB slide (CYP2E1, CYP1A2, HMGB1, GS, ...)
    LOBULES = "lobules"  # scripts/zonation_layers.py landscape and lobule borders of a DAB slide
    SIMULATED_NECROSIS = "simulated_necrosis"  # SPT simulation layers on the CYP2E1 readout's grid
    FAT_MAP = "fat_map"  # steatosis readout classes, macro and micro fat
    NECROSIS_LABEL = "necrosis_label"  # the checked necrosis label
    NOT_LIVER = "not_liver"  # tissue the liver check marks as not liver
    LUMEN = "lumen"  # scripts/necrosis_lumen.py lumen mask, named by the animal
    GS_ZONE = "gs_zone"  # scripts/species_readout.py GS central zones and lobule borders on the H&E grid


# file name ending per kind: a layer of slide <stem> is <stem><ending> (a lumen mask: <animal><ending>)
LAYER_SUFFIX = {
    LayerKind.NECROSIS_MAP: "_necrosis.npz",
    LayerKind.NECROSIS_SCORE: "_necrosis_score.npz",
    LayerKind.PRENECROSIS_MAP: "_prenecrosis.npz",
    LayerKind.PRENECROSIS_SCORE: "_prenecrosis_score.npz",
    LayerKind.PATCH_MAP: "_patch_slide.npz",
    LayerKind.ATTENTION: "_attention.npz",
    LayerKind.DAB_READOUT: "_readout.npz",
    LayerKind.LOBULES: "_lobules.npz",
    LayerKind.SIMULATED_NECROSIS: "_simulated_necrosis.npz",
    LayerKind.FAT_MAP: "_steatosis_view.npz",
    LayerKind.NECROSIS_LABEL: "_necrosis_label.npz",
    LayerKind.NOT_LIVER: "_not_liver.npz",
    LayerKind.LUMEN: "_lumen.npz",
    LayerKind.GS_ZONE: "_gs_zone.npz",
}

# a file's id: a kind word, then the first 16 hex digits of its sha256
LAYER_ID = r"[a-z][a-z_]*-[0-9a-f]{16}"
# an input of a layer: a slide by its stem, or a file by its id (kinds outside LayerKind too: nonrigid, model, ...)
ParentId = Annotated[str, Field(pattern=rf"^(slide:\S+|{LAYER_ID})$")]


def layer_id(kind: str, sha256: str) -> str:
    """A file's stable id from its kind and checksum, the same for every copy of the file."""
    return f"{kind}-{sha256[:16]}"


def layer_kind(name: str) -> LayerKind | None:
    """The kind of a map file by its name's ending, the longest ending first; None for any other file."""
    for kind, suffix in sorted(LAYER_SUFFIX.items(), key=lambda item: -len(item[1])):
        if name.endswith(suffix):
            return kind
    return None


class Layer(BaseModel):
    """A map computed from the slide, stored as its own file: checksum, writer, settings and inputs."""

    model_config = STRICT

    id: str = Field(pattern=rf"^{LAYER_ID}$")  # layer_id(kind, sha256)
    kind: LayerKind
    path: Name  # relative to the sidecar's directory, e.g. predictions/<stem>_necrosis.npz
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")  # detects a swapped, damaged or rewritten map
    writer: Name  # the script that wrote the file, relative to the repository root where it is in the repository
    code: Name  # git commit of the writer (code_version); unknown where neither file nor run record names one
    written: Timestamp | None = None  # UTC
    parameters: dict[str, Any] = Field(default_factory=dict)  # the settings the file records, by name
    parents: list[ParentId] = Field(default_factory=list)  # what the map was computed from

    @model_validator(mode="after")
    def _id_fits(self) -> Layer:
        """The id is the kind with the checksum's first 16 hex digits, and the path ends as the kind's files do."""
        if self.id != layer_id(self.kind, self.sha256):
            raise ValueError(f"id: {self.id} is not {layer_id(self.kind, self.sha256)}, the kind and checksum")
        if not self.path.endswith(LAYER_SUFFIX[self.kind]):
            raise ValueError(f"path: {self.path} does not end in {LAYER_SUFFIX[self.kind]}, as {self.kind} files do")
        return self


class Slide(BaseModel):
    """One sidecar. Multi-scene files carry a scenes list and index one row per entry."""

    model_config = STRICT

    file: Name
    study: Name  # the study the slide belongs to, e.g. Mouse APAP (dose series); the viewer's first filter
    species: Species
    condition: Condition | None = None  # required unless the slide is excluded
    substance: Name | None = None  # the treatment, e.g. apap; rat slides carry none
    dose_mg_per_kg: int | None = Field(default=None, ge=0)  # None without a substance, or where the dose is unknown
    hours_after_dose: float | None = Field(default=None, ge=0)  # dosing to sampling, e.g. 20 (Jena), controls alike
    animal_id: Name
    stain: Stain
    modality: Modality
    serial_block: Name
    original_name: str | None = None
    excluded: str | None = None  # why the slide is excluded, e.g. an antibody negative control
    scenes: list[Scene] | None = None
    registration: Registration | None = None
    layers: list[Layer] | None = None  # maps computed from this slide, the parent -> child record

    # Wet-lab identity; an animal can have multiple paraffin-block cases.
    # why animal_id differs from the scanner's name, e.g. a lab labelling swap
    animal_id_corrected: str | None = None
    case_id: str | None = None
    lobe: Name | None = None  # the one liver lobe a lobe slide shows, e.g. LLL, ML, RL or CL
    pieces_lab: str | None = None  # the lab's label of the pieces on the section, as written, e.g. LLL, RML, RSL, ICL
    antibody_dilution: str | None = None
    staining_run: str | None = None
    section_index: int | None = Field(default=None, ge=1)  # position in the block's cut order, 1 is cut first

    diet: str | None = None  # e.g. MCD+HF; None is standard feed or not an animal study
    diet_weeks: int | None = Field(default=None, ge=0)
    grade_lab: str | None = None  # the lab's histology grade as written, e.g. 50%macro pp+50%micro pc

    # acquisition provenance, read from the vendor file
    acquired: Timestamp | None = None
    scanner_software: str | None = None
    scanner_version: str | None = None
    objective: str | None = None
    magnification: int | None = Field(default=None, gt=0)
    numerical_aperture: float | None = Field(default=None, gt=0.0)
    camera: str | None = None
    pixel_size_um: float | None = Field(default=None, gt=0.0)
    source_compression: str | None = None
    source_path: str | None = None

    # filled in while indexing
    directory: str | None = None
    scene: int = Field(default=0, ge=0)
    stem: str | None = None  # the sidecar's name up to its first dot, the key of the slide's maps

    @model_validator(mode="after")
    def _dose_fits_condition(self) -> Slide:
        """A slide in the index has a condition; with a substance, dose 0 is control and any other dose the substance."""
        if self.hours_after_dose is not None and self.substance is None:
            raise ValueError(f"hours_after_dose: {self.hours_after_dose} without a substance")
        if self.condition is None:
            if self.excluded is None:
                raise ValueError("condition: none given; give one, or exclude the slide with the reason")
            return self
        if self.substance is None:
            if self.dose_mg_per_kg is not None:
                raise ValueError(f"dose_mg_per_kg: {self.dose_mg_per_kg} without a substance")
            if self.condition in SUBSTANCES:
                raise ValueError(f"condition: {self.condition} without a substance")
            return self
        expected = Condition.CONTROL if self.dose_mg_per_kg == 0 else self.substance.upper()
        if self.condition != expected:
            dose = "unknown" if self.dose_mg_per_kg is None else f"{self.dose_mg_per_kg} mg/kg"
            raise ValueError(f"condition: {self.condition} with {self.substance} at {dose}, expected {expected}")
        return self

    @model_validator(mode="after")
    def _layers_unique(self) -> Slide:
        """Each layer path and id occurs once in the sidecar."""
        for field in ("path", "id"):
            values = [getattr(layer, field) for layer in self.layers or []]
            if twice := sorted({v for v in values if values.count(v) > 1}):
                raise ValueError(f"layers: {field} {', '.join(twice)} listed more than once")
        return self


# SQLite type per python type
SQL_TYPES = {int: "INTEGER", float: "REAL", str: "TEXT"}

# Slide fields with no table column: the nested models and excluded
NESTED = ["scenes", "registration", "layers", "excluded"]

# Columns the index holds: the model's fields, minus the nested ones
COLUMNS = [name for name in Slide.model_fields if name not in NESTED]

# What a sidecar must carry. directory and scene are added during indexing.
REQUIRED = [
    name
    for name, field in Slide.model_fields.items()
    if field.is_required() and name not in NESTED
]

# Filled in by the indexer, NOT NULL in the table
DERIVED = ["directory", "scene"]


def _sql_type(name: str) -> str:
    """INTEGER, REAL or TEXT for one field, from the model's annotation."""
    annotation = Slide.model_fields[name].annotation
    for python_type, sql in SQL_TYPES.items():
        if annotation is python_type or python_type in getattr(annotation, "__args__", ()):
            return sql
    return "TEXT"  # enums, dates and anything else are stored as their string value


def create_table_sql() -> str:
    """The CREATE TABLE statement for the current Slide model."""
    lines = []
    for name in COLUMNS:
        not_null = " NOT NULL" if name in REQUIRED or name in DERIVED else ""
        lines.append(f"    {name:<18} {_sql_type(name)}{not_null},")
    return (
        "CREATE TABLE IF NOT EXISTS slides (\n"
        + "\n".join(lines)
        # same filename under two roots is two slides, and a scene is one tissue piece
        + "\n    PRIMARY KEY (directory, file, scene)\n);"
    )
