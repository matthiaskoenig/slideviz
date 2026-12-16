"""Pixel rules of the rat readouts: HMGB1-positive and negative nuclei on an IHC crop, red blood cells on an H&E crop.

Both work on one RGB array of about 0.45 um/px against the slide's glass colour (slideviz.analysis.dab.stain_od,
Ruifrok vectors); sizes are in um, so the rules hold at any level near that. Cut-offs picked by eye on the probe
windows of mdo18 (run136) and mdo23 (probe/zoom_*.png, probe/pick_*.png).
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import (
    binary_closing,
    binary_fill_holes,
    binary_opening,
    gaussian_filter,
    label,
)
from skimage.measure import regionprops
from skimage.morphology import disk, remove_small_objects

from slideviz.analysis.dab import DAB, stain_od

HAEM = 0  # channel of stain_od
TISSUE_OD = 0.05  # total optical density above this is tissue

# Nuclei on an HMGB1 IHC slide: haematoxylin plus DAB above the local level marks a nucleus, its DAB share decides
NUC_SMOOTH_UM = 0.7  # Gaussian sigma before the cut
NUC_BACKGROUND_UM = 12.0  # Gaussian sigma of the local level (about one hepatocyte)
NUC_ABOVE_OD = 0.03  # haematoxylin plus DAB this far above the local level is nuclear
NUC_OPEN_UM = 0.7  # opening radius, drops thin cell borders and granules
NUC_MIN_UM2, NUC_MAX_UM2 = 12.0, 250.0  # nucleus size range; larger objects are clusters or folds
NUC_SOLIDITY = 0.9  # area over convex hull area; red-cell clusters (grey-brown on HMGB1) fall below
POS_SHARE = 0.5  # a nucleus whose DAB is at least this share of its haematoxylin plus DAB is HMGB1 positive
NUC_RING_UM = 1.5  # nuclei grown by this before the cytoplasm DAB is taken from the rest of the tissue

# Red blood cells on H&E: the DAB channel of the H&E matched onto the mouse colours (the necrosis map's matching)
RBC_SMOOTH_UM = 1.5
RBC_CUTOFF = 0.05  # the mouse rule's 0.015 marks 90 % of rat tissue; 0.05 covers packed red cells, not clean tissue
RBC_MERGE_UM = 1.0
RBC_MIN_UM2 = 10.0  # single red cells stay; smaller specks go
POOL_UM2 = 100.0  # red-cell pieces at least this large are pools (filled vessels, congestion, haemorrhage)


def nucleus_pieces(od: np.ndarray, um: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Labelled candidate nuclei of an optical density crop, per label: positive, negative (bool) and DAB share."""
    haem = gaussian_filter(od[..., HAEM], NUC_SMOOTH_UM / um)
    dab = gaussian_filter(od[..., DAB], NUC_SMOOTH_UM / um)
    signal = haem + dab
    mask = signal - gaussian_filter(signal, NUC_BACKGROUND_UM / um) >= NUC_ABOVE_OD
    mask = binary_opening(mask, structure=disk(max(1, round(NUC_OPEN_UM / um))))
    pieces, n = label(mask)
    area = np.bincount(pieces.ravel(), minlength=n + 1) * um**2
    keep = (area >= NUC_MIN_UM2) & (area <= NUC_MAX_UM2)
    keep[0] = False
    for region in regionprops(pieces):
        if keep[region.label] and region.solidity < NUC_SOLIDITY:
            keep[region.label] = False
    d = np.bincount(pieces.ravel(), dab.ravel(), minlength=n + 1)
    h = np.bincount(pieces.ravel(), haem.ravel(), minlength=n + 1)
    share = d / np.maximum(d + h, 1e-6)
    return pieces, keep & (share >= POS_SHARE), keep & (share < POS_SHARE), share


def nuclei(rgb: np.ndarray, glass: np.ndarray, um: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """HMGB1-positive nuclei, negative nuclei (masks) and every kept nucleus's DAB share, for one IHC crop."""
    pieces, positive, negative, share = nucleus_pieces(stain_od(rgb, glass), um)
    return positive[pieces], negative[pieces], share[positive | negative]


def nuclei_layers(rgb: np.ndarray, glass: np.ndarray, um: float) -> dict[str, np.ndarray]:
    """Per fine pixel of one IHC crop: positive and negative nucleus centres, tissue, cytoplasm and its DAB."""
    od = stain_od(rgb, glass)
    pieces, positive, negative, _ = nucleus_pieces(od, um)
    pos_centre = np.zeros(pieces.shape, bool)
    neg_centre = np.zeros(pieces.shape, bool)
    for region in regionprops(pieces):
        if positive[region.label] or negative[region.label]:
            r, c = (round(v) for v in region.centroid)
            (pos_centre if positive[region.label] else neg_centre)[r, c] = True
    tissue = od.sum(axis=-1) > TISSUE_OD
    grown = gaussian_filter((pieces > 0).astype(np.float32), NUC_RING_UM / um) > 0.05
    cytoplasm = tissue & ~grown
    return {"positive": pos_centre, "negative": neg_centre, "od_tissue": tissue, "cytoplasm": cytoplasm,
            "cytoplasm_dab": np.where(cytoplasm, od[..., DAB], 0.0)}


def red_cells(rgb: np.ndarray, glass: np.ndarray, um: float) -> np.ndarray:
    """Red blood cells of one H&E crop (matched onto the mouse colours), single cells kept."""
    dab = gaussian_filter(stain_od(rgb, glass)[..., DAB], RBC_SMOOTH_UM / um)
    found = binary_closing(dab >= RBC_CUTOFF, structure=disk(max(1, round(RBC_MERGE_UM / um))))
    return remove_small_objects(binary_fill_holes(found), max_size=int(RBC_MIN_UM2 / um**2))


def pools(cells: np.ndarray, um: float) -> np.ndarray:
    """The red-cell pieces of at least POOL_UM2."""
    return remove_small_objects(cells, max_size=int(POOL_UM2 / um**2))
