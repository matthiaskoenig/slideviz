"""Call each stain piece liver by where it lands on its reference's liver under the accepted registration, or by shape.

Every sidecar copy in --slides that carries `registration` is a stain slide; its reference is the slide the
registration names, and the reference's liver mask (<reference>_liver.npz, slideviz.analysis.pieces) comes from
--masks. The stain's pieces follow pieces.STAIN_RULE (the shared piece rule, plus tissue darker than the glass and
black bits joined to tissue) on its level nearest 8 um; crumbs carry their piece's id, free crumbs lie in no piece and
stay out of the liver. Widths, lengths and dark shares are measured on each piece without its attached crumbs.
Reference pieces called unmatched (no checked call) are left out of the reference before step 1, like pieces outside
its region (glass for the landing, no shape candidate).

0. Lines: a piece narrower than THIN_UM (no pixel farther than THIN_UM / 2 from its edge: scanner stripes, glass
   edges) is not liver.
1. Landing: the reference mask is looked up under each stain mask pixel through the sidecar's matrix, without the
   non-rigid field, each mask placed in its slide's level-0 frame (a crop's cut level through its parent's level);
   per piece the shares on reference liver, on reference tissue that is not liver, on glass and off the reference's
   grid, each of the piece's own pixels.
2. Overlap: liver with ON_LIVER or more on liver, not liver with ON_OTHER or more on other tissue; a piece with both
   shares at MIXED or more is flagged mixed and called by the larger share. A liver piece claims the reference liver
   piece it lands on most; a claimant of SECTION_SHARE or more of that piece's area holds it. A piece the overlap
   leaves undecided and landing under MIXED on reference liver is not liver when DARK_SHARE or more of its pixels are
   print (below), or when it is narrower than LINE_UM and at least LINE_RATIO times as long as
   wide (glass edges, fibres; length: the larger of its largest Feret diameter and its area over its width).
3. Shape: undecided pieces of SMALL_MM2 or more, and pairs of them closer than UNION_UM, against every reference piece
   and every pair of reference pieces of one kind closer than UNION_UM, at SHAPE_UM per px, upright only (the upright
   part of outline.best_rotation: Dice after matching centroids, on a canvas that keeps every turned pixel). A unit
   landing MIXED or more on reference tissue that is not liver takes no liver candidate, and one landing MIXED or more
   on reference liver no candidate that is not liver (shares pooled over a pair). One to one, best Dice first, never
   onto a held reference piece: a match of MATCH_DICE or more that beats the stain unit's best candidate of the other
   kind by MATCH_MARGIN gives the candidate's kind.
4. Second sections: stain units claiming one reference liver piece, each of at least SECTION_SHARE of its area: decided
   by overlap or by a shape match to that piece alone, or open (a large piece still undecided whose best shape
   candidate is that piece, at any Dice). With one decided claimant or more, all become or stay liver when their union
   fits the piece better than the best one alone; otherwise every decided claimant the best decided one beats by
   MATCH_MARGIN is named "second section" and left out of the liver, and so is every open one fitting no better than
   the best, unless it lands MIXED or more on reference tissue or an unclaimed reference liver piece could take it by
   area (it stays open); a decided claimant within the margin keeps its call and goes on the sheet as "second section
   unclear".
5. Split: a piece called liver by overlap, with SPLIT_ON or more of it landing on reference tissue, is split pixel by
   pixel in two cases: it lands SPLIT_SHARE or more on reference liver and SPLIT_SHARE or more on reference tissue
   that is not liver, or SPLIT_MIN_MM2 or more of it lands on the part that is not liver of a reference liver piece.
   Its liver part is the pixels landing on reference liver; glass and off-grid pixels take the class of the piece's
   nearest pixel landing on reference tissue. Parts under SPLIT_MIN_MM2, then parts narrower than SPLIT_WIDTH_UM (twice
   the largest distance from their edge), join the other class; a piece left with one class is not split, and so is a
   piece whose removed pixels land under SPLIT_EVIDENCE on reference tissue that is not liver. A split piece keeps its
   call for steps 4 and 6 and is "mixed" at the end.
6. Partial landing and small pieces: an undecided piece landing MIXED or more on reference liver and under MIXED on
   reference tissue that is not liver, and no line by the measure of step 2, is liver ("partial landing"). An
   undecided piece under SMALL_MM2 landing MIXED or more on reference tissue that is not liver is not liver; one of
   CARD_MM2 or more landing ON_GLASS or more on glass or off the grid is "unmatched" (the nearest decided piece's call
   as its proposal); the others take the call of the nearest decided piece (no line or print, no small piece on other
   tissue; the class of the nearest part of a split piece) within NEAR_UM (edge to edge). Pieces still undecided are
   "unmatched" and stay out of the liver. A thin, dark or line piece of CARD_MM2 or more within NEAR_UM of the slide's
   liver is "unmatched" instead of not liver; an unmatched piece with DARK_SHARE or more black pixels (brown or not)
   and no liver within NEAR_UM is not liver ("dark").
7. Region (--within): the liver is cut to the slide's region (<stem>_region.npz, e.g. a Jena lobe's own part of its
   box). Pieces with at most 1 - REGION_CALL of their pixels in the region keep an overlap call, are not liver
   otherwise, and take no part in steps 3 to 6. The reference's pieces with at most 1 - REGION_CALL of their pixels
   in the reference's own region are left out of the reference before step 1 (glass for the landing, no shape
   candidate). Hand decisions (--decisions, tab-separated, columns slide, piece, call, note) set the calls of whole
   pieces last; the region still cuts a piece called liver by hand.
8. Reference check: in every reference liver piece of SMALL_MM2 or more (own region, called), blue parts (blue minus
   red, averaged over tissue pixels darker than GLASS_GREY with a Gaussian of BLUE_UM width, BLUE or more 8-bit levels
   above the piece's median, opened by BLUE_OPEN_UM: haematoxylin-rich tissue on H&E such as gut mucosa or lymph
   nodes, tissue without stain on IHC) and opaque print parts (print closed by the rule's closing radius, DARK_SHARE
   or more print, median brightest channel at most OPAQUE), each of CARD_MM2 or more, are flagged: the reference call
   stands, each flag is a sheet row with its outline, and each stain piece lists its liver landing on flagged parts.

Print pixels are black by the piece rule (brightest channel at most BLACK) and not brown (red under blue plus BROWN):
label print, ink and foreign material, not stain that overstains liver.

Sheet (sheet.tsv, one row per piece or part of CARD_MM2 or more, its area with its attached crumbs): every removal
from the liver by a rule other than landing on reference tissue that is not liver (thin, line and dark pieces beside
the liver, unmatched pieces, second sections, not liver by shape, split parts leaving the liver by their nearest
tissue or by size, region cuts landing on the reference's own liver), pieces called not liver with CARD_MM2 or more
landing on reference liver, liver pieces kept whole with CARD_MM2 or more on reference tissue that is not liver,
opaque print parts left in the liver, second sections unclear, flagged reference parts and slides without liver.
Smaller pieces follow the rules above without a row; liver_call.json counts them (`left_out_small`: pieces under
CARD_MM2 out of the liver by a rule other than landing; free crumbs; region cuts landing on the reference's own liver).

Writes into --out: masks/<stem>_liver.npz (pieces.write_liver; per piece its shares, how it was decided, the matched
reference piece or pieces and the Dice), liver_call.tsv (one row per stain piece; area_mm2 without and
area_with_crumbs_mm2 with its attached crumbs), matches.tsv (stain piece or pieces to reference piece or pieces),
sheet.tsv, with --sheets sheets/<block>.png (the reference and every stain at SHEET_UM per px, pieces filled
see-through by call, flagged parts and opaque print parts outlined, Okabe-Ito, every piece numbered), and
liver_call.json (inputs with sha256, code, settings, per-slide rows, skipped and failed slides, times; per slide the
in-place liver Dice under the matrix). A stain whose reference has no mask or no sidecar, or with --within no region
of its own or of its reference, is listed and skipped; an existing mask file stops that slide; a --decisions row
naming a piece the slide lacks stops that slide. Tables of a repeated run into one folder carry its start time. Exit
status 1 when a slide or a reference check failed, stopped on an existing mask file or lacks its slide file, or when
no slide was called.

Runs in the slideviz venv from the repo root (the variables before nice):

    CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 NUMPY_MADVISE_HUGEPAGE=0 nice -n 5 .venv/bin/python \
        registration/liver_call.py --slides <registered sidecar copies> --masks <folder> [--masks <folder> ...] \
        --out <dir> [--within <folder>] [--decisions <tsv>] [--blocks <block> ...] [--workers 8] [--sheets]
"""

from __future__ import annotations

import argparse
import csv
import json
import socket
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from datetime import UTC, datetime
from multiprocessing import get_context
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import slideviz
from slideviz.analysis.outline import SWAP_XY, refine_rotation, sweep_rotation
from slideviz.analysis.pieces import (
    BLACK,
    REGION_SUFFIX,
    STAIN_RULE,
    LiverMask,
    Pieces,
    find_liver,
    level_frame,
    liver_path,
    read_liver,
    slide_pieces,
    write_liver,
)
from slideviz.data.provenance import code_version
from slideviz.data.registration import find_sidecar, sha256
from slideviz.data.schema import Registration
from slideviz.resources import workers

WRITER = "registration/liver_call.py"
ON_LIVER = 0.5  # a piece with this share landing on reference liver is liver
ON_OTHER = 0.5  # a piece with this share landing on reference tissue that is not liver is not liver
MIXED = 0.25  # both shares at least this: flagged mixed, called by the larger
SMALL_MM2 = 1.0  # undecided pieces under this are not shape-matched (guess)
NEAR_UM = 500.0  # a small undecided piece takes the call of the nearest decided piece this close (guess)
SHAPE_UM = 25.0  # pixel size of the shape match
MATCH_DICE = 0.80  # a shape match gives its kind from this upright Dice
MATCH_MARGIN = 0.05  # and when it beats the unit's best candidate of the other kind by this
UNION_UM = 200.0  # two pieces closer than this (edge to edge) are also tried as one (guess)
SECTION_SHARE = 0.5  # a second-section claimant holds at least this share of the reference piece's area
GROUP_SHARE = 0.1  # an overlap match lists a reference piece holding this share of the stain piece (guess)
REF_SHARE = 0.5  # or this share of the reference piece's own area
KIND_SHARE = 0.5  # a reference piece is a liver candidate when this share of it is liver
REGION_CALL = 0.99  # a liver piece cut by the region: liver at this share kept, not liver at 1 minus it, else mixed
THIN_UM = 100.0  # a piece with no pixel farther than half this from its edge is a line, not liver (guess)
LINE_UM = 200.0  # an undecided piece narrower than this (guess)
LINE_RATIO = 8.0  # and at least this many times as long as wide is a line, not liver (guess)
DARK_SHARE = 0.7  # an undecided piece with this share of black pixels is print, not liver (guess)
SPLIT_SHARE = 0.1  # a piece landing this share on reference liver and on other reference tissue is split (guess)
SPLIT_MIN_MM2 = 0.1  # a split part under this joins the other class; this much on non-liver inside liver splits
SPLIT_ON = 0.9  # a piece is split only when this share of it or more lands on reference tissue (guess)
SPLIT_WIDTH_UM = 200.0  # a split part narrower than this joins the other class (guess)
SPLIT_EVIDENCE = 0.5  # a split stands only when this share of the removed pixels lands on non-liver tissue (guess)
ON_GLASS = 0.5  # an undecided piece of CARD_MM2 or more landing this share on glass or off the grid stays open
CARD_MM2 = 0.5  # a piece or part this large gets a sheet row; smaller ones follow the rules and are counted
BROWN = 8.0  # a black pixel with red this many 8-bit levels above blue is overstained stain, not print (guess)
OPAQUE = 20.0  # a print part with its median brightest channel at most this (8-bit levels) is opaque (guess)
BLUE = 30.0  # a reference liver part this many 8-bit levels bluer (blue minus red) than its piece's median (guess)
BLUE_UM = 100.0  # width (twice the Gaussian sigma) of the blue average (guess)
BLUE_OPEN_UM = 50.0  # opening radius of the blue parts (guess)
GLASS_GREY = 225.0  # pixels this bright in mean grey or brighter are glass for the blue average (guess)
PAD_PX = 3  # shape-match canvas margin beyond the moving mask's farthest pixel from its centroid
CALLS = ("liver", "not liver", "second section", "unmatched")
SHEET_UM = 25.0  # pixel size of the sheets
ALPHA = 0.45  # fill opacity on the sheets
# Okabe-Ito
COLOURS = {"liver": (0, 158, 115), "not liver": (213, 94, 0), "second section": (204, 121, 167),
           "outside the region": (86, 180, 233), "unmatched": (230, 159, 0), "mixed": (240, 228, 66),
           "flagged part": (0, 114, 178)}
FILL = ("liver", "not liver", "second section", "outside the region")
SETTINGS = {"on_liver": ON_LIVER, "on_other": ON_OTHER, "mixed": MIXED, "small_mm2": SMALL_MM2, "near_um": NEAR_UM,
            "shape_um": SHAPE_UM, "match_dice": MATCH_DICE, "match_margin": MATCH_MARGIN, "union_um": UNION_UM,
            "section_share": SECTION_SHARE, "group_share": GROUP_SHARE, "ref_share": REF_SHARE,
            "kind_share": KIND_SHARE, "region_call": REGION_CALL, "thin_um": THIN_UM, "line_um": LINE_UM,
            "line_ratio": LINE_RATIO, "dark_share": DARK_SHARE, "black": BLACK, "split_share": SPLIT_SHARE,
            "split_min_mm2": SPLIT_MIN_MM2, "split_on": SPLIT_ON, "split_width_um": SPLIT_WIDTH_UM,
            "split_evidence": SPLIT_EVIDENCE,
            "on_glass": ON_GLASS, "card_mm2": CARD_MM2, "brown": BROWN, "opaque": OPAQUE, "blue": BLUE,
            "blue_um": BLUE_UM, "blue_open_um": BLUE_OPEN_UM, "glass_grey": GLASS_GREY,
            "pad_px": PAD_PX, "field": "not used, matrix only", "rule": asdict(STAIN_RULE)}


def now() -> str:
    """The current UTC time, to the second."""
    return datetime.now(UTC).isoformat(timespec="seconds")


def read_tsv(path: Path) -> tuple[list[str], list[dict]]:
    """The header and rows of a tab-separated table."""
    with Path(path).open(newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        return list(reader.fieldnames or []), list(reader)


def write_tsv(path: Path, rows: list[dict]) -> None:
    """Rows as a tab-separated table, the columns in order of first appearance."""
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys, delimiter="\t", restval="", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def sampled(values: np.ndarray, reference_to_level0: np.ndarray, stain: Pieces, matrix: np.ndarray,
            fill: int) -> np.ndarray:
    """A reference mask-level array looked up under each stain mask pixel through the matrix; `fill` off its grid."""
    from scipy.ndimage import affine_transform

    to_reference = (np.linalg.inv(np.asarray(reference_to_level0, float)) @ np.asarray(matrix, float)
                    @ np.asarray(stain.to_level0, float))
    rc = SWAP_XY @ to_reference @ SWAP_XY  # stain mask (row, col) to reference mask (row, col)
    return affine_transform(values, rc[:2, :2], offset=rc[:2, 2], output_shape=stain.labels.shape, order=0,
                            mode="constant", cval=fill)


def landing(reference: LiverMask, reference_to_level0: np.ndarray, stain: Pieces,
            matrix: np.ndarray) -> tuple[dict[int, dict], np.ndarray]:
    """Per stain piece its shares on reference liver, other tissue, glass, off the grid; reference code per pixel."""
    code = reference.pieces.astype(np.int32) * 2 + reference.liver  # -1 under stain pixels off the reference's grid
    grid = sampled(code, reference_to_level0, stain, matrix, -1)
    under = grid.ravel()
    labels = stain.labels.ravel()
    inside = labels > 0
    lab, found = labels[inside].astype(np.int64), under[inside]
    n, width = len(stain.info["pieces"]) + 1, int(reference.pieces.max()) + 1
    on = found >= 0
    key = lab * width + np.where(on, found // 2, 0)
    all_on = np.bincount(key[on], minlength=n * width).reshape(n, width)
    liver_on = np.bincount(key[on & (found % 2 == 1)], minlength=n * width).reshape(n, width)
    total = np.bincount(lab, minlength=n)
    off = np.bincount(lab[~on], minlength=n)
    shares = {}
    for k in range(1, n):
        px = max(1, int(total[k]))
        liver = int(liver_on[k].sum())
        shares[k] = {"px": int(total[k]), "liver_share": liver / px,
                     "other_share": (int(all_on[k, 1:].sum()) - liver) / px, "glass_share": int(all_on[k, 0]) / px,
                     "off_share": int(off[k]) / px,
                     "on": {int(j): int(all_on[k, j]) for j in np.flatnonzero(all_on[k, 1:]) + 1},
                     "on_liver": {int(j): int(liver_on[k, j]) for j in np.flatnonzero(liver_on[k, 1:]) + 1}}
    return shares, grid


def reference_info(reference: LiverMask) -> dict[int, dict]:
    """Per reference piece its pixels, area in um2, liver share and kind (liver candidate or not)."""
    um = float(reference.meta["um_per_px"])
    ids = reference.pieces.ravel()
    total = np.bincount(ids)
    liver = np.bincount(ids[reference.liver.ravel()], minlength=len(total))
    return {j: {"px": int(total[j]), "um2": float(total[j]) * um * um, "liver_share": float(liver[j] / total[j]),
                "kind": "liver" if liver[j] / total[j] >= KIND_SHARE else "not liver"}
            for j in range(1, len(total)) if total[j] > 0}


def overlap_call(shares: dict) -> tuple[str | None, bool]:
    """A piece's call from where it lands (None when undecided) and whether it is mixed."""
    liver, other = shares["liver_share"], shares["other_share"]
    mixed = liver >= MIXED and other >= MIXED
    if liver >= ON_LIVER:
        return "liver", mixed
    if other >= ON_OTHER:
        return "not liver", mixed
    if mixed:
        return ("liver" if liver > other else "not liver"), True
    return None, False


def windows(labels: np.ndarray, pad: int) -> dict[int, tuple[slice, slice]]:
    """Each piece's bounding box grown by `pad` px on every side, clipped to the mask."""
    from scipy import ndimage

    rows, cols = labels.shape
    return {k: (slice(max(0, box[0].start - pad), min(rows, box[0].stop + pad)),
                slice(max(0, box[1].start - pad), min(cols, box[1].stop + pad)))
            for k, box in enumerate(ndimage.find_objects(labels), start=1) if box is not None}


def close_pairs(labels: np.ndarray, ids: list[int], um: float, limit_um: float) -> list[tuple[int, int]]:
    """Pairs of these pieces closer than `limit_um` edge to edge (nearest pixel centres less one pixel)."""
    from scipy import ndimage

    boxes = windows(labels, int(np.ceil(limit_um / um)) + 2)
    pairs = []
    for a in ids:
        win = labels[boxes[a]]
        dist = ndimage.distance_transform_edt(win != a)
        for b in ids:
            near = win == b
            if b > a and near.any() and (dist[near].min() - 1) * um < limit_um:
                pairs.append((a, b))
    return pairs


def shape_mask(labels: np.ndarray, ids: tuple[int, ...], um: float) -> np.ndarray:
    """The union of these pieces cut to its box and resampled to SHAPE_UM per px."""
    from scipy import ndimage

    mask = np.isin(labels, ids)
    rows, cols = np.nonzero(mask)
    cut = mask[rows.min(): rows.max() + 1, cols.min(): cols.max() + 1]
    return ndimage.zoom(cut.astype(np.float32), um / SHAPE_UM, order=1) > 0.5


def padded(fixed: np.ndarray, moving: np.ndarray) -> np.ndarray:
    """The fixed mask padded to hold every pixel of `moving`, turned and moved onto its centroid."""
    rows, cols = np.nonzero(moving)
    reach = float(np.hypot(rows - rows.mean(), cols - cols.mean()).max()) + PAD_PX
    centre = np.argwhere(fixed).mean(axis=0)
    pad = [(max(0, int(np.ceil(reach - c))), max(0, int(np.ceil(c + reach - (n - 1)))))
           for c, n in zip(centre, fixed.shape, strict=True)]
    return np.pad(fixed, pad)


def upright(fixed: np.ndarray, moving: np.ndarray) -> tuple[float, float]:
    """The best upright angle (scipy's sense) of `moving` on `fixed` and its Dice: the upright part of best_rotation."""
    if not fixed.any() or not moving.any():
        return 0.0, 0.0
    fixed = padded(fixed, moving)
    angle, _ = sweep_rotation(fixed, moving)[0]
    return refine_rotation(fixed, moving, angle)


def area_bound(a: float, b: float) -> float:
    """The highest Dice two masks of these areas can reach."""
    return 2 * min(a, b) / (a + b) if a + b > 0 else 0.0


def piece_shapes(labels: np.ndarray, um: float, boxes: dict[int, tuple[slice, slice]]) -> dict[int, dict]:
    """Per piece its width (twice its largest distance from its edge) and, under LINE_UM, its length, in um."""
    from scipy import ndimage
    from skimage.measure import regionprops

    found = {}
    for k, box in boxes.items():
        own = labels[box] == k
        width = 2 * float(ndimage.distance_transform_edt(np.pad(own, 1)).max()) * um
        length = 0.0
        if width < LINE_UM:
            feret = float(regionprops(own.astype(np.uint8))[0].feret_diameter_max) * um
            length = max(feret, float(own.sum()) * um * um / width)
        found[k] = {"width_um": width, "length_um": length}
    return found


def print_pixels(rgb: np.ndarray) -> np.ndarray:
    """Black pixels by the piece rule (brightest channel at most BLACK) that are not brown (red under blue + BROWN)."""
    f = rgb[..., :3].astype(np.int16)
    return (f.max(-1) <= BLACK * 255) & (f[..., 0] - f[..., 2] < BROWN)


def dark_shares(labels: np.ndarray, mask: np.ndarray, boxes: dict[int, tuple[slice, slice]]) -> dict[int, float]:
    """Per piece the share of its pixels in this mask."""
    return {k: float(mask[box][labels[box] == k].mean()) for k, box in boxes.items()}


def opened(mask: np.ndarray, radius_px: float) -> np.ndarray:
    """A mask opened by a disc of this radius in px (Euclidean), the window border counting as outside."""
    from scipy import ndimage

    eroded = ndimage.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1] > radius_px
    if not eroded.any():
        return eroded
    return (ndimage.distance_transform_edt(~eroded) <= radius_px) & mask


def closed(mask: np.ndarray, radius_px: float) -> np.ndarray:
    """A mask closed by a disc of this radius in px (Euclidean)."""
    from scipy import ndimage

    if not mask.any():
        return mask.copy()
    grown = ndimage.distance_transform_edt(~mask) <= radius_px
    return ndimage.distance_transform_edt(grown) > radius_px


def parts_of(mask: np.ndarray, um: float) -> tuple[np.ndarray, list[int]]:
    """The connected parts of a mask (8 neighbours) and the ids of those of CARD_MM2 or more."""
    from scipy import ndimage

    bits, n = ndimage.label(mask, np.ones((3, 3), bool))
    areas = np.bincount(bits.ravel(), minlength=n + 1) * um * um / 1e6
    return bits, [j for j in range(1, n + 1) if areas[j] >= CARD_MM2]


def print_parts(own: np.ndarray, rgb: np.ndarray, um: float) -> np.ndarray:
    """Opaque print parts of CARD_MM2 or more in a mask (window arrays): print closed by the rule's closing radius."""
    from scipy import ndimage

    black = print_pixels(rgb)
    bits, big = parts_of(closed(own & black, STAIN_RULE.close_um / um) & own, um)
    if not big:
        return np.zeros(own.shape, bool)
    share = np.asarray(ndimage.mean(black, bits, big))
    bright = np.asarray(ndimage.median(rgb[..., :3].max(-1), bits, big))
    return np.isin(bits, [j for j, s, b in zip(big, share, bright, strict=True) if s >= DARK_SHARE and b <= OPAQUE])


def blue_parts(own: np.ndarray, rgb: np.ndarray, um: float) -> np.ndarray:
    """Blue parts of CARD_MM2 or more inside a mask (window arrays): see BLUE."""
    from scipy import ndimage

    f = rgb[..., :3].astype(np.float32)
    tissue = own & (f.mean(-1) < GLASS_GREY)
    if not tissue.any():
        return np.zeros(own.shape, bool)
    blue = f[..., 2] - f[..., 0]
    sigma = BLUE_UM / um / 2
    weight = ndimage.gaussian_filter(tissue.astype(np.float32), sigma)
    mean = ndimage.gaussian_filter(np.where(tissue, blue, 0), sigma) / np.maximum(weight, 1e-3)
    # pixels whose average rests on tissue for more than 0.3 of its weight
    found = opened(own & (weight > 0.3) & (mean - float(np.median(blue[tissue])) >= BLUE), BLUE_OPEN_UM / um)
    bits, big = parts_of(found, um)
    return np.isin(bits, big)


def box_text(mask: np.ndarray, box: tuple[slice, slice]) -> str:
    """The bounding box of a window mask's pixels in the whole mask's px: row0,col0,row1,col1."""
    rows, cols = np.nonzero(mask)
    return (f"{box[0].start + rows.min()},{box[1].start + cols.min()},{box[0].start + rows.max() + 1},"
            f"{box[1].start + cols.max() + 1}")


def reference_flags(reference: LiverMask, rgb: np.ndarray) -> tuple[list[dict], np.ndarray]:
    """Blue parts and opaque print parts of the reference liver pieces of SMALL_MM2 or more; their id map."""
    um = float(reference.meta["um_per_px"])
    flags = np.zeros(reference.pieces.shape, np.int32)
    rows = []
    for j, box in windows(reference.pieces, 1).items():
        own = reference.liver[box] & (reference.pieces[box] == j)
        if own.sum() < KIND_SHARE * (reference.pieces[box] == j).sum() or own.sum() * um * um / 1e6 < SMALL_MM2:
            continue
        found = []
        blue = blue_parts(own, rgb[box], um)
        if blue.any():
            bits, big = parts_of(blue, um)
            text = f"{BLUE:g} or more levels bluer (blue minus red, {BLUE_UM:g} um average) than the piece's median"
            found += [("blue part", bits == b, text) for b in big]
        opaque = print_parts(own, rgb[box], um)
        if opaque.any():
            text = (f"print (black, not brown), {DARK_SHARE:g} or more of it, median brightest channel at most "
                    f"{OPAQUE:g}")
            found.append(("opaque print part", opaque, text))
        for kind, mask, text in found:
            flags[box][mask] = len(rows) + 1
            rows.append({"flag": len(rows) + 1, "piece": j, "kind": kind,
                         "area_mm2": round(float(mask.sum()) * um * um / 1e6, 4), "box": box_text(mask, box),
                         "how": text})
    return rows, flags


def split_part(own: np.ndarray, code: np.ndarray, liver_kind: np.ndarray, um: float, shares: dict) -> np.ndarray | None:
    """The liver part of one piece by where its pixels land (window arrays), None when the piece is not split."""
    from scipy import ndimage

    piece = np.where(code >= 2, code // 2, 0)
    on_tissue = own & (piece > 0)
    on_liver = on_tissue & (code % 2 == 1)
    inside = on_tissue & ~on_liver & liver_kind[piece]
    min_px = SPLIT_MIN_MM2 * 1e6 / um**2
    both = shares["liver_share"] >= SPLIT_SHARE and shares["other_share"] >= SPLIT_SHARE
    if shares["liver_share"] + shares["other_share"] < SPLIT_ON or not on_liver.any() \
            or not (both or inside.sum() >= min_px):
        return None
    _, (iy, ix) = ndimage.distance_transform_edt(~on_tissue, return_indices=True)
    part = own & on_liver[iy, ix]
    for small_of in (False, True):  # small parts that are not liver join the liver, then small liver parts leave it
        parts, _ = ndimage.label(own & (part == small_of))
        sizes = np.bincount(parts.ravel())
        small = np.flatnonzero(sizes < min_px)
        part[np.isin(parts, small[small > 0])] = not small_of
    for narrow_of in (False, True):  # then narrow parts that are not liver, then narrow liver parts
        side = own & (part == narrow_of)
        parts, n = ndimage.label(side)
        if not n:
            continue
        depth = ndimage.distance_transform_edt(np.pad(side, 1))[1:-1, 1:-1]
        widths = 2 * np.asarray(ndimage.maximum(depth, parts, np.arange(1, n + 1))) * um
        part[np.isin(parts, np.flatnonzero(widths < SPLIT_WIDTH_UM) + 1)] = not narrow_of
    removed = own & ~part
    if not part.any() or not removed.any():
        return None
    if (removed & on_tissue & ~on_liver).sum() < SPLIT_EVIDENCE * removed.sum():
        return None
    return part


def other_kind(kind: str) -> str:
    """The other of liver and not liver."""
    return "not liver" if kind == "liver" else "liver"


def barred(land: dict[int, dict], unit: tuple[int, ...]) -> dict[str, float]:
    """The kinds a unit takes no candidate of, with its pooled share on the other kind of reference tissue."""
    px = sum(land[k]["px"] for k in unit)
    liver = sum(land[k]["liver_share"] * land[k]["px"] for k in unit) / max(1, px)
    other = sum(land[k]["other_share"] * land[k]["px"] for k in unit) / max(1, px)
    return {**({"liver": other} if other >= MIXED else {}), **({"not liver": liver} if liver >= MIXED else {})}


def match_shapes(stain: Pieces, undecided: list[int], reference: LiverMask, info: dict[int, dict],
                 held: set[int], land: dict[int, dict]) -> tuple[list[dict], dict]:
    """Shape matches of undecided units to unheld reference candidates, one to one, best first; each best per kind."""
    s_um, r_um = stain.um_per_px, float(reference.meta["um_per_px"])
    units = [(k,) for k in undecided] + close_pairs(stain.labels, undecided, s_um, UNION_UM)
    ids = sorted(info)
    candidates = [(j,) for j in ids] + [pair for pair in close_pairs(reference.pieces, ids, r_um, UNION_UM)
                                        if info[pair[0]]["kind"] == info[pair[1]]["kind"]]
    unit_masks = {u: shape_mask(stain.labels, u, s_um) for u in units}
    candidate_masks = {c: shape_mask(reference.pieces, c, r_um) for c in candidates}
    scores = []
    for u, moving in unit_masks.items():
        bars = barred(land, u)
        for c, fixed in candidate_masks.items():
            if info[c[0]]["kind"] in bars:
                continue
            a, b = int(moving.sum()), int(fixed.sum())
            # a Dice under this bound neither reaches MATCH_DICE nor blocks a match by the margin
            if area_bound(a, b) < MATCH_DICE - MATCH_MARGIN:
                continue
            angle, score = upright(fixed, moving)
            scores.append({"unit": u, "candidate": c, "kind": info[c[0]]["kind"], "dice": score, "angle": angle})
    best: dict = {}
    for s in sorted(scores, key=lambda s: (-s["dice"], s["unit"], s["candidate"])):
        best.setdefault((s["unit"], s["kind"]), (s["dice"], s["candidate"]))
    taken_stain, taken_reference, matches = set(), set(held), []
    for s in sorted(scores, key=lambda s: (-s["dice"], s["unit"], s["candidate"])):
        if s["dice"] < MATCH_DICE:
            break
        if taken_stain & set(s["unit"]) or taken_reference & set(s["candidate"]):
            continue
        other = best.get((s["unit"], other_kind(s["kind"])), (0.0, ()))[0]
        if s["dice"] < other + MATCH_MARGIN:
            continue
        matches.append({**s, "other_dice": other})
        taken_stain |= set(s["unit"])
        taken_reference |= set(s["candidate"])
    return matches, best


def second_sections(claims: list[dict], stain: Pieces, reference: LiverMask, info: dict[int, dict],
                    spared: dict[tuple, str]) -> list[dict]:
    """Reference liver pieces claimed by two or more large units: one section in parts, or the beaten ones second."""
    s_um, r_um = stain.um_per_px, float(reference.meta["um_per_px"])
    area = {c["unit"]: float(np.isin(stain.labels, c["unit"]).sum()) * s_um * s_um for c in claims}
    is_open = {c["unit"]: c["open"] for c in claims}
    found = []
    for j in sorted(k for k, v in info.items() if v["kind"] == "liver"):
        units = list(dict.fromkeys(c["unit"] for c in claims
                                   if j in c["references"] and area[c["unit"]] >= SECTION_SHARE * info[j]["um2"]))
        if len(units) < 2 or all(is_open[u] for u in units):
            continue
        fixed = shape_mask(reference.pieces, (j,), r_um)
        dices = [upright(fixed, shape_mask(stain.labels, u, s_um))[1] for u in units]
        union = tuple(sorted({k for u in units for k in u}))
        union_dice = upright(fixed, shape_mask(stain.labels, union, s_um))[1]
        best = max((i for i, u in enumerate(units) if not is_open[u]), key=lambda i: dices[i])
        parts = union_dice > max(dices)
        # an open claimant fitting the piece better than the best decided claimant stays open
        beaten = [] if parts else [u for i, u in enumerate(units) if i != best and (
            dices[i] <= dices[best] - MATCH_MARGIN if not is_open[u] else dices[i] <= dices[best])]
        second = [u for u in beaten if not is_open[u] or u not in spared]
        unclear = [] if parts else [u for i, u in enumerate(units)
                                    if i != best and not is_open[u] and u not in second]
        found.append({"reference": j, "units": units, "open": [is_open[u] for u in units], "dices": dices,
                      "union_dice": union_dice, "parts": parts, "best": units[best], "second": second,
                      "spared": [u for u in beaten if u not in second], "unclear": unclear})
    return found


def nearest_calls(labels: np.ndarray, calls: dict[int, str], small: list[int], um: float,
                  parts: dict[int, np.ndarray]) -> dict[int, tuple[str, int, float]]:
    """Each small undecided piece's nearest decided piece (or split part) within NEAR_UM: its call, id and distance."""
    from scipy import ndimage

    decided = sorted(calls)
    if not decided or not small:
        return {}
    boxes = windows(labels, int(np.ceil(NEAR_UM / um)) + 2)
    found = {}
    for k in small:
        win = labels[boxes[k]]
        near = np.isin(win, decided)
        if not near.any():
            continue
        dist, (iy, ix) = ndimage.distance_transform_edt(~near, return_indices=True)
        own = np.flatnonzero(win == k)
        closest = own[np.argmin(dist.ravel()[own])]
        distance_um = (float(dist.ravel()[closest]) - 1) * um
        if distance_um <= NEAR_UM:
            at = (iy.ravel()[closest], ix.ravel()[closest])
            piece = int(win[at])
            call = calls[piece]
            if piece in parts:
                call = "liver" if parts[piece][boxes[k]][at] else "not liver"
            found[k] = (call, piece, distance_um)
    return found


def near_liver(labels: np.ndarray, liver: np.ndarray, ks: list[int], um: float) -> dict[int, float]:
    """Each of these pieces' distance (edge to edge, in um) to another piece's nearest liver pixel, within NEAR_UM."""
    from scipy import ndimage

    if not ks or not liver.any():
        return {}
    boxes = windows(labels, int(np.ceil(NEAR_UM / um)) + 2)
    found = {}
    for k in ks:
        win = labels[boxes[k]]
        target = liver[boxes[k]] & (win != k)
        if not target.any():
            continue
        distance_um = (float(ndimage.distance_transform_edt(~target)[win == k].min()) - 1) * um
        if distance_um <= NEAR_UM:
            found[k] = distance_um
    return found


def shares_text(s: dict) -> str:
    """Where a piece lands, in words."""
    return (f"liver {s['liver_share']:.2f}, other tissue {s['other_share']:.2f}, glass {s['glass_share']:.2f}, "
            f"off the reference {s['off_share']:.2f}")


def joined(ids) -> str:
    """Piece ids joined by plus signs."""
    return "+".join(str(int(k)) for k in ids)


def check_reference(reference: LiverMask, path: Path) -> np.ndarray:
    """The reference mask's x/y matrix to level 0; ValueError when it does not lie on the slide's level 0 and level."""
    from slideviz.io.reader import open_slide

    _, levels = open_slide(path)
    level, level0 = int(reference.meta["level"]), [int(v) for v in reference.meta["level0_shape"]]
    if list(levels[0].shape[:2]) != level0 or level >= len(levels) \
            or tuple(levels[level].shape[:2]) != reference.liver.shape:
        raise ValueError(f"reference mask level {level} {reference.liver.shape} on level 0 {level0} does not fit "
                         f"{path.name} (level 0 {list(levels[0].shape[:2])}, {len(levels)} levels)")
    return level_frame(path, level, [lv.shape for lv in levels])[0]


def own_part(reference: LiverMask, region: LiverMask, name: str) -> tuple[LiverMask, list[int]]:
    """The reference without its pieces holding at most 1 - REGION_CALL of their pixels in its region; their ids."""
    if region.liver.shape != reference.liver.shape or region.meta["level"] != reference.meta["level"]:
        raise ValueError(f"reference region {name} lies on level {region.meta['level']} {region.liver.shape}, the "
                         f"reference mask on level {reference.meta['level']} {reference.liver.shape}")
    total = np.bincount(reference.pieces.ravel())
    inside = np.bincount(reference.pieces[region.liver], minlength=len(total))
    foreign = [j for j in range(1, len(total)) if total[j] and inside[j] <= (1 - REGION_CALL) * total[j]]
    drop = np.isin(reference.pieces, foreign)
    kept = LiverMask(reference.liver & ~drop, np.where(drop, 0, reference.pieces).astype(reference.pieces.dtype),
                     reference.meta)
    return kept, foreign


def called_part(reference: LiverMask) -> tuple[LiverMask, list[int]]:
    """The reference without its pieces called unmatched (no checked call, neither kind of evidence); their ids."""
    uncalled = sorted(int(e["id"]) for e in reference.meta["pieces"] if e["call"] == "unmatched")
    if not uncalled:
        return reference, []
    drop = np.isin(reference.pieces, uncalled)
    kept = LiverMask(reference.liver & ~drop, np.where(drop, 0, reference.pieces).astype(reference.pieces.dtype),
                     reference.meta)
    return kept, uncalled


def calls_of(p: Pieces, reference: LiverMask, land: dict[int, dict], info: dict[int, dict], outside: set[int],
             under: np.ndarray) -> tuple[dict, list[dict], list[dict], dict[int, np.ndarray]]:
    """Per piece the call and how it was decided; the match rows, the second-section results, the split liver parts."""
    ids = [e["id"] for e in p.info["pieces"]]
    mm2 = p.um_per_px**2 / 1e6
    um2 = {k: land[k]["px"] * p.um_per_px**2 for k in ids}
    boxes = windows(p.labels, 0)
    body = p.body if p.body is not None else p.labels  # the pieces without their attached crumbs
    shapes = piece_shapes(body, p.um_per_px, boxes)
    dark = dark_shares(body, print_pixels(p.rgb), boxes)
    black = dark_shares(body, p.rgb[..., :3].max(-1) <= BLACK * 255, boxes)
    piece = {k: {"call": None, "decided": "", "how": "", "mixed": False, "dark_share": dark[k], **shapes[k]}
             for k in ids}
    for k in ids:
        if shapes[k]["width_um"] < THIN_UM:
            piece[k].update(call="not liver", decided="thin",
                            how=f"no pixel farther than {shapes[k]['width_um'] / 2:.0f} um from its edge (under "
                                f"{THIN_UM / 2:g}): a line, not a section; lands {shares_text(land[k])}")
            continue
        call, mixed = overlap_call(land[k])
        piece[k]["mixed"] = mixed
        if call:
            words = "lands on the reference liver" if call == "liver" else "lands on reference tissue that is not liver"
            if mixed:
                words = f"lands on both, {MIXED:g} or more each: mixed, called by the larger share"
            piece[k].update(call=call, decided="overlap", how=f"{words}: {shares_text(land[k])}")
        elif k in outside:
            piece[k].update(call="not liver", decided="region",
                            how=f"outside the region, so no shape match: {shares_text(land[k])}")
    for k in ids:
        width, length = shapes[k]["width_um"], shapes[k]["length_um"]
        if piece[k]["call"] is not None or land[k]["liver_share"] >= MIXED:
            continue
        if dark[k] >= DARK_SHARE:
            piece[k].update(call="not liver", decided="dark",
                            how=f"{dark[k]:.2f} of its pixels print (black, not brown; from {DARK_SHARE:g}): not a "
                                f"section; lands {shares_text(land[k])}")
        elif width < LINE_UM and length >= LINE_RATIO * width:
            piece[k].update(call="not liver", decided="line",
                            how=f"{width:.0f} um wide (under {LINE_UM:g}) and {length:.0f} um long, "
                                f"{length / width:.1f} times its width (from {LINE_RATIO:g}): a line, not a section; "
                                f"lands {shares_text(land[k])}")
    lines = {k for k in ids if piece[k]["decided"] in ("thin", "dark", "line")}
    claims = []
    for k in ids:
        if piece[k]["decided"] == "overlap" and piece[k]["call"] == "liver" and k not in outside:
            on_liver = {j: px for j, px in land[k]["on_liver"].items() if info[j]["kind"] == "liver"}
            if on_liver:
                claims.append({"unit": (k,), "references": (max(on_liver, key=on_liver.get),), "open": False})
    # reference liver pieces an overlap claimant of SECTION_SHARE of their area holds take no shape match
    held = {c["references"][0] for c in claims if um2[c["unit"][0]] >= SECTION_SHARE * info[c["references"][0]]["um2"]}
    undecided = [k for k in ids if piece[k]["call"] is None]
    large = [k for k in undecided if land[k]["px"] * mm2 >= SMALL_MM2]
    matches, best = match_shapes(p, large, reference, info, held, land) if large and info else ([], {})
    rows = []
    for k in ids:
        if piece[k]["decided"] != "overlap":
            continue
        s = land[k]
        listed = sorted(j for j, px in s["on"].items()
                        if px >= GROUP_SHARE * s["px"] or px * p.um_per_px**2 >= REF_SHARE * info[j]["um2"])
        overlap_um2 = sum(s["on"][j] for j in listed) * p.um_per_px**2
        in_place = 2 * overlap_um2 / (s["px"] * p.um_per_px**2 + sum(info[j]["um2"] for j in listed)) if listed else 0
        piece[k]["references"] = listed
        piece[k]["dice"] = in_place
        rows.append({"stain_pieces": str(k), "reference_pieces": joined(listed), "union": len(listed) > 1,
                     "kind": piece[k]["call"], "decided": "overlap", "dice": round(in_place, 4), "angle_deg": "",
                     "other_dice": "", "note": "in-place Dice under the sidecar matrix"})
    for m in matches:
        for k in m["unit"]:
            piece[k].update(call=m["kind"], decided="shape", references=list(m["candidate"]), dice=m["dice"],
                            angle_deg=m["angle"], other_dice=m["other_dice"],
                            how=f"shape match, upright Dice {m['dice']:.3f} of stain piece(s) {joined(m['unit'])} "
                                f"against reference piece(s) {joined(m['candidate'])} ({m['kind']}), best of the other "
                                f"kind {m['other_dice']:.3f}; lands {shares_text(land[k])}")
        rows.append({"stain_pieces": joined(m["unit"]), "reference_pieces": joined(m["candidate"]),
                     "union": len(m["unit"]) > 1 or len(m["candidate"]) > 1, "kind": m["kind"], "decided": "shape",
                     "dice": round(m["dice"], 4), "angle_deg": round(m["angle"], 2),
                     "other_dice": round(m["other_dice"], 4), "note": "upright, centroids matched"})
    # a match to a union of reference pieces claims the union and takes no part in the section test
    claims += [{"unit": m["unit"], "references": m["candidate"], "open": False}
               for m in matches if m["kind"] == "liver" and len(m["candidate"]) == 1]
    claimed = {j for k in ids if piece[k]["decided"] in ("overlap", "shape") for j in piece[k].get("references", [])}
    # large pieces still open whose best shape candidate is one reference liver piece claim it as open claimants;
    # one landing on reference tissue, or one an unclaimed reference liver piece could take, is never named second
    spared = {}
    for k in large:
        liver_best, other_best = best.get(((k,), "liver")), best.get(((k,), "not liver"), (0.0, ()))
        if piece[k]["call"] is None and liver_best and len(liver_best[1]) == 1 and liver_best[0] > other_best[0]:
            claims.append({"unit": (k,), "references": liver_best[1], "open": True})
            lands = land[k]["liver_share"] + land[k]["other_share"]
            homes = [j for j, v in sorted(info.items()) if v["kind"] == "liver" and j not in claimed
                     and area_bound(um2[k], v["um2"]) >= MATCH_DICE - MATCH_MARGIN]
            if lands >= MIXED:
                spared[(k,)] = f"it lands {lands:.2f} on reference tissue"
            elif homes:
                spared[(k,)] = f"unclaimed reference liver piece(s) {joined(homes)} could take it by area"
    sections = second_sections(claims, p, reference, info, spared)
    for s in sections:
        text = (f"reference piece {s['reference']}: upright Dice "
                + ", ".join(f"{d:.3f} of {joined(u)}" for u, d in zip(s["units"], s["dices"], strict=True))
                + f", their union {s['union_dice']:.3f}")
        for unit, is_open, dice in zip(s["units"], s["open"], s["dices"], strict=True):
            for k in unit:
                if unit in s["second"]:
                    before = piece[k]["decided"] or "open"
                    piece[k].update(call="second section", decided=f"{before}, second section",
                                    how=f"second section on {text}; the best is {joined(s['best'])}")
                elif s["parts"] and is_open:
                    piece[k].update(call="liver", decided="one section in parts", references=[s["reference"]],
                                    dice=dice, how=f"one section in parts on {text}; lands {shares_text(land[k])}")
                elif unit in s["unclear"]:
                    piece[k].update(unclear=True, how=f"{piece[k]['how']}; second section unclear on {text}, "
                                                      f"within {MATCH_MARGIN:g} of the best {joined(s['best'])}")
                elif unit in s["spared"]:
                    piece[k]["fits"] = (f"; fits {text} no better than the best decided claimant "
                                        f"{joined(s['best'])}, not named second: {spared[unit]}")
                elif is_open:
                    piece[k]["fits"] = f"; fits {text} better than the best decided claimant"
        rows.append({"stain_pieces": " | ".join(joined(u) + (" (open)" if o else "")
                                                for u, o in zip(s["units"], s["open"], strict=True)),
                     "reference_pieces": str(s["reference"]), "union": s["parts"], "kind": "liver",
                     "decided": "one section in parts" if s["parts"] else "second section" if s["second"] else
                     "second section unclear" if s["unclear"] else "no second section",
                     "dice": " | ".join(f"{d:.4f}" for d in s["dices"]), "angle_deg": "",
                     "other_dice": round(s["union_dice"], 4),
                     "note": "Dice of each claimant; other_dice holds the union's Dice"})
    liver_kind = np.zeros(int(reference.pieces.max()) + 1, bool)
    for j, v in info.items():
        liver_kind[j] = v["kind"] == "liver"
    parts = {}
    for k in ids:
        v = piece[k]
        if k in outside or not (v["decided"] == "overlap" and v["call"] == "liver"):
            continue
        own = p.labels[boxes[k]] == k
        part = split_part(own, under[boxes[k]], liver_kind, p.um_per_px, land[k])
        if part is None:
            continue
        parts[k] = np.zeros(p.labels.shape, bool)
        parts[k][boxes[k]] = part
        share = float(part.sum() / own.sum())
        code = under[boxes[k]]
        by_rule = own & ~part & ~((code >= 2) & (code % 2 == 0))  # left the liver without landing on other tissue
        v["split_rule_mm2"] = float(by_rule.sum() * mm2)
        v["how"] += (f"; split by landing: liver part {share:.2f} (pixels on reference liver; glass and off-grid "
                     f"pixels by the nearest pixel on reference tissue; parts under {SPLIT_MIN_MM2:g} mm2, then parts "
                     f"narrower than {SPLIT_WIDTH_UM:g} um, joined to the other class)")
        v["liver_part"] = share
    for k in undecided:
        s, width = land[k], piece[k]["width_um"]
        line = width < LINE_UM and (piece[k]["length_um"] or 0.0) >= LINE_RATIO * width
        if piece[k]["call"] is None and s["liver_share"] >= MIXED and s["other_share"] < MIXED and not line:
            piece[k].update(call="liver", decided="partial landing",
                            how=f"lands {s['liver_share']:.2f} on reference liver (from {MIXED:g}) and "
                                f"{s['other_share']:.2f} on reference tissue that is not liver (under {MIXED:g}), the "
                                f"rest on glass or off the reference: liver; lands {shares_text(s)}")
    small = [k for k in undecided if piece[k]["call"] is None and land[k]["px"] * mm2 < SMALL_MM2]
    on_other = [k for k in small if land[k]["other_share"] >= MIXED]
    for k in on_other:
        piece[k].update(call="not liver", decided="small on other tissue",
                        how=f"under {SMALL_MM2:g} mm2 and lands {land[k]['other_share']:.2f} on reference tissue that "
                            f"is not liver (from {MIXED:g}): not liver; lands {shares_text(land[k])}")
    small = [k for k in small if k not in on_other]
    near = nearest_calls(p.labels, {k: v["call"] for k, v in piece.items() if v["call"] and k not in outside
                                    and k not in lines and k not in on_other}, small, p.um_per_px, parts)
    for k, (call, j, distance) in near.items():
        source = f"piece {j} ({piece[j]['decided']}{', its nearest part' if j in parts else ''}) {distance:.0f} um away"
        glass = land[k]["glass_share"] + land[k]["off_share"]
        if land[k]["px"] * mm2 >= CARD_MM2 and glass >= ON_GLASS:
            piece[k].update(call="unmatched", decided="open on glass", near_piece=j, near_um=distance, proposal=call,
                            how=f"{CARD_MM2:g} mm2 or more and {glass:.2f} on glass or off the reference (from "
                                f"{ON_GLASS:g}): unmatched; the nearest decided piece, {source}, is {call}; lands "
                                f"{shares_text(land[k])}")
            continue
        piece[k].update(call=call, decided="nearest piece", near_piece=j, near_um=distance,
                        how=f"under {SMALL_MM2:g} mm2, takes the call {call} of {source}; lands {shares_text(land[k])}")
    for k in ids:
        if piece[k]["call"] is None:
            if land[k]["px"] * mm2 < SMALL_MM2:
                why = f"under {SMALL_MM2:g} mm2, no decided piece within {NEAR_UM:g} um"
            else:
                liver_best, other_best = best.get(((k,), "liver"), (0.0, ())), best.get(((k,), "not liver"), (0.0, ()))
                left_out = "".join(f"; no {kind} candidate: lands {share:.2f} on reference "
                                   f"{'liver' if kind == 'not liver' else 'tissue that is not liver'} (from {MIXED:g})"
                                   for kind, share in barred(land, (k,)).items())
                why = (f"no shape match (best liver {liver_best[0]:.3f} on {joined(liver_best[1]) or '-'}, best not "
                       f"liver {other_best[0]:.3f} on {joined(other_best[1]) or '-'}; pairs under "
                       f"{MATCH_DICE - MATCH_MARGIN:g} by area not computed{left_out}){piece[k].get('fits', '')}")
            piece[k].update(call="unmatched", decided="none", how=f"unmatched: {why}; lands {shares_text(land[k])}")
    liver = np.isin(p.labels, [k for k in ids if piece[k]["call"] == "liver" and k not in parts and k not in outside])
    for part in parts.values():
        liver |= part
    beside = near_liver(p.labels, liver, [k for k in ids if piece[k]["decided"] in ("thin", "dark", "line")
                                          and land[k]["px"] * mm2 >= CARD_MM2], p.um_per_px)
    for k, distance in beside.items():
        piece[k].update(call="unmatched", beside_um=distance,
                        how=f"{piece[k]['how']}; {distance:.0f} um from liver (within {NEAR_UM:g}): unmatched, on the "
                            f"sheet")
    open_dark = [k for k in ids if piece[k]["decided"] == "none" and black[k] >= DARK_SHARE]
    close = near_liver(p.labels, liver, open_dark, p.um_per_px)
    for k in open_dark:
        if k not in close:
            piece[k].update(call="not liver", decided="dark",
                            how=f"{piece[k]['how']}; {black[k]:.2f} of its pixels black, brown or not (from "
                                f"{DARK_SHARE:g}), and no liver within {NEAR_UM:g} um: not liver")
    for k in parts:
        piece[k]["call"] = "mixed"
    return piece, rows, sections, parts


def card_reasons(v: dict, s: dict, split: bool, area_mm2: float) -> list[str]:
    """Why a stain piece gets a sheet card (none under CARD_MM2 or after a hand call)."""
    call, decided = v["call"], v["decided"]
    if area_mm2 < CARD_MM2 or decided == "hand call":
        return []
    found = []
    if call == "second section":
        found.append("second section")
    elif call == "unmatched":
        found.append(f"open on glass, proposal {v['proposal']}" if decided == "open on glass"
                     else f"{decided} beside liver" if "beside_um" in v else "unmatched")
    if v.get("unclear"):
        found.append("second section unclear")
    if decided == "shape" and call == "not liver":
        found.append("not liver by shape")
    if call == "not liver" and decided == "overlap" and s["liver_share"] * area_mm2 >= CARD_MM2:
        found.append(f"not liver, {s['liver_share'] * area_mm2:.2f} mm2 on reference liver")
    if call in ("liver", "mixed") and not split and decided in ("overlap", "partial landing") \
            and s["other_share"] * area_mm2 >= CARD_MM2:
        found.append(f"liver kept whole, {s['other_share'] * area_mm2:.2f} mm2 on reference tissue that is not liver")
    if split and v["split_rule_mm2"] >= CARD_MM2:
        found.append(f"split, {v['split_rule_mm2']:.2f} mm2 left the liver by its nearest tissue or by size")
    if v.get("region_cut_mm2", 0.0) >= CARD_MM2:
        found.append(f"region cut, {v['region_cut_mm2']:.2f} mm2 landing on the reference's own liver")
    if v.get("opaque_mm2", 0.0) >= CARD_MM2:
        found.append(f"opaque print part left in the liver, {v['opaque_mm2']:.2f} mm2")
    return found


def apply_decisions(job: dict, piece: dict) -> None:
    """Hand calls on the pieces; ValueError naming the row when it names a piece the slide lacks."""
    for k, row in sorted(job["decisions"].items()):
        if k not in piece:
            raise ValueError(f"--decisions line {row['line']}: {job['stem']} has no piece {k} "
                             f"(pieces 1 to {len(piece)})")
        piece[k].update(call_before=piece[k]["call"], decided="hand call", call=row["call"],
                        how=f"hand call: {row['note']}", hand_note=row["note"])


def classes_of(labels: np.ndarray, calls: dict[int, str], liver: np.ndarray) -> np.ndarray:
    """Per pixel the FILL index of its piece's call, -1 for none; liver pieces off the liver show outside the region."""
    lookup = np.full(int(labels.max()) + 1, -1, np.int8)
    for k, call in calls.items():
        if call in ("liver", "mixed", "outside the region"):
            lookup[k] = FILL.index("outside the region")
        elif call in FILL:
            lookup[k] = FILL.index(call)
    classes = lookup[labels]
    classes[liver] = FILL.index("liver")
    return classes


def panel(rgb: np.ndarray, classes: np.ndarray, labels: np.ndarray, outlines: dict[int, str], um: float,
          title: list[str], flagged: np.ndarray | None = None) -> np.ndarray:
    """A slide at SHEET_UM per px, pieces filled by class, outlined ones and flagged parts in colour, numbered."""
    from PIL import Image, ImageDraw, ImageFont
    from scipy import ndimage

    factor = um / SHEET_UM
    size = (max(1, round(rgb.shape[1] * factor)), max(1, round(rgb.shape[0] * factor)))
    image = np.asarray(Image.fromarray(np.ascontiguousarray(rgb[..., :3])).resize(size, Image.BOX)).astype(np.float32)
    small_labels = np.asarray(Image.fromarray(labels.astype(np.int32)).resize(size, Image.NEAREST))
    small_classes = np.asarray(Image.fromarray(classes.astype(np.int32)).resize(size, Image.NEAREST))
    for index, name in enumerate(FILL):
        where = small_classes == index
        image[where] = image[where] * (1 - ALPHA) + np.array(COLOURS[name], np.float32) * ALPHA
    for k, name in outlines.items():
        own = small_labels == k
        rim = own & ~ndimage.binary_erosion(own, iterations=2)
        image[rim] = COLOURS[name]
    if flagged is not None and flagged.any():
        own = np.asarray(Image.fromarray(flagged.astype(np.uint8)).resize(size, Image.NEAREST)) > 0
        image[own & ~ndimage.binary_erosion(own, iterations=2)] = COLOURS["flagged part"]
    font = ImageFont.load_default(size=16)
    head = 22 * len(title) + 6
    out = Image.new("RGB", (max(size[0], 420), size[1] + head), "white")
    out.paste(Image.fromarray(image.astype(np.uint8)), (0, head))
    draw = ImageDraw.Draw(out)
    for i, line in enumerate(title):
        draw.text((4, 3 + 22 * i), line, fill="black", font=font)
    ids = [k for k in np.unique(small_labels) if k > 0]
    for k, (r, c) in zip(ids, ndimage.center_of_mass(small_labels > 0, small_labels, ids), strict=True):
        text = str(int(k))
        x, y = int(c), int(r) + head
        box = draw.textbbox((x, y), text, font=font, anchor="mm")
        draw.rectangle(box, fill="white")
        draw.text((x, y), text, fill="black", font=font, anchor="mm")
    return np.asarray(out)


def compose(panels: list[np.ndarray], title: str) -> Image.Image:
    """Panels in rows of three under a title and a colour legend."""
    from PIL import Image, ImageDraw, ImageFont

    font = ImageFont.load_default(size=18)
    gap, columns = 16, 3
    rows = [panels[i: i + columns] for i in range(0, len(panels), columns)]
    widths = [sum(p.shape[1] for p in row) + gap * (len(row) - 1) for row in rows]
    heights = [max(p.shape[0] for p in row) for row in rows]
    head = 64
    names = (*FILL, "unmatched", "mixed", "flagged part")
    legend = sum(44 + int(font.getlength(n if n in FILL else f"{n} (outline)")) for n in names)
    sheet = Image.new("RGB", (max(widths + [legend]) + 2 * gap, sum(heights) + gap * (len(rows) + 1) + head), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((gap, 6), title, fill="black", font=font)
    x = gap
    for name in names:
        filled = name in FILL
        draw.rectangle((x, 36, x + 18, 54), fill=COLOURS[name] if filled else "white",
                       outline=COLOURS[name], width=1 if filled else 3)
        label = f"{name} (outline)" if not filled else name
        draw.text((x + 24, 36), label, fill="black", font=font)
        x += 24 + int(draw.textlength(label, font=font)) + 20
    y = head
    for row, height in zip(rows, heights, strict=True):
        x = gap
        for p in row:
            sheet.paste(Image.fromarray(p), (x, y))
            x += p.shape[1] + gap
        y += height + gap
    return sheet


def card(job: dict, slide: str, piece, card_mm2: float, reason: str, how: str, **extra) -> dict:
    """One sheet card."""
    return {"block": job["block"], "slide": slide, "piece": piece, "card_mm2": round(card_mm2, 4), "reason": reason,
            **extra, "how": how}


def reference_rgb(reference: LiverMask, path: Path) -> np.ndarray:
    """The reference slide's RGB pixels on its mask level."""
    from slideviz.io.reader import open_slide

    _, levels = open_slide(path)
    return np.asarray(levels[int(reference.meta["level"])][..., :3].compute(scheduler="synchronous"))


def checked_reference(full: LiverMask, region_path: str, stem: str) -> tuple[LiverMask, list[int], list[int]]:
    """The reference without its pieces outside its own region and its uncalled pieces; both id lists."""
    reference, foreign = full, []
    if region_path:
        reference, foreign = own_part(full, read_liver(Path(region_path), slide=stem), Path(region_path).name)
    reference, uncalled = called_part(reference)
    return reference, foreign, uncalled


def reference_check(job: dict) -> dict:
    """A block's reference: a sheet card per flagged part of its liver pieces; with --sheets its panel."""
    full = read_liver(Path(job["mask"]), slide=job["stem"])
    rgb = reference_rgb(full, Path(job["slide"]))
    reference, foreign, uncalled = checked_reference(full, job["region"], job["stem"])
    flag_rows, flags = reference_flags(reference, rgb)
    um = float(full.meta["um_per_px"])
    sheet = [card(job, job["stem"], r["piece"], r["area_mm2"], f"reference piece holds non-liver ({r['kind']})",
                  f"{r['how']}; flagged part {r['flag']}, {r['area_mm2']:.3f} mm2 of reference liver piece "
                  f"{r['piece']}; "
                  f"the reference call stands, each stain piece lists its liver landing on flagged parts",
                  call="liver (reference)", box=r["box"]) for r in flag_rows]
    image = None
    if job["sheets"]:
        classes = np.where(full.liver, FILL.index("liver"),
                           np.where(full.pieces > 0, FILL.index("not liver"), -1)).astype(np.int8)
        liver_mm2 = float(full.liver.sum()) * um**2 / 1e6
        title = [f"{job['stem']} (reference)", f"liver {liver_mm2:.1f} mm2, {len(full.meta['pieces'])} pieces"]
        if foreign:
            classes[np.isin(full.pieces, foreign)] = FILL.index("outside the region")
            title[1] += f", {len(foreign)} outside its region left out"
        if flag_rows:
            title.append(f"flagged: {', '.join(str(r['piece']) + ' ' + r['kind'] for r in flag_rows)}")
        image = panel(rgb, classes, full.pieces, dict.fromkeys(uncalled, "unmatched"), um, title, flags > 0)
    return {"slide": job["stem"], "block": job["block"], "kind": "reference", "panel": image, "sheet": sheet,
            "flags": len(flag_rows)}


def call_slide(job: dict) -> dict:
    """One stain slide: pieces, landing, overlap, shape, sections, split, small pieces, region, hand calls; mask."""
    start = time.time()
    stem = job["stem"]
    registration = Registration.model_validate(job["registration"])
    p = slide_pieces(Path(job["slide"]), STAIN_RULE, keep_rgb=True)
    if list(registration.slide_shape_rc) != list(p.level0_shape):
        raise ValueError(f"registration fitted on level 0 {registration.slide_shape_rc}, the slide's is "
                         f"{list(p.level0_shape)}")
    full = read_liver(Path(job["mask"]), slide=job["reference"])
    reference_to_level0 = check_reference(full, Path(job["reference_slide"]))
    reference, foreign, uncalled = checked_reference(full, job["reference_region"], job["reference"])
    matrix = np.array(registration.matrix, float)
    land, under = landing(reference, reference_to_level0, p, matrix)
    info = reference_info(reference)
    ids = [e["id"] for e in p.info["pieces"]]
    region, kept = None, {}
    if job["region"]:
        region = read_liver(Path(job["region"]), slide=stem)
        if not np.array_equal(region.pieces, p.labels):
            raise ValueError(f"region {Path(job['region']).name} was made on other pieces than the slide's")
        counts = np.bincount(p.labels[region.liver], minlength=len(ids) + 1)
        kept = {k: float(counts[k] / max(1, land[k]["px"])) for k in ids}
    outside = {k for k, share in kept.items() if share <= 1 - REGION_CALL}
    piece, match_rows, _, parts = calls_of(p, reference, land, info, outside, under)
    apply_decisions(job, piece)
    liver = np.isin(p.labels, [k for k in ids if piece[k]["call"] == "liver"])
    split_ids = {k for k in parts if piece[k]["call"] == "mixed"}  # a hand call on a split piece sets the whole piece
    for k in split_ids:
        liver |= parts[k]
    mm2 = p.um_per_px**2 / 1e6
    if region is not None:
        own_liver = reference.liver
        if job["reference_region"]:
            own_liver = own_liver & read_liver(Path(job["reference_region"]), slide=job["reference"]).liver
        on_own = sampled(own_liver.astype(np.uint8), reference_to_level0, p, matrix, 0) > 0
        cut_from = liver | np.isin(p.labels, [k for k in ids if piece[k]["decided"] == "region"])
        cut = np.bincount(p.labels[cut_from & ~region.liver & on_own], minlength=len(ids) + 1)
        for k in ids:
            share = kept[k]
            piece[k]["region_share"] = share
            if cut[k]:
                piece[k]["region_cut_mm2"] = float(cut[k] * mm2)
            if piece[k]["call"] == "liver" and share < REGION_CALL:
                piece[k].update(call="not liver" if share <= 1 - REGION_CALL else "mixed", region_cut=True)
                piece[k]["how"] += f"; the region keeps {share:.3f} of it"
        liver &= region.liver
    boxes = windows(p.labels, 0)
    opaque = np.zeros(p.labels.shape, bool)
    for k in ids:
        own = liver[boxes[k]] & (p.labels[boxes[k]] == k)
        part = print_parts(own, p.rgb[boxes[k]], p.um_per_px) if own.sum() * mm2 >= CARD_MM2 else None
        if part is not None and part.any():
            opaque[boxes[k]] |= part
            piece[k]["opaque_mm2"] = float(part.sum() * mm2)
    flag_rows, flags = reference_flags(reference, reference_rgb(full, Path(job["reference_slide"])))
    if flag_rows:
        on_flag = sampled(flags, reference_to_level0, p, matrix, 0)
        kind_of = {r["flag"]: f"{r['kind']} of reference piece {r['piece']}" for r in flag_rows}
        hit = liver & (on_flag > 0)
        counts = np.bincount(p.labels[hit], minlength=len(ids) + 1)
        for k in ids:
            if counts[k]:
                kinds = sorted({kind_of[int(f)] for f in np.unique(on_flag[hit & (p.labels == k)])})
                piece[k]["on_flagged"] = (float(counts[k] * mm2), "; ".join(kinds))
    entries, piece_rows, sheet_rows, left_out = [], [], [], []
    for e in p.info["pieces"]:
        k, v, s = e["id"], piece[e["id"]], land[e["id"]]
        split = k in split_ids
        extra = {key: (round(float(v[key]), 4) if isinstance(v.get(key), float) else v.get(key))
                 for key in ("decided", "references", "dice", "angle_deg", "other_dice", "near_piece", "near_um",
                             "proposal", "beside_um", "region_share", "region_cut_mm2", "split_rule_mm2", "opaque_mm2",
                             "unclear", "call_before", "hand_note")
                 if v.get(key) not in (None, "", [])}
        if v.get("on_flagged"):
            extra["on_flagged_mm2"] = round(v["on_flagged"][0], 4)
            extra["on_flagged"] = v["on_flagged"][1]
        entries.append({"id": int(k), "area_mm2": round(e["area_mm2"], 6), "crumbs_mm2": round(e["crumbs_mm2"], 6),
                        "call": v["call"], "how": v["how"],
                        **{key: round(s[key], 4) for key in ("liver_share", "other_share", "glass_share",
                                                             "off_share")},
                        "width_um": round(v["width_um"], 1), "dark_share": round(v["dark_share"], 4),
                        **({"length_um": round(v["length_um"], 1)} if v["length_um"] else {}),
                        **({"liver_part": round(v["liver_part"], 4)} if split else {}),
                        **({"mixed_landing": True} if v["mixed"] else {}),
                        **({"crumb_bit": True} if e.get("crumb_bit") else {}), **extra})
        piece_rows.append({"block": job["block"], "slide": stem, "reference": job["reference"], "piece": k,
                           "area_mm2": round(e["area_mm2"], 4), "area_with_crumbs_mm2": round(s["px"] * mm2, 4),
                           "crumbs_mm2": round(e["crumbs_mm2"], 4),
                           **{key: round(s[key], 4) for key in ("liver_share", "other_share", "glass_share",
                                                                "off_share")},
                           "call": v["call"], "decided": v["decided"], "mixed_landing": v["mixed"],
                           "liver_part": round(v["liver_part"], 4) if split else "",
                           "width_um": round(v["width_um"], 1),
                           "length_um": round(v["length_um"], 1) if v["length_um"] else "",
                           "dark_share": round(v["dark_share"], 4),
                           "reference_pieces": joined(v.get("references", [])),
                           "dice": round(v["dice"], 4) if "dice" in v else "",
                           "near_piece": v.get("near_piece", ""),
                           "near_um": round(v["near_um"], 1) if "near_um" in v else "",
                           "beside_um": round(v["beside_um"], 1) if "beside_um" in v else "",
                           "region_share": round(v["region_share"], 4) if "region_share" in v else "",
                           "proposal": v.get("proposal", ""),
                           "region_cut_mm2": round(v["region_cut_mm2"], 4) if "region_cut_mm2" in v else "",
                           "split_rule_mm2": round(v["split_rule_mm2"], 4) if split else "",
                           "opaque_mm2": round(v["opaque_mm2"], 4) if "opaque_mm2" in v else "",
                           "on_flagged_mm2": round(v["on_flagged"][0], 4) if v.get("on_flagged") else "",
                           "how": v["how"]})
        reasons = card_reasons(v, s, split, s["px"] * mm2)
        if reasons:
            sheet_rows.append(card(job, stem, k, s["px"] * mm2, "; ".join(reasons), v["how"], call=v["call"],
                                   proposal=v.get("proposal", ""), liver_share=round(s["liver_share"], 4),
                                   other_share=round(s["other_share"], 4)))
        elif s["px"] * mm2 < CARD_MM2 and v["call"] != "liver" \
                and v["decided"] not in ("overlap", "small on other tissue"):
            left_out.append(s["px"] * mm2)
    for row in match_rows:
        row.update(block=job["block"], slide=stem, reference=job["reference"])
    parents = {"reference_liver": sha256(Path(job["mask"])), "sidecar": job["sidecar_sha256"]}
    if region is not None:
        parents["region"] = sha256(Path(job["region"]))
    if job["reference_region"]:
        parents["reference_region"] = sha256(Path(job["reference_region"]))
    meta = {"slide": stem, "level": int(p.level), "um_per_px": float(p.um_per_px),
            "level0_shape": [int(v) for v in p.level0_shape], "rule": asdict(STAIN_RULE), "pieces": entries,
            "free_crumbs_mm2": round(float(p.info["free_crumbs_mm2"]), 6), "writer": WRITER, "code": job["code"],
            "written": now(), "parents": parents, "reference": job["reference"],
            "registration": {"sidecar": Path(job["sidecar"]).name, "matrix": job["registration"]["matrix"],
                             "registered": job["registration"].get("registered"),
                             "code": job["registration"].get("code"), "field": "not used"},
            "settings": SETTINGS,
            "source": {"sidecar": job["sidecar"], "reference_mask": job["mask"], "region": job["region"] or None,
                       "decisions": job["decisions_file"]}}
    if job["reference_region"]:
        meta["source"]["reference_region"] = job["reference_region"]
        meta["reference_left_out"] = foreign
    if uncalled:
        meta["reference_uncalled"] = uncalled
    calls = [piece[k]["call"] for k in ids]
    tissue_mm2 = float((p.labels > 0).sum() * mm2)
    liver_mm2 = float(liver.sum() * mm2)
    reference_mm2 = float(reference.liver.sum()) * float(reference.meta["um_per_px"]) ** 2 / 1e6
    on_liver_mm2 = float((liver & (under >= 2) & (under % 2 == 1)).sum() * mm2)
    row = {"block": job["block"], "slide": stem, "reference": job["reference"], "level": int(p.level),
           "um_per_px": round(p.um_per_px, 4), "pieces": len(ids), **{c: calls.count(c) for c in (*CALLS, "mixed")},
           "flagged_mixed": sum(piece[k]["mixed"] for k in ids),
           "by_overlap": sum(piece[k]["decided"] == "overlap" for k in ids),
           "by_shape": sum(piece[k]["decided"] == "shape" for k in ids),
           "by_nearest": sum(piece[k]["decided"] == "nearest piece" for k in ids),
           "by_region": sum(piece[k]["decided"] == "region" for k in ids),
           "by_thin": sum(piece[k]["decided"] == "thin" for k in ids),
           "by_line": sum(piece[k]["decided"] == "line" for k in ids),
           "by_dark": sum(piece[k]["decided"] == "dark" for k in ids),
           "by_other": sum(piece[k]["decided"] == "small on other tissue" for k in ids),
           "by_partial": sum(piece[k]["decided"] == "partial landing" for k in ids),
           "beside_liver": sum("beside_um" in piece[k] and piece[k]["call"] == "unmatched" for k in ids),
           "split": len(split_ids),
           "by_hand": sum(piece[k]["decided"] == "hand call" for k in ids),
           "tissue_mm2": round(tissue_mm2, 3), "liver_mm2": round(liver_mm2, 3),
           "no_liver": liver_mm2 == 0,
           # in-place Dice of the slide's liver and the reference's liver under the matrix, information only
           "liver_dice": round(2 * on_liver_mm2 / (liver_mm2 + reference_mm2), 4) if liver_mm2 + reference_mm2 else 0,
           "free_crumbs_mm2": round(float(p.info["free_crumbs_mm2"]), 3),
           "free_crumbs_share": round(float(p.info["free_crumbs_mm2"]) / max(1e-9, tissue_mm2
                                                                            + p.info["free_crumbs_mm2"]), 4)}
    row.update(left_out_small=len(left_out), left_out_small_mm2=round(float(sum(left_out)), 4),
               opaque_mm2=round(float(opaque.sum() * mm2), 3),
               region_cut_on_liver_mm2=round(sum(v.get("region_cut_mm2", 0.0) for v in piece.values()), 3),
               on_flagged_mm2=round(sum(v["on_flagged"][0] for v in piece.values() if v.get("on_flagged")), 3))
    if liver_mm2 == 0:
        sheet_rows.append(card(job, stem, "", tissue_mm2, "no liver on the slide",
                               f"no piece of the {len(ids)} is liver after the calls"))
    if job["reference_region"]:
        row["reference_left_out"] = joined(foreign)
    path = liver_path(Path(job["out"]) / "masks", stem)
    if path.exists():
        row["written"] = f"no: {path.name} exists"
    else:
        row["sha256"] = write_liver(path, LiverMask(liver, p.labels, meta))
        row["written"] = "yes"
    row["seconds"] = round(time.time() - start, 1)
    image = None
    if job["sheets"]:
        outlines = {k: ("unmatched" if piece[k]["call"] == "unmatched" else "mixed") for k in ids
                    if piece[k]["call"] == "unmatched" or piece[k]["mixed"] or k in split_ids}
        counts = (f"liver {row['liver']}, not liver {row['not liver']}, second section {row['second section']}, "
                  f"unmatched {row['unmatched']}, split {row['split']}; liver {row['liver_mm2']:.1f} mm2")
        title = [stem, counts]
        # a split piece shows its liver part as liver and the rest as not liver
        shown = {k: "outside the region" if piece[k].get("region_cut") else "not liver" if k in split_ids
                 else piece[k]["call"] for k in ids}
        image = panel(p.rgb, classes_of(p.labels, shown, liver), p.labels, outlines, p.um_per_px, title, opaque)
    return {"slide": stem, "block": job["block"], "kind": "stain", "row": row, "pieces": piece_rows,
            "matches": match_rows, "sheet": sheet_rows, "panel": image}


def guarded(job: dict) -> dict:
    """Run a job, an exception turned into a failed row."""
    try:
        return (reference_check if job["kind"] == "reference" else call_slide)(job)
    except Exception as error:  # noqa: BLE001, the failure is this slide's, recorded in its row
        return {"slide": job["stem"], "block": job["block"], "kind": job["kind"],
                "row": {"block": job["block"], "slide": job["stem"], "reference": job.get("reference", ""),
                        "written": f"no: {type(error).__name__}: {error}",
                        "traceback": traceback.format_exc().replace("\n", " | ")},
                "pieces": [], "matches": [], "sheet": [], "panel": None}


def read_sidecars(folder: Path) -> dict[str, tuple[Path, dict]]:
    """{stem: (sidecar path, data)} of the slide sidecars in a folder, <stem>.json over <stem>.ome.json."""
    found = {}
    for path in sorted(folder.glob("*.json")):
        stem = path.name.removesuffix(".json").removesuffix(".ome")
        if find_sidecar(folder, stem) != path:
            continue
        data = json.loads(path.read_text())
        if isinstance(data, dict) and "file" in data:
            found[stem] = (path, data)
    return found


def read_decisions(path: Path) -> dict[str, dict[int, dict]]:
    """Hand calls by slide and piece; SystemExit naming a row without slide, piece or known call, or listed twice."""
    header, rows = read_tsv(path)
    missing = [key for key in ("slide", "piece", "call", "note") if key not in header]
    if missing:
        raise SystemExit(f"--decisions {path}: no column {', '.join(missing)}")
    found: dict[str, dict[int, dict]] = {}
    for line, row in enumerate(rows, start=2):
        slide, piece, call = (row["slide"] or "").strip(), (row["piece"] or "").strip(), (row["call"] or "").strip()
        if not slide or not piece.isdigit() or int(piece) < 1 or call not in CALLS:
            raise SystemExit(f"--decisions {path} line {line}: needs a slide, a piece number and a call of "
                             f"{', '.join(CALLS)}; holds {dict(row)}")
        if int(piece) in found.get(slide, {}):
            raise SystemExit(f"--decisions {path} line {line}: {slide} piece {piece} listed twice")
        found.setdefault(slide, {})[int(piece)] = {"call": call, "note": (row["note"] or "").strip(), "line": line}
    return found


def jobs_of(args: argparse.Namespace, run_code: str) -> tuple[list[dict], dict, dict, dict]:
    """Stain jobs (and reference panel jobs with --sheets) by block; skipped and excluded slides; input sha256."""
    slides = args.slides.resolve()
    sidecars = read_sidecars(slides)
    registered = {stem: (path, data) for stem, (path, data) in sidecars.items() if data.get("registration")}
    blocks = {data.get("serial_block") for _, data in registered.values()}
    unknown = sorted(set(args.blocks or []) - blocks)
    if unknown:
        raise SystemExit(f"--blocks: no registered slide in {slides} has serial_block {', '.join(unknown)}")
    decisions = read_decisions(args.decisions) if args.decisions else {}
    masks = [m.resolve() for m in args.masks]
    jobs, skipped, excluded, inputs, references = [], {}, {}, {}, {}
    for stem, (path, data) in sorted(registered.items(), key=lambda item: (str(item[1][1].get("serial_block")),
                                                                           item[0])):
        block = str(data.get("serial_block"))
        if args.blocks and block not in args.blocks:
            continue
        if data.get("excluded"):
            excluded[stem] = str(data["excluded"])
            continue
        reference = data["registration"]["reference"]
        if reference not in sidecars:
            skipped[stem] = f"no sidecar of its reference {reference} in {slides}"
            continue
        try:
            mask = find_liver(masks, reference)
        except ValueError as error:
            raise SystemExit(str(error)) from error
        if mask is None:
            skipped[stem] = f"its reference {reference} has no mask in {', '.join(str(m) for m in masks)}"
            continue
        region = find_liver([args.within.resolve()], stem, REGION_SUFFIX) if args.within else None
        if args.within and region is None:
            skipped[stem] = f"no region file in {args.within.resolve()}"
            continue
        own = find_liver([args.within.resolve()], reference, REGION_SUFFIX) if args.within else None
        if args.within and own is None:
            skipped[stem] = f"no region file of its reference {reference} in {args.within.resolve()}"
            continue
        slide = (slides / data["file"]).resolve()
        reference_slide = (slides / sidecars[reference][1]["file"]).resolve()
        lacking = [str(s) for s in (slide, reference_slide) if not s.exists()]
        if lacking:
            skipped[stem] = f"slide file missing: {', '.join(lacking)}"
            continue
        if liver_path(args.out.resolve() / "masks", stem).exists():
            skipped[stem] = f"stopped: {stem}_liver.npz exists in {args.out.resolve() / 'masks'}"
            continue
        inputs[str(path)] = sha256(path)
        inputs[str(mask)] = sha256(mask)
        if region:
            inputs[str(region)] = sha256(region)
        if own:
            inputs[str(own)] = sha256(own)
        if block not in references:
            references[block] = reference
            jobs.append({"kind": "reference", "stem": reference, "block": block, "slide": str(reference_slide),
                         "mask": str(mask), "region": str(own) if own else "", "sheets": args.sheets})
        jobs.append({"kind": "stain", "stem": stem, "block": block, "slide": str(slide), "sidecar": str(path),
                     "sidecar_sha256": inputs[str(path)], "registration": data["registration"],
                     "reference": reference, "reference_slide": str(reference_slide), "mask": str(mask),
                     "region": str(region) if region else "", "reference_region": str(own) if own else "",
                     "decisions": decisions.get(stem, {}),
                     "decisions_file": str(args.decisions.resolve()) if args.decisions else None,
                     "out": str(args.out.resolve()), "code": run_code, "sheets": args.sheets})
    called = {job["stem"] for job in jobs if job["kind"] == "stain"}
    unused = {slide: "not called in this run" for slide in decisions if slide not in called}
    if args.decisions:
        inputs[str(args.decisions.resolve())] = sha256(args.decisions)
    return jobs, skipped, excluded, {"inputs": inputs, "decisions_unused": unused}


def table_name(out: Path, name: str, started: str) -> str:
    """A table's name, carrying the run's start time when an earlier run's table is in the folder."""
    if any((out / f"{name}{suffix}").exists() for suffix in (".tsv", ".json")):
        return f"{name}_{started.replace(':', '').replace('-', '')[:15]}"
    return name


def main() -> None:
    """Call the liver pieces of every registered stain slide in --slides."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--slides", type=Path, required=True, help="registered sidecar copies beside their slides")
    parser.add_argument("--masks", type=Path, action="append", required=True,
                        help="a folder of reference <stem>_liver.npz; repeat for more folders")
    parser.add_argument("--out", type=Path, required=True, help="output folder")
    parser.add_argument("--within", type=Path, help="a folder of <stem>_region.npz cutting each stain's liver")
    parser.add_argument("--decisions", type=Path, help="hand calls: tab-separated, columns slide, piece, call, note")
    parser.add_argument("--blocks", nargs="+", help="only these serial_block values")
    parser.add_argument("--workers", type=int, default=workers(),
                        help="slides called at once (default: from the cores and free memory)")
    parser.add_argument("--sheets", action="store_true", help="write one picture per block")
    args = parser.parse_args()
    started = now()
    for folder in (args.slides, *args.masks, *([args.within] if args.within else [])):
        if not folder.is_dir():
            raise SystemExit(f"no folder {folder}")
    run_code = code_version(Path(__file__))
    print(f"liver_call {Path(__file__).resolve()}, slideviz from {Path(slideviz.__file__).resolve()}, "
          f"code {run_code}", flush=True)
    jobs, skipped, excluded, extra = jobs_of(args, run_code)
    out = args.out.resolve()
    (out / "masks").mkdir(parents=True, exist_ok=True)
    if args.sheets:
        (out / "sheets").mkdir(exist_ok=True)
    names = {name: table_name(out, name, started) for name in ("liver_call", "matches", "sheet")}
    for stem, why in {**skipped, **excluded}.items():
        print(f"{stem}: skipped, {why}", flush=True)
    for stem, why in extra["decisions_unused"].items():
        print(f"--decisions rows of {stem}: {why}", flush=True)
    rows, pieces, matches, sheet = [], [], [], []
    reference_failed: dict[str, str] = {}
    block_panels: dict[str, list] = {}

    def flush(block: str) -> None:
        """Write the sheet of one block from its panels, reference first."""
        found = block_panels.pop(block, [])
        if found:
            images = [r["panel"] for r in found if r["kind"] == "reference"] + \
                     [r["panel"] for r in found if r["kind"] == "stain"]
            compose(images, f"{block}: liver call under the accepted registration").save(
                out / "sheets" / f"{block}.png")

    with ProcessPoolExecutor(max(1, args.workers), mp_context=get_context("spawn")) as pool:
        for result in pool.map(guarded, jobs):
            if args.sheets and block_panels and result["block"] not in block_panels:
                flush(next(iter(block_panels)))
            if result["panel"] is not None:
                block_panels.setdefault(result["block"], []).append(result)
            if result["kind"] == "reference":
                sheet += result["sheet"]
                if "row" in result:
                    reference_failed[result["slide"]] = result["row"]["written"]
                    print(f"{result['slide']}: reference check {result['row']['written']}", flush=True)
                continue
            row = result["row"]
            rows.append(row)
            pieces += result["pieces"]
            matches += result["matches"]
            sheet += result["sheet"]
            if row["written"] == "yes":
                print(f"{row['slide']}: liver {row['liver']}, not liver {row['not liver']}, second section "
                      f"{row['second section']}, unmatched {row['unmatched']}, mixed {row['flagged_mixed']}; "
                      f"liver {row['liver_mm2']} mm2 ({row['seconds']} s)", flush=True)
            else:
                print(f"{row['slide']}: {row['written']}", flush=True)
    for block in list(block_panels):
        flush(block)
    for name, table in (("liver_call", pieces), ("matches", matches), ("sheet", sheet)):
        write_tsv(out / f"{names[name]}.tsv", table)
    failed = {r["slide"]: r["written"] for r in rows if r["written"] != "yes"}
    failed.update({stem: why for stem, why in skipped.items() if why.startswith(("stopped", "slide file missing"))})
    failed.update({f"{stem} (reference)": why for stem, why in reference_failed.items()})
    record = {"started": started, "finished": now(), "host": socket.gethostname(), "command": sys.argv,
              "code": run_code, "script": str(Path(__file__).resolve()),
              "slideviz": str(Path(slideviz.__file__).resolve()), "settings": SETTINGS,
              "slides_folder": str(args.slides.resolve()), "masks": [str(m.resolve()) for m in args.masks],
              "within": str(args.within.resolve()) if args.within else None,
              "decisions": str(args.decisions.resolve()) if args.decisions else None, "out": str(out),
              "blocks": args.blocks, **extra, "skipped": skipped, "excluded": excluded, "failed": failed,
              "counts": {"slides": len(rows), "written": sum(r["written"] == "yes" for r in rows),
                         "pieces": len(pieces), **{c: sum(p["call"] == c for p in pieces) for c in (*CALLS, "mixed")},
                         "flagged_mixed": sum(bool(p["mixed_landing"]) for p in pieces),
                         "split": sum(p["liver_part"] != "" for p in pieces),
                         **{f"by_{d}": sum(p["decided"] == d for p in pieces) for d in ("thin", "line", "dark")},
                         "by_other": sum(p["decided"] == "small on other tissue" for p in pieces),
                         "beside_liver": sum(p["beside_um"] != "" and p["call"] == "unmatched" for p in pieces),
                         "sheet_rows": len(sheet),
                         "left_out_small": sum(r.get("left_out_small", 0) for r in rows),
                         "left_out_small_mm2": round(sum(r.get("left_out_small_mm2", 0.0) for r in rows), 3),
                         "free_crumbs_mm2": round(sum(r.get("free_crumbs_mm2", 0.0) for r in rows), 3),
                         "region_cut_on_liver_mm2": round(sum(r.get("region_cut_on_liver_mm2", 0.0) for r in rows), 3)},
              "no_liver": [r["slide"] for r in rows if r.get("no_liver")],
              "slides": rows}
    (out / f"{names['liver_call']}.json").write_text(json.dumps(record, indent=1) + "\n")
    print(f"{len(rows)} stain slides, {record['counts']['written']} written, {len(failed)} without a file, "
          f"{len(skipped)} skipped, {len(sheet)} rows on the sheet; record in {out}", flush=True)
    for stem, why in failed.items():
        print(f"  {stem}: {why}")
    if failed or not rows:
        sys.exit(1)


if __name__ == "__main__":
    main()
