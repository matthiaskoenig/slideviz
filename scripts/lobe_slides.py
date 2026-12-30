"""Cut every whole slide of a set into its liver lobes: one .crop slide per lobe, and sheets to name the lobes from.

    uv run python scripts/lobe_slides.py --slides <folder of <dose>mg_<animal>_all_<stain> slides> --out <folder>

For slides holding several lobes of one animal (Jena: four per slide). Per slide, on the coarsest level at most WORK_UM
per px: tissue pieces (pieces under MIN_PIECE_MM2 dropped) and a split into quadrants, each piece to the quadrant of its
centre, the split lines through the widest empty band in the middle half of the tissue. Per animal, every slide's
tissue mask is fitted onto every other's (turns of TURNS plus or minus SPREAD_DEG in STEP_DEG steps, the shift within
SHIFT_UM with the largest overlap); the reference is the slide whose fits of the others have the highest median IoU and
keeps its quadrants; every other piece takes the reference lobe it overlaps most after the fit, else the nearest. The
reference's lobes are named l1 (largest) to l4 (smallest) until the lab names them. Per slide and lobe:
<dose>mg_<animal>_l<k>_<stain>.crop in --out, the box around the lobe's pieces plus MARGIN_UM in the slide's level-0
pixels (slideviz.io.crop), so the pipeline runs on each lobe as a slide of its own. lobes.tsv: per slide and lobe the
box, pieces, mm2, the share of other lobes' tissue inside the box, the reference, the fit's turn and IoU, and off (the
largest difference of the slide's lobe area fractions from its animal's median; above OFF the split needs a look).
sheet_<dose>mg.png: per animal (rows) and stain (columns) each slide with its lobes tinted and labelled, for the lab to
name l1 to l4.
"""

from __future__ import annotations

import argparse
import csv
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import fft, ndimage

from slideviz.analysis.tissue import mask_from_level
from slideviz.io.crop import SUFFIX, write_crop
from slideviz.io.reader import open_slide, slide_paths, slide_stem
from slideviz.resources import workers
from slideviz.run import NAME

WORK_UM = 20.0
MIN_PIECE_MM2 = 0.05
PLACES = ("TL", "TR", "BL", "BR")
TURNS = (0, 90, 180, 270)  # the Leica .scn H&E scans lie a quarter turn from the .ndpi scans
SPREAD_DEG, STEP_DEG = 30, 2
SHIFT_UM = 1000.0
OFF = 0.10
MARGIN_UM = 200.0
TINT = {"l1": (230, 159, 0), "l2": (86, 180, 233), "l3": (0, 158, 115), "l4": (204, 121, 167)}  # Okabe-Ito
THUMB, LEFT, HEAD, GAP = 360, 120, 40, 8
ORDER = ["he", "cyp2e1", "gs", "hmgb1", "cyp3a4", "cyp1a2", "cyp2d6"]
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def split_at(profile: np.ndarray) -> tuple[int, int]:
    """Middle and width (px) of the widest empty run in the middle half of a tissue profile, else its emptiest place."""
    filled = np.flatnonzero(profile > 0)
    lo, hi = filled[0], filled[-1]
    a, b = lo + (hi - lo) // 4, hi - (hi - lo) // 4
    empty = profile[a:b + 1] == 0
    best, start = (0, 0), None
    for i, e in enumerate(np.append(empty, False)):
        if e and start is None:
            start = i
        elif not e and start is not None:
            if i - start > best[1]:
                best = (a + (start + i) // 2, i - start)
            start = None
    if best[1] == 0:
        return a + int(np.argmin(profile[a:b + 1])), 0
    return best


def piece_map(path: Path) -> dict:
    """Work level, its um per px, level-0 size and um per px, piece labels, each piece's quadrant and mm2."""
    info, levels = open_slide(path)
    um = info.pixel_size_um
    k = max(i for i in range(len(levels)) if um * levels[0].shape[1] / levels[i].shape[1] <= WORK_UM)
    level = np.asarray(levels[k][..., :3].compute(num_workers=4)).astype(np.uint8)
    px_um = um * levels[0].shape[1] / level.shape[1]
    labels, n = ndimage.label(mask_from_level(level))
    sizes = ndimage.sum(labels > 0, labels, range(1, n + 1)) * (px_um / 1000) ** 2
    ids = [i + 1 for i in range(n) if sizes[i] >= MIN_PIECE_MM2]
    labels = np.where(np.isin(labels, ids), labels, 0)
    col, _ = split_at((labels > 0).sum(axis=0))
    row, _ = split_at((labels > 0).sum(axis=1))
    centres = ndimage.center_of_mass(labels > 0, labels, ids)
    quadrant = {p: ("T" if r < row else "B") + ("L" if c < col else "R")
                for p, (r, c) in zip(ids, centres, strict=True)}
    return {"path": path, "level": level, "px_um": px_um, "um": um, "shape0": levels[0].shape[:2], "labels": labels,
            "lobe": quadrant, "mm2": {p: float(sizes[p - 1]) for p in ids}}


def lobe_image(slide: dict, order: tuple) -> np.ndarray:
    """Lobe index per pixel (0 glass, 1 to 4 in `order`) at the slide's own level."""
    lut = np.zeros(slide["labels"].max() + 1, np.uint8)
    for p, q in slide["lobe"].items():
        lut[p] = order.index(q) + 1
    return lut[slide["labels"]]


def resample(image: np.ndarray, px_um: float) -> np.ndarray:
    """Nearest-pixel copy of an image at exactly WORK_UM per px."""
    rows = np.minimum(((np.arange(round(image.shape[0] * px_um / WORK_UM)) + 0.5) * WORK_UM / px_um).astype(int),
                      image.shape[0] - 1)
    cols = np.minimum(((np.arange(round(image.shape[1] * px_um / WORK_UM)) + 0.5) * WORK_UM / px_um).astype(int),
                      image.shape[1] - 1)
    return image[np.ix_(rows, cols)]


def turn_matrix(deg: float) -> np.ndarray:
    """Rotation of (row, col) coordinates by deg."""
    a = np.deg2rad(deg)
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def warp(mask: np.ndarray, centre: np.ndarray, deg: float, at: np.ndarray, size: int) -> np.ndarray:
    """Mask turned by deg about its centre, the centre placed at `at` on a size x size canvas."""
    back = turn_matrix(deg).T
    moved = ndimage.affine_transform(mask.astype(np.float32), back, offset=centre - back @ at,
                                     output_shape=(size, size), order=1)
    return moved > 0.5


def fit(ref: np.ndarray, mov: np.ndarray, reach: int) -> dict:
    """Turn, shift (px) and IoU of the best rigid fit of a WORK_UM mask onto the reference's."""
    size, w = 2 * reach + 1, round(SHIFT_UM / WORK_UM)
    middle = np.array([reach, reach], float)
    c_ref, c_mov = np.array(ndimage.center_of_mass(ref)), np.array(ndimage.center_of_mass(mov))
    placed = warp(ref, c_ref, 0, middle, size)
    spectrum = fft.rfft2(placed.astype(np.float32), workers=8)
    steps = np.r_[0:w + 1, -w:0]
    best = {"iou": -1.0}
    for base in TURNS:
        for deg in np.arange(base - SPREAD_DEG, base + SPREAD_DEG + 1, STEP_DEG):
            moved = warp(mov, c_mov, deg, middle, size)
            corr = fft.irfft2(spectrum * np.conj(fft.rfft2(moved.astype(np.float32), workers=8)), s=(size, size),
                              workers=8)
            window = corr[np.ix_(steps % size, steps % size)]
            i, j = np.unravel_index(np.argmax(window), window.shape)
            shift = np.array([steps[i], steps[j]], float)
            moved = warp(mov, c_mov, deg, middle + shift, size)
            inter = float((moved & placed).sum())
            iou = inter / (placed.sum() + moved.sum() - inter)
            if iou > best["iou"]:
                best = {"iou": iou, "deg": int(deg) % 360, "shift": shift}
    return best | {"c_mov": c_mov, "middle": middle, "size": size}


def assign(slide: dict, how: dict, lobes: np.ndarray, distance: list[np.ndarray]) -> dict[int, str]:
    """Each piece of the fitted slide to the reference lobe it overlaps most, else the nearest one."""
    rows, cols = np.nonzero(slide["labels"])
    ids = slide["labels"][rows, cols]
    f = slide["px_um"] / WORK_UM
    q = np.stack([(rows + 0.5) * f - 0.5, (cols + 0.5) * f - 0.5])
    p = turn_matrix(how["deg"]) @ (q - how["c_mov"][:, None]) + (how["middle"] + how["shift"])[:, None]
    p = np.clip(np.rint(p).astype(int), 0, how["size"] - 1)
    hit = lobes[p[0], p[1]]
    out = {}
    for piece in slide["mm2"]:
        sel = ids == piece
        counts = np.bincount(hit[sel], minlength=5)[1:]
        if counts.sum() > 0:
            out[piece] = PLACES[int(np.argmax(counts))]
        else:
            out[piece] = PLACES[int(np.argmin([d[p[0, sel], p[1, sel]].min() for d in distance]))]
    return out


def boxes(slide: dict, names: dict[str, str]) -> dict[str, dict]:
    """Per lobe: the level-0 box around its pieces plus MARGIN_UM, pieces, mm2 and the other lobes' share in the box."""
    labels, f0 = slide["labels"], slide["px_um"] / slide["um"]
    height0, width0 = slide["shape0"]
    margin = MARGIN_UM / slide["px_um"]
    tissue = labels > 0
    out = {}
    for q, name in names.items():
        pieces = [p for p in slide["mm2"] if slide["lobe"][p] == q]
        if not pieces:
            continue
        rows, cols = np.nonzero(np.isin(labels, pieces))
        r0, r1 = max(0, int(rows.min() - margin)), min(labels.shape[0], int(rows.max() + 1 + margin))
        c0, c1 = max(0, int(cols.min() - margin)), min(labels.shape[1], int(cols.max() + 1 + margin))
        inside = tissue[r0:r1, c0:c1]
        own = np.isin(labels[r0:r1, c0:c1], pieces)
        top, left = int(r0 * f0), int(c0 * f0)
        bottom, right = min(height0, int(np.ceil(r1 * f0))), min(width0, int(np.ceil(c1 * f0)))
        out[name] = {"box_level0": (top, left, bottom - top, right - left), "quadrant": q, "pieces": len(pieces),
                     "mm2": round(sum(slide["mm2"][p] for p in pieces), 2),
                     "other_lobes_share": round(float((inside & ~own).sum() / max(1, inside.sum())), 3)}
    return out


def picture(slide: dict, names: dict[str, str], note: str) -> Image.Image:
    """Thumbnail with the lobes tinted and labelled at their centres, the note in the corner."""
    tinted = slide["level"].astype(np.float32)
    image_lobes = lobe_image(slide, tuple(names))
    centres = {}
    for k, (q, name) in enumerate(names.items(), start=1):
        sel = image_lobes == k
        if sel.any():
            tinted[sel] = 0.55 * tinted[sel] + 0.45 * np.array(TINT[name], np.float32)
            centres[name] = ndimage.center_of_mass(sel)
    image = Image.fromarray(tinted.astype(np.uint8))
    scale = THUMB / max(image.size)
    image = image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))), Image.LANCZOS)
    draw = ImageDraw.Draw(image)
    font, small = ImageFont.truetype(FONT, 26), ImageFont.truetype(FONT, 16)
    for name, (r, c) in centres.items():
        draw.text((c * scale, r * scale), name.upper(), fill="black", font=font, anchor="mm", stroke_width=3,
                  stroke_fill="white")
    draw.text((4, 4), note, fill="black", font=small, stroke_width=2, stroke_fill="white")
    return image


def animal(paths: list[Path]) -> dict[str, dict]:
    """One animal's slides: reference by the best median fit, the others fitted to it, lobes named, boxes, pictures."""
    slides = {slide_stem(p): piece_map(p) for p in paths}
    stems = list(slides)
    small = {n: resample(s["labels"] > 0, s["px_um"]) for n, s in slides.items()}
    reach = max(int(np.ceil(np.hypot(*(np.nonzero(m) - np.array(ndimage.center_of_mass(m))[:, None])).max()))
                for m in small.values()) + round(SHIFT_UM / WORK_UM) + 2
    fits = {(r, n): fit(small[r], small[n], reach) for r in stems for n in stems if r != n}
    ref = max(stems, key=lambda r: float(np.median([fits[(r, n)]["iou"] for n in stems if n != r]))
              if len(stems) > 1 else 0.0)
    size = 2 * reach + 1
    offset = np.array(ndimage.center_of_mass(small[ref])) - reach
    ref_lobes = resample(lobe_image(slides[ref], PLACES), slides[ref]["px_um"]).astype(np.float32)
    lobes = np.rint(ndimage.affine_transform(ref_lobes, np.eye(2), offset=offset, output_shape=(size, size),
                                             order=0)).astype(np.uint8)
    distance = [ndimage.distance_transform_edt(lobes != k) for k in range(1, 5)]
    area = {q: sum(a for p, a in slides[ref]["mm2"].items() if slides[ref]["lobe"][p] == q) for q in PLACES}
    names = {q: f"l{rank}" for rank, q in enumerate(sorted(PLACES, key=lambda q: -area[q]), start=1)}
    out = {}
    for n, s in slides.items():
        if n == ref:
            how = {"iou": 1.0, "deg": 0, "shift": np.zeros(2)}
        else:
            how = fits[(ref, n)]
            s["lobe"] = assign(s, how, lobes, distance)
        total = sum(s["mm2"].values())
        fractions = {names[q]: sum(a for p, a in s["mm2"].items() if s["lobe"][p] == q) / total for q in PLACES}
        note = "reference" if n == ref else f"IoU {how['iou']:.2f}, {how['deg']} deg"
        out[n] = {"path": s["path"], "reference": ref, "turn_deg": how["deg"], "iou": round(float(how["iou"]), 3),
                  "boxes": boxes(s, names), "fractions": fractions, "picture": picture(s, names, note)}
    return out


def main() -> None:
    """Split every animal's slides, write the crop slides, the table and the sheets."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--slides", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=workers(),
                        help="worker processes (default: from the cores and free memory)")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    start = time.time()
    found = {}
    for path in slide_paths(args.slides):
        match = NAME.fullmatch(slide_stem(path).lower())
        if match and match["lobe"] == "all" and not path.name.endswith(SUFFIX):
            found[path] = match
    animals = sorted({(m["dose"], m["animal"]) for m in found.values()})
    with ProcessPoolExecutor(max_workers=min(args.workers, len(animals))) as pool:
        jobs = {a: pool.submit(animal, [p for p, m in found.items() if (m["dose"], m["animal"]) == a]) for a in animals}
        done = {a: job.result() for a, job in jobs.items()}

    rows = []
    for (dose, name), slides in done.items():
        median = {k: float(np.median([s["fractions"][k] for s in slides.values()])) for k in TINT}
        for stem, s in slides.items():
            off = max(abs(s["fractions"][k] - median[k]) for k in TINT)
            s["off"] = off
            stain = NAME.fullmatch(stem.lower())["stain"]
            for label, box in s["boxes"].items():
                lobe_stem = stem.lower().replace("_all_", f"_{label}_", 1)
                write_crop(args.out / f"{lobe_stem}{SUFFIX}", s["path"], box["box_level0"], label,
                           f"lobe_slides.py: reference {s['reference']}, fit IoU {s['iou']}, off {off:.3f}")
                rows.append({"slide": lobe_stem, "parent": stem, "dose": int(dose), "animal": name, "stain": stain,
                             "lobe": label, "quadrant": box["quadrant"],
                             "box_level0": " ".join(str(v) for v in box["box_level0"]), "pieces": box["pieces"],
                             "mm2": box["mm2"], "other_lobes_share": box["other_lobes_share"],
                             "reference": s["reference"], "turn_deg": s["turn_deg"], "iou": s["iou"],
                             "off": round(off, 3), "check": "yes" if off > OFF else ""})
    with (args.out / "lobes.tsv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)

    font = ImageFont.truetype(FONT, 22)
    for dose in sorted({d for d, _ in done}):
        names = sorted(n for d, n in done if d == dose)
        stains = [s for s in ORDER if any(NAME.fullmatch(st.lower())["stain"] == s
                                           for d, n in done if d == dose for st in done[(d, n)])]
        sheet = Image.new("RGB", (LEFT + len(stains) * (THUMB + GAP), HEAD + len(names) * (THUMB + GAP)), "white")
        draw = ImageDraw.Draw(sheet)
        for j, stain in enumerate(stains):
            draw.text((LEFT + j * (THUMB + GAP) + THUMB // 2, HEAD // 2), stain.upper(), fill="black", font=font,
                      anchor="mm")
        for i, name in enumerate(names):
            y = HEAD + i * (THUMB + GAP)
            draw.text((8, y + THUMB // 2), name, fill="black", font=font, anchor="lm")
            for stem, s in done[(dose, name)].items():
                j = stains.index(NAME.fullmatch(stem.lower())["stain"])
                x = LEFT + j * (THUMB + GAP)
                image = s["picture"]
                sheet.paste(image, (x + (THUMB - image.width) // 2, y + (THUMB - image.height) // 2))
                if s["off"] > OFF:
                    draw.rectangle([x, y, x + THUMB - 1, y + THUMB - 1], outline=(213, 94, 0), width=4)
        sheet.save(args.out / f"sheet_{dose}mg.png")
    checked = sum(1 for s in (v for a in done.values() for v in a.values()) if s["off"] > OFF)
    print(f"{len(rows)} lobe slides from {len(found)} slides of {len(animals)} animals; {checked} slides off by more "
          f"than {OFF:.0%}; {time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
