"""Registration error on a known deformation: a slide registered onto a deformed copy of itself.

`make` writes for every named slide two images at one pixel size: <stem>_plain.ome.tiff, the slide's zoom level
nearest COPY_UM as it is, and <stem>_deformed.ome.tiff, the same level deformed by a known turn and a smooth
displacement field. Both get a sidecar in a serial block of their own, the plain one as the reference, and the
deformation is stored as <stem>_deformed_truth.npz. pipeline.py registers the blocks as it registers any block.
`score` takes tissue points on a grid over each reference and measures the distance between the place the
registration gives a point on the deformed image and the place the deformation put it, after the rigid step and
with the non-rigid field.

Run from the repo root in the slideviz venv.

    uv run python registration/known_deformation.py make mouse_apap_281mg_m2_he --slides <slides> --out <test>/slides
    uv run python registration/pipeline.py all --slides <test>/slides --out <test>/run
    uv run python registration/known_deformation.py score --slides <test>/slides --run <test>/run --out <test>
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

from slideviz.analysis.warp import Field, load_field
from slideviz.data.registration import read_sidecar
from slideviz.data.schema import Registration, Stain
from slideviz.io.reader import open_slide

COPY_UM = 1.8  # pixel size of both test images, the slide's zoom level nearest to it is taken
COPY_LEVELS = 4
COPY_STAIN = "cyp2e1"  # the deformed image's sidecar needs a stain other than the reference's; the pixels stay H&E
TURN_DEG = 6.0
MARGIN_UM = 200.0  # glass around the turned slide on the copy's canvas
FIELD_GRID_UM = 50.0
FIELD_SMOOTH_UM = 500.0  # Gaussian sigma of the smooth field
FIELD_MEDIAN_UM = 40.0  # median length of the smooth field's displacements
POINT_STEP_UM = 200.0
MASK_UM = 20.0  # pixel size of the tissue mask the points are taken from
ROWS = 1024  # copy rows rendered at once
SEED = 0
PLAIN = "_plain"
SUFFIX = "_deformed"


def smooth_field(height_um: float, width_um: float, rng: np.random.Generator) -> np.ndarray:
    """A smooth random displacement field (x, y) in um on the FIELD_GRID_UM grid over the slide."""
    shape = (int(np.ceil(height_um / FIELD_GRID_UM)) + 1, int(np.ceil(width_um / FIELD_GRID_UM)) + 1)
    field = np.stack([gaussian_filter(rng.normal(size=shape), FIELD_SMOOTH_UM / FIELD_GRID_UM) for _ in range(2)])
    return field * FIELD_MEDIAN_UM / np.median(np.hypot(*field))


def shift_at(field: np.ndarray, x_um: np.ndarray, y_um: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The field's displacement (x, y) in um at points in um."""
    grid = [y_um / FIELD_GRID_UM, x_um / FIELD_GRID_UM]
    return (map_coordinates(field[0], grid, order=1, mode="nearest"),
            map_coordinates(field[1], grid, order=1, mode="nearest"))


def deformed(x_um: np.ndarray, y_um: np.ndarray, truth: dict) -> tuple[np.ndarray, np.ndarray]:
    """Where the deformation puts reference points: turn @ (p + field(p)) + offset, in um on the copy."""
    dx, dy = shift_at(truth["field_um"], x_um, y_um)
    turn, offset = truth["turn"], truth["offset_um"]
    x, y = x_um + dx, y_um + dy
    return turn[0, 0] * x + turn[0, 1] * y + offset[0], turn[1, 0] * x + turn[1, 1] * y + offset[1]


def source_of(x_um: np.ndarray, y_um: np.ndarray, truth: dict) -> tuple[np.ndarray, np.ndarray]:
    """The reference points the deformation puts at copy points, in um."""
    back = truth["turn"].T
    gx, gy = x_um - truth["offset_um"][0], y_um - truth["offset_um"][1]
    gx, gy = back[0, 0] * gx + back[0, 1] * gy, back[1, 0] * gx + back[1, 1] * gy
    px, py = gx.copy(), gy.copy()
    for _ in range(30):  # p + field(p) = g, solved by iteration
        dx, dy = shift_at(truth["field_um"], px, py)
        px, py = gx - dx, gy - dy
    return px, py


def glass(image: np.ndarray) -> np.ndarray:
    """The slide's background colour: the median of its brightest tenth of pixels."""
    grey = image.reshape(-1, 3).mean(axis=1)
    return np.median(image.reshape(-1, 3)[grey >= np.percentile(grey, 90)], axis=0).astype(np.uint8)


def write_pyramid(path: Path, image: np.ndarray, um: float) -> None:
    """The image as a tiled OME-TIFF with COPY_LEVELS zoom levels, each half the one before."""
    import tifffile

    with tifffile.TiffWriter(path, bigtiff=True) as writer:
        for level in range(COPY_LEVELS):
            per_cm = 1e4 / (um * 2 ** level)
            writer.write(image, tile=(512, 512), photometric="rgb", compression="zlib",
                         resolution=(per_cm, per_cm), resolutionunit="CENTIMETER",
                         subifds=COPY_LEVELS - 1 if level == 0 else None, subfiletype=0 if level == 0 else 1,
                         metadata={"axes": "YXS"} if level == 0 else None)
            rows, cols = image.shape[0] // 2 * 2, image.shape[1] // 2 * 2
            image = image[:rows, :cols].reshape(rows // 2, 2, cols // 2, 2, 3).mean(axis=(1, 3)).astype(np.uint8)


def make(stem: str, slides: Path, out: Path) -> None:
    """Write the plain and the deformed image of one slide, their sidecars and the deformation."""
    sidecar = read_sidecar(slides, stem)
    info, levels = open_slide(slides / sidecar["file"])
    ums = [info.pixel_size_um * levels[0].shape[1] / level.shape[1] for level in levels]
    index = int(np.argmin([abs(um - COPY_UM) for um in ums]))
    um = ums[index]
    source = np.asarray(levels[index])[..., :3]
    height_um, width_um = source.shape[0] * um, source.shape[1] * um

    angle = np.radians(TURN_DEG)
    turn = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    corners = turn @ np.array([[0, width_um, 0, width_um], [0, 0, height_um, height_um]])
    offset = MARGIN_UM - corners.min(axis=1)
    size_um = corners.max(axis=1) + offset + MARGIN_UM  # (x, y)
    truth = {"field_um": smooth_field(height_um, width_um, np.random.default_rng(SEED)), "turn": turn,
             "offset_um": offset}

    shape = (int(np.ceil(size_um[1] / um)), int(np.ceil(size_um[0] / um)))
    fill = glass(source)
    copy = np.empty((*shape, 3), np.uint8)
    for top in range(0, shape[0], ROWS):
        rows, cols = np.mgrid[top:min(top + ROWS, shape[0]), 0:shape[1]].astype(float)
        px, py = source_of(cols * um, rows * um, truth)
        for channel in range(3):
            copy[top:top + ROWS, :, channel] = map_coordinates(
                source[..., channel], [py / um, px / um], order=1, mode="constant", cval=float(fill[channel]))

    out.mkdir(parents=True, exist_ok=True)
    block = stem + SUFFIX  # one test block per slide
    kept = {key: value for key, value in sidecar.items() if key not in ("registration", "layers")}
    for name, image, stain in ((stem + PLAIN, source, Stain.HE.value), (stem + SUFFIX, copy, COPY_STAIN)):
        write_pyramid(out / f"{name}.ome.tiff", image, um)
        (out / f"{name}.json").write_text(json.dumps(
            {**kept, "file": f"{name}.ome.tiff", "stain": stain, "serial_block": block, "pixel_size_um": um,
             "source_path": f"{sidecar['file']} at {um:.2f} um/px (registration/known_deformation.py)"},
            indent=2) + "\n")
    name = stem + SUFFIX
    np.savez_compressed(out / f"{name}_truth.npz", um_per_px=um, reference=stem + PLAIN, **truth)
    print(f"{name}: {shape[1]} x {shape[0]} px at {um:.2f} um/px", flush=True)


def tissue_points(path: Path) -> tuple[np.ndarray, float]:
    """Tissue points (x, y) in level-0 px on the POINT_STEP_UM grid, and the slide's level-0 pixel size."""
    from outline_register import read_level, tissue_mask

    info, _ = open_slide(path)
    downsample = MASK_UM / info.pixel_size_um
    mask = tissue_mask(read_level(path, downsample))
    step = max(1, round(POINT_STEP_UM / MASK_UM))
    rows, cols = np.nonzero(mask[step // 2::step, step // 2::step])
    centre = step // 2 + 0.5
    return np.stack([(cols * step + centre) * downsample, (rows * step + centre) * downsample], axis=1), \
        info.pixel_size_um


def placed(points: np.ndarray, matrix: np.ndarray, field: Field | None, reference_um: float) -> np.ndarray:
    """Where a registration puts reference points (x, y level-0 px) on the moving slide, in its level-0 px."""
    if field is not None:
        grid = [points[:, 1] * reference_um / field.grid_um_per_px,
                points[:, 0] * reference_um / field.grid_um_per_px]
        shift = np.stack([map_coordinates(field.dx_um, grid, order=1, mode="nearest"),
                          map_coordinates(field.dy_um, grid, order=1, mode="nearest")], axis=1)
        points = points + shift / reference_um
    inverse = np.linalg.inv(np.asarray(matrix, float))
    return points @ inverse[:2, :2].T + inverse[:2, 2]


def score(slides: Path, run: Path, out: Path) -> None:
    """Write the error of every registered copy: a summary per slide and one row per point."""
    summary, rows = {}, []
    for truth_path in sorted(slides.glob(f"*{SUFFIX}_truth.npz")):
        name = truth_path.name.removesuffix("_truth.npz")
        with np.load(truth_path) as stored:
            truth = {key: stored[key] for key in ("field_um", "turn", "offset_um")}
            copy_um, reference = float(stored["um_per_px"]), str(stored["reference"])
        registered = run / "slides"
        registration = Registration.model_validate(read_sidecar(registered, name)["registration"])
        field = load_field(registered, registration)
        if registration.reference != reference or field is None:
            raise RuntimeError(f"{name}: registered onto {registration.reference}, field {field is not None}")
        matrix = registration.matrix
        points, reference_um = tissue_points(registered / read_sidecar(registered, reference)["file"])
        x_um, y_um = points[:, 0] * reference_um, points[:, 1] * reference_um
        true_x, true_y = deformed(x_um, y_um, truth)
        smooth = np.hypot(*shift_at(truth["field_um"], x_um, y_um))
        errors = {}
        for step, with_field in (("rigid", None), ("nonrigid", field)):
            put = placed(points, matrix, with_field, reference_um) * copy_um
            errors[step] = np.hypot(put[:, 0] - true_x, put[:, 1] - true_y)
        summary[name] = {"points": len(points), "smooth_field_median_um": round(float(np.median(smooth)), 1), **{
            step: {"median_um": round(float(np.median(e)), 1), "p90_um": round(float(np.percentile(e, 90)), 1)}
            for step, e in errors.items()}}
        rows += [(name, round(x * reference_um), round(y * reference_um), round(r, 1), round(n, 1))
                 for (x, y), r, n in zip(points, errors["rigid"], errors["nonrigid"], strict=True)]
        print(f"{name}: {len(points)} points, rigid {summary[name]['rigid']['median_um']} um, "
              f"with the field {summary[name]['nonrigid']['median_um']} um (median)", flush=True)
    constants = {"turn_deg": TURN_DEG, "field_smooth_um": FIELD_SMOOTH_UM, "field_median_um": FIELD_MEDIAN_UM,
                 "point_step_um": POINT_STEP_UM, "seed": SEED}
    out.mkdir(parents=True, exist_ok=True)
    (out / "known_deformation.json").write_text(
        json.dumps({"deformation": constants, "slides": summary}, indent=1) + "\n")
    with (out / "known_deformation_points.tsv").open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["slide", "x_um", "y_um", "rigid_um", "nonrigid_um"])
        writer.writerows(rows)


def main() -> None:
    """Write deformed copies of the named slides, or score the registered copies."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("make", "score"))
    parser.add_argument("slide", nargs="*", help="make: reference slide stems, e.g. mouse_apap_281mg_m2_he")
    parser.add_argument("--slides", type=Path, required=True,
                        help="make: slides with their sidecars; score: the folder make wrote")
    parser.add_argument("--run", type=Path, help="score: the pipeline's run folder")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.step == "make":
        if not args.slide:
            parser.error("make takes slide stems")
        for stem in args.slide:
            make(stem, args.slides, args.out)
    else:
        if args.run is None:
            parser.error("score needs --run")
        score(args.slides, args.run, args.out)


if __name__ == "__main__":
    main()
