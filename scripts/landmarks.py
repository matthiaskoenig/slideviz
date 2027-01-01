"""Hand landmarks for registration error: place matching points, then score the transforms.

    uv run python scripts/landmarks.py place 281mg_m2 --stain cyp2e1 --slides <slides> --out <landmarks>
    uv run python scripts/landmarks.py score --slides <slides> --out <landmarks> --fields nonrigid=<nonrigid dir>
    uv run python scripts/landmarks.py cache 281mg_m2 375mg_m3 --stain cyp2e1 --slides <slides> --out <landmarks>

A block's slides come from the sidecars: the slide of --stain whose serial block contains the block name, and the
reference its registration names. Points are stored as level-0 (row, col) pixels in each slide's own frame, under
"he" for the reference and the stain's name for the moving slide; pair i is the i-th reference point with the i-th
moving point. Every point shows its pair number.

With --reference-points <landmarks of another stain> a new record starts with that record's reference points, and
every click goes to the moving slide: the same vessels, in the order of their numbers. Key s leaves out the vessel
that is next, with its reference point.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from slideviz.analysis.tiling import pick_level_um
from slideviz.data.registration import napari_affine, read_sidecar
from slideviz.data.schema import Registration, stain_label
from slideviz.io.reader import find_slide, open_slide, slide_paths, slide_stem

VIEW_UM_PER_PX = 1.8
CACHE = Path.home() / ".cache" / "slideviz" / "landmarks"
POINT_UM = 40


def view(slides: Path, slide: str) -> tuple[np.ndarray, float, float]:
    """The level nearest VIEW_UM_PER_PX in memory, cached: (image, level-0 um/px, factor)."""
    info, levels = open_slide(find_slide(slides, slide))
    index = pick_level_um([level.shape for level in levels], info.pixel_size_um, VIEW_UM_PER_PX)
    factor = levels[0].shape[1] / levels[index].shape[1]
    path = CACHE / f"{slide}_level{index}.npy"
    if path.exists():
        image = np.load(path)
    else:
        image = np.asarray(levels[index])
        CACHE.mkdir(parents=True, exist_ok=True)
        np.save(path, image)
    return image, info.pixel_size_um, factor


def block_slides(slides: Path, block: str, stain: str) -> tuple[str, str]:
    """A block's reference and moving slide: the slide of `stain` in the block, and its registration's reference."""
    for path in slide_paths(slides):
        sidecar = read_sidecar(slides, slide_stem(path))
        if sidecar.get("stain") == stain and block in (sidecar.get("serial_block") or ""):
            return sidecar["registration"]["reference"], slide_stem(path)
    raise SystemExit(f"no registered {stain} slide of block {block} in {slides}")


def label(slides: Path, slide: str) -> str:
    """A slide's stain as a layer name."""
    stain = read_sidecar(slides, slide)["stain"]
    return stain_label(stain)


def place(block: str, stain: str, slides: Path, out: Path, reference_points: Path | None = None) -> None:
    """Open the reference and the rigidly placed moving slide side by side; clicks alternate between their points."""
    import napari

    he, cyp = block_slides(slides, block, stain)
    he_name, cyp_name = label(slides, he), label(slides, cyp)
    he_image, he_um, he_factor = view(slides, he)
    cyp_image, cyp_um, cyp_factor = view(slides, cyp)
    registration = Registration(**read_sidecar(slides, cyp)["registration"])
    affine = napari_affine(registration, he_um, cyp_um)

    path = out / f"{block}.json"
    given = reference_points is not None  # the reference points are set, every click goes to the moving slide
    if path.exists():
        stored = json.loads(path.read_text())
    elif given:
        stored = {"he": json.loads((reference_points / f"{block}.json").read_text())["he"], stain: []}
    else:
        stored = {"he": [], stain: []}
    numbers = {"string": "{n}", "size": 14, "color": "yellow", "anchor": "upper_left"}

    viewer = napari.Viewer()
    viewer.add_image(he_image, name=he_name, rgb=True, scale=(he_um * he_factor,) * 2)
    he_points = viewer.add_points(np.array(stored["he"]).reshape(-1, 2), name=f"{he_name} points",
                                  scale=(he_um,) * 2, size=POINT_UM / he_um, face_color="lime",
                                  border_color="black", features={"n": np.arange(1, len(stored["he"]) + 1)},
                                  text=numbers)
    viewer.add_image(cyp_image, name=cyp_name, rgb=True, scale=(cyp_um * cyp_factor,) * 2,
                     affine=affine)
    cyp_points = viewer.add_points(np.array(stored[stain]).reshape(-1, 2),
                                   name=f"{cyp_name} points", scale=(cyp_um,) * 2, affine=affine,
                                   size=POINT_UM / cyp_um, face_color="magenta", border_color="black",
                                   features={"n": np.arange(1, len(stored[stain]) + 1)}, text=numbers)
    for layer in (he_points, cyp_points):
        layer.feature_defaults = {"n": 0}
        layer.mode = "add"
    if given:
        he_points.mode = "pan_zoom"
    viewer.grid.enabled = True
    viewer.grid.stride = 2  # each image with its points in one panel

    def following():
        """The points layer the next click belongs to: the moving slide while it trails the reference."""
        return cyp_points if given or len(he_points.data) > len(cyp_points.data) else he_points

    def show() -> None:
        """Put the pair count and the side to click next in the window title."""
        pairs = min(len(he_points.data), len(cyp_points.data))
        side = f"{cyp_name} (right)" if following() is cyp_points else f"{he_name} (left)"
        if not given:
            viewer.title = f"{block}: {pairs} pairs, click {side} next (u removes the last point)"
        elif pairs < len(he_points.data):
            viewer.title = (f"{block}: {pairs} pairs, click vessel {pairs + 1} on {side} "
                            f"(u removes the last point, s leaves this vessel out)")
        else:
            viewer.title = f"{block}: all {pairs} pairs placed, close the window"

    def save(event=None) -> None:
        """Write both point lists and pass the next click to the other image."""
        if given and len(cyp_points.data) > len(he_points.data):
            cyp_points.data = cyp_points.data[:len(he_points.data)]  # no reference point is left for this click
            return
        for layer in (he_points, cyp_points):
            layer.features = {"n": np.arange(1, len(layer.data) + 1)}
        record = {"block": block, "stain": stain, "he_slide": he, f"{stain}_slide": cyp,
                  "he": he_points.data.round(1).tolist(),
                  stain: cyp_points.data.round(1).tolist()}
        out.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record, indent=1) + "\n")
        if event is not None and event.action == "added":
            viewer.layers.selection.active = following()
            following().mode = "add"
        show()

    def undo(viewer) -> None:
        """Remove the point placed last and pass the next click to its image."""
        layer = he_points if not given and len(he_points.data) > len(cyp_points.data) else cyp_points
        if len(layer.data):
            layer.selected_data = set()
            layer.data = layer.data[:-1]
        viewer.layers.selection.active = following()
        following().mode = "add"

    def leave_out(viewer) -> None:
        """Remove the reference point of the vessel that is next."""
        if given and len(cyp_points.data) < len(he_points.data):
            he_points.data = np.delete(he_points.data, len(cyp_points.data), axis=0)

    viewer.bind_key("u", undo)
    viewer.bind_key("s", leave_out)
    he_points.events.data.connect(save)
    cyp_points.events.data.connect(save)
    viewer.layers.selection.active = following()
    show()
    napari.run()


def field_at(field: dict, points_xy: np.ndarray, reference_um: float) -> np.ndarray:
    """The displacement in reference level-0 px at reference points (x, y)."""
    from scipy.ndimage import map_coordinates

    grid = [points_xy[:, 1] * reference_um / field["grid_um_per_px"],
            points_xy[:, 0] * reference_um / field["grid_um_per_px"]]
    dx = map_coordinates(field["dx_um"], grid, order=1, mode="nearest")
    dy = map_coordinates(field["dy_um"], grid, order=1, mode="nearest")
    return np.stack([dx, dy], axis=1) / reference_um


def score(slides: Path, out: Path, fields: dict[str, Path]) -> None:
    """Landmark error per block for the rigid matrix and each set of fields, in um."""
    rows = []
    for path in sorted(out.glob("*.json")):
        record = json.loads(path.read_text())
        stain = record.get("stain", "cyp2e1")  # records without a stain field hold CYP2E1 points
        moving = record[f"{stain}_slide"]
        pairs = min(len(record["he"]), len(record[stain]))
        if pairs == 0:
            continue
        he_um = level0_um(slides, record["he_slide"])
        cyp_um = level0_um(slides, moving)
        p = np.array(record["he"])[:pairs, ::-1]  # (x, y) reference px
        q = np.array(record[stain])[:pairs, ::-1]  # (x, y) moving px

        errors = {}
        for name, directory in {"rigid": None, **fields}.items():
            if directory is None:
                matrix = np.array(Registration(
                    **read_sidecar(slides, moving)["registration"]).matrix)
                shifted = p
            else:
                with np.load(directory / f"{moving}_nonrigid.npz") as stored:
                    field = {k: stored[k] for k in ("dx_um", "dy_um", "matrix")}
                    field["grid_um_per_px"] = float(stored["grid_um_per_px"])
                matrix = field["matrix"]
                shifted = p + field_at(field, p, he_um)
            inverse = np.linalg.inv(np.asarray(matrix, float))
            predicted = shifted @ inverse[:2, :2].T + inverse[:2, 2]
            errors[name] = np.hypot(*(predicted - q).T) * cyp_um
        rows.append((record["block"], pairs, errors))

    names = ["rigid", *fields]
    print(f"{'block':<10}{'pairs':>6}" + "".join(f"{n:>14}" for n in names) + "   (median um)")
    for block, pairs, errors in rows:
        print(f"{block:<10}{pairs:>6}" + "".join(f"{np.median(errors[n]):>14.1f}" for n in names))
    for n in names:
        pooled = np.concatenate([e[n] for _, _, e in rows]) if rows else np.array([np.nan])
        print(f"{'all':<10}{len(pooled):>6}{n:>14}  median {np.median(pooled):.1f}, "
              f"p90 {np.percentile(pooled, 90):.1f} um")
    (out / "scores.json").write_text(json.dumps(
        {block: {n: [round(float(v), 1) for v in e[n]] for n in names}
         for block, _, e in rows}, indent=1) + "\n")


def level0_um(slides: Path, slide: str) -> float:
    """A slide's level-0 pixel size."""
    info, _ = open_slide(find_slide(slides, slide))
    return info.pixel_size_um


def main() -> None:
    """Place landmarks for one block, cache the views of the named blocks, or score all placed blocks."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("place", "score", "cache"))
    parser.add_argument("block", nargs="*", help="e.g. 281mg_m2")
    parser.add_argument("--slides", type=Path, required=True, help="slides with their sidecars")
    parser.add_argument("--stain", default=None, help="place and cache: the moving slide's stain, e.g. cyp2e1")
    parser.add_argument("--out", type=Path, required=True, help="landmark directory")
    parser.add_argument("--reference-points", type=Path, default=None,
                        help="place: landmark directory of another stain whose reference points a new record takes")
    parser.add_argument("--fields", nargs="*", default=[],
                        help="name=directory of <slide>_nonrigid.npz")
    args = parser.parse_args()

    if args.command == "place":
        if len(args.block) != 1 or not args.stain:
            parser.error("place takes exactly one block and --stain")
        place(args.block[0], args.stain, args.slides, args.out, args.reference_points)
    elif args.command == "cache":
        if not args.stain:
            parser.error("cache takes --stain")
        for block in args.block:
            for slide in block_slides(args.slides, block, args.stain):
                view(args.slides, slide)
                print(f"cached {slide}", flush=True)
    else:
        fields = dict(item.split("=", 1) for item in args.fields)
        score(args.slides, args.out, {k: Path(v) for k, v in fields.items()})


if __name__ == "__main__":
    main()
