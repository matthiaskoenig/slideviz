"""Tables and figures of the rat readouts: one row per slide and per block, band profiles and cell maps per block.

    cd ~/Projects/slideviz && uv run --no-sync --with matplotlib python scripts/rat_readouts/summarise.py \
        --readout <rat_readout out> --counting <out>/counting_runs.tsv --out <out>

Reads <he>_summary.json, <he>_bands.tsv and <he>_grid.npz of rat_readout.py. Writes slides.tsv, blocks.tsv,
figures/bands_<he>.png (band profiles against the distance to the necrosis map's edge) and figures/cells_<he>.png
(HMGB1 positive nuclei against the far level and red-cell share on 100 um cells, the map's edge drawn). Colours
Okabe-Ito, each series with its own line style and marker.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import binary_dilation

BLUE, VERMILLION, GREEN, ORANGE, SKY, PURPLE, YELLOW = (
    "#0072B2", "#D55E00", "#009E73", "#E69F00", "#56B4E9", "#CC79A7", "#F0E442")
STYLES = [("-", "o"), ("--", "s"), (":", "^"), ("-.", "D")]
EDGE_UM = (-25.0, 25.0)  # the band pair at the map's edge
CELL_UM = 100.0
MIN_BAND_MM2 = 0.05  # bands with less measured tissue are left out of figures and pooled values


def band_x(lo: float, hi: float) -> float:
    """Plot position of a band: its middle, the open end bands one band width out."""
    if not np.isfinite(lo):
        return hi - 100.0
    if not np.isfinite(hi):
        return lo + 100.0
    return (lo + hi) / 2


def read_bands(path: Path) -> dict[str, list[dict]]:
    """Band rows of one block by slide, numbers as floats."""
    out = {}
    with open(path) as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            parsed = {k: (float(v) if k not in ("slide", "stain") and v != "" else v) for k, v in row.items()}
            out.setdefault(row["slide"], []).append(parsed)
    return out


def ratio(rows: list[dict], top: str, bottom: str, scale: float = 1.0) -> list[float]:
    """Per band top / bottom times scale, NaN where bottom is 0."""
    return [scale * r[top] / r[bottom] if r.get(bottom) else np.nan for r in rows]


def pooled(rows: list[dict], top: str, bottom: str, lo: float, hi: float, scale: float = 1.0) -> float | None:
    """top / bottom over the bands inside [lo, hi), times scale."""
    use = [r for r in rows if r["band_lo_um"] >= lo and r["band_hi_um"] <= hi]
    b = sum(r[bottom] for r in use)
    return round(scale * sum(r[top] for r in use) / b, 3) if b else None


def figure_bands(he: str, bands: dict[str, list[dict]], summary: dict, counting: dict, path: Path) -> None:
    """Two panels: HMGB1 against its far level, red cells and CYP1A2 positive in percent, against the edge distance."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.8))
    k = 0
    for slide, rows in bands.items():
        info = summary[slide]
        x = [band_x(r["band_lo_um"], r["band_hi_um"]) for r in rows]
        if info["stain"] == "hmgb1":
            mm2 = (info["area_um"] / 1000) ** 2
            far = info["far_positive_per_mm2"]
            dens = [r["positive"] / (r["outline"] * mm2) / far if r["outline"] and far else np.nan for r in rows]
            cyto = [r["cytoplasm_dab"] / r["cytoplasm"] / info["far_cytoplasm_dab"]
                    if r["cytoplasm"] and info["far_cytoplasm_dab"] else np.nan for r in rows]
            tag = " (counts)" if counting.get(slide) else ""
            ls, mk = STYLES[k % 4]
            left.plot(x, dens, ls, marker=mk, color=BLUE, mfc="white", label=f"{short(slide)}{tag}: positive nuclei")
            left.plot(x, cyto, ls, marker=mk, color=VERMILLION, mfc=VERMILLION,
                      label=f"{short(slide)}{tag}: cytoplasm DAB")
            k += 1
        elif info["stain"] == "he":
            right.plot(x, ratio(rows, "rbc", "he_tissue", 100), "-", marker="o", color=GREEN, mfc="white",
                       label="red cells, % of H&E tissue")
            right.plot(x, ratio(rows, "pool", "he_tissue", 100), "--", marker="s", color=GREEN, mfc=GREEN,
                       label="red-cell pools, % of H&E tissue")
    j = 0
    for slide, rows in bands.items():
        if summary[slide]["stain"] != "cyp1a2":
            continue
        ls, mk = STYLES[(j + 2) % 4]
        x = [band_x(r["band_lo_um"], r["band_hi_um"]) for r in rows]
        tag = " (counts)" if counting.get(slide) else ""
        right.plot(x, ratio(rows, "cyp_positive", "cyp_tissue", 100), ls, marker=mk, color=ORANGE, mfc="white",
                   label=f"{short(slide)}{tag}: CYP1A2 positive %")
        j += 1
    for ax, ylabel in ((left, "relative to tissue >= 400 um outside the map"), (right, "% of tissue")):
        ax.axvline(0, color="black", lw=0.8)
        ax.axvspan(*EDGE_UM, color="0.9", zorder=0)
        ax.set_xlabel("distance to the necrosis map's edge (um, negative inside)")
        ax.set_ylabel(ylabel)
        ax.set_ylim(bottom=0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_position(("outward", 4))
        ax.legend(fontsize=6, frameon=False, loc="best")
    left.axhline(1, color="0.5", lw=0.6, ls=":")
    fig.suptitle(f"{short(he)}: readouts in bands around the necrosis map's edge", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def cell_sums(a: np.ndarray, k: int) -> np.ndarray:
    """Sums over k x k cells, NaN as 0."""
    h, w = (a.shape[0] // k) * k, (a.shape[1] // k) * k
    return np.nan_to_num(a[:h, :w]).reshape(h // k, k, w // k, k).sum(axis=(1, 3))


def figure_cells(he: str, grid: np.lib.npyio.NpzFile, summary: dict, counting: dict, path: Path) -> None:
    """Cell maps: HMGB1 positive nuclei against the far level (counting slide) and red cells in % of tissue."""
    um = float(grid["um_per_px"])
    k = max(1, round(CELL_UM / um))
    region = grid["region"]
    edge_cells = cell_sums(grid["necrotic"].astype(np.float32), k) / k**2 >= 0.5
    outline = binary_dilation(edge_cells) & ~edge_cells
    panels = []
    hmgb1 = [s for s, v in summary.items() if v["stain"] == "hmgb1"]
    pick = next((s for s in hmgb1 if counting.get(s)), hmgb1[0] if hmgb1 else None)
    if pick is not None:
        info = summary[pick]
        mm2 = (um / 1000) ** 2
        where = grid[f"{pick}__region"]
        pos = cell_sums(np.where(where, grid[f"{pick}__positive"], 0), k)
        tis = cell_sums(np.where(where, grid[f"{pick}__outline"], 0), k) * mm2
        cover = cell_sums(where.astype(np.float32), k) / k**2
        rel = np.where(cover >= 0.5, pos / np.maximum(tis, 1e-9) / info["far_positive_per_mm2"], np.nan)
        panels.append((rel, f"{short(pick)}: positive nuclei / far level", 0, 1.5))
    rbc = cell_sums(np.where(region, grid["he__rbc"], 0), k)
    tis = cell_sums(np.where(region, grid["he__he_tissue"], 0), k)
    cover = cell_sums(region.astype(np.float32), k) / k**2
    panels.append((np.where(cover >= 0.5, 100 * rbc / np.maximum(tis, 1), np.nan), "red cells, % of tissue", 0, 40))
    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 4.4))
    for ax, (img, title, lo, hi) in zip(np.atleast_1d(axes), panels, strict=True):
        shown = ax.imshow(img, cmap="cividis", vmin=lo, vmax=hi, interpolation="nearest")
        rr, cc = np.nonzero(outline)
        ax.scatter(cc, rr, s=1.2, c="white", marker="s", linewidths=0)
        ax.scatter(cc, rr, s=0.3, c="black", marker="s", linewidths=0)
        ax.set_title(title, fontsize=8)
        ax.set_axis_off()
        fig.colorbar(shown, ax=ax, fraction=0.035)
    fig.suptitle(f"{short(he)}: 100 um cells; necrosis map edge black on white; blank = no measured liver tissue",
                 fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def short(stem: str) -> str:
    """Slide name without the project prefix."""
    return stem.removeprefix("rat_perfusion_").removeprefix("rat_")


def main() -> None:
    """Write slides.tsv, blocks.tsv and the figures."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--readout", type=Path, required=True)
    parser.add_argument("--counting", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    (args.out / "figures").mkdir(parents=True, exist_ok=True)
    with open(args.counting) as handle:
        counting_rows = list(csv.DictReader(handle, delimiter="\t"))
    counting = {r["slide"]: r["counts"] == "True" for r in counting_rows}
    block_of = {r["reference"]: r["block"] for r in counting_rows}
    slide_rows, block_rows = [], []
    for path in sorted(args.readout.glob("*_summary.json")):
        record = json.loads(path.read_text())
        he = record["he"]
        summary = record["slides_measured"]
        for stem, info in summary.items():
            info["area_um"] = record["grid_um_per_px"]
        um2 = (record["grid_um_per_px"] / 1000) ** 2
        bands = {s: [r for r in rows if r["grid_px"] * um2 >= MIN_BAND_MM2]
                 for s, rows in read_bands(args.readout / f"{he}_bands.tsv").items()}
        for stem, info in summary.items():
            slide_rows.append({"block": block_of.get(he, ""), "he": he, "slide": stem,
                               "counts": counting.get(stem, info["stain"] == "he"), **info})
        hmgb1 = [s for s, v in summary.items() if v["stain"] == "hmgb1"]
        cyp = [s for s, v in summary.items() if v["stain"] == "cyp1a2"]
        h_pick = next((s for s in hmgb1 if counting.get(s)), None)
        c_pick = next((s for s in cyp if counting.get(s)), None)
        row = {"block": block_of.get(he, ""), "he": he, **{k: summary[he][k] for k in summary[he] if k != "stain"}}
        if c_pick:
            values = [summary[s]["positive_surviving_pct"] for s in cyp]
            row |= {"cyp1a2_slide": c_pick, "cyp1a2_positive_surviving_pct": summary[c_pick]["positive_surviving_pct"],
                    "cyp1a2_runs": len(cyp), "cyp1a2_run_spread_points": round(max(values) - min(values), 1)}
        if h_pick:
            info, rows = summary[h_pick], bands[h_pick]
            mm2 = (record["grid_um_per_px"] / 1000) ** 2
            far = info["far_positive_per_mm2"]
            row |= {"hmgb1_slide": h_pick, "hmgb1_far_positive_per_mm2": far,
                    "hmgb1_inside_rel": pooled(rows, "positive", "outline", -np.inf, -25, 1 / (mm2 * far)),
                    "hmgb1_edge_rel": pooled(rows, "positive", "outline", -25, 25, 1 / (mm2 * far)),
                    "hmgb1_near_outside_rel": pooled(rows, "positive", "outline", 25, 100, 1 / (mm2 * far)),
                    "hmgb1_loss_outside_pct": info["loss_outside_pct"],
                    "hmgb1_kept_inside_pct": info["kept_inside_pct"],
                    "hmgb1_negative_share_pct": info["negative_share_pct"]}
        block_rows.append(row)
        figure_bands(he, bands, summary, counting, args.out / "figures" / f"bands_{he}.png")
        with np.load(args.readout / f"{he}_grid.npz") as grid:
            figure_cells(he, grid, summary, counting, args.out / "figures" / f"cells_{he}.png")
    for name, rows in (("slides.tsv", slide_rows), ("blocks.tsv", block_rows)):
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(args.out / name, "w", newline="") as handle:
            writer = csv.DictWriter(handle, keys, delimiter="\t", restval="")
            writer.writeheader()
            writer.writerows(rows)
    print(f"{len(slide_rows)} slides, {len(block_rows)} blocks, written to {args.out}")


if __name__ == "__main__":
    main()
