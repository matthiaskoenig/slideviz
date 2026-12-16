"""Run a set of slides named <dose>mg_<animal>_<lobe>_<stain>.<format> through the pipeline, every step in order.

    uv run slideviz-run <folder> --study "Jena mouse APAP" --species mouse --substance apap [--hours-after-dose 20] \
        [--lobes lll=LLL,ml=ML,rl=RL,cl=CL] [--dose-unknown 999] --out <run folder> [--check]

Writes into <out> only. A rerun into the same <out> skips the work already done.
1. Slide list: every file name and header under <folder> (subfolders too), one row per animal and lobe with the stains
   found; slides/ (a link and a sidecar per readable slide, named by stem), slides.tsv (one row per file with its
   status), slides.json. A name that does not fit the pattern stops the run before anything is written; files in
   other formats are listed as skipped, slides with a broken header as unreadable. --check stops here.
2. Registration: every other stain onto the reference of its animal and lobe, its H&E, else its slide of the next
   --reference stain (registration/pipeline.py: outline rigid, then DeepFlow non-rigid), each pair graded Excellent,
   Good, Fair or Bad by its outline Dice, into registration/, its log in registration.log. Blocks with a record are not
   run again.
3. Necrosis map on every H&E: tiles (scripts/export_field_tiles.py, CPU, several slides at once), the map on the next
   free GPU (ml/predict_slide_patches.py with the --model folder, colour matched onto its stain reference, the encoder
   from its hf/ cache with downloads off; the same pass writes the encoder's attention), the tiles removed; then the
   calls and areas (scripts/necrosis_slides.py) once every H&E has a map. necrosis/maps/ (maps and attention),
   necrosis/calls/ (necrosis_slides.json), a log per slide in necrosis/logs/. Finished maps and calls are kept on a
   rerun.
4. Readout: the relative DAB readout of every registered stained slide, split by the H&E's necrosis map; a block
   without an H&E is read out on its reference without the split (scripts/dab_readout.py) into readout/, its log
   in readout.log; kept on a rerun once its record exists.
5. Results: results.tsv, one row per dose, animal and lobe (tissue, necrotic share, each stain's grade and positive
   share), and results.png / results.pdf (necrotic share per dose and per lobe, each stain's positive share per dose).
6. View: view/, every slide with its newest sidecar, the non-rigid fields and the maps (with the attention) as
   predictions/, for slideviz-view --data <out>/view; each sidecar lists its maps under layers (id, sha256, writer,
   code, settings, inputs). Its links are relative, so a computer that mounts the disk holding the run folder and the
   slides (sshfs gpu1:/data) opens it as well.
After every step, report.html in <out> (slideviz.report): the state of each step with tables and pictures; a report
that cannot be written is logged and the run goes on.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import queue
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

from slideviz import log
from slideviz.analysis.outline import grade
from slideviz.data.provenance import attach_layers, code_version, describe_layer
from slideviz.data.registration import DEFAULT_REFERENCE, block_references
from slideviz.data.schema import (
    LAYER_SUFFIX,
    Condition,
    Modality,
    Slide,
    Species,
    Stain,
    layer_kind,
    lobe_rank,
)
from slideviz.io.crop import SUFFIX as CROP_SUFFIX
from slideviz.io.crop import read_crop
from slideviz.io.reader import BACKENDS, slide_info, suffix_of

logger = logging.getLogger(__name__)

PATTERN = "<dose>mg_<animal>_<lobe>_<stain>.<format>"
EXAMPLE = "000mg_m01_left_he.ndpi"
# the lowercased name without its format suffix; animal and lobe are letters, digits and hyphens
NAME = re.compile(r"(?P<dose>\d+)mg_(?P<animal>[a-z0-9-]+)_(?P<lobe>[a-z0-9-]+)_(?P<stain>[a-z0-9]+)")
TOKEN = re.compile(r"[a-z0-9-]+")
STAINS = [s.value for s in Stain]
# names left out of the walk: hidden, Synology metadata (@eaDir) and recycle bins (#recycle)
SKIP = (".", "@", "#")
# scanner pixel sizes in um; a header outside this range holds no physical scale (e.g. 72 dpi)
PIXEL_UM = (0.05, 5.0)
REPO = Path(__file__).resolve().parents[2]
REGISTRATION = REPO / "registration" / "pipeline.py"
TILES = REPO / "scripts" / "export_field_tiles.py"
CALLS = REPO / "scripts" / "necrosis_slides.py"
ML = REPO / "ml"
# the shared model folder on gpu1 (copy on the NAS: image.analysis/slideviz_models/)
MODEL = Path(os.environ.get("SLIDEVIZ_MODEL", "/data/slideviz/models/necrosis_map_2026-11-22"))
NECROSIS_RECORD = "necrosis_slides.json"
READOUT = REPO / "scripts" / "dab_readout.py"
READOUT_RECORDS = ("dab_readout.json", "cyp2e1_readout.json")  # the readout's record, the current name first
# the HTML report after a step (slideviz.report) is stopped after this long
REPORT_TIMEOUT_S = 1800
# Okabe-Ito, readable with colour vision deficiency; markers tell lobes apart as well
COLOURS = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#000000"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
TABLE = ["original_name", "stem", "dose_mg_per_kg", "animal", "lobe", "stain", "pixel_size_um", "width", "height",
         "scenes", "status", "source_path"]


def find_files(folder: Path) -> tuple[list[Path], list[dict]]:
    """Every file under folder (linked folders once, a .zarr store as one file) and a row per unlistable folder."""
    found: list[Path] = []
    failed: list[dict] = []
    seen: set[Path] = set()

    def failure(err: OSError) -> None:
        """Record a folder the walk could not list."""
        path = Path(err.filename)
        failed.append({"path": path, "original_name": path.name, "suffix": "",
                       "status": f"unreadable folder: {err.strerror}"})

    for root, dirs, files in os.walk(folder, onerror=failure, followlinks=True):
        here = Path(root)
        if here.resolve() in seen:
            dirs[:] = []
            continue
        seen.add(here.resolve())
        stores = [d for d in dirs if suffix_of(Path(d)) in BACKENDS and not d.startswith(SKIP)]
        found += [here / d for d in stores]
        dirs[:] = [d for d in dirs if d not in stores and not d.startswith(SKIP)]
        found += [here / f for f in files if not f.startswith(SKIP)]
    return sorted(found), failed


def parse(path: Path) -> dict:
    """The name's dose, animal, lobe and stain; a problem when it does not fit; a skip status for other formats."""
    suffix = suffix_of(path)
    row = {"path": path, "original_name": path.name, "suffix": suffix}
    if suffix not in BACKENDS:
        return row | {"status": f"skipped: no reader for '{suffix or path.name}'"}
    base = path.name[: len(path.name) - len(suffix)].lower().removesuffix(".ome")
    match = NAME.fullmatch(base)
    if match is None:
        return row | {"problem": f"does not fit {PATTERN}"}
    if match["stain"] not in STAINS:
        return row | {"problem": f"unknown stain '{match['stain']}' (known: {', '.join(STAINS)})"}
    return row | {"dose_mg_per_kg": int(match["dose"]), "animal": match["animal"], "lobe": match["lobe"],
                  "stain": match["stain"]}


def mark_clashes(rows: list[dict], folder: Path) -> None:
    """Give a problem to a slide named with the same dose, animal, lobe and stain as an earlier one."""
    first: dict[tuple, str] = {}
    for r in rows:
        if "stain" not in r:
            continue
        key = (r["dose_mg_per_kg"], r["animal"], r["lobe"], r["stain"])
        if key in first:
            r["problem"] = f"same dose, animal, lobe and stain as {first[key]}"
        first.setdefault(key, str(r["path"].relative_to(folder)))


def read_header(row: dict) -> dict:
    """The slide's pixel size, level-0 size and scene count, or the status of a header that cannot be used."""
    try:
        info = slide_info(row["path"])
    except Exception as err:  # noqa: BLE001, a damaged or foreign file raises its reader library's own error
        return {"status": f"unreadable: {type(err).__name__}: {err}"}
    size = round(info.pixel_size_um, 6)
    if not PIXEL_UM[0] <= size <= PIXEL_UM[1]:
        return {"status": f"unusable: pixel size {info.pixel_size_um:g} um in the header, outside "
                          f"{PIXEL_UM[0]} to {PIXEL_UM[1]} um"}
    return {"pixel_size_um": size, "width": info.width, "height": info.height, "scenes": info.n_scenes}


def corrected(row: dict) -> str | None:
    """Why a lobe slide's animal differs from its lab file's name, as its crop file states; None for other files."""
    return read_crop(row["path"]).get("animal_id_corrected") if row["suffix"] == CROP_SUFFIX else None


def sidecar(r: dict, args: argparse.Namespace) -> dict:
    """The slide's sidecar without empty fields, checked against the Slide model."""
    dose = None if r["dose_mg_per_kg"] == args.dose_unknown else r["dose_mg_per_kg"]
    car = {"file": r["stem"] + r["suffix"], "study": args.study, "species": args.species,
           "condition": "control" if dose == 0 else args.substance.upper(), "substance": args.substance,
           "dose_mg_per_kg": dose, "hours_after_dose": args.hours_after_dose, "animal_id": r["animal"],
           "animal_id_corrected": corrected(r), "stain": r["stain"], "modality": args.modality,
           "serial_block": r["block"], "original_name": r["original_name"],
           "lobe": args.lobes.get(r["lobe"], r["lobe"]), "pixel_size_um": r["pixel_size_um"],
           "source_path": r["source_path"]}
    car = {k: v for k, v in car.items() if v is not None}
    Slide.model_validate(car)
    return car


def planned(rows: list[dict]) -> dict[str, tuple[str, str]]:
    """Every entry slides/ should hold: a link name to its target, a sidecar name to its text."""
    want = {}
    for r in rows:
        if r.get("status", "").startswith("ok"):
            want[r["stem"] + r["suffix"]] = ("link", r["source_path"])
            want[r["stem"] + ".json"] = ("text", json.dumps(r["sidecar"], indent=1) + "\n")
    return want


def conflicts(want: dict[str, tuple[str, str]], folder: Path) -> list[str]:
    """Entries already in folder that are not in the plan or differ from it, each with which of the two."""
    if not folder.exists():
        return []
    bad = []
    for p in sorted(folder.iterdir()):
        kind, value = want.get(p.name, ("", ""))
        if not kind:
            bad.append(f"{p.name} (no slide of this run gives it)")
        elif kind == "link" and not (p.is_symlink() and os.readlink(p) == value):
            bad.append(f"{p.name} (links to another file)")
        elif kind == "text" and not (not p.is_symlink() and p.is_file() and p.read_text() == value):
            bad.append(f"{p.name} (another sidecar text)")
    return bad


def write(want: dict[str, tuple[str, str]], folder: Path) -> None:
    """Create the planned links and sidecars that folder does not hold yet."""
    folder.mkdir(parents=True, exist_ok=True)
    for name, (kind, value) in want.items():
        target = folder / name
        if target.is_symlink() or target.exists():
            continue
        if kind == "link":
            target.symlink_to(value)
        else:
            target.write_text(value)


def overview(rows: list[dict]) -> list[str]:
    """One line per dose, animal and lobe with an x for each stain found."""
    ok = [r for r in rows if r.get("status", "").startswith("ok")]
    stains = [s for s in STAINS if any(r["stain"] == s for r in ok)]
    blocks = sorted({(r["dose_mg_per_kg"], r["animal"], r["lobe"]) for r in ok})
    wa = max([len("animal")] + [len(b[1]) for b in blocks])
    wl = max([len("lobe")] + [len(b[2]) for b in blocks])
    lines = [f"{'dose':>7}  {'animal':<{wa}}  {'lobe':<{wl}}  " + "  ".join(f"{s:>6}" for s in stains)]
    for b in blocks:
        have = {r["stain"] for r in ok if (r["dose_mg_per_kg"], r["animal"], r["lobe"]) == b}
        marks = "  ".join(f"{'x' if s in have else '-':>6}" for s in stains)
        dose = f"{b[0]:03d}mg"
        lines.append(f"{dose:>7}  {b[1]:<{wa}}  {b[2]:<{wl}}  {marks}")
    return lines


def main() -> None:
    """Run every step in order; --check stops after the slide list."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path, help=f"slides named {PATTERN}, e.g. {EXAMPLE}")
    parser.add_argument("--study", required=True, help="the study the slides belong to, e.g. 'Jena mouse APAP'")
    parser.add_argument("--species", required=True, choices=[s.value for s in Species])
    parser.add_argument("--substance", required=True, help="what the dose is of, e.g. apap")
    parser.add_argument("--dose-unknown", type=int, default=None,
                        help="the dose in the names that stands for an unknown dose, e.g. 999; its sidecars carry none")
    parser.add_argument("--lobes", type=lambda text: dict(pair.split("=", 1) for pair in text.split(",")), default={},
                        help="the lobe written into the sidecars per lobe token of the names, comma-separated "
                             "token=lobe pairs, e.g. lll=LLL,ml=ML,rl=RL,cl=CL; tokens not listed are written as "
                             "they are")
    parser.add_argument("--hours-after-dose", type=float, default=None,
                        help="hours from dosing to sampling, written into every sidecar, e.g. 20")
    parser.add_argument("--modality", default=Modality.BRIGHTFIELD.value, choices=[m.value for m in Modality])
    parser.add_argument("--out", type=Path, required=True, help="run folder; nothing is written anywhere else")
    parser.add_argument("--workers", type=int, default=8, help="headers read at once")
    parser.add_argument("--jobs", type=int, default=max(1, min(10, (os.cpu_count() or 8) // 8)),
                        help="blocks registered at once (default: one per 8 cores, at most 10)")
    parser.add_argument("--model", type=Path, default=MODEL,
                        help=f"necrosis model folder (default {MODEL}, or SLIDEVIZ_MODEL)")
    parser.add_argument("--gpus", type=int, default=None, help="GPUs used for the necrosis map (default: all)")
    parser.add_argument("--tile-jobs", type=int, default=max(1, min(16, (os.cpu_count() or 16) // 16)),
                        help="slides cut into tiles at once (default: one per 16 cores, at most 16)")
    parser.add_argument("--reference", type=lambda text: text.split(","), default=list(DEFAULT_REFERENCE),
                        help="stains tried in order for each animal and lobe's reference, comma-separated "
                             "(default he), e.g. he,cyp3a4")
    parser.add_argument("--check", action="store_true", help="stop after the slide list")
    args = parser.parse_args()
    if args.modality != Modality.BRIGHTFIELD.value:
        parser.error(f"{args.modality} slides are not read: the tissue masks, crop fill and DAB readout take RGB "
                     "brightfield")
    log.setup()
    unknown = [s for s in args.reference if s not in STAINS]
    if unknown:
        sys.exit(f"--reference: no stain {', '.join(unknown)} (known: {', '.join(STAINS)})")

    folder, out = args.folder.resolve(), args.out.resolve()
    if not folder.is_dir():
        sys.exit(f"no folder {folder}")
    if out == folder or folder in out.parents:
        sys.exit(f"--out {out} lies inside {folder}; give a run folder outside it")
    if not TOKEN.fullmatch(args.substance):
        sys.exit(f"--substance '{args.substance}': lowercase letters, digits and hyphens only")
    if args.substance.upper() not in {c.value for c in Condition}:
        sys.exit(f"--substance '{args.substance}': no condition {args.substance.upper()} in the schema "
                 f"(known: {', '.join(c.value for c in Condition)})")
    # a run folder keeps the --reference of its first run; slides.json from before the option means he
    written = out / "slides.json"
    earlier = json.loads(written.read_text()).get("reference", list(DEFAULT_REFERENCE)) if written.exists() else None
    if earlier is not None and earlier != args.reference:
        sys.exit(f"{written} was written with --reference {','.join(earlier)}; give a new --out")

    # the ml and registration projects run uv in their own venvs; this one's VIRTUAL_ENV only makes uv warn there
    os.environ.pop("VIRTUAL_ENV", None)
    ok = slide_list(args, folder, out)
    reported(out)
    if args.check:
        logger.info("--check: stopped after the slide list; report %s", out / "report.html")
        return
    register(ok, out, args.jobs, args.reference)
    reported(out)
    necrosis(ok, out, args.model.resolve(), args.gpus, args.tile_jobs)
    reported(out)
    readout(ok, out)
    reported(out)
    results(ok, out)
    reported(out)
    view(ok, out)
    reported(out)
    logger.info("report: %s", out / "report.html")


def reported(out: Path) -> None:
    """Rewrite the run's HTML report in a child process; a failure or timeout is logged and the run goes on."""
    log_path = out / "report.log"
    try:
        code = run_quiet([sys.executable, "-m", "slideviz.report", str(out)], log_path, REPO, timeout=REPORT_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        logger.warning("the HTML report took over %d s and was stopped; see %s", REPORT_TIMEOUT_S, log_path)
        return
    if code:
        logger.warning("the HTML report could not be written (exit %d); see %s", code, log_path)


def readout_record(folder: Path) -> Path:
    """The readout record in folder under either of READOUT_RECORDS, the current name when neither exists."""
    found = [folder / name for name in READOUT_RECORDS if (folder / name).exists()]
    return found[0] if found else folder / READOUT_RECORDS[0]


def readout(ok: list[dict], out: Path) -> None:
    """Step 4: the relative DAB readout of every registered stained slide, split by the H&E's necrosis map."""
    stains = sorted({r["stain"] for r in ok if r["stain"] != Stain.HE.value})
    registered, target = out / "registration" / "slides", out / "readout"
    if not stains or not registered.is_dir():
        logger.info("step 4, readout: no registered stained slide")
        return
    if readout_record(target).exists():
        logger.info("step 4, readout: kept, %s", readout_record(target))
        return
    logger.info("step 4, readout of %s", ", ".join(stains))
    command = [sys.executable, str(READOUT), "--slides", str(registered), "--stain", *stains, "--out", str(target),
               "--workers", str(max(1, min(10, (os.cpu_count() or 8) // 16))), "--sheet",
               str(target / "contact_sheet.png")]
    calls = out / "necrosis" / "calls"
    if (calls / NECROSIS_RECORD).exists():
        command += ["--necrosis", str(calls)]
    code = run_quiet(command, out / "readout.log", REPO)
    if code:
        logger.error("the readout exited %d; see %s", code, out / "readout.log")
        return
    measured = json.loads(readout_record(target).read_text())["slides_measured"]
    logger.info("readout: %d slides, %s", len(measured), readout_record(target))


def results(ok: list[dict], out: Path) -> None:
    """Step 5: one row per dose, animal and lobe with the necrotic share and each stain's readout, and the figure."""
    path = out / "necrosis" / "calls" / NECROSIS_RECORD
    necrotic = {r["slide"]: r for r in json.loads(path.read_text())["slides"]} if path.exists() else {}
    path = readout_record(out / "readout")
    measured = json.loads(path.read_text())["slides_measured"] if path.exists() else {}
    registered = {row["slide"]: row for row in recorded(out / "registration" / "pipeline.json")}
    references = {row["reference"] for row in registered.values()}
    blocks: dict[str, list[dict]] = {}
    for r in ok:
        blocks.setdefault(r["block"], []).append(r)
    rows = []
    for block, slides in sorted(blocks.items()):
        row = {"dose_mg_per_kg": slides[0]["dose_mg_per_kg"], "animal": slides[0]["animal"],
               "lobe": slides[0]["sidecar"].get("lobe"), "block": block, "tissue_mm2": None, "necrotic_pct": None}
        for s in sorted(slides, key=lambda s: STAINS.index(s["stain"])):
            if s["stain"] == Stain.HE.value:
                if s["stem"] in necrotic:
                    row["tissue_mm2"] = necrotic[s["stem"]]["tissue_mm2"]
                    row["necrotic_pct"] = round(100 * necrotic[s["stem"]]["area_E"], 2)
                continue
            reg = registered.get(s["stem"], {})
            # rows written before grades are graded from their 4-place Dice
            row[f"{s['stain']}_grade"] = ("reference" if s["stem"] in references else None if not reg
                                          else "error" if "failed" in reg
                                          else reg.get("grade") or grade(reg["outline_dice"]))
            row[f"{s['stain']}_positive_pct"] = measured.get(s["stem"], {}).get("positive_pct")
            row[f"{s['stain']}_positive_surviving_pct"] = measured.get(s["stem"], {}).get("positive_surviving_pct")
        rows.append(row)
    rows.sort(key=lambda row: (row["dose_mg_per_kg"], row["animal"], lobe_rank(row["lobe"])))
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with (out / "results.tsv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, columns, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    figure(rows, out)
    logger.info("step 5, results: %d animal-lobe rows, %s and results.png / .pdf", len(rows), out / "results.tsv")


def figure(rows: list[dict], out: Path) -> None:
    """Necrotic share per dose and per lobe, and each stain's positive share per dose, as results.png and .pdf."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    doses = sorted({r["dose_mg_per_kg"] for r in rows})
    lobes = sorted({r["lobe"] for r in rows}, key=lobe_rank)
    stains = [k.removesuffix("_positive_pct") for k in rows[0] if k.endswith("_positive_pct")] if rows else []
    necrotic = ("necrotic_pct", "necrotic share of tissue (%)")
    panels = [(*necrotic, "dose"), (*necrotic, "lobe"),
              *[(f"{s}_positive_pct", f"{s.upper()} positive share (%)", "dose") for s in stains]]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 3.8), squeeze=False)
    for ax, (key, label, by) in zip(axes[0], panels):
        # x by dose with one series per lobe, or x by lobe with one series per dose
        groups, series = (doses, lobes) if by == "dose" else (lobes, doses)
        on_x, in_series = ("dose_mg_per_kg", "lobe") if by == "dose" else ("lobe", "dose_mg_per_kg")
        for k, name in enumerate(series):
            points = [r for r in rows if r[in_series] == name and r.get(key) is not None]
            x = [groups.index(r[on_x]) + 0.08 * (k - (len(series) - 1) / 2) for r in points]
            ax.scatter(x, [r[key] for r in points], marker=MARKERS[k % len(MARKERS)], s=28,
                       color=COLOURS[k % len(COLOURS)], edgecolor="black", linewidth=0.4,
                       label=name if by == "dose" else f"{name} mg/kg", zorder=3)
        for g, group in enumerate(groups if by == "dose" else []):  # a mean per lobe would mix the doses
            values = [r[key] for r in rows if r.get(key) is not None and r[on_x] == group]
            if values:
                ax.hlines(sum(values) / len(values), g - 0.3, g + 0.3, color="black", linewidth=1.2, zorder=2)
        ax.set_xticks(range(len(groups)), [f"{g}" for g in groups])
        ax.set_xlabel("dose (mg/kg)" if by == "dose" else "lobe")
        ax.set_ylabel(label)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].legend(title="lobe", frameon=False, fontsize=8)
    axes[0][1].legend(title="dose", frameon=False, fontsize=8)
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(out / f"results.{suffix}", dpi=200)
    plt.close(fig)


def relink(path: Path, target: Path) -> None:
    """Point path at target by a relative link, replacing an older link and never a file."""
    if path.is_symlink():
        path.unlink()
    elif path.exists():
        raise SystemExit(f"{path} is a file, not a link; the view folder holds links and sidecar copies only")
    path.symlink_to(os.path.relpath(target, path.parent))


def view(ok: list[dict], out: Path) -> None:
    """Step 6: view/ with every slide, its newest sidecar, the non-rigid fields and the maps under predictions/."""
    folder, registered = out / "view", out / "registration" / "slides"
    (folder / "predictions").mkdir(parents=True, exist_ok=True)
    for r in ok:
        relink(folder / f"{r['stem']}{r['suffix']}", Path(r["source_path"]))
        newest = registered / f"{r['stem']}.json"
        source = newest if newest.exists() else out / "slides" / f"{r['stem']}.json"
        (folder / f"{r['stem']}.json").write_text(source.read_text())
    if (registered / "transforms").is_dir():
        relink(folder / "transforms", registered / "transforms")
    shown = [*sorted((out / "necrosis" / "calls").glob("*_necrosis.npz")),
             *sorted((out / "necrosis" / "calls").glob(NECROSIS_RECORD)),
             *sorted((out / "necrosis" / "maps").glob("*_attention.npz")),
             *sorted((out / "readout").glob("*_readout.npz")),
             *[p for p in [readout_record(out / "readout")] if p.exists()]]
    for path in shown:
        relink(folder / "predictions" / path.name, path)
    # a map named <stem><ending> goes into the layers of sidecar <stem>, with its checksum, writer and inputs
    stems, layers = {r["stem"] for r in ok}, {}
    for path in shown:
        kind = layer_kind(path.name)
        stem = path.name.removesuffix(LAYER_SUFFIX[kind]) if kind else None
        if stem in stems:
            layers.setdefault(stem, []).append(describe_layer(folder / "predictions" / path.name, folder))
    for stem, listed in layers.items():
        attach_layers(folder / f"{stem}.json", listed)
    logger.info("step 6, view: %d slides, %d maps and records, %d layers in %d sidecars; open with: "
                "uv run slideviz-view --data %s", len(ok), len(shown), sum(map(len, layers.values())), len(layers),
                folder)


def gpu_devices(limit: int | None) -> list[int]:
    """Torch device numbers of the GPUs to use: CUDA_VISIBLE_DEVICES when set, else every GPU nvidia-smi lists."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None:
        count = len([v for v in visible.split(",") if v.strip()])
    else:
        try:
            listed = subprocess.run(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
                                    capture_output=True, text=True, check=True).stdout
        except (OSError, subprocess.CalledProcessError):
            return []
        count = len(listed.split())
    return list(range(count if limit is None else min(limit, count)))


def run_quiet(command: list[str], log_path: Path, cwd: Path, env: dict | None = None,
              timeout: float | None = None) -> int:
    """Run a command with its output into log_path only; its exit code (TimeoutExpired after timeout seconds)."""
    with log_path.open("a") as log_file:
        log_file.write(f"\n=== {datetime.now(UTC).isoformat(timespec='seconds')}  {' '.join(command)}\n")
        log_file.flush()
        return subprocess.run(command, cwd=cwd, stdout=log_file, stderr=subprocess.STDOUT, env=env,
                              check=False, timeout=timeout).returncode


def necrosis_one(stem: str, out: Path, model: Path, slots: queue.Queue, env: dict) -> str:
    """Tiles, the map on the next free GPU, then the tiles removed, for one H&E; a status line."""
    base = out / "necrosis"
    tiles, maps, logs = base / "tiles" / stem, base / "maps", base / "logs"
    if (maps / f"{stem}_patch_slide.npz").exists():
        shutil.rmtree(tiles, ignore_errors=True)
        return f"{stem}: map kept"
    start = time.time()
    if not (tiles / "manifest.json").exists():
        shutil.rmtree(tiles, ignore_errors=True)
        # the training tiles' pixel size, so a slide from another scanner is cut to it
        trained_um = json.loads((model / "model.json").read_text())["tile"]["um_per_px"]
        command = [sys.executable, str(TILES), "--slides", str(out / "slides"), "--out", str(tiles), "--slide", stem,
                   "--tile-um-per-px", str(trained_um)]
        code = run_quiet(command, logs / f"tiles_{stem}.log", REPO)
        if code:
            return f"{stem}: tiles FAILED (exit {code}), see {logs / f'tiles_{stem}.log'}"
    gpu = slots.get()
    try:
        command = ["uv", "run", "--no-sync", "python", "predict_slide_patches.py", "--heads", str(model),
                   "--tiles", str(tiles), "--out", str(maps), "--device", f"cuda:{gpu}"]
        code = run_quiet(command, logs / f"map_{stem}.log", ML, env)
    finally:
        slots.put(gpu)
    if code:
        return f"{stem}: map FAILED (exit {code}), see {logs / f'map_{stem}.log'}"
    shutil.rmtree(tiles, ignore_errors=True)
    return f"{stem}: map done ({time.time() - start:.0f} s, cuda:{gpu})"


def necrosis(ok: list[dict], out: Path, model: Path, gpus: int | None, tile_jobs: int) -> None:
    """Step 3: the necrosis map on every H&E, then the calls and areas once every H&E has a map."""
    stems = sorted(r["stem"] for r in ok if r["stain"] == Stain.HE.value)
    base = out / "necrosis"
    calls = base / "calls"
    logger.info("step 3, necrosis map: %d H&E slides", len(stems))
    if (calls / NECROSIS_RECORD).exists():
        logger.info("necrosis: calls kept, %s", calls / NECROSIS_RECORD)
        return
    if not (model / "model.json").exists():
        logger.error("no model folder at %s (model.json missing); give --model or set SLIDEVIZ_MODEL", model)
        return
    devices = gpu_devices(gpus)
    if not devices:
        logger.error("no GPU found (nvidia-smi); the necrosis map needs one")
        return
    env = {**os.environ, "HF_HUB_OFFLINE": "1"}
    if (model / "hf").is_dir():
        env["HF_HUB_CACHE"] = str(model / "hf")
    (base / "logs").mkdir(parents=True, exist_ok=True)
    check = run_quiet(["uv", "run", "python", "-c", "import torch, timm"], base / "logs" / "env_check.log", ML, env)
    if check:
        logger.error("the ml environment cannot import torch and timm; see %s", base / "logs" / "env_check.log")
        return
    slots: queue.Queue = queue.Queue()
    for device in devices:
        slots.put(device)
    logger.info("necrosis: %d GPUs, %d slides cut into tiles at once, model %s", len(devices), tile_jobs, model)
    with ThreadPoolExecutor(max(1, tile_jobs)) as pool:
        jobs = [pool.submit(necrosis_one, stem, out, model, slots, env) for stem in stems]
        for k, job in enumerate(jobs, 1):
            logger.info("  %d/%d %s", k, len(stems), job.result())
    missing = [s for s in stems if not (base / "maps" / f"{s}_patch_slide.npz").exists()]
    if missing:
        logger.warning("necrosis: %d H&E without a map (%s); calls wait until every H&E has one, rerun to retry",
                       len(missing), ", ".join(missing))
        return
    command = [sys.executable, str(CALLS), "--slides", str(out / "slides"), "--maps", str(base / "maps"),
               "--out", str(calls), "--workers", str(max(1, min(len(stems), (os.cpu_count() or 8) // 16)))]
    code = run_quiet(command, base / "logs" / "calls.log", REPO)
    if code:
        logger.error("necrosis calls exited %d; see %s", code, base / "logs" / "calls.log")
        shutil.rmtree(calls, ignore_errors=True)
        return
    rows = json.loads((calls / NECROSIS_RECORD).read_text())["slides"]
    logger.info("necrosis: %d slides, necrotic share of tissue %.1f to %.1f %%; %s", len(rows),
                100 * min(r["area_E"] for r in rows), 100 * max(r["area_E"] for r in rows), calls / NECROSIS_RECORD)


def run_logged(command: list[str], log_path: Path, cwd: Path) -> int:
    """Run a command with its output shown and added to log_path; its exit code."""
    with log_path.open("a") as log_file:
        log_file.write(f"\n=== {datetime.now(UTC).isoformat(timespec='seconds')}  {' '.join(command)}\n")
        with subprocess.Popen(command, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                              bufsize=1) as process:
            for line in process.stdout:
                log_file.write(line)
                log_file.flush()
                print(line, end="", flush=True)
    return process.returncode


def recorded(path: Path) -> list[dict]:
    """The slide rows of a registration run record, none when it does not exist."""
    return json.loads(path.read_text()).get("slides", []) if path.exists() else []


def register(ok: list[dict], out: Path, jobs: int, reference: list[str]) -> None:
    """Register every block with a reference and another slide that the run record does not hold yet."""
    stains: dict[str, dict[str, str]] = {}
    for r in ok:
        stains.setdefault(r["block"], {})[r["stem"]] = r["stain"]
    blocks = sorted(block_references(stains, reference))
    record = out / "registration" / "pipeline.json"
    done = {row["block"] for row in recorded(record)}
    todo = [b for b in blocks if b not in done]
    logger.info("step 2, registration: %d blocks, %d done before, %d to run", len(blocks), len(done & set(blocks)),
                len(todo))
    if todo:
        command = [sys.executable, str(REGISTRATION), *todo, "--slides", str(out / "slides"),
                   "--out", str(out / "registration"), "--jobs", str(jobs), "--reference", ",".join(reference)]
        code = run_logged(command, out / "registration.log", REPO)
        if code:
            logger.warning("the registration exited %d; see the lines above and %s", code, out / "registration.log")
    rows = [row for row in recorded(record) if row["block"] in blocks]
    failed = [row for row in rows if "failed" in row]
    logger.info("registration: %d of %d slides registered, record %s", len(rows) - len(failed), len(rows), record)
    for row in failed:
        logger.warning("  %s: %s", row["slide"], row["failed"])


def slide_list(args: argparse.Namespace, folder: Path, out: Path) -> list[dict]:
    """Step 1: names and headers read, overview printed, links, sidecars, table and record written; readable slides."""
    files, failed = find_files(folder)
    rows = [parse(p) for p in files] + failed
    mark_clashes(rows, folder)
    bad = [r for r in rows if "problem" in r]
    if bad:
        logger.error("%d file names need fixing; nothing was written:", len(bad))
        for r in bad:
            logger.error("  %s: %s", r["path"].relative_to(folder), r["problem"])
        logger.error("Name every slide %s, e.g. %s (controls are 000mg).", PATTERN, EXAMPLE)
        sys.exit(1)
    slides = [r for r in rows if "stain" in r]
    if not slides:
        sys.exit(f"no slides in {folder}; formats read: {', '.join(sorted(BACKENDS))}")

    logger.info("reading %d slide headers in %s", len(slides), folder)
    with ThreadPoolExecutor(args.workers) as pool:
        for r, head in zip(slides, pool.map(read_header, slides)):
            r.update(head)
    for r in slides:
        r["stem"] = (f"{args.species}_{args.substance}_{r['dose_mg_per_kg']:03d}mg_{r['animal']}_{r['lobe']}_"
                     f"{r['stain']}")
        r["block"] = f"{args.substance}_{r['dose_mg_per_kg']:03d}mg_{r['animal']}_{r['lobe']}"
        r["source_path"] = str(r["path"].resolve())
    with_he = {r["block"] for r in slides if r["stain"] == Stain.HE.value and "status" not in r}
    for r in slides:
        if "status" in r:
            continue
        notes = [] if r["block"] in with_he else ["no H&E for this animal and lobe"]
        notes += [f"{r['scenes']} scenes in one file"] if r["scenes"] > 1 else []
        r["status"] = "; ".join(["ok"] + notes)
        r["sidecar"] = sidecar(r, args)

    if not any(r["status"].startswith("ok") for r in slides):
        for r in slides:
            logger.error("  %s: %s", r["path"].relative_to(folder), r["status"])
        sys.exit(f"none of the {len(slides)} slides in {folder} could be read; nothing was written")

    want = planned(rows)
    clash = conflicts(want, out / "slides")
    if clash:
        for r in rows:
            if r["status"] != "ok":
                logger.warning("  %s: %s", r["path"].relative_to(folder), r["status"])
        logger.error("%s differs from this run in %d entries, e.g. %s; nothing was written. Give a new --out.",
                     out / "slides", len(clash), clash[0])
        sys.exit(1)
    write(want, out / "slides")
    with (out / "slides.tsv").open("w", newline="") as handle:
        table = csv.DictWriter(handle, TABLE, delimiter="\t", extrasaction="ignore", lineterminator="\n")
        table.writeheader()
        table.writerows({**r, "original_name": str(r["path"].relative_to(folder))} for r in rows)

    ok = [r for r in rows if r["status"].startswith("ok")]
    counts = {"files": len(rows), "slides": len(ok), "blocks": len({r["block"] for r in ok}),
              "skipped": sum(r["status"].startswith("skipped") for r in rows),
              "unreadable": sum(r["status"].startswith(("unreadable", "unusable")) for r in rows)}
    record = {"step": "slide list", "written": datetime.now(UTC).isoformat(timespec="seconds"),
              "code": code_version(Path(__file__)), "command": sys.argv, "folder": str(folder),
              "species": args.species, "substance": args.substance, "modality": args.modality,
              "reference": args.reference, **counts}
    (out / "slides.json").write_text(json.dumps(record, indent=1) + "\n")

    for line in overview(rows):
        logger.info(line)
    sizes = [r["pixel_size_um"] for r in ok]
    logger.info("%d slides in %d animal-lobe blocks; pixel size %.4f to %.4f um", counts["slides"], counts["blocks"],
                min(sizes, default=0.0), max(sizes, default=0.0))
    notes = [r for r in rows if r["status"] != "ok"]
    if notes:
        logger.warning("%d files to look at:", len(notes))
        for r in notes:
            logger.warning("  %s: %s", r["path"].relative_to(folder), r["status"])
    logger.info("written: %s/slides/ (links and sidecars), slides.tsv, slides.json", out)
    return ok


if __name__ == "__main__":
    main()
