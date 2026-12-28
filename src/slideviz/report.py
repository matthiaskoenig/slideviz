"""The HTML report of a slideviz-run folder: one offline page from the files in the folder, rewritten after every step.

    uv run slideviz-report <run folder>

Reads slides.json and slides.tsv (step 1), registration/pipeline.json and each pair's outline overlap picture (step 2),
necrosis/maps/ and necrosis/calls/necrosis_slides.json (step 3), readout/dab_readout.json (or cyp2e1_readout.json) and
its contact sheet (step 4), results.tsv and results.png (step 5) and view/ (step 6); a step without its files shows as
not run, so a running or stopped run shows how far it got. Writes <run>/report.html and its pictures to <run>/report/:
the overlap per registered pair and each H&E with the necrosis map, JPEG, made once per source file. Inline style and
script, pictures and records by relative path: the page needs no internet and moves with the run folder.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import logging
import os
import shlex
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

FOLDER = "report"
THUMB_PX = 900
JPEG_QUALITY = 85
WORKERS = 8
# the necrosis map as the viewer draws it (prediction.CALL_LOOK)
CALL_RGB = np.array((0, 234, 248), np.float32)
CALL_OPACITY = 0.42
# a step whose log exists without its record: it failed, or it runs at this moment
UNFINISHED = "failed or still running"
STATUS = {"done": "#009E73", "partly done": "#E69F00", "failed": "#D55E00", "error": "#D55E00", UNFINISHED: "#D55E00",
          "not run": "#999999"}
# the data disk another computer mounts with sshfs to open the view folder
MOUNTED = Path("/data")

STYLE = """
:root { --ink: #1b1f24; --soft: #5b6472; --line: #dfe3e8; --bg: #f6f7f9; --accent: #0072B2; }
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--ink); \
font: 14px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; }
header { position: sticky; top: 0; z-index: 5; background: #fff; \
border-bottom: 1px solid var(--line); padding: 12px 24px 0; }
header h1 { margin: 0; font-size: 19px; }
header .sub { color: var(--soft); font-size: 12.5px; }
.badges { display: flex; flex-wrap: wrap; gap: 6px; margin: 8px 0; }
.badge { border: 1px solid var(--line); border-radius: 999px; padding: 1px 10px; \
font-size: 12px; background: var(--bg); }
nav { display: flex; flex-wrap: wrap; gap: 2px; align-items: center; }
nav a { padding: 6px 10px; color: var(--soft); text-decoration: none; font-weight: 600; font-size: 13px; }
nav a:hover { color: var(--ink); }
nav input { margin-left: auto; padding: 5px 10px; border: 1px solid var(--line); border-radius: 6px; min-width: 220px; }
main { max-width: 1500px; margin: 0 auto; padding: 8px 24px 40px; }
section { background: #fff; border: 1px solid var(--line); border-radius: 8px; padding: 6px 18px 14px; margin: 16px 0;
          scroll-margin-top: 170px; }
h2 { font-size: 16px; margin: 10px 0 6px; }
p.note { color: var(--soft); margin: 4px 0 8px; }
table { border-collapse: collapse; width: 100%; font-size: 13px; margin: 6px 0; }
th, td { border-bottom: 1px solid var(--line); padding: 3px 8px; text-align: left; white-space: nowrap; }
th { cursor: pointer; background: var(--bg); position: sticky; top: 0; }
td.num { text-align: right; font-variant-numeric: tabular-nums; }
tr.flag td { background: #fdf1e6; }
.dot { display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 6px; }
.scroll { overflow-x: auto; max-height: 520px; }
.grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(260px, 1fr)); gap: 10px; margin: 8px 0; }
.card { border: 1px solid var(--line); border-radius: 6px; padding: 6px; font-size: 12px; background: #fff; }
.card img, img.wide { width: 100%; cursor: zoom-in; display: block; }
img.wide { max-width: 1100px; }
code, pre { font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 12.5px; }
pre { background: var(--bg); padding: 8px 10px; border-radius: 6px; overflow-x: auto; }
dialog { border: none; padding: 0; max-width: 96vw; max-height: 94vh; }
dialog img { max-width: 96vw; max-height: 90vh; display: block; }
dialog p { margin: 4px 8px; font-size: 12px; }
a { color: var(--accent); }
"""

SCRIPT = """
const search = document.getElementById('search');
search.addEventListener('input', () => {
  const words = search.value.toLowerCase().split(/\\s+/).filter(Boolean);
  document.querySelectorAll('section:not(#steps) tbody tr, .card').forEach(el => {
    const text = el.textContent.toLowerCase();
    el.hidden = !words.every(w => text.includes(w));
  });
});
document.querySelectorAll('th').forEach(th => th.addEventListener('click', () => {
  const body = th.closest('table').querySelector('tbody');
  const k = [...th.parentNode.children].indexOf(th);
  const up = th.dataset.up !== '1'; th.dataset.up = up ? '1' : '0';
  const value = r => r.children[k] ? r.children[k].textContent.trim() : '';
  const num = s => (s !== '' && isFinite(s)) ? Number(s) : NaN;
  const rows = [...body.rows].sort((a, b) => {
    const x = num(value(a)), y = num(value(b));
    const c = (!isNaN(x) && !isNaN(y)) ? x - y : value(a).localeCompare(value(b));
    return up ? c : -c;
  });
  rows.forEach(r => body.appendChild(r));
}));
const dialog = document.getElementById('viewer');
document.querySelectorAll('img[data-full]').forEach(img => img.addEventListener('click', () => {
  dialog.querySelector('img').src = img.dataset.full;
  dialog.querySelector('p').textContent = img.alt;
  dialog.showModal();
}));
dialog.addEventListener('click', () => dialog.close());
"""


def read_json(path: Path) -> dict | None:
    """A JSON record, or None when it does not exist yet."""
    return json.loads(path.read_text()) if path.exists() else None


def read_tsv(path: Path) -> list[dict]:
    """The rows of a TSV, none when it does not exist yet."""
    if not path.exists():
        return []
    with path.open() as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def e(value: object) -> str:
    """Text escaped for HTML; empty for None."""
    return "" if value is None else html.escape(str(value))


def number(value: object, digits: int = 1) -> str:
    """A number rounded for a table cell, the text as is otherwise."""
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return e(value)


def table(head: list[str], rows: list[list[str]], flags: list[bool] | None = None,
          numeric: set[int] = frozenset()) -> str:
    """A sortable table; cells are given as HTML; flagged rows are tinted."""
    flags = flags or [False] * len(rows)
    out = ["<div class='scroll'><table><thead><tr>", *(f"<th>{e(h)}</th>" for h in head), "</tr></thead><tbody>"]
    for row, flag in zip(rows, flags, strict=True):
        cells = "".join(f"<td class='num'>{c}</td>" if k in numeric else f"<td>{c}</td>" for k, c in enumerate(row))
        out.append(f"<tr class='flag'>{cells}</tr>" if flag else f"<tr>{cells}</tr>")
    return "".join(out) + "</tbody></table></div>"


def status_cell(status: str) -> str:
    """A status word with its colour dot."""
    return f"<span class='dot' style='background:{STATUS.get(status, '#999999')}'></span>{e(status)}"


def fresh(target: Path, *sources: Path) -> bool:
    """Whether target exists and is not older than any source."""
    return target.exists() and all(target.stat().st_mtime >= s.stat().st_mtime for s in sources)


def save_jpeg(rgb: np.ndarray, target: Path) -> None:
    """An RGB array scaled to THUMB_PX on its long side, as JPEG, written whole or not at all."""
    from PIL import Image

    image = Image.fromarray(rgb.astype(np.uint8))
    scale = THUMB_PX / max(image.size)
    if scale < 1:
        image = image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))), Image.LANCZOS)
    with tempfile.NamedTemporaryFile(dir=target.parent, prefix=f".{target.stem}.", suffix=".jpg", delete=False) as f:
        image.save(f, format="JPEG", quality=JPEG_QUALITY)
    os.replace(f.name, target)


def overlap_picture(source: Path, target: Path) -> None:
    """The rigid step's outline overlap picture, scaled down."""
    from PIL import Image

    if not fresh(target, source):
        save_jpeg(np.asarray(Image.open(source).convert("RGB")), target)


def necrosis_picture(slide: Path, calls: Path, target: Path) -> None:
    """The H&E at the coarsest level at least THUMB_PX across, with the necrosis map in the viewer's colour."""
    from slideviz.analysis.prediction import calls_on_level
    from slideviz.io.reader import open_slide

    if fresh(target, calls):
        return
    _, levels = open_slide(slide)
    shapes = [level.shape[:2] for level in levels]
    index = next((k for k in range(len(shapes) - 1, -1, -1) if max(shapes[k]) >= THUMB_PX), 0)
    rgb = np.asarray(levels[index])[..., :3].astype(np.float32)
    necrotic, _, _ = calls_on_level(calls, shapes, index)
    rgb[necrotic] = (1 - CALL_OPACITY) * rgb[necrotic] + CALL_OPACITY * CALL_RGB
    save_jpeg(rgb, target)


def pictures(jobs: list[tuple], notes: list[str]) -> None:
    """Make every missing picture, a failed one noted and skipped."""

    def one(job: tuple) -> None:
        """One picture."""
        kind, *args = job
        try:
            (overlap_picture if kind == "overlap" else necrosis_picture)(*args)
        except Exception as err:  # noqa: BLE001, a picture must never stop the report
            notes.append(f"picture {args[-1].name}: {type(err).__name__}: {err}")

    with ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(one, jobs))


def rel(path: Path, run: Path) -> str:
    """A path relative to the run folder, for a link."""
    return html.escape(os.path.relpath(path, run), quote=True)


def figure(src: str, alt: str, full: str | None = None, cls: str = "") -> str:
    """An image that opens full size on click."""
    return f"<img class='{cls}' src='{src}' alt='{e(alt)}' data-full='{full or src}'>"


def slides_part(run: Path, rows: list[dict], record: dict | None) -> tuple[str, str, str]:
    """Step 1: status, details and the section."""
    if record is None:
        return "not run", "", ""
    ok = [r for r in rows if r.get("status", "").startswith("ok")]
    look = [r for r in rows if r.get("status") != "ok"]
    head = ["File", "Dose (mg/kg)", "Animal", "Lobe", "Stain", "Pixel (µm)", "Width", "Height", "Scenes", "Status"]
    cells = [[e(r["original_name"]), e(r.get("dose_mg_per_kg")), e(r.get("animal")), e(r.get("lobe")),
              e(r.get("stain")), e(r.get("pixel_size_um")), e(r.get("width")), e(r.get("height")),
              e(r.get("scenes")), e(r.get("status"))] for r in rows]
    details = (f"{len(ok)} slides in {record.get('blocks')} animal-lobe blocks; {len(look)} "
               f"{'file' if len(look) == 1 else 'files'} to look at")
    body = (f"<p class='note'>Folder <code>{e(record.get('folder'))}</code>; species {e(record.get('species'))}, "
            f"substance {e(record.get('substance'))}. Tinted rows: skipped, unreadable, or a note.</p>"
            + table(head, cells, [r.get("status") != "ok" for r in rows], {1, 5, 6, 7, 8}))
    return "done", details, body


def registration_part(run: Path, ok: list[dict], jobs: list, order: list[str]) -> tuple[str, str, str]:
    """Step 2: status, details and the section."""
    from slideviz.analysis.outline import GRADES, grade
    from slideviz.data.registration import block_references

    stains: dict[str, dict[str, str]] = {}
    for r in ok:
        stains.setdefault(r["block"], {})[r["stem"]] = r["stain"]
    references = block_references(stains, order)
    expected = sorted(stem for block, ref in references.items() for stem in stains[block] if stem != ref)
    record = read_json(run / "registration" / "pipeline.json")
    if not expected:
        return "not run", "no stained slide with one reference slide in its block", ""
    if record is None:
        log = run / "registration.log"
        if log.exists():
            return UNFINISHED, f"no record yet; <a href='{rel(log, run)}'>registration.log</a>", ""
        return "not run", f"{len(expected)} slides to register", ""
    rows = {r["slide"]: r for r in record.get("slides", []) if r["slide"] in expected}
    errors = [s for s, r in rows.items() if "failed" in r]
    head = ["Slide", "Onto", "Angle (°)", "Scale", "Outline Dice", "Grade", "Median (µm)", "p95 (µm)", "Time (s)",
            "Status"]
    cells, flags, cards = [], [], []
    ranks: dict[str, int] = dict.fromkeys(GRADES, 0)
    for stem in expected:
        r = rows.get(stem)
        state = "not run" if r is None else "error" if "failed" in r else "done"
        # rows without a grade are graded from their 4-place Dice
        rank = (r.get("grade") or grade(r["outline_dice"])
                if state == "done" and r.get("outline_dice") is not None else None)
        if state == "done" and rank is not None:
            ranks[rank] += 1
        cells.append([e(stem), e((r or {}).get("reference")), number((r or {}).get("angle_deg"), 2),
                      number((r or {}).get("scale"), 4), number((r or {}).get("outline_dice"), 4), e(rank),
                      number((r or {}).get("median_um")), number((r or {}).get("p95_um")),
                      e((r or {}).get("seconds")),
                      status_cell(state) + (f": {e(r['failed'])}" if state == "error" else "")])
        flags.append(state != "done" or rank == "Bad")
        source = run / "registration" / "rigid" / stem / f"{stem}_overlap.png"
        if r is not None and source.exists():
            target = run / FOLDER / f"overlap_{stem}.jpg"
            jobs.append(("overlap", source, target))
            line = (f"error: {e(r['failed'])}" if state == "error" else
                    f"{e(rank)}, Dice {number(r.get('outline_dice'), 3)}, median {number(r.get('median_um'))} µm")
            cards.append(f"<div class='card'>{figure(rel(target, run), stem, rel(source, run))}"
                         f"{e(stem)}<br>{line}</div>")
    done = len(rows) - len(errors)
    state = ("done" if len(rows) == len(expected) and not errors else "error" if rows and not done
             else "partly done" if rows else "not run")
    details = (f"{done} of {len(expected)} registered" + "".join(f", {n} {name}" for name, n in ranks.items() if n)
               + (f", {len(errors)} with an error" if errors else ""))
    *upper, lowest = GRADES
    cuts = ", ".join(f"{name} from {GRADES[name]:.2f}" for name in upper) + f", {lowest} below (tinted)"
    body = (f"<p class='note'>Every stain onto the reference of its animal and lobe, the first of "
            f"{e(', '.join(order))} it holds: outline rigid, then non-rigid. Grade from the outline Dice after the "
            f"rigid step: {cuts}. "
            "Median and p95: how far the non-rigid step moved points over the tissue. Pictures: tissue edges after "
            "the rigid step, reference magenta, stain green, grey where they meet.</p>"
            + table(head, cells, flags, {2, 3, 4, 6, 7, 8}) + f"<div class='grid'>{''.join(cards)}</div>")
    return state, details, body


def necrosis_part(run: Path, ok: list[dict], jobs: list) -> tuple[str, str, str]:
    """Step 3: status, details and the section."""
    stems = sorted(r["stem"] for r in ok if r["stain"] == "he")
    if not stems:
        return "not run", "no H&E", ""
    source = {r["stem"]: Path(r["source_path"]) for r in ok}
    maps = [s for s in stems if (run / "necrosis" / "maps" / f"{s}_patch_slide.npz").exists()]
    record = read_json(run / "necrosis" / "calls" / "necrosis_slides.json")
    called = {r["slide"]: r for r in (record or {}).get("slides", [])}
    if not maps and not called:
        return "not run", f"{len(stems)} H&E", ""
    head = ["H&E", "Tissue (mm²)", "Necrotic share (%)", "Cutoff", "Map", "Log"]
    cells, flags, cards = [], [], []
    for stem in stems:
        r = called.get(stem)
        log = run / "necrosis" / "logs" / f"map_{stem}.log"
        state = "done" if stem in maps else UNFINISHED if log.exists() else "not run"
        cells.append([e(stem), number((r or {}).get("tissue_mm2")),
                      number(100 * r["area_E"]) if r else "", number((r or {}).get("cutoff"), 3), status_cell(state),
                      f"<a href='{rel(log, run)}'>log</a>" if log.exists() else ""])
        flags.append(state != "done")
        calls = run / "necrosis" / "calls" / f"{stem}_necrosis.npz"
        if r is not None and calls.exists():
            target = run / FOLDER / f"necrosis_{stem}.jpg"
            jobs.append(("necrosis", source[stem], calls, target))
            cards.append(f"<div class='card'>{figure(rel(target, run), stem)}{e(stem)}<br>"
                         f"necrotic {number(100 * r['area_E'])} % of {number(r.get('tissue_mm2'))} mm²</div>")
    calls_log = run / "necrosis" / "logs" / "calls.log"
    missing = [s for s in stems if s not in called]
    state = ("done" if record is not None and not missing else "partly done" if record is not None
             else UNFINISHED if len(maps) == len(stems) and calls_log.exists() else "partly done")
    shares = [100 * c["area_E"] for s, c in called.items() if s in stems]
    details = f"{len(maps)} of {len(stems)} maps"
    if shares:
        details += f"; necrotic share {number(min(shares))} to {number(max(shares))} %"
    if record is not None and missing:
        details += f"; {len(missing)} H&amp;E not in the calls record (added after it was written)"
    elif record is None and len(maps) == len(stems) and calls_log.exists():
        details += f"; calls not written, <a href='{rel(calls_log, run)}'>calls.log</a>"
    elif record is None:
        details += "; calls when every map is done"
    body = ("<p class='note'>The necrosis map on every H&amp;E, in the viewer's colour; necrotic share = necrotic "
            "tissue over tissue without vessel lumina.</p>"
            + table(head, cells, flags, {1, 2, 3}) + f"<div class='grid'>{''.join(cards)}</div>")
    return state, details, body


def readout_part(run: Path) -> tuple[str, str, str]:
    """Step 4: status, details and the section."""
    record = read_json(run / "readout" / "dab_readout.json") or read_json(run / "readout" / "cyp2e1_readout.json")
    if record is None:
        log = run / "readout.log"
        if log.exists():
            return UNFINISHED, f"no record yet; <a href='{rel(log, run)}'>readout.log</a>", ""
        return "not run", "", ""
    measured = record.get("slides_measured", {})
    head = ["Slide", "Grade", "Stained tissue (mm²)", "Positive (%)", "Positive in surviving (%)",
            "Necrotic within stained tissue (%)"]
    cells = [[e(stem), e(r.get("grade")), number(r.get("tissue_mm2")), number(r.get("positive_pct")),
              number(r.get("positive_surviving_pct")), number(r.get("necrotic_pct"))]
             for stem, r in sorted(measured.items())]
    sheet = run / "readout" / "contact_sheet.png"
    references = record.get("references") or []
    body = ("<p class='note'>Relative DAB readout of every registered stained slide (positive share of its tissue), "
            "split by the H&amp;E's necrosis map; a block without an H&amp;E is measured on its reference's grid "
            "without the split. Tissue and necrotic share here are those of the stained section on its reference's "
            "grid; the necrotic share per animal and lobe is the H&amp;E's (step 3, results.tsv)."
            + (f" References, not measured: {len(references)}." if references else "") + "</p>"
            + table(head, cells, numeric={2, 3, 4, 5})
            + (figure(rel(sheet, run), "readout contact sheet", cls="wide") if sheet.exists() else ""))
    return "done", f"{len(measured)} slides", body


def results_part(run: Path) -> tuple[str, str, str]:
    """Step 5: status, details and the section."""
    rows = read_tsv(run / "results.tsv")
    if not rows:
        return "not run", "", ""
    head = list(rows[0])
    cells = [[e(r[k]) for k in head] for r in rows]
    picture = run / "results.png"
    links = " · ".join(f"<a href='{name}'>{name}</a>" for name in ("results.tsv", "results.pdf")
                       if (run / name).exists())
    body = (f"<p class='note'>One row per dose, animal and lobe. {links}</p>"
            + (figure("results.png", "results", cls="wide") if picture.exists() else "")
            + table(head, cells, numeric={k for k, h in enumerate(head) if h.endswith(("_pct", "_mm2", "_kg"))}))
    return "done", f"{len(rows)} animal-lobe rows", body


def view_part(run: Path) -> tuple[str, str, str]:
    """Step 6: status, details and the section."""
    folder = run / "view"
    if not folder.is_dir():
        return "not run", "", ""
    body = f"<pre>uv run slideviz-view --data {e(shlex.quote(str(folder)))}</pre>"
    links = [p for p in [*folder.iterdir(), *(folder / "predictions").glob("*")] if p.is_symlink()]
    outside = [p.name for p in links if not Path(os.path.realpath(p)).is_relative_to(MOUNTED)]
    if folder.is_relative_to(MOUNTED) and not outside:
        body += ("<p class='note'>From a laptop that mounts gpu1's /data (the links in view/ are relative):</p>"
                 f"<pre>mkdir -p ~/gpu1 &amp;&amp; sshfs gpu1:{MOUNTED} ~/gpu1\n"
                 f"uv run slideviz-view --data ~/gpu1/{e(shlex.quote(str(folder.relative_to(MOUNTED))))}</pre>")
    elif outside:
        body += (f"<p class='note'>{len(outside)} links in view/ lead outside {MOUNTED} (e.g. {e(outside[0])}), so a "
                 f"laptop mounting {MOUNTED} alone does not see those slides.</p>")
    return "done", f"<code>{e(folder)}</code>", body


def logs_part(run: Path) -> str:
    """Links to every log in the run folder."""
    logs = sorted([*run.glob("*.log"), *(run / "necrosis" / "logs").glob("*.log")])
    return "".join(f"<a href='{rel(p, run)}'>{e(p.relative_to(run))}</a><br>" for p in logs) or "no logs yet"


def write(run: Path) -> Path:
    """Write <run>/report.html and its pictures from the files in the run folder."""
    run = run.resolve()
    record = read_json(run / "slides.json")
    rows = read_tsv(run / "slides.tsv")
    if record is None:
        raise FileNotFoundError(f"{run} holds no slides.json; not a slideviz-run folder yet")
    ok = [r for r in rows if r.get("status", "").startswith("ok")]
    for r in ok:
        r["block"] = f"{record['substance']}_{int(r['dose_mg_per_kg']):03d}mg_{r['animal']}_{r['lobe']}"
    (run / FOLDER).mkdir(exist_ok=True)
    jobs: list[tuple] = []
    notes: list[str] = []
    parts = {"slides": ("1. Slide list", *slides_part(run, rows, record)),
             "registration": ("2. Registration", *registration_part(run, ok, jobs, record.get("reference", ["he"]))),
             "necrosis": ("3. Necrosis map", *necrosis_part(run, ok, jobs)),
             "readout": ("4. Readout", *readout_part(run)),
             "results": ("5. Results", *results_part(run)),
             "view": ("6. Viewer", *view_part(run))}
    pictures(jobs, notes)
    steps = table(["Step", "Status", "Details"], [[e(t), status_cell(s), d] for t, s, d, _ in parts.values()])
    badges = [f"{record.get('slides')} slides", f"{record.get('blocks')} blocks",
              *(f"{t.split('. ')[1]}: {e(s)}" for t, s, _, _ in parts.values())]
    written = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    sections = "".join(f"<section id='{k}'><h2>{e(t)}</h2>{body}</section>"
                       for k, (t, s, _, body) in parts.items() if body)
    note = ("<section><h2>Report notes</h2>" + "".join(f"<p class='note'>{e(n)}</p>" for n in notes) + "</section>"
            if notes else "")
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>slideviz run: {e(run.name)}</title>
<style>{STYLE}</style></head><body>
<header><h1>slideviz run: {e(run.name)}</h1>
<div class="sub">{e(run)} · code {e(record.get('code'))} · started {e(record.get('written'))} · report {written}</div>
<div class="badges">{''.join(f"<span class='badge'>{b}</span>" for b in badges)}</div>
<nav><a href="#steps">Steps</a>{''.join(f"<a href='#{k}'>{e(t.split('. ')[1])}</a>"
                                        for k, (t, _, _, b) in parts.items() if b)}
<a href="#logs">Logs</a><input id="search" type="search" placeholder="Search slides, animals, stains"></nav></header>
<main><section id="steps"><h2>Steps</h2>{steps}</section>{sections}{note}
<section id="logs"><h2>Logs</h2>{logs_part(run)}</section></main>
<dialog id="viewer"><img alt=""><p></p></dialog><script>{SCRIPT}</script></body></html>
"""
    target = run / "report.html"
    with tempfile.NamedTemporaryFile("w", dir=run, prefix=".report.", suffix=".html", delete=False) as handle:
        handle.write(page)
    os.chmod(handle.name, 0o664)
    os.replace(handle.name, target)
    return target


def main() -> None:
    """Write the report of one run folder."""
    from slideviz import log

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path, help="a slideviz-run --out folder")
    args = parser.parse_args()
    log.setup()
    try:
        path = write(args.run)
    except FileNotFoundError as err:
        sys.exit(str(err))
    logger.info("report: %s", path)


if __name__ == "__main__":
    main()
