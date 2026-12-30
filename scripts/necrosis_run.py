"""Necrosis maps and calls of the H&E slides in a folder, by the model folder or by the heads fitted without the animal.

    uv run --no-sync python scripts/necrosis_run.py --slides <sidecar folder> --out <run> [--model <model folder>]
    uv run --no-sync python scripts/necrosis_run.py --slides <sidecar folder> --out <run> --heads <heads folder> \
        --embeddings <embeddings folder> [--lumen <lumen maps folder>]

The first form writes <run>/necrosis/ (slideviz.run.necrosis). The second scores each slide with the head fitted
without its animal and writes <run>/necrosis_heldout/. Finished maps are kept on a rerun.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import queue
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from slideviz import resources, run

logger = logging.getLogger("necrosis_run")


def he_rows(slides: Path) -> list[dict]:
    """The H&E slides of the folder as rows for slideviz.run.necrosis."""
    rows = []
    for path in sorted(slides.glob("*.json")):
        data = json.loads(path.read_text())
        if isinstance(data, dict) and "file" in data and not data.get("excluded") and data.get("stain") == "he":
            rows.append({"stem": path.name.removesuffix(".json"), "stain": "he"})
    return rows


def held_out_one(stem: str, base: Path, slides: Path, args: argparse.Namespace, slots: queue.Queue, env: dict,
                 trained_um: float) -> str:
    """Tiles, the held-out map on the next free GPU, then the tiles removed, for one H&E; a status line."""
    tiles, maps, logs = base / "tiles" / stem, base / "maps", base / "logs"
    if (maps / f"{stem}_patch_slide.npz").exists():
        shutil.rmtree(tiles, ignore_errors=True)
        return f"{stem}: map kept"
    start = time.time()
    if not (tiles / "manifest.json").exists():
        shutil.rmtree(tiles, ignore_errors=True)
        command = [sys.executable, str(run.TILES), "--slides", str(slides), "--out", str(tiles), "--slide", stem,
                   "--tile-um-per-px", str(trained_um),
                   "--workers", str(resources.cores_per_job(args.tile_jobs))]
        if run.run_quiet(command, logs / f"tiles_{stem}.log", run.REPO):
            return f"{stem}: tiles FAILED, see {logs / f'tiles_{stem}.log'}"
    gpu = slots.get()
    try:
        command = ["uv", "run", "--no-sync", "python", "predict_slide_patches.py", "--heads", str(args.heads),
                   "--embeddings", str(args.embeddings), "--tiles", str(tiles), "--out", str(maps),
                   "--device", f"cuda:{gpu}"]
        code = run.run_quiet(command, logs / f"map_{stem}.log", run.ML, env)
    finally:
        slots.put(gpu)
    if code:
        return f"{stem}: map FAILED (exit {code}), see {logs / f'map_{stem}.log'}"
    shutil.rmtree(tiles, ignore_errors=True)
    return f"{stem}: map done ({time.time() - start:.0f} s, cuda:{gpu})"


def held_out(stems: list[str], out: Path, args: argparse.Namespace) -> int:
    """The held-out map of every H&E, then the calls and areas; the exit code."""
    base = out / "necrosis_heldout"
    for folder in ("maps", "logs", "tiles"):
        (base / folder).mkdir(parents=True, exist_ok=True)
    trained_um = json.loads((args.model / "model.json").read_text())["tile"]["um_per_px"]
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "HF_HUB_CACHE": str(args.model / "hf")}
    slots: queue.Queue = queue.Queue()
    for device in resources.gpus(args.gpus):
        slots.put(device)
    with ThreadPoolExecutor(max(1, args.tile_jobs)) as pool:
        jobs = [pool.submit(held_out_one, stem, base, out / "slides", args, slots, env, trained_um) for stem in stems]
        for k, job in enumerate(jobs, 1):
            logger.info("  %d/%d %s", k, len(stems), job.result())
    missing = [s for s in stems if not (base / "maps" / f"{s}_patch_slide.npz").exists()]
    if missing:
        logger.error("no map for %s", ", ".join(missing))
        return 1
    command = [sys.executable, str(run.CALLS), "--slides", str(out / "slides"), "--maps", str(base / "maps"),
               "--out", str(base / "calls"), "--workers", str(resources.workers())]
    if args.lumen:
        command += ["--lumen", str(args.lumen)]
    code = run.run_quiet(command, base / "logs" / "calls.log", run.REPO)
    logger.info("calls exit %d, %s", code, base / "calls" / run.NECROSIS_RECORD)
    return code


def main() -> None:
    """Link the slides into the run folder and run the maps and calls by the chosen route."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--slides", type=Path, required=True, help="folder of slides with their sidecars")
    parser.add_argument("--out", type=Path, required=True, help="run folder")
    parser.add_argument("--model", type=Path, default=run.MODEL, help="model folder with model.json and hf/")
    parser.add_argument("--heads", type=Path, help="folder of the heads fitted with one animal left out each")
    parser.add_argument("--embeddings", type=Path, help="with --heads: the training embeddings that name the animals")
    parser.add_argument("--lumen", type=Path, help="with --heads: folder of lumen maps for the calls")
    parser.add_argument("--gpus", type=int, default=None, help="GPUs used (default: all)")
    parser.add_argument("--tile-jobs", type=int, default=resources.workers(gb_each=run.TILE_JOB_GB),
                        help="slides cut into tiles at once (default: from the cores and free memory)")
    args = parser.parse_args()
    if args.heads and not args.embeddings:
        parser.error("--heads needs --embeddings")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    args.out.mkdir(parents=True, exist_ok=True)
    if not (args.out / "slides").exists():
        (args.out / "slides").symlink_to(args.slides.resolve())
    rows = he_rows(args.slides)
    logger.info("%d H&E slides, code %s", len(rows), run.code_version(Path(__file__)))
    if args.heads:
        sys.exit(held_out([r["stem"] for r in rows], args.out, args))
    run.necrosis(rows, args.out, args.model, args.gpus, args.tile_jobs)


if __name__ == "__main__":
    main()
