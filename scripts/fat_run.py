"""Fat and micro-in-fat maps of the H&E slides in a folder, each slide by the heads fitted without its animal.

    uv run --no-sync python scripts/fat_run.py --slides <sidecar folder> --out <run> \
        --fat <fat heads> <their embeddings> --micro <micro-in-fat heads> <their embeddings> [--model <model folder>]

Per H&E: tiles (scripts/export_field_tiles.py --slide), both maps on the next free GPU
(ml/predict_slide_patches.py), then the tiles removed. A slide whose sidecar names an animal of the heads is scored
by the head fitted without it, any other slide by the mean of all heads. Writes <run>/maps_fat/ and
<run>/maps_micro_in_fat/. The model folder gives the encoder weights (hf/). Finished maps are kept on a rerun.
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

import numpy as np
from necrosis_run import he_rows

from slideviz import resources, run

logger = logging.getLogger("fat_run")
HEADS = ("fat", "micro_in_fat")


def one(stem: str, args: argparse.Namespace, slots: queue.Queue, env: dict) -> str:
    """Tiles, both maps on the next free GPU, then the tiles removed, for one H&E; a status line."""
    tiles, logs = args.out / "tiles" / stem, args.out / "logs"
    todo = [h for h in HEADS if not (args.out / f"maps_{h}" / f"{stem}_patch_slide.npz").exists()]
    if not todo:
        shutil.rmtree(tiles, ignore_errors=True)
        return f"{stem}: maps kept"
    start = time.time()
    animal = json.loads((args.slides / f"{stem}.json").read_text()).get("animal_id")
    if not (tiles / "manifest.json").exists():
        shutil.rmtree(tiles, ignore_errors=True)
        command = [sys.executable, str(run.TILES), "--slides", str(args.slides), "--out", str(tiles), "--slide", stem,
                   "--workers", str(resources.cores_per_job(args.tile_jobs))]
        if run.run_quiet(command, logs / f"tiles_{stem}.log", run.REPO):
            return f"{stem}: tiles FAILED, see {logs / f'tiles_{stem}.log'}"
    gpu = slots.get()
    try:
        for head in todo:
            heads, embeddings = getattr(args, head)
            command = ["uv", "run", "--no-sync", "python", "predict_slide_patches.py", "--heads", str(heads),
                       "--embeddings", str(embeddings), "--tiles", str(tiles), "--out", str(args.out / f"maps_{head}"),
                       "--device", f"cuda:{gpu}"]
            if animal in np.load(heads / "heads.npz", allow_pickle=True)["animals"].tolist():
                command += ["--animal", animal]
            code = run.run_quiet(command, logs / f"map_{head}_{stem}.log", run.ML, env)
            if code:
                return f"{stem}: {head} map FAILED (exit {code}), see {logs / f'map_{head}_{stem}.log'}"
    finally:
        slots.put(gpu)
    shutil.rmtree(tiles, ignore_errors=True)
    return f"{stem}: maps done ({time.time() - start:.0f} s, cuda:{gpu})"


def main() -> None:
    """Both maps of every H&E slide of the folder; exit 1 when a map is missing at the end."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--slides", type=Path, required=True, help="folder of slides with their sidecars")
    parser.add_argument("--out", type=Path, required=True, help="run folder")
    parser.add_argument("--fat", type=Path, nargs=2, required=True, metavar=("HEADS", "EMBEDDINGS"))
    parser.add_argument("--micro", type=Path, nargs=2, required=True, metavar=("HEADS", "EMBEDDINGS"),
                        dest="micro_in_fat")
    parser.add_argument("--model", type=Path, default=run.MODEL, help="model folder with hf/")
    parser.add_argument("--gpus", type=int, default=None, help="GPUs used (default: all)")
    parser.add_argument("--tile-jobs", type=int, default=resources.workers(gb_each=run.TILE_JOB_GB),
                        help="slides cut into tiles at once (default: from the cores and free memory)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    for folder in ("logs", "tiles", *(f"maps_{h}" for h in HEADS)):
        (args.out / folder).mkdir(parents=True, exist_ok=True)
    stems = [r["stem"] for r in he_rows(args.slides)]
    logger.info("%d H&E slides, code %s", len(stems), run.code_version(Path(__file__)))
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "HF_HUB_CACHE": str(args.model / "hf")}
    slots: queue.Queue = queue.Queue()
    for device in resources.gpus(args.gpus):
        slots.put(device)
    with ThreadPoolExecutor(max(1, args.tile_jobs)) as pool:
        jobs = [pool.submit(one, stem, args, slots, env) for stem in stems]
        for k, job in enumerate(jobs, 1):
            logger.info("  %d/%d %s", k, len(stems), job.result())
    missing = [f"{s} {h}" for s in stems for h in HEADS
               if not (args.out / f"maps_{h}" / f"{s}_patch_slide.npz").exists()]
    if missing:
        logger.error("no map for %s", ", ".join(missing))
        sys.exit(1)


if __name__ == "__main__":
    main()
