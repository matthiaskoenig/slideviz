"""DAB readout and results table of a slide set on an existing registration run and necrosis run.

    cd ~/Projects/slideviz
    uv run --no-sync python scripts/readout_run.py --slides <sidecar folder> --registration <registration run> \
        --necrosis <necrosis run> --out <run> [--results-only]
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from slideviz import run

logger = logging.getLogger("readout_run")


def slide_rows(slides: Path) -> list[dict]:
    """One row per slide sidecar in the folder, as the steps of slideviz.run read them."""
    rows = []
    for path in sorted(slides.glob("*.json")):
        data = json.loads(path.read_text())
        if not isinstance(data, dict) or "file" not in data or data.get("excluded"):
            continue
        # a slide without lobes is one section per block
        sidecar = {**data, "lobe": data.get("lobe") or ""}
        rows.append({"stem": path.name.removesuffix(".json"), "stain": data["stain"], "block": data["serial_block"],
                     "dose_mg_per_kg": data.get("dose_mg_per_kg"), "animal": data["animal_id"], "sidecar": sidecar,
                     "suffix": Path(data["file"]).suffix, "source_path": str(slides / data["file"])})
    return rows


def main() -> None:
    """Link the inputs into the run folder, then run the readout and the results steps."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--slides", type=Path, required=True, help="folder of slides with their sidecars")
    parser.add_argument("--registration", type=Path, required=True, help="registration run")
    parser.add_argument("--necrosis", type=Path, required=True, help="necrosis run with maps/ and calls/")
    parser.add_argument("--out", type=Path, required=True, help="run folder: readout/, results.tsv, results.png / .pdf")
    parser.add_argument("--results-only", action="store_true", help="skip the readout, write the results again")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    args.out.mkdir(parents=True, exist_ok=True)
    for name in ("slides", "registration", "necrosis"):
        if not (args.out / name).exists():
            (args.out / name).symlink_to(getattr(args, name).resolve())
    rows = slide_rows(args.slides)
    logger.info("%d slides in %d blocks", len(rows), len({r["block"] for r in rows}))
    if not args.results_only:
        run.readout(rows, args.out)
    run.results(rows, args.out)


if __name__ == "__main__":
    main()
