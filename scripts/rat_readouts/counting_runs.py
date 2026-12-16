"""Which staining run counts per rat block and stain: one slide per (reference H&E, stain), by a fixed rule order.

    cd ~/Projects/slideviz && uv run --no-sync python scripts/rat_readouts/counting_runs.py \
        --slides <registration>/slides --out <out>/counting_runs.tsv

Rule, first difference decides: (1) same cutting campaign as the reference H&E (year of the scan: 2025 = CHT/JHO,
2026 = FCL/LEO; same-campaign sections lie nearer in the block); (2) the standard protocol, i.e. the stain's most
frequent antibody dilution within its campaign (CYP1A2 run 143 used another dilution and secondary); (3) the higher
outline Dice of the current registration; (4) the lower run number. Every slide is still measured and shown.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from slideviz.analysis.outline import grade

STAINS = ("cyp1a2", "hmgb1")


def campaign(side: dict) -> str:
    """Cutting campaign of a slide from its scan year."""
    return str(side.get("acquired") or "")[:4]


def main() -> None:
    """Write one row per registered stain slide with whether it counts and the rule step that decided."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--slides", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    sides = {}
    for path in sorted(args.slides.glob("*.json")):
        side = json.loads(path.read_text())
        if isinstance(side, dict) and "file" in side:
            sides[path.name.removesuffix(".json").removesuffix(".ome")] = side
    usual = {}
    for stain in STAINS:
        for year in {campaign(s) for s in sides.values() if s.get("stain") == stain}:
            found = Counter(str(s.get("antibody_dilution")) for s in sides.values()
                            if s.get("stain") == stain and campaign(s) == year)
            usual[stain, year] = found.most_common(1)[0][0]
    groups = {}
    for stem, side in sides.items():
        reg = side.get("registration")
        if side.get("stain") in STAINS and reg and not side.get("excluded"):
            groups.setdefault((reg["reference"], side["stain"]), []).append(stem)
    rows = []
    for (ref, stain), stems in sorted(groups.items()):
        ref_campaign = campaign(sides[ref])
        scored = []
        for stem in stems:
            side, reg = sides[stem], sides[stem]["registration"]
            dice = reg.get("outline_dice")
            run = str(side.get("staining_run") or "")
            dilution = side.get("antibody_dilution")
            variant = dilution is not None and str(dilution) != usual[stain, campaign(side)]
            key = (campaign(side) != ref_campaign, variant,
                   -(dice if dice is not None else 0.0), int(run) if run.isdigit() else 999)
            scored.append((key, stem))
        scored.sort()
        best = scored[0][0]
        for key, stem in scored:
            side = sides[stem]
            others = [k for k, s in scored if s != stem]
            decided = ""
            if key == best and others:
                second = min(others)
                step = next((i for i in range(4) if second[i] != key[i]), None)
                decided = ("same campaign", "standard protocol", "higher outline Dice", "lower run")[step] \
                    if step is not None else "tie"
            dice = side["registration"].get("outline_dice")
            rows.append({
                "block": side.get("serial_block"), "reference": ref, "stain": stain, "slide": stem,
                "run": side.get("staining_run"), "scanned": str(side.get("acquired") or "")[:10],
                "campaign": campaign(side), "reference_campaign": ref_campaign,
                "dilution": side.get("antibody_dilution"),
                "standard_protocol": None if side.get("antibody_dilution") is None else not key[1],
                "outline_dice": round(dice, 3) if dice is not None else None,
                "grade": grade(dice) if dice is not None else None,
                "candidates": len(stems), "counts": key == best and stem == scored[0][1],
                "decided_by": decided if key == best and stem == scored[0][1] else "",
            })
    with open(args.out, "w", newline="") as handle:
        writer = csv.DictWriter(handle, list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    multi = [r for r in rows if r["counts"] and r["candidates"] > 1]
    print(f"{len(rows)} stain slides in {len(groups)} (reference, stain) groups; {len(multi)} groups with a choice: "
          + ", ".join(f"{r['decided_by']} {sum(1 for m in multi if m['decided_by'] == r['decided_by'])}"
                      for r in {m["decided_by"]: m for m in multi}.values()))


if __name__ == "__main__":
    main()
