"""Choose the turns of a block's stains together: each stain against the reference and against the other stains.

The outline step (outline_register.py) turns each stain onto the reference alone, so a near-symmetric outline or a
section without the piece that marks its side can land half a turn off. Here every turn of a block is chosen at once,
still onto the reference: with the reference at 0 and stains j = 1..m at matrix angles t_j,

    J(t) = W_REF * sum_j R_j(t_j) + sum_{a<b} S_ab(t_b - t_a)

R_j is the stain's outline Dice curve against the reference at the pair's own pixel size (the masks the outline step
posed from), its stored angle scored at the Dice the outline step picked it at; S_ab is the Dice curve of two stains at
one pixel size for the whole block, averaged over both directions. Candidates per stain: the stored angle, the piece
anchors, every peak of R_j, and the angles implied through every other stain; the stains are taken in order of their
fit onto the reference, best first, which decides which of two candidates closer than MERGE_DEG is kept. The best
combination replaces the stored one when J rises by more than MARGIN; a pick within KEEP_DEG of the stored angle keeps
the stored angle.

A block with one stain keeps its angle: no pair term, and the stored angle scores the curve's maximum. Angles are the
stored full-resolution matrix's: atan2(m10, m00) on x/y with y down, degrees in (-180, 180], positive clockwise on
screen; the sweep turns (row, col) masks, so matrix angle = minus sweep angle.

registration/pipeline.py calls run_block on each block after its rigid step and refits the turned stains. Run alone,
this file reads a finished rigid run and changes none of its files; writes <out>/<block>.json, <out>/<block>.npz
(curves) and <out>/joint.tsv, <out> by default <run>/joint. Runs in the slideviz venv:

    uv run python registration/joint_turns.py <run>/registration --workers 32
"""

from __future__ import annotations

import os

if __name__ == "__main__":  # imported, the caller's environment stays as it is
    for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(_name, "1")

import argparse
import json
import math
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from outline_register import (
    POSE_EDGE_PX,
    pose_from_piece,
    read_at_um,
    shared_um,
    tissue_mask,
)

from slideviz.analysis.outline import (
    AREA_RATIO_LIMIT,
    MIN_DICE,
    SWEEP_STEP_DEG,
    refine_rotation,
    sweep_rotation,
)
from slideviz.resources import workers

W_REF = 2.0  # weight of each stain's fit onto the reference against one stain pair
MARGIN = 0.05  # rise in J a changed combination needs over the stored one
KEEP_DEG = 10.0  # a pick this close to the stored angle keeps the stored angle
MERGE_DEG = 6.0  # candidates closer than this are one
PEAK_SEPARATION_DEG = 20.0  # a curve's peaks lie at least this far from a higher one
DIRECT_FOR_IMPLIED = 3  # reference peaks of another stain used to imply candidates, besides its stored angle
PAIR_PEAKS = 3  # pair-curve peaks used to imply candidates
POLISH_DEG = 6.0  # coordinate ascent window around a changed pick
GRID = np.arange(0.0, 360.0, SWEEP_STEP_DEG)
N = len(GRID)
MIRROR = (-np.arange(N)) % N  # index of -t for each t on GRID; also the sweep index of each matrix angle


def wrap(angle: float) -> float:
    """The angle in degrees wrapped to (-180, 180]."""
    folded = (float(angle) + 180.0) % 360.0 - 180.0
    return 180.0 if folded == -180.0 else folded


def circ(a: float, b: float) -> float:
    """The signed circular difference a - b in degrees, in (-180, 180]."""
    return wrap(a - b)


def sample(curve: np.ndarray, angle: float) -> float:
    """A curve on GRID read at `angle` by circular linear interpolation."""
    position = (float(angle) % 360.0) / SWEEP_STEP_DEG
    low = math.floor(position) % N
    high = (low + 1) % N
    weight = position - math.floor(position)
    return float((1 - weight) * curve[low] + weight * curve[high])


def peaks(curve: np.ndarray) -> list[tuple[float, float]]:
    """Local maxima of a curve on GRID as (angle, Dice), highest first, each PEAK_SEPARATION_DEG from a higher one."""
    values = np.asarray(curve, float)
    local = (values >= np.roll(values, 1)) & (values >= np.roll(values, -1)) & np.isfinite(values)
    kept: list[int] = []
    for k in np.argsort(-np.where(local, values, -np.inf)):
        if not local[k]:
            break
        if all(abs(circ(GRID[k], GRID[q])) >= PEAK_SEPARATION_DEG for q in kept):
            kept.append(int(k))
    return [(wrap(GRID[k]), float(values[k])) for k in kept]


def pair_record(fixed: np.ndarray, moving: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Dice curve on GRID, refined best Dice, piece anchor's matrix angle where the outline check fails (else nan)."""
    scored = sweep_rotation(fixed, moving)
    by_angle = dict(scored)
    sweep_curve = np.array([by_angle[float(a)] for a in GRID], np.float32)
    _, best_dice = refine_rotation(fixed, moving, scored[0][0])
    ratio = float(moving.sum() / fixed.sum()) if fixed.sum() else 0.0
    anchor = np.nan
    if best_dice < MIN_DICE or abs(ratio - 1.0) > AREA_RATIO_LIMIT:
        found = pose_from_piece(fixed, moving)
        if found is not None:
            anchor = wrap(-found[2])
    return sweep_curve[MIRROR], float(best_dice), anchor


@dataclass
class Block:
    """One block's slides (index 0 the reference) and turn curves, every angle in the matrix convention."""

    name: str
    slides: list[str]
    um: float  # the pixel size all the block's masks share
    pair: np.ndarray  # (n, n, N): pair[a, b, k] Dice of slide b onto slide a at GRID[k], stains only (a, b >= 1)
    anchor: np.ndarray  # (n,): piece anchor of each stain onto the reference at `um`, nan where none
    ref: np.ndarray  # (n, N): each stain's curve onto the reference at the pair's own pixel size
    ref_best: np.ndarray  # (n,): the refined best Dice of that curve
    ref_anchor: np.ndarray  # (n,): the piece anchor at the pair's own pixel size, nan where none
    stored: dict  # stain name -> stored matrix angle of the rigid step
    anchored: dict  # stain name -> whether the rigid step posed it from a piece anchor
    outline_dice: dict  # stain name -> final in-place outline Dice of the rigid step

    @property
    def movings(self) -> list[str]:
        """The stains' names, index 1 on."""
        return self.slides[1:]


def block_curves(name: str, paths: list[Path], stored: dict, anchored: dict, outline_dice: dict) -> Block:
    """The curves of one block; `paths` lists the reference first."""
    n = len(paths)
    slides = [p.name.split(".")[0] for p in paths]
    um = shared_um(paths, POSE_EDGE_PX)
    masks = [tissue_mask(read_at_um(p, um)) for p in paths]
    pair = np.full((n, n, N), np.nan, np.float32)
    anchor = np.full(n, np.nan)
    ref = np.full((n, N), np.nan, np.float32)
    ref_best = np.full(n, np.nan)
    ref_anchor = np.full(n, np.nan)
    for a in range(1, n):
        for b in range(1, n):
            if a != b:
                pair[a, b] = pair_record(masks[a], masks[b])[0]
    for j in range(1, n):
        at_block = pair_record(masks[0], masks[j])
        anchor[j] = at_block[2]
        pair_um = shared_um([paths[0], paths[j]], POSE_EDGE_PX)
        if pair_um == um:
            ref[j], ref_best[j], ref_anchor[j] = at_block
        else:
            fixed, moving = (tissue_mask(read_at_um(p, pair_um)) for p in (paths[0], paths[j]))
            ref[j], ref_best[j], ref_anchor[j] = pair_record(fixed, moving)
    return Block(name, slides, um, pair, anchor, ref, ref_best, ref_anchor, stored, anchored, outline_dice)


def by_reference_fit(block: Block) -> Block:
    """The block with its stains ordered by their refined fit onto the reference, best first, ties by name."""
    order = [0, *sorted(range(1, len(block.slides)), key=lambda k: (-block.ref_best[k], block.slides[k]))]
    idx = np.array(order)
    return Block(block.name, [block.slides[k] for k in order], block.um, block.pair[np.ix_(idx, idx)],
                 block.anchor[idx], block.ref[idx], block.ref_best[idx], block.ref_anchor[idx], block.stored,
                 block.anchored, block.outline_dice)


def sym_curve(block: Block, a: int, b: int) -> np.ndarray:
    """The b-in-a's-frame curve averaged with the a-in-b's-frame curve read at minus the angle."""
    return 0.5 * (block.pair[a, b] + block.pair[b, a][MIRROR])


def reference_curves(block: Block) -> dict[int, np.ndarray]:
    """R_j per stain index: the reference curve with the stored angle scored at the Dice the rigid step picked it at."""
    curves = {}
    for j, moving in enumerate(block.movings, 1):
        curve = np.array(block.ref[j], float)
        low = int(np.floor((block.stored[moving] % 360.0) / SWEEP_STEP_DEG)) % N
        if block.anchored[moving]:
            top = max(np.nanmax(curve) + 1e-3, block.outline_dice[moving])
        else:
            top = max(sample(curve, block.stored[moving]), float(block.ref_best[j]))
        curve[low] = max(curve[low], top)
        curve[(low + 1) % N] = max(curve[(low + 1) % N], top)
        curves[j] = curve
    return curves


def merge(angles: list[float]) -> list[float]:
    """The angles in order, each within MERGE_DEG of an earlier one dropped."""
    kept: list[float] = []
    for angle in angles:
        if all(abs(circ(angle, other)) >= MERGE_DEG for other in kept):
            kept.append(wrap(angle))
    return kept


def direct_candidates(block: Block, j: int, ref: np.ndarray) -> list[float]:
    """The stored angle first, then the piece anchors, then the reference curve's peaks, highest first."""
    angles = [block.stored[block.movings[j - 1]]]
    for anchor in (block.anchor[j], block.ref_anchor[j]):
        if np.isfinite(anchor):
            angles.append(float(anchor))
    angles += [angle for angle, _ in peaks(ref)]
    return merge(angles)


def candidates(block: Block, refs: dict, pairs: dict) -> dict[int, list[float]]:
    """Per stain: its direct candidates plus the angles implied through every other stain."""
    direct = {j: direct_candidates(block, j, refs[j]) for j in refs}
    out = {}
    for j in refs:
        angles = list(direct[j])
        for a in refs:
            if a == j:
                continue
            for ta in direct[a][: 1 + DIRECT_FOR_IMPLIED + 2]:
                for p, _ in peaks(pairs[a, j])[:PAIR_PEAKS]:
                    angles.append(ta + p)
        out[j] = merge(angles)
    return out


def objective_table(cands: dict, refs: dict, pairs: dict) -> np.ndarray:
    """J over every combination of candidates, one axis per stain in index order."""
    order = sorted(cands)
    shape = [len(cands[j]) for j in order]
    total = np.zeros(shape)
    for axis, j in enumerate(order):
        values = np.round([sample(refs[j], t) for t in cands[j]], 6)  # interpolation noise on flat curves is below 1e-6
        view = [1] * len(order)
        view[axis] = -1
        total += W_REF * values.reshape(view)
    for ia, a in enumerate(order):
        for ib in range(ia + 1, len(order)):
            b = order[ib]
            table = np.array([[sample(pairs[a, b], tb - ta) for tb in cands[b]] for ta in cands[a]])
            view = [1] * len(order)
            view[ia], view[ib] = shape[ia], shape[ib]
            total += table.reshape(view)
    return total


def joint_value(angles: dict[int, float], refs: dict, pairs: dict) -> float:
    """J at one set of angles."""
    value = sum(W_REF * sample(refs[j], t) for j, t in angles.items())
    keys = sorted(angles)
    for ia, a in enumerate(keys):
        for b in keys[ia + 1:]:
            value += sample(pairs[a, b], angles[b] - angles[a])
    return float(value)


def polish(angles: dict[int, float], fixed: set[int], refs: dict, pairs: dict) -> dict[int, float]:
    """Coordinate ascent of J on the 2 degree grid within POLISH_DEG of each pick not in `fixed`."""
    angles = dict(angles)
    steps = np.arange(-POLISH_DEG, POLISH_DEG + 1e-9, SWEEP_STEP_DEG)
    for _ in range(3):
        for j in angles:
            if j in fixed:
                continue
            start = angles[j]
            trial = {s: joint_value({**angles, j: start + s}, refs, pairs) for s in steps}
            angles[j] = wrap(start + max(trial, key=trial.get))
    return angles


def solve(block: Block) -> dict:
    """The joint pick of one block: angle per stain, J of the stored and best combination, candidates per stain."""
    m = len(block.movings)
    refs = reference_curves(block)
    pairs = {(a, b): sym_curve(block, a, b) for a in range(1, m + 1) for b in range(1, m + 1) if a != b}
    cands = candidates(block, refs, pairs)
    table = objective_table(cands, refs, pairs)
    order = sorted(cands)
    best = np.unravel_index(int(np.argmax(table)), table.shape)
    stored_value, best_value = float(table[(0,) * len(order)]), float(table[best])
    picks = {j: cands[j][best[axis]] for axis, j in enumerate(order)}
    if best_value - stored_value <= MARGIN:
        picks = {j: cands[j][0] for j in order}
    changed = {j for j in order if picks[j] != cands[j][0]}
    if changed:
        picks = polish(picks, set(order) - changed, refs, pairs)
    angles = {}
    for j, moving in enumerate(block.movings, 1):
        stored = block.stored[moving]
        angles[moving] = stored if abs(circ(picks[j], stored)) <= KEEP_DEG else picks[j]
    return {"angles": angles, "j_stored": stored_value, "j_best": best_value,
            "candidates": {block.movings[j - 1]: len(cands[j]) for j in order}}


def matrix_angle(matrix) -> float:
    """The rotation of a full-resolution x/y matrix in degrees."""
    return wrap(math.degrees(math.atan2(matrix[1][0], matrix[0][0])))


def block_data(run: Path, reference: str, slides: list[str]) -> dict:
    """One block of a rigid run for run_block: the reference, then the stains, with link paths and rigid results."""
    data: dict = {"reference": reference, "paths": {}, "stored": {}, "anchored": {}, "outline_dice": {}}
    for slide in slides:
        entry = json.loads((run / "rigid" / slide / "transforms.json").read_text())["slides"][slide]
        links = {p.name.split(".")[0]: p for p in (run / "rigid" / slide / "pair").iterdir()}
        data["paths"].setdefault(reference, links[reference])
        data["paths"][slide] = links[slide]
        data["stored"][slide] = matrix_angle(entry["matrix"])
        data["anchored"][slide] = "anchor_dice" in entry
        data["outline_dice"][slide] = float(entry["outline_dice"])
    return data


def read_run(run: Path) -> dict[str, dict]:
    """Per block of a finished rigid run, its block_data."""
    record = json.loads((run / "pipeline.json").read_text())
    members: dict[str, tuple[str, list[str]]] = {}
    for row in record["slides"]:
        if "failed" in row:
            continue
        reference, slides = members.setdefault(row["block"], (row["reference"], []))
        if reference != row["reference"]:
            raise ValueError(f"{row['block']}: two references, {reference} and {row['reference']}")
        slides.append(row["slide"])
    return {block: block_data(run, reference, slides) for block, (reference, slides) in members.items()}


def run_block(job: tuple[str, dict, Path]) -> list[dict]:
    """Curves and joint pick of one block, written to <out>/<block>.json and .npz, as rows of joint.tsv."""
    name, data, out = job
    stains = sorted(s for s in data["paths"] if s != data["reference"])
    paths = [data["paths"][data["reference"]], *(data["paths"][s] for s in stains)]
    block = by_reference_fit(block_curves(name, paths, data["stored"], data["anchored"], data["outline_dice"]))
    result = solve(block) if stains else {"angles": {}, "j_stored": 0.0, "j_best": 0.0, "candidates": {}}
    np.savez_compressed(out / f"{name}.npz", slides=np.array(block.slides), um=block.um, grid_deg=GRID,
                        pair=block.pair, anchor=block.anchor, ref=block.ref, ref_best=block.ref_best,
                        ref_anchor=block.ref_anchor)
    rows = []
    for stain in stains:
        stored, joint = block.stored[stain], result["angles"][stain]
        rows.append({"block": name, "slide": stain, "reference": data["reference"], "stored_deg": round(stored, 3),
                     "joint_deg": round(joint, 3), "change_deg": round(circ(joint, stored), 3),
                     "changed": joint != stored, "anchored": block.anchored[stain],
                     "outline_dice": round(block.outline_dice[stain], 4), "candidates": result["candidates"][stain]})
    (out / f"{name}.json").write_text(json.dumps({
        "block": name, "reference": data["reference"], "um": block.um, "w_ref": W_REF, "margin": MARGIN,
        "keep_deg": KEEP_DEG, "j_stored": round(result["j_stored"], 6), "j_best": round(result["j_best"], 6),
        "slides": rows}, indent=1) + "\n")
    return rows


def main() -> None:
    """The joint pick of every block of a rigid run, or of the named blocks."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path, help="a registration run folder (pipeline.json, rigid/)")
    parser.add_argument("--blocks", nargs="*", help="serial blocks to pick, default all")
    parser.add_argument("--out", type=Path, help="output folder, default <run>/joint")
    parser.add_argument("--workers", type=int, default=workers(),
                        help="worker processes (default: from the cores and free memory)")
    args = parser.parse_args()
    blocks = read_run(args.run)
    if args.blocks:
        blocks = {b: blocks[b] for b in args.blocks}
    out = args.out or args.run / "joint"
    out.mkdir(parents=True, exist_ok=True)
    jobs = sorted(((b, d, out) for b, d in blocks.items()), key=lambda job: -len(job[1]["paths"]))
    with Pool(max(1, min(args.workers, len(jobs))), maxtasksperchild=1) as pool:
        rows = [row for block_rows in pool.imap_unordered(run_block, jobs) for row in block_rows]
    rows.sort(key=lambda row: (row["block"], row["slide"]))
    columns = ["block", "slide", "reference", "stored_deg", "joint_deg", "change_deg", "changed", "anchored",
               "outline_dice", "candidates"]
    with (out / "joint.tsv").open("w") as handle:
        handle.write("\t".join(columns) + "\n")
        handle.writelines("\t".join(str(row[c]) for c in columns) + "\n" for row in rows)
    changed = [row for row in rows if row["changed"]]
    print(f"{len(blocks)} blocks, {len(rows)} stains, {len(changed)} turned by the joint pick, written to {out}")
    for row in changed:
        print(f"  {row['slide']}: {row['stored_deg']:.1f} -> {row['joint_deg']:.1f} ({row['change_deg']:+.1f} deg)")


if __name__ == "__main__":
    main()
