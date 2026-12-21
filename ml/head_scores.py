"""Score every patch of an embedding cache with the mean of a heads folder's heads, the gate of train_patch_head.py.

    uv run python head_scores.py --heads <folder with heads.npz> --embeddings <embed_tiles.py --patches output> \
        --out <file.npz>
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits
from train_patch_head import patch_score

CHUNK = 128  # tiles read from patches.npy at once
THREADS = 4


def main() -> None:
    """Write per patch the heads' mean score, the heads' mean cutoff and the checksum of the tile list."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--heads", type=Path, required=True)
    parser.add_argument("--embeddings", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists")
    heads = np.load(args.heads / "heads.npz")
    patches = np.load(args.embeddings / "patches.npy", mmap_mode="r")
    score = np.zeros(patches.shape[:3], np.float32)
    with threadpool_limits(THREADS):
        for start in range(0, len(patches), CHUNK):
            block = np.asarray(patches[start:start + CHUNK])
            total = np.zeros(block.shape[:3], np.float64)
            for k in range(len(heads["animals"])):
                total += patch_score(block, heads["mean"][k], heads["scale"][k], heads["coef"][k],
                                     float(heads["intercept"][k]))
            score[start:start + CHUNK] = (total / len(heads["animals"])).astype(np.float32)
    cutoff = float(np.mean(heads["cutoff"]))
    tiles = hashlib.sha256((args.embeddings / "tiles.txt").read_bytes()).hexdigest()
    np.savez(args.out, score=score, cutoff=cutoff, tiles_sha256=tiles, heads=str(args.heads),
             embeddings=str(args.embeddings))
    print(f"{len(score):,} tiles, cutoff {cutoff:.4f}, {int((score >= cutoff).sum()):,} patches called: {args.out}")


if __name__ == "__main__":
    main()
