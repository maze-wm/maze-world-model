"""Generate the training data from scratch.

    python src/make_data.py --mazes 1200 --out data/dynamics.npz

No external datasets needed: mazes are generated locally.
"""
import argparse
import time

import numpy as np

from dynamics import build_dataset
from mazes import make_mazes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mazes", type=int, default=1200)
    ap.add_argument("--per-maze", type=int, default=4)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--out", default="data/dynamics.npz")
    args = ap.parse_args()

    t0 = time.time()
    mazes = make_mazes(args.mazes, seed=args.seed)
    print(f"mazes: {mazes.shape}")

    data = build_dataset(mazes, per_maze=args.per_maze, steps=args.steps, seed=args.seed)
    np.savez_compressed(args.out, **data)

    n = len(data["depth"])
    print(f"transitions: {n}")
    print(f"saved: {args.out} ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
