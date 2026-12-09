"""Random 32x32 mazes for the world-model experiments.

A maze is a 16x16 grid of cells, each cell drawn as 2x2 pixels, so the
occupancy map is 32x32. 1 = wall, 0 = free.
"""
import numpy as np


def make_maze(rng, cells: int = 16) -> np.ndarray:
    """Recursive-backtracker maze. Returns uint8 occupancy of shape (cells*2, cells*2)."""
    n = cells
    occ = np.ones((n * 2, n * 2), dtype=np.uint8)
    visited = np.zeros((n, n), dtype=bool)

    occ[1, 1] = 0
    visited[0, 0] = True
    stack = [(0, 0)]

    while stack:
        y, x = stack[-1]
        nbrs = [
            (y + dy, x + dx)
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1))
            if 0 <= y + dy < n and 0 <= x + dx < n and not visited[y + dy, x + dx]
        ]
        if not nbrs:
            stack.pop()
            continue
        ny, nx = nbrs[int(rng.integers(len(nbrs)))]
        visited[ny, nx] = True
        occ[ny * 2 + 1, nx * 2 + 1] = 0
        # knock down the wall between the two cells
        occ[y * 2 + 1 + (ny - y), x * 2 + 1 + (nx - x)] = 0
        stack.append((ny, nx))

    return occ


def make_mazes(count: int, seed: int = 0, cells: int = 16) -> np.ndarray:
    """Stack of `count` mazes, shape (count, cells*2, cells*2)."""
    rng = np.random.default_rng(seed)
    return np.stack([make_maze(rng, cells) for _ in range(count)])
