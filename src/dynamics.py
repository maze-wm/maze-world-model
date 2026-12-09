"""Depth rays and transitions for the maze world model.

A ray is the distance to the nearest wall, in cells, capped at MAX_DIST.
A transition is (depth_before, action, angle_before) -> depth_after.

Actions: 0 forward, 1 backward, 2 turn left and step, 3 turn right and step.
A wall blocks the step; turning always works.
"""
import numpy as np

MAX_DIST = 16.0
STEPS = 48
RAYS = 64
OFFS = (np.arange(RAYS) - RAYS // 2) * (np.pi / 32)
T = np.linspace(1.0 / STEPS, 1.0, STEPS) * MAX_DIST


def raycast(occ: np.ndarray, cx: float, cy: float, ang: float) -> np.ndarray:
    """64 rays over 2*pi, centred on `ang`. Returns distances in cells."""
    a = ang + OFFS
    xs = cx + np.cos(a)[:, None] * T[None, :]
    ys = cy + np.sin(a)[:, None] * T[None, :]
    ix = np.clip(np.round(xs).astype(np.int32), 0, occ.shape[1] - 1)
    iy = np.clip(np.round(ys).astype(np.int32), 0, occ.shape[0] - 1)
    hit = occ[iy, ix] > 0.5
    idx = np.where(hit.any(1), hit.argmax(1), STEPS - 1)
    return T[idx]


def step(occ: np.ndarray, x: float, y: float, ang: float, action: int):
    """Apply one action. Returns (x, y, new_angle)."""
    da = 0.0 if action in (0, 1) else (-np.pi / 2 if action == 2 else np.pi / 2)
    new_ang = ang + da
    move = new_ang if action != 1 else ang + np.pi
    tx, ty = x + np.cos(move), y + np.sin(move)
    ix, iy = int(round(tx)), int(round(ty))
    if 0 <= ix < occ.shape[1] and 0 <= iy < occ.shape[0] and occ[iy, ix] < 0.5:
        x, y = tx, ty
    return x, y, new_ang


def walk(occ: np.ndarray, rng, steps: int = 8):
    """Random walk from the centre. Yields (depth, action, angle_before, next_depth)."""
    x = y = occ.shape[0] / 2.0
    ang = rng.uniform(-np.pi, np.pi)
    out = []
    for _ in range(steps):
        depth = raycast(occ, x, y, ang)
        action = int(rng.integers(0, 4))
        ang_before = ang
        x, y, ang = step(occ, x, y, ang, action)
        out.append((depth, action, ang_before, raycast(occ, x, y, ang)))
    return out


def build_dataset(mazes: np.ndarray, per_maze: int = 4, steps: int = 8, seed: int = 0):
    """Turn a stack of mazes into arrays ready for training."""
    rng = np.random.default_rng(seed)
    depth, action, ang, next_depth = [], [], [], []
    for occ in mazes:
        for _ in range(per_maze):
            for d, a, g, nd in walk(occ.astype(np.float32), rng, steps):
                depth.append(d)
                action.append(a)
                ang.append(g)
                next_depth.append(nd)
    return {
        "depth": np.array(depth, dtype=np.float32) / MAX_DIST,
        "action": np.array(action, dtype=np.int8),
        "ang": np.array(ang, dtype=np.float32),
        "next_depth": np.array(next_depth, dtype=np.float32) / MAX_DIST,
    }
