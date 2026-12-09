"""Roll the world model forward and compare its imagination with the truth.

    python src/rollout.py --head cls --steps 8

Writes runs/<head>/rollout.json and runs/<head>/rollout.png.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from dynamics import MAX_DIST, RAYS, raycast, step
from mazes import make_maze
from model import WorldModel, WorldModelCls, expectation

ACTION_NAMES = {0: "forward", 1: "back", 2: "left", 3: "right"}


def load(path):
    ck = torch.load(path, map_location="cpu")
    head = ck.get("head", "cls")
    model = (WorldModel() if head == "reg" else WorldModelCls())
    model.load_state_dict(ck["model"])
    model.eval()
    return model, head, ck.get("step", -1)


def predict(model, head, cur, action, ang):
    with torch.no_grad():
        out = model(cur, torch.tensor([action]), torch.tensor([ang], dtype=torch.float32))
    return (out[0].numpy() if head == "reg" else expectation(out)[0].numpy())


def run(model, head, occ, actions, mode):
    x = y = occ.shape[0] / 2.0
    ang = 0.7
    cur = torch.from_numpy(raycast(occ, x, y, ang) / MAX_DIST).float().unsqueeze(0)
    real, imagined, errs = [], [], []
    for a in actions:
        ang_before = ang
        x, y, ang = step(occ, x, y, ang, a)
        truth = raycast(occ, x, y, ang) / MAX_DIST
        pred = predict(model, head, cur, a, ang_before)
        real.append(truth)
        imagined.append(pred)
        errs.append(float(np.abs(pred - truth).mean()) * MAX_DIST)
        cur = torch.from_numpy(pred if mode == "imagine" else truth).float().unsqueeze(0)
    return np.array(real), np.array(imagined), errs


def draw(real, imagined, errs, actions, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return False
    n = len(actions)
    x = np.arange(RAYS)
    fig, axes = plt.subplots(3, 1, figsize=(11, 9))
    for i in range(n):
        label = f"{i+1}. {ACTION_NAMES[actions[i]]}"
        axes[0].plot(x, real[i] * MAX_DIST, lw=1.1, alpha=.85, label=label)
        axes[1].plot(x, imagined[i] * MAX_DIST, lw=1.1, alpha=.85, label=label)
    axes[0].set_title("Ground truth rays")
    axes[1].set_title("World model imagination")
    for ax in axes[:2]:
        ax.set_ylabel("distance, cells")
        ax.legend(fontsize=7, ncol=4)
        ax.grid(alpha=.25)
    axes[2].bar(np.arange(1, n + 1), errs, color="#c0392b")
    axes[2].set_title("Error per step, cells")
    axes[2].set_xlabel("step")
    axes[2].grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", choices=["reg", "cls"], default="cls")
    ap.add_argument("--model", default=None)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()

    path = args.model or f"runs/{args.head}/last.pt"
    model, head, step = load(path)

    rng = np.random.default_rng(args.seed)
    occ = make_maze(rng).astype(np.float32)
    actions = [int(a) for a in rng.integers(0, 4, size=args.steps)]

    real, imagined, err_i = run(model, head, occ, actions, "imagine")
    _, _, err_t = run(model, head, occ, actions, "teacher")

    out = Path(path).parent
    res = {
        "step": step,
        "actions": [ACTION_NAMES[a] for a in actions],
        "error_imagine": [round(e, 2) for e in err_i],
        "error_teacher": [round(e, 2) for e in err_t],
        "mean_imagine": round(float(np.mean(err_i)), 2),
        "mean_teacher": round(float(np.mean(err_t)), 2),
    }
    (out / "rollout.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res))
    print("figure:", draw(real, imagined, err_i, actions, str(out / "rollout.png")))


if __name__ == "__main__":
    main()
