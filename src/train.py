"""Train the maze world model.

    python src/train.py --head cls      # distribution head (best single step)
    python src/train.py --head reg      # regression head (best rollout)

Reads data/dynamics.npz, writes runs/<head>/last.pt.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from dynamics import MAX_DIST
from model import BINS, WorldModel, WorldModelCls, expectation, to_bins


def load(path):
    z = np.load(path)
    return (torch.from_numpy(z["depth"]), torch.from_numpy(z["action"].astype(np.int64)),
            torch.from_numpy(z["ang"]), torch.from_numpy(z["next_depth"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/dynamics.npz")
    ap.add_argument("--head", choices=["reg", "cls"], default="cls")
    ap.add_argument("--out", default=None)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--log-every", type=int, default=2000)
    args = ap.parse_args()

    depth, action, ang, nxt = load(args.data)
    n = len(depth)
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(1))
    cut = int(n * 0.95)
    tr, va = perm[:cut], perm[cut:]
    print(f"transitions: train={len(tr)} val={len(va)}")

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = (WorldModel() if args.head == "reg" else WorldModelCls()).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    out = Path(args.out or f"runs/{args.head}")
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "log.jsonl", "a", encoding="utf-8")
    t0 = time.time()

    for step in range(1, args.steps + 1):
        idx = tr[torch.randint(0, len(tr), (args.batch,))]
        d, a, g, t = depth[idx].to(dev), action[idx].to(dev), ang[idx].to(dev), nxt[idx].to(dev)

        pred = model(d, a, g)
        if args.head == "reg":
            loss = F.mse_loss(pred, t)
        else:
            loss = F.cross_entropy(pred.reshape(-1, BINS), to_bins(t).reshape(-1))

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        if step % args.log_every == 0:
            model.eval()
            with torch.no_grad():
                vp = model(depth[va].to(dev), action[va].to(dev), ang[va].to(dev))
                tv = nxt[va].to(dev)
                if args.head == "reg":
                    vloss = F.mse_loss(vp, tv).item()
                    mae = (vp - tv).abs().mean().item() * MAX_DIST
                    acc = None
                else:
                    vloss = F.cross_entropy(vp.reshape(-1, BINS), to_bins(tv).reshape(-1)).item()
                    mae = (expectation(vp) - tv).abs().mean().item() * MAX_DIST
                    acc = (vp.argmax(-1) == to_bins(tv)).float().mean().item()
            model.train()
            rec = {"step": step, "loss": round(loss.item(), 4), "val_loss": round(vloss, 4),
                   "val_cells": round(mae, 2), "minutes": round((time.time() - t0) / 60, 1)}
            if acc is not None:
                rec["val_bin_acc"] = round(acc, 3)
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            torch.save({"model": model.state_dict(), "step": step, "head": args.head}, out / "last.pt")

    torch.save({"model": model.state_dict(), "step": args.steps, "head": args.head}, out / "last.pt")
    print("done")


if __name__ == "__main__":
    main()
