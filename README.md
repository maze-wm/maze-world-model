# maze-world-model

A small neural network that learns to **predict what it will see after it moves**.

Given 64 depth rays (distance to the nearest wall in 32 directions), an action,
and the current heading, it predicts the 64 rays after the action. That is a
world model: the agent can imagine the next observation instead of taking it.

Trained in under a minute on a laptop CPU. No external data, no pretrained
weights.

![rollout](figures/rollout.png)

## Why

Most language models predict the next token. This one predicts the next
*observation* — a different object. It is the piece you need for model-based
planning: try an action in your head, look at the result, then act.

The environment is deliberately tiny so the whole loop fits in a few hundred
lines and trains on a CPU.

## Results

32x32 mazes, 38 400 transitions, 8-step random walks, walls block movement.

| Head | One step (MAE, cells) | 8-step imagination (MAE, cells) |
|---|---|---|
| Regression (MSE) | 0.91 | **0.47** |
| Distribution (32 bins, CE) | **0.83** | 0.91 |

Error is measured against the true raycast, in cells, on held-out transitions
and on a maze the model never saw. The sensor range is 16 cells, so 0.47 is
about 3 % of range after eight steps of pure imagination.

The two heads behave differently, and that is the interesting part:

- the **distribution** head is sharper and wins on a single step (46.6 % exact
  bin accuracy);
- the **regression** head predicts the conditional mean, which is smoother and
  therefore far more stable when its own output is fed back — it wins the
  rollout by 2x.

## Quick start

```bash
pip install -r requirements.txt

# 1. generate mazes and transitions (about 1 second)
python src/make_data.py --mazes 1200 --out data/dynamics.npz

# 2. train (about 1 minute on CPU)
python src/train.py --head reg --steps 20000

# 3. imagine 8 steps ahead and draw the figure
python src/rollout.py --head reg --steps 8
```

`data/dynamics.npz` is included, so step 1 is optional.

## How it works

- `src/mazes.py` — recursive-backtracker mazes, 16x16 cells drawn as 32x32 pixels.
- `src/dynamics.py` — 64 rays over 2*pi, the four actions, random walks.
  Actions: `0` forward, `1` backward, `2` turn left and step, `3` turn right and step.
- `src/model.py` — two heads over the same input: 64 rays + action embedding + sin/cos heading.
- `src/train.py` — training loop, saves `runs/<head>/last.pt`.
- `src/rollout.py` — feeds predictions back into the model and plots the drift.

## What it does not do

- It sees walls only. No objects, no colour, no semantics.
- It does not generalise to a different maze size or a different ray count.
- It is not a planner. A naive one-step greedy policy on top of it does not
  solve mazes — that needs search over imagined trajectories, not a single step.
- It was not compared against anything, because no public benchmark exists for
  this exact task. Treat the numbers as a baseline, not as a record.

## License

MIT

## References

The idea of a model that predicts the next observation and is then used for
planning is prior work, not ours. This repository is a small, self-contained
implementation of that idea on a toy task.

- Ha, D. & Schmidhuber, J. (2018). *World Models.* arXiv:1803.10122
- Hafner, D. et al. *Dreamer* series (2019-2023). arXiv:1912.01603, 2301.04104
- LeCun, Y. (2022). *A Path Towards Autonomous Machine Intelligence.*
  (joint-embedding predictive architecture, the same "predict the next state"
  principle)
