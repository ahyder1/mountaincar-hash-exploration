# Hash-Driven Exploration in MountainCar
# Authors: Anisa Hyder, Amber Ramey

This CS 4320 project compares a DQN with experience replay against three count-based exploration methods in Gymnasium's `MountainCar-v0`: raw-state SHA-256, rounded-state SHA-256, and SimHash.

## Project layout

| Folder | What belongs there |
| --- | --- |
| `Docs/` | Team proposal and, when ready, the final report. |
| `src/mountaincar/` | DQN, replay buffer, hashing methods, and training logic. |
| `configs/` | Experiment settings for the baseline and each hash variant, including seeds. |
| `scripts/` | Entry points for training, evaluation, and figure generation. |
| `tests/` | Checks for replay sampling, hash behavior, and bonus calculation. |
| `runs/` | Local run logs, checkpoints, and other generated outputs. |
| `results/` | Selected summaries and plots for the report. |

## Windows setup

Run these commands in PowerShell from the project root. The setup was tested with Python 3.15.1. Training uses the CPU and the smoke test runs without opening a window.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts\smoke_test.py
```

## Shared experiment protocol

Use [the experiment configuration](configs/experiment.json) as the starting point for every method. The five training seeds are **11, 29, 47, 71, and 97**. Seed Python, NumPy, PyTorch, action sampling, replay sampling, and SimHash projections from the run seed. Seed the first training reset with that seed, then let Gymnasium advance its random state. Keep the training budget at 50,000 environment steps per method and seed after the pilot. True goal terminations end the DQN target. Time-limit truncations end the episode and still bootstrap from the final observation.

Evaluate each model every 5,000 training steps using 20 greedy episodes with reset seeds 10000–10019 in a separate environment. Disable exploration bonuses, count updates, and learning during evaluation. Measure success by goal termination. In the training logs, record the episode of first success (or that the run never reached the goal), the mean original return over the last 100 completed episodes, and position–velocity coverage on a common 30×30 grid. Summarize results across the five seeds and report variability. Log training and evaluation metrics separately.

The configuration contains starting choices for the bonus weight, rounded-state bin widths, and three SimHash code lengths. If a pilot suggests changing the shared settings, save the final configuration and use it for all six conditions. Record the actual settings and any pilot changes in the report.

## Exploration methods

- **Baseline** uses the original environment reward.
- **Raw SHA-256** hashes the position and velocity in their original little-endian float32 representation.
- **Rounded SHA-256** quantizes position into bins of width `0.06` and velocity into bins of width `0.005`. For each feature the bin index is `floor((value - lower_bound) / bin_width)`, using the lower observation-space bound as the origin. SHA-256 hashes the two bin indices.
- **SimHash** scales each feature to `[-1, 1]` using Gymnasium's observation bounds, then hashes the signs of its dot products with fixed Gaussian random projections seeded from the run seed. The configured lengths are 4, 8, and 16 bits.

Count the next observation after each training action, including the final observation of an episode. Start each run with empty counts. Increment the bucket before computing `beta / sqrt(count)`, so the first visit earns `beta`. Store the sum of environment reward and bonus in replay as observed at collection time. The training log records the environment return and bonus return separately.

## Train, evaluate, and plot

Run a pilot that exercises all six conditions and gets past the replay warm-up.

```powershell
.\.venv\Scripts\python.exe -m scripts.train --output runs/pilot --seeds 11 --steps 2000 --eval-episodes 2
.\.venv\Scripts\python.exe -m scripts.evaluate runs/pilot/baseline_seed11
.\.venv\Scripts\python.exe -m scripts.plot runs/pilot --output runs/pilot/figures
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Run the complete comparison with all five configured seeds and the full evaluation settings.

```powershell
.\.venv\Scripts\python.exe -m scripts.train --output runs/final
.\.venv\Scripts\python.exe -m scripts.plot runs/final --output results
```

Choose a fresh output directory for another training run. Each completed run saves its effective config, training and evaluation CSVs, coverage grid, final network weights, and summary. The plot command writes two PNGs and per-seed and per-method CSVs. The evaluation plots use the mean and one standard deviation across seeds at each checkpoint. Blank first-success values indicate that the run never reached the goal during its training budget.
