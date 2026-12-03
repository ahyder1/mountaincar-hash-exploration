import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, median, stdev

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.colors import Normalize

from src.mountaincar.experiment import make_env, read_json


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def average_std(values):
    return (mean(values), stdev(values) if len(values) > 1 else 0.0) if values else (None, None)


def load_results(parent):
    completed = sorted(parent.glob("*/summary.json"))
    if not completed:
        raise ValueError(f"No completed runs found under {parent}")
    config = read_json(completed[0].parent / "config.json")
    summaries = []
    histograms = defaultdict(list)
    curves = defaultdict(lambda: defaultdict(list))
    for path in completed:
        run_dir = path.parent
        if read_json(run_dir / "config.json") != config:
            raise ValueError(f"Run {run_dir.name} uses a different experiment configuration")
        summary = read_json(path)
        variant = summary["variant"]
        histograms[variant].append(np.load(run_dir / "coverage.npy", allow_pickle=False))
        eval_by_step = defaultdict(list)
        for row in read_csv(run_dir / "evaluation.csv"):
            eval_by_step[int(row["step"])].append(row)
        for step, rows in eval_by_step.items():
            curves[variant][step].append((mean(float(row["env_return"]) for row in rows),
                                          mean(int(row["success"]) for row in rows)))
        final_rows = eval_by_step[max(eval_by_step)]
        episodes = read_csv(run_dir / "episodes.csv")
        recent = episodes[-config["evaluation"]["training_return_window_episodes"]:]
        summaries.append({
            **summary,
            "recent_training_episodes": len(recent),
            "recent_training_env_return": mean(float(row["env_return"]) for row in recent)
            if recent else None,
            "final_eval_env_return": mean(float(row["env_return"]) for row in final_rows),
            "final_eval_success_rate": mean(int(row["success"]) for row in final_rows),
        })
    return config, summaries, histograms, curves


def summarize_methods(summaries, variants):
    for variant in variants:
        runs = [seed for seed in summaries if seed["variant"] == variant]
        successes = [run["first_success_episode"] for run in runs
                     if run["first_success_episode"] is not None]
        row = {
            "variant": variant, "seeds": len(runs), "seeds_with_training_success": len(successes),
            "seeds_without_training_success": len(runs) - len(successes),
            "median_first_success_episode_among_successes": median(successes) if successes else None,
        }
        for metric in ("recent_training_env_return", "final_eval_env_return",
                       "final_eval_success_rate", "coverage_fraction"):
            values = [run[metric] for run in runs if run[metric] is not None]
            row[f"{metric}_mean"], row[f"{metric}_sd"] = average_std(values)
        yield row


def evaluation_figure(curves, variants, output):
    figure = Figure(figsize=(10, 7), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(2, 1, sharex=True)
    for variant in variants:
        steps = sorted(curves[variant])
        for metric, axis in enumerate(axes):
            stats = np.asarray([average_std([value[metric] for value in curves[variant][step]])
                                for step in steps])
            averages, deviations = stats.T
            lower, upper = averages - deviations, averages + deviations
            if metric == 1:
                lower, upper = np.maximum(0, lower), np.minimum(1, upper)
            line, = axis.plot(steps, averages, marker=".", label=variant)
            axis.fill_between(steps, lower, upper, color=line.get_color(), alpha=0.13)
    axes[0].set(title="Greedy evaluation by training step", ylabel="Mean environment return")
    axes[1].set(xlabel="Training environment steps", ylabel="Success rate", ylim=(-0.03, 1.03))
    for axis in axes:
        axis.grid(alpha=0.25)
    axes[0].legend(ncols=2)
    figure.savefig(output / "evaluation.png", dpi=160)


def coverage_figure(histograms, variants, config, output):
    env = make_env(config)
    try:
        low, high = env.observation_space.low, env.observation_space.high
    finally:
        env.close()
    extent = [low[0], high[0], low[1], high[1]]
    columns = min(3, len(variants))
    rows = (len(variants) + columns - 1) // columns
    figure = Figure(figsize=(4.3 * columns, 3.6 * rows), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(rows, columns, squeeze=False).ravel()
    grids = [np.log1p(np.mean(histograms[variant], axis=0)) for variant in variants]
    scale = Normalize(0, max(grid.max() for grid in grids))
    for axis, variant, grid in zip(axes, variants, grids):
        image = axis.imshow(grid.T, extent=extent, origin="lower", aspect="auto",
                            interpolation="nearest", norm=scale)
        axis.set(title=variant, xlabel="Position", ylabel="Velocity")
    for axis in axes[len(variants):]:
        axis.set_visible(False)
    figure.colorbar(image, ax=list(axes[:len(variants)]), label="log(1 + mean visits per seed)")
    figure.savefig(output / "coverage.png", dpi=160)


def main():
    parser = argparse.ArgumentParser(description="Summarize completed training runs.")
    parser.add_argument("runs", type=Path, help="Parent directory containing per-seed run folders.")
    parser.add_argument("--output", type=Path, required=True, help="Directory for figures and CSVs.")
    args = parser.parse_args()
    try:
        config, summaries, histograms, curves = load_results(args.runs)
    except ValueError as error:
        parser.error(str(error))
    variants = [name for name in config["exploration"]["variants"] if name in curves]
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "seeds.csv", summaries)
    write_csv(args.output / "methods.csv", list(summarize_methods(summaries, variants)))
    evaluation_figure(curves, variants, args.output)
    coverage_figure(histograms, variants, config, args.output)
    print(f"Summarized {len(summaries)} runs in {args.output}")


if __name__ == "__main__":
    main()
