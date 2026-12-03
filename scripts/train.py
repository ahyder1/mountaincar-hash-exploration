import argparse
from pathlib import Path

from src.mountaincar.experiment import read_json, train


def main():
    parser = argparse.ArgumentParser(description="Train MountainCar DQN experiment conditions.")
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.json"))
    parser.add_argument("--output", type=Path, required=True, help="Parent directory for runs.")
    parser.add_argument("--variants", nargs="+", help="Defaults to all configured variants.")
    parser.add_argument("--seeds", type=int, nargs="+", help="Defaults to all configured seeds.")
    parser.add_argument("--steps", type=int, help="Override the training budget for pilots.")
    parser.add_argument("--eval-episodes", type=int, help="Override evaluation size for pilots.")
    args = parser.parse_args()

    config = read_json(args.config)
    variants = args.variants or config["exploration"]["variants"]
    seeds = args.seeds or config["training"]["seeds"]
    if any(variant not in config["exploration"]["variants"] for variant in variants):
        parser.error("Every selected variant must be listed in the config.")
    if len(set(variants)) != len(variants) or len(set(seeds)) != len(seeds):
        parser.error("Variants and seeds must be unique.")
    if any(not 0 <= seed < 2**32 for seed in seeds):
        parser.error("Seeds must be unsigned 32-bit integers.")
    if args.steps is not None:
        config["training"]["total_environment_steps"] = args.steps
    if args.eval_episodes is not None:
        config["evaluation"]["episodes_per_checkpoint"] = args.eval_episodes
    if min(config["training"]["total_environment_steps"],
           config["evaluation"]["episodes_per_checkpoint"]) < 1:
        parser.error("Training steps and evaluation episodes must be positive.")
    if config["evaluation"]["epsilon"] != 0:
        parser.error("Evaluation uses a greedy policy. Set evaluation.epsilon to 0.")

    runs = [(variant, seed, args.output / f"{variant}_seed{seed}")
            for variant in variants for seed in seeds]
    for _, _, directory in runs:
        if directory.exists():
            parser.error(f"Run directory already exists: {directory}. Choose a fresh output.")
    for variant, seed, directory in runs:
        print(f"Training {variant} with seed {seed}", flush=True)
        train(config, variant, seed, directory)
        print(f"Saved {directory}", flush=True)


if __name__ == "__main__":
    main()
