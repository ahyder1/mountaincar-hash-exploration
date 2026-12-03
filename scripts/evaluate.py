import argparse
import json
from pathlib import Path
from statistics import mean

import torch

from src.mountaincar.experiment import evaluate_checkpoint


def main():
    parser = argparse.ArgumentParser(description="Evaluate the saved model for one run.")
    parser.add_argument("run", type=Path, help="Run directory containing config.json and model.pt.")
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows = evaluate_checkpoint(args.run)
    print(json.dumps({"mean_env_return": mean(row["return"] for row in rows),
                      "success_rate": mean(row["success"] for row in rows),
                      "episodes": rows}, indent=2))


if __name__ == "__main__":
    main()
