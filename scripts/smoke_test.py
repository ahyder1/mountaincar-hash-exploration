import json
from importlib.metadata import version
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

config_path = Path(__file__).resolve().parents[1] / "configs" / "experiment.json"
config = json.loads(config_path.read_text(encoding="utf-8"))
environment = config["environment"]
seed = config["training"]["seeds"][0]
step_limit = environment["max_episode_steps"]

env = gym.make(environment["id"], max_episode_steps=step_limit)
try:
    observation, _ = env.reset(seed=seed)
    repeated_observation, _ = env.reset(seed=seed)
    np.testing.assert_array_equal(observation, repeated_observation)
    assert env.observation_space.contains(observation)
    assert observation.shape == (2,) and env.action_space.n == 3

    episode_return = 0.0
    for step in range(1, step_limit + 1):
        next_observation, reward, terminated, truncated, _ = env.step(1)
        assert env.observation_space.contains(next_observation)
        episode_return += reward
        if terminated or truncated:
            break
    assert step == step_limit and truncated and not terminated
    assert episode_return == -step_limit

    torch.manual_seed(seed)
    layer = torch.nn.Linear(observation.size, env.action_space.n)
    action_values = layer(torch.from_numpy(observation))
    action_values.square().mean().backward()
    assert layer.weight.grad is not None
finally:
    env.close()

for package in ("gymnasium", "numpy", "matplotlib", "torch"):
    print(f"{package} {version(package)}")
print(f"{environment['id']}: seed {seed}, {step} steps, return {episode_return:g}, "
      f"terminated={terminated}, truncated={truncated}. PyTorch CPU backward pass OK.")
