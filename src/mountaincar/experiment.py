import csv
import json
import random
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from .dqn import DQN, ReplayBuffer, greedy_action, make_network
from .exploration import make_bonus


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def make_env(config):
    settings = config["environment"]
    return gym.make(settings["id"], max_episode_steps=settings["max_episode_steps"])


def evaluate(network, env, settings):
    rows = []
    for seed in range(settings["reset_seed_start"],
                      settings["reset_seed_start"] + settings["episodes_per_checkpoint"]):
        state, _ = env.reset(seed=seed)
        episode_return = 0.0
        length = 0
        while True:
            state, reward, terminated, truncated, _ = env.step(greedy_action(network, state))
            length += 1
            episode_return += reward
            if terminated or truncated:
                rows.append({"reset_seed": seed, "return": episode_return, "length": length,
                             "success": int(terminated)})
                break
    return rows


def evaluate_checkpoint(run_dir):
    config = read_json(run_dir / "config.json")
    env = make_env(config)
    try:
        network = make_network(env.observation_space.shape[0], env.action_space.n, config["dqn"])
        network.load_state_dict(torch.load(run_dir / "model.pt", map_location="cpu", weights_only=True))
        network.eval()
        return evaluate(network, env, config["evaluation"])
    finally:
        env.close()


def train(config, variant, seed, run_dir):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    env = make_env(config)
    eval_env = make_env(config)
    try:
        _train(config, variant, seed, run_dir, env, eval_env)
    finally:
        env.close()
        eval_env.close()


def _train(config, variant, seed, run_dir, env, eval_env):
    run_dir.mkdir(parents=True, exist_ok=False)
    write_json(run_dir / "config.json", config)
    state, _ = env.reset(seed=seed)
    env.action_space.seed(seed)
    agent = DQN(env, config, seed)
    settings = config["dqn"]
    eval_settings = config["evaluation"]
    budget = config["training"]["total_environment_steps"]
    replay = ReplayBuffer(settings["replay_capacity"], state.size, seed)
    bonus = make_bonus(variant, env.observation_space, config["exploration"], seed)
    coverage = np.zeros(eval_settings["coverage_grid_shape"], dtype=np.int64)
    low, high = env.observation_space.low, env.observation_space.high
    grid_shape = np.asarray(coverage.shape)
    episode = episode_length = updates = 0
    env_return = bonus_return = 0.0
    last_loss = None
    first_success = None

    with (run_dir / "episodes.csv").open("w", newline="", encoding="utf-8") as episode_file, (
        run_dir / "evaluation.csv"
    ).open("w", newline="", encoding="utf-8") as eval_file:
        episodes = csv.writer(episode_file)
        evaluations = csv.writer(eval_file)
        episodes.writerow(["episode", "step", "length", "env_return", "bonus_return",
                           "training_return", "terminated", "truncated", "epsilon",
                           "buckets", "updates", "last_loss"])
        evaluations.writerow(["step", "reset_seed", "env_return", "length", "success"])
        for step in range(1, budget + 1):
            epsilon = agent.epsilon(step - 1)
            action = agent.act(state, epsilon)
            next_state, reward, terminated, truncated, _ = env.step(action)
            intrinsic = bonus.observe(next_state)
            replay.add(state, action, reward + intrinsic, next_state, terminated, truncated)
            # Coverage uses a common grid independent of the exploration hash.
            cell = np.clip(((next_state - low) / (high - low) * grid_shape).astype(int),
                           0, grid_shape - 1)
            coverage[tuple(cell)] += 1
            episode_length += 1
            env_return += reward
            bonus_return += intrinsic
            state = next_state

            if (step >= settings["learning_starts_steps"]
                    and step % settings["train_every_steps"] == 0
                    and replay.size >= settings["batch_size"]):
                last_loss = agent.update(replay)
                updates += 1
            if step % settings["target_sync_every_steps"] == 0:
                agent.sync_target()

            if terminated or truncated:
                episode += 1
                if terminated and first_success is None:
                    first_success = episode
                episodes.writerow([episode, step, episode_length, env_return, bonus_return,
                                    env_return + bonus_return, int(terminated), int(truncated),
                                    epsilon, len(bonus.counts), updates, last_loss])
                episode_file.flush()
                episode_length = 0
                env_return = bonus_return = 0.0
                state, _ = env.reset()

            if step % eval_settings["interval_environment_steps"] == 0 or step == budget:
                for row in evaluate(agent.online, eval_env, eval_settings):
                    evaluations.writerow([step, row["reset_seed"], row["return"],
                                          row["length"], row["success"]])
                eval_file.flush()

    np.save(run_dir / "coverage.npy", coverage, allow_pickle=False)
    torch.save(agent.online.state_dict(), run_dir / "model.pt")
    write_json(run_dir / "summary.json", {
        "variant": variant, "seed": seed, "steps": budget, "completed_episodes": episode,
        "first_success_episode": first_success, "updates": updates, "last_loss": last_loss,
        "buckets": len(bonus.counts), "coverage_fraction": np.count_nonzero(coverage) / coverage.size,
        "partial_episode_steps": episode_length,
    })
