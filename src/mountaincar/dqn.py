import random

import numpy as np
import torch
from torch import nn


class ReplayBuffer:
    def __init__(self, capacity, observation_size, seed):
        self.states = np.empty((capacity, observation_size), dtype=np.float32)
        self.next_states = np.empty_like(self.states)
        self.actions = np.empty(capacity, dtype=np.int64)
        self.rewards = np.empty(capacity, dtype=np.float32)
        self.terminated = np.empty(capacity, dtype=np.bool_)
        self.truncated = np.empty_like(self.terminated)
        self.rng = np.random.default_rng(seed)
        self.size = self.cursor = 0

    def add(self, state, action, reward, next_state, terminated, truncated):
        index = self.cursor
        self.states[index] = state
        self.actions[index] = action
        self.rewards[index] = reward
        self.next_states[index] = next_state
        self.terminated[index] = terminated
        self.truncated[index] = truncated
        self.cursor = (index + 1) % len(self.states)
        self.size = min(self.size + 1, len(self.states))

    def sample(self, size, device):
        indices = self.rng.choice(self.size, size=size, replace=False)
        arrays = (self.states, self.actions, self.rewards, self.next_states,
                  self.terminated, self.truncated)
        return tuple(torch.as_tensor(array[indices], device=device) for array in arrays)


def make_network(observation_size, action_count, settings):
    if settings["activation"] != "relu":
        raise ValueError("Only relu is supported")
    layers = []
    for width in settings["hidden_sizes"]:
        layers.extend((nn.Linear(observation_size, width), nn.ReLU()))
        observation_size = width
    return nn.Sequential(*layers, nn.Linear(observation_size, action_count))


def td_targets(rewards, next_values, terminated, truncated, gamma, bootstrap_on_time_limit):
    stop = terminated if bootstrap_on_time_limit else terminated | truncated
    return rewards + gamma * next_values.masked_fill(stop, 0.0)


@torch.no_grad()
def greedy_action(network, state):
    device = next(network.parameters()).device
    return int(network(torch.as_tensor(state, device=device)).argmax().item())


class DQN:
    def __init__(self, env, config, seed):
        self.settings = config["dqn"]
        self.device = torch.device(config["training"]["device"])
        self.online = make_network(env.observation_space.shape[0], env.action_space.n,
                                   self.settings).to(self.device)
        self.target = make_network(env.observation_space.shape[0], env.action_space.n,
                                   self.settings).to(self.device)
        self.sync_target()
        self.target.eval()
        self.action_space = env.action_space
        self.rng = random.Random(seed)
        if self.settings["optimizer"] != "adam" or self.settings["loss"] != "huber":
            raise ValueError("Only the Adam optimizer and Huber loss are supported")
        self.optimizer = torch.optim.Adam(self.online.parameters(),
                                          lr=self.settings["learning_rate"])
        self.loss = nn.SmoothL1Loss()

    def epsilon(self, step):
        fraction = min(step / self.settings["epsilon_linear_decay_steps"], 1.0)
        start = self.settings["epsilon_start"]
        return start + fraction * (self.settings["epsilon_end"] - start)

    def act(self, state, epsilon):
        if self.rng.random() < epsilon:
            return self.action_space.sample()
        return greedy_action(self.online, state)

    def sync_target(self):
        self.target.load_state_dict(self.online.state_dict())

    def update(self, replay):
        states, actions, rewards, next_states, terminated, truncated = replay.sample(
            self.settings["batch_size"], self.device
        )
        predictions = self.online(states).gather(1, actions[:, None]).squeeze(1)
        with torch.no_grad():
            targets = td_targets(rewards, self.target(next_states).max(dim=1).values,
                                 terminated, truncated, self.settings["gamma"],
                                 self.settings["bootstrap_on_time_limit"])
        loss = self.loss(predictions, targets)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return loss.item()
