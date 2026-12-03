import unittest

import numpy as np
import torch

from src.mountaincar.dqn import ReplayBuffer, td_targets
from src.mountaincar.exploration import ExplorationBonus, RoundedSHA256, SimHash, raw_sha256


class LearningTests(unittest.TestCase):
    def test_goal_stops_bootstrapping_and_time_limit_does_not(self):
        rewards = torch.tensor([-1.0, -1.0])
        next_values = torch.tensor([8.0, 8.0])
        terminated = torch.tensor([True, False])
        truncated = torch.tensor([True, True])
        torch.testing.assert_close(
            td_targets(rewards, next_values, terminated, truncated, 0.5, True),
            torch.tensor([-1.0, 3.0]),
        )
        torch.testing.assert_close(
            td_targets(rewards, next_values, terminated, truncated, 0.5, False), rewards
        )

    def test_replay_preserves_shaped_rewards_and_overwrites_oldest_entry(self):
        replay = ReplayBuffer(2, 2, seed=11)
        for index in range(3):
            replay.add([index, 0], index, index + 0.25, [index + 1, 0], False, index == 2)
        states, actions, rewards, next_states, terminated, truncated = replay.sample(2, "cpu")
        self.assertEqual(set(actions.tolist()), {1, 2})
        torch.testing.assert_close(rewards, actions + 0.25)
        torch.testing.assert_close(next_states[:, 0], states[:, 0] + 1)
        self.assertFalse(terminated.any().item())
        self.assertTrue(torch.equal(truncated, actions == 2))

    def test_raw_and_rounded_hashes_and_bonus_decay(self):
        low = np.array([-1.2, -0.07])
        rounded = RoundedSHA256(low, [0.06, 0.005])
        first = np.array([-0.58, 0.002])
        nearby = np.array([-0.581, 0.0021])
        self.assertNotEqual(raw_sha256(first), raw_sha256(nearby))
        self.assertEqual(rounded(first), rounded(nearby))
        bonus = ExplorationBonus(rounded, beta=0.25)
        self.assertEqual(bonus.observe(first), 0.25)
        self.assertAlmostEqual(bonus.observe(nearby), 0.25 / np.sqrt(2))
        self.assertEqual(ExplorationBonus(None, beta=0.25).observe(first), 0.0)

    def test_simhash_is_seeded_and_length_is_configurable(self):
        low, high = [-1.2, -0.07], [0.6, 0.07]
        state = np.array([-0.58, 0.002])
        first, second = SimHash(low, high, 16, 11), SimHash(low, high, 16, 11)
        self.assertEqual(first(state), second(state))
        self.assertEqual(len(first(state)), 2)
        self.assertEqual(first(state), first(state.copy()))
        self.assertEqual(len(SimHash(low, high, 4, 11)(state)), 1)
