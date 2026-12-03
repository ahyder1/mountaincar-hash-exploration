from collections import Counter
from hashlib import sha256
from math import sqrt

import numpy as np


def raw_sha256(state):
    return sha256(np.asarray(state, dtype="<f4").tobytes()).digest()


class RoundedSHA256:
    def __init__(self, low, widths):
        self.low = np.asarray(low, dtype=np.float64)
        self.widths = np.asarray(widths, dtype=np.float64)
        if self.widths.shape != self.low.shape or not np.all(self.widths > 0):
            raise ValueError("Bin widths must be positive and match the observation shape")

    def __call__(self, state):
        bins = np.floor((state - self.low) / self.widths)
        return sha256(bins.astype("<i8").tobytes()).digest()


class SimHash:
    def __init__(self, low, high, bits, seed):
        if bits < 1:
            raise ValueError("SimHash requires at least one bit")
        self.low = np.asarray(low, dtype=np.float64)
        self.width = np.asarray(high, dtype=np.float64) - self.low
        self.projections = np.random.default_rng(seed).standard_normal((bits, len(self.low)))

    def __call__(self, state):
        normalized = 2.0 * (state - self.low) / self.width - 1.0
        return np.packbits(self.projections @ normalized >= 0).tobytes()


class ExplorationBonus:
    def __init__(self, key, beta):
        self.key = key
        self.beta = beta
        self.counts = Counter()

    def observe(self, next_state):
        if self.key is None:
            return 0.0
        bucket = self.key(next_state)
        self.counts[bucket] += 1
        return self.beta / sqrt(self.counts[bucket])


def make_bonus(variant, observation_space, settings, seed):
    if variant == "baseline":
        key = None
    elif variant == "sha256_raw":
        key = raw_sha256
    elif variant == "sha256_rounded":
        key = RoundedSHA256(observation_space.low, settings["rounded_sha256_bin_widths"])
    elif variant in {f"simhash_{bits}" for bits in settings["simhash_bits"]}:
        bits = int(variant.removeprefix("simhash_"))
        key = SimHash(observation_space.low, observation_space.high, bits, seed)
    else:
        raise ValueError(f"Unknown exploration variant: {variant}")
    return ExplorationBonus(key, settings["bonus_beta"])
