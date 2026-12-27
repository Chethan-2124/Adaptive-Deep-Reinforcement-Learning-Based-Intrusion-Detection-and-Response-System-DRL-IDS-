"""Module 6a: Reinforcement Learning Environment for Network Intrusion Detection."""

from typing import Tuple
import numpy as np


class IntrusionDetectionEnv:
    """Custom RL environment wrapping labelled network traffic records.

    State: Normalised feature vector of one traffic record.
    Action: Discrete class prediction (0 = normal, 1 = attack, or multiclass).
    Reward: +1.0 for correct classification, -1.0 for missed attack (FN), -0.5 for false alarm (FP).
    """

    def __init__(self, X: np.ndarray, y: np.ndarray, random_state: int = 42) -> None:
        if len(X) != len(y):
            raise ValueError("Features X and labels y must have the same length.")
        self.X = X.astype(np.float32)
        self.y = y.astype(np.int64)
        self.n_samples = len(X)
        self.state_dim = X.shape[1]
        self.action_dim = int(np.max(y)) + 1
        self.rng = np.random.default_rng(random_state)
        self.current_idx = 0

    def reset(self) -> np.ndarray:
        self.current_idx = int(self.rng.integers(0, self.n_samples))
        return self.X[self.current_idx]

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, int]:
        true_label = int(self.y[self.current_idx])
        if action == true_label:
            reward = 1.0
        elif true_label != 0 and action == 0:
            # Missed attack (False Negative) - higher penalty
            reward = -1.0
        else:
            # False Positive or wrong attack class
            reward = -0.5

        done = True
        next_idx = int(self.rng.integers(0, self.n_samples))
        self.current_idx = next_idx
        next_state = self.X[next_idx]
        return next_state, reward, done, true_label
