"""Module 6b: Deep Q-Network (DQN) Agent for Intrusion Detection."""

from collections import deque
from pathlib import Path
import random
from typing import Dict, List, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from rl_env import IntrusionDetectionEnv


class QNetwork(nn.Module):
    """Multi-layer perceptron approximating Q(s, a)."""

    def __init__(self, state_dim: int, action_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ReplayBuffer:
    """Fixed-capacity experience replay buffer."""

    def __init__(self, capacity: int = 50000) -> None:
        self.buffer: deque = deque(maxlen=capacity)

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int) -> Tuple[np.ndarray, ...]:
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.array(states, dtype=np.float32),
            np.array(actions, dtype=np.int64),
            np.array(rewards, dtype=np.float32),
            np.array(next_states, dtype=np.float32),
            np.array(dones, dtype=np.float32),
        )

    def __len__(self) -> int:
        return len(self.buffer)


class DQNAgent:
    """Deep Q-Network agent with target network and epsilon-greedy exploration."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        lr: float = 1e-3,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.01,
        epsilon_decay_steps: int = 2000,
        batch_size: int = 64,
        target_sync_steps: int = 200,
        buffer_capacity: int = 50000,
        seed: int = 42,
    ) -> None:
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)

        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay_steps = max(1, epsilon_decay_steps)
        self.batch_size = batch_size
        self.target_sync_steps = target_sync_steps

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.online_net = QNetwork(state_dim, action_dim).to(self.device)
        self.target_net = QNetwork(state_dim, action_dim).to(self.device)
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.online_net.parameters(), lr=lr)
        self.loss_fn = nn.MSELoss()
        self.replay = ReplayBuffer(capacity=buffer_capacity)
        self.step_count = 0

    def select_action(self, state: np.ndarray, evaluate: bool = False) -> int:
        if not evaluate and random.random() < self.epsilon:
            return random.randrange(self.action_dim)
        with torch.no_grad():
            s_t = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
            q_vals = self.online_net(s_t)
            return int(torch.argmax(q_vals, dim=1).item())

    def update(self) -> float:
        if len(self.replay) < self.batch_size:
            return 0.0

        states, actions, rewards, next_states, dones = self.replay.sample(self.batch_size)
        s_t = torch.tensor(states, device=self.device)
        a_t = torch.tensor(actions, device=self.device).unsqueeze(1)
        r_t = torch.tensor(rewards, device=self.device)
        ns_t = torch.tensor(next_states, device=self.device)
        d_t = torch.tensor(dones, device=self.device)

        q_values = self.online_net(s_t).gather(1, a_t).squeeze(1)
        with torch.no_grad():
            next_q = self.target_net(ns_t).max(dim=1)[0]
            targets = r_t + self.gamma * (1.0 - d_t) * next_q

        loss = self.loss_fn(q_values, targets)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self.step_count += 1
        if self.step_count % self.target_sync_steps == 0:
            self.target_net.load_state_dict(self.online_net.state_dict())

        return float(loss.item())

    def train(self, env: IntrusionDetectionEnv, episodes: int = 1500) -> Dict[str, List[float]]:
        reward_history: List[float] = []
        loss_history: List[float] = []

        for ep in range(episodes):
            state = env.reset()
            action = self.select_action(state, evaluate=False)
            next_state, reward, done, _ = env.step(action)
            self.replay.push(state, action, reward, next_state, done)
            loss = self.update()

            # Linear epsilon decay
            frac = min(1.0, (ep + 1) / self.epsilon_decay_steps)
            self.epsilon = self.epsilon_start - frac * (self.epsilon_start - self.epsilon_end)

            reward_history.append(reward)
            loss_history.append(loss)

        return {"rewards": reward_history, "losses": loss_history}

    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        self.online_net.eval()
        with torch.no_grad():
            x_t = torch.tensor(X, dtype=torch.float32, device=self.device)
            q_vals = self.online_net(x_t)
            actions = torch.argmax(q_vals, dim=1).cpu().numpy()
            probs = torch.softmax(q_vals, dim=1).max(dim=1)[0].cpu().numpy()
        return actions, probs

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.online_net.state_dict(), path)

    def load(self, path: str) -> None:
        state_dict = torch.load(path, map_location=self.device, weights_only=True)
        self.online_net.load_state_dict(state_dict)
        self.target_net.load_state_dict(state_dict)
        self.online_net.eval()
