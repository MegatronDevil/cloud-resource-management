"""
QLearningAgent: Independent Q-Learning agent for one cloud host.

State space
-----------
(cpu_bin, mem_bin, queue_bin, task_cpu_bin, task_mem_bin, task_priority)

Actions
-------
0 = Reject task
1 = Accept task
"""

from __future__ import annotations
import pickle
import random
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np

from simulation.host import Host
from simulation.task import Task


# Discretisation boundaries
_CPU_BINS = [0, 25, 50, 75, 100]       # 4 categories: 0-25, 25-50, 50-75, 75+
_MEM_BINS = [0, 25, 50, 75, 100]
_QUEUE_BINS = [0, 2, 5, 10, 999]       # 4 categories
_TASK_CPU_BINS = [0, 20, 50, 80, 101]  # relative to typical host
_TASK_MEM_BINS = [0, 25, 50, 75, 101]  # percentage of task demand


def _discretise(value: float, bins: list) -> int:
    for i in range(len(bins) - 1):
        if bins[i] <= value < bins[i + 1]:
            return i
    return len(bins) - 2


class QLearningAgent:
    """
    Independent Q-Learning agent.

    One agent per host. Learns a policy for accept/reject decisions.
    """

    NUM_ACTIONS = 2  # 0=reject, 1=accept

    def __init__(
        self,
        agent_id: str,
        host_id: str,
        learning_rate: float = 0.1,
        discount_factor: float = 0.95,
        epsilon: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.995,
    ):
        self.agent_id = agent_id
        self.host_id = host_id
        self.lr = learning_rate
        self.gamma = discount_factor
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        # Q-table: state → [Q(reject), Q(accept)]
        self.q_table: Dict[tuple, List[float]] = defaultdict(
            lambda: [0.0, 0.0]
        )

        # Telemetry
        self.reward_history: List[float] = []
        self.episode_rewards: List[float] = []
        self.current_episode_reward: float = 0.0
        self.total_steps: int = 0
        self.accept_count: int = 0
        self.reject_count: int = 0
        self.decision_log: List[dict] = []

    # ------------------------------------------------------------------ #
    # State encoding
    # ------------------------------------------------------------------ #

    def encode_state(self, host: Host, task: Task) -> tuple:
        """Encode host+task into a discrete state tuple."""
        cpu_bin = _discretise(host.cpu_utilization_pct, _CPU_BINS)
        mem_bin = _discretise(host.memory_utilization_pct, _MEM_BINS)
        q_bin = _discretise(float(host.queue_length), _QUEUE_BINS)

        # Task CPU as % of host capacity
        task_cpu_pct = task.cpu_requirement / max(host.cpu_capacity, 1) * 100
        task_mem_pct = task.memory_requirement / max(host.memory_capacity, 1) * 100

        t_cpu_bin = _discretise(task_cpu_pct, _TASK_CPU_BINS)
        t_mem_bin = _discretise(task_mem_pct, _TASK_MEM_BINS)
        priority_bin = min(task.priority - 1, 3)  # 0-3

        return (cpu_bin, mem_bin, q_bin, t_cpu_bin, t_mem_bin, priority_bin)

    # ------------------------------------------------------------------ #
    # Policy
    # ------------------------------------------------------------------ #

    def select_action(self, state: tuple, greedy: bool = False) -> int:
        """ε-greedy action selection. Returns 0 (reject) or 1 (accept)."""
        if not greedy and random.random() < self.epsilon:
            return random.randint(0, self.NUM_ACTIONS - 1)
        q = self.q_table[state]
        if q[0] == q[1]:
            # Tie-break towards optimistic acceptance when unvisited/tied
            return 1
        return int(np.argmax(q))

    def should_accept(self, host: Host, task: Task, greedy: bool = False) -> bool:
        """High-level helper: returns True if agent decides to accept."""
        state = self.encode_state(host, task)
        action = self.select_action(state, greedy=greedy)
        return action == 1

    # ------------------------------------------------------------------ #
    # Learning
    # ------------------------------------------------------------------ #

    def update(
        self,
        state: tuple,
        action: int,
        reward: float,
        next_state: tuple,
        done: bool = False,
    ):
        """Standard Q-learning update."""
        current_q = self.q_table[state][action]
        if done:
            target = reward
        else:
            best_next = max(self.q_table[next_state])
            target = reward + self.gamma * best_next
        self.q_table[state][action] += self.lr * (target - current_q)

        self.reward_history.append(reward)
        self.current_episode_reward += reward
        self.total_steps += 1

        if action == 1:
            self.accept_count += 1
        else:
            self.reject_count += 1

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def end_episode(self):
        self.episode_rewards.append(self.current_episode_reward)
        self.current_episode_reward = 0.0
        self.decay_epsilon()

    def log_decision(
        self,
        task: Task,
        host: Host,
        action: int,
        reward: float,
        reason: str,
        alternatives: List[str],
        sim_time: float,
    ):
        self.decision_log.append({
            "sim_time": sim_time,
            "task_id": task.task_id,
            "host_id": self.host_id,
            "action": "accept" if action == 1 else "reject",
            "reward": reward,
            "reason": reason,
            "alternatives": alternatives,
            "cpu_pct": host.cpu_utilization_pct,
            "mem_pct": host.memory_utilization_pct,
            "task_cpu": task.cpu_requirement,
            "task_mem": task.memory_requirement,
            "task_priority": task.priority,
        })

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #

    def save(self, path: str):
        data = {
            "agent_id": self.agent_id,
            "host_id": self.host_id,
            "q_table": dict(self.q_table),
            "epsilon": self.epsilon,
            "lr": self.lr,
            "gamma": self.gamma,
            "total_steps": self.total_steps,
            "episode_rewards": self.episode_rewards,
        }
        with open(path, "wb") as f:
            pickle.dump(data, f)

    def load(self, path: str):
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.q_table = defaultdict(lambda: [0.0, 0.0], data["q_table"])
        self.epsilon = data.get("epsilon", self.epsilon_min)
        self.total_steps = data.get("total_steps", 0)
        self.episode_rewards = data.get("episode_rewards", [])

    # ------------------------------------------------------------------ #
    # Info
    # ------------------------------------------------------------------ #

    @property
    def q_table_size(self) -> int:
        return len(self.q_table)

    @property
    def avg_reward(self) -> float:
        if not self.reward_history:
            return 0.0
        return float(np.mean(self.reward_history[-100:]))

    def to_dict(self) -> dict:
        return {
            "agent_id": self.agent_id,
            "host_id": self.host_id,
            "epsilon": round(self.epsilon, 4),
            "total_steps": self.total_steps,
            "q_table_size": self.q_table_size,
            "avg_reward_last100": round(self.avg_reward, 3),
            "accept_count": self.accept_count,
            "reject_count": self.reject_count,
            "episode_count": len(self.episode_rewards),
        }
