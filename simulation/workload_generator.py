"""
WorkloadGenerator: produces realistic cloud task streams.
"""

from __future__ import annotations
import random
import numpy as np
from typing import List, Tuple
from simulation.task import Task, TaskPriority


# Default parameter ranges per workload intensity
_WORKLOAD_PROFILES = {
    "low": {
        "tasks_per_step": (0, 1),
        "cpu_range": (5, 30),
        "mem_range": (128, 512),
        "proc_range": (3, 8),
        "deadline_slack": (10, 30),
        "priority_weights": [0.5, 0.35, 0.1, 0.05],
    },
    "medium": {
        "tasks_per_step": (1, 3),
        "cpu_range": (10, 60),
        "mem_range": (256, 1024),
        "proc_range": (4, 12),
        "deadline_slack": (8, 25),
        "priority_weights": [0.3, 0.4, 0.2, 0.1],
    },
    "high": {
        "tasks_per_step": (2, 5),
        "cpu_range": (20, 90),
        "mem_range": (512, 2048),
        "proc_range": (5, 20),
        "deadline_slack": (5, 15),
        "priority_weights": [0.2, 0.3, 0.3, 0.2],
    },
    "spike": {
        "tasks_per_step": (5, 12),
        "cpu_range": (40, 100),
        "mem_range": (1024, 4096),
        "proc_range": (8, 25),
        "deadline_slack": (4, 12),
        "priority_weights": [0.1, 0.2, 0.4, 0.3],
    },
    "random": {
        "tasks_per_step": (0, 6),
        "cpu_range": (5, 100),
        "mem_range": (128, 4096),
        "proc_range": (2, 25),
        "deadline_slack": (4, 35),
        "priority_weights": [0.25, 0.25, 0.25, 0.25],
    },
}


class WorkloadGenerator:
    """
    Generates cloud tasks according to configurable workload patterns.

    Parameters
    ----------
    seed : int
        Random seed for reproducibility.
    intensity : str
        One of 'low', 'medium', 'high', 'spike', 'random'.
    num_tasks : int
        Total number of tasks to pre-generate (used by batch mode).
    """

    def __init__(
        self,
        seed: int = 42,
        intensity: str = "medium",
        num_tasks: int = 100,
    ):
        self.seed = seed
        self.intensity = intensity
        self.num_tasks = num_tasks
        self._rng = random.Random(seed)
        self._np_rng = np.random.default_rng(seed)
        self._task_counter = 0

    # ------------------------------------------------------------------ #

    def _profile(self) -> dict:
        return _WORKLOAD_PROFILES.get(self.intensity, _WORKLOAD_PROFILES["medium"])

    def _make_task(self, arrival_time: float) -> Task:
        p = self._profile()
        self._task_counter += 1
        cpu = round(self._rng.uniform(*p["cpu_range"]), 1)
        mem = round(self._rng.uniform(*p["mem_range"]), 0)
        proc = round(self._rng.uniform(*p["proc_range"]), 1)
        slack = self._rng.uniform(*p["deadline_slack"])
        deadline = arrival_time + proc + slack
        priority = self._rng.choices(
            [1, 2, 3, 4], weights=p["priority_weights"]
        )[0]
        return Task(
            task_id=f"T{self._task_counter:04d}",
            cpu_requirement=cpu,
            memory_requirement=mem,
            processing_length=proc,
            arrival_time=arrival_time,
            deadline=deadline,
            priority=priority,
        )

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def generate_batch(self) -> List[Task]:
        """
        Generate a fixed batch of *num_tasks* tasks spread across
        a time horizon of roughly num_tasks steps.
        """
        self._rng = random.Random(self.seed)
        self._task_counter = 0
        tasks: List[Task] = []
        for i in range(self.num_tasks):
            arrival = float(i) + self._rng.uniform(0, 0.9)
            tasks.append(self._make_task(arrival))
        return tasks

    def generate_step(self, sim_time: float) -> List[Task]:
        """
        Generate tasks that arrive at *sim_time* (online mode).
        Number of tasks is sampled from the intensity profile.
        """
        p = self._profile()
        lo, hi = p["tasks_per_step"]
        count = self._rng.randint(lo, hi)
        return [self._make_task(sim_time) for _ in range(count)]

    def set_intensity(self, intensity: str):
        self.intensity = intensity

    def reset(self, seed: Optional[int] = None):
        if seed is not None:
            self.seed = seed
        self._rng = random.Random(self.seed)
        self._np_rng = np.random.default_rng(self.seed)
        self._task_counter = 0

    @staticmethod
    def available_intensities() -> List[str]:
        return list(_WORKLOAD_PROFILES.keys())
