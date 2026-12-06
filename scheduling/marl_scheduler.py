"""
MARL Scheduler: wraps MultiAgentManager for the benchmark interface.
"""

from __future__ import annotations
from typing import List, Tuple
from simulation.cloud_environment import CloudEnvironment
from simulation.task import Task
from agents.multi_agent_manager import MultiAgentManager


class MARLScheduler:
    """Thin wrapper around MultiAgentManager for fair benchmark comparisons."""

    def __init__(self, env: CloudEnvironment, model_dir: str = "data/saved_models"):
        self.env = env
        self.manager = MultiAgentManager(env, model_dir=model_dir)

    def schedule_task(self, task: Task, greedy: bool = True) -> bool:
        ok, info = self.manager.schedule_task(task, greedy=greedy)
        return ok

    def schedule_all_pending(self, greedy: bool = True):
        for task in list(self.env.get_pending_tasks_at(self.env.sim_time)):
            self.schedule_task(task, greedy=greedy)

    def on_task_completed(self, task: Task):
        self.manager.on_task_completed(task)

    @property
    def allocation_log(self):
        return self.manager.allocation_log

    def reset(self):
        self.manager.allocation_log.clear()
        self.manager.global_reward_history.clear()
