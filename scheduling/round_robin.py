"""
Round Robin scheduling algorithm.
"""

from __future__ import annotations
from typing import List, Optional
from simulation.cloud_environment import CloudEnvironment
from simulation.task import Task, TaskStatus


class RoundRobinScheduler:
    """
    Assign tasks to hosts in a round-robin fashion.
    Skips hosts that cannot accommodate the task.
    """

    def __init__(self, env: CloudEnvironment):
        self.env = env
        self._host_index: int = 0
        self.allocation_log: List[dict] = []
        self.reject_log: List[dict] = []

    def schedule_task(self, task: Task) -> bool:
        n = len(self.env.hosts)
        for _ in range(n):
            host = self.env.hosts[self._host_index % n]
            self._host_index += 1
            if host.can_accept(task):
                ok, reason = self.env.assign_task_to_host(task, host.host_id)
                if ok:
                    self.allocation_log.append({
                        "sim_time": self.env.sim_time,
                        "task_id": task.task_id,
                        "host_id": host.host_id,
                        "reason": f"Round Robin → {host.name}",
                        "cpu_pct": host.cpu_utilization_pct,
                        "mem_pct": host.memory_utilization_pct,
                    })
                    return True
        # No host found
        self.env.reject_task(task)
        self.reject_log.append({"task_id": task.task_id, "sim_time": self.env.sim_time})
        return False

    def schedule_all_pending(self):
        for task in list(self.env.get_pending_tasks_at(self.env.sim_time)):
            self.schedule_task(task)

    def reset(self):
        self._host_index = 0
        self.allocation_log.clear()
        self.reject_log.clear()
