"""
First Fit scheduling algorithm.
"""

from __future__ import annotations
from typing import List
from simulation.cloud_environment import CloudEnvironment
from simulation.task import Task


class FirstFitScheduler:
    """
    Assign each task to the first host with enough resources.
    Hosts are iterated in insertion order.
    """

    def __init__(self, env: CloudEnvironment):
        self.env = env
        self.allocation_log: List[dict] = []
        self.reject_log: List[dict] = []

    def schedule_task(self, task: Task) -> bool:
        for host in self.env.hosts:
            if host.can_accept(task):
                ok, reason = self.env.assign_task_to_host(task, host.host_id)
                if ok:
                    self.allocation_log.append({
                        "sim_time": self.env.sim_time,
                        "task_id": task.task_id,
                        "host_id": host.host_id,
                        "reason": f"First Fit → {host.name}",
                        "cpu_pct": host.cpu_utilization_pct,
                        "mem_pct": host.memory_utilization_pct,
                    })
                    return True
        self.env.reject_task(task)
        self.reject_log.append({"task_id": task.task_id, "sim_time": self.env.sim_time})
        return False

    def schedule_all_pending(self):
        for task in list(self.env.get_pending_tasks_at(self.env.sim_time)):
            self.schedule_task(task)

    def reset(self):
        self.allocation_log.clear()
        self.reject_log.clear()
