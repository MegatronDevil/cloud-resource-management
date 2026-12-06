"""
RewardFunction: computes rewards for MARL scheduling decisions.
"""

from __future__ import annotations
from typing import Optional
from simulation.task import Task
from simulation.host import Host


class RewardFunction:
    """
    Centralised reward calculator.

    Reward components
    -----------------
    +2.0  Task accepted and assigned to a healthy host
    +1.0  Good load balance (utilisation 20–70 %)
    +3.0  Task completed on time (no SLA violation)
    +1.5  Task completed ahead of deadline
    -1.0  Host utilisation > 80 % (mild overload)
    -2.0  Host utilisation > 90 % (severe overload)
    -1.5  Task rejected (no suitable host)
    -3.0  SLA violation (deadline missed)
    -0.5  Task waiting in queue > 5 steps
    """

    # Weights
    W_ACCEPT = 2.0
    W_BALANCE_GOOD = 1.0
    W_COMPLETE_ONTIME = 3.0
    W_COMPLETE_EARLY = 1.5
    W_OVERLOAD_MILD = -1.0
    W_OVERLOAD_SEVERE = -2.0
    W_REJECT = -1.5
    W_SLA_VIOLATION = -3.0
    W_LONG_WAIT = -0.5

    def compute_accept_reward(
        self, host: Host, task: Task, sim_time: float
    ) -> float:
        """Reward for the moment a host accepts a task."""
        reward = self.W_ACCEPT

        cpu = host.cpu_utilization_pct
        mem = host.memory_utilization_pct
        avg_util = (cpu + mem) / 2

        # Balance bonus/penalty
        if 20 <= avg_util <= 70:
            reward += self.W_BALANCE_GOOD
        elif avg_util > 90:
            reward += self.W_OVERLOAD_SEVERE
        elif avg_util > 80:
            reward += self.W_OVERLOAD_MILD

        # Waiting penalty
        wait = sim_time - task.arrival_time
        if wait > 5:
            reward += self.W_LONG_WAIT * min(wait / 5.0, 3.0)

        return round(reward, 3)

    def compute_reject_reward(self, task: Task, sim_time: float) -> float:
        """Reward for rejecting a task."""
        return self.W_REJECT

    def compute_completion_reward(
        self, task: Task, host: Host
    ) -> float:
        """Reward after a task finishes."""
        reward = 0.0
        if task.is_sla_violated:
            reward += self.W_SLA_VIOLATION
        else:
            reward += self.W_COMPLETE_ONTIME
            # Extra bonus for finishing well before deadline
            margin = task.deadline - task.completion_time
            if margin > task.processing_length * 0.5:
                reward += self.W_COMPLETE_EARLY

        # Overload penalty at time of completion
        if host.cpu_utilization_pct > 90:
            reward += self.W_OVERLOAD_SEVERE
        elif host.cpu_utilization_pct > 80:
            reward += self.W_OVERLOAD_MILD

        return round(reward, 3)
