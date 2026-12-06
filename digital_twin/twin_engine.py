"""
DigitalTwin Engine: maintains a virtual mirror of the cloud environment.
Tracks state history, supports predictive simulation of allocations.
"""

from __future__ import annotations
import copy
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any

from simulation.cloud_environment import CloudEnvironment
from simulation.host import Host
from simulation.task import Task


@dataclass
class HostTwinState:
    host_id: str
    name: str
    cpu_capacity: float
    memory_capacity: float
    cpu_utilization_pct: float
    memory_utilization_pct: float
    num_active_tasks: int
    queue_length: int
    is_overloaded: bool
    num_vms: int
    completed_tasks: int


class DigitalTwinEngine:
    """
    Digital Twin of the cloud environment.

    Synchronised after every scheduling step. Maintains history
    and can simulate (predict) the effect of a proposed allocation.
    """

    def __init__(self, env: CloudEnvironment):
        self.env = env
        self.twin_states: List[Dict[str, HostTwinState]] = []
        self.global_snapshots: List[dict] = []
        self.sync_count: int = 0

        # Prediction vs actual tracking
        self.prediction_log: List[dict] = []

        # Initial sync
        self.synchronise()

    # ------------------------------------------------------------------ #
    # Synchronisation
    # ------------------------------------------------------------------ #

    def synchronise(self):
        """Mirror current environment state into the twin."""
        snapshot: Dict[str, HostTwinState] = {}
        for host in self.env.hosts:
            snapshot[host.host_id] = HostTwinState(
                host_id=host.host_id,
                name=host.name,
                cpu_capacity=host.cpu_capacity,
                memory_capacity=host.memory_capacity,
                cpu_utilization_pct=host.cpu_utilization_pct,
                memory_utilization_pct=host.memory_utilization_pct,
                num_active_tasks=host.num_active_tasks,
                queue_length=host.queue_length,
                is_overloaded=host.is_overloaded,
                num_vms=len(host.vms),
                completed_tasks=len(host.completed_tasks),
            )
        self.twin_states.append(snapshot)
        self.global_snapshots.append({
            "sync_step": self.sync_count,
            "sim_time": self.env.sim_time,
            "avg_cpu": self.env._avg_cpu(),
            "avg_mem": self.env._avg_memory(),
            "active_tasks": sum(h.num_active_tasks for h in self.env.hosts),
            "pending_tasks": len(self.env.pending_tasks),
            "completed_tasks": sum(len(h.completed_tasks) for h in self.env.hosts),
            "overloaded_hosts": sum(1 for h in self.env.hosts if h.is_overloaded),
        })
        self.sync_count += 1

    # ------------------------------------------------------------------ #
    # Prediction
    # ------------------------------------------------------------------ #

    def predict_allocation(self, task: Task, host_id: str) -> dict:
        """
        Simulate the effect of assigning *task* to *host_id*
        without changing the real environment.
        Returns predicted state changes.
        """
        host = self.env.get_host(host_id)
        if host is None:
            return {"error": f"Host {host_id} not found"}

        pred_cpu = host.cpu_utilization_pct + (
            task.cpu_requirement / max(host.cpu_capacity, 1) * 100
        )
        pred_mem = host.memory_utilization_pct + (
            task.memory_requirement / max(host.memory_capacity, 1) * 100
        )

        prediction = {
            "host_id": host_id,
            "task_id": task.task_id,
            "current_cpu_pct": round(host.cpu_utilization_pct, 2),
            "predicted_cpu_pct": round(min(pred_cpu, 100), 2),
            "current_mem_pct": round(host.memory_utilization_pct, 2),
            "predicted_mem_pct": round(min(pred_mem, 100), 2),
            "would_overload": pred_cpu > 90 or pred_mem > 90,
            "has_capacity": host.can_accept(task),
        }
        return prediction

    def record_prediction_vs_actual(
        self, predicted: dict, actual_host_id: str, actual_task: Task
    ):
        """Compare predicted state to actual post-assignment state."""
        host = self.env.get_host(actual_host_id)
        if host is None:
            return
        self.prediction_log.append({
            "task_id": actual_task.task_id,
            "predicted_cpu": predicted.get("predicted_cpu_pct", 0),
            "actual_cpu": round(host.cpu_utilization_pct, 2),
            "predicted_mem": predicted.get("predicted_mem_pct", 0),
            "actual_mem": round(host.memory_utilization_pct, 2),
            "predicted_overload": predicted.get("would_overload", False),
            "actual_overload": host.is_overloaded,
        })

    # ------------------------------------------------------------------ #
    # Introspection
    # ------------------------------------------------------------------ #

    def latest_state(self) -> Optional[Dict[str, HostTwinState]]:
        return self.twin_states[-1] if self.twin_states else None

    def get_host_history(self, host_id: str) -> List[dict]:
        result = []
        for snap in self.global_snapshots:
            result.append({"sync_step": snap["sync_step"], "sim_time": snap["sim_time"]})
        # Augment with per-host data from env
        host = self.env.get_host(host_id)
        if host:
            return [
                {"sim_time": s["sim_time"], "cpu_pct": s["cpu_pct"], "mem_pct": s["mem_pct"]}
                for s in host.utilization_snapshots
            ]
        return result

    def to_dict(self) -> dict:
        latest = self.latest_state()
        return {
            "sync_count": self.sync_count,
            "sim_time": self.env.sim_time,
            "hosts": [
                {
                    "host_id": s.host_id,
                    "name": s.name,
                    "cpu_pct": s.cpu_utilization_pct,
                    "mem_pct": s.memory_utilization_pct,
                    "active_tasks": s.num_active_tasks,
                    "queue_len": s.queue_length,
                    "is_overloaded": s.is_overloaded,
                    "num_vms": s.num_vms,
                    "completed": s.completed_tasks,
                }
                for s in (latest.values() if latest else [])
            ],
            "global_snapshots": self.global_snapshots[-50:],
        }
