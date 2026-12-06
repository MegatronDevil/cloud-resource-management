"""
CloudEnvironment: top-level simulation environment.
Coordinates hosts, tasks, and the simulation clock.
"""

from __future__ import annotations
import copy
import random
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple

from simulation.host import Host
from simulation.virtual_machine import VirtualMachine
from simulation.task import Task, TaskStatus
from simulation.workload_generator import WorkloadGenerator


# ======================================================================
# Default infrastructure blueprint
# ======================================================================

DEFAULT_HOSTS = [
    {"name": "Host-Alpha",   "cpu_capacity": 400,  "memory_capacity": 8192,  "processing_speed": 1.2, "num_vms": 4},
    {"name": "Host-Beta",    "cpu_capacity": 300,  "memory_capacity": 6144,  "processing_speed": 1.0, "num_vms": 3},
    {"name": "Host-Gamma",   "cpu_capacity": 500,  "memory_capacity": 12288, "processing_speed": 1.5, "num_vms": 5},
    {"name": "Host-Delta",   "cpu_capacity": 200,  "memory_capacity": 4096,  "processing_speed": 0.8, "num_vms": 2},
    {"name": "Host-Epsilon", "cpu_capacity": 350,  "memory_capacity": 7168,  "processing_speed": 1.1, "num_vms": 3},
]


class CloudEnvironment:
    """
    Simulated cloud data centre.

    Responsibilities
    ----------------
    - Maintain a list of hosts and their VMs.
    - Advance the simulation clock step by step.
    - Accept external task assignments from schedulers.
    - Expose telemetry for the digital twin.
    """

    def __init__(
        self,
        host_configs: Optional[List[dict]] = None,
        seed: int = 42,
    ):
        self.seed = seed
        self._rng = random.Random(seed)
        self.sim_time: float = 0.0
        self.step_count: int = 0

        # Build hosts
        configs = host_configs or DEFAULT_HOSTS
        self.hosts: List[Host] = []
        self._host_map: Dict[str, Host] = {}
        for idx, cfg in enumerate(configs):
            host = self._create_host(idx, cfg)
            self.hosts.append(host)
            self._host_map[host.host_id] = host

        # Global task tracking
        self.pending_tasks: List[Task] = []
        self.all_tasks: Dict[str, Task] = {}
        self.rejected_tasks: List[Task] = []

        # History for dashboard
        self.global_history: List[dict] = []

    # ------------------------------------------------------------------ #
    # Infrastructure creation
    # ------------------------------------------------------------------ #

    def _create_host(self, idx: int, cfg: dict) -> Host:
        host_id = f"HOST-{idx+1}"
        host = Host(
            host_id=host_id,
            name=cfg["name"],
            cpu_capacity=cfg["cpu_capacity"],
            memory_capacity=cfg["memory_capacity"],
            processing_speed=cfg.get("processing_speed", 1.0),
        )
        # Create VMs for the host
        num_vms = cfg.get("num_vms", 2)
        cpu_per_vm = cfg["cpu_capacity"] / num_vms
        mem_per_vm = cfg["memory_capacity"] / num_vms
        for v in range(num_vms):
            vm = VirtualMachine(
                vm_id=f"{host_id}-VM{v+1}",
                host_id=host_id,
                cpu_allocated=0.0,
                memory_allocated=0.0,
                cpu_capacity=cpu_per_vm,
                memory_capacity=mem_per_vm,
            )
            host.vms.append(vm)
        return host

    # ------------------------------------------------------------------ #
    # Task injection
    # ------------------------------------------------------------------ #

    def submit_task(self, task: Task):
        """Add a task to the pending pool."""
        self.all_tasks[task.task_id] = task
        self.pending_tasks.append(task)

    def submit_tasks(self, tasks: List[Task]):
        for t in tasks:
            self.submit_task(t)

    def assign_task_to_host(
        self, task: Task, host_id: str
    ) -> Tuple[bool, str]:
        """
        Scheduler calls this to assign a task to a specific host.
        Returns (success, reason).
        """
        host = self._host_map.get(host_id)
        if host is None:
            return False, f"Host {host_id} not found"
        if not host.can_accept(task):
            return False, f"Host {host_id} cannot accept task (resources insufficient)"
        ok = host.assign_task(task, self.sim_time)
        if ok and task in self.pending_tasks:
            self.pending_tasks.remove(task)
        return ok, "assigned" if ok else "assignment failed"

    def reject_task(self, task: Task):
        task.status = TaskStatus.REJECTED
        if task in self.pending_tasks:
            self.pending_tasks.remove(task)
        self.rejected_tasks.append(task)

    # ------------------------------------------------------------------ #
    # Simulation stepping
    # ------------------------------------------------------------------ #

    def step(self) -> List[Task]:
        """
        Advance simulation by one step.
        Returns newly completed tasks.
        """
        self.sim_time += 1.0
        self.step_count += 1

        completed: List[Task] = []
        for host in self.hosts:
            done = host.tick(self.sim_time)
            completed.extend(done)

        # Record global snapshot
        self.global_history.append(self._snapshot())
        return completed

    # ------------------------------------------------------------------ #
    # Introspection
    # ------------------------------------------------------------------ #

    def get_state(self) -> dict:
        return {
            "sim_time": self.sim_time,
            "step_count": self.step_count,
            "hosts": [h.to_dict() for h in self.hosts],
            "pending_tasks": len(self.pending_tasks),
            "total_tasks": len(self.all_tasks),
            "rejected_tasks": len(self.rejected_tasks),
            "completed_tasks": sum(len(h.completed_tasks) for h in self.hosts),
            "active_tasks": sum(h.num_active_tasks for h in self.hosts),
            "avg_cpu_utilization": self._avg_cpu(),
            "avg_memory_utilization": self._avg_memory(),
        }

    def _avg_cpu(self) -> float:
        if not self.hosts:
            return 0.0
        return sum(h.cpu_utilization_pct for h in self.hosts) / len(self.hosts)

    def _avg_memory(self) -> float:
        if not self.hosts:
            return 0.0
        return sum(h.memory_utilization_pct for h in self.hosts) / len(self.hosts)

    def _snapshot(self) -> dict:
        return {
            "sim_time": self.sim_time,
            "avg_cpu": self._avg_cpu(),
            "avg_memory": self._avg_memory(),
            "active_tasks": sum(h.num_active_tasks for h in self.hosts),
            "pending_tasks": len(self.pending_tasks),
            "completed_tasks": sum(len(h.completed_tasks) for h in self.hosts),
            "overloaded_hosts": sum(1 for h in self.hosts if h.is_overloaded),
        }

    def get_host(self, host_id: str) -> Optional[Host]:
        return self._host_map.get(host_id)

    def get_pending_tasks_at(self, sim_time: float) -> List[Task]:
        """Return tasks whose arrival_time <= sim_time and still pending."""
        return [t for t in self.pending_tasks if t.arrival_time <= sim_time]

    def reset(self):
        """Full environment reset (preserves host config)."""
        configs = [
            {
                "name": h.name,
                "cpu_capacity": h.cpu_capacity,
                "memory_capacity": h.memory_capacity,
                "processing_speed": h.processing_speed,
                "num_vms": len(h.vms),
            }
            for h in self.hosts
        ]
        self.__init__(host_configs=configs, seed=self.seed)
