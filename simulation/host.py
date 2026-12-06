"""
Host module: Physical cloud host managing VMs and task queues.
"""

from __future__ import annotations
import uuid
from dataclasses import dataclass, field
from typing import List, Optional, Dict
from simulation.task import Task, TaskStatus
from simulation.virtual_machine import VirtualMachine


@dataclass
class Host:
    """
    Physical cloud host.

    Resource model
    --------------
    cpu_capacity  : total CPU (% units, e.g. 400 = 4 cores × 100 %)
    memory_capacity: total RAM in MB
    """
    host_id: str
    name: str
    cpu_capacity: float            # e.g. 400 (= 4 cores × 100 %)
    memory_capacity: float         # MB
    processing_speed: float = 1.0  # task completion multiplier

    vms: List[VirtualMachine] = field(default_factory=list)
    task_queue: List[Task] = field(default_factory=list)
    completed_tasks: List[Task] = field(default_factory=list)
    active_tasks: List[Task] = field(default_factory=list)

    # Telemetry
    cpu_history: List[float] = field(default_factory=list)
    memory_history: List[float] = field(default_factory=list)
    utilization_snapshots: List[dict] = field(default_factory=list)
    is_overloaded: bool = False

    # ------------------------------------------------------------------ #
    # Resource accounting
    # ------------------------------------------------------------------ #

    @property
    def cpu_used(self) -> float:
        """Sum of CPU requirements of all running tasks across VMs."""
        return sum(vm.current_task.cpu_requirement
                   for vm in self.vms if vm.current_task is not None)

    @property
    def memory_used(self) -> float:
        return sum(vm.current_task.memory_requirement
                   for vm in self.vms if vm.current_task is not None)

    @property
    def cpu_available(self) -> float:
        return max(0.0, self.cpu_capacity - self.cpu_used)

    @property
    def memory_available(self) -> float:
        return max(0.0, self.memory_capacity - self.memory_used)

    @property
    def cpu_utilization_pct(self) -> float:
        return min(100.0, self.cpu_used / max(self.cpu_capacity, 1) * 100)

    @property
    def memory_utilization_pct(self) -> float:
        return min(100.0, self.memory_used / max(self.memory_capacity, 1) * 100)

    @property
    def num_active_tasks(self) -> int:
        return sum(1 for vm in self.vms if vm.current_task is not None)

    @property
    def queue_length(self) -> int:
        return len(self.task_queue)

    # ------------------------------------------------------------------ #
    # Capacity checks
    # ------------------------------------------------------------------ #

    def can_accept(self, task: Task) -> bool:
        """True if at least one idle VM can run the task."""
        return any(vm.can_accept(task) for vm in self.vms if vm.is_active)

    def _idle_vm_for(self, task: Task) -> Optional[VirtualMachine]:
        """Return the first idle VM with enough resources."""
        for vm in self.vms:
            if vm.is_active and vm.can_accept(task):
                return vm
        return None

    # ------------------------------------------------------------------ #
    # Task lifecycle
    # ------------------------------------------------------------------ #

    def assign_task(self, task: Task, sim_time: float) -> bool:
        """Directly assign a task to an idle VM. Returns success."""
        vm = self._idle_vm_for(task)
        if vm is None:
            return False
        success = vm.assign_task(task, sim_time)
        if success:
            self.active_tasks.append(task)
        return success

    def enqueue_task(self, task: Task):
        """Put task in the host's local queue."""
        self.task_queue.append(task)

    def tick(self, sim_time: float) -> List[Task]:
        """
        Advance one simulation step.
        1. Drain queue → idle VMs
        2. Tick all running VMs
        Returns list of tasks completed this step.
        """
        # Drain queue into idle VMs
        remaining_queue: List[Task] = []
        for task in self.task_queue:
            vm = self._idle_vm_for(task)
            if vm:
                vm.assign_task(task, sim_time)
                self.active_tasks.append(task)
            else:
                remaining_queue.append(task)
        self.task_queue = remaining_queue

        # Tick VMs
        completed_this_step: List[Task] = []
        for vm in self.vms:
            done = vm.tick(sim_time * self.processing_speed)
            if done:
                completed_this_step.append(done)
                if done in self.active_tasks:
                    self.active_tasks.remove(done)
                self.completed_tasks.append(done)

        # Record telemetry
        cpu_pct = self.cpu_utilization_pct
        mem_pct = self.memory_utilization_pct
        self.cpu_history.append(cpu_pct)
        self.memory_history.append(mem_pct)
        self.is_overloaded = cpu_pct > 90 or mem_pct > 90

        self.utilization_snapshots.append({
            "sim_time": sim_time,
            "cpu_pct": cpu_pct,
            "mem_pct": mem_pct,
            "queue_len": self.queue_length,
            "active": self.num_active_tasks,
        })

        return completed_this_step

    # ------------------------------------------------------------------ #
    # Serialisation
    # ------------------------------------------------------------------ #

    def to_dict(self) -> dict:
        return {
            "host_id": self.host_id,
            "name": self.name,
            "cpu_capacity": self.cpu_capacity,
            "memory_capacity": self.memory_capacity,
            "processing_speed": self.processing_speed,
            "cpu_used": self.cpu_used,
            "memory_used": self.memory_used,
            "cpu_available": self.cpu_available,
            "memory_available": self.memory_available,
            "cpu_utilization_pct": self.cpu_utilization_pct,
            "memory_utilization_pct": self.memory_utilization_pct,
            "num_vms": len(self.vms),
            "num_active_tasks": self.num_active_tasks,
            "queue_length": self.queue_length,
            "completed_tasks": len(self.completed_tasks),
            "is_overloaded": self.is_overloaded,
            "vms": [vm.to_dict() for vm in self.vms],
        }

    @staticmethod
    def new_id() -> str:
        return f"H-{uuid.uuid4().hex[:4].upper()}"
