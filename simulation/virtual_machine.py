"""
VirtualMachine module: represents a VM running on a physical host.
"""

from __future__ import annotations
import uuid
from dataclasses import dataclass, field
from typing import Optional, List
from simulation.task import Task, TaskStatus


@dataclass
class VirtualMachine:
    """A virtual machine that executes tasks."""
    vm_id: str
    host_id: str
    cpu_allocated: float          # CPU cores (fractional allowed)
    memory_allocated: float       # MB
    cpu_capacity: float           # max cores this VM can use
    memory_capacity: float        # max MB

    current_task: Optional[Task] = None
    completed_tasks: List[str] = field(default_factory=list)
    is_active: bool = True

    # ------------------------------------------------------------------ #
    @property
    def cpu_utilization(self) -> float:
        """0–100 % of VM CPU capacity used by current task."""
        if self.current_task is None:
            return 0.0
        return min(100.0, self.current_task.cpu_requirement /
                   max(self.cpu_capacity, 1) * 100)

    @property
    def memory_utilization(self) -> float:
        """0–100 % of VM memory capacity used."""
        if self.current_task is None:
            return 0.0
        return min(100.0, self.current_task.memory_requirement /
                   max(self.memory_capacity, 1) * 100)

    @property
    def is_idle(self) -> bool:
        return self.current_task is None

    def can_accept(self, task: Task) -> bool:
        return (self.is_idle and
                task.cpu_requirement <= self.cpu_capacity and
                task.memory_requirement <= self.memory_capacity)

    def assign_task(self, task: Task, sim_time: float) -> bool:
        if not self.can_accept(task):
            return False
        self.current_task = task
        task.assigned_host_id = self.host_id
        task.status = TaskStatus.RUNNING
        task.start_time = sim_time
        return True

    def tick(self, sim_time: float) -> Optional[Task]:
        """
        Advance one simulation tick.
        Returns the completed task (or None).
        """
        if self.current_task is None:
            return None
        done = self.current_task.tick(1.0)
        if done:
            task = self.current_task
            task.status = TaskStatus.COMPLETED
            task.completion_time = sim_time
            self.completed_tasks.append(task.task_id)
            self.current_task = None
            return task
        return None

    def to_dict(self) -> dict:
        return {
            "vm_id": self.vm_id,
            "host_id": self.host_id,
            "cpu_allocated": self.cpu_allocated,
            "memory_allocated": self.memory_allocated,
            "cpu_capacity": self.cpu_capacity,
            "memory_capacity": self.memory_capacity,
            "cpu_utilization": self.cpu_utilization,
            "memory_utilization": self.memory_utilization,
            "is_idle": self.is_idle,
            "is_active": self.is_active,
            "current_task": self.current_task.task_id if self.current_task else None,
            "completed_tasks_count": len(self.completed_tasks),
        }

    @staticmethod
    def new_id() -> str:
        return f"VM-{uuid.uuid4().hex[:5].upper()}"
