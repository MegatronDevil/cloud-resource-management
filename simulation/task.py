"""
Task module: Defines cloud workload tasks with all required attributes.
"""

from __future__ import annotations
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class TaskStatus(Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    REJECTED = "rejected"


class TaskPriority(Enum):
    LOW = 1
    MEDIUM = 2
    HIGH = 3
    CRITICAL = 4


@dataclass
class Task:
    """Represents a cloud workload task."""
    task_id: str
    cpu_requirement: float          # percentage of one core (0–100)
    memory_requirement: float       # MB
    processing_length: float        # simulated time-steps to complete
    arrival_time: float             # simulation step when task arrives
    deadline: float                 # simulation step by which task must complete
    priority: int                   # 1=low … 4=critical

    # Mutable runtime state
    status: TaskStatus = TaskStatus.PENDING
    assigned_host_id: Optional[str] = None
    start_time: Optional[float] = None
    completion_time: Optional[float] = None
    remaining_work: float = field(init=False)
    wait_start: float = field(init=False)

    def __post_init__(self):
        self.remaining_work = self.processing_length
        self.wait_start = self.arrival_time

    # ------------------------------------------------------------------ #
    @property
    def response_time(self) -> Optional[float]:
        """Time from arrival until task starts executing."""
        if self.start_time is None:
            return None
        return self.start_time - self.arrival_time

    @property
    def completion_duration(self) -> Optional[float]:
        """Total time from arrival to completion."""
        if self.completion_time is None:
            return None
        return self.completion_time - self.arrival_time

    @property
    def is_sla_violated(self) -> bool:
        """True if the task missed its deadline."""
        if self.completion_time is not None:
            return self.completion_time > self.deadline
        return False

    @property
    def waiting_time(self) -> Optional[float]:
        """Time the task waited before being assigned."""
        if self.start_time is None:
            return None
        return self.start_time - self.arrival_time

    def tick(self, steps: float = 1.0) -> bool:
        """
        Advance processing by *steps*.
        Returns True when task finishes in this tick.
        """
        if self.status != TaskStatus.RUNNING:
            return False
        self.remaining_work -= steps
        if self.remaining_work <= 0:
            self.remaining_work = 0
            return True
        return False

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "cpu_requirement": self.cpu_requirement,
            "memory_requirement": self.memory_requirement,
            "processing_length": self.processing_length,
            "arrival_time": self.arrival_time,
            "deadline": self.deadline,
            "priority": self.priority,
            "status": self.status.value,
            "assigned_host_id": self.assigned_host_id,
            "start_time": self.start_time,
            "completion_time": self.completion_time,
            "remaining_work": self.remaining_work,
            "response_time": self.response_time,
            "completion_duration": self.completion_duration,
            "is_sla_violated": self.is_sla_violated,
        }

    @staticmethod
    def new_id() -> str:
        return f"T-{uuid.uuid4().hex[:6].upper()}"
