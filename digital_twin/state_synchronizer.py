"""
StateSynchronizer: handles periodic sync between env and digital twin.
"""

from __future__ import annotations
from digital_twin.twin_engine import DigitalTwinEngine
from simulation.cloud_environment import CloudEnvironment


class StateSynchronizer:
    """
    Triggers twin.synchronise() after every scheduling step.
    Can be extended for real-time or event-driven sync.
    """

    def __init__(self, env: CloudEnvironment, twin: DigitalTwinEngine):
        self.env = env
        self.twin = twin
        self._sync_interval: int = 1  # sync every N steps

    def on_step_complete(self, step: int):
        if step % self._sync_interval == 0:
            self.twin.synchronise()

    def force_sync(self):
        self.twin.synchronise()
