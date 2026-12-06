"""
Prediction module: advanced what-if analysis for the digital twin.
"""

from __future__ import annotations
from typing import List, Dict
from simulation.cloud_environment import CloudEnvironment
from simulation.task import Task


def predict_host_load_after_batch(
    env: CloudEnvironment, tasks: List[Task]
) -> List[Dict]:
    """
    Predict per-host utilization if the entire *tasks* batch
    were assigned optimally (best-fit by resource).
    Pure prediction — no environment mutation.
    """
    # Snapshot current utilization
    snapshots = []
    cpu_free = {h.host_id: h.cpu_available for h in env.hosts}
    mem_free = {h.host_id: h.memory_available for h in env.hosts}

    for task in tasks:
        # Try to place greedily on host with most available CPU
        best = max(
            env.hosts,
            key=lambda h: cpu_free[h.host_id],
        )
        if cpu_free[best.host_id] >= task.cpu_requirement and \
           mem_free[best.host_id] >= task.memory_requirement:
            cpu_free[best.host_id] -= task.cpu_requirement
            mem_free[best.host_id] -= task.memory_requirement

    for host in env.hosts:
        cpu_used = host.cpu_capacity - cpu_free[host.host_id]
        mem_used = host.memory_capacity - mem_free[host.host_id]
        snapshots.append({
            "host_id": host.host_id,
            "name": host.name,
            "predicted_cpu_pct": min(100.0, cpu_used / max(host.cpu_capacity, 1) * 100),
            "predicted_mem_pct": min(100.0, mem_used / max(host.memory_capacity, 1) * 100),
        })
    return snapshots
