"""
Metrics module: computes all performance metrics from simulation results.

Formulas are documented inline.
"""

from __future__ import annotations
import math
from typing import List, Dict, Optional

import numpy as np
import pandas as pd

from simulation.task import Task, TaskStatus
from simulation.host import Host


def compute_metrics(
    tasks: List[Task],
    hosts: List[Host],
    total_steps: int,
) -> dict:
    """
    Compute all performance metrics for a completed simulation run.

    Parameters
    ----------
    tasks      : All tasks submitted in the simulation.
    hosts      : All physical hosts.
    total_steps: Number of simulation steps executed.

    Returns
    -------
    dict with the following keys:
        avg_cpu_utilization       : mean CPU % across hosts over time
        avg_memory_utilization    : mean memory % across hosts over time
        avg_task_completion_time  : mean (completion_time - arrival_time)
        avg_response_time         : mean (start_time - arrival_time)
        task_throughput           : completed tasks / total_steps
        task_success_rate         : completed / total submitted * 100
        sla_violation_pct         : violated / total submitted * 100
        load_balancing_score      : 1 - std(host CPU %s) / 100   (0=bad, 1=perfect)
        estimated_energy_wh       : watts × hours (simple linear model)
    """
    completed = [t for t in tasks if t.status == TaskStatus.COMPLETED]
    failed = [t for t in tasks if t.status in (TaskStatus.FAILED, TaskStatus.REJECTED)]
    total = len(tasks)

    # ---- CPU / Memory (time-averaged across all hosts) ----
    all_cpu = []
    all_mem = []
    for h in hosts:
        if h.cpu_history:
            all_cpu.extend(h.cpu_history)
        if h.memory_history:
            all_mem.extend(h.memory_history)
    avg_cpu = float(np.mean(all_cpu)) if all_cpu else 0.0
    avg_mem = float(np.mean(all_mem)) if all_mem else 0.0

    # ---- Completion time: completion_time − arrival_time ----
    comp_times = [
        t.completion_duration for t in completed if t.completion_duration is not None
    ]
    avg_completion = float(np.mean(comp_times)) if comp_times else 0.0

    # ---- Response time: start_time − arrival_time ----
    resp_times = [
        t.response_time for t in completed if t.response_time is not None
    ]
    avg_response = float(np.mean(resp_times)) if resp_times else 0.0

    # ---- Throughput: completed tasks / simulation steps ----
    throughput = len(completed) / max(total_steps, 1)

    # ---- Success rate ----
    success_rate = len(completed) / max(total, 1) * 100

    # ---- SLA violation % ----
    violated = [t for t in completed if t.is_sla_violated]
    sla_violation_pct = len(violated) / max(total, 1) * 100

    # ---- Load balancing score ----
    # Uses final CPU utilisation snapshot of each host.
    # Score = 1 − (std of host CPU %) / 100
    # Perfect balance → std ≈ 0 → score ≈ 1
    final_cpus = [h.cpu_utilization_pct for h in hosts]
    lb_score = 1.0 - (float(np.std(final_cpus)) / 100.0) if final_cpus else 0.0
    lb_score = max(0.0, min(1.0, lb_score))

    # ---- Energy estimate ----
    # Model: idle power = 50 W/host; active adds 0.5 W per % CPU
    # E (Wh) = Σ_hosts Σ_steps (50 + 0.5 × cpu_pct) / 3600
    energy = 0.0
    for h in hosts:
        for cpu_pct in h.cpu_history:
            watts = 50 + 0.5 * cpu_pct
            energy += watts / 3600          # each step = 1 simulated second
    energy_wh = round(energy, 4)

    return {
        "avg_cpu_utilization": round(avg_cpu, 2),
        "avg_memory_utilization": round(avg_mem, 2),
        "avg_task_completion_time": round(avg_completion, 3),
        "avg_response_time": round(avg_response, 3),
        "task_throughput": round(throughput, 4),
        "task_success_rate": round(success_rate, 2),
        "sla_violation_pct": round(sla_violation_pct, 2),
        "load_balancing_score": round(lb_score, 4),
        "estimated_energy_wh": energy_wh,
        "total_tasks": total,
        "completed_tasks": len(completed),
        "failed_tasks": len(failed),
        "violated_tasks": len(violated),
        "total_steps": total_steps,
    }


def tasks_to_dataframe(tasks: List[Task]) -> pd.DataFrame:
    return pd.DataFrame([t.to_dict() for t in tasks])


def metrics_to_dataframe(metrics_dict: Dict[str, dict]) -> pd.DataFrame:
    """
    Convert {algorithm_name: metrics_dict} to a comparison DataFrame.
    """
    rows = []
    for alg, m in metrics_dict.items():
        row = {"algorithm": alg}
        row.update(m)
        rows.append(row)
    return pd.DataFrame(rows)
