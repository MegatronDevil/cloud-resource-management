"""
Benchmark module: runs all three scheduling algorithms on the same workload
and returns comparable metrics.
"""

from __future__ import annotations
import copy
from typing import Dict, List, Optional

from simulation.cloud_environment import CloudEnvironment
from simulation.workload_generator import WorkloadGenerator
from simulation.task import Task
from scheduling.round_robin import RoundRobinScheduler
from scheduling.first_fit import FirstFitScheduler
from scheduling.marl_scheduler import MARLScheduler
from evaluation.metrics import compute_metrics, tasks_to_dataframe
from agents.multi_agent_manager import MultiAgentManager


class BenchmarkRunner:
    """
    Runs Round Robin, First Fit, and MARL scheduling on identical workloads.
    Uses fixed seeds for reproducibility.
    """

    def __init__(
        self,
        num_tasks: int = 100,
        workload_intensity: str = "medium",
        seed: int = 42,
        model_dir: str = "data/saved_models",
    ):
        self.num_tasks = num_tasks
        self.workload_intensity = workload_intensity
        self.seed = seed
        self.model_dir = model_dir

        self.results: Dict[str, dict] = {}
        self.task_dataframes: Dict[str, object] = {}

    def _make_env(self) -> CloudEnvironment:
        return CloudEnvironment(seed=self.seed)

    def _generate_tasks(self) -> List[Task]:
        wg = WorkloadGenerator(
            seed=self.seed,
            intensity=self.workload_intensity,
            num_tasks=self.num_tasks,
        )
        return wg.generate_batch()

    def _run_simulation(self, env: CloudEnvironment, scheduler, tasks: List[Task], marl: bool = False) -> dict:
        env.submit_tasks(tasks)
        max_steps = self.num_tasks * 4

        marl_sched = scheduler if marl else None

        for step in range(max_steps):
            arriving = env.get_pending_tasks_at(env.sim_time)
            for task in arriving:
                scheduler.schedule_task(task) if not marl else scheduler.schedule_task(task, greedy=True)

            completed = env.step()

            if marl and marl_sched:
                for t in completed:
                    marl_sched.on_task_completed(t)

            if not env.pending_tasks and all(h.num_active_tasks == 0 for h in env.hosts):
                break

        all_tasks = list(env.all_tasks.values())
        return compute_metrics(all_tasks, env.hosts, env.step_count)

    def run_round_robin(self, progress_callback=None) -> dict:
        env = self._make_env()
        tasks = self._generate_tasks()
        sched = RoundRobinScheduler(env)
        metrics = self._run_simulation(env, sched, tasks)
        self.results["Round Robin"] = metrics
        self.task_dataframes["Round Robin"] = tasks_to_dataframe(list(env.all_tasks.values()))
        if progress_callback:
            progress_callback("Round Robin", metrics)
        return metrics

    def run_first_fit(self, progress_callback=None) -> dict:
        env = self._make_env()
        tasks = self._generate_tasks()
        sched = FirstFitScheduler(env)
        metrics = self._run_simulation(env, sched, tasks)
        self.results["First Fit"] = metrics
        self.task_dataframes["First Fit"] = tasks_to_dataframe(list(env.all_tasks.values()))
        if progress_callback:
            progress_callback("First Fit", metrics)
        return metrics

    def run_marl(self, progress_callback=None) -> dict:
        env = self._make_env()
        tasks = self._generate_tasks()
        sched = MARLScheduler(env, model_dir=self.model_dir)
        # Load pre-trained model if available, otherwise run with exploration
        loaded = sched.manager.load_all()
        metrics = self._run_simulation(env, sched, tasks, marl=True)
        self.results["MARL"] = metrics
        self.task_dataframes["MARL"] = tasks_to_dataframe(list(env.all_tasks.values()))
        if progress_callback:
            progress_callback("MARL", metrics)
        return metrics

    def run_all(self, progress_callback=None) -> Dict[str, dict]:
        self.run_round_robin(progress_callback)
        self.run_first_fit(progress_callback)
        self.run_marl(progress_callback)
        return self.results

    def get_comparison_summary(self) -> Dict[str, dict]:
        return self.results
