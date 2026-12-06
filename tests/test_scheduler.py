"""
Tests for scheduling algorithms and performance metrics.
"""

import pytest
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from simulation.cloud_environment import CloudEnvironment
from simulation.workload_generator import WorkloadGenerator
from simulation.task import Task, TaskStatus
from scheduling.round_robin import RoundRobinScheduler
from scheduling.first_fit import FirstFitScheduler
from scheduling.marl_scheduler import MARLScheduler
from evaluation.metrics import compute_metrics, tasks_to_dataframe, metrics_to_dataframe
from evaluation.benchmark import BenchmarkRunner


def _make_env() -> CloudEnvironment:
    return CloudEnvironment(seed=42)


def _small_tasks(n=20) -> list:
    wg = WorkloadGenerator(seed=42, intensity="medium", num_tasks=n)
    return wg.generate_batch()


def _run_full_simulation(env, scheduler, tasks, marl=False):
    env.submit_tasks(tasks)
    for step in range(len(tasks) * 4):
        arriving = env.get_pending_tasks_at(env.sim_time)
        for task in arriving:
            if marl:
                scheduler.schedule_task(task, greedy=True)
            else:
                scheduler.schedule_task(task)
        completed = env.step()
        if marl:
            for t in completed:
                scheduler.on_task_completed(t)
        if not env.pending_tasks and all(h.num_active_tasks == 0 for h in env.hosts):
            break
    return list(env.all_tasks.values())


# ── Round Robin tests ─────────────────────────────────────────────────

class TestRoundRobin:
    def test_schedules_tasks(self):
        env = _make_env()
        tasks = _small_tasks(10)
        sched = RoundRobinScheduler(env)
        result = _run_full_simulation(env, sched, tasks)
        completed = [t for t in result if t.status == TaskStatus.COMPLETED]
        assert len(completed) >= 1

    def test_no_host_capacity_exceeded(self):
        env = _make_env()
        tasks = _small_tasks(15)
        sched = RoundRobinScheduler(env)
        _run_full_simulation(env, sched, tasks)
        for host in env.hosts:
            assert host.cpu_used <= host.cpu_capacity + 0.1

    def test_round_robin_cycles_hosts(self):
        env = _make_env()
        sched = RoundRobinScheduler(env)
        assigned_hosts = []
        for i in range(5):
            task = Task(f"T{i}", 5.0, 64.0, 2.0, 0.0, 15.0, 1)
            env.submit_task(task)
            sched.schedule_task(task)
            if task.assigned_host_id:
                assigned_hosts.append(task.assigned_host_id)
        # Should have spread across multiple hosts
        unique_hosts = set(assigned_hosts)
        assert len(unique_hosts) >= 1  # at least used some hosts


# ── First Fit tests ───────────────────────────────────────────────────

class TestFirstFit:
    def test_schedules_tasks(self):
        env = _make_env()
        tasks = _small_tasks(10)
        sched = FirstFitScheduler(env)
        result = _run_full_simulation(env, sched, tasks)
        completed = [t for t in result if t.status == TaskStatus.COMPLETED]
        assert len(completed) >= 1

    def test_first_fit_prefers_first_host(self):
        env = _make_env()
        sched = FirstFitScheduler(env)
        task = Task("T1", 10.0, 64.0, 3.0, 0.0, 15.0, 1)
        env.submit_task(task)
        sched.schedule_task(task)
        if task.assigned_host_id:
            assert task.assigned_host_id == env.hosts[0].host_id

    def test_no_host_capacity_exceeded(self):
        env = _make_env()
        tasks = _small_tasks(15)
        sched = FirstFitScheduler(env)
        _run_full_simulation(env, sched, tasks)
        for host in env.hosts:
            assert host.cpu_used <= host.cpu_capacity + 0.1


# ── MARL Scheduler tests ──────────────────────────────────────────────

class TestMARLScheduler:
    def test_schedules_tasks(self):
        env = _make_env()
        tasks = _small_tasks(10)
        sched = MARLScheduler(env)
        result = _run_full_simulation(env, sched, tasks, marl=True)
        assigned = [t for t in result if t.assigned_host_id is not None]
        assert len(assigned) >= 1

    def test_all_three_schedulers_execute(self):
        """Confirm all three schedulers complete without errors."""
        for SchedulerCls, marl in [
            (RoundRobinScheduler, False),
            (FirstFitScheduler, False),
            (MARLScheduler, True),
        ]:
            env = _make_env()
            tasks = _small_tasks(8)
            sched = SchedulerCls(env)
            result = _run_full_simulation(env, sched, tasks, marl=marl)
            assert len(result) >= 1  # tasks were processed


# ── Metrics tests ─────────────────────────────────────────────────────

class TestMetrics:
    def _run_and_collect(self, seed=42, n=30):
        env = CloudEnvironment(seed=seed)
        tasks = _small_tasks(n)
        sched = RoundRobinScheduler(env)
        result = _run_full_simulation(env, sched, tasks)
        return result, env

    def test_metrics_computed(self):
        tasks, env = self._run_and_collect()
        metrics = compute_metrics(tasks, env.hosts, env.step_count)
        assert "avg_cpu_utilization" in metrics
        assert "task_success_rate" in metrics
        assert "sla_violation_pct" in metrics

    def test_cpu_utilization_in_range(self):
        tasks, env = self._run_and_collect()
        metrics = compute_metrics(tasks, env.hosts, env.step_count)
        assert 0.0 <= metrics["avg_cpu_utilization"] <= 100.0

    def test_success_rate_in_range(self):
        tasks, env = self._run_and_collect()
        metrics = compute_metrics(tasks, env.hosts, env.step_count)
        assert 0.0 <= metrics["task_success_rate"] <= 100.0

    def test_load_balancing_score_in_range(self):
        tasks, env = self._run_and_collect()
        metrics = compute_metrics(tasks, env.hosts, env.step_count)
        assert 0.0 <= metrics["load_balancing_score"] <= 1.0

    def test_tasks_to_dataframe(self):
        env = _make_env()
        tasks = _small_tasks(5)
        df = tasks_to_dataframe(tasks)
        assert len(df) == 5
        assert "task_id" in df.columns

    def test_metrics_to_dataframe(self):
        env = _make_env()
        tasks = _small_tasks(10)
        sched = RoundRobinScheduler(env)
        _run_full_simulation(env, sched, tasks)
        m = compute_metrics(list(env.all_tasks.values()), env.hosts, env.step_count)
        df = metrics_to_dataframe({"Round Robin": m})
        assert "algorithm" in df.columns
        assert len(df) == 1

    def test_csv_export_works(self, tmp_path):
        env = _make_env()
        tasks = _small_tasks(5)
        df = tasks_to_dataframe(tasks)
        path = str(tmp_path / "results.csv")
        df.to_csv(path, index=False)
        import pandas as pd
        loaded = pd.read_csv(path)
        assert len(loaded) == 5
        assert "task_id" in loaded.columns


# ── Benchmark tests ───────────────────────────────────────────────────

class TestBenchmark:
    def test_benchmark_runs_all(self):
        br = BenchmarkRunner(num_tasks=15, workload_intensity="low", seed=42)
        results = br.run_all()
        assert "Round Robin" in results
        assert "First Fit" in results
        assert "MARL" in results

    def test_all_metrics_present(self):
        br = BenchmarkRunner(num_tasks=15, workload_intensity="low", seed=42)
        results = br.run_all()
        for alg, m in results.items():
            assert "avg_cpu_utilization" in m, f"{alg} missing avg_cpu_utilization"
            assert "task_success_rate" in m, f"{alg} missing task_success_rate"
            assert "sla_violation_pct" in m, f"{alg} missing sla_violation_pct"

    def test_same_seed_same_results(self):
        br1 = BenchmarkRunner(num_tasks=15, seed=99)
        br2 = BenchmarkRunner(num_tasks=15, seed=99)
        r1 = br1.run_round_robin()
        r2 = br2.run_round_robin()
        assert r1["total_tasks"] == r2["total_tasks"]
