"""
Tests for the cloud simulation environment and host/task components.
"""

import pytest
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from simulation.task import Task, TaskStatus
from simulation.host import Host
from simulation.virtual_machine import VirtualMachine
from simulation.cloud_environment import CloudEnvironment
from simulation.workload_generator import WorkloadGenerator


# ── Task tests ────────────────────────────────────────────────────────

class TestTask:
    def test_task_creation(self):
        t = Task("T001", 50.0, 512.0, 10.0, 0.0, 20.0, 2)
        assert t.task_id == "T001"
        assert t.cpu_requirement == 50.0
        assert t.status == TaskStatus.PENDING
        assert t.remaining_work == 10.0

    def test_task_tick_completes(self):
        t = Task("T002", 30.0, 256.0, 3.0, 0.0, 10.0, 1)
        t.status = TaskStatus.RUNNING
        t.start_time = 0.0
        done = False
        for _ in range(3):
            done = t.tick(1.0)
        assert done is True
        assert t.remaining_work == 0.0

    def test_sla_violation(self):
        t = Task("T003", 20.0, 128.0, 5.0, 0.0, 3.0, 2)
        t.status = TaskStatus.COMPLETED
        t.completion_time = 10.0  # past deadline of 3.0
        assert t.is_sla_violated is True

    def test_no_sla_violation(self):
        t = Task("T004", 20.0, 128.0, 5.0, 0.0, 15.0, 2)
        t.status = TaskStatus.COMPLETED
        t.completion_time = 8.0
        assert t.is_sla_violated is False

    def test_task_to_dict(self):
        t = Task("T005", 40.0, 512.0, 8.0, 1.0, 15.0, 3)
        d = t.to_dict()
        assert d["task_id"] == "T005"
        assert d["cpu_requirement"] == 40.0
        assert "status" in d


# ── VirtualMachine tests ──────────────────────────────────────────────

class TestVirtualMachine:
    def _make_vm(self):
        return VirtualMachine("VM1", "H1", 0, 0, 100.0, 1024.0)

    def test_vm_initial_idle(self):
        vm = self._make_vm()
        assert vm.is_idle is True

    def test_vm_can_accept(self):
        vm = self._make_vm()
        t = Task("T1", 50.0, 512.0, 5.0, 0.0, 15.0, 2)
        assert vm.can_accept(t) is True

    def test_vm_cannot_accept_exceeds_cpu(self):
        vm = self._make_vm()
        t = Task("T1", 150.0, 512.0, 5.0, 0.0, 15.0, 2)
        assert vm.can_accept(t) is False

    def test_vm_assign_task(self):
        vm = self._make_vm()
        t = Task("T1", 50.0, 512.0, 3.0, 0.0, 15.0, 2)
        result = vm.assign_task(t, 1.0)
        assert result is True
        assert vm.is_idle is False
        assert t.status == TaskStatus.RUNNING

    def test_vm_completes_task(self):
        vm = self._make_vm()
        t = Task("T1", 50.0, 256.0, 2.0, 0.0, 10.0, 2)
        vm.assign_task(t, 1.0)
        done = vm.tick(1.0)  # 1 step
        assert done is None   # not done yet
        done = vm.tick(2.0)   # 2nd step → should complete
        assert done is not None
        assert done.status == TaskStatus.COMPLETED


# ── Host tests ────────────────────────────────────────────────────────

class TestHost:
    def _make_host(self) -> Host:
        host = Host("H1", "Alpha", cpu_capacity=400.0, memory_capacity=8192.0)
        for i in range(4):
            vm = VirtualMachine(f"VM{i}", "H1", 0, 0, 100.0, 2048.0)
            host.vms.append(vm)
        return host

    def test_host_initial_zero_utilization(self):
        h = self._make_host()
        assert h.cpu_utilization_pct == 0.0
        assert h.memory_utilization_pct == 0.0

    def test_host_capacity_never_exceeded(self):
        h = self._make_host()
        # Try to assign more tasks than VMs
        for i in range(10):
            t = Task(f"T{i}", 50.0, 512.0, 5.0, 0.0, 20.0, 2)
            h.assign_task(t, float(i))
        # Only 4 VMs, so at most 4 tasks can run
        assert h.num_active_tasks <= 4
        # CPU used must not exceed capacity
        assert h.cpu_used <= h.cpu_capacity + 0.001  # small float tolerance

    def test_host_tick_completes_tasks(self):
        h = self._make_host()
        t = Task("T1", 50.0, 512.0, 2.0, 0.0, 15.0, 2)
        h.assign_task(t, 0.0)
        completed = []
        for step in range(5):
            done = h.tick(float(step + 1))
            completed.extend(done)
        assert len(completed) >= 1
        assert completed[0].status == TaskStatus.COMPLETED

    def test_host_cpu_history_recorded(self):
        h = self._make_host()
        h.tick(1.0)
        h.tick(2.0)
        assert len(h.cpu_history) == 2


# ── CloudEnvironment tests ────────────────────────────────────────────

class TestCloudEnvironment:
    def test_environment_has_hosts(self):
        env = CloudEnvironment(seed=0)
        assert len(env.hosts) > 0

    def test_submit_and_pending(self):
        env = CloudEnvironment(seed=0)
        t = Task("T1", 30.0, 256.0, 5.0, 0.0, 20.0, 2)
        env.submit_task(t)
        assert len(env.pending_tasks) == 1
        assert "T1" in env.all_tasks

    def test_assign_task_to_host(self):
        env = CloudEnvironment(seed=0)
        t = Task("T1", 30.0, 256.0, 5.0, 0.0, 20.0, 2)
        env.submit_task(t)
        host_id = env.hosts[0].host_id
        ok, reason = env.assign_task_to_host(t, host_id)
        assert ok is True
        assert t not in env.pending_tasks

    def test_step_advances_time(self):
        env = CloudEnvironment(seed=0)
        env.step()
        assert env.sim_time == 1.0
        assert env.step_count == 1

    def test_reset_clears_state(self):
        env = CloudEnvironment(seed=0)
        t = Task("T1", 30.0, 256.0, 5.0, 0.0, 20.0, 2)
        env.submit_task(t)
        env.step()
        env.reset()
        assert env.sim_time == 0.0
        assert len(env.pending_tasks) == 0
        assert len(env.all_tasks) == 0


# ── WorkloadGenerator tests ───────────────────────────────────────────

class TestWorkloadGenerator:
    def test_generates_batch(self):
        wg = WorkloadGenerator(seed=42, intensity="medium", num_tasks=50)
        tasks = wg.generate_batch()
        assert len(tasks) == 50

    def test_reproducible_with_seed(self):
        wg1 = WorkloadGenerator(seed=1, intensity="medium", num_tasks=20)
        wg2 = WorkloadGenerator(seed=1, intensity="medium", num_tasks=20)
        t1 = wg1.generate_batch()
        t2 = wg2.generate_batch()
        assert [t.task_id for t in t1] == [t.task_id for t in t2]
        assert [t.cpu_requirement for t in t1] == [t.cpu_requirement for t in t2]

    def test_all_intensities_work(self):
        for intensity in WorkloadGenerator.available_intensities():
            wg = WorkloadGenerator(seed=42, intensity=intensity, num_tasks=10)
            tasks = wg.generate_batch()
            assert len(tasks) == 10

    def test_task_fields_valid(self):
        wg = WorkloadGenerator(seed=42, intensity="high", num_tasks=30)
        tasks = wg.generate_batch()
        for t in tasks:
            assert t.cpu_requirement > 0
            assert t.memory_requirement > 0
            assert t.processing_length > 0
            assert t.deadline > t.arrival_time
            assert 1 <= t.priority <= 4
