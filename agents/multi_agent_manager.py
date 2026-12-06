"""
MultiAgentManager: coordinates all Q-learning agents.
"""

from __future__ import annotations
import os
from typing import Dict, List, Optional, Tuple

from agents.q_learning_agent import QLearningAgent
from agents.reward_function import RewardFunction
from simulation.cloud_environment import CloudEnvironment
from simulation.host import Host
from simulation.task import Task, TaskStatus


class MultiAgentManager:
    """
    Manages one QLearningAgent per host.

    Responsibilities
    ----------------
    - Instantiate agents on environment init.
    - For each incoming task, collect accept/reject votes from agents.
    - Select the best willing host.
    - Propagate rewards.
    - Handle episode boundaries and policy persistence.
    """

    def __init__(self, env: CloudEnvironment, model_dir: str = "data/saved_models"):
        self.env = env
        self.model_dir = model_dir
        self.reward_fn = RewardFunction()

        self.agents: Dict[str, QLearningAgent] = {}
        for idx, host in enumerate(env.hosts):
            agent = QLearningAgent(
                agent_id=f"Agent-{idx+1}",
                host_id=host.host_id,
            )
            self.agents[host.host_id] = agent

        self.global_reward_history: List[float] = []
        self.allocation_log: List[dict] = []

    # ------------------------------------------------------------------ #
    # Core scheduling call
    # ------------------------------------------------------------------ #

    def schedule_task(self, task: Task, greedy: bool = False) -> Tuple[bool, dict]:
        """
        Run all agents' policies for *task*.
        Select the best accepting host (lowest combined utilisation).
        Returns (success, decision_info).
        """
        willing: List[Tuple[Host, QLearningAgent, tuple]] = []
        all_host_ids = [h.host_id for h in self.env.hosts]

        for host in self.env.hosts:
            agent = self.agents[host.host_id]
            state = agent.encode_state(host, task)
            decision = agent.select_action(state, greedy=greedy)

            if decision == 1 and host.can_accept(task):
                willing.append((host, agent, state))

        if not willing:
            # All agents rejected or no host has capacity
            for host in self.env.hosts:
                agent = self.agents[host.host_id]
                state = agent.encode_state(host, task)
                reward = self.reward_fn.compute_reject_reward(task, self.env.sim_time)
                next_state = agent.encode_state(host, task)
                agent.update(state, 0, reward, next_state, done=False)
                agent.log_decision(task, host, 0, reward, "No capacity / rejected", all_host_ids, self.env.sim_time)
                self.global_reward_history.append(reward)
            self.env.reject_task(task)
            return False, {"reason": "No suitable host", "task_id": task.task_id}

        # Choose best host: lowest average utilisation among willing hosts
        def host_score(item):
            h, _, _ = item
            return (h.cpu_utilization_pct + h.memory_utilization_pct) / 2

        best_host, best_agent, best_state = min(willing, key=host_score)
        alternatives = [h.host_id for h, _, _ in willing if h.host_id != best_host.host_id]

        # Assign task
        ok, reason = self.env.assign_task_to_host(task, best_host.host_id)
        reward = self.reward_fn.compute_accept_reward(best_host, task, self.env.sim_time)

        # Update selected agent
        next_state = best_agent.encode_state(best_host, task)
        best_agent.update(best_state, 1, reward, next_state)
        best_agent.log_decision(task, best_host, 1, reward, reason, alternatives, self.env.sim_time)
        self.global_reward_history.append(reward)

        # Penalise losing agents that said accept but weren't chosen
        for host, agent, state in willing:
            if host.host_id != best_host.host_id:
                # small positive reward for being willing but not selected
                ns = agent.encode_state(host, task)
                agent.update(state, 1, 0.1, ns)

        # Penalise agents that rejected
        for host in self.env.hosts:
            if not any(h.host_id == host.host_id for h, _, _ in willing):
                agent = self.agents[host.host_id]
                state = agent.encode_state(host, task)
                ns = state
                agent.update(state, 0, -0.1, ns)

        log_entry = {
            "sim_time": self.env.sim_time,
            "task_id": task.task_id,
            "selected_host": best_host.host_id,
            "reward": reward,
            "reason": reason,
            "alternatives": alternatives,
            "cpu_before": best_host.cpu_utilization_pct,
            "mem_before": best_host.memory_utilization_pct,
            "task_cpu": task.cpu_requirement,
            "task_mem": task.memory_requirement,
            "task_priority": task.priority,
            "agent_id": best_agent.agent_id,
        }
        self.allocation_log.append(log_entry)
        return True, log_entry

    # ------------------------------------------------------------------ #
    # Completion rewards
    # ------------------------------------------------------------------ #

    def on_task_completed(self, task: Task):
        """Call after each simulation step to propagate completion rewards."""
        if task.assigned_host_id is None:
            return
        host = self.env.get_host(task.assigned_host_id)
        agent = self.agents.get(task.assigned_host_id)
        if host is None or agent is None:
            return
        reward = self.reward_fn.compute_completion_reward(task, host)
        # Dummy state update for completion
        state = (0, 0, 0, 0, 0, task.priority - 1)
        agent.update(state, 1, reward, state, done=True)
        self.global_reward_history.append(reward)

    def end_episode(self):
        for agent in self.agents.values():
            agent.end_episode()

    # ------------------------------------------------------------------ #
    # Training loop
    # ------------------------------------------------------------------ #

    def train(
        self,
        num_episodes: int = 50,
        tasks_per_episode: int = 100,
        workload_intensity: str = "medium",
        seed: int = 42,
        progress_callback=None,
    ):
        """
        Run *num_episodes* training episodes.
        Each episode resets the environment and runs a full workload.
        """
        from simulation.workload_generator import WorkloadGenerator

        wg = WorkloadGenerator(seed=seed, intensity=workload_intensity, num_tasks=tasks_per_episode)

        for ep in range(num_episodes):
            self.env.reset()
            tasks = wg.generate_batch()
            self.env.submit_tasks(tasks)

            # Run until all tasks processed or timeout
            max_steps = tasks_per_episode * 3
            for step in range(max_steps):
                # Schedule pending tasks
                arriving = self.env.get_pending_tasks_at(self.env.sim_time)
                for task in arriving:
                    self.schedule_task(task, greedy=False)

                completed = self.env.step()
                for t in completed:
                    self.on_task_completed(t)

                if not self.env.pending_tasks and all(
                    h.num_active_tasks == 0 for h in self.env.hosts
                ):
                    break

            self.end_episode()

            if progress_callback:
                progress_callback(ep + 1, num_episodes)

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #

    def save_all(self):
        os.makedirs(self.model_dir, exist_ok=True)
        for host_id, agent in self.agents.items():
            path = os.path.join(self.model_dir, f"{agent.agent_id}.pkl")
            agent.save(path)

    def load_all(self) -> bool:
        success = False
        for host_id, agent in self.agents.items():
            path = os.path.join(self.model_dir, f"{agent.agent_id}.pkl")
            if os.path.exists(path):
                agent.load(path)
                agent.epsilon = agent.epsilon_min  # greedy after load
                success = True
        return success

    # ------------------------------------------------------------------ #
    # Info
    # ------------------------------------------------------------------ #

    def get_all_agent_info(self) -> List[dict]:
        return [a.to_dict() for a in self.agents.values()]

    def get_decision_log(self) -> List[dict]:
        return self.allocation_log

    def avg_global_reward(self) -> float:
        if not self.global_reward_history:
            return 0.0
        import numpy as np
        return float(np.mean(self.global_reward_history[-200:]))
