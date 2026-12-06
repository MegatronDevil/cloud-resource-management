"""
Pre-train agent policies and run initial experiment.
"""
import os
import sys
sys.path.insert(0, os.path.abspath("."))

from simulation.cloud_environment import CloudEnvironment
from agents.multi_agent_manager import MultiAgentManager
from evaluation.benchmark import BenchmarkRunner
from evaluation.metrics import metrics_to_dataframe

print("Training initial MARL agents...")
env = CloudEnvironment(seed=42)
mgr = MultiAgentManager(env, model_dir="data/saved_models")
mgr.train(num_episodes=30, tasks_per_episode=60, workload_intensity="medium", seed=42)
mgr.save_all()
print("Agents saved to data/saved_models/")

print("Running baseline benchmark experiment...")
br = BenchmarkRunner(num_tasks=80, workload_intensity="medium", seed=42)
results = br.run_all()
df = metrics_to_dataframe(results)
os.makedirs("data", exist_ok=True)
df.to_csv("data/baseline_experiment.csv", index=False)
print("Saved baseline experiment to data/baseline_experiment.csv")

for alg, m in results.items():
    print(f"  {alg}: CPU={m['avg_cpu_utilization']}% | Success={m['task_success_rate']}% | SLA={m['sla_violation_pct']}%")
