# Digital Twin and Multi-Agent Reinforcement Learning-Based  
# Intelligent Cloud Resource Management

> **University Engineering Minor Project** — A fully functional, demonstrable prototype built with Python, Streamlit, NumPy/Pandas, and Plotly.

---

## 📋 Project Overview

This system simulates a cloud data centre with:
- **5 physical hosts** with heterogeneous resources
- **Digital Twin** that mirrors the live simulation state
- **Multi-Agent Q-Learning** (one agent per host)
- **3 scheduling algorithms**: Round Robin, First Fit, MARL
- **6-page interactive Streamlit dashboard**

---

## 🗂 Project Structure

```
cloud-resource-management/
│
├── app.py                        ← Streamlit dashboard (entry point)
├── requirements.txt
├── README.md
│
├── simulation/
│   ├── cloud_environment.py      ← Top-level simulation coordinator
│   ├── host.py                   ← Physical host with VM pool
│   ├── virtual_machine.py        ← VM executing tasks
│   ├── task.py                   ← Workload task definition
│   └── workload_generator.py     ← Dynamic task stream generator
│
├── digital_twin/
│   ├── twin_engine.py            ← Digital Twin core (state mirror + prediction)
│   ├── state_synchronizer.py     ← Sync trigger after every step
│   └── prediction.py             ← What-if allocation predictor
│
├── agents/
│   ├── q_learning_agent.py       ← Independent Q-Learning agent
│   ├── multi_agent_manager.py    ← Coordinates all agents + training loop
│   └── reward_function.py        ← Reward/penalty calculator
│
├── scheduling/
│   ├── round_robin.py            ← Round Robin scheduler
│   ├── first_fit.py              ← First Fit scheduler
│   └── marl_scheduler.py         ← MARL scheduler wrapper
│
├── evaluation/
│   ├── metrics.py                ← All performance metrics (documented)
│   ├── benchmark.py              ← Fair 3-algorithm comparison runner
│   └── visualization.py          ← Plotly chart factories
│
├── data/
│   └── saved_models/             ← Persisted Q-table policies (.pkl)
│
└── tests/
    ├── test_environment.py
    ├── test_agents.py
    └── test_scheduler.py
```

---

## ⚙️ Windows Installation

### Prerequisites
- Python 3.11 or 3.12
- pip

### Step 1 — Clone / Download

```
cd "C:\Users\<YourName>\Desktop"
# (project folder is already created as "Minor Project\cloud-resource-management")
cd "Minor Project\cloud-resource-management"
```

### Step 2 — Create Virtual Environment

```powershell
python -m venv venv
.\venv\Scripts\activate
```

### Step 3 — Install Dependencies

```powershell
pip install -r requirements.txt
```

---

## ▶ Running the Application

```powershell
streamlit run app.py
```

The dashboard opens automatically at **http://localhost:8501**

---

## 🚀 One-Click Demo

1. Open the sidebar and click **"🚀 Run Full Demo"**
2. Wait ~30 seconds (trains agents for 20 episodes, runs benchmark)
3. Navigate all 6 pages to explore results

---

## 🧪 Running Tests

```powershell
# From the cloud-resource-management/ directory
pytest tests/ -v
```

Expected: **~30 tests**, all should pass.

---

## 📄 Dashboard Pages

| Page | Description |
|------|-------------|
| 🏠 Executive Dashboard | Live KPIs, gauges, host utilization, quick actions |
| 🔮 Digital Twin | VM-level host mirror, timeline, what-if predictor |
| 🤖 Multi-Agent Control | Per-agent Q-table, epsilon, rewards, training control |
| ⚙️ Workload Management | Generate tasks, run simulation, export CSV |
| 📊 Algorithm Comparison | Fair benchmark with 6 Plotly comparison charts |
| 🔍 Decision Explainability | Every MARL allocation decision logged & explained |

---

## 📐 Performance Metrics (Formulas)

| Metric | Formula |
|--------|---------|
| Avg CPU Utilization | mean(cpu_pct per host per step) |
| Avg Memory Utilization | mean(mem_pct per host per step) |
| Avg Completion Time | mean(completion_time − arrival_time) |
| Avg Response Time | mean(start_time − arrival_time) |
| Task Throughput | completed_tasks / total_steps |
| Task Success Rate | completed / total_submitted × 100 |
| SLA Violation % | violated / total_submitted × 100 |
| Load Balancing Score | 1 − std(host CPU %) / 100 |
| Energy (Wh) | Σ (50 + 0.5 × cpu_pct) / 3600 per step |

---

## 🤖 MARL State Space

Each agent observes a 6-tuple state:

```
(cpu_bin, mem_bin, queue_bin, task_cpu_bin, task_mem_bin, priority_bin)
```

Each bin is discretised into 4 categories. Total state space: 4⁶ = 4096 states.

**Actions:** 0 = Reject, 1 = Accept  
**Algorithm:** Independent Q-Learning with ε-greedy exploration

---

## 📦 Sample Experiment (Reproducible)

```powershell
# From the app, or programmatically:
python -c "
from evaluation.benchmark import BenchmarkRunner
br = BenchmarkRunner(num_tasks=100, workload_intensity='medium', seed=42)
results = br.run_all()
for alg, m in results.items():
    print(f'{alg}: CPU={m[\"avg_cpu_utilization\"]:.1f}% | Success={m[\"task_success_rate\"]:.1f}% | SLA_viol={m[\"sla_violation_pct\"]:.1f}%')
"
```

---

## 💾 CSV Export

- **Simulation results**: Workload Management page → Download Task Results
- **Algorithm comparison**: Algorithm Comparison page → Download Comparison
- **Decision log**: Decision Explainability page → Download Full Decision Log

---

## 🏗 Architecture

```
┌─────────────────────────────────────────┐
│           Streamlit Dashboard            │
│   (6 pages — real-time metrics/charts)  │
└──────────────┬──────────────────────────┘
               │
┌──────────────▼──────────────────────────┐
│         Multi-Agent Manager             │
│  Agent1(H1) Agent2(H2) Agent3(H3) …    │
│  Independent Q-Learning per host        │
└──────┬───────────────────────────┬──────┘
       │                           │
┌──────▼──────┐           ┌────────▼──────┐
│  Scheduler  │           │ Digital Twin  │
│ RR/FF/MARL  │           │  twin_engine  │
└──────┬──────┘           └────────┬──────┘
       │                           │ sync
┌──────▼───────────────────────────▼──────┐
│           Cloud Environment              │
│  Host1  Host2  Host3  Host4  Host5       │
│  (VMs, task queues, resource tracking)  │
└─────────────────────────────────────────┘
```

---

## 📌 Notes

- No real cloud connection is used; this is a simulation-based Digital Twin.
- No GPU required; runs on a standard Windows laptop.
- All metrics are computed from actual simulation data, never hardcoded.
- Random seeds ensure reproducible experiment results.
