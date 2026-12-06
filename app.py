"""
app.py — Streamlit dashboard for the Digital Twin MARL Cloud Resource Management System.

Run with:   streamlit run app.py
"""

from __future__ import annotations
import os
import io
import sys
import copy
import time
import random
import pickle
import json
from typing import Optional, List, Dict, Any

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

# ── Project root on path ──────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(__file__))

from simulation.cloud_environment import CloudEnvironment
from simulation.workload_generator import WorkloadGenerator
from simulation.task import Task, TaskStatus
from simulation.host import Host
from digital_twin.twin_engine import DigitalTwinEngine
from digital_twin.state_synchronizer import StateSynchronizer
from agents.multi_agent_manager import MultiAgentManager
from scheduling.round_robin import RoundRobinScheduler
from scheduling.first_fit import FirstFitScheduler
from scheduling.marl_scheduler import MARLScheduler
from evaluation.metrics import compute_metrics, tasks_to_dataframe, metrics_to_dataframe
from evaluation.benchmark import BenchmarkRunner
from evaluation import visualization as viz

# ══════════════════════════════════════════════════════════════════════
# PAGE CONFIG
# ══════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Cloud Resource Manager — Digital Twin MARL",
    page_icon="☁️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Base dark theme */
    .stApp { background-color: #0E1117; color: #FAFAFA; }
    section[data-testid="stSidebar"] { background-color: #0A0D14; }

    /* Metric cards */
    div[data-testid="metric-container"] {
        background: linear-gradient(135deg, #1A1D2E 0%, #12152A 100%);
        border: 1px solid #2A3050;
        border-radius: 12px;
        padding: 16px;
        box-shadow: 0 4px 15px rgba(0,212,255,0.08);
    }
    div[data-testid="metric-container"] label { color: #8891B4 !important; font-size: 0.8rem; }
    div[data-testid="metric-container"] [data-testid="stMetricValue"] {
        color: #00D4FF !important; font-size: 1.8rem; font-weight: 700;
    }

    /* Section headers */
    .section-header {
        background: linear-gradient(90deg, #00D4FF22, transparent);
        border-left: 4px solid #00D4FF;
        padding: 8px 16px;
        margin: 16px 0 12px 0;
        border-radius: 0 8px 8px 0;
        font-size: 1.1rem;
        font-weight: 600;
        color: #FAFAFA;
    }

    /* Status badges */
    .badge-green  { background:#00FF8822; color:#00FF88; padding:3px 10px; border-radius:20px; font-size:.8rem; border:1px solid #00FF8855; }
    .badge-red    { background:#FF4B4B22; color:#FF4B4B; padding:3px 10px; border-radius:20px; font-size:.8rem; border:1px solid #FF4B4B55; }
    .badge-yellow { background:#FFD70022; color:#FFD700; padding:3px 10px; border-radius:20px; font-size:.8rem; border:1px solid #FFD70055; }
    .badge-blue   { background:#00D4FF22; color:#00D4FF; padding:3px 10px; border-radius:20px; font-size:.8rem; border:1px solid #00D4FF55; }

    /* Host card */
    .host-card {
        background: linear-gradient(135deg, #1A1D2E, #12152A);
        border: 1px solid #2A3050;
        border-radius: 12px;
        padding: 16px;
        margin-bottom: 12px;
    }
    .host-card.overloaded { border-color: #FF4B4B; box-shadow: 0 0 12px rgba(255,75,75,0.3); }

    /* Progress bar */
    .custom-progress { background: #2A3050; border-radius: 4px; height: 8px; overflow: hidden; }
    .custom-progress-fill { height: 100%; border-radius: 4px; transition: width 0.4s; }

    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #00D4FF, #0094B3);
        color: #0E1117; font-weight: 700; border: none;
        border-radius: 8px; padding: 10px 24px;
    }
    .stButton > button:hover { background: linear-gradient(135deg, #00AADD, #0077AA); }

    /* Dataframe */
    .stDataFrame { border-radius: 8px; overflow: hidden; }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] { background: #1A1D2E; border-radius: 8px; }
    .stTabs [data-baseweb="tab"] { color: #8891B4; }
    .stTabs [aria-selected="true"] { background: #00D4FF22; color: #00D4FF !important; }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════
# SESSION STATE INITIALISATION
# ══════════════════════════════════════════════════════════════════════

def init_session():
    if "env" not in st.session_state:
        st.session_state.env = CloudEnvironment(seed=42)
    if "twin" not in st.session_state:
        st.session_state.twin = DigitalTwinEngine(st.session_state.env)
    if "sync" not in st.session_state:
        st.session_state.sync = StateSynchronizer(
            st.session_state.env, st.session_state.twin
        )
    if "marl_manager" not in st.session_state:
        st.session_state.marl_manager = MultiAgentManager(
            st.session_state.env, model_dir="data/saved_models"
        )
    if "workload_gen" not in st.session_state:
        st.session_state.workload_gen = WorkloadGenerator(seed=42, intensity="medium", num_tasks=100)
    if "sim_running" not in st.session_state:
        st.session_state.sim_running = False
    if "agent_trained" not in st.session_state:
        st.session_state.agent_trained = False
    if "benchmark_results" not in st.session_state:
        st.session_state.benchmark_results = {}
    if "decision_log" not in st.session_state:
        st.session_state.decision_log = []
    if "training_progress" not in st.session_state:
        st.session_state.training_progress = []
    if "sim_step" not in st.session_state:
        st.session_state.sim_step = 0
    if "workload_intensity" not in st.session_state:
        st.session_state.workload_intensity = "medium"
    if "demo_complete" not in st.session_state:
        st.session_state.demo_complete = False
    if "current_scheduler" not in st.session_state:
        st.session_state.current_scheduler = "MARL"
    if "task_log" not in st.session_state:
        st.session_state.task_log = []


init_session()


# ══════════════════════════════════════════════════════════════════════
# SIDEBAR NAVIGATION
# ══════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("""
    <div style="text-align:center; padding: 20px 0 10px 0;">
        <div style="font-size:2.5rem;">☁️</div>
        <div style="font-size:1.1rem; font-weight:700; color:#00D4FF;">Cloud Resource Manager</div>
        <div style="font-size:0.75rem; color:#8891B4;">Digital Twin + MARL</div>
    </div>
    <hr style="border-color:#2A3050; margin:10px 0;">
    """, unsafe_allow_html=True)

    page = st.radio(
        "Navigation",
        options=[
            "🏠 Executive Dashboard",
            "🔮 Digital Twin",
            "🤖 Multi-Agent Control",
            "⚙️ Workload Management",
            "📊 Algorithm Comparison",
            "🔍 Decision Explainability",
        ],
        label_visibility="collapsed",
    )

    st.markdown("<hr style='border-color:#2A3050; margin:10px 0;'>", unsafe_allow_html=True)

    # Quick status
    env = st.session_state.env
    st.markdown(f"""
    <div style="font-size:0.8rem; color:#8891B4; margin-bottom:4px;">System Status</div>
    <div style="color:#00D4FF;">⏱ Sim Time: <b>{env.sim_time:.0f}</b></div>
    <div style="color:#7B2FBE;">🖥 Hosts: <b>{len(env.hosts)}</b></div>
    <div style="color:#00FF88;">✅ Completed: <b>{sum(len(h.completed_tasks) for h in env.hosts)}</b></div>
    <div style="color:#FFD700;">⏳ Pending: <b>{len(env.pending_tasks)}</b></div>
    <div style="color:#FF4B4B;">⚠ Overloaded: <b>{sum(1 for h in env.hosts if h.is_overloaded)}</b></div>
    """, unsafe_allow_html=True)

    st.markdown("<hr style='border-color:#2A3050; margin:10px 0;'>", unsafe_allow_html=True)

    # 1-click demo
    if st.button("🚀 Run Full Demo", use_container_width=True):
        st.session_state._run_demo = True

    if st.button("🔄 Reset All", use_container_width=True):
        for key in ["env","twin","sync","marl_manager","workload_gen",
                    "sim_running","agent_trained","benchmark_results",
                    "decision_log","training_progress","sim_step","task_log"]:
            if key in st.session_state:
                del st.session_state[key]
        st.rerun()


# ══════════════════════════════════════════════════════════════════════
# SHARED HELPERS
# ══════════════════════════════════════════════════════════════════════

def _progress_bar_html(pct: float, color: str = "#00D4FF") -> str:
    pct = min(max(pct, 0), 100)
    danger = pct > 90
    c = "#FF4B4B" if danger else ("#FFD700" if pct > 70 else color)
    return (
        f'<div class="custom-progress">'
        f'<div class="custom-progress-fill" style="width:{pct:.1f}%;background:{c};"></div>'
        f'</div><div style="font-size:0.75rem;color:#8891B4;margin-top:2px;">{pct:.1f}%</div>'
    )


def _run_simulation_step(scheduler_type: str = "MARL"):
    env = st.session_state.env
    twin = st.session_state.twin
    sync = st.session_state.sync
    mgr = st.session_state.marl_manager

    arriving = env.get_pending_tasks_at(env.sim_time)
    for task in arriving:
        if scheduler_type == "Round Robin":
            rr = RoundRobinScheduler(env)
            rr.schedule_task(task)
            log_entry = {
                "sim_time": env.sim_time,
                "task_id": task.task_id,
                "selected_host": task.assigned_host_id or "REJECTED",
                "reward": 0,
                "reason": "Round Robin assignment",
                "alternatives": [],
                "task_cpu": task.cpu_requirement,
                "task_mem": task.memory_requirement,
                "task_priority": task.priority,
                "agent_id": "RR",
            }
            st.session_state.decision_log.append(log_entry)
        elif scheduler_type == "First Fit":
            ff = FirstFitScheduler(env)
            ff.schedule_task(task)
            log_entry = {
                "sim_time": env.sim_time,
                "task_id": task.task_id,
                "selected_host": task.assigned_host_id or "REJECTED",
                "reward": 0,
                "reason": "First Fit assignment",
                "alternatives": [],
                "task_cpu": task.cpu_requirement,
                "task_mem": task.memory_requirement,
                "task_priority": task.priority,
                "agent_id": "FF",
            }
            st.session_state.decision_log.append(log_entry)
        else:  # MARL
            ok, info = mgr.schedule_task(task, greedy=st.session_state.agent_trained)
            if isinstance(info, dict):
                st.session_state.decision_log.append(info)

    completed = env.step()
    for t in completed:
        mgr.on_task_completed(t)
        st.session_state.task_log.append(t.to_dict())

    sync.on_step_complete(env.step_count)
    st.session_state.sim_step = env.step_count


# ══════════════════════════════════════════════════════════════════════
# DEMO MODE
# ══════════════════════════════════════════════════════════════════════

if st.session_state.get("_run_demo", False):
    st.session_state._run_demo = False

    with st.spinner("🚀 Running Full Demo — please wait (~30 s)..."):
        # 1. Reset environment
        st.session_state.env = CloudEnvironment(seed=42)
        env = st.session_state.env
        st.session_state.twin = DigitalTwinEngine(env)
        st.session_state.sync = StateSynchronizer(env, st.session_state.twin)
        st.session_state.marl_manager = MultiAgentManager(env, model_dir="data/saved_models")
        mgr = st.session_state.marl_manager

        # 2. Train agents (20 episodes)
        progress_steps = []
        def _train_cb(ep, total):
            progress_steps.append(ep / total)
        mgr.train(num_episodes=20, tasks_per_episode=60, seed=42, progress_callback=_train_cb)
        mgr.save_all()
        st.session_state.agent_trained = True
        st.session_state.training_progress = progress_steps

        # 3. Run benchmark
        benchmark = BenchmarkRunner(num_tasks=80, workload_intensity="medium", seed=42)
        results = benchmark.run_all()
        st.session_state.benchmark_results = results

        # 4. Run live sim with MARL
        env.reset()
        wg = WorkloadGenerator(seed=42, intensity="medium", num_tasks=60)
        tasks = wg.generate_batch()
        env.submit_tasks(tasks)
        st.session_state.decision_log = []
        st.session_state.task_log = []
        for _ in range(120):
            _run_simulation_step("MARL")
            if not env.pending_tasks and all(h.num_active_tasks == 0 for h in env.hosts):
                break

        st.session_state.demo_complete = True
    st.success("✅ Demo complete! Navigate pages to explore results.")
    st.rerun()


# ══════════════════════════════════════════════════════════════════════
# PAGE 1: EXECUTIVE DASHBOARD
# ══════════════════════════════════════════════════════════════════════

if page == "🏠 Executive Dashboard":
    st.markdown('<h1 style="color:#00D4FF; margin-bottom:4px;">☁️ Executive Dashboard</h1>', unsafe_allow_html=True)
    st.markdown('<p style="color:#8891B4;">Real-time cloud infrastructure overview powered by Digital Twin + MARL</p>', unsafe_allow_html=True)

    env = st.session_state.env
    mgr = st.session_state.marl_manager
    twin = st.session_state.twin

    total_completed = sum(len(h.completed_tasks) for h in env.hosts)
    total_active = sum(h.num_active_tasks for h in env.hosts)
    avg_cpu = env._avg_cpu()
    avg_mem = env._avg_memory()
    total_tasks = len(env.all_tasks)
    total_vms = sum(len(h.vms) for h in env.hosts)
    sla_viol = sum(1 for t in env.all_tasks.values() if t.is_sla_violated)

    # ── Top KPI row ──────────────────────────────────────────────────
    c1, c2, c3, c4, c5, c6, c7 = st.columns(7)
    c1.metric("🖥 Hosts", len(env.hosts))
    c2.metric("📦 Total VMs", total_vms)
    c3.metric("✅ Completed", total_completed)
    c4.metric("▶ Active", total_active)
    c5.metric("⏳ Pending", len(env.pending_tasks))
    c6.metric("❌ Rejected", len(env.rejected_tasks))
    c7.metric("⚠ SLA Violations", sla_viol)

    st.markdown('<div class="section-header">Resource Utilization</div>', unsafe_allow_html=True)
    col_a, col_b = st.columns(2)
    with col_a:
        st.plotly_chart(viz.cpu_gauge(avg_cpu), use_container_width=True)
    with col_b:
        st.plotly_chart(viz.memory_gauge(avg_mem), use_container_width=True)

    st.markdown('<div class="section-header">Infrastructure Telemetry</div>', unsafe_allow_html=True)
    col_l, col_r = st.columns([2, 1])
    with col_l:
        host_data = [h.to_dict() for h in env.hosts]
        st.plotly_chart(viz.host_utilization_chart(host_data), use_container_width=True)
    with col_r:
        # Agent learning status
        st.markdown('<div class="section-header">Agent Learning Status</div>', unsafe_allow_html=True)
        for agent in mgr.agents.values():
            info = agent.to_dict()
            trained_badge = '<span class="badge-green">Trained ✓</span>' if st.session_state.agent_trained else '<span class="badge-yellow">Untrained</span>'
            eps_pct = info["epsilon"] * 100
            st.markdown(f"""
            <div style="margin-bottom:12px; padding:10px; background:#1A1D2E; border-radius:8px; border:1px solid #2A3050;">
                <div style="font-weight:600; color:#00D4FF;">{info['agent_id']}</div>
                <div style="font-size:0.8rem; color:#8891B4;">Host: {info['host_id']}</div>
                <div style="font-size:0.8rem; color:#FAFAFA;">ε={info['epsilon']:.3f} | Steps={info['total_steps']} | Q-states={info['q_table_size']}</div>
                <div style="font-size:0.8rem; color:#00FF88;">Avg Reward: {info['avg_reward_last100']:.3f}</div>
                {trained_badge}
            </div>
            """, unsafe_allow_html=True)

    # Time series
    if env.global_history:
        st.markdown('<div class="section-header">Global Utilization Timeline</div>', unsafe_allow_html=True)
        st.plotly_chart(viz.utilization_timeseries(env.global_history), use_container_width=True)

    # Quick actions
    st.markdown('<div class="section-header">Quick Actions</div>', unsafe_allow_html=True)
    qa1, qa2, qa3, qa4 = st.columns(4)
    with qa1:
        if st.button("▶ Step Simulation", key="qs1"):
            _run_simulation_step(st.session_state.current_scheduler)
            st.rerun()
    with qa2:
        if st.button("⚡ 10 Steps", key="qs2"):
            for _ in range(10):
                _run_simulation_step(st.session_state.current_scheduler)
            st.rerun()
    with qa3:
        st.session_state.current_scheduler = st.selectbox(
            "Scheduler", ["MARL", "Round Robin", "First Fit"], key="sched_sel",
            label_visibility="collapsed"
        )
    with qa4:
        if st.button("📤 Generate 20 Tasks", key="qs4"):
            wg = st.session_state.workload_gen
            new_tasks = wg.generate_step(env.sim_time)[:20]
            for _ in range(max(0, 20 - len(new_tasks))):
                new_tasks.extend(wg.generate_step(env.sim_time))
            env.submit_tasks(new_tasks[:20])
            st.success(f"Added {len(new_tasks[:20])} tasks")
            st.rerun()


# ══════════════════════════════════════════════════════════════════════
# PAGE 2: DIGITAL TWIN
# ══════════════════════════════════════════════════════════════════════

elif page == "🔮 Digital Twin":
    st.markdown('<h1 style="color:#00D4FF;">🔮 Digital Twin Engine</h1>', unsafe_allow_html=True)
    st.markdown('<p style="color:#8891B4;">Virtual mirror of the cloud infrastructure — synchronized after every scheduling step.</p>', unsafe_allow_html=True)

    env = st.session_state.env
    twin = st.session_state.twin

    twin_data = twin.to_dict()

    # ── Sync info ────────────────────────────────────────────────────
    ci1, ci2, ci3 = st.columns(3)
    ci1.metric("🔄 Sync Count", twin_data["sync_count"])
    ci2.metric("⏱ Sim Time", f"{twin_data['sim_time']:.0f}")
    ci3.metric("🖥 Mirrored Hosts", len(twin_data["hosts"]))

    # ── Host cards ───────────────────────────────────────────────────
    st.markdown('<div class="section-header">Host State Mirror</div>', unsafe_allow_html=True)

    cols = st.columns(min(len(env.hosts), 3))
    for idx, host in enumerate(env.hosts):
        col = cols[idx % len(cols)]
        h = host.to_dict()
        overload_cls = "overloaded" if h["is_overloaded"] else ""
        with col:
            st.markdown(f"""
            <div class="host-card {overload_cls}">
                <div style="font-size:1rem; font-weight:700; color:#00D4FF;">{h['name']}</div>
                <div style="font-size:0.75rem; color:#8891B4; margin-bottom:8px;">ID: {h['host_id']} | Speed: {h['processing_speed']}x</div>
                <div style="font-size:0.8rem; color:#FAFAFA; margin-bottom:4px;">CPU</div>
                {_progress_bar_html(h['cpu_utilization_pct'], '#00D4FF')}
                <div style="font-size:0.8rem; color:#FAFAFA; margin:8px 0 4px 0;">Memory</div>
                {_progress_bar_html(h['memory_utilization_pct'], '#7B2FBE')}
                <div style="margin-top:10px; font-size:0.8rem; color:#8891B4;">
                    VMs: {h['num_vms']} | Active: {h['num_active_tasks']} | Queue: {h['queue_length']}
                </div>
                <div style="font-size:0.8rem; color:#8891B4;">
                    CPU Free: {h['cpu_available']:.0f} | Mem Free: {h['memory_available']:.0f} MB
                </div>
                {'<div style="color:#FF4B4B; font-weight:600; margin-top:6px;">⚠ OVERLOADED</div>' if h['is_overloaded'] else ''}
            </div>
            """, unsafe_allow_html=True)

            # VM details
            with st.expander(f"VMs on {h['name']}", expanded=False):
                for vm in h["vms"]:
                    idle_color = "#8891B4" if vm["is_idle"] else "#00FF88"
                    st.markdown(f"""
                    <div style="padding:6px; margin:4px 0; background:#0E1117; border-radius:6px; border:1px solid #2A3050; font-size:0.8rem;">
                        <span style="color:{idle_color}; font-weight:600;">{vm['vm_id']}</span>
                        {"⚡ " + (vm['current_task'] or '') if not vm['is_idle'] else "💤 Idle"}
                        <span style="color:#8891B4; float:right;">CPU: {vm['cpu_utilization']:.0f}% | Mem: {vm['memory_utilization']:.0f}%</span>
                    </div>
                    """, unsafe_allow_html=True)

    # ── Global timeline ──────────────────────────────────────────────
    st.markdown('<div class="section-header">Twin Global Timeline</div>', unsafe_allow_html=True)
    if twin_data["global_snapshots"]:
        df = pd.DataFrame(twin_data["global_snapshots"])
        col_t1, col_t2 = st.columns(2)
        with col_t1:
            st.plotly_chart(
                viz.utilization_timeseries(twin_data["global_snapshots"]),
                use_container_width=True
            )
        with col_t2:
            st.plotly_chart(viz.queue_chart([h.to_dict() for h in env.hosts]), use_container_width=True)

    # ── Prediction panel ─────────────────────────────────────────────
    st.markdown('<div class="section-header">What-If Allocation Predictor</div>', unsafe_allow_html=True)
    pc1, pc2, pc3 = st.columns(3)
    with pc1:
        pred_host = st.selectbox("Select Host", [h.host_id for h in env.hosts], key="pred_host")
    with pc2:
        pred_cpu = st.number_input("Task CPU Req (%)", 1.0, 200.0, 50.0, key="pred_cpu")
    with pc3:
        pred_mem = st.number_input("Task Mem Req (MB)", 64.0, 4096.0, 512.0, key="pred_mem")
    if st.button("🔮 Predict Allocation Effect", key="pred_btn"):
        from simulation.task import Task as _Task
        dummy = _Task("T-PRED", pred_cpu, pred_mem, 5.0, 0, 20, 2)
        pred = twin.predict_allocation(dummy, pred_host)
        prc1, prc2 = st.columns(2)
        with prc1:
            st.metric("Predicted CPU After", f"{pred['predicted_cpu_pct']:.1f}%",
                      delta=f"+{pred['predicted_cpu_pct']-pred['current_cpu_pct']:.1f}%")
        with prc2:
            st.metric("Predicted Mem After", f"{pred['predicted_mem_pct']:.1f}%",
                      delta=f"+{pred['predicted_mem_pct']-pred['current_mem_pct']:.1f}%")
        if pred.get("would_overload"):
            st.error("⚠️ This allocation would OVERLOAD the host!")
        elif pred.get("has_capacity"):
            st.success("✅ Host has sufficient capacity for this task.")
        else:
            st.warning("⚡ Host cannot accommodate this task.")


# ══════════════════════════════════════════════════════════════════════
# PAGE 3: MULTI-AGENT CONTROL
# ══════════════════════════════════════════════════════════════════════

elif page == "🤖 Multi-Agent Control":
    st.markdown('<h1 style="color:#00D4FF;">🤖 Multi-Agent Reinforcement Learning</h1>', unsafe_allow_html=True)
    st.markdown('<p style="color:#8891B4;">Independent Q-Learning agents — one per cloud host.</p>', unsafe_allow_html=True)

    mgr = st.session_state.marl_manager
    env = st.session_state.env

    # ── Global metrics ───────────────────────────────────────────────
    gm1, gm2, gm3, gm4 = st.columns(4)
    gm1.metric("🤖 Total Agents", len(mgr.agents))
    gm2.metric("📚 Avg Reward", f"{mgr.avg_global_reward():.3f}")
    gm3.metric("🎯 Decisions", len(mgr.allocation_log))
    trained_text = "✅ Yes" if st.session_state.agent_trained else "❌ No"
    gm4.metric("🏋 Trained", trained_text)

    # ── Training controls ────────────────────────────────────────────
    st.markdown('<div class="section-header">Agent Training</div>', unsafe_allow_html=True)
    tc1, tc2, tc3, tc4 = st.columns(4)
    with tc1:
        num_eps = st.number_input("Episodes", 5, 200, 30, key="num_eps")
    with tc2:
        tasks_per_ep = st.number_input("Tasks/Episode", 20, 200, 60, key="tasks_ep")
    with tc3:
        train_intensity = st.selectbox("Intensity", ["low","medium","high","spike"], index=1, key="train_int")
    with tc4:
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("🏋 Train Agents", key="train_btn"):
            progress_bar = st.progress(0)
            status_txt = st.empty()
            ep_rewards = []

            def _cb(ep, total):
                progress_bar.progress(ep / total)
                status_txt.text(f"Training episode {ep}/{total}…")

            mgr.train(
                num_episodes=num_eps,
                tasks_per_episode=tasks_per_ep,
                workload_intensity=train_intensity,
                seed=42,
                progress_callback=_cb,
            )
            mgr.save_all()
            st.session_state.agent_trained = True
            st.session_state.training_progress = list(range(1, num_eps + 1))
            status_txt.text("✅ Training complete! Policies saved.")
            st.rerun()

    tbtn1, tbtn2 = st.columns(2)
    with tbtn1:
        if st.button("💾 Save Policies", key="save_pol"):
            mgr.save_all()
            st.success("✅ Policies saved to data/saved_models/")
    with tbtn2:
        if st.button("📂 Load Policies", key="load_pol"):
            ok = mgr.load_all()
            if ok:
                st.session_state.agent_trained = True
                st.success("✅ Policies loaded successfully!")
            else:
                st.warning("No saved policies found. Please train first.")

    # ── Per-agent cards ──────────────────────────────────────────────
    st.markdown('<div class="section-header">Agent Details</div>', unsafe_allow_html=True)
    agent_cols = st.columns(min(len(mgr.agents), 3))

    for idx, (host_id, agent) in enumerate(mgr.agents.items()):
        info = agent.to_dict()
        col = agent_cols[idx % len(agent_cols)]
        with col:
            # Reward trend sparkline
            eps_color = "#FF4B4B" if agent.epsilon > 0.5 else ("#FFD700" if agent.epsilon > 0.2 else "#00FF88")
            st.markdown(f"""
            <div style="background:linear-gradient(135deg,#1A1D2E,#12152A); border:1px solid #2A3050;
                        border-radius:12px; padding:16px; margin-bottom:12px;">
                <div style="color:#00D4FF; font-size:1rem; font-weight:700;">{info['agent_id']}</div>
                <div style="color:#8891B4; font-size:0.75rem;">Host: {info['host_id']}</div>
                <hr style="border-color:#2A3050; margin:8px 0;">
                <div style="display:grid; grid-template-columns:1fr 1fr; gap:8px; font-size:0.8rem;">
                    <div><span style="color:#8891B4;">ε (Explore)</span><br><span style="color:{eps_color}; font-weight:600;">{info['epsilon']:.4f}</span></div>
                    <div><span style="color:#8891B4;">Q-States</span><br><span style="color:#FAFAFA; font-weight:600;">{info['q_table_size']}</span></div>
                    <div><span style="color:#8891B4;">Avg Reward</span><br><span style="color:#00FF88; font-weight:600;">{info['avg_reward_last100']:.3f}</span></div>
                    <div><span style="color:#8891B4;">Total Steps</span><br><span style="color:#FAFAFA; font-weight:600;">{info['total_steps']}</span></div>
                    <div><span style="color:#8891B4;">Accepts</span><br><span style="color:#00FF88; font-weight:600;">{info['accept_count']}</span></div>
                    <div><span style="color:#8891B4;">Rejects</span><br><span style="color:#FF4B4B; font-weight:600;">{info['reject_count']}</span></div>
                </div>
                <div style="margin-top:8px; font-size:0.75rem; color:#8891B4;">Episodes: {info['episode_count']}</div>
            </div>
            """, unsafe_allow_html=True)

            # Reward history chart
            if agent.reward_history:
                rh = agent.reward_history[-200:]
                s = pd.Series(rh).rolling(5, min_periods=1).mean()
                fig = go.Figure(go.Scatter(
                    y=s, mode="lines",
                    line=dict(color="#00D4FF", width=1.5),
                    fill="tozeroy", fillcolor="rgba(0,212,255,0.08)",
                ))
                fig.update_layout(
                    height=120, margin=dict(l=0, r=0, t=0, b=0),
                    paper_bgcolor="#0E1117", plot_bgcolor="#1A1D2E",
                    xaxis=dict(visible=False), yaxis=dict(visible=False),
                    showlegend=False,
                )
                st.plotly_chart(fig, use_container_width=True)

    # ── Episode reward convergence ───────────────────────────────────
    if any(agent.episode_rewards for agent in mgr.agents.values()):
        st.markdown('<div class="section-header">Reward Convergence</div>', unsafe_allow_html=True)
        eps_rewards = [a.episode_rewards for a in mgr.agents.values()]
        agent_ids = [a.agent_id for a in mgr.agents.values()]
        st.plotly_chart(
            viz.reward_convergence_chart(eps_rewards, agent_ids),
            use_container_width=True
        )

    # ── Recent allocation decisions ──────────────────────────────────
    if mgr.allocation_log:
        st.markdown('<div class="section-header">Recent Allocation Decisions</div>', unsafe_allow_html=True)
        log_df = pd.DataFrame(mgr.allocation_log[-30:]).iloc[::-1]
        st.dataframe(
            log_df[["sim_time","task_id","selected_host","reward","reason","task_cpu","task_mem","task_priority"]],
            use_container_width=True, height=280,
        )


# ══════════════════════════════════════════════════════════════════════
# PAGE 4: WORKLOAD MANAGEMENT
# ══════════════════════════════════════════════════════════════════════

elif page == "⚙️ Workload Management":
    st.markdown('<h1 style="color:#00D4FF;">⚙️ Workload Management</h1>', unsafe_allow_html=True)
    st.markdown('<p style="color:#8891B4;">Configure and control the cloud workload simulation.</p>', unsafe_allow_html=True)

    env = st.session_state.env
    wg = st.session_state.workload_gen

    # ── Status ───────────────────────────────────────────────────────
    ws1, ws2, ws3, ws4 = st.columns(4)
    ws1.metric("⏱ Sim Time", f"{env.sim_time:.0f}")
    ws2.metric("📋 Total Tasks", len(env.all_tasks))
    ws3.metric("⏳ Pending", len(env.pending_tasks))
    ws4.metric("✅ Completed", sum(len(h.completed_tasks) for h in env.hosts))

    # ── Workload configuration ───────────────────────────────────────
    st.markdown('<div class="section-header">Workload Configuration</div>', unsafe_allow_html=True)
    wc1, wc2, wc3 = st.columns(3)
    with wc1:
        intensity = st.selectbox(
            "Workload Intensity",
            WorkloadGenerator.available_intensities(),
            index=WorkloadGenerator.available_intensities().index(st.session_state.workload_intensity),
            key="wl_intensity",
        )
        st.session_state.workload_intensity = intensity
        wg.set_intensity(intensity)
    with wc2:
        num_tasks = st.number_input("Number of Tasks", 10, 500, 100, key="num_tasks_inp")
        wg.num_tasks = int(num_tasks)
    with wc3:
        seed_inp = st.number_input("Random Seed", 0, 9999, 42, key="seed_inp")
        wg.seed = int(seed_inp)

    # ── Action buttons ───────────────────────────────────────────────
    st.markdown('<div class="section-header">Simulation Controls</div>', unsafe_allow_html=True)
    btn_row = st.columns(5)

    with btn_row[0]:
        if st.button("📦 Generate Batch", key="gen_batch"):
            wg.reset(seed=int(seed_inp))
            tasks = wg.generate_batch()
            env.submit_tasks(tasks)
            st.success(f"✅ Generated {len(tasks)} tasks (intensity={intensity})")
            st.rerun()

    with btn_row[1]:
        scheduler_sel = st.session_state.get("current_scheduler", "MARL")
        if st.button(f"▶ Step ({scheduler_sel})", key="wl_step"):
            _run_simulation_step(scheduler_sel)
            st.rerun()

    with btn_row[2]:
        steps_n = st.number_input("Steps", 1, 200, 20, key="steps_n", label_visibility="collapsed")
        if st.button(f"⚡ Run {steps_n} Steps", key="wl_steps"):
            for _ in range(int(steps_n)):
                _run_simulation_step(st.session_state.current_scheduler)
            st.rerun()

    with btn_row[3]:
        if st.button("🌊 Spike Workload", key="wl_spike"):
            wg.set_intensity("spike")
            spike_tasks = []
            for _ in range(8):
                spike_tasks.extend(wg.generate_step(env.sim_time))
            env.submit_tasks(spike_tasks)
            wg.set_intensity(intensity)
            st.warning(f"⚡ Workload spike: {len(spike_tasks)} tasks injected!")
            st.rerun()

    with btn_row[4]:
        st.session_state.current_scheduler = st.selectbox(
            "Scheduler", ["MARL", "Round Robin", "First Fit"],
            key="wl_sched", label_visibility="collapsed"
        )

    # ── Auto-run simulation ──────────────────────────────────────────
    st.markdown('<div class="section-header">Auto-Run Simulation</div>', unsafe_allow_html=True)
    ar1, ar2 = st.columns(2)
    with ar1:
        total_auto_steps = st.number_input("Auto-run steps", 10, 500, 100, key="auto_steps")
    with ar2:
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("🚀 Auto-Run Full Simulation", key="auto_run"):
            if not env.pending_tasks:
                wg.reset()
                tasks = wg.generate_batch()
                env.submit_tasks(tasks)

            prog = st.progress(0)
            for i in range(int(total_auto_steps)):
                _run_simulation_step(st.session_state.current_scheduler)
                prog.progress((i + 1) / int(total_auto_steps))
                if not env.pending_tasks and all(h.num_active_tasks == 0 for h in env.hosts):
                    break
            st.success("✅ Simulation complete!")
            st.rerun()

    # ── Task distribution chart ──────────────────────────────────────
    if env.all_tasks:
        st.markdown('<div class="section-header">Task Status Distribution</div>', unsafe_allow_html=True)
        all_t = list(env.all_tasks.values())
        status_counts = {s.value: sum(1 for t in all_t if t.status == s) for s in TaskStatus}
        status_colors = {
            "pending": "#FFD700", "running": "#00D4FF",
            "completed": "#00FF88", "failed": "#FF4B4B", "rejected": "#FF6B35",
        }
        fig = go.Figure(go.Bar(
            x=list(status_counts.keys()),
            y=list(status_counts.values()),
            marker_color=[status_colors.get(k, "#888") for k in status_counts.keys()],
            text=list(status_counts.values()),
            textposition="auto",
        ))
        fig.update_layout(
            **{k: v for k, v in viz.LAYOUT_DEFAULTS.items()},
            title="Task Status Distribution",
            height=280,
        )
        st.plotly_chart(fig, use_container_width=True)

    # ── Priority distribution ────────────────────────────────────────
        st.markdown('<div class="section-header">Priority Distribution</div>', unsafe_allow_html=True)
        priority_map = {1: "Low", 2: "Medium", 3: "High", 4: "Critical"}
        p_counts = {priority_map[p]: sum(1 for t in all_t if t.priority == p) for p in [1,2,3,4]}
        fig2 = go.Figure(go.Pie(
            labels=list(p_counts.keys()),
            values=list(p_counts.values()),
            hole=0.4,
            marker_colors=["#4ECDC4", "#FFD700", "#FF6B6B", "#FF4B4B"],
        ))
        fig2.update_layout(height=250, **{k:v for k,v in viz.LAYOUT_DEFAULTS.items() if k!="margin"}, margin=dict(l=0,r=0,t=30,b=0))
        st.plotly_chart(fig2, use_container_width=True)

    # ── Export ───────────────────────────────────────────────────────
    st.markdown('<div class="section-header">Export Results</div>', unsafe_allow_html=True)
    if env.all_tasks:
        df_export = tasks_to_dataframe(list(env.all_tasks.values()))
        csv_data = df_export.to_csv(index=False)
        st.download_button(
            "📥 Download Task Results (CSV)",
            data=csv_data,
            file_name="simulation_results.csv",
            mime="text/csv",
        )


# ══════════════════════════════════════════════════════════════════════
# PAGE 5: ALGORITHM COMPARISON
# ══════════════════════════════════════════════════════════════════════

elif page == "📊 Algorithm Comparison":
    st.markdown('<h1 style="color:#00D4FF;">📊 Algorithm Comparison</h1>', unsafe_allow_html=True)
    st.markdown('<p style="color:#8891B4;">Fair benchmark of Round Robin, First Fit, and MARL on identical workloads.</p>', unsafe_allow_html=True)

    # ── Benchmark controls ───────────────────────────────────────────
    st.markdown('<div class="section-header">Benchmark Configuration</div>', unsafe_allow_html=True)
    bc1, bc2, bc3, bc4 = st.columns(4)
    with bc1:
        bm_tasks = st.number_input("Tasks", 20, 500, 100, key="bm_tasks")
    with bc2:
        bm_intensity = st.selectbox("Intensity", WorkloadGenerator.available_intensities(), index=1, key="bm_intensity")
    with bc3:
        bm_seed = st.number_input("Seed", 0, 9999, 42, key="bm_seed")
    with bc4:
        st.markdown("<br>", unsafe_allow_html=True)
        run_benchmark = st.button("🏁 Run Comparison", key="run_bm")

    if run_benchmark:
        with st.spinner("Running all three algorithms on identical workloads…"):
            br = BenchmarkRunner(
                num_tasks=int(bm_tasks),
                workload_intensity=bm_intensity,
                seed=int(bm_seed),
            )
            results = br.run_all()
            st.session_state.benchmark_results = results
        st.success("✅ Benchmark complete!")
        st.rerun()

    results = st.session_state.benchmark_results
    if not results:
        st.info("👆 Click **Run Comparison** to benchmark all three algorithms.")
    else:
        # ── Summary table ────────────────────────────────────────────
        st.markdown('<div class="section-header">Performance Summary</div>', unsafe_allow_html=True)
        summary_df = metrics_to_dataframe(results)
        display_cols = [
            "algorithm","avg_cpu_utilization","avg_memory_utilization",
            "task_success_rate","avg_response_time","avg_task_completion_time",
            "task_throughput","sla_violation_pct","load_balancing_score",
            "estimated_energy_wh",
        ]
        display_cols = [c for c in display_cols if c in summary_df.columns]
        styled = summary_df[display_cols].set_index("algorithm")
        st.dataframe(styled.style.format({c: "{:.3f}" for c in styled.columns if styled[c].dtype == float}),
                     use_container_width=True)

        # ── Charts ───────────────────────────────────────────────────
        st.markdown('<div class="section-header">Visual Comparison</div>', unsafe_allow_html=True)
        tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
            "CPU & Memory","Response Time","Throughput & Success",
            "SLA Violations","Energy","Radar Overview"
        ])

        with tab1:
            c1, c2 = st.columns(2)
            with c1:
                st.plotly_chart(viz.comparison_bar(results, "avg_cpu_utilization", "Avg CPU Utilization", "%"), use_container_width=True)
            with c2:
                st.plotly_chart(viz.comparison_bar(results, "avg_memory_utilization", "Avg Memory Utilization", "%"), use_container_width=True)

        with tab2:
            c1, c2 = st.columns(2)
            with c1:
                st.plotly_chart(viz.comparison_bar(results, "avg_response_time", "Avg Response Time", " steps", higher_is_better=False), use_container_width=True)
            with c2:
                st.plotly_chart(viz.comparison_bar(results, "avg_task_completion_time", "Avg Completion Time", " steps", higher_is_better=False), use_container_width=True)

        with tab3:
            c1, c2 = st.columns(2)
            with c1:
                st.plotly_chart(viz.comparison_bar(results, "task_throughput", "Task Throughput", " tasks/step"), use_container_width=True)
            with c2:
                st.plotly_chart(viz.comparison_bar(results, "task_success_rate", "Task Success Rate", "%"), use_container_width=True)

        with tab4:
            c1, c2 = st.columns(2)
            with c1:
                st.plotly_chart(viz.comparison_bar(results, "sla_violation_pct", "SLA Violation %", "%", higher_is_better=False), use_container_width=True)
            with c2:
                st.plotly_chart(viz.comparison_bar(results, "load_balancing_score", "Load Balancing Score", "", higher_is_better=True), use_container_width=True)

        with tab5:
            st.plotly_chart(viz.comparison_bar(results, "estimated_energy_wh", "Estimated Energy (Wh)", " Wh", higher_is_better=False), use_container_width=True)

        with tab6:
            st.plotly_chart(viz.comparison_radar(results), use_container_width=True)

        # ── Download comparison CSV ──────────────────────────────────
        csv_cmp = summary_df.to_csv(index=False)
        st.download_button(
            "📥 Download Comparison (CSV)",
            data=csv_cmp,
            file_name="algorithm_comparison.csv",
            mime="text/csv",
        )


# ══════════════════════════════════════════════════════════════════════
# PAGE 6: DECISION EXPLAINABILITY
# ══════════════════════════════════════════════════════════════════════

elif page == "🔍 Decision Explainability":
    st.markdown('<h1 style="color:#00D4FF;">🔍 Decision Explainability</h1>', unsafe_allow_html=True)
    st.markdown('<p style="color:#8891B4;">Transparent record of every allocation decision made by the MARL agents.</p>', unsafe_allow_html=True)

    mgr = st.session_state.marl_manager
    log = mgr.allocation_log

    if not log:
        st.info("No decisions logged yet. Run a simulation with the MARL scheduler to see decisions here.")
    else:
        # ── Summary ──────────────────────────────────────────────────
        ds1, ds2, ds3, ds4 = st.columns(4)
        ds1.metric("📋 Total Decisions", len(log))
        avg_rw = np.mean([e.get("reward", 0) for e in log]) if log else 0
        ds2.metric("📈 Avg Reward", f"{avg_rw:.3f}")
        alt_count = sum(1 for e in log if e.get("alternatives"))
        ds3.metric("🔀 Had Alternatives", alt_count)
        ds4.metric("🎯 Accepted", sum(1 for e in log if "REJECTED" not in str(e.get("selected_host",""))))

        # ── Reward timeline ──────────────────────────────────────────
        st.markdown('<div class="section-header">Decision Reward Timeline</div>', unsafe_allow_html=True)
        rewards_df = pd.DataFrame(log)
        if "sim_time" in rewards_df.columns and "reward" in rewards_df.columns:
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=rewards_df["sim_time"], y=rewards_df["reward"],
                mode="markers+lines",
                marker=dict(
                    color=rewards_df["reward"],
                    colorscale="RdYlGn",
                    size=6,
                    colorbar=dict(title="Reward", thickness=10),
                ),
                line=dict(color="#2A3050", width=1),
            ))
            fig.update_layout(
                **viz.LAYOUT_DEFAULTS, height=250,
                title="Reward per Decision",
                xaxis_title="Simulation Time",
                yaxis_title="Reward",
            )
            st.plotly_chart(fig, use_container_width=True)

        # ── Decision cards ───────────────────────────────────────────
        st.markdown('<div class="section-header">Individual Decisions</div>', unsafe_allow_html=True)

        # Filters
        fc1, fc2 = st.columns(2)
        with fc1:
            filter_host = st.multiselect(
                "Filter by Host",
                options=list({e.get("selected_host","") for e in log}),
                default=[],
            )
        with fc2:
            show_last_n = st.slider("Show last N decisions", 5, min(200, len(log)), min(50, len(log)))

        filtered = log
        if filter_host:
            filtered = [e for e in filtered if e.get("selected_host") in filter_host]
        filtered = filtered[-show_last_n:][::-1]

        for entry in filtered:
            reward = entry.get("reward", 0)
            rw_color = "#00FF88" if reward > 0 else "#FF4B4B"
            host = entry.get("selected_host", "N/A")
            task = entry.get("task_id", "N/A")
            reason = entry.get("reason", "N/A")
            alternatives = entry.get("alternatives", [])
            agent = entry.get("agent_id", "N/A")

            with st.expander(
                f"⏱ t={entry.get('sim_time',0):.0f} | Task: {task} → {host} | Reward: {reward:.3f}",
                expanded=False,
            ):
                ec1, ec2, ec3 = st.columns(3)
                with ec1:
                    st.markdown(f"""
                    **Task ID:** `{task}`
                    **Agent:** `{agent}`
                    **Host Selected:** `{host}`
                    """)
                with ec2:
                    st.markdown(f"""
                    **CPU Required:** {entry.get('task_cpu',0):.1f}%
                    **Mem Required:** {entry.get('task_mem',0):.0f} MB
                    **Priority:** {entry.get('task_priority','N/A')}
                    """)
                with ec3:
                    st.markdown(f"""
                    **Reward:** <span style="color:{rw_color}; font-weight:700;">{reward:.3f}</span>
                    **Reason:** {reason}
                    **Alternatives:** {', '.join(alternatives) if alternatives else 'None'}
                    """, unsafe_allow_html=True)

        # ── Full decision log download ────────────────────────────────
        log_df = pd.DataFrame(log)
        csv_log = log_df.to_csv(index=False)
        st.download_button(
            "📥 Download Full Decision Log (CSV)",
            data=csv_log,
            file_name="decision_log.csv",
            mime="text/csv",
        )

    # ── Per-agent decision logs ──────────────────────────────────────
    if any(agent.decision_log for agent in mgr.agents.values()):
        st.markdown('<div class="section-header">Per-Agent Decision Logs</div>', unsafe_allow_html=True)
        for host_id, agent in mgr.agents.items():
            if agent.decision_log:
                with st.expander(f"{agent.agent_id} — {len(agent.decision_log)} decisions"):
                    df = pd.DataFrame(agent.decision_log[-50:])
                    st.dataframe(df, use_container_width=True)
