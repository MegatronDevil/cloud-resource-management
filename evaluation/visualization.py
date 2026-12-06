"""
Visualization helpers using Plotly for the Streamlit dashboard.
"""

from __future__ import annotations
from typing import List, Dict, Any, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots


COLORS = {
    "primary": "#00D4FF",
    "secondary": "#7B2FBE",
    "success": "#00FF88",
    "warning": "#FFD700",
    "danger": "#FF4B4B",
    "bg": "#0E1117",
    "card": "#1A1D2E",
    "text": "#FAFAFA",
    "Round Robin": "#FF6B6B",
    "First Fit": "#4ECDC4",
    "MARL": "#00D4FF",
}

LAYOUT_DEFAULTS = dict(
    paper_bgcolor="#0E1117",
    plot_bgcolor="#1A1D2E",
    font=dict(color="#FAFAFA", family="Inter, Arial, sans-serif"),
    margin=dict(l=40, r=20, t=40, b=40),
)


# ---------------------------------------------------------------------- #
# CPU / Memory gauges
# ---------------------------------------------------------------------- #

def cpu_gauge(value: float, title: str = "CPU Utilization") -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=value,
        title={"text": title, "font": {"color": "#FAFAFA"}},
        number={"suffix": "%", "font": {"color": "#00D4FF", "size": 28}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "#FAFAFA"},
            "bar": {"color": "#00D4FF"},
            "bgcolor": "#1A1D2E",
            "steps": [
                {"range": [0, 50], "color": "#1A2E1A"},
                {"range": [50, 80], "color": "#2E2A1A"},
                {"range": [80, 100], "color": "#2E1A1A"},
            ],
            "threshold": {"line": {"color": "#FF4B4B", "width": 3}, "value": 90},
        },
    ))
    fig.update_layout(**LAYOUT_DEFAULTS, height=200)
    return fig


def memory_gauge(value: float, title: str = "Memory Utilization") -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        title={"text": title, "font": {"color": "#FAFAFA"}},
        number={"suffix": "%", "font": {"color": "#7B2FBE", "size": 28}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "#FAFAFA"},
            "bar": {"color": "#7B2FBE"},
            "bgcolor": "#1A1D2E",
            "steps": [
                {"range": [0, 50], "color": "#1A1A2E"},
                {"range": [50, 80], "color": "#25152E"},
                {"range": [80, 100], "color": "#2E1A2E"},
            ],
            "threshold": {"line": {"color": "#FF4B4B", "width": 3}, "value": 90},
        },
    ))
    fig.update_layout(**LAYOUT_DEFAULTS, height=200)
    return fig


# ---------------------------------------------------------------------- #
# Host utilisation bar chart
# ---------------------------------------------------------------------- #

def host_utilization_chart(hosts_data: List[dict]) -> go.Figure:
    names = [h["name"] for h in hosts_data]
    cpu_pcts = [h["cpu_utilization_pct"] for h in hosts_data]
    mem_pcts = [h["memory_utilization_pct"] for h in hosts_data]

    fig = go.Figure(data=[
        go.Bar(name="CPU %", x=names, y=cpu_pcts, marker_color="#00D4FF",
               text=[f"{v:.1f}%" for v in cpu_pcts], textposition="auto"),
        go.Bar(name="Memory %", x=names, y=mem_pcts, marker_color="#7B2FBE",
               text=[f"{v:.1f}%" for v in mem_pcts], textposition="auto"),
    ])
    fig.update_layout(
        **LAYOUT_DEFAULTS,
        barmode="group",
        title="Host Resource Utilization",
        yaxis={"range": [0, 110], "title": "Utilization (%)"},
        xaxis={"title": "Host"},
        legend={"bgcolor": "#1A1D2E"},
        height=350,
    )
    return fig


# ---------------------------------------------------------------------- #
# Time-series utilisation
# ---------------------------------------------------------------------- #

def utilization_timeseries(history: List[dict], host_name: str = "Global") -> go.Figure:
    if not history:
        return go.Figure().update_layout(**LAYOUT_DEFAULTS)
    df = pd.DataFrame(history)
    fig = go.Figure()
    if "avg_cpu" in df.columns:
        fig.add_trace(go.Scatter(
            x=df.get("sim_time", range(len(df))), y=df["avg_cpu"],
            name="CPU %", line=dict(color="#00D4FF", width=2), fill="tozeroy",
            fillcolor="rgba(0,212,255,0.1)",
        ))
    if "avg_mem" in df.columns:
        fig.add_trace(go.Scatter(
            x=df.get("sim_time", range(len(df))), y=df["avg_mem"],
            name="Memory %", line=dict(color="#7B2FBE", width=2), fill="tozeroy",
            fillcolor="rgba(123,47,190,0.1)",
        ))
    fig.update_layout(
        **LAYOUT_DEFAULTS,
        title=f"{host_name} — Resource Utilization Over Time",
        xaxis_title="Simulation Time",
        yaxis_title="Utilization (%)",
        yaxis_range=[0, 110],
        height=300,
    )
    return fig


# ---------------------------------------------------------------------- #
# Algorithm comparison bar charts
# ---------------------------------------------------------------------- #

def comparison_bar(
    results: Dict[str, dict],
    metric: str,
    title: str,
    unit: str = "",
    higher_is_better: bool = True,
) -> go.Figure:
    algorithms = list(results.keys())
    values = [results[a].get(metric, 0) for a in algorithms]
    colors = [COLORS.get(a, "#888888") for a in algorithms]

    fig = go.Figure(go.Bar(
        x=algorithms, y=values,
        marker_color=colors,
        text=[f"{v:.2f}{unit}" for v in values],
        textposition="auto",
    ))
    # Annotate best
    if values:
        best_idx = int(np.argmax(values) if higher_is_better else np.argmin(values))
        fig.add_annotation(
            x=algorithms[best_idx], y=values[best_idx],
            text="✓ Best", showarrow=False,
            yshift=20, font=dict(color="#00FF88", size=12),
        )
    fig.update_layout(
        **LAYOUT_DEFAULTS,
        title=title,
        yaxis_title=f"{title} ({unit})" if unit else title,
        height=300,
    )
    return fig


def comparison_radar(results: Dict[str, dict]) -> go.Figure:
    """Radar chart comparing algorithms across normalised metrics."""
    metrics = [
        "avg_cpu_utilization", "task_success_rate", "load_balancing_score",
        "task_throughput", "avg_response_time",
    ]
    labels = ["CPU Util", "Success Rate", "Load Balance", "Throughput", "Resp Time"]

    fig = go.Figure()
    for alg, m in results.items():
        vals = [
            m.get("avg_cpu_utilization", 0) / 100,
            m.get("task_success_rate", 0) / 100,
            m.get("load_balancing_score", 0),
            min(m.get("task_throughput", 0) * 10, 1),
            1 - min(m.get("avg_response_time", 0) / 20, 1),
        ]
        vals_closed = vals + [vals[0]]
        labels_closed = labels + [labels[0]]
        fig.add_trace(go.Scatterpolar(
            r=vals_closed, theta=labels_closed,
            fill="toself", name=alg,
            line_color=COLORS.get(alg, "#888"),
            fillcolor=COLORS.get(alg, "#888").replace("#", "rgba(") + ",0.15)",
        ))
    fig.update_layout(
        **LAYOUT_DEFAULTS,
        polar=dict(
            bgcolor="#1A1D2E",
            radialaxis=dict(visible=True, range=[0, 1], color="#FAFAFA"),
            angularaxis=dict(color="#FAFAFA"),
        ),
        title="Algorithm Comparison (Normalised)",
        height=400,
    )
    return fig


# ---------------------------------------------------------------------- #
# Reward convergence
# ---------------------------------------------------------------------- #

def reward_convergence_chart(episode_rewards: List[List[float]], agent_ids: List[str]) -> go.Figure:
    fig = go.Figure()
    palette = ["#00D4FF", "#7B2FBE", "#00FF88", "#FFD700", "#FF4B4B"]
    for i, (rewards, aid) in enumerate(zip(episode_rewards, agent_ids)):
        # Smooth with rolling window
        s = pd.Series(rewards)
        smoothed = s.rolling(window=5, min_periods=1).mean()
        fig.add_trace(go.Scatter(
            x=list(range(len(smoothed))), y=smoothed,
            name=aid, line=dict(color=palette[i % len(palette)], width=2),
        ))
    fig.update_layout(
        **LAYOUT_DEFAULTS,
        title="Agent Reward Convergence",
        xaxis_title="Episode",
        yaxis_title="Average Reward",
        height=350,
    )
    return fig


# ---------------------------------------------------------------------- #
# Task queue chart
# ---------------------------------------------------------------------- #

def queue_chart(hosts_data: List[dict]) -> go.Figure:
    names = [h["name"] for h in hosts_data]
    queues = [h.get("queue_length", 0) for h in hosts_data]
    active = [h.get("num_active_tasks", 0) for h in hosts_data]
    fig = go.Figure(data=[
        go.Bar(name="Queued", x=names, y=queues, marker_color="#FFD700"),
        go.Bar(name="Active", x=names, y=active, marker_color="#00FF88"),
    ])
    fig.update_layout(
        **LAYOUT_DEFAULTS, barmode="stack",
        title="Task Queue & Active Tasks per Host",
        height=280,
    )
    return fig


# ---------------------------------------------------------------------- #
# SLA violation pie chart
# ---------------------------------------------------------------------- #

def sla_pie(completed: int, violated: int, success: int) -> go.Figure:
    pending = max(0, completed - violated - success)
    labels = ["On Time", "SLA Violated", "Pending/Other"]
    values = [success, violated, pending]
    colors = ["#00FF88", "#FF4B4B", "#FFD700"]
    fig = go.Figure(go.Pie(
        labels=labels, values=values, hole=0.5,
        marker_colors=colors, textfont_size=12,
    ))
    fig.update_layout(**LAYOUT_DEFAULTS, title="Task Completion Status", height=280)
    return fig
