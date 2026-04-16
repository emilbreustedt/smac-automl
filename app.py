"""Streamlit application for SMAC-based AutoML with HyperSHAP explanations."""
from __future__ import annotations

import json
import threading
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.preprocessing import LabelEncoder

from explainer import compute_tunability
from optimizer import METRICS, OptimizationState, build_config_space, run_optimization

st.set_page_config(
    page_title="AutoML — Random Forest Optimizer",
    layout="wide",
    initial_sidebar_state="expanded",
)

_STATE_DEFAULTS: dict = {
    "opt_state": None,
    "thread": None,
    "X": None,
    "y": None,
    "df_preview": None,
    "hypershap_df": None,
    "hypershap_n": 0,
    "run_metric_label": None,
    "run_n_trials": None,
}

for key, default in _STATE_DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = default

HYPERSHAP_MIN_TRIALS = 8
HYPERSHAP_INTERVAL = 10


def _reset() -> None:
    for key, default in _STATE_DEFAULTS.items():
        st.session_state[key] = default


# Sidebar
with st.sidebar:
    st.header("Configuration")

    uploaded = st.file_uploader("Upload CSV dataset", type=["csv"])
    metric_label = st.selectbox("Optimization metric", list(METRICS.keys()))
    metric = METRICS[metric_label]
    n_trials = st.slider("Number of trials", min_value=10, max_value=200, value=50, step=5)

    if st.button("Reset", width='stretch'):
        _reset()
        st.rerun()

    st.caption("The last column of the CSV is used as the target variable.")

# Data ingestion
if uploaded is not None:
    try:
        df = pd.read_csv(uploaded)
        X_raw = df.iloc[:, :-1]
        y_raw = df.iloc[:, -1]

        X = X_raw.copy()
        for col in X.select_dtypes(include="object").columns:
            X[col] = LabelEncoder().fit_transform(X[col].astype(str))
        X = X.fillna(X.median(numeric_only=True)).values.astype(float)

        y = LabelEncoder().fit_transform(y_raw.astype(str))

        st.session_state.X = X
        st.session_state.y = y
        st.session_state.df_preview = df
    except Exception as exc:
        st.error(f"Failed to load dataset: {exc}")
        st.stop()

# Main page
st.title("AutoML — Random Forest Optimizer")
st.markdown(
    "Upload a tabular dataset and SMAC will optimize the hyperparameters of a "
    "Random Forest classifier. HyperSHAP explains which hyperparameters drive "
    "performance based on the surrogate model."
)

if st.session_state.df_preview is None:
    st.info("Upload a CSV dataset from the sidebar to get started.")
    st.stop()

df_p: pd.DataFrame = st.session_state.df_preview

with st.expander("Dataset preview"):
    st.dataframe(df_p.head(50), width='stretch')
    n_classes = df_p.iloc[:, -1].nunique()
    st.caption(
        f"{df_p.shape[0]} rows · {df_p.shape[1] - 1} features · "
        f"target: **{df_p.columns[-1]}** · {n_classes} classes"
    )

st.divider()

# Optimization controls
state: OptimizationState | None = st.session_state.opt_state
is_running = state is not None and not state.finished

col_run, col_stop = st.columns(2)
with col_run:
    start_btn = st.button(
        "Run Optimization",
        disabled=is_running,
        type="primary",
        width='stretch',
    )
with col_stop:
    stop_btn = st.button(
        "Stop",
        disabled=not is_running,
        width='stretch',
    )

if start_btn:
    new_state = OptimizationState()
    st.session_state.opt_state = new_state
    st.session_state.hypershap_df = None
    st.session_state.hypershap_n = 0
    st.session_state.run_metric_label = metric_label
    st.session_state.run_n_trials = n_trials
    thread = threading.Thread(
        target=run_optimization,
        args=(st.session_state.X, st.session_state.y, metric, n_trials, new_state),
        daemon=True,
    )
    thread.start()
    st.session_state.thread = thread
    st.rerun()

if stop_btn and state is not None:
    state.stop_requested = True

state = st.session_state.opt_state
if state is None:
    st.stop()

# Progress display
snapshot = state.snapshot()
is_finished = state.finished
n_done = len(snapshot)
run_n_trials: int = st.session_state.run_n_trials or n_trials
run_metric_label: str = st.session_state.run_metric_label or metric_label

progress_fraction = min(n_done / max(run_n_trials, 1), 1.0)
st.progress(progress_fraction)

col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Trials completed", f"{n_done} / {run_n_trials}")
with col2:
    best_perf = snapshot[-1].best_so_far if snapshot else 0.0
    st.metric(f"Best {run_metric_label}", f"{best_perf:.4f}")
with col3:
    if state.error:
        st.metric("Status", "Error")
    elif is_finished:
        st.metric("Status", "Stopped" if state.stop_requested else "Complete")
    else:
        st.metric("Status", "Running")

if state.error:
    st.error(f"Optimization error: {state.error}")
    st.stop()

# Performance chart
if snapshot:
    trials = [r.trial for r in snapshot]
    fig, ax = plt.subplots(figsize=(10, 3))
    fig.patch.set_alpha(0)
    ax.patch.set_alpha(0)
    ax.plot(trials, [r.performance for r in snapshot], color="#aaaaaa", linewidth=1, label="Current trial")
    ax.plot(trials, [r.best_so_far for r in snapshot], color="#1f77b4", linewidth=2, label="Best so far")
    ax.set_xlim(1, max(max(trials), 2))
    ax.set_ylim(0, 1)
    ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    ax.set_xlabel("Trial", color="white")
    ax.set_ylabel("Performance", color="white")
    ax.legend(facecolor="none", edgecolor="none", labelcolor="white")
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("white")
    ax.tick_params(colors="white")
    fig.tight_layout()
    st.pyplot(fig, width="stretch")
    plt.close(fig)

# Trial history
if snapshot:
    with st.expander(f"Trial history ({n_done} trials)"):
        hist_df = pd.DataFrame(
            [
                {
                    "Trial": r.trial,
                    "Performance": r.performance,
                    "Best so far": r.best_so_far,
                    **r.config,
                }
                for r in snapshot
            ]
        )
        st.dataframe(hist_df, width='stretch', hide_index=True)
        st.download_button(
            "Download trial history (CSV)",
            data=hist_df.to_csv(index=False).encode(),
            file_name="trial_history.csv",
            mime="text/csv",
        )

# HyperSHAP analysis
smac_available = state.smac is not None
cached_n: int = st.session_state.hypershap_n

should_update = (
    smac_available
    and n_done >= HYPERSHAP_MIN_TRIALS
    and (
        n_done - cached_n >= HYPERSHAP_INTERVAL
        or (is_finished and cached_n < n_done)
    )
)

if should_update:
    cs = build_config_space()
    try:
        imp_df, _ = compute_tunability(state.smac, cs)
        st.session_state.hypershap_df = imp_df
        st.session_state.hypershap_n = n_done
    except Exception as exc:
        st.warning(f"HyperSHAP computation failed: {exc}")

imp_df: pd.DataFrame | None = st.session_state.hypershap_df

if imp_df is not None and not imp_df.empty:
    st.divider()
    st.subheader("Hyperparameter Importance (HyperSHAP)")
    st.caption(
        f"Tunability scores computed after {st.session_state.hypershap_n} trials. "
        "Each value is the Shapley contribution of tuning that hyperparameter to "
        "overall performance improvement over a random baseline configuration."
    )

    fig, ax = plt.subplots(figsize=(8, max(2.5, len(imp_df) * 0.7)))
    fig.patch.set_alpha(0)
    ax.patch.set_alpha(0)
    bars = ax.barh(
        imp_df["hyperparameter"][::-1],
        imp_df["importance"][::-1],
        color="#1f77b4",
        height=0.6,
    )
    xlim_max = imp_df["importance"].max() * 1.25
    min_x = xlim_max * 0.02
    for bar in bars:
        w = bar.get_width()
        y = bar.get_y() + bar.get_height() / 2
        ax.text(max(w, min_x) + xlim_max * 0.005, y, f"{w:.4f}",
                va="center", ha="left", fontsize=9, color="white")
    ax.set_xlabel("Tunability (Shapley value)", color="white")
    ax.set_xlim(0, xlim_max)
    ax.spines[["top", "right", "left", "bottom"]].set_color("white")
    ax.tick_params(axis="both", colors="white", labelsize=10)
    ax.xaxis.label.set_color("white")
    fig.tight_layout()
    st.pyplot(fig, width='stretch')
    plt.close(fig)

# Best configuration
if is_finished and state.best_config:
    st.divider()
    st.subheader("Best Configuration Found")
    best_df = (
        pd.DataFrame.from_dict(state.best_config, orient="index", columns=["Value"])
        .rename_axis("Hyperparameter")
        .reset_index()
        .astype({"Value": str})
    )
    st.dataframe(best_df, width='stretch', hide_index=True)

    col_dl1, col_dl2 = st.columns(2)
    with col_dl1:
        st.download_button(
            "Download best config (JSON)",
            data=json.dumps(state.best_config, indent=2),
            file_name="best_config.json",
            mime="application/json",
        )
    with col_dl2:
        st.download_button(
            "Download best config (CSV)",
            data=best_df.to_csv(index=False).encode(),
            file_name="best_config.csv",
            mime="text/csv",
        )

# Auto-refresh while running
if not is_finished:
    time.sleep(0.8)
    st.rerun()
