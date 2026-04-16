"""SMAC-based hyperparameter optimization for Random Forest classifiers."""
from __future__ import annotations

import tempfile
import threading
from dataclasses import dataclass
from typing import Any

import logging

import numpy as np
from ConfigSpace import Categorical, ConfigurationSpace, Integer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from smac import HyperparameterOptimizationFacade, Scenario
from smac.callback.callback import Callback


logging.getLogger("smac").setLevel(logging.WARNING)

METRICS: dict[str, str] = {
    "Accuracy": "accuracy",
    "Balanced Accuracy": "balanced_accuracy",
    "F1 (weighted)": "f1_weighted",
    "F1 (macro)": "f1_macro",
}


@dataclass
class TrialRecord:
    trial: int
    cost: float
    performance: float
    best_so_far: float
    config: dict


class OptimizationState:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.history: list[TrialRecord] = []
        self.best_cost: float = float("inf")
        self.best_config: dict | None = None
        self.finished: bool = False
        self.error: str | None = None
        self.smac: Any = None
        self.stop_requested: bool = False

    def snapshot(self) -> list[TrialRecord]:
        with self._lock:
            return list(self.history)


def build_config_space() -> ConfigurationSpace:
    cs = ConfigurationSpace(seed=42)
    cs.add([
        Integer("n_estimators", (10, 300), default=100),
        Integer("max_depth", (2, 30), default=10),
        Integer("min_samples_split", (2, 20), default=2),
        Integer("min_samples_leaf", (1, 10), default=1),
        Categorical("max_features", ["sqrt", "log2"]),
        Categorical("criterion", ["gini", "entropy"]),
    ])
    return cs


def run_optimization(
    X: np.ndarray,
    y: np.ndarray,
    metric: str,
    n_trials: int,
    state: OptimizationState,
) -> None:
    cs = build_config_space()

    def target_fn(config, seed: int = 0) -> float:
        clf = RandomForestClassifier(
            n_estimators=int(config["n_estimators"]),
            max_depth=int(config["max_depth"]),
            min_samples_split=int(config["min_samples_split"]),
            min_samples_leaf=int(config["min_samples_leaf"]),
            max_features=config["max_features"],
            criterion=config["criterion"],
            random_state=seed,
            n_jobs=-1,
        )
        scores = cross_val_score(clf, X, y, cv=5, scoring=metric)
        return float(1.0 - scores.mean())

    class ProgressCallback(Callback):
        def on_tell_end(self, smac, info, value) -> bool | None:
            cost = float(value.cost)
            with state._lock:
                if state.finished:
                    return True
                trial_num = len(state.history) + 1
                if cost < state.best_cost:
                    state.best_cost = cost
                    state.best_config = dict(info.config)
                state.history.append(TrialRecord(
                    trial=trial_num,
                    cost=cost,
                    performance=round(1.0 - cost, 4),
                    best_so_far=round(1.0 - state.best_cost, 4),
                    config=dict(info.config),
                ))
                if state.stop_requested:
                    state.finished = True
                    return True
            return None

    output_dir = tempfile.mkdtemp(prefix="smac_run_")
    scenario = Scenario(
        cs,
        n_trials=n_trials,
        deterministic=True,
        seed=42,
        output_directory=output_dir,
    )

    try:
        smac = HyperparameterOptimizationFacade(
            scenario,
            target_fn,
            callbacks=[ProgressCallback()],
            overwrite=True,
        )
        with state._lock:
            state.smac = smac
        smac.optimize()
    except Exception as exc:
        with state._lock:
            state.error = str(exc)
    finally:
        with state._lock:
            state.finished = True
