"""HyperSHAP-based surrogate model explanation utilities."""
from __future__ import annotations

import pandas as pd
from ConfigSpace import ConfigurationSpace
from hypershap.hypershap import HyperSHAP
from hypershap.surrogate_model import DataBasedSurrogateModel
from hypershap.task import ExplanationTask


def extract_run_data(smac) -> list[tuple]:
    data = []
    runhistory = smac.runhistory
    for run_key, run_value in runhistory.items():
        config = runhistory.get_config(run_key.config_id)
        data.append((config, float(run_value.cost)))
    return data


def compute_tunability(
    smac,
    config_space: ConfigurationSpace,
    seed: int = 0,
) -> tuple[pd.DataFrame, object | None]:
    """Compute HyperSHAP tunability scores for each hyperparameter.

    Returns a DataFrame with columns ['hyperparameter', 'importance'] sorted
    by descending importance and the raw InteractionValues object.
    A minimum of 5 evaluated configurations is required.
    """
    data = extract_run_data(smac)
    if len(data) < 5:
        return pd.DataFrame(columns=["hyperparameter", "importance"]), None

    surrogate = DataBasedSurrogateModel(config_space, data, seed=seed)
    task = ExplanationTask(config_space, surrogate)
    explainer = HyperSHAP(task, verbose=False)

    iv = explainer.tunability(seed=seed)
    named = explainer.get_interaction_values_with_names(iv)

    rows = [
        {
            "hyperparameter": k[0] if len(k) == 1 else "+".join(k),
            "importance": float(v),
        }
        for k, v in named.items()
        if len(k) == 1
    ]
    df = (
        pd.DataFrame(rows)
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    return df, iv
