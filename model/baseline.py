import numpy as np
import pandas as pd

from .metrics import model_report


"""
Treating same hour last week as a baseline

Seasonal-naive baselines, aligned window-for-window with preprocess.window.make_windows,
so they are scored on exactly the same targets as the model:
  - lag 24  : same hour yesterday
  - lag 168 : same hour last week
  - avg     : mean of the two
Only values from the history window (or earlier) are used, so these are honest
24-hour-ahead forecasts.
"""


def seasonal_naive(y, input_width, horizon, season):
    """
    y: 1-D array of the target in its original (unscaled) units.
    Returns (N, horizon) predictions for the same N windows make_windows builds.
    Requires season >= horizon (every forecast hour then looks back into known data)
    and season <= input_width (so the first window has enough history).
    """
    if not (horizon <= season <= input_width):
        raise ValueError(f"need horizon <= season <= input_width, got season={season}")
    y = np.asarray(y, dtype="float64")
    n = len(y) - input_width - horizon + 1
    target_idx = input_width + np.arange(n)[:, None] + np.arange(horizon)[None, :]
    return y[target_idx - season]


def baseline_report(y, input_width, horizon):
    """Score the seasonal-naive baselines on the windows built from y (original units)."""
    y = np.asarray(y, dtype="float64")
    n = len(y) - input_width - horizon + 1
    target_idx = input_width + np.arange(n)[:, None] + np.arange(horizon)[None, :]
    y_true = y[target_idx]

    lag24 = seasonal_naive(y, input_width, horizon, 24)
    lag168 = seasonal_naive(y, input_width, horizon, 168)
    preds = {
        "naive_lag24": lag24,
        "naive_lag168": lag168,
        "naive_avg_24_168": (lag24 + lag168) / 2,
    }
    return {name: model_report(y_true, p) for name, p in preds.items()}


def print_baselines(y, input_width, horizon):
    rows = baseline_report(y, input_width, horizon)
    print(pd.DataFrame(rows).T.round(4).to_string())
