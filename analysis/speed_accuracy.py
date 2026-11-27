import numpy as np
import pandas as pd
from scipy import stats


def fit_speed_accuracy(peak_speed, trajectory_error):
    speed = np.asarray(peak_speed, dtype=float)
    error = np.asarray(trajectory_error, dtype=float)
    if speed.ndim != 1 or error.shape != speed.shape:
        raise ValueError("Speed and error must be matching one-dimensional arrays")
    valid = np.isfinite(speed) & np.isfinite(error) & (speed > 0)
    speed, error = speed[valid], error[valid]
    result = dict.fromkeys(["slope", "intercept", "r_squared", "slope_se", "p_value", "ci_low", "ci_high"], np.nan)
    result["n_grasps"] = len(speed)
    if len(speed) < 3 or len(np.unique(speed)) < 2:
        return result
    fit = stats.linregress(speed, error)
    margin = stats.t.ppf(0.975, len(speed) - 2) * fit.stderr
    result.update({
        "slope": float(fit.slope),
        "intercept": float(fit.intercept),
        "r_squared": float(fit.rvalue ** 2),
        "slope_se": float(fit.stderr),
        "p_value": float(fit.pvalue),
        "ci_low": float(fit.slope - margin),
        "ci_high": float(fit.slope + margin),
    })
    return result


def participant_day_speed_accuracy(grasps):
    rows = []
    for key, group in grasps.groupby(["participant", "task", "day"]):
        result = fit_speed_accuracy(group.peak_speed, group.trajectory_error)
        rows.append(dict(zip(["participant", "task", "day"], key)) | result)
    return pd.DataFrame(rows)
