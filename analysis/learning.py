import numpy as np
import pandas as pd
from scipy import integrate, stats


def minmax_normalize(values):
    values = np.asarray(values, dtype=float)
    normalized = np.full(values.shape, np.nan)
    valid = np.isfinite(values)
    if valid.any():
        minimum = values[valid].min()
        span = values[valid].max() - minimum
        normalized[valid] = (values[valid] - minimum) / span if span > 0 else 0.5
    return normalized


def fit_log_learning(days, performance):
    days = np.asarray(days, dtype=float)
    performance = np.asarray(performance, dtype=float)
    if days.ndim != 1 or performance.shape != days.shape:
        raise ValueError("Days and performance must be matching one-dimensional arrays")
    valid = np.isfinite(days) & (days > 0) & np.isfinite(performance)
    days, performance = days[valid], performance[valid]
    if len(days) < 2 or len(np.unique(days)) < 2:
        raise ValueError("At least two distinct observed days are required")
    fit = stats.linregress(np.log(days), performance)
    return {
        "intercept": float(fit.intercept),
        "learning_rate": float(fit.slope),
        "r_squared": float(fit.rvalue ** 2) if np.ptp(performance) > 0 else np.nan,
        "n_days": len(np.unique(days)),
    }


def participant_learning(block_values):
    daily = block_values.groupby(["participant", "task", "day"], as_index=False)["value"].mean()
    daily["normalized_value"] = daily.groupby(["participant", "task"])["value"].transform(minmax_normalize)
    models = []
    for (participant, task), group in daily.groupby(["participant", "task"]):
        if group.loc[group.normalized_value.notna(), "day"].nunique() < 2:
            continue
        model = fit_log_learning(group.day, group.normalized_value)
        models.append({"participant": participant, "task": task, **model})
    return daily, pd.DataFrame(models)


def paired_learning_comparison(first, second):
    if not first.index.is_unique or not second.index.is_unique:
        raise ValueError("Each series must contain one value per participant")
    paired = pd.concat([first.rename("first"), second.rename("second")], axis=1).dropna()
    difference = paired["first"].to_numpy() - paired["second"].to_numpy()
    difference = difference[np.isfinite(difference)]
    if len(difference) < 2:
        raise ValueError("At least two matched participants are required")
    mean_difference = float(difference.mean())
    standard_deviation = float(difference.std(ddof=1))
    if standard_deviation == 0:
        raise ValueError("Paired differences must have non-zero variance")
    standard_error = standard_deviation / np.sqrt(len(difference))
    statistic = mean_difference / standard_error
    margin = stats.t.ppf(0.975, len(difference) - 1) * standard_error
    return {
        "n_participants": len(difference),
        "mean_difference": mean_difference,
        "ci_low": mean_difference - margin,
        "ci_high": mean_difference + margin,
        "cohen_dz": mean_difference / standard_deviation,
        "t_statistic": statistic,
        "p_value": float(2 * stats.t.sf(abs(statistic), len(difference) - 1)),
        "bayes_factor_10": paired_t_bayes_factor(statistic, len(difference)),
    }


def paired_t_bayes_factor(t_statistic, n_participants, cauchy_scale=np.sqrt(2) / 2):
    if n_participants < 2 or not np.isfinite(t_statistic) or cauchy_scale <= 0:
        return np.nan
    degrees_freedom = n_participants - 1

    def integrand(scale):
        prior = np.exp(-1 / (2 * scale)) / np.sqrt(2 * np.pi) / scale ** 1.5
        variance = 1 + n_participants * scale * cauchy_scale ** 2
        return (
            prior * variance ** -0.5
            * (1 + t_statistic ** 2 / (degrees_freedom * variance))
            ** (-(degrees_freedom + 1) / 2)
        )

    numerator = integrate.quad(integrand, 0, np.inf, limit=200)[0]
    denominator = (1 + t_statistic ** 2 / degrees_freedom) ** (-(degrees_freedom + 1) / 2)
    return float(numerator / denominator)
