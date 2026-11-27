import numpy as np

from .trajectories import lowpass_trajectory


def dimensionless_jerk(speed, sampling_rate=60):
    speed = np.asarray(speed, dtype=float)
    if speed.ndim != 1 or len(speed) < 7 or not np.isfinite(speed).all():
        return np.nan
    if not np.isfinite(sampling_rate) or sampling_rate <= 0:
        return np.nan
    duration = (len(speed) - 1) / sampling_rate
    peak_speed = np.max(np.abs(speed))
    second_derivative = np.diff(speed, n=2) * sampling_rate ** 2
    integrated_jerk = np.sum(second_derivative ** 2) / sampling_rate
    if peak_speed <= 1e-12 or not np.isfinite(integrated_jerk) or integrated_jerk <= 1e-12:
        return np.nan
    return float(-duration ** 3 * integrated_jerk / peak_speed ** 2)


def log_dimensionless_jerk(speed, sampling_rate=60):
    jerk = dimensionless_jerk(speed, sampling_rate)
    return float(-np.log(abs(jerk))) if np.isfinite(jerk) and jerk != 0 else np.nan


def trajectory_smoothness(position, sampling_rate=60, cutoff=8):
    position = np.asarray(position, dtype=float)
    if position.ndim != 2 or position.shape[1] != 3:
        raise ValueError("Position must have three coordinate columns")
    if not np.isfinite(sampling_rate) or sampling_rate <= 0:
        raise ValueError("Sampling rate must be positive")
    if len(position) < 7:
        return np.nan
    if cutoff is not None:
        position = lowpass_trajectory(position, sampling_rate, cutoff)
    velocity = np.gradient(position, 1 / sampling_rate, axis=0)
    speed = np.linalg.norm(velocity, axis=1)
    return log_dimensionless_jerk(speed, sampling_rate)
