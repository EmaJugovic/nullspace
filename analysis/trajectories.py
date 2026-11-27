import numpy as np
from scipy.signal import butter, filtfilt


def resample_trajectory(trajectory, n_samples=200):
    trajectory = np.asarray(trajectory, dtype=float)
    if trajectory.ndim != 2 or len(trajectory) < 2 or n_samples < 2:
        raise ValueError("A trajectory must contain at least two samples and one column")
    if trajectory.shape[1] < 1 or not np.isfinite(trajectory).all():
        raise ValueError("Trajectory values must be finite")
    source_time = np.linspace(0, 1, len(trajectory))
    target_time = np.linspace(0, 1, n_samples)
    return np.column_stack([np.interp(target_time, source_time, column) for column in trajectory.T])


def lowpass_trajectory(trajectory, sampling_rate=60, cutoff=8):
    trajectory = np.asarray(trajectory, dtype=float)
    if trajectory.ndim != 2 or not np.isfinite(trajectory).all():
        raise ValueError("Trajectory must be a finite sample-by-coordinate array")
    if not 0 < cutoff < sampling_rate / 2:
        raise ValueError("Cutoff must lie between zero and the Nyquist frequency")
    numerator, denominator = butter(2, cutoff, fs=sampling_rate)
    if len(trajectory) <= 3 * (max(len(numerator), len(denominator)) - 1):
        raise ValueError("Trajectory is too short for filtering")
    return filtfilt(numerator, denominator, trajectory, axis=0, method="gust")
