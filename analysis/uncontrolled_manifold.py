import numpy as np
from scipy import linalg

from .trajectories import resample_trajectory


def local_jacobians(joint_angles, task_position, ridge_scale=1e-3):
    joint_angles = np.asarray(joint_angles, dtype=float)
    task_position = np.asarray(task_position, dtype=float)
    if (
        joint_angles.ndim != 2
        or joint_angles.shape[1] < 1
        or task_position.shape != (len(joint_angles), 3)
        or len(joint_angles) < 3
    ):
        raise ValueError("Joint angles and 3D task coordinates must have matching sample counts")
    if not np.isfinite(joint_angles).all() or not np.isfinite(task_position).all():
        raise ValueError("Angles and task coordinates must be finite")
    joint_increments = np.diff(joint_angles, axis=0)
    task_increments = np.diff(task_position, axis=0)
    n_intervals, n_joints = joint_increments.shape
    n_windows = 1 if len(joint_angles) < 32 else max(1, round(n_intervals / 18))
    if len(joint_angles) >= 32:
        average_length = n_intervals / n_windows
        if average_length < 14:
            n_windows = max(1, n_intervals // 14)
        elif average_length > 22:
            n_windows = max(1, n_intervals // 22)
    jacobians = np.empty((n_intervals, 3, n_joints))
    start = 0
    for window in range(n_windows):
        length = (n_intervals - start) // (n_windows - window)
        stop = start + length
        angles = joint_increments[start:stop]
        positions = task_increments[start:stop]
        if length < n_joints:
            covariance = angles.T @ angles + ridge_scale ** 2 * np.eye(n_joints)
            coefficients = linalg.solve(covariance, angles.T @ positions, assume_a="pos")
        else:
            coefficients = linalg.lstsq(angles, positions, lapack_driver="gelsy")[0]
        jacobians[start:stop] = coefficients.T
        start = stop
    return jacobians


def resample_jacobians(interval_jacobians, n_samples=200):
    jacobians = np.asarray(interval_jacobians, dtype=float)
    if jacobians.ndim != 3 or len(jacobians) < 1 or not np.isfinite(jacobians).all():
        raise ValueError("Interval Jacobians must be a finite interval-by-task-by-joint array")
    if n_samples < 2:
        raise ValueError("At least two normalized samples are required")
    interval_midpoints = (np.arange(len(jacobians)) + 0.5) / len(jacobians)
    target_time = np.linspace(0, 1, n_samples)
    columns = jacobians.reshape(len(jacobians), -1).T
    interpolated = np.column_stack([np.interp(target_time, interval_midpoints, column) for column in columns])
    return interpolated.reshape(n_samples, *jacobians.shape[1:])


def task_projector(jacobian):
    jacobian = np.asarray(jacobian, dtype=float)
    if jacobian.ndim != 2 or jacobian.shape[0] != 3 or jacobian.shape[1] < 1 or not np.isfinite(jacobian).all():
        raise ValueError("Jacobian must be a finite three-by-joint matrix")
    _, singular_values, components = linalg.svd(jacobian, full_matrices=True)
    tolerance = max(jacobian.shape) * np.finfo(float).eps * singular_values[0]
    rank = int(np.sum(singular_values > tolerance))
    basis = components[:rank].T
    projector = basis @ basis.T
    return (projector + projector.T) / 2, rank


def consensus_projectors(jacobians):
    projectors, ranks = zip(*(task_projector(jacobian) for jacobian in jacobians))
    rank = int(np.rint(np.median(ranks)))
    mean_projector = np.mean(projectors, axis=0)
    _, eigenvectors = linalg.eigh((mean_projector + mean_projector.T) / 2)
    basis = eigenvectors[:, -rank:] if rank > 0 else eigenvectors[:, :0]
    task_space = basis @ basis.T
    task_space = (task_space + task_space.T) / 2
    null_space = np.eye(task_space.shape[0]) - task_space
    return null_space, task_space, rank


def variance_components(joint_repetitions, jacobian_repetitions):
    angles = np.asarray(joint_repetitions, dtype=float)
    jacobians = np.asarray(jacobian_repetitions, dtype=float)
    if angles.ndim != 3 or angles.shape[0] < 2 or angles.shape[1] < 1 or angles.shape[2] < 1:
        raise ValueError("At least two aligned joint-angle repetitions are required")
    n_repetitions, n_samples, n_joints = angles.shape
    if jacobians.shape != (n_repetitions, n_samples, 3, n_joints):
        raise ValueError("Jacobian dimensions must match repetition, time, task, and joint counts")
    if not np.isfinite(angles).all() or not np.isfinite(jacobians).all():
        raise ValueError("Joint angles and Jacobians must be finite")
    deviations = angles - angles.mean(axis=0)
    null_variance = np.full(n_samples, np.nan)
    task_variance = np.full(n_samples, np.nan)
    total_variance = np.mean(np.sum(deviations ** 2, axis=0), axis=1) / (n_repetitions - 1)
    ranks = np.empty(n_samples, dtype=int)
    for sample in range(n_samples):
        null_space, task_space, rank = consensus_projectors(jacobians[:, sample])
        difference = deviations[:, sample]
        if n_joints > rank:
            null_variance[sample] = np.sum((difference @ null_space) ** 2) / ((n_repetitions - 1) * (n_joints - rank))
        if rank > 0:
            task_variance[sample] = np.sum((difference @ task_space) ** 2) / ((n_repetitions - 1) * rank)
        ranks[sample] = rank
    synergy = null_variance - task_variance
    normalized_synergy = np.divide(synergy, total_variance, out=np.full(n_samples, np.nan), where=total_variance > 0)
    return {
        "null_variance": null_variance,
        "task_variance": task_variance,
        "total_variance": total_variance,
        "synergy": synergy,
        "normalized_synergy": normalized_synergy,
        "task_rank": ranks,
        "n_repetitions": n_repetitions,
    }


def valid_repetitions(joint_repetitions, z_threshold=3.5):
    angles = np.asarray(joint_repetitions, dtype=float)
    if angles.ndim != 3 or not np.isfinite(angles).all() or angles.size == 0:
        raise ValueError("Repetitions must contain finite aligned joint angles")
    if len(angles) < 3:
        return np.ones(len(angles), dtype=bool)
    median_trajectory = np.median(angles, axis=0)
    deviation = np.sqrt(np.mean((angles - median_trajectory) ** 2, axis=1))
    median_deviation = np.median(deviation, axis=0)
    absolute_deviation = np.median(np.abs(deviation - median_deviation), axis=0)
    scale = 1.4826 * np.maximum(absolute_deviation, 1e-12)
    robust_z = (deviation - median_deviation) / scale
    return np.max(np.abs(robust_z), axis=1) <= z_threshold


def analyze_ucm(joint_repetitions, task_repetitions, n_samples=200, z_threshold=3.5):
    if len(joint_repetitions) != len(task_repetitions) or len(joint_repetitions) < 2:
        raise ValueError("At least two matched joint and task repetitions are required")
    angles, jacobians = [], []
    for joint_angles, task_position in zip(joint_repetitions, task_repetitions):
        jacobian = local_jacobians(joint_angles, task_position)
        angles.append(resample_trajectory(joint_angles, n_samples))
        jacobians.append(resample_jacobians(jacobian, n_samples))
    angles, jacobians = np.stack(angles), np.stack(jacobians)
    keep = valid_repetitions(angles, z_threshold)
    if keep.sum() < 2:
        raise ValueError("Fewer than two repetitions remain after outlier filtering")
    return variance_components(angles[keep], jacobians[keep])
