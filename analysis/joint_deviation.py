import numpy as np


def reference_trajectory(repetitions, periodic_joints=()):
    repetitions = np.asarray(repetitions, dtype=float)
    if repetitions.ndim != 3 or not np.isfinite(repetitions).all() or repetitions.size == 0:
        raise ValueError("Repetitions must be a finite repetition-by-time-by-joint array")
    reference = repetitions.mean(axis=0)
    for joint in periodic_joints:
        radians = np.deg2rad(repetitions[:, :, joint])
        reference[:, joint] = np.rad2deg(np.arctan2(np.sin(radians).mean(axis=0), np.cos(radians).mean(axis=0)))
    return reference


def late_training_reference(block_repetitions, periodic_joints=()):
    available = {key: value for key, value in block_repetitions.items() if len(value) > 0}
    selected = [key for key in [(5, 4), (5, 5)] if key in available]
    if not selected:
        selected = sorted(available)[-2:]
    if not selected:
        raise ValueError("At least one block with valid repetitions is required")
    repetitions = np.concatenate([available[key] for key in selected], axis=0)
    return reference_trajectory(repetitions, periodic_joints)


def joint_deviation(repetitions, reference, periodic_joints=()):
    repetitions = np.asarray(repetitions, dtype=float)
    reference = np.asarray(reference, dtype=float)
    if repetitions.ndim != 3 or reference.shape != repetitions.shape[1:]:
        raise ValueError("Reference must match the time and joint dimensions")
    if repetitions.size == 0 or not np.isfinite(repetitions).all() or not np.isfinite(reference).all():
        raise ValueError("Angles must be finite and non-empty")
    difference = repetitions - reference
    for joint in periodic_joints:
        radians = np.deg2rad(difference[:, :, joint])
        difference[:, :, joint] = np.rad2deg(np.arctan2(np.sin(radians), np.cos(radians)))
    absolute_difference = np.abs(difference)
    return {
        "mean_deviation_deg": float(absolute_difference.mean()),
        "time_profile_deg": absolute_difference.mean(axis=(0, 2)),
        "joint_deviation_deg": absolute_difference.mean(axis=(0, 1)),
    }
