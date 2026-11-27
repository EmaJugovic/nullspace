import numpy as np


def straight_path_coordinates(planar_position):
    direction = planar_position[-1] - planar_position[0]
    length = np.linalg.norm(direction)
    if length < 1e-12:
        return np.zeros((len(planar_position), 2))
    tangent = direction / length
    normal = np.array([-tangent[1], tangent[0]])
    displacement = planar_position - planar_position[0]
    progress = np.clip(displacement @ tangent, 0, length)
    lateral_error = displacement @ normal
    return np.column_stack([progress, lateral_error])


def waypoint_path_coordinates(planar_position, waypoint_index, n_bins=300):
    start, waypoint, end = planar_position[[0, waypoint_index, -1]]
    first_length = np.linalg.norm(waypoint - start)
    second_length = np.linalg.norm(end - waypoint)
    if min(first_length, second_length) < 1e-12:
        return straight_path_coordinates(planar_position)
    first_tangent = (waypoint - start) / first_length
    second_tangent = (end - waypoint) / second_length
    progress_grid = np.linspace(0, first_length + second_length, n_bins)
    first_segment = progress_grid <= first_length
    path_points = np.where(
        first_segment[:, None],
        start + np.minimum(progress_grid, first_length)[:, None] * first_tangent,
        waypoint + np.maximum(progress_grid - first_length, 0)[:, None] * second_tangent,
    )
    cost = np.sum((planar_position[:, None] - path_points[None]) ** 2, axis=2)
    cumulative_cost = cost[0].copy()
    predecessors = np.zeros(cost.shape, dtype=int)
    for sample in range(1, len(planar_position)):
        best_index = 0
        for index in range(n_bins):
            if cumulative_cost[index] < cumulative_cost[best_index]:
                best_index = index
            predecessors[sample, index] = best_index
        cumulative_cost = cost[sample] + np.minimum.accumulate(cumulative_cost)
    selected_bins = np.empty(len(planar_position), dtype=int)
    selected_bins[-1] = np.argmin(cumulative_cost)
    for sample in range(len(planar_position) - 2, -1, -1):
        selected_bins[sample] = predecessors[sample + 1, selected_bins[sample + 1]]
    first_normal = np.array([-first_tangent[1], first_tangent[0]])
    second_normal = np.array([-second_tangent[1], second_tangent[0]])
    normals = np.where(first_segment[selected_bins, None], first_normal, second_normal)
    lateral_error = np.sum((planar_position - path_points[selected_bins]) * normals, axis=1)
    return np.column_stack([progress_grid[selected_bins], lateral_error])


def task_coordinates(endpoint_position, wrist_height, smoothing_window=9):
    position = np.asarray(endpoint_position, dtype=float)
    wrist_height = np.asarray(wrist_height, dtype=float)
    if position.ndim != 2 or position.shape[1] != 3 or len(position) < 3:
        raise ValueError("Endpoint position must contain at least three 3D samples")
    if (
        wrist_height.shape != (len(position),)
        or not np.isfinite(position).all()
        or not np.isfinite(wrist_height).all()
    ):
        raise ValueError("Endpoint position and wrist height must be finite and aligned")
    if smoothing_window < 1 or smoothing_window % 2 == 0:
        raise ValueError("Smoothing window must be a positive odd integer")
    padding = smoothing_window // 2
    weights = np.ones(smoothing_window) / smoothing_window
    planar_position = np.column_stack([
        np.convolve(np.pad(column, (padding, padding), mode="reflect"), weights, mode="valid")
        for column in position[:, :2].T
    ])
    waypoint_index = int(np.argmin(wrist_height))
    if 0 < waypoint_index < len(position) - 1:
        planar_coordinates = waypoint_path_coordinates(planar_position, waypoint_index)
    else:
        planar_coordinates = straight_path_coordinates(planar_position)
    return np.column_stack([planar_coordinates, position[:, 2]])
