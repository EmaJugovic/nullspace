# Functions

| Function | Purpose |
| --- | --- |
| `minmax_normalize` | Scale values to the range 0–1. |
| `fit_log_learning` | Fit a logarithmic learning curve. |
| `participant_learning` | Average daily performance, normalize it, and estimate participant learning rates. |
| `paired_learning_comparison` | Compare learning rates between matched participants. |
| `paired_t_bayes_factor` | Calculate the Bayes factor for a paired t-test. |
| `dimensionless_jerk` | Calculate dimensionless jerk from a speed profile. |
| `log_dimensionless_jerk` | Calculate log dimensionless jerk. |
| `trajectory_smoothness` | Measure movement smoothness from a 3D trajectory. |
| `fit_reference_pca` | Fit a reference PCA to Day 1 finger angles. |
| `reference_variance_ratio` | Measure variance explained by the reference PCA components. |
| `finger_correlations` | Calculate pairwise finger-angle correlations. |
| `fisher_z` | Apply the Fisher transformation to correlations. |
| `reference_trajectory` | Average joint-angle repetitions into a reference trajectory. |
| `late_training_reference` | Construct a reference from late-training movements. |
| `joint_deviation` | Measure angular deviation from a reference trajectory. |
| `fit_speed_accuracy` | Fit the relationship between peak speed and trajectory error. |
| `participant_day_speed_accuracy` | Estimate speed–accuracy relationships for each participant and day. |
| `straight_path_coordinates` | Calculate progress and lateral deviation along a straight path. |
| `waypoint_path_coordinates` | Calculate progress and lateral deviation along a path through a waypoint. |
| `task_coordinates` | Express endpoint motion as path progress, lateral deviation, and height. |
| `local_jacobians` | Estimate local mappings from joint-angle changes to task-coordinate changes. |
| `resample_jacobians` | Interpolate interval Jacobians onto normalized time. |
| `task_projector` | Construct the task-space projector from a Jacobian. |
| `consensus_projectors` | Construct common task-space and null-space projectors across repetitions. |
| `variance_components` | Separate joint variance into null-space and task-space components. |
| `valid_repetitions` | Identify repetitions within the robust deviation threshold. |
| `analyze_ucm` | Calculate null-space variance, task-space variance, and synergy profiles. |
| `resample_trajectory` | Interpolate a trajectory to a fixed number of samples. |
| `lowpass_trajectory` | Low-pass filter a trajectory. |
