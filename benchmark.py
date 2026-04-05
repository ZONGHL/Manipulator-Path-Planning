# benchmark.py
# Systematic comparison between RRTStarAPF (original) and RRTStarAPFEnhanced.
#
# Usage examples:
#   python benchmark.py                        # 5 trials, all envs/configs
#   python benchmark.py --quick                # 3 trials, 3 envs, 2 configs
#   python benchmark.py --trials 10 --plot     # 10 trials + matplotlib charts
#   python benchmark.py --envs standard,cluttered --configs Original_RRT*,Enhanced_ALL
#   python benchmark.py --save                 # save results to benchmark_results.json

import argparse
import json
import math
import sys
import time
import traceback
from datetime import datetime

import numpy as np

try:
    import pybullet as p
    import pybullet_data
except ImportError as e:
    print(f"[FATAL] pybullet not available: {e}")
    sys.exit(1)

try:
    from planners.rrt_apf import RRTStarAPF
    _ORIGINAL_AVAILABLE = True
except ImportError as e:
    print(f"[WARNING] Could not import RRTStarAPF from planners.rrt_apf: {e}")
    _ORIGINAL_AVAILABLE = False

try:
    from planners.rrt_apf_enhanced import RRTStarAPFEnhanced
    _ENHANCED_AVAILABLE = True
except ImportError as e:
    print(f"[WARNING] Could not import RRTStarAPFEnhanced from planners.rrt_apf_enhanced: {e}")
    _ENHANCED_AVAILABLE = False

# ---------------------------------------------------------------------------
# Environment definitions
# ---------------------------------------------------------------------------
ENVIRONMENTS = {
    # ALL environments share the same start/goal:
    #   start: [-0.3, -0.5, 0.5]  (back-left-up)
    #   goal:  [ 0.6,  0.0, 0.1]  (front-centre-low)
    #
    # obstacle_influence_distance d0=0.25 m — obstacles are placed so the EE
    # trajectory passes within d0 of at least one obstacle, ensuring the APF
    # is actually active during planning (not merely decorative).
    # NOTE: start/goal collision-freeness should be re-verified in PyBullet
    # after any obstacle position change.

    'standard': {
        'description': 'Two flanking pillars — baseline comparison',
        'start_pos': [-0.3, -0.5, 0.5],
        'goal_pos':  [ 0.6,  0.0, 0.1],
        'obstacles': [
            # right pillar: y=0.20, clear of goal links (link2 y≈0.030)
            {'type': 'box', 'position': [0.40,  0.20, 0.30], 'half_extents': [0.07, 0.07, 0.30]},
            # left pillar:  y=-0.22, clear of goal links (link3 y≈-0.034)
            {'type': 'box', 'position': [0.28, -0.22, 0.30], 'half_extents': [0.07, 0.07, 0.30]},
        ],
        'highlight': 'General comparison — APF active on both pillars (d0=0.25)',
    },

    'near_goal': {
        'description': 'Obstacle on EE approach path — tests adaptive gain (FLAG_ADAPTIVE_WEIGHT)',
        # Placed on the -y side of the approach corridor, within APF influence distance (d0=0.25 m)
        # of the EE path but clear of the goal arm configuration (links 3-4 at y≈-0.034/-0.021).
        # Constant k_rep forces a large detour; adaptive k_rep decays near goal.
        'start_pos': [-0.3, -0.5, 0.5],
        'goal_pos':  [ 0.6,  0.0, 0.1],
        'obstacles': [
            # y=-0.22: y_max=-0.16, goal links 3/4 at y≈-0.034/-0.021 → clear
            {'type': 'box', 'position': [0.48, -0.22, 0.30], 'half_extents': [0.06, 0.06, 0.25]},
        ],
        'highlight': 'FLAG_ADAPTIVE_WEIGHT: obstacle on approach path, k_rep decays near goal',
    },

    'narrow_passage': {
        'description': 'Two-pillar corridor — tests whole-body APF (FLAG_WHOLEBODY_APF)',
        # Two pillars form a ~0.28 m gap centred near y=-0.11.
        # EE fits through, but shoulder/elbow links receive bilateral repulsion;
        # whole-body APF keeps intermediate links centred in the corridor.
        'start_pos': [-0.3, -0.5, 0.5],
        'goal_pos':  [ 0.6,  0.0, 0.1],
        'obstacles': [
            # left wall  y:[-0.39,-0.25] — gap starts at y=-0.25
            {'type': 'box', 'position': [0.25, -0.32, 0.45], 'half_extents': [0.08, 0.07, 0.45]},
            # right wall y:[0.12,0.26] — gap ends at y=0.12; goal links 1/2 at y≈0.042/0.030 → clear
            {'type': 'box', 'position': [0.25,  0.19, 0.45], 'half_extents': [0.08, 0.07, 0.45]},
        ],
        'highlight': 'FLAG_WHOLEBODY_APF: bilateral corridor forces whole-body link awareness',
    },

    'cluttered': {
        'description': '5 scattered obstacles — tests informed sampling (FLAG_INFORMED_RRT)',
        # Five obstacles create a zigzag C-space; informed ellipsoidal sampling
        # concentrates samples on the valid corridor vs uniform sampling.
        'start_pos': [-0.3, -0.5, 0.5],
        'goal_pos':  [ 0.6,  0.0, 0.1],
        'obstacles': [
            # spread across x=[0.12,0.54], alternating ±y to create zigzag C-space
            {'type': 'box', 'position': [0.12, -0.20, 0.30], 'half_extents': [0.06, 0.06, 0.25]},
            {'type': 'box', 'position': [0.26,  0.20, 0.30], 'half_extents': [0.06, 0.06, 0.25]},
            {'type': 'box', 'position': [0.38, -0.20, 0.30], 'half_extents': [0.06, 0.06, 0.25]},
            {'type': 'box', 'position': [0.48,  0.21, 0.30], 'half_extents': [0.05, 0.05, 0.25]},
            {'type': 'box', 'position': [0.54, -0.21, 0.30], 'half_extents': [0.05, 0.05, 0.25]},
        ],
        'highlight': 'FLAG_INFORMED_RRT: 5 obstacles → ellipsoidal sampling reduces wasted iterations',
    },

    'precision_approach': {
        'description': 'Obstacle on vertical approach corridor — tests task-compatible manipulability (FLAG_TASK_MANIP)',
        # Obstacle placed where the EE must pass during the downward approach.
        # task_direction=[0,0,-1] rewards dexterity along the vertical axis.
        'start_pos': [-0.3, -0.5, 0.5],
        'goal_pos':  [ 0.6,  0.0, 0.1],
        'obstacles': [
            # y=-0.22 → y_max=-0.15; goal links 3/4 at y≈-0.034/-0.021 → clear
            {'type': 'box', 'position': [0.46, -0.22, 0.35], 'half_extents': [0.07, 0.07, 0.35]},
        ],
        'task_direction': [0.0, 0.0, -1.0],
        'highlight': 'FLAG_TASK_MANIP: task-compatible manip → better dexterity along vertical approach',
    },
}

QUICK_ENVS = ['standard', 'near_goal', 'cluttered']

# ---------------------------------------------------------------------------
# Planner flag combinations
# ---------------------------------------------------------------------------
_all_true  = dict(FLAG_TASK_MANIP=True,  FLAG_WHOLEBODY_APF=True,  FLAG_ADAPTIVE_WEIGHT=True,
                  FLAG_INFORMED_RRT=True,  FLAG_JERK_SMOOTH=True)
_all_false = dict(FLAG_TASK_MANIP=False, FLAG_WHOLEBODY_APF=False, FLAG_ADAPTIVE_WEIGHT=False,
                  FLAG_INFORMED_RRT=False, FLAG_JERK_SMOOTH=False)
_only_F1   = dict(FLAG_TASK_MANIP=True,  FLAG_WHOLEBODY_APF=False, FLAG_ADAPTIVE_WEIGHT=False,
                  FLAG_INFORMED_RRT=False, FLAG_JERK_SMOOTH=False)
_only_F2   = dict(FLAG_TASK_MANIP=False, FLAG_WHOLEBODY_APF=True,  FLAG_ADAPTIVE_WEIGHT=False,
                  FLAG_INFORMED_RRT=False, FLAG_JERK_SMOOTH=False)
_only_F3   = dict(FLAG_TASK_MANIP=False, FLAG_WHOLEBODY_APF=False, FLAG_ADAPTIVE_WEIGHT=True,
                  FLAG_INFORMED_RRT=False, FLAG_JERK_SMOOTH=False)
_only_F4   = dict(FLAG_TASK_MANIP=False, FLAG_WHOLEBODY_APF=False, FLAG_ADAPTIVE_WEIGHT=False,
                  FLAG_INFORMED_RRT=True,  FLAG_JERK_SMOOTH=False)
_only_F5   = dict(FLAG_TASK_MANIP=False, FLAG_WHOLEBODY_APF=False, FLAG_ADAPTIVE_WEIGHT=False,
                  FLAG_INFORMED_RRT=False, FLAG_JERK_SMOOTH=True)

CONFIGS = [
    {'name': 'Original_RRT*',     'planner': 'original'},
    {'name': 'Enhanced_ALL',      'planner': 'enhanced', 'flags': _all_true},
    {'name': 'Enhanced_F1_only',  'planner': 'enhanced', 'flags': _only_F1},
    {'name': 'Enhanced_F2_only',  'planner': 'enhanced', 'flags': _only_F2},
    {'name': 'Enhanced_F3_only',  'planner': 'enhanced', 'flags': _only_F3},
    {'name': 'Enhanced_F4_only',  'planner': 'enhanced', 'flags': _only_F4},
    {'name': 'Enhanced_F5_only',  'planner': 'enhanced', 'flags': _only_F5},
]

QUICK_CONFIGS = ['Original_RRT*', 'Enhanced_ALL']

# ---------------------------------------------------------------------------
# Standalone metric helpers (work without the planner class)
# ---------------------------------------------------------------------------

def _set_joints(robot_id, joint_indices, config):
    for i, jidx in enumerate(joint_indices):
        p.resetJointState(robot_id, jidx, float(config[i]))


def _get_ee_pos(robot_id, ee_link, joint_indices, config):
    _set_joints(robot_id, joint_indices, config)
    state = p.getLinkState(robot_id, ee_link)
    return np.array(state[0])


def compute_clearance(robot_id, path, joint_indices, ee_link, obstacle_ids):
    """
    Minimum distance from the end-effector to any obstacle body along the path.
    Works independently of planner class.
    """
    if not path or not obstacle_ids:
        return float('inf')

    obstacle_positions = []
    for oid in obstacle_ids:
        pos, _ = p.getBasePositionAndOrientation(oid)
        obstacle_positions.append(np.array(pos))

    min_d = float('inf')
    for config in path:
        ee = _get_ee_pos(robot_id, ee_link, joint_indices, config)
        for obs_pos in obstacle_positions:
            d = float(np.linalg.norm(ee - obs_pos))
            if d < min_d:
                min_d = d
    return min_d if min_d < float('inf') else 0.0


def compute_smoothness(path):
    """
    Mean squared norm of second differences (acceleration proxy).
    smoothness = mean_i || q[i+2] - 2*q[i+1] + q[i] ||^2
    """
    if path is None or len(path) < 3:
        return 0.0
    arr = np.array(path)
    second_diffs = arr[2:] - 2 * arr[1:-1] + arr[:-2]
    norms_sq = np.sum(second_diffs ** 2, axis=1)
    return float(np.mean(norms_sq))


def compute_jerk(path):
    """
    Mean squared norm of third differences (jerk proxy).
    jerk = mean_i || q[i+3] - 3*q[i+2] + 3*q[i+1] - q[i] ||^2
    Lower is better (smoother in the jerk sense).
    """
    if path is None or len(path) < 4:
        return 0.0
    arr = np.array(path)
    third_diffs = arr[3:] - 3 * arr[2:-1] + 3 * arr[1:-2] - arr[:-3]
    norms_sq = np.sum(third_diffs ** 2, axis=1)
    return float(np.mean(norms_sq))


def compute_ee_length(robot_id, ee_link, joint_indices, path, steps=10):
    """EE trajectory length by interpolating between path waypoints."""
    if not path or len(path) < 2:
        if path and len(path) == 1:
            return 0.0, 1
        return 0.0, 0

    ee_points = []
    for idx in range(len(path)):
        config = np.array(path[idx])
        if idx < len(path) - 1:
            next_c = np.array(path[idx + 1])
            for k in range(steps + 1):
                alpha = k / steps
                jc = config + alpha * (next_c - config)
                ee_points.append(_get_ee_pos(robot_id, ee_link, joint_indices, jc))
        else:
            ee_points.append(_get_ee_pos(robot_id, ee_link, joint_indices, config))

    traj_len = 0.0
    for i in range(1, len(ee_points)):
        traj_len += float(np.linalg.norm(ee_points[i] - ee_points[i - 1]))
    return traj_len, len(ee_points)


def compute_avg_manip_standalone(robot_id, ee_link, joint_indices, path, steps=5):
    """
    Yoshikawa manipulability averaged along the path using analytical Jacobian.
    """
    if not path:
        return 0.0

    num_joints = len(joint_indices)
    manip_values = []

    def _yoshikawa(jconfig):
        q = [float(jconfig[i]) for i in range(num_joints)]
        local_pos = [0.0, 0.0, 0.0]
        zero = [0.0] * num_joints
        _set_joints(robot_id, joint_indices, jconfig)
        try:
            jac_t, _ = p.calculateJacobian(robot_id, ee_link, local_pos, q, zero, zero)
            J = np.array(jac_t)[:, np.array(joint_indices)]
            JJT = J @ J.T
            det_val = np.linalg.det(JJT)
            return float(math.sqrt(max(det_val, 0.0)))
        except Exception:
            return 0.0

    for idx in range(len(path)):
        config = np.array(path[idx])
        if idx < len(path) - 1:
            next_c = np.array(path[idx + 1])
            for k in range(steps + 1):
                alpha = k / steps
                jc = config + alpha * (next_c - config)
                manip_values.append(_yoshikawa(jc))
        else:
            manip_values.append(_yoshikawa(config))

    return float(np.mean(manip_values)) if manip_values else 0.0


# ---------------------------------------------------------------------------
# PyBullet environment management
# ---------------------------------------------------------------------------

def create_obstacle(obs_def):
    """Create a single obstacle in PyBullet and return its body ID."""
    half_extents = obs_def['half_extents']
    position = obs_def['position']
    col = p.createCollisionShape(p.GEOM_BOX, halfExtents=half_extents)
    vis = p.createVisualShape(p.GEOM_BOX, halfExtents=half_extents,
                              rgbaColor=[1.0, 0.4, 0.1, 0.85])
    body_id = p.createMultiBody(
        baseMass=0,
        baseCollisionShapeIndex=col,
        baseVisualShapeIndex=vis,
        basePosition=position,
    )
    return body_id


def remove_obstacles(obstacle_ids):
    """Remove all obstacles by body ID."""
    for oid in obstacle_ids:
        try:
            p.removeBody(oid)
        except Exception:
            pass


def reset_robot(robot_id, joint_indices):
    """Reset all planned joints to 0."""
    for jidx in joint_indices:
        p.resetJointState(robot_id, jidx, 0.0)


# ---------------------------------------------------------------------------
# Single trial runner
# ---------------------------------------------------------------------------

def run_trial(config_def, env_def, robot_id, ee_link, joint_indices,
              obstacle_ids, trial_idx, n_trials):
    """
    Run a single planning trial and return a metrics dict.
    """
    planner_type = config_def['planner']
    config_name = config_def['name']

    start_pos = env_def['start_pos']
    goal_pos = env_def['goal_pos']
    task_direction = env_def.get('task_direction', None)

    print(f"\n  [Trial {trial_idx + 1}/{n_trials}] Config={config_name}")

    reset_robot(robot_id, joint_indices)

    metrics = {
        'success': False,
        'planning_time': 0.0,
        'sampling_count': 0,
        'ee_length': 0.0,
        'avg_manipulability': 0.0,
        'min_clearance': 0.0,
        'smoothness': 0.0,
        'avg_jerk': 0.0,
    }

    try:
        t0 = time.time()

        if planner_type == 'original':
            if not _ORIGINAL_AVAILABLE:
                print("    [SKIP] Original planner not available.")
                return metrics
            planner = RRTStarAPF(
                robot_id=robot_id,
                end_effector_link=ee_link,
                joint_indices=joint_indices,
                max_iter=2000,
                step_size=0.25,
                search_radius=0.35,
                apf_attractive_gain=1.0,
                apf_repulsive_gain=0.3,
                obstacle_influence_distance=0.25,
                use_apf=True,
            )
            path = planner.plan(start_pos, goal_pos)

            if path is not None:
                smoothed = planner.smooth_path(path)
            else:
                smoothed = None

        elif planner_type == 'enhanced':
            if not _ENHANCED_AVAILABLE:
                print("    [SKIP] Enhanced planner not available.")
                return metrics
            flags = config_def.get('flags', {})
            planner = RRTStarAPFEnhanced(
                robot_id=robot_id,
                end_effector_link=ee_link,
                joint_indices=joint_indices,
                max_iter=2000,
                step_size=0.25,
                search_radius=0.35,
                apf_attractive_gain=1.0,
                apf_repulsive_gain=0.3,
                obstacle_influence_distance=0.25,
                use_apf=True,
                **flags,
            )
            plan_kwargs = {}
            if task_direction is not None:
                plan_kwargs['task_direction'] = task_direction
            path = planner.plan(start_pos, goal_pos, **plan_kwargs)

            if path is not None:
                smoothed = planner.smooth_path(path)
            else:
                smoothed = None
        else:
            print(f"    [SKIP] Unknown planner type: {planner_type}")
            return metrics

        t1 = time.time()
        planning_time = t1 - t0

        if smoothed is None:
            print(f"    Planning FAILED. Time={planning_time:.2f}s")
            metrics['planning_time'] = planning_time
            metrics['sampling_count'] = getattr(planner, 'last_sampling_count', 0)
            return metrics

        # --- Compute metrics ---
        metrics['success'] = True
        metrics['planning_time'] = planning_time
        metrics['sampling_count'] = getattr(planner, 'last_sampling_count', 0)

        # EE length
        if planner_type == 'enhanced' and hasattr(planner, 'compute_end_effector_trajectory_stats'):
            ee_len, _ = planner.compute_end_effector_trajectory_stats(smoothed, interpolation_steps=10)
        else:
            ee_len, _ = compute_ee_length(robot_id, ee_link, joint_indices, smoothed, steps=10)
        metrics['ee_length'] = ee_len

        # Avg manipulability
        if planner_type == 'enhanced' and hasattr(planner, 'compute_path_avg_manipulability'):
            avg_manip = planner.compute_path_avg_manipulability(smoothed, interpolation_steps=5)
        else:
            avg_manip = compute_avg_manip_standalone(robot_id, ee_link, joint_indices, smoothed, steps=5)
        metrics['avg_manipulability'] = avg_manip

        # Min clearance
        if planner_type == 'enhanced' and hasattr(planner, 'compute_path_min_clearance'):
            min_clear = planner.compute_path_min_clearance(smoothed)
        else:
            min_clear = compute_clearance(robot_id, smoothed, joint_indices, ee_link, obstacle_ids)
        metrics['min_clearance'] = min_clear

        # Smoothness (acceleration proxy — second differences)
        if planner_type == 'enhanced' and hasattr(planner, 'compute_path_smoothness'):
            smooth_val = planner.compute_path_smoothness(smoothed)
        else:
            smooth_val = compute_smoothness(smoothed)
        metrics['smoothness'] = smooth_val

        # Jerk (third differences)
        if planner_type == 'enhanced' and hasattr(planner, 'compute_path_jerk'):
            jerk_val = planner.compute_path_jerk(smoothed)
        else:
            jerk_val = compute_jerk(smoothed)
        metrics['avg_jerk'] = jerk_val

        print(
            f"    OK  time={planning_time:.2f}s  samples={metrics['sampling_count']}"
            f"  ee_len={ee_len:.3f}m  manip={avg_manip:.4f}"
            f"  clear={min_clear:.3f}m  smooth={smooth_val:.5f}  jerk={jerk_val:.5f}"
        )

    except Exception:
        t1 = time.time()
        metrics['planning_time'] = t1 - t0
        print(f"    [EXCEPTION] {traceback.format_exc()}")

    return metrics


# ---------------------------------------------------------------------------
# Results aggregation
# ---------------------------------------------------------------------------

def aggregate(trial_metrics_list):
    """
    Aggregate a list of per-trial metric dicts into summary statistics.
    Returns a dict with keys: success_rate, mean and std for each numeric metric.
    """
    n = len(trial_metrics_list)
    if n == 0:
        return {}

    n_success = sum(1 for m in trial_metrics_list if m['success'])
    success_rate = n_success / n

    numeric_keys = ['planning_time', 'sampling_count', 'ee_length',
                    'avg_manipulability', 'min_clearance', 'smoothness', 'avg_jerk']

    agg = {'success_rate': success_rate, 'n_trials': n, 'n_success': n_success}

    for key in numeric_keys:
        vals = [m[key] for m in trial_metrics_list if m['success']]
        if vals:
            agg[f'{key}_mean'] = float(np.mean(vals))
            agg[f'{key}_std'] = float(np.std(vals))
        else:
            agg[f'{key}_mean'] = 0.0
            agg[f'{key}_std'] = 0.0

    return agg


# ---------------------------------------------------------------------------
# Table printing
# ---------------------------------------------------------------------------

_BOX_H  = '\u2550'   # ═
_BOX_V  = '\u2551'   # ║
_BOX_TL = '\u2554'   # ╔
_BOX_TR = '\u2557'   # ╗
_BOX_BL = '\u255a'   # ╚
_BOX_BR = '\u255d'   # ╝
_BOX_LM = '\u2560'   # ╠
_BOX_RM = '\u2563'   # ╣
_BOX_SEP = '\u2502'  # │

_TABLE_WIDTH = 112


def _pad(s, width, align='left'):
    s = str(s)
    if align == 'right':
        return s.rjust(width)
    if align == 'center':
        return s.center(width)
    return s.ljust(width)


def print_env_header(env_name, env_def):
    w = _TABLE_WIDTH
    line1 = f" Environment: {env_name}"
    line2 = f" {env_def['description']}"
    print(_BOX_TL + _BOX_H * w + _BOX_TR)
    print(_BOX_V + _pad(line1, w) + _BOX_V)
    print(_BOX_V + _pad(line2, w) + _BOX_V)
    print(_BOX_LM + _BOX_H * w + _BOX_RM)


def print_results_table(config_results, config_names):
    """Print a formatted table of aggregated results for one environment."""
    cols = [
        ('Config',  22, 'left'),
        ('Succ',     6, 'right'),
        ('Time(s)',  8, 'right'),
        ('Samples',  8, 'right'),
        ('EE-Len',   7, 'right'),
        ('Manip',    7, 'right'),
        ('Clear',    6, 'right'),
        ('Smooth',   8, 'right'),
        ('Jerk',     8, 'right'),
    ]

    # Header row
    header_parts = [_pad(name, width, align) for name, width, align in cols]
    header_line = ' ' + (' ' + _BOX_SEP + ' ').join(header_parts) + ' '
    w = _TABLE_WIDTH
    print(_BOX_V + _pad(' ' + ' | '.join(
        _pad(name, width, 'center') for name, width, _ in cols
    ) + ' ', w) + _BOX_V)
    print(_BOX_LM + _BOX_H * w + _BOX_RM)

    for cname in config_names:
        agg = config_results.get(cname)
        if agg is None:
            row_str = ' ' + _pad(cname, 22) + ' │ ' + _pad('N/A', w - 25)
            print(_BOX_V + _pad(row_str, w) + _BOX_V)
            continue

        n_s = agg.get('n_success', 0)
        n_t = agg.get('n_trials', 0)
        succ_str = f"{n_s}/{n_t}"
        time_str = f"{agg.get('planning_time_mean', 0.0):.2f}"
        samp_str = f"{int(agg.get('sampling_count_mean', 0.0))}"
        eel_str  = f"{agg.get('ee_length_mean', 0.0):.3f}"
        manip_str = f"{agg.get('avg_manipulability_mean', 0.0):.4f}"
        clear_str = f"{agg.get('min_clearance_mean', 0.0):.3f}"
        smooth_str = f"{agg.get('smoothness_mean', 0.0):.5f}"
        jerk_str  = f"{agg.get('avg_jerk_mean',   0.0):.5f}"

        values = [cname, succ_str, time_str, samp_str, eel_str, manip_str, clear_str, smooth_str, jerk_str]
        row_cells = [
            _pad(val, width, align)
            for val, (_, width, align) in zip(values, cols)
        ]
        row_line = ' ' + (' ' + _BOX_SEP + ' ').join(row_cells) + ' '
        print(_BOX_V + _pad(row_line, w) + _BOX_V)

    print(_BOX_BL + _BOX_H * w + _BOX_BR)


def print_summary_table(all_results, config_names, env_names):
    """
    Print a summary table comparing Enhanced_ALL vs Original_RRT* across all environments.
    Shows average improvement (%).
    """
    if 'Original_RRT*' not in config_names or 'Enhanced_ALL' not in config_names:
        return

    print("\n" + "=" * _TABLE_WIDTH)
    print(" SUMMARY: Enhanced_ALL vs Original_RRT* - Average across all environments")
    print("=" * _TABLE_WIDTH)

    metrics = ['planning_time', 'sampling_count', 'ee_length',
               'avg_manipulability', 'min_clearance', 'smoothness', 'avg_jerk']
    header = f"  {'Metric':<22}" + "".join(f"{'Orig':>10}{'Enh':>10}{'Improv%':>10}")
    print(header)
    print("-" * _TABLE_WIDTH)

    for metric in metrics:
        orig_vals = []
        enh_vals = []
        for env_name in env_names:
            env_res = all_results.get(env_name, {})
            orig_agg = env_res.get('Original_RRT*')
            enh_agg = env_res.get('Enhanced_ALL')
            key = f'{metric}_mean'
            if orig_agg and enh_agg:
                orig_vals.append(orig_agg.get(key, 0.0))
                enh_vals.append(enh_agg.get(key, 0.0))

        if orig_vals and enh_vals:
            orig_mean = float(np.mean(orig_vals))
            enh_mean = float(np.mean(enh_vals))
            if orig_mean > 1e-9:
                # For time/samples/ee_length/smoothness: lower is better (negative = improvement)
                # For manipulability/clearance: higher is better (positive = improvement)
                if metric in ('avg_manipulability', 'min_clearance'):  # higher is better
                    pct = (enh_mean - orig_mean) / orig_mean * 100.0
                    sign = '+'
                else:
                    pct = (orig_mean - enh_mean) / orig_mean * 100.0
                    sign = ''
                pct_str = f"{sign}{pct:+.1f}%"
            else:
                pct_str = "N/A"
            print(f"  {metric:<22}{orig_mean:>10.4f}{enh_mean:>10.4f}{pct_str:>10}")
        else:
            print(f"  {metric:<22}{'N/A':>10}{'N/A':>10}{'N/A':>10}")

    print("=" * _TABLE_WIDTH)


# ---------------------------------------------------------------------------
# Optional matplotlib charts
# ---------------------------------------------------------------------------

def save_plots(all_results, config_names, env_names, output_dir='.'):
    """Generate one bar chart per metric across all configs and environments."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print("[WARNING] matplotlib not available; skipping plots.")
        return

    metrics = [
        ('planning_time_mean',     'Planning Time (s)',              'lower_better'),
        ('sampling_count_mean',    'Sampling Count',                 'lower_better'),
        ('ee_length_mean',         'EE Path Length (m)',             'lower_better'),
        ('avg_manipulability_mean','Avg Manipulability',             'higher_better'),
        ('min_clearance_mean',     'Min Clearance (m)',              'higher_better'),
        ('smoothness_mean',        'Smoothness/accel (lower=better)','lower_better'),
        ('avg_jerk_mean',          'Jerk (lower=better)',            'lower_better'),
    ]

    n_configs = len(config_names)
    n_envs = len(env_names)
    x = np.arange(n_envs)
    width = 0.8 / max(n_configs, 1)

    for metric_key, metric_label, direction in metrics:
        fig, ax = plt.subplots(figsize=(max(10, n_envs * 2), 5))
        for ci, cname in enumerate(config_names):
            vals = []
            for env_name in env_names:
                env_res = all_results.get(env_name, {})
                agg = env_res.get(cname)
                vals.append(agg.get(metric_key, 0.0) if agg else 0.0)
            offset = (ci - n_configs / 2.0 + 0.5) * width
            ax.bar(x + offset, vals, width=width * 0.9, label=cname)

        ax.set_xlabel('Environment')
        ax.set_ylabel(metric_label)
        ax.set_title(f'{metric_label} ({direction})')
        ax.set_xticks(x)
        ax.set_xticklabels(env_names, rotation=20, ha='right')
        ax.legend(fontsize=7)
        fig.tight_layout()

        safe_key = metric_key.replace('_mean', '').replace('_', '-')
        fname = f"{output_dir}/benchmark_{safe_key}.png"
        fig.savefig(fname, dpi=120)
        plt.close(fig)
        print(f"  Saved chart: {fname}")


# ---------------------------------------------------------------------------
# Main benchmark runner
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description='RRT*-APF Benchmark')
    parser.add_argument('--trials',   type=int, default=5,
                        help='Number of trials per config/env (default 5)')
    parser.add_argument('--quick',    action='store_true',
                        help='Quick mode: 3 trials, 3 envs, 2 configs')
    parser.add_argument('--plot',     action='store_true',
                        help='Save matplotlib bar charts')
    parser.add_argument('--save',     action='store_true',
                        help='Save results JSON to benchmark_results.json')
    parser.add_argument('--envs',     type=str, default=None,
                        help='Comma-separated list of environments to test')
    parser.add_argument('--configs',  type=str, default=None,
                        help='Comma-separated list of config names to test')
    args = parser.parse_args()

    # --- Determine which envs/configs to run ---
    n_trials = 3 if args.quick else args.trials

    if args.quick:
        selected_env_names = QUICK_ENVS
        selected_config_names = QUICK_CONFIGS
    else:
        selected_env_names = list(ENVIRONMENTS.keys())
        selected_config_names = [c['name'] for c in CONFIGS]

    if args.envs:
        requested = [e.strip() for e in args.envs.split(',')]
        selected_env_names = [e for e in requested if e in ENVIRONMENTS]
        if not selected_env_names:
            print(f"[ERROR] None of the requested envs exist: {requested}")
            sys.exit(1)

    if args.configs:
        requested = [c.strip() for c in args.configs.split(',')]
        all_config_names = [c['name'] for c in CONFIGS]
        selected_config_names = [c for c in requested if c in all_config_names]
        if not selected_config_names:
            print(f"[ERROR] None of the requested configs exist: {requested}")
            sys.exit(1)

    selected_configs = [c for c in CONFIGS if c['name'] in selected_config_names]
    selected_envs = {k: v for k, v in ENVIRONMENTS.items() if k in selected_env_names}

    print("\n" + "=" * _TABLE_WIDTH)
    print(" RRT*-APF BENCHMARK")
    print(f" Start time : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f" Trials     : {n_trials}")
    print(f" Environments: {selected_env_names}")
    print(f" Configs    : {selected_config_names}")
    print("=" * _TABLE_WIDTH)

    # --- Connect to PyBullet DIRECT mode ---
    physics_client = p.connect(p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.8)

    # Load plane and robot
    _plane_id = p.loadURDF("plane.urdf")
    robot_id = p.loadURDF("kuka_iiwa/model.urdf", [0, 0, 0], useFixedBase=True)

    joint_indices = list(range(7))
    ee_link = 6

    t_start = time.time()

    # Results dict: {env_name: {config_name: aggregated_metrics}}
    all_results = {}
    # Raw trial data: {env_name: {config_name: [trial_metrics, ...]}}
    all_raw = {}

    for env_name in selected_env_names:
        env_def = selected_envs[env_name]
        print(f"\n{'#' * _TABLE_WIDTH}")
        print(f"# ENVIRONMENT: {env_name}  |  {env_def['description']}")
        print(f"# Highlight: {env_def['highlight']}")
        print(f"{'#' * _TABLE_WIDTH}")

        # Create obstacles for this environment
        obstacle_ids = []
        for obs_def in env_def['obstacles']:
            oid = create_obstacle(obs_def)
            obstacle_ids.append(oid)
        print(f"  Created {len(obstacle_ids)} obstacle(s): {obstacle_ids}")

        env_results = {}
        env_raw = {}

        for config_def in selected_configs:
            cname = config_def['name']
            print(f"\n  ---- Config: {cname} ----")
            trial_metrics_list = []

            for trial_idx in range(n_trials):
                reset_robot(robot_id, joint_indices)
                trial_m = run_trial(
                    config_def, env_def,
                    robot_id, ee_link, joint_indices,
                    obstacle_ids, trial_idx, n_trials
                )
                trial_metrics_list.append(trial_m)

            agg = aggregate(trial_metrics_list)
            env_results[cname] = agg
            env_raw[cname] = trial_metrics_list

            print(
                f"\n  --> {cname}: {agg['n_success']}/{agg['n_trials']} success, "
                f"avg_time={agg.get('planning_time_mean', 0):.2f}s, "
                f"avg_samples={agg.get('sampling_count_mean', 0):.0f}"
            )

        # Print table for this environment
        print()
        print_env_header(env_name, env_def)
        print_results_table(env_results, selected_config_names)

        all_results[env_name] = env_results
        all_raw[env_name] = env_raw

        # Remove obstacles before next environment
        remove_obstacles(obstacle_ids)
        print(f"\n  Removed obstacles for {env_name}.")

    t_end = time.time()

    # Print summary
    print_summary_table(all_results, selected_config_names, selected_env_names)

    print(f"\n End time   : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f" Total time : {t_end - t_start:.1f}s")

    # Save results
    if args.save:
        output_path = "results/benchmark_results.json"
        # Convert numpy types for JSON serialization
        def _json_safe(obj):
            if isinstance(obj, np.integer):
                return int(obj)
            if isinstance(obj, np.floating):
                return float(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            if isinstance(obj, bool):
                return bool(obj)
            raise TypeError(f"Not JSON serializable: {type(obj)}")

        save_data = {
            'timestamp': datetime.now().isoformat(),
            'n_trials': n_trials,
            'envs': selected_env_names,
            'configs': selected_config_names,
            'results': all_results,
        }
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(save_data, f, indent=2, default=_json_safe)
        print(f"\n Results saved to: {output_path}")

    # Save plots
    if args.plot:
        print("\n Generating plots...")
        save_plots(all_results, selected_config_names, selected_env_names)

    p.disconnect()
    print("\n Benchmark complete.")


if __name__ == '__main__':
    main()
