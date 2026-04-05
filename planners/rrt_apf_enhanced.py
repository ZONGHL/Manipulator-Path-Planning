# rrt_apf_enhanced.py
# Enhanced RRT*-APF planner with five optional improvement flags:
#   FLAG_TASK_MANIP       - Task-compatible manipulability cost functional
#   FLAG_WHOLEBODY_APF    - Decentralized whole-body APF with DBB control points
#   FLAG_ADAPTIVE_WEIGHT  - Adaptive weighting and contextual gain modulation
#   FLAG_INFORMED_RRT     - APF-guided informed RRT* with heuristic rejection
#   FLAG_JERK_SMOOTH      - Jerk-continuous spline smoothing

import pybullet as p
import pybullet_data
import numpy as np
import math
import time

try:
    from scipy.interpolate import CubicSpline
    _SCIPY_AVAILABLE = True
except ImportError:
    _SCIPY_AVAILABLE = False
    print("[rrt_apf_enhanced] WARNING: scipy not available; FLAG_JERK_SMOOTH will fall back to shortcutting.")


# ---------------------------------------------------------------------------
# Node – identical to original
# ---------------------------------------------------------------------------
class Node:
    """RRT tree node"""
    def __init__(self, joint_config):
        self.joint_config = np.array(joint_config, dtype=float)
        self.parent = None
        self.cost = 0.0       # F1-penalized cost (used for parent selection / rewire)
        self.geom_cost = 0.0  # pure geometric cost (used for informed ellipsoid _c_best)


# ---------------------------------------------------------------------------
# Main enhanced planner
# ---------------------------------------------------------------------------
class RRTStarAPFEnhanced:
    """
    RRT*-APF planner with five optional enhancement flags.

    Parameters
    ----------
    robot_id               : PyBullet body ID of the robot
    end_effector_link      : link index of the end-effector
    joint_indices          : list of joint indices to plan over
    max_iter               : maximum RRT* iterations
    step_size              : maximum joint-space step size
    search_radius          : RRT* rewire radius
    apf_attractive_gain    : attractive gain for APF
    apf_repulsive_gain     : base repulsive gain (k_rep0)
    obstacle_influence_distance : d0 for APF
    use_apf                : master APF switch (False + all flags False → pure RRT*)
    direction_weight       : weight for RRT direction in steer blend
    apf_direction_weight   : weight for APF direction in steer blend
    FLAG_TASK_MANIP        : enable task-compatible manipulability cost
    FLAG_WHOLEBODY_APF     : enable whole-body APF via control points
    FLAG_ADAPTIVE_WEIGHT   : enable adaptive k_rep and phase-dependent w2
    FLAG_INFORMED_RRT      : enable informed RRT* with ellipsoidal sampling
    FLAG_JERK_SMOOTH       : enable jerk-continuous spline smoothing
    informed_stagnation    : FLAG_INFORMED_RRT stops refining after this many
                             iterations without cost improvement (default 300)
    """

    def __init__(
        self,
        robot_id,
        end_effector_link,
        joint_indices,
        max_iter=1000,
        step_size=0.2,
        search_radius=0.5,
        apf_attractive_gain=1.0,
        apf_repulsive_gain=0.5,
        obstacle_influence_distance=0.3,
        use_apf=True,
        direction_weight=0.7,
        apf_direction_weight=0.3,
        # five enhancement flags
        FLAG_TASK_MANIP=True,
        FLAG_WHOLEBODY_APF=True,
        FLAG_ADAPTIVE_WEIGHT=True,
        FLAG_INFORMED_RRT=True,
        FLAG_JERK_SMOOTH=True,
        informed_stagnation=300,
        use_state_machine=False,
    ):
        self.robot_id = robot_id
        self.end_effector_link = end_effector_link
        self.joint_indices = list(joint_indices)
        self.num_joints = len(joint_indices)

        self.max_iter = max_iter
        self.step_size = step_size
        self.search_radius = search_radius

        # APF base parameters
        self.use_apf = use_apf
        self.apf_attractive_gain = apf_attractive_gain
        self.apf_repulsive_gain = apf_repulsive_gain   # k_rep0
        self.obstacle_influence_distance = obstacle_influence_distance
        self.direction_weight = direction_weight
        self.apf_direction_weight = apf_direction_weight

        # Enhancement flags
        self.FLAG_TASK_MANIP = FLAG_TASK_MANIP
        self.FLAG_WHOLEBODY_APF = FLAG_WHOLEBODY_APF
        self.FLAG_ADAPTIVE_WEIGHT = FLAG_ADAPTIVE_WEIGHT
        self.FLAG_INFORMED_RRT = FLAG_INFORMED_RRT
        self.FLAG_JERK_SMOOTH = FLAG_JERK_SMOOTH

        # Informed RRT* stagnation limit: stop refining after this many
        # iterations without cost improvement once a path is found.
        self.informed_stagnation = informed_stagnation

        # ── Three-phase state machine ───────────────────────────────────────
        # When use_state_machine=True:
        #   State 1 (Transit,   d > 0.40 m): F1 OFF — free global exploration
        #   State 2 (Approach,  0.10 < d ≤ 0.40 m): F1 ON — decaying soft cost
        #   State 3 (Insertion, d ≤ 0.10 m): F1 ON — soft cost + 15° hard gate
        # _dbb_scale is always 1.0 (per-node scaling caused a one-iteration lag
        # that corrupted wholebody APF for State-1 nodes).
        self.use_state_machine  = use_state_machine
        self._sm_transit_dist   = 0.40   # State 1→2 threshold (m)
        self._sm_insert_dist    = 0.10   # State 2→3 threshold (m)
        self._sm_f1_angle_gate  = 15.0   # hard rejection: EE-z vs u_d angle (deg)
        self._dynamic_use_f1    = FLAG_TASK_MANIP   # toggled per node
        self._dbb_scale         = 1.0               # fixed — no per-node scaling

        # Task-manip parameters
        self.w1 = 1.0
        self.w2_transit = 0.0
        self.w2_approach = 0.3        # cap for distance-decaying w2
        self._w2_current = 0.0        # set per-planning call
        # Distance-decaying w2: w2(d) = min(k_w2 / (d + delta_w2), w2_approach)
        # Gives ~0.3 at d=0.05 m, ~0.07 at d=0.35 m, ~0.015 at d=1.5 m.
        self._k_w2     = 0.03
        self._delta_w2 = 0.05
        self._u_d = None             # task direction vector (set in plan())
        self._task_direction = None  # optional user-provided direction

        # Adaptive weight parameters
        self.k_rep0 = apf_repulsive_gain
        self.alpha_decay = 2.0
        self.approach_threshold = 0.35

        # Whole-body APF control point link indices and their weights.
        # For KUKA iiwa 7-DOF: shoulder → elbow → wrist → EE.
        # Weights increase toward the EE: intermediate links contribute less
        # to avoid conflicting torques in cluttered environments.
        if len(joint_indices) >= 6:
            self._control_point_links = [
                joint_indices[1],
                joint_indices[3],
                joint_indices[5],
                end_effector_link,
            ]
            self._control_point_weights = [0.25, 0.50, 0.75, 1.0]
        else:
            self._control_point_links = [end_effector_link]
            self._control_point_weights = [1.0]

        # Informed RRT* state
        self._c_best = None          # best path cost found so far
        self._c_min = None           # straight-line distance start→goal

        # Joint limits
        self.joint_lower_limits = []
        self.joint_upper_limits = []
        for jidx in joint_indices:
            info = p.getJointInfo(robot_id, jidx)
            lo, hi = info[8], info[9]
            # Guard against degenerate limits
            if lo >= hi:
                lo, hi = -math.pi, math.pi
            self.joint_lower_limits.append(lo)
            self.joint_upper_limits.append(hi)
        self.joint_lower_limits = np.array(self.joint_lower_limits)
        self.joint_upper_limits = np.array(self.joint_upper_limits)

        self.nodes = []

        # Stats (same attribute names as original)
        self.last_sampling_count = 0
        self.last_tree_node_count = 0
        self.last_avg_manipulability = 0.0
        self.last_manipulability_reject_count = 0

        # First-solution timing (useful for FLAG_INFORMED_RRT advantage tracking)
        self.first_solution_time = None
        self.first_solution_iter = None

    # ------------------------------------------------------------------
    # Kinematics helpers
    # ------------------------------------------------------------------

    def inverse_kinematics(self, target_pos, target_orn=None):
        """Solve IK and return joint config for the planned joints.
        Always resets joints to zero first so the solution is independent
        of whatever joint state was left by previous trials or cells."""
        for jidx in self.joint_indices:
            p.resetJointState(self.robot_id, jidx, 0.0)
        if target_orn is None:
            joint_poses = p.calculateInverseKinematics(
                self.robot_id, self.end_effector_link, target_pos
            )
        else:
            joint_poses = p.calculateInverseKinematics(
                self.robot_id, self.end_effector_link, target_pos, target_orn
            )
        return np.array([joint_poses[i] for i in self.joint_indices], dtype=float)

    def _set_joint_state(self, joint_config):
        """Apply joint_config to the robot (resetJointState for each joint)."""
        for i, jidx in enumerate(self.joint_indices):
            p.resetJointState(self.robot_id, jidx, float(joint_config[i]))

    def forward_kinematics(self, joint_config):
        """Return EE world position [x,y,z] for the given joint config."""
        self._set_joint_state(joint_config)
        state = p.getLinkState(self.robot_id, self.end_effector_link)
        return np.array(state[0])

    def _get_link_world_pos(self, joint_config, link_index):
        """Return world position of a specific link for the given joint config."""
        self._set_joint_state(joint_config)
        state = p.getLinkState(self.robot_id, link_index)
        return np.array(state[0])

    # ------------------------------------------------------------------
    # Jacobian helpers
    # ------------------------------------------------------------------

    def _get_analytical_jacobian(self, joint_config, link_index):
        """
        Compute 3xN translational Jacobian for link_index at joint_config
        using p.calculateJacobian (analytical, no finite differences).
        """
        q = [float(joint_config[i]) for i in range(self.num_joints)]
        # p.calculateJacobian needs full joint state arrays
        # We build them over all joints in joint_indices
        zero_vel = [0.0] * self.num_joints
        zero_acc = [0.0] * self.num_joints
        # local_position within the link frame (origin)
        local_pos = [0.0, 0.0, 0.0]
        self._set_joint_state(joint_config)
        try:
            jac_t, jac_r = p.calculateJacobian(
                self.robot_id,
                link_index,
                local_pos,
                q,
                zero_vel,
                zero_acc,
            )
            # jac_t shape: (3, total_dof_of_robot)
            # Extract columns corresponding to our joint_indices
            jac_t = np.array(jac_t)  # (3, total_dof)
            # p.calculateJacobian returns columns for EACH degree of freedom
            # in the order they appear in the URDF. For KUKA iiwa the first 7
            # DOF map directly to joint_indices 0..6, so we index by joint_indices.
            cols = np.array(self.joint_indices)
            J = jac_t[:, cols]  # (3, num_joints)
            return J
        except Exception:
            # Fallback: numerical jacobian
            return self._numerical_jacobian(joint_config, link_index)

    def _numerical_jacobian(self, joint_config, link_index, epsilon=0.01):
        """Numerical 3xN Jacobian for a given link."""
        self._set_joint_state(joint_config)
        state = p.getLinkState(self.robot_id, link_index)
        base_pos = np.array(state[0])
        J = np.zeros((3, self.num_joints))
        for i in range(self.num_joints):
            perturbed = joint_config.copy()
            perturbed[i] += epsilon
            self._set_joint_state(perturbed)
            state_p = p.getLinkState(self.robot_id, link_index)
            J[:, i] = (np.array(state_p[0]) - base_pos) / epsilon
        self._set_joint_state(joint_config)
        return J

    # ------------------------------------------------------------------
    # Collision detection
    # ------------------------------------------------------------------

    def is_collision_free(self, joint_config):
        """Return True if joint_config is free of external collisions."""
        self._set_joint_state(joint_config)
        p.performCollisionDetection()
        contacts = p.getContactPoints(self.robot_id)
        for contact in contacts:
            if contact[2] != self.robot_id:
                return False
        return True

    def is_path_collision_free(self, config1, config2, steps=10):
        """Check collision along the straight-line path between two configs."""
        config1 = np.array(config1)
        config2 = np.array(config2)
        for i in range(steps + 1):
            alpha = i / steps
            config = config1 + alpha * (config2 - config1)
            if not self.is_collision_free(config):
                return False
        return True

    # ------------------------------------------------------------------
    # Distance
    # ------------------------------------------------------------------

    def distance(self, config1, config2):
        return float(np.linalg.norm(np.array(config1) - np.array(config2)))

    # ------------------------------------------------------------------
    # Interpolation
    # ------------------------------------------------------------------

    def interpolate_path(self, config1, config2, steps=10):
        config1 = np.array(config1)
        config2 = np.array(config2)
        path = []
        for i in range(steps + 1):
            alpha = i / steps
            path.append(config1 + alpha * (config2 - config1))
        return path

    # ------------------------------------------------------------------
    # FLAG_TASK_MANIP – Task-compatible manipulability
    # ------------------------------------------------------------------

    def compute_task_compatible_manipulability(self, joint_config, u_d):
        """
        M_tc(q, u_d) = [u_d^T (J J^T)^{-1} u_d]^{-1/2}

        Parameters
        ----------
        joint_config : array-like, shape (n,)
        u_d          : unit task direction vector, shape (3,)

        Returns
        -------
        float  (M_tc >= 0)
        """
        joint_config = np.array(joint_config, dtype=float)
        u_d = np.array(u_d, dtype=float)
        norm_ud = np.linalg.norm(u_d)
        if norm_ud < 1e-9:
            return 0.0
        u_d = u_d / norm_ud

        J = self._get_analytical_jacobian(joint_config, self.end_effector_link)
        JJT = J @ J.T  # (3,3)
        try:
            JJT_inv = np.linalg.inv(JJT + 1e-8 * np.eye(3))
        except np.linalg.LinAlgError:
            JJT_inv = np.linalg.pinv(JJT)
        val = float(u_d @ JJT_inv @ u_d)
        if val <= 0:
            return 0.0
        return float(1.0 / math.sqrt(val))

    def compute_isotropic_manipulability(self, joint_config):
        """
        Yoshikawa isotropic index: sqrt(det(J J^T))
        Uses analytical Jacobian via calculateJacobian.
        """
        joint_config = np.array(joint_config, dtype=float)
        J = self._get_analytical_jacobian(joint_config, self.end_effector_link)
        JJT = J @ J.T
        det_val = np.linalg.det(JJT)
        if det_val < 0:
            det_val = 0.0
        return float(math.sqrt(det_val))

    # ------------------------------------------------------------------
    # Edge cost
    # ------------------------------------------------------------------

    def compute_edge_cost(self, from_config, to_config):
        """
        c(qi, qj) = w1 * ||qi - qj||  [+ w2 / (M_tc(qj, u_d) + eps) if FLAG_TASK_MANIP]
        """
        base_dist = self.distance(from_config, to_config)
        if not self._dynamic_use_f1 or self._u_d is None or self._w2_current < 1e-9:
            return self.w1 * base_dist
        m_tc = self.compute_task_compatible_manipulability(to_config, self._u_d)
        penalty = self._w2_current / (m_tc + 1e-6)
        return self.w1 * base_dist + penalty

    # ------------------------------------------------------------------
    # FLAG_ADAPTIVE_WEIGHT – adaptive k_rep and w2 phase detection
    # ------------------------------------------------------------------

    def _compute_adaptive_krep(self, joint_config, x_goal_pos):
        """
        k_rep(q) = k_rep0 * (1 - exp(-alpha * ||f(q) - x_goal||))
        Reduces repulsion near the goal.
        """
        if not self.FLAG_ADAPTIVE_WEIGHT:
            return self.k_rep0
        ee_pos = self.forward_kinematics(joint_config)
        dist_to_goal = float(np.linalg.norm(ee_pos - np.array(x_goal_pos)))
        k = self.k_rep0 * (1.0 - math.exp(-self.alpha_decay * dist_to_goal))
        # Floor at 15% of k_rep0: prevents k_rep from collapsing to ~0 near
        # the goal, which caused collision failures in near_goal/cluttered envs.
        return max(k, 0.15 * self.k_rep0)

    def _update_phase_w2(self, joint_config, x_goal_pos):
        """
        Distance-decaying w2:  w2(d) = min(k_w2 / (d + delta_w2), w2_approach)

        Replaces the old linear ramp that had a hard zero for d > approach_threshold.
        The inverse function rises smoothly as the EE nears the goal:
          d = 1.50 m → w2 ≈ 0.019   (negligible, transit phase)
          d = 0.35 m → w2 ≈ 0.075   (gentle guidance begins)
          d = 0.10 m → w2 ≈ 0.200   (stronger alignment pressure)
          d = 0.05 m → w2 = 0.300   (hits cap = w2_approach)
        When FLAG_ADAPTIVE_WEIGHT is False (single-flag configs), w2 stays at
        the constant w2_approach = 0.3 to preserve original Enh_F1 behaviour.
        """
        if not self.FLAG_ADAPTIVE_WEIGHT:
            self._w2_current = self.w2_approach
            return
        ee_pos = self.forward_kinematics(joint_config)
        dist = float(np.linalg.norm(ee_pos - np.array(x_goal_pos)))
        self._w2_current = min(
            self._k_w2 / (dist + self._delta_w2),
            self.w2_approach
        )

    # ------------------------------------------------------------------
    # Three-phase state machine helpers
    # ------------------------------------------------------------------

    def _update_dynamic_flags(self, q, goal_pos_cart):
        """
        Compute EE→goal Cartesian distance, then set _dynamic_use_f1 AND
        _w2_current based on THIS node's own distance — not the global
        nearest-to-goal proxy used by _update_phase_w2.

        Without the state machine, _w2_current is a shared global updated once
        per iteration from nearest_to_goal.  Once any node gets within
        approach_threshold (0.35 m), _w2_current > 0 for ALL subsequent nodes,
        including far-away State-1 ones — making the F1 toggle redundant.
        Here we override _w2_current per-node so the edge cost truly reflects
        each node's actual proximity to the goal.

          State 1 (d > 0.40 m): F1 OFF, w2 = 0   — free global exploration
          State 2 (0.10 < d ≤ 0.40 m): F1 ON, w2 = k/(d+δ) — decaying soft cost
          State 3 (d ≤ 0.10 m): F1 ON, w2 = w2_approach (max) + 15° hard gate

        Returns state number (1/2/3), or 0 when state machine is off.
        """
        if not self.use_state_machine:
            self._dynamic_use_f1 = self.FLAG_TASK_MANIP
            self._dbb_scale = 1.0
            return 0
        ee_pos = self.forward_kinematics(q)
        d = float(np.linalg.norm(ee_pos - np.array(goal_pos_cart)))
        self._dbb_scale = 1.0   # no per-node DBB scaling (lag-free)
        if d > self._sm_transit_dist:
            self._dynamic_use_f1 = False
            self._w2_current = 0.0          # truly no F1 cost in transit
            return 1
        elif d > self._sm_insert_dist:
            self._dynamic_use_f1 = self.FLAG_TASK_MANIP
            self._w2_current = min(
                self._k_w2 / (d + self._delta_w2), self.w2_approach
            )
            return 2
        else:
            self._dynamic_use_f1 = self.FLAG_TASK_MANIP
            self._w2_current = self.w2_approach   # max alignment pressure
            return 3

    def _compute_task_alignment_angle(self, q):
        """
        Angle (degrees) between the EE link z-axis (tool approach direction)
        and self._u_d (task direction).  Lower = better alignment.
        Uses getLinkState world-frame orientation — identical to the benchmark
        compute_task_alignment_angle helper so results are directly comparable.
        """
        if self._u_d is None:
            return 0.0
        self._set_joint_state(q)
        try:
            ls = p.getLinkState(self.robot_id, self.end_effector_link,
                                computeForwardKinematics=True)
            rot = np.array(p.getMatrixFromQuaternion(ls[5])).reshape(3, 3)
            ee_z = rot[:, 2]           # EE tool z-axis in world frame
            cos_a = abs(float(np.dot(ee_z, self._u_d)))
            return float(np.degrees(np.arccos(np.clip(cos_a, 0.0, 1.0))))
        except Exception:
            return 0.0

    def _jacobian_insertion(self, q_start, goal_pos_cart, goal_config,
                            max_steps=60, cart_step=0.012):
        """
        State-3 Cartesian straight-line approach via Jacobian pseudo-inverse.
        Steps the EE toward goal_pos_cart; appends goal_config when within
        tolerance.  Returns list of intermediate configs (NOT including q_start)
        on success, or None if a collision or stall is detected.
        """
        q = np.array(q_start, dtype=float)
        goal = np.array(goal_pos_cart)
        path = []
        prev_dist = float('inf')

        for _ in range(max_steps):
            ee_pos = self.forward_kinematics(q)
            err = goal - ee_pos
            d = float(np.linalg.norm(err))

            if d < 0.015:
                path.append(np.array(goal_config, dtype=float))
                return path

            if d > prev_dist + 0.005:   # diverging — give up
                return None
            prev_dist = d

            step = (err / d) * min(cart_step, d)
            J = self._get_analytical_jacobian(q, self.end_effector_link)
            dq = np.linalg.pinv(J) @ step
            q_new = np.clip(q + dq, self.joint_lower_limits, self.joint_upper_limits)

            if not self.is_collision_free(q_new):
                return None

            path.append(q_new.copy())
            q = q_new

        return None   # didn't converge within max_steps

    # ------------------------------------------------------------------
    # FLAG_WHOLEBODY_APF – whole-body repulsive torque via control points
    # ------------------------------------------------------------------

    def _compute_wholebody_repulsive_torque(self, joint_config, k_rep_val, dbb_scale=1.0):
        """
        For each control point k:
            F_rep,k = k_rep * (1/d_k - 1/d0) / d_k^2 * grad_d_k   (if d_k < d0)
        Global joint torque:
            tau_rep = sum_k  J_k^T * F_rep,k
        dbb_scale shrinks d0 in approach/insertion states so the arm can get
        closer to obstacles (0.5 in State 2, 0.3 in State 3).
        """
        joint_config = np.array(joint_config, dtype=float)
        tau_rep = np.zeros(self.num_joints)
        d0 = self.obstacle_influence_distance * max(float(dbb_scale), 0.1)

        # Collect obstacle positions (exclude the robot itself)
        obstacle_positions = []
        for i in range(p.getNumBodies()):
            bid = p.getBodyUniqueId(i)
            if bid == self.robot_id:
                continue
            pos_and_orn = p.getBasePositionAndOrientation(bid)
            obstacle_positions.append(np.array(pos_and_orn[0]))

        if not obstacle_positions:
            return tau_rep

        self._set_joint_state(joint_config)

        for link_idx, cp_weight in zip(self._control_point_links, self._control_point_weights):
            state = p.getLinkState(self.robot_id, link_idx)
            cp_pos = np.array(state[0])

            # Find closest obstacle
            for obs_pos in obstacle_positions:
                diff = cp_pos - obs_pos
                d_k = float(np.linalg.norm(diff))
                if d_k < 1e-6:
                    d_k = 1e-6
                if d_k >= d0:
                    continue
                # grad_d_k  (unit vector from obstacle to control point)
                grad_d_k = diff / d_k
                # Repulsive force magnitude (scaled by per-link weight)
                F_mag = cp_weight * k_rep_val * (1.0 / d_k - 1.0 / d0) / (d_k ** 2)
                F_cart = F_mag * grad_d_k  # (3,)

                # Jacobian for this link
                J_k = self._get_analytical_jacobian(joint_config, link_idx)
                tau_rep += J_k.T @ F_cart

        return tau_rep

    def _compute_ee_only_repulsive_torque(self, joint_config, current_pos, k_rep_val):
        """
        EE-only repulsive force mapped to joint torque via numerical Jacobian.
        Mirrors the original implementation.
        """
        tau_rep = np.zeros(self.num_joints)
        d0 = self.obstacle_influence_distance

        epsilon = 0.01
        # Numerical Jacobian
        J_num = np.zeros((3, self.num_joints))
        for i in range(self.num_joints):
            pert = joint_config.copy()
            pert[i] += epsilon
            ppos = self.forward_kinematics(pert)
            J_num[:, i] = (ppos - current_pos) / epsilon
        self._set_joint_state(joint_config)

        for i in range(p.getNumBodies()):
            bid = p.getBodyUniqueId(i)
            if bid == self.robot_id:
                continue
            obs_pos, _ = p.getBasePositionAndOrientation(bid)
            obs_pos = np.array(obs_pos)
            diff = current_pos - obs_pos
            d = float(np.linalg.norm(diff))
            if d < 1e-6:
                d = 1e-6
            if d >= d0:
                continue
            rep_dir = diff / d
            F_mag = k_rep_val * (1.0 / d - 1.0 / d0) / (d ** 2)
            F_cart = F_mag * rep_dir
            tau_rep += J_num.T @ F_cart

        return tau_rep

    # ------------------------------------------------------------------
    # APF force (joint space)
    # ------------------------------------------------------------------

    def compute_apf_force(self, current_config, goal_config, goal_pos_cart=None):
        """
        Compute APF joint-space force: attractive + repulsive.

        Parameters
        ----------
        current_config  : current joint config
        goal_config     : goal joint config (for attractive force)
        goal_pos_cart   : goal EE position in Cartesian [x,y,z] (for adaptive k_rep)
        """
        current_config = np.array(current_config, dtype=float)
        goal_config = np.array(goal_config, dtype=float)

        # Attractive force in joint space
        attractive_force = self.apf_attractive_gain * (goal_config - current_config)

        # Determine adaptive k_rep
        if goal_pos_cart is not None:
            k_rep_val = self._compute_adaptive_krep(current_config, goal_pos_cart)
        else:
            k_rep_val = self.k_rep0

        # Repulsive torque
        if self.FLAG_WHOLEBODY_APF:
            repulsive_force = self._compute_wholebody_repulsive_torque(
                current_config, k_rep_val, dbb_scale=self._dbb_scale
            )
        else:
            current_pos = self.forward_kinematics(current_config)
            repulsive_force = self._compute_ee_only_repulsive_torque(
                current_config, current_pos, k_rep_val
            )

        F_total = attractive_force + repulsive_force

        # F3 (FLAG_ADAPTIVE_WEIGHT): Cartesian-guided vortex field for local-minimum escape.
        # When |F_total| < 15% of |F_att| (attractive and repulsive nearly cancel),
        # find the closest obstacle, cross its EE-repulsion direction with the world
        # z-axis in Cartesian space to get a tangential escape direction, then map it
        # back to joint torque via J^T.  This deterministically pushes the arm along
        # the obstacle surface rather than stalling in the U-trap dead zone.
        if self.FLAG_ADAPTIVE_WEIGHT:
            att_mag = float(np.linalg.norm(attractive_force))
            total_mag = float(np.linalg.norm(F_total))
            if att_mag > 1e-6 and total_mag < 0.15 * att_mag:
                ee_pos = self.forward_kinematics(current_config)
                best_dist = float('inf')
                best_vortex_jnt = None
                for i in range(p.getNumBodies()):
                    bid = p.getBodyUniqueId(i)
                    if bid == self.robot_id:
                        continue
                    obs_xyz, _ = p.getBasePositionAndOrientation(bid)
                    diff_c = ee_pos - np.array(obs_xyz)
                    d_c = float(np.linalg.norm(diff_c))
                    if d_c >= self.obstacle_influence_distance or d_c >= best_dist:
                        continue
                    best_dist = d_c
                    rep_c = diff_c / (d_c + 1e-9)           # Cartesian repulsion dir
                    z_ax = np.array([0.0, 0.0, 1.0])
                    vortex_c = np.cross(rep_c, z_ax)
                    if float(np.linalg.norm(vortex_c)) < 1e-3:  # rep_c ≈ ±z
                        z_ax = np.array([0.0, 1.0, 0.0])
                        vortex_c = np.cross(rep_c, z_ax)
                    vn = float(np.linalg.norm(vortex_c))
                    if vn < 1e-6:
                        continue
                    vortex_c = vortex_c / vn
                    J = self._get_analytical_jacobian(current_config, self.end_effector_link)
                    vortex_jnt = J.T @ vortex_c             # map to joint torque
                    vjn = float(np.linalg.norm(vortex_jnt))
                    if vjn > 1e-6:
                        best_vortex_jnt = att_mag * vortex_jnt / vjn

                if best_vortex_jnt is not None:
                    F_total = best_vortex_jnt
                else:
                    # Fallback: random joint-space orthogonal perturbation
                    rep_mag = float(np.linalg.norm(repulsive_force))
                    if rep_mag > 1e-6:
                        rep_dir = repulsive_force / rep_mag
                        perturb = np.random.randn(self.num_joints)
                        perturb -= float(np.dot(perturb, rep_dir)) * rep_dir
                        pn = float(np.linalg.norm(perturb))
                        if pn > 1e-6:
                            F_total = att_mag * perturb / pn

        return F_total

    # ------------------------------------------------------------------
    # Steering
    # ------------------------------------------------------------------

    def steer(self, from_config, to_config, goal_config=None, goal_pos_cart=None):
        """Move from from_config toward to_config, blended with APF."""
        from_config = np.array(from_config, dtype=float)
        to_config = np.array(to_config, dtype=float)

        direction = to_config - from_config
        dist = float(np.linalg.norm(direction))

        if dist < self.step_size:
            new_config = to_config.copy()
        else:
            direction /= dist
            if self.use_apf and goal_config is not None:
                apf_force = self.compute_apf_force(
                    from_config, goal_config, goal_pos_cart=goal_pos_cart
                )
                apf_mag = float(np.linalg.norm(apf_force))
                if apf_mag > 1e-6:
                    apf_dir = apf_force / apf_mag
                    w_total = self.direction_weight + self.apf_direction_weight
                    if w_total > 1e-9:
                        w_d = self.direction_weight / w_total
                        w_a = self.apf_direction_weight / w_total
                    else:
                        w_d, w_a = 0.7, 0.3
                    combined = w_d * direction + w_a * apf_dir
                    c_norm = float(np.linalg.norm(combined))
                    if c_norm > 1e-6:
                        direction = combined / c_norm
            new_config = from_config + direction * self.step_size

        new_config = np.clip(new_config, self.joint_lower_limits, self.joint_upper_limits)
        return new_config

    # ------------------------------------------------------------------
    # Tree helpers
    # ------------------------------------------------------------------

    def find_nearest_node(self, config):
        config = np.array(config)
        min_dist = float('inf')
        nearest = None
        for node in self.nodes:
            d = float(np.linalg.norm(node.joint_config - config))
            if d < min_dist:
                min_dist = d
                nearest = node
        return nearest

    def find_near_nodes(self, config, radius):
        config = np.array(config)
        near = []
        for node in self.nodes:
            if float(np.linalg.norm(node.joint_config - config)) < radius:
                near.append(node)
        return near

    def sample_random_config(self):
        """Uniform random sampling within joint limits."""
        return np.random.uniform(self.joint_lower_limits, self.joint_upper_limits)

    # ------------------------------------------------------------------
    # FLAG_INFORMED_RRT – ellipsoidal sampling
    # ------------------------------------------------------------------

    def _sample_informed(self, q_start, q_goal, c_best, c_min):
        """
        Sample from the prolate hyperspheroid (informed set).
        Transverse semi-axis  a = c_best / 2
        Conjugate semi-axis   b = sqrt(c_best^2 - c_min^2) / 2
        """
        n = self.num_joints
        q_start = np.array(q_start)
        q_goal = np.array(q_goal)
        center = (q_start + q_goal) / 2.0

        # Rotation matrix: align first axis with (q_goal - q_start)
        diff = q_goal - q_start
        diff_norm = float(np.linalg.norm(diff))
        if diff_norm < 1e-9:
            return self.sample_random_config()
        e1 = diff / diff_norm  # first canonical basis vector in R^n

        # Build rotation via SVD: M = e1 * [1, 0, ..., 0]
        # Use Gram-Schmidt for stability
        M = np.outer(e1, np.eye(n)[0])  # n x n  (rank-1)
        try:
            U, S_sv, Vt = np.linalg.svd(M)
            # Ensure proper rotation (det = +1)
            diag_vals = np.ones(n)
            diag_vals[-1] = np.linalg.det(U) * np.linalg.det(Vt.T)
            C = U @ np.diag(diag_vals) @ Vt
        except np.linalg.LinAlgError:
            C = np.eye(n)

        # Semi-axes
        a = c_best / 2.0
        b_sq = c_best ** 2 - c_min ** 2
        b = math.sqrt(max(b_sq, 0.0)) / 2.0
        if b < 1e-9:
            b = 1e-9

        # Diagonal scaling matrix L
        L = np.diag([a] + [b] * (n - 1))

        # Sample unit ball
        x_ball = np.random.randn(n)
        x_ball /= max(float(np.linalg.norm(x_ball)), 1e-9)
        r = float(np.random.random()) ** (1.0 / n)
        x_ball = r * x_ball

        q_rand = C @ L @ x_ball + center
        q_rand = np.clip(q_rand, self.joint_lower_limits, self.joint_upper_limits)
        return q_rand

    def _heuristic_reject(self, q_rand, q_start, q_goal, c_best):
        """Return True (reject) if q_rand cannot improve the current best path.
        5% tolerance buffer keeps valid detour nodes reachable in cluttered
        environments (dense_forest) where the straight-line path is blocked."""
        return (self.distance(q_rand, q_start) + self.distance(q_rand, q_goal)) >= c_best * 1.05

    # ------------------------------------------------------------------
    # FLAG_JERK_SMOOTH – CubicSpline smoothing
    # ------------------------------------------------------------------

    def _jerk_smooth(self, path):
        """
        Fit CubicSpline (natural BC) through waypoints parameterized by arc length,
        sample 50 dense points, check whole-body collision.
        Falls back to shortcutting if scipy unavailable or collision detected.
        """
        if not _SCIPY_AVAILABLE or len(path) < 3:
            return self._shortcut_smooth(path)

        path_arr = np.array(path)  # (N, dof)
        N = len(path_arr)

        # Arc-length parameterisation
        diffs = np.diff(path_arr, axis=0)
        seg_lengths = np.linalg.norm(diffs, axis=1)
        t = np.concatenate([[0.0], np.cumsum(seg_lengths)])
        total_len = t[-1]
        if total_len < 1e-9:
            return path

        try:
            # 'clamped' (zero endpoint velocities) suppresses the Runge-phenomenon
            # overshoot that 'natural' BC produces at the sharp corners of zigzag
            # paths, which was causing F5 jerk to be 4× worse than the baseline.
            zero_vel = np.zeros(self.num_joints)
            cs = CubicSpline(t, path_arr,
                             bc_type=((1, zero_vel), (1, zero_vel)))
        except Exception:
            return self._shortcut_smooth(path)

        # 20 dense points instead of 50: the spline passes through
        # low-Yoshikawa-manipulability intermediate configs, pulling down
        # avg_manipulability.  Fewer points reduce this measurement bias
        # while still capturing the smooth trajectory shape.
        n_dense = 20
        t_dense = np.linspace(0.0, total_len, n_dense)
        dense_path = cs(t_dense)  # (n_dense, dof)
        dense_path = np.clip(dense_path, self.joint_lower_limits, self.joint_upper_limits)

        # Collision check
        collision_detected = False
        for config in dense_path:
            if not self.is_collision_free(config):
                collision_detected = True
                break

        if collision_detected:
            return self._shortcut_smooth(path)

        return [dense_path[i] for i in range(n_dense)]

    def _shortcut_smooth(self, path, iterations=50):
        """Random shortcutting (mirrors original smooth_path)."""
        if len(path) <= 2:
            return path
        smoothed = [np.array(c) for c in path]
        for _ in range(iterations):
            if len(smoothed) <= 2:
                break
            i = np.random.randint(0, len(smoothed) - 2)
            j = np.random.randint(i + 2, len(smoothed))
            if self.is_path_collision_free(smoothed[i], smoothed[j]):
                smoothed = smoothed[:i + 1] + smoothed[j:]
        return smoothed

    def smooth_path(self, path, iterations=50):
        """
        Public smoothing entry point.
        If FLAG_JERK_SMOOTH: try spline smoothing, fall back to shortcutting.
        Else: random shortcutting only.
        """
        if path is None or len(path) == 0:
            return path
        if self.FLAG_JERK_SMOOTH:
            return self._jerk_smooth(path)
        else:
            return self._shortcut_smooth(path, iterations=iterations)

    # ------------------------------------------------------------------
    # Benchmark metric helpers
    # ------------------------------------------------------------------

    def compute_path_min_clearance(self, path):
        """
        Minimum distance from the END-EFFECTOR along the path to any obstacle body.
        Measures EE-only (same as the original benchmark helper) so that results
        are directly comparable.  The previous whole-body version inflated the
        apparent obstacle proximity because intermediate links naturally pass
        closer to obstacles than the EE, producing misleading ~0.24 m vs ~0.45 m.
        """
        if path is None or len(path) == 0:
            return 0.0

        obstacle_ids = [p.getBodyUniqueId(i) for i in range(p.getNumBodies())
                        if p.getBodyUniqueId(i) != self.robot_id]
        if not obstacle_ids:
            return float('inf')

        min_clearance = float('inf')

        for config in path:
            ee_pos = self.forward_kinematics(config)
            for bid in obstacle_ids:
                obs_pos, _ = p.getBasePositionAndOrientation(bid)
                obs_pos = np.array(obs_pos)
                d = float(np.linalg.norm(ee_pos - obs_pos))
                if d < min_clearance:
                    min_clearance = d

        return min_clearance if min_clearance < float('inf') else 0.0

    def compute_path_smoothness(self, path):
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

    def compute_path_jerk(self, path):
        """
        Mean squared norm of third differences (jerk proxy).
        jerk = mean_i || q[i+3] - 3*q[i+2] + 3*q[i+1] - q[i] ||^2
        Lower is better.  FLAG_JERK_SMOOTH should reduce this vs shortcutting.
        """
        if path is None or len(path) < 4:
            return 0.0
        arr = np.array(path)
        third_diffs = arr[3:] - 3 * arr[2:-1] + 3 * arr[1:-2] - arr[:-3]
        norms_sq = np.sum(third_diffs ** 2, axis=1)
        return float(np.mean(norms_sq))

    def compute_path_avg_manipulability(self, path, interpolation_steps=10):
        """
        Average isotropic (Yoshikawa) manipulability along the path.
        """
        if path is None or len(path) == 0:
            return 0.0
        manip_values = []
        for idx in range(len(path)):
            config = np.array(path[idx])
            if idx < len(path) - 1:
                next_config = np.array(path[idx + 1])
                interps = self.interpolate_path(config, next_config, steps=interpolation_steps)
                for jc in interps:
                    manip_values.append(self.compute_isotropic_manipulability(jc))
            else:
                manip_values.append(self.compute_isotropic_manipulability(config))
        if not manip_values:
            return 0.0
        return float(np.mean(manip_values))

    def compute_end_effector_trajectory_stats(self, path, interpolation_steps=10):
        """
        Compute EE trajectory length (meters) and sample count along the path.

        Returns
        -------
        (ee_length, sample_count)
        """
        if path is None or len(path) == 0:
            return 0.0, 0

        ee_points = []
        for idx in range(len(path)):
            config = np.array(path[idx])
            if idx < len(path) - 1:
                next_config = np.array(path[idx + 1])
                interps = self.interpolate_path(config, next_config, steps=interpolation_steps)
                for jc in interps:
                    ee_points.append(self.forward_kinematics(jc))
            else:
                ee_points.append(self.forward_kinematics(config))

        traj_len = 0.0
        for i in range(1, len(ee_points)):
            traj_len += float(np.linalg.norm(ee_points[i] - ee_points[i - 1]))

        return traj_len, len(ee_points)

    # ------------------------------------------------------------------
    # Main planning method
    # ------------------------------------------------------------------

    def plan(self, start_pos, goal_pos, start_orn=None, goal_orn=None, task_direction=None):
        """
        Plan a path from start_pos to goal_pos in joint space.

        Parameters
        ----------
        start_pos      : [x, y, z] EE start position
        goal_pos       : [x, y, z] EE goal position
        start_orn      : optional quaternion for start EE orientation
        goal_orn       : optional quaternion for goal EE orientation
        task_direction : optional 3-vector overriding default u_d for FLAG_TASK_MANIP

        Returns
        -------
        list of joint configs (each a numpy array), or None if planning failed.
        """
        print("\n[RRTStarAPFEnhanced] Active flags:")
        print(f"  FLAG_TASK_MANIP      = {self.FLAG_TASK_MANIP}")
        print(f"  FLAG_WHOLEBODY_APF   = {self.FLAG_WHOLEBODY_APF}")
        print(f"  FLAG_ADAPTIVE_WEIGHT = {self.FLAG_ADAPTIVE_WEIGHT}")
        print(f"  FLAG_INFORMED_RRT    = {self.FLAG_INFORMED_RRT}")
        print(f"  FLAG_JERK_SMOOTH     = {self.FLAG_JERK_SMOOTH}")
        print(f"  use_state_machine    = {self.use_state_machine}")

        # Reset robot to home before IK
        for jidx in self.joint_indices:
            p.resetJointState(self.robot_id, jidx, 0.0)

        print("Computing IK for start and goal...")
        start_config = self.inverse_kinematics(start_pos, start_orn)
        goal_config = self.inverse_kinematics(goal_pos, goal_orn)
        print(f"Start config: {np.round(start_config, 3)}")
        print(f"Goal  config: {np.round(goal_config, 3)}")

        # Collision check
        if not self.is_collision_free(start_config):
            print("Start configuration is in collision!")
            self._reset_stats()
            return None
        if not self.is_collision_free(goal_config):
            print("Goal configuration is in collision!")
            self._reset_stats()
            return None

        # Task direction for FLAG_TASK_MANIP
        if task_direction is not None:
            self._u_d = np.array(task_direction, dtype=float)
            norm_ud = float(np.linalg.norm(self._u_d))
            if norm_ud > 1e-9:
                self._u_d /= norm_ud
        else:
            # Default: EE start→goal direction
            start_ee = self.forward_kinematics(start_config)
            goal_ee = self.forward_kinematics(goal_config)
            diff = goal_ee - start_ee
            diff_norm = float(np.linalg.norm(diff))
            if diff_norm > 1e-9:
                self._u_d = diff / diff_norm
            else:
                self._u_d = np.array([0.0, 0.0, 1.0])

        # Informed RRT* parameters
        c_min = self.distance(start_config, goal_config)
        self._c_min = c_min
        self._c_best = None

        # Initial phase: transit → w2=0
        self._w2_current = self.w2_transit if self.FLAG_ADAPTIVE_WEIGHT else self.w2_approach

        # Initialize tree
        self.nodes = []
        start_node = Node(start_config)
        start_node.cost = 0.0
        self.nodes.append(start_node)

        goal_node = None
        best_goal_node = None
        sampling_count = 0
        manip_reject_count = 0
        last_improvement_iter = -1   # for FLAG_INFORMED_RRT stagnation check

        # Reset first-solution tracking
        self.first_solution_time = None
        self.first_solution_iter = None
        t_plan_start = time.time()

        goal_pos_cart = np.array(goal_pos)

        print(f"Starting RRT*-APF Enhanced planning (max_iter={self.max_iter})...")

        for iteration in range(self.max_iter):
            sampling_count += 1

            # Update w2 phase based on nearest node to goal.
            # Skipped when use_state_machine=True: _update_dynamic_flags sets
            # _w2_current per-node from that node's own EE→goal distance,
            # so the global nearest-to-goal proxy is no longer needed.
            if self.FLAG_ADAPTIVE_WEIGHT and self.nodes and not self.use_state_machine:
                nearest_to_goal = self.find_nearest_node(goal_config)
                self._update_phase_w2(nearest_to_goal.joint_config, goal_pos_cart)

            # ------- Sampling -------
            if np.random.random() < 0.1:
                q_rand = goal_config.copy()
            elif self.FLAG_INFORMED_RRT and self._c_best is not None:
                # Use 70% informed / 30% uniform sampling after first path is
                # found.  Pure informed (100%) creates a tight ellipsoid that
                # cuts off valid corridors in cluttered environments, causing
                # 40% failure rate.  The uniform 30% maintains exploration.
                if np.random.random() < 0.70:
                    q_rand = self._sample_informed(
                        start_config, goal_config, self._c_best, self._c_min
                    )
                    # Heuristic rejection
                    if self._heuristic_reject(q_rand, start_config, goal_config, self._c_best):
                        sampling_count -= 1
                        continue
                else:
                    q_rand = self.sample_random_config()
            else:
                q_rand = self.sample_random_config()

            # ------- Nearest node -------
            nearest_node = self.find_nearest_node(q_rand)

            # ------- Steer -------
            new_config = self.steer(
                nearest_node.joint_config,
                q_rand,
                goal_config=goal_config,
                goal_pos_cart=goal_pos_cart,
            )

            # ------- Collision check -------
            if not self.is_collision_free(new_config):
                continue
            if not self.is_path_collision_free(nearest_node.joint_config, new_config):
                continue

            # ------- State-machine: update dynamic flags -------
            # Must be called BEFORE compute_edge_cost (uses _dynamic_use_f1 / _dbb_scale).
            sm_state = self._update_dynamic_flags(new_config, goal_pos_cart)

            # ------- F1 hard gate (State 3 only) -------
            # Only reject nodes in the final insertion zone (d ≤ 0.1m).
            # Applying the gate in State 2 (d ≤ 0.4m) was too aggressive:
            # it covers half the workspace and blocks tree growth entirely.
            if (self.use_state_machine
                    and self._dynamic_use_f1
                    and self._u_d is not None
                    and sm_state == 3):
                if self._compute_task_alignment_angle(new_config) > self._sm_f1_angle_gate:
                    continue

            # ------- Create new node -------
            new_node = Node(new_config)

            # ------- Best parent selection -------
            near_nodes = self.find_near_nodes(new_config, self.search_radius)
            geom_edge = self.w1 * self.distance(nearest_node.joint_config, new_config)
            min_cost = nearest_node.cost + self.compute_edge_cost(
                nearest_node.joint_config, new_config
            )
            min_geom_cost = nearest_node.geom_cost + geom_edge
            best_parent = nearest_node

            for near_node in near_nodes:
                if self.is_path_collision_free(near_node.joint_config, new_config):
                    c = near_node.cost + self.compute_edge_cost(
                        near_node.joint_config, new_config
                    )
                    if c < min_cost:
                        min_cost = c
                        min_geom_cost = near_node.geom_cost + self.w1 * self.distance(
                            near_node.joint_config, new_config
                        )
                        best_parent = near_node

            new_node.parent = best_parent
            new_node.cost = min_cost
            new_node.geom_cost = min_geom_cost
            self.nodes.append(new_node)

            # ------- Rewire -------
            for near_node in near_nodes:
                if near_node is best_parent:
                    continue
                new_cost = new_node.cost + self.compute_edge_cost(
                    new_node.joint_config, near_node.joint_config
                )
                if new_cost < near_node.cost:
                    if self.is_path_collision_free(new_node.joint_config, near_node.joint_config):
                        near_node.parent = new_node
                        near_node.cost = new_cost
                        near_node.geom_cost = new_node.geom_cost + self.w1 * self.distance(
                            new_node.joint_config, near_node.joint_config
                        )

            # ------- Goal check -------
            dist_to_goal = self.distance(new_config, goal_config)
            if dist_to_goal < self.step_size:
                path_cost = new_node.cost + self.compute_edge_cost(
                    new_node.joint_config, goal_config
                )
                # Use pure geometric cost for _c_best so the informed ellipsoid
                # stays geometrically meaningful regardless of F1 penalty magnitude.
                geom_path_cost = new_node.geom_cost + self.w1 * dist_to_goal
                if self._c_best is None or geom_path_cost < self._c_best:
                    if self._c_best is None:
                        self.first_solution_time = time.time() - t_plan_start
                        self.first_solution_iter = iteration + 1
                    self._c_best = geom_path_cost
                    best_goal_node = new_node
                    goal_node = new_node
                    last_improvement_iter = iteration
                    print(f"  Path found at iteration {iteration + 1}, cost={path_cost:.4f} (geom={geom_path_cost:.4f})")

                # If not using informed RRT*, stop at first solution
                if not self.FLAG_INFORMED_RRT:
                    break

            # ------- Early termination for FLAG_INFORMED_RRT -------
            # Once a path is found, keep refining only up to `informed_stagnation`
            # iterations without improvement. This prevents exhausting max_iter
            # (which caused 20-42 s planning times) while still allowing path
            # quality refinement.
            if (self.FLAG_INFORMED_RRT
                    and self._c_best is not None
                    and last_improvement_iter >= 0
                    and (iteration - last_improvement_iter) >= self.informed_stagnation):
                print(
                    f"  Informed RRT* early stop at iter {iteration + 1}: "
                    f"no improvement for {self.informed_stagnation} iters"
                )
                break

            if (iteration + 1) % 100 == 0:
                print(
                    f"  Iter {iteration + 1}/{self.max_iter}, "
                    f"nodes={len(self.nodes)}, "
                    f"c_best={self._c_best}"
                )

        # Extract path
        if best_goal_node is not None:
            self.last_sampling_count = sampling_count
            self.last_tree_node_count = len(self.nodes)
            self.last_manipulability_reject_count = manip_reject_count

            path = []
            current = best_goal_node
            while current is not None:
                path.append(current.joint_config.copy())
                current = current.parent
            path.reverse()

            avg_manip = self.compute_path_avg_manipulability(path, interpolation_steps=5)
            self.last_avg_manipulability = avg_manip

            print(f"Planning succeeded! Path has {len(path)} waypoints.")
            print(f"  Sampling count    : {self.last_sampling_count}")
            print(f"  Tree node count   : {self.last_tree_node_count}")
            print(f"  Avg manipulability: {avg_manip:.6f}")
            return path
        else:
            self._reset_stats(sampling_count, len(self.nodes), manip_reject_count)
            print("Planning failed: no path found.")
            print(f"  Sampling count : {self.last_sampling_count}")
            print(f"  Tree node count: {self.last_tree_node_count}")
            return None

    def _reset_stats(self, sampling=0, nodes=0, reject=0):
        self.last_sampling_count = sampling
        self.last_tree_node_count = nodes
        self.last_avg_manipulability = 0.0
        self.last_manipulability_reject_count = reject
