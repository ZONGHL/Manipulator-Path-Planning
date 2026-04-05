# ===============================
# 6-DOF机械臂 MPC + PyBullet
# ===============================
import casadi as ca
import numpy as np
import pybullet as p
import pybullet_data
import time
import os
import argparse

try:
    import imageio.v2 as imageio
except Exception:
    imageio = None


parser = argparse.ArgumentParser(description="6-DOF机械臂 MPC + PyBullet")
parser.add_argument("--gui", action="store_true", help="强制使用GUI")
parser.add_argument("--no-gui", action="store_true", help="强制无头模式")
parser.add_argument("--save-gif", type=str, default="mpc_rollout.gif", help="导出GIF路径（DIRECT模式下有效）")
parser.add_argument("--no-gif", action="store_true", help="禁用GIF导出")
parser.add_argument("--gif-stride", type=int, default=1, help="每隔多少步采样一帧，默认每步都采样")
parser.add_argument("--gif-hold", type=int, default=15, help="在结尾额外停留的帧数")
args = parser.parse_args()

# -------------------------------
# 仿真初始化
# -------------------------------
use_gui = bool((args.gui or os.environ.get("DISPLAY")) and (not args.no_gui))
if use_gui:
    cid = p.connect(p.GUI)
else:
    cid = p.connect(p.DIRECT)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.setGravity(0, 0, -9.81)
p.setRealTimeSimulation(0)

save_gif = (not use_gui) and (not args.no_gif) and (imageio is not None)
frames = []


def capture_frame():
    view_mat = p.computeViewMatrixFromYawPitchRoll(
        cameraTargetPosition=[0.18, -0.24, 0.32],
        distance=1.6,
        yaw=62,
        pitch=-28,
        roll=0,
        upAxisIndex=2,
    )
    proj_mat = p.computeProjectionMatrixFOV(
        fov=60,
        aspect=1.0,
        nearVal=0.01,
        farVal=3.0,
    )
    _, _, rgba, _, _ = p.getCameraImage(
        width=540,
        height=540,
        viewMatrix=view_mat,
        projectionMatrix=proj_mat,
        renderer=p.ER_TINY_RENDERER,
    )
    rgb = np.array(rgba, dtype=np.uint8)[:, :, :3]
    return rgb


if save_gif:
    frames.append(capture_frame())

plane = p.loadURDF("plane.urdf")
robot = p.loadURDF("kuka_iiwa/model.urdf", useFixedBase=True)

# 机械臂参数
joint_indices = []
for j in range(p.getNumJoints(robot)):
    jt = p.getJointInfo(robot, j)[2]
    if jt in (p.JOINT_REVOLUTE, p.JOINT_PRISMATIC):
        joint_indices.append(j)
n_joints = len(joint_indices)
dt = 0.05  # 控制周期
sim_steps = 200
ee_link_index = joint_indices[-1]
p.setTimeStep(dt)

init_q = np.array([0.0, 0.4, 0.0, -1.2, 0.0, 1.0, 0.0])[:n_joints]
for i, j in enumerate(joint_indices):
    p.resetJointState(robot, j, float(init_q[i]), 0.0)

for j in joint_indices:
    p.setJointMotorControl2(robot, j, p.VELOCITY_CONTROL, force=0.0)

# 抓取目标物体（可视化）
# 放在机械臂初始位姿后方，拉长抓取路径
target_pos = np.array([0.12, -0.52, 0.04])
target_radius = 0.035
target_col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[target_radius] * 3)
target_vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[target_radius] * 3, rgbaColor=[0.2, 0.8, 0.2, 1.0])
target_body = p.createMultiBody(
    baseMass=0.08,
    baseCollisionShapeIndex=target_col,
    baseVisualShapeIndex=target_vis,
    basePosition=target_pos.tolist(),
)
pregrasp_height = 0.22
grasp_clearance = 0.008
lift_height = 0.26
target_pregrasp_pos = target_pos + np.array([0.0, 0.0, pregrasp_height])
target_touch_pos = target_pos + np.array([0.0, 0.0, target_radius + grasp_clearance])
touch_threshold = 0.022

start_ee_pos = np.array(p.getLinkState(robot, ee_link_index, computeForwardKinematics=True)[0], dtype=float)
mid_xy = 0.5 * (start_ee_pos[:2] + target_pregrasp_pos[:2])
path_xy = target_pregrasp_pos[:2] - start_ee_pos[:2]
path_norm = float(np.linalg.norm(path_xy))
if path_norm < 1e-6:
    perp_xy = np.array([0.0, 1.0], dtype=float)
else:
    path_dir = path_xy / path_norm
    perp_xy = np.array([-path_dir[1], path_dir[0]], dtype=float)
obstacle_xy = mid_xy + 0.16 * perp_xy

# 障碍物（可视化 + 约束）
obs_radius = 0.09
obs_height = 0.72
obstacle_pos = np.array([obstacle_xy[0], obstacle_xy[1], obs_height / 2.0])
obs_col = p.createCollisionShape(p.GEOM_CYLINDER, radius=obs_radius, height=obs_height)
obs_vis = p.createVisualShape(p.GEOM_CYLINDER, radius=obs_radius, length=obs_height, rgbaColor=[0.85, 0.2, 0.2, 1.0])
obstacle_body = p.createMultiBody(
    baseMass=0.0,
    baseCollisionShapeIndex=obs_col,
    baseVisualShapeIndex=obs_vis,
    basePosition=obstacle_pos.tolist(),
)
obstacles = [obstacle_pos]
safety_margin = 0.05
obs_detect_expand = 0.32

# -------------------------------
# MPC 参数
# -------------------------------
N = 10  # 预测步长
nx = n_joints * 2  # q + dq
nu = n_joints

tau_max = 50.0
vel_max = 0.75
joint_lower = []
joint_upper = []
for j in joint_indices:
    info = p.getJointInfo(robot, j)
    lo, hi = info[8], info[9]
    if lo > hi:
        lo, hi = -np.pi, np.pi
    joint_lower.append(lo)
    joint_upper.append(hi)
joint_lower = np.array(joint_lower)
joint_upper = np.array(joint_upper)

# -------------------------------
# CasADi 符号变量
# -------------------------------
x = ca.MX.sym('x', nx)
u = ca.MX.sym('u', nu)
target_pos_ca = ca.DM(target_pregrasp_pos)
link_lengths = ca.DM([0.35, 0.25, 0.18])
base_height = 0.25

def fkine(q):
    """可微简化FK: 使用前三到四关节构造3D末端位置"""
    q1, q2, q3, q4 = q[0], q[1], q[2], q[3]
    r = (
        link_lengths[0] * ca.cos(q2)
        + link_lengths[1] * ca.cos(q2 + q3)
        + link_lengths[2] * ca.cos(q2 + q3 + q4)
    )
    x_ee = ca.cos(q1) * r
    y_ee = ca.sin(q1) * r
    z_ee = (
        base_height
        + link_lengths[0] * ca.sin(q2)
        + link_lengths[1] * ca.sin(q2 + q3)
        + link_lengths[2] * ca.sin(q2 + q3 + q4)
    )
    return ca.vertcat(x_ee, y_ee, z_ee)


def elbow_point(q):
    """简化中段控制点（近似肘部），用于扩大避障覆盖范围"""
    q1, q2, q3 = q[0], q[1], q[2]
    r_elbow = link_lengths[0] * ca.cos(q2) + 0.12 * ca.cos(q2 + q3)
    x_elbow = ca.cos(q1) * r_elbow
    y_elbow = ca.sin(q1) * r_elbow
    z_elbow = base_height + link_lengths[0] * ca.sin(q2) + 0.12 * ca.sin(q2 + q3)
    return ca.vertcat(x_elbow, y_elbow, z_elbow)

def dynamics(x, u):
    q = x[:n_joints]
    dq_next = u  # 速度控制模型
    q_next = q + dt * dq_next
    return ca.vertcat(q_next, dq_next)

# -------------------------------
# 构建 MPC 优化问题
# -------------------------------
u_seq = ca.MX.sym('U', nu, N)
x0_param = ca.MX.sym('X0', nx)
cost = 0
constraints = []

obs_safe = obs_radius + safety_margin + obs_detect_expand
obs_safe_elbow = obs_safe + 0.08
w_obs = 30.0
w_joint_soft = 30.0
w_u = 0.10
w_du = 0.45

collision_check_dist = 0.42
collision_guard_dist = 0.12
collision_release_dist = 0.18
collision_recover_gain_xy = 0.45
collision_recover_vz = 0.18
jac_damping = 1e-3
blend_width = 0.08

xk = x0_param
u_prev = ca.MX.zeros(nu, 1)
for k in range(N):
    uk = u_seq[:, k]
    xk_next = dynamics(xk, uk)
    
    # 成本函数：末端距离目标 + 控制代价
    q_next = xk_next[:n_joints]
    ee_pos = fkine(q_next)
    elbow_pos = elbow_point(q_next)
    cost += 20.0 * ca.sumsqr(ee_pos - target_pos_ca) + w_u * ca.sumsqr(uk) + w_du * ca.sumsqr(uk - u_prev)
    
    # 避障：末端+肘部硬约束 + 软惩罚
    for obs in obstacles:
        obs_dm = ca.DM(obs)
        dist_ee = ca.norm_2(ee_pos - obs_dm)
        dist_elbow = ca.norm_2(elbow_pos - obs_dm)

        obs_violation_ee = ca.fmax(0, obs_safe - dist_ee)
        obs_violation_elbow = ca.fmax(0, obs_safe_elbow - dist_elbow)
        cost += w_obs * (obs_violation_ee * obs_violation_ee + 0.7 * obs_violation_elbow * obs_violation_elbow)

    # 关节限位软约束
    upper_violation = ca.fmax(0, q_next - ca.DM(joint_upper))
    lower_violation = ca.fmax(0, ca.DM(joint_lower) - q_next)
    cost += w_joint_soft * (ca.sumsqr(upper_violation) + ca.sumsqr(lower_violation))
    
    xk = xk_next
    u_prev = uk

# -------------------------------
# CasADi 求解器
# -------------------------------
opt_vars = ca.vec(u_seq)
if len(constraints) > 0:
    g = ca.vertcat(*constraints)
else:
    g = ca.MX.zeros(0, 1)
nlp = {'x': opt_vars, 'p': x0_param, 'f': cost, 'g': g}
solver = ca.nlpsol('solver', 'ipopt', nlp, {
    'ipopt.print_level': 0,
    'ipopt.tol': 1e-4,
    'ipopt.constr_viol_tol': 1e-4,
    'ipopt.max_iter': 100,
    'print_time': 0
})


def min_dist_robot_obstacle():
    pts = p.getClosestPoints(robot, obstacle_body, distance=collision_check_dist)
    if len(pts) == 0:
        return np.inf
    return min(pt[8] for pt in pts)


def collision_avoid_override(q_vec, ee_pos):
    away_xy = np.array([ee_pos[0] - obstacle_pos[0], ee_pos[1] - obstacle_pos[1]], dtype=float)
    norm_xy = float(np.linalg.norm(away_xy))
    if norm_xy < 1e-6:
        away_dir = np.array([1.0, 0.0], dtype=float)
    else:
        away_dir = away_xy / norm_xy

    v_des = np.array([
        collision_recover_gain_xy * away_dir[0],
        collision_recover_gain_xy * away_dir[1],
        collision_recover_vz,
    ], dtype=float)

    jac = p.calculateJacobian(
        robot,
        ee_link_index,
        [0.0, 0.0, 0.0],
        q_vec.tolist(),
        [0.0] * n_joints,
        [0.0] * n_joints,
    )
    j_lin = np.array(jac[0], dtype=float)[:, :n_joints]
    jj_t = j_lin @ j_lin.T + jac_damping * np.eye(3)
    dq = j_lin.T @ np.linalg.solve(jj_t, v_des)
    return np.clip(dq, -0.65 * vel_max, 0.65 * vel_max)

# -------------------------------
# MPC 控制循环
# -------------------------------
joint_states = p.getJointStates(robot, joint_indices)
q0 = np.array([s[0] for s in joint_states])
dq0 = np.array([s[1] for s in joint_states])
x_curr = np.concatenate([q0, dq0]).astype(float)
u_guess = np.zeros((nu, N))
ee_traj_prev = None
touched = False
grasp_constraint = None
pregrasp_threshold = 0.035
min_mpc_steps = 20
phase1_end_step = sim_steps - 1
phase1_max_steps = min(sim_steps, 90)
min_obs_dist_all = np.inf
guard_active = False

for t in range(phase1_max_steps):
    # 求解 MPC
    lbx = [-vel_max] * (nu * N)
    ubx = [vel_max] * (nu * N)

    res = solver(
        x0=u_guess.flatten(order='F'),
        p=x_curr,
        lbx=lbx,
        ubx=ubx,
        lbg=[],
        ubg=[]
    )
    status = solver.stats().get('success', False)
    if not status:
        u0 = np.zeros(nu)
        u_opt = u_guess
        print(f"[WARN] MPC求解失败，step={t}，使用零力矩。")
    else:
        u_opt = np.array(res['x']).reshape((nu, N), order='F')
        u0 = u_opt[:, 0]
    
    # 应用控制
    dist_to_obs = min_dist_robot_obstacle()
    min_obs_dist_all = min(min_obs_dist_all, float(dist_to_obs))
    if guard_active:
        if dist_to_obs > collision_release_dist:
            guard_active = False
    else:
        if dist_to_obs < collision_guard_dist:
            guard_active = True

    if guard_active:
        ee_now_for_override = np.array(p.getLinkState(robot, ee_link_index, computeForwardKinematics=True)[0], dtype=float)
        u_guard = collision_avoid_override(x_curr[:n_joints], ee_now_for_override)
        if dist_to_obs <= collision_guard_dist:
            blend_alpha = 1.0
        elif dist_to_obs >= collision_release_dist:
            blend_alpha = 0.0
        else:
            blend_alpha = (collision_release_dist - dist_to_obs) / max(1e-6, (collision_release_dist - collision_guard_dist))
        blend_alpha = float(np.clip(blend_alpha, 0.0, 1.0))
        blend_alpha = blend_alpha ** 2
        u0 = (1.0 - blend_alpha) * u0 + blend_alpha * u_guard

    for i, j in enumerate(joint_indices):
        p.setJointMotorControl2(
            robot,
            j,
            p.VELOCITY_CONTROL,
            targetVelocity=float(u0[i]),
            force=200.0,
        )
    
    if use_gui:
        p.addUserDebugText("target", target_pos.tolist(), textColorRGB=[0.0, 1.0, 0.0], textSize=1.2, lifeTime=0.1)
        p.addUserDebugText("obstacle", obstacle_pos.tolist(), textColorRGB=[1.0, 0.0, 0.0], textSize=1.2, lifeTime=0.1)

    p.stepSimulation()
    min_obs_dist_all = min(min_obs_dist_all, float(min_dist_robot_obstacle()))
    if use_gui:
        time.sleep(dt)
    
    # 更新状态（模拟真实读传感器）
    joint_states = p.getJointStates(robot, joint_indices)
    q = np.array([s[0] for s in joint_states])
    dq = np.array([s[1] for s in joint_states])
    x_curr = np.concatenate([q, dq])
    u_guess = np.hstack([u_opt[:, 1:], u_opt[:, -1:]])

    ee_now = np.array(p.getLinkState(robot, ee_link_index, computeForwardKinematics=True)[0])
    ee_to_obj = float(np.linalg.norm(ee_now - target_touch_pos))
    ee_to_pregrasp = float(np.linalg.norm(ee_now - target_pregrasp_pos))
    if ee_to_obj <= touch_threshold:
        touched = True
    if ee_traj_prev is not None and use_gui:
        p.addUserDebugLine(ee_traj_prev.tolist(), ee_now.tolist(), [0.1, 0.4, 1.0], 2.0, lifeTime=0)
    ee_traj_prev = ee_now

    if save_gif and (t % max(1, args.gif_stride) == 0):
        frames.append(capture_frame())

    # 到达预抓位后提前进入下探阶段，避免在阶段1末端长时间停留
    if (t >= min_mpc_steps) and ((ee_to_pregrasp <= pregrasp_threshold) or touched):
        phase1_end_step = t
        print(f"[INFO] 阶段1结束: step={t}, pregrasp_dist={ee_to_pregrasp:.4f}")
        break
else:
    phase1_end_step = phase1_max_steps - 1
    print(f"[INFO] 阶段1达到最大步数上限: step={phase1_end_step}，转入阶段2。")

lower_limits = joint_lower.tolist()
upper_limits = joint_upper.tolist()
joint_ranges = (joint_upper - joint_lower).tolist()
rest_poses = x_curr[:n_joints].tolist()

# 阶段2：竖直向下接近（x,y固定到目标中心）
print("[INFO] 进入阶段2：竖直下探接触。")
descend_steps = 90
ee_curr = np.array(p.getLinkState(robot, ee_link_index, computeForwardKinematics=True)[0])
start_z = float(max(ee_curr[2], target_pregrasp_pos[2]))
end_z = float(target_touch_pos[2])
for k in range(descend_steps):
    alpha = (k + 1) / descend_steps
    z_ref = (1.0 - alpha) * start_z + alpha * end_z
    target_waypoint = [float(target_pos[0]), float(target_pos[1]), float(z_ref)]
    ik_solution = p.calculateInverseKinematics(
        robot,
        ee_link_index,
        target_waypoint,
        lowerLimits=lower_limits,
        upperLimits=upper_limits,
        jointRanges=joint_ranges,
        restPoses=rest_poses,
        maxNumIterations=80,
        residualThreshold=1e-4,
    )
    for idx, j in enumerate(joint_indices):
        p.setJointMotorControl2(
            robot,
            j,
            p.POSITION_CONTROL,
            targetPosition=float(ik_solution[idx]),
            force=240.0,
        )
    p.stepSimulation()
    min_obs_dist_all = min(min_obs_dist_all, float(min_dist_robot_obstacle()))
    if use_gui:
        time.sleep(dt)

    ee_now = np.array(p.getLinkState(robot, ee_link_index, computeForwardKinematics=True)[0])
    ee_to_obj = float(np.linalg.norm(ee_now - target_touch_pos))
    close_points = p.getClosestPoints(robot, target_body, distance=0.012, linkIndexA=ee_link_index)
    if (ee_to_obj <= touch_threshold) or (len(close_points) > 0):
        touched = True

    if save_gif and (k % max(1, args.gif_stride) == 0):
        frames.append(capture_frame())

    if touched:
        break

# 阶段3：吸附 + 竖直上提
if not touched:
    touch_ref = [float(target_pos[0]), float(target_pos[1]), float(target_touch_pos[2])]
    for k in range(120):
        ik_solution = p.calculateInverseKinematics(
            robot,
            ee_link_index,
            touch_ref,
            lowerLimits=lower_limits,
            upperLimits=upper_limits,
            jointRanges=joint_ranges,
            restPoses=rest_poses,
            maxNumIterations=120,
            residualThreshold=5e-5,
        )
        for idx, j in enumerate(joint_indices):
            p.setJointMotorControl2(
                robot,
                j,
                p.POSITION_CONTROL,
                targetPosition=float(ik_solution[idx]),
                force=260.0,
            )
        p.stepSimulation()
        min_obs_dist_all = min(min_obs_dist_all, float(min_dist_robot_obstacle()))
        if use_gui:
            time.sleep(dt)

        ee_now = np.array(p.getLinkState(robot, ee_link_index, computeForwardKinematics=True)[0])
        ee_to_obj = float(np.linalg.norm(ee_now - target_touch_pos))
        close_points = p.getClosestPoints(robot, target_body, distance=0.03, linkIndexA=ee_link_index)
        if (ee_to_obj <= (touch_threshold + 0.02)) or (len(close_points) > 0):
            touched = True
            break

        if save_gif and (k % max(1, args.gif_stride) == 0):
            frames.append(capture_frame())

if touched:
    print("[INFO] 进入阶段3：吸附并竖直上提。")
    ee_state = p.getLinkState(robot, ee_link_index, computeForwardKinematics=True)
    ee_pos, ee_orn = ee_state[0], ee_state[1]
    obj_pos, obj_orn = p.getBasePositionAndOrientation(target_body)
    inv_pos, inv_orn = p.invertTransform(ee_pos, ee_orn)
    child_pos, child_orn = p.multiplyTransforms(inv_pos, inv_orn, obj_pos, obj_orn)
    grasp_constraint = p.createConstraint(
        robot,
        ee_link_index,
        target_body,
        -1,
        p.JOINT_FIXED,
        [0, 0, 0],
        [0, 0, 0],
        child_pos,
        [0, 0, 0, 1],
        child_orn,
    )
    p.changeConstraint(grasp_constraint, maxForce=350.0)

    lift_steps = 110
    lift_start_z = float(p.getLinkState(robot, ee_link_index, computeForwardKinematics=True)[0][2])
    lift_end_z = float(target_pos[2] + lift_height)
    for k in range(lift_steps):
        alpha = (k + 1) / lift_steps
        z_ref = (1.0 - alpha) * lift_start_z + alpha * lift_end_z
        target_waypoint = [float(target_pos[0]), float(target_pos[1]), float(z_ref)]
        ik_solution = p.calculateInverseKinematics(
            robot,
            ee_link_index,
            target_waypoint,
            lowerLimits=lower_limits,
            upperLimits=upper_limits,
            jointRanges=joint_ranges,
            restPoses=rest_poses,
            maxNumIterations=80,
            residualThreshold=1e-4,
        )
        for idx, j in enumerate(joint_indices):
            p.setJointMotorControl2(
                robot,
                j,
                p.POSITION_CONTROL,
                targetPosition=float(ik_solution[idx]),
                force=260.0,
            )
        p.stepSimulation()
        min_obs_dist_all = min(min_obs_dist_all, float(min_dist_robot_obstacle()))
        if use_gui:
            time.sleep(dt)

        if save_gif and (k % max(1, args.gif_stride) == 0):
            frames.append(capture_frame())

if touched and grasp_constraint is not None:
    print("[INFO] 末端已接触并吸附目标物体，随后完成竖直上提。")
elif touched:
    print("[INFO] 末端已接触目标物体。")
else:
    print("[WARN] 末端未接触目标物体，可增加下探步数或放宽接触阈值。")

if np.isfinite(min_obs_dist_all):
    print(f"[INFO] 机器人与障碍物最小距离: {min_obs_dist_all:.4f} m")

if save_gif and len(frames) > 0:
    for _ in range(max(0, args.gif_hold)):
        frames.append(frames[-1])
    gif_fps = max(1, int(1.0 / (dt * max(1, args.gif_stride))))
    imageio.mimsave(args.save_gif, frames, fps=gif_fps)
    print(f"[INFO] 已导出可视化动图: {args.save_gif}")
elif (not use_gui) and (not args.no_gif) and (imageio is None):
    print("[WARN] 未安装imageio，无法导出GIF。可执行: pip install imageio")

p.disconnect()