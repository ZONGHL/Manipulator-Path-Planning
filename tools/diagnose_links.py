"""
Diagnose exact link positions and verify obstacle placements with real PyBullet
contact detection for both START and GOAL IK configs.
"""
import pybullet as p
import pybullet_data
import numpy as np

client = p.connect(p.DIRECT)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.setGravity(0, 0, -9.8)
p.loadURDF('plane.urdf')
robot = p.loadURDF('kuka_iiwa/model.urdf', [0, 0, 0], useFixedBase=True)

joint_indices = list(range(7))
ee_link = 6

START = [-0.3, -0.5, 0.5]
GOAL  = [ 0.6,  0.0,  0.1]


def solve_config(target_pos):
    for j in joint_indices:
        p.resetJointState(robot, j, 0.0)
    ik = p.calculateInverseKinematics(robot, ee_link, target_pos)
    cfg = [ik[i] for i in joint_indices]
    for i, j in enumerate(joint_indices):
        p.resetJointState(robot, j, cfg[i])
    return cfg


def set_config(cfg):
    for i, j in enumerate(joint_indices):
        p.resetJointState(robot, j, cfg[i])


def link_positions():
    return [np.array(p.getLinkState(robot, li)[0]) for li in range(p.getNumJoints(robot))]


def check_obstacle_contact(obs_pos, half_extents):
    """Create obstacle, check contacts against both configs, remove it."""
    col = p.createCollisionShape(p.GEOM_BOX, halfExtents=half_extents)
    oid = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=col, basePosition=obs_pos)

    results = {}
    for label, target in [('START', START), ('GOAL', GOAL)]:
        set_config(solve_config(target))
        p.performCollisionDetection()
        contacts = p.getContactPoints(robot, oid)
        results[label] = 'COLLISION' if contacts else 'OK'

    p.removeBody(oid)
    return results


# ── Print link positions ──────────────────────────────────────────────────────
print('=== Link positions ===')
for label, target in [('START', START), ('GOAL', GOAL)]:
    cfg = solve_config(target)
    print(f'\n{label} (target={target})')
    print(f'  joints (deg): {[round(np.degrees(x), 1) for x in cfg]}')
    for li in range(p.getNumJoints(robot)):
        lp = np.array(p.getLinkState(robot, li)[0])
        print(f'  link {li}: ({lp[0]:6.3f}, {lp[1]:6.3f}, {lp[2]:6.3f})')
    ee = p.getLinkState(robot, ee_link)[0]
    print(f'  EE actual: ({ee[0]:.3f}, {ee[1]:.3f}, {ee[2]:.3f})')

# ── Test candidate obstacle positions ────────────────────────────────────────
print('\n=== Contact detection per candidate obstacle ===')
candidates = [
    # (label, obs_center, half_extents)
    # --- near_goal (FLAG_ADAPTIVE_WEIGHT) ---
    ('near_goal  v1 [0.45, 0.18, 0.35]', [0.45,  0.18, 0.35], [0.07, 0.07, 0.35]),
    ('near_goal  v2 [0.45, 0.20, 0.35]', [0.45,  0.20, 0.35], [0.07, 0.07, 0.35]),
    ('near_goal  v3 [0.50, 0.20, 0.35]', [0.50,  0.20, 0.35], [0.07, 0.07, 0.35]),
    # --- narrow_passage (FLAG_WHOLEBODY_APF) ---
    ('narrow     v1 [0.22,-0.20, 0.45]', [0.22, -0.20, 0.45], [0.09, 0.09, 0.45]),
    ('narrow     v2 [0.25,-0.22, 0.45]', [0.25, -0.22, 0.45], [0.09, 0.09, 0.45]),
    ('narrow     v3 [0.20,-0.25, 0.45]', [0.20, -0.25, 0.45], [0.09, 0.09, 0.45]),
    # --- cluttered obs1 ---
    ('cluttered1 v1 [0.07,-0.22, 0.40]', [0.07, -0.22, 0.40], [0.07, 0.07, 0.40]),
    # --- cluttered obs2 ---
    ('cluttered2 v1 [0.28, 0.18, 0.40]', [0.28,  0.18, 0.40], [0.07, 0.07, 0.40]),
    ('cluttered2 v2 [0.28, 0.20, 0.40]', [0.28,  0.20, 0.40], [0.07, 0.07, 0.40]),
    # --- cluttered obs3 ---
    ('cluttered3 v1 [0.46,-0.20, 0.40]', [0.46, -0.20, 0.40], [0.07, 0.07, 0.40]),
    ('cluttered3 v2 [0.46,-0.22, 0.40]', [0.46, -0.22, 0.40], [0.07, 0.07, 0.40]),
    # --- precision ---
    ('precision  v1 [0.40,-0.20, 0.38]', [0.40, -0.20, 0.38], [0.07, 0.07, 0.38]),
    ('precision  v2 [0.40,-0.22, 0.38]', [0.40, -0.22, 0.38], [0.07, 0.07, 0.38]),
    ('precision  v3 [0.35,-0.22, 0.38]', [0.35, -0.22, 0.38], [0.07, 0.07, 0.38]),
]

for label, obs_pos, half in candidates:
    res = check_obstacle_contact(obs_pos, half)
    start_s = res['START']
    goal_s  = res['GOAL']
    ok = '  OK  ' if start_s == 'OK' and goal_s == 'OK' else '**FAIL'
    print(f'  {ok}  {label:<38}  start={start_s:<10} goal={goal_s}')

p.disconnect()
