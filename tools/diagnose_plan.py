"""Quick planning test: run original planner on each env, print failure mode."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pybullet as p
import pybullet_data
import numpy as np

p.connect(p.DIRECT)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.setGravity(0, 0, -9.8)
p.loadURDF('plane.urdf')
robot = p.loadURDF('kuka_iiwa/model.urdf', [0, 0, 0], useFixedBase=True)
joint_indices = list(range(7))
ee_link = 6

from rrt__apf import RRTStarAPF

PLANNER_KW = dict(
    max_iter=2000, step_size=0.25, search_radius=0.35,
    apf_attractive_gain=1.0, apf_repulsive_gain=0.3,
    obstacle_influence_distance=0.18, use_apf=True,
)

ENVS = {
    'near_goal': {
        'start_pos': [-0.3, -0.5, 0.5], 'goal_pos': [0.6, 0.0, 0.1],
        'obstacles': [{'position': [0.45, 0.20, 0.35], 'half_extents': [0.07, 0.07, 0.35]}],
    },
    'narrow_passage': {
        'start_pos': [-0.3, -0.5, 0.5], 'goal_pos': [0.6, 0.0, 0.1],
        'obstacles': [{'position': [0.22, -0.20, 0.45], 'half_extents': [0.09, 0.09, 0.45]}],
    },
    'precision_approach': {
        'start_pos': [-0.3, -0.5, 0.5], 'goal_pos': [0.6, 0.0, 0.1],
        'obstacles': [{'position': [0.40, -0.20, 0.38], 'half_extents': [0.07, 0.07, 0.38]}],
    },
}

for env_name, env in ENVS.items():
    print(f'\n{"="*60}')
    print(f'ENV: {env_name}')

    obs_ids = []
    for obs in env['obstacles']:
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=obs['half_extents'])
        obs_ids.append(p.createMultiBody(baseMass=0, baseCollisionShapeIndex=col,
                                          basePosition=obs['position']))

    for trial in range(3):
        for j in joint_indices:
            p.resetJointState(robot, j, 0.0)
        planner = RRTStarAPF(robot_id=robot, end_effector_link=ee_link,
                             joint_indices=joint_indices, **PLANNER_KW)
        path = planner.plan(env['start_pos'], env['goal_pos'])
        result = 'SUCCESS' if path else 'FAIL'
        samples = getattr(planner, 'last_sampling_count', '?')
        print(f'  trial {trial+1}: {result}  samples={samples}')

    for oid in obs_ids:
        p.removeBody(oid)

p.disconnect()
