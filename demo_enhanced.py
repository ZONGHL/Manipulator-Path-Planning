# demo_enhanced.py
# PyBullet GUI visualization demo for RRTStarAPFEnhanced.
# Flags are set interactively via sliders in the PyBullet window before planning.
# Run:  python demo_enhanced.py

import pybullet as p
import pybullet_data
import numpy as np
import time

from planners.rrt_apf_enhanced import RRTStarAPFEnhanced

# ─────────────────────────────────────────────────────────────────────────────
# PLANNER PARAMETERS  (edit here if needed)
# ─────────────────────────────────────────────────────────────────────────────
MAX_ITER   = 2000
STEP_SIZE  = 0.2
SEARCH_RAD = 0.5

# ─────────────────────────────────────────────────────────────────────────────
# TASK: start / goal EE positions
# ─────────────────────────────────────────────────────────────────────────────
START_POS = [-0.3, -0.5, 0.5]
GOAL_POS  = [ 0.6,  0.0, 0.1]

# ─────────────────────────────────────────────────────────────────────────────
# PLAYBACK SPEED
# ─────────────────────────────────────────────────────────────────────────────
INTERP_STEPS = 20    # interpolation steps between waypoints
STEP_SLEEP   = 0.05  # seconds per interpolation step
END_PAUSE    = 1.0   # pause at goal (seconds)
LOOP_PAUSE   = 2.0   # pause between replay loops (seconds)


def build_scene():
    """Connect PyBullet (GUI), load plane + KUKA, add two box obstacles."""
    p.connect(p.GUI)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.8)

    p.loadURDF("plane.urdf")
    robot_id = p.loadURDF("kuka_iiwa/model.urdf", [0, 0, 0], useFixedBase=True)

    col1 = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.15, 0.15, 0.6])
    vis1 = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.15, 0.15, 0.6],
                               rgbaColor=[1, 0, 0, 0.8])
    p.createMultiBody(baseMass=0, baseCollisionShapeIndex=col1,
                      baseVisualShapeIndex=vis1, basePosition=[0.5, 0.3, 0.6])

    col2 = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.15, 0.15, 0.6])
    vis2 = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.15, 0.15, 0.6],
                               rgbaColor=[1, 0, 0, 0.8])
    p.createMultiBody(baseMass=0, baseCollisionShapeIndex=col2,
                      baseVisualShapeIndex=vis2, basePosition=[0.3, -0.3, 0.6])

    joint_indices = list(range(7))
    ee_link       = 6
    return robot_id, joint_indices, ee_link


def read_flags():
    """Add flag sliders to the PyBullet GUI and wait for user to press Enter."""
    sliders = {
        'F1_TaskManip':      p.addUserDebugParameter('F1 TaskManip      (0=off 1=on)', 0, 1, 0),
        'F2_WholeBodyAPF':   p.addUserDebugParameter('F2 WholeBodyAPF   (0=off 1=on)', 0, 1, 0),
        'F3_AdaptiveWeight': p.addUserDebugParameter('F3 AdaptiveWeight (0=off 1=on)', 0, 1, 0),
        'F4_InformedRRT':    p.addUserDebugParameter('F4 InformedRRT    (0=off 1=on)', 0, 1, 1),
        'F5_JerkSmooth':     p.addUserDebugParameter('F5 JerkSmooth     (0=off 1=on)', 0, 1, 1),
        'StateMachine':      p.addUserDebugParameter('StateMachine      (0=off 1=on)', 0, 1, 0),
    }

    print("\n" + "=" * 60)
    print("Adjust flags in the PyBullet slider panel, then")
    print("press  Enter  in this terminal to start planning.")
    print("=" * 60)
    input()

    def read(key):
        return p.readUserDebugParameter(sliders[key]) >= 0.5

    flags = {
        'FLAG_TASK_MANIP':      read('F1_TaskManip'),
        'FLAG_WHOLEBODY_APF':   read('F2_WholeBodyAPF'),
        'FLAG_ADAPTIVE_WEIGHT': read('F3_AdaptiveWeight'),
        'FLAG_INFORMED_RRT':    read('F4_InformedRRT'),
        'FLAG_JERK_SMOOTH':     read('F5_JerkSmooth'),
        'USE_STATE_MACHINE':    read('StateMachine'),
    }
    return flags


def playback_loop(robot_id, joint_indices, path, planner):
    """Loop-playback the path in the PyBullet GUI until Ctrl-C."""
    print("\nStarting loop playback (Ctrl-C to stop)...")
    loop = 0
    try:
        while True:
            loop += 1
            print(f"\nPlayback #{loop}")
            for idx in range(len(path)):
                cfg = path[idx]
                if idx < len(path) - 1:
                    interp = planner.interpolate_path(cfg, path[idx + 1],
                                                      steps=INTERP_STEPS)
                    for icfg in interp:
                        for i, jidx in enumerate(joint_indices):
                            p.resetJointState(robot_id, jidx, icfg[i])
                        p.stepSimulation()
                        time.sleep(STEP_SLEEP)
                else:
                    for i, jidx in enumerate(joint_indices):
                        p.resetJointState(robot_id, jidx, cfg[i])
                    p.stepSimulation()
                    time.sleep(END_PAUSE)
            print(f"  Loop done. Replaying in {LOOP_PAUSE}s...")
            time.sleep(LOOP_PAUSE)
    except KeyboardInterrupt:
        print("\nPlayback stopped.")


def main():
    robot_id, joint_indices, ee_link = build_scene()

    flags = read_flags()

    print("\n" + "=" * 60)
    print("RRTStarAPFEnhanced  –  GUI Demo")
    for name, val in flags.items():
        print(f"  {name:<22} = {val}")
    print("=" * 60)

    planner = RRTStarAPFEnhanced(
        robot_id=robot_id,
        end_effector_link=ee_link,
        joint_indices=joint_indices,
        max_iter=MAX_ITER,
        step_size=STEP_SIZE,
        search_radius=SEARCH_RAD,
        apf_attractive_gain=1.0,
        apf_repulsive_gain=0.3,
        obstacle_influence_distance=0.3,
        use_apf=True,
        direction_weight=0.7,
        apf_direction_weight=0.3,
        FLAG_TASK_MANIP=flags['FLAG_TASK_MANIP'],
        FLAG_WHOLEBODY_APF=flags['FLAG_WHOLEBODY_APF'],
        FLAG_ADAPTIVE_WEIGHT=flags['FLAG_ADAPTIVE_WEIGHT'],
        FLAG_INFORMED_RRT=flags['FLAG_INFORMED_RRT'],
        FLAG_JERK_SMOOTH=flags['FLAG_JERK_SMOOTH'],
        use_state_machine=flags['USE_STATE_MACHINE'],
    )

    print("\nPlanning...")
    path = planner.plan(START_POS, GOAL_POS)

    if path is None:
        print("\nPlanning failed – no path found. Closing.")
        p.disconnect()
        return

    print(f"\nPath found: {len(path)} waypoints.")
    playback_loop(robot_id, joint_indices, path, planner)

    p.disconnect()


if __name__ == "__main__":
    main()
