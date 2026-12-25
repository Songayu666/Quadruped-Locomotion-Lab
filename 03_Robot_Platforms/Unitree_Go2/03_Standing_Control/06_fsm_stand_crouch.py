
"""
V6.3.6 - Go2 FSM Stand-up and Crouch Control

Controller:
    FSM
    Quintic trajectory planning
    Body PI controller
    Damped least squares IK
    Joint target interpolation
    Joint PD controller

Simulation:
    MuJoCo
    Unitree Go2
"""

from pathlib import Path
from enum import IntEnum
from contextlib import nullcontext
import time
import csv

import numpy as np
import mujoco
import mujoco.viewer
import matplotlib.pyplot as plt


# ============================================================
# 1. Configuration
# ============================================================

CURRENT_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    Path(__file__).resolve().parents[3] / "third_party" / "mujoco_menagerie"
    / "unitree_go2"
    / "scene.xml"
)

OUTPUT_DIR = CURRENT_DIR / "results_v6_3_6_A"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ENABLE_VIEWER = False
REALTIME_VIEWER = True

DT = 0.001
TOTAL_TIME = 30.0

JOINT_CONTROL_HZ = 1000
BODY_CONTROL_HZ = 100

BODY_CONTROL_STEPS = int(
    JOINT_CONTROL_HZ / BODY_CONTROL_HZ
)

BODY_DT = DT * BODY_CONTROL_STEPS

KP_JOINT = 200.0
KD_JOINT = 5.0

KP_BODY = np.array([0.6, 0.8, 0.8])
KI_BODY = np.array([1.0, 1.2, 1.2])

BODY_INTEGRAL_LIMIT = np.array([
    0.03,
    np.deg2rad(5.0),
    np.deg2rad(5.0)
])

BODY_CORRECTION_LIMIT = np.array([
    0.025,
    np.deg2rad(5.0),
    np.deg2rad(5.0)
])

HEIGHT_CROUCH = 0.18
HEIGHT_STAND = 0.27

IK_DAMPING = 0.015
IK_TOLERANCE = 1e-4
IK_MAX_ITER = 80
IK_MAX_STEP = 0.15

CONTACT_THRESHOLD = 1.0

MIN_SAFE_HEIGHT = 0.12
MAX_SAFE_TILT = np.deg2rad(40.0)

ENABLE_INTERPOLATION = True
ENABLE_VELOCITY_TARGET = True
# ENABLE_INTERPOLATION = False
# ENABLE_VELOCITY_TARGET = False
# ENABLE_INTERPOLATION = False
# ENABLE_VELOCITY_TARGET = True

LEG_NAMES = ["FL", "FR", "RL", "RR"]

JOINT_NAMES = [
    f"{leg}_{joint}_joint"
    for leg in LEG_NAMES
    for joint in ["hip", "thigh", "calf"]
]

FOOT_GEOM_NAMES = {
    "FL": "FL",
    "FR": "FR",
    "RL": "RL",
    "RR": "RR"
}


# ============================================================
# 2. FSM states
# ============================================================

class RobotState(IntEnum):

    CROUCH = 0
    STAND_UP = 1
    STAND = 2
    CROUCH_DOWN = 3
    FAULT = 4


# ============================================================
# 3. Quintic trajectory
# ============================================================

def quintic_trajectory(t, duration, start, end):

    s = np.clip(t / duration, 0.0, 1.0)

    blend = (
        10.0 * s**3
        - 15.0 * s**4
        + 6.0 * s**5
    )

    blend_velocity = (
        30.0 * s**2
        - 60.0 * s**3
        + 30.0 * s**4
    ) / duration

    blend_acceleration = (
        60.0 * s
        - 180.0 * s**2
        + 120.0 * s**3
    ) / duration**2

    position = start + (end - start) * blend

    velocity = (
        (end - start) * blend_velocity
    )

    acceleration = (
        (end - start) * blend_acceleration
    )

    return position, velocity, acceleration


# ============================================================
# 4. Time-driven finite state machine
# ============================================================

def get_fsm_command(t):

    if t < 3.0:

        state = RobotState.CROUCH
        height = HEIGHT_CROUCH
        velocity = 0.0
        acceleration = 0.0

    elif t < 7.0:

        state = RobotState.STAND_UP

        height, velocity, acceleration = (
            quintic_trajectory(
                t - 3.0,
                4.0,
                HEIGHT_CROUCH,
                HEIGHT_STAND
            )
        )

    elif t < 12.0:

        state = RobotState.STAND
        height = HEIGHT_STAND
        velocity = 0.0
        acceleration = 0.0

    elif t < 16.0:

        state = RobotState.CROUCH_DOWN

        height, velocity, acceleration = (
            quintic_trajectory(
                t - 12.0,
                4.0,
                HEIGHT_STAND,
                HEIGHT_CROUCH
            )
        )

    elif t < 19.0:

        state = RobotState.CROUCH
        height = HEIGHT_CROUCH
        velocity = 0.0
        acceleration = 0.0

    elif t < 23.0:

        state = RobotState.STAND_UP

        height, velocity, acceleration = (
            quintic_trajectory(
                t - 19.0,
                4.0,
                HEIGHT_CROUCH,
                HEIGHT_STAND
            )
        )

    else:

        state = RobotState.STAND
        height = HEIGHT_STAND
        velocity = 0.0
        acceleration = 0.0

    return (
        state,
        height,
        velocity,
        acceleration
    )


# ============================================================
# 5. Quaternion and rotation functions
# ============================================================

def quaternion_to_euler(quaternion):

    w, x, y, z = quaternion

    roll = np.arctan2(
        2.0 * (w*x + y*z),
        1.0 - 2.0 * (x*x + y*y)
    )

    sin_pitch = np.clip(
        2.0 * (w*y - z*x),
        -1.0,
        1.0
    )

    pitch = np.arcsin(sin_pitch)

    yaw = np.arctan2(
        2.0 * (w*z + x*y),
        1.0 - 2.0 * (y*y + z*z)
    )

    return np.array([roll, pitch, yaw])


def euler_to_quaternion(roll, pitch, yaw):

    cr = np.cos(roll / 2.0)
    sr = np.sin(roll / 2.0)

    cp = np.cos(pitch / 2.0)
    sp = np.sin(pitch / 2.0)

    cy = np.cos(yaw / 2.0)
    sy = np.sin(yaw / 2.0)

    quaternion = np.array([
        cr*cp*cy + sr*sp*sy,
        sr*cp*cy - cr*sp*sy,
        cr*sp*cy + sr*cp*sy,
        cr*cp*sy - sr*sp*cy
    ])

    return quaternion / np.linalg.norm(quaternion)


# ============================================================
# 6. Load MuJoCo model
# ============================================================

print("=" * 70)
print("V6.3.6 - Go2 FSM Stand-up Control")
print("=" * 70)

print("MuJoCo version:", mujoco.__version__)
print("Model path:", MODEL_PATH)

if not MODEL_PATH.exists():

    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}"
    )

model = mujoco.MjModel.from_xml_path(
    str(MODEL_PATH)
)

data = mujoco.MjData(model)

# Independent data object for virtual IK.
# IK must not modify the real simulation state.
ik_data = mujoco.MjData(model)

model.opt.timestep = DT
model.opt.gravity[:] = [0.0, 0.0, -9.81]

NUM_STEPS = int(round(TOTAL_TIME / DT))

print("\n========== Model Information ==========")

print("nq =", model.nq)
print("nv =", model.nv)
print("nu =", model.nu)

print("Simulation timestep:", DT)
print("Joint control frequency:", JOINT_CONTROL_HZ)
print("Body control frequency:", BODY_CONTROL_HZ)
print("Simulation duration:", TOTAL_TIME)
print("Simulation steps:", NUM_STEPS)


# ============================================================
# 7. Floating base mapping
# ============================================================

free_joint_ids = np.where(
    model.jnt_type == mujoco.mjtJoint.mjJNT_FREE
)[0]

if len(free_joint_ids) != 1:

    raise RuntimeError(
        "Expected exactly one floating-base joint."
    )

base_joint_id = int(free_joint_ids[0])

base_qpos_address = int(
    model.jnt_qposadr[base_joint_id]
)

base_dof_address = int(
    model.jnt_dofadr[base_joint_id]
)

base_body_id = int(
    model.jnt_bodyid[base_joint_id]
)

robot_mass = float(
    model.body_subtreemass[base_body_id]
)

robot_weight = robot_mass * 9.81

print("\n========== Robot Information ==========")

print("Robot mass:", robot_mass, "kg")
print("Robot weight:", robot_weight, "N")
print("Equal foot load:", robot_weight / 4.0, "N")


# ============================================================
# 8. Joint and actuator mapping
# ============================================================

joint_ids = []
qpos_addresses = []
dof_addresses = []
actuator_ids = []

print("\n========== Joint Mapping ==========")

for joint_name in JOINT_NAMES:

    joint_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        joint_name
    )

    if joint_id < 0:

        raise RuntimeError(
            f"Joint not found: {joint_name}"
        )

    if model.jnt_type[joint_id] != (
        mujoco.mjtJoint.mjJNT_HINGE
    ):

        raise RuntimeError(
            f"Expected hinge joint: {joint_name}"
        )

    matched_actuators = np.where(
        (
            model.actuator_trntype
            == mujoco.mjtTrn.mjTRN_JOINT
        )
        & (
            model.actuator_trnid[:, 0]
            == joint_id
        )
    )[0]

    if len(matched_actuators) != 1:

        raise RuntimeError(
            f"Invalid actuator mapping: {joint_name}"
        )

    actuator_id = int(matched_actuators[0])

    # Verify direct torque motor assumptions.

    if not np.isclose(
        model.actuator_gear[actuator_id, 0],
        1.0
    ):

        raise RuntimeError(
            f"Non-unit actuator gear: {joint_name}"
        )

    if model.actuator_gaintype[actuator_id] != (
        mujoco.mjtGain.mjGAIN_FIXED
    ):

        raise RuntimeError(
            f"Unsupported actuator gain: {joint_name}"
        )

    if not np.isclose(
        model.actuator_gainprm[actuator_id, 0],
        1.0
    ):

        raise RuntimeError(
            f"Non-unit actuator gain: {joint_name}"
        )

    if model.actuator_biastype[actuator_id] != (
        mujoco.mjtBias.mjBIAS_NONE
    ):

        raise RuntimeError(
            f"Actuator has bias: {joint_name}"
        )

    if model.actuator_dyntype[actuator_id] != (
        mujoco.mjtDyn.mjDYN_NONE
    ):

        raise RuntimeError(
            f"Actuator has activation dynamics: {joint_name}"
        )

    qpos_address = int(
        model.jnt_qposadr[joint_id]
    )

    dof_address = int(
        model.jnt_dofadr[joint_id]
    )

    joint_ids.append(joint_id)
    qpos_addresses.append(qpos_address)
    dof_addresses.append(dof_address)
    actuator_ids.append(actuator_id)

    print(
        f"{joint_name:22s}"
        f" qpos={qpos_address:2d}"
        f" qvel={dof_address:2d}"
        f" actuator={actuator_id:2d}"
    )

joint_ids = np.asarray(joint_ids, dtype=int)

qpos_addresses = np.asarray(
    qpos_addresses,
    dtype=int
)

dof_addresses = np.asarray(
    dof_addresses,
    dtype=int
)

actuator_ids = np.asarray(
    actuator_ids,
    dtype=int
)

NUM_JOINTS = len(joint_ids)


# ============================================================
# 9. Joint and torque limits
# ============================================================

joint_lower = np.full(NUM_JOINTS, -np.inf)
joint_upper = np.full(NUM_JOINTS, np.inf)

torque_lower = np.full(NUM_JOINTS, -np.inf)
torque_upper = np.full(NUM_JOINTS, np.inf)

for i, joint_id in enumerate(joint_ids):

    if model.jnt_limited[joint_id]:

        joint_lower[i] = model.jnt_range[
            joint_id, 0
        ]

        joint_upper[i] = model.jnt_range[
            joint_id, 1
        ]

for i, actuator_id in enumerate(actuator_ids):

    if model.actuator_ctrllimited[actuator_id]:

        torque_lower[i] = model.actuator_ctrlrange[
            actuator_id, 0
        ]

        torque_upper[i] = model.actuator_ctrlrange[
            actuator_id, 1
        ]

    if model.actuator_forcelimited[actuator_id]:

        torque_lower[i] = max(
            torque_lower[i],
            model.actuator_forcerange[
                actuator_id, 0
            ]
        )

        torque_upper[i] = min(
            torque_upper[i],
            model.actuator_forcerange[
                actuator_id, 1
            ]
        )

print("\n========== Torque Limits ==========")

for i, name in enumerate(JOINT_NAMES):

    print(
        f"{name:22s}: "
        f"[{torque_lower[i]:7.2f}, "
        f"{torque_upper[i]:7.2f}] Nm"
    )


# ============================================================
# 10. Foot and ground mapping
# ============================================================

foot_geom_ids = []
foot_body_ids = []

print("\n========== Foot Mapping ==========")

for leg in LEG_NAMES:

    geom_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_GEOM,
        FOOT_GEOM_NAMES[leg]
    )

    if geom_id < 0:

        raise RuntimeError(
            f"Foot geom not found: {leg}"
        )

    body_id = int(
        model.geom_bodyid[geom_id]
    )

    foot_geom_ids.append(geom_id)
    foot_body_ids.append(body_id)

    print(
        f"{leg}: geom={geom_id}, "
        f"body={body_id}"
    )

foot_geom_ids = np.asarray(
    foot_geom_ids,
    dtype=int
)

foot_body_ids = np.asarray(
    foot_body_ids,
    dtype=int
)

foot_lookup = {
    int(geom_id): i
    for i, geom_id in enumerate(foot_geom_ids)
}

floor_geom_id = mujoco.mj_name2id(
    model,
    mujoco.mjtObj.mjOBJ_GEOM,
    "floor"
)

if floor_geom_id < 0:

    raise RuntimeError(
        "Floor geom not found."
    )


# ============================================================
# 11. Initialize home configuration
# ============================================================

home_key_id = mujoco.mj_name2id(
    model,
    mujoco.mjtObj.mjOBJ_KEY,
    "home"
)

if home_key_id >= 0:

    mujoco.mj_resetDataKeyframe(
        model,
        data,
        home_key_id
    )

    print("\nUsing home keyframe.")

else:

    mujoco.mj_resetData(model, data)

    data.qpos[
        base_qpos_address:
        base_qpos_address + 3
    ] = [0.0, 0.0, HEIGHT_STAND]

    data.qpos[
        base_qpos_address + 3:
        base_qpos_address + 7
    ] = [1.0, 0.0, 0.0, 0.0]

    data.qpos[qpos_addresses] = np.tile(
        [0.0, 0.9, -1.8],
        4
    )

data.qvel[:] = 0.0
data.ctrl[:] = 0.0

data.qfrc_applied[:] = 0.0
data.xfrc_applied[:] = 0.0

mujoco.mj_forward(model, data)

home_qpos = data.qpos.copy()

home_joint_positions = data.qpos[
    qpos_addresses
].copy()

home_base_position = data.qpos[
    base_qpos_address:
    base_qpos_address + 3
].copy()

home_quaternion = data.qpos[
    base_qpos_address + 3:
    base_qpos_address + 7
].copy()

home_euler = quaternion_to_euler(
    home_quaternion
)

# World-frame foot geom centers.
# These are kinematic anchors, not exact contact points.

foot_anchors = data.geom_xpos[
    foot_geom_ids
].copy()

print("\n========== Home Configuration ==========")

print("Home base position:", home_base_position)

print(
    "Home joint positions:",
    home_joint_positions
)

print("\n========== Foot Anchors ==========")

for i, leg in enumerate(LEG_NAMES):

    print(leg, foot_anchors[i])


# ============================================================
# 12. Damped least squares inverse kinematics
# ============================================================

def solve_ik(
    desired_position,
    desired_euler,
    initial_joint_positions
):

    ik_data.qpos[:] = home_qpos
    ik_data.qvel[:] = 0.0

    ik_data.qpos[
        base_qpos_address:
        base_qpos_address + 3
    ] = desired_position

    ik_data.qpos[
        base_qpos_address + 3:
        base_qpos_address + 7
    ] = euler_to_quaternion(
        *desired_euler
    )

    q = initial_joint_positions.copy()

    q = np.clip(
        q,
        joint_lower,
        joint_upper
    )

    residual = np.inf

    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))

    for iteration in range(IK_MAX_ITER + 1):

        ik_data.qpos[qpos_addresses] = q

        # Only kinematics are required for IK.
        # Avoid unnecessary contact dynamics.

        mujoco.mj_kinematics(
            model,
            ik_data
        )

        mujoco.mj_comPos(
            model,
            ik_data
        )

        current_feet = ik_data.geom_xpos[
            foot_geom_ids
        ].copy()

        error_matrix = (
            foot_anchors - current_feet
        )

        residual = np.max(
            np.linalg.norm(
                error_matrix,
                axis=1
            )
        )

        if residual <= IK_TOLERANCE:

            return (
                q.copy(),
                residual,
                iteration + 1,
                True
            )

        if iteration == IK_MAX_ITER:

            break

        error = error_matrix.reshape(-1)

        J = np.zeros(
            (12, NUM_JOINTS)
        )

        for i in range(4):

            jacp.fill(0.0)
            jacr.fill(0.0)

            mujoco.mj_jac(
                model,
                ik_data,
                jacp,
                jacr,
                current_feet[i],
                int(foot_body_ids[i])
            )

            J[
                3*i:3*i+3, :
            ] = jacp[:, dof_addresses]

        # Damped least squares:
        # dq = J.T @ inv(J @ J.T + lambda^2 I) @ e

        A = (
            J @ J.T
            + IK_DAMPING**2 * np.eye(12)
        )

        dq = J.T @ np.linalg.solve(
            A,
            error
        )

        dq = np.clip(
            dq,
            -IK_MAX_STEP,
            IK_MAX_STEP
        )

        q = np.clip(
            q + dq,
            joint_lower,
            joint_upper
        )

    return (
        q.copy(),
        residual,
        IK_MAX_ITER + 1,
        False
    )


# ============================================================
# 13. Generate initial crouching pose
# ============================================================

initial_base_position = (
    home_base_position.copy()
)

initial_base_position[2] = HEIGHT_CROUCH

initial_euler = np.array([
    0.0,
    0.0,
    home_euler[2]
])

(
    initial_joint_positions,
    initial_ik_error,
    initial_ik_iterations,
    initial_ik_success
) = solve_ik(
    initial_base_position,
    initial_euler,
    home_joint_positions
)

print("\n========== Initial Crouch IK ==========")

print("IK success:", initial_ik_success)

print(
    "IK residual:",
    initial_ik_error * 1000.0,
    "mm"
)

print("IK iterations:", initial_ik_iterations)

if not initial_ik_success:

    raise RuntimeError(
        "Initial crouch pose is unreachable. "
        "Try HEIGHT_CROUCH = 0.20 or 0.22."
    )

data.qpos[:] = home_qpos

data.qpos[
    base_qpos_address:
    base_qpos_address + 3
] = initial_base_position

data.qpos[
    base_qpos_address + 3:
    base_qpos_address + 7
] = euler_to_quaternion(
    *initial_euler
)

data.qpos[qpos_addresses] = (
    initial_joint_positions
)

data.qvel[:] = 0.0
data.ctrl[:] = 0.0

data.time = 0.0

mujoco.mj_forward(model, data)

print("\n========== Initial Configuration ==========")

print(
    "Initial base position:",
    initial_base_position
)

for i, name in enumerate(JOINT_NAMES):

    print(
        f"{name:22s}: "
        f"{initial_joint_positions[i]:8.4f} rad"
    )


# ============================================================
# 14. Read body state
# ============================================================

def read_body_state():

    position = data.qpos[
        base_qpos_address:
        base_qpos_address + 3
    ].copy()

    quaternion = data.qpos[
        base_qpos_address + 3:
        base_qpos_address + 7
    ].copy()

    euler = quaternion_to_euler(
        quaternion
    )

    linear_velocity = data.qvel[
        base_dof_address:
        base_dof_address + 3
    ].copy()

    rotation = np.zeros(9)

    mujoco.mju_quat2Mat(
        rotation,
        quaternion
    )

    rotation = rotation.reshape(3, 3)

    tilt = np.arccos(
        np.clip(
            rotation[2, 2],
            -1.0,
            1.0
        )
    )

    return (
        position,
        euler,
        linear_velocity,
        tilt
    )


# ============================================================
# 15. Read foot contact forces
# ============================================================

def read_foot_contacts():

    forces = np.zeros((4, 3))

    normal_forces = np.zeros(4)

    wrench = np.zeros(6)

    for contact_id in range(data.ncon):

        contact = data.contact[contact_id]

        if contact.efc_address < 0:

            continue

        geom1 = int(contact.geom1)
        geom2 = int(contact.geom2)

        if (
            geom1 == floor_geom_id
            and geom2 in foot_lookup
        ):

            leg_index = foot_lookup[geom2]
            sign = 1.0

        elif (
            geom2 == floor_geom_id
            and geom1 in foot_lookup
        ):

            leg_index = foot_lookup[geom1]
            sign = -1.0

        else:

            continue

        wrench.fill(0.0)

        mujoco.mj_contactForce(
            model,
            data,
            contact_id,
            wrench
        )

        frame = np.asarray(
            contact.frame
        ).reshape(3, 3)

        world_force = (
            sign * frame.T @ wrench[:3]
        )

        forces[leg_index] += world_force

        normal_forces[leg_index] += max(
            wrench[0],
            0.0
        )

    contact_states = (
        normal_forces > CONTACT_THRESHOLD
    )

    return forces, contact_states


def has_nonfoot_ground_contact():

    for contact_id in range(data.ncon):

        contact = data.contact[contact_id]

        if contact.efc_address < 0:

            continue

        geom1 = int(contact.geom1)
        geom2 = int(contact.geom2)

        if geom1 == floor_geom_id:

            if geom2 not in foot_lookup:

                return True

        elif geom2 == floor_geom_id:

            if geom1 not in foot_lookup:

                return True

    return False


# ============================================================
# 16. Controller variables
# ============================================================

body_integral = np.zeros(3)

q_ik_previous = (
    initial_joint_positions.copy()
)

q_segment_start = (
    initial_joint_positions.copy()
)

q_segment_end = (
    initial_joint_positions.copy()
)

q_desired = initial_joint_positions.copy()

dq_desired = np.zeros(NUM_JOINTS)

virtual_pose = np.array([
    HEIGHT_CROUCH,
    0.0,
    0.0
])

ik_error = initial_ik_error
ik_iterations = initial_ik_iterations
ik_success = True

ik_update_count = 0
ik_failure_count = 0
consecutive_ik_failures = 0

previous_state = None

completed = False
fallen = False
fault_reason = ""

max_allowed_ik_failures = 10


# ============================================================
# 17. Data recording
# ============================================================

history = {

    "time": [],
    "state": [],

    "desired_height": [],
    "desired_height_velocity": [],
    "desired_height_acceleration": [],

    "base_position": [],
    "base_euler": [],
    "base_velocity": [],

    "virtual_pose": [],
    "body_error": [],
    "body_integral": [],

    "q_desired": [],
    "q_actual": [],

    "dq_desired": [],
    "dq_actual": [],

    "torque": [],
    "torque_raw": [],
    "saturated": [],

    "foot_forces": [],
    "contact_states": [],
    "foot_anchor_error": [],

    "ik_error": [],
    "ik_iterations": [],
    "ik_success": [],
    "ik_updated": []
}


# ============================================================
# 18. Main simulation loop
# ============================================================

print("\n========== Controller Configuration ==========")

print("Joint Kp:", KP_JOINT)
print("Joint Kd:", KD_JOINT)

print("Body Kp:", KP_BODY)
print("Body Ki:", KI_BODY)

print("Crouch height:", HEIGHT_CROUCH)
print("Stand height:", HEIGHT_STAND)

print("Interpolation:", ENABLE_INTERPOLATION)

print(
    "Velocity target:",
    ENABLE_VELOCITY_TARGET
)

print("\n========== Start Simulation ==========")

wall_start = time.perf_counter()

viewer_context = (

    mujoco.viewer.launch_passive(
        model,
        data
    )

    if ENABLE_VIEWER

    else nullcontext(None)
)

with viewer_context as viewer:

    if viewer is not None:

        viewer.cam.distance = 1.8
        viewer.cam.azimuth = 135
        viewer.cam.elevation = -20

    for step in range(NUM_STEPS):

        step_wall_start = time.perf_counter()

        if (
            viewer is not None
            and not viewer.is_running()
        ):

            fault_reason = "Viewer closed by user."
            break

        t = float(data.time)

        mujoco.mj_forward(model, data)

        # ----------------------------------------------------
        # A. Read real robot state
        # ----------------------------------------------------

        (
            base_position,
            base_euler,
            base_velocity,
            body_tilt
        ) = read_body_state()

        q_actual = data.qpos[
            qpos_addresses
        ].copy()

        dq_actual = data.qvel[
            dof_addresses
        ].copy()

        # ----------------------------------------------------
        # B. Safety monitoring
        # ----------------------------------------------------

        if (
            not np.all(np.isfinite(data.qpos))
            or not np.all(np.isfinite(data.qvel))
        ):

            fault_reason = "Non-finite simulation state."
            break

        if base_position[2] < MIN_SAFE_HEIGHT:

            fallen = True
            fault_reason = "Base height too low."
            break

        if body_tilt > MAX_SAFE_TILT:

            fallen = True
            fault_reason = "Excessive body tilt."
            break

        if has_nonfoot_ground_contact():

            fallen = True

            fault_reason = (
                "Unexpected non-foot ground contact."
            )

            break

        # ----------------------------------------------------
        # C. FSM and trajectory planning
        # ----------------------------------------------------

        (
            state,
            desired_height,
            desired_height_velocity,
            desired_height_acceleration
        ) = get_fsm_command(t)

        if state != previous_state:

            print(
                f"\nFSM transition: "
                f"{previous_state.name if previous_state is not None else 'INIT'}"
                f" -> {state.name}"
                f" at t={t:.3f}s"
            )

            previous_state = state

        desired_body_pose = np.array([
            desired_height,
            0.0,
            0.0
        ])

        actual_body_pose = np.array([
            base_position[2],
            base_euler[0],
            base_euler[1]
        ])

        body_error = (
            desired_body_pose
            - actual_body_pose
        )

        ik_updated = False

        # ----------------------------------------------------
        # D. Body PI and IK at 100 Hz
        # ----------------------------------------------------

        if step % BODY_CONTROL_STEPS == 0:

            ik_updated = True

            # Conditional integration and integral clipping.

            proposed_integral = np.clip(
                body_integral
                + body_error * BODY_DT,
                -BODY_INTEGRAL_LIMIT,
                BODY_INTEGRAL_LIMIT
            )

            proposed_correction = (
                KP_BODY * body_error
                + KI_BODY * proposed_integral
            )

            integrate_mask = (
                (
                    np.abs(proposed_correction)
                    <= BODY_CORRECTION_LIMIT
                )
                | (
                    proposed_correction * body_error
                    < 0.0
                )
            )

            body_integral = np.where(
                integrate_mask,
                proposed_integral,
                body_integral
            )

            body_correction = np.clip(
                KP_BODY * body_error
                + KI_BODY * body_integral,
                -BODY_CORRECTION_LIMIT,
                BODY_CORRECTION_LIMIT
            )

            virtual_pose = (
                desired_body_pose
                + body_correction
            )

            virtual_position = (
                home_base_position.copy()
            )

            virtual_position[2] = (
                virtual_pose[0]
            )

            virtual_euler = np.array([
                virtual_pose[1],
                virtual_pose[2],
                home_euler[2]
            ])

            (
                q_ik,
                ik_error,
                ik_iterations,
                ik_success
            ) = solve_ik(
                virtual_position,
                virtual_euler,
                q_ik_previous
            )

            ik_update_count += 1

            q_segment_start = (
                q_desired.copy()
            )

            if ik_success:

                q_segment_end = q_ik.copy()

                q_ik_previous = q_ik.copy()

                consecutive_ik_failures = 0

            else:

                ik_failure_count += 1
                consecutive_ik_failures += 1

                # Hold the last safe target.
                q_segment_end = (
                    q_segment_start.copy()
                )

            if (
                consecutive_ik_failures
                >= max_allowed_ik_failures
            ):

                fault_reason = (
                    "Repeated IK convergence failure."
                )

                break

        # ----------------------------------------------------
        # E. Joint target interpolation at 1000 Hz
        # ----------------------------------------------------

        if ENABLE_INTERPOLATION:

            phase = (
                step % BODY_CONTROL_STEPS + 1
            ) / BODY_CONTROL_STEPS

            q_desired = (
                q_segment_start
                + phase * (
                    q_segment_end
                    - q_segment_start
                )
            )

            dq_desired = (
                q_segment_end
                - q_segment_start
            ) / BODY_DT

        else:

            q_desired = (
                q_segment_end.copy()
            )

            dq_desired = np.zeros(NUM_JOINTS)

        if not ENABLE_VELOCITY_TARGET:

            dq_desired[:] = 0.0

        # ----------------------------------------------------
        # F. Joint PD control
        # ----------------------------------------------------

        position_error = (
            q_desired - q_actual
        )

        velocity_error = (
            dq_desired - dq_actual
        )

        torque_raw = (
            KP_JOINT * position_error
            + KD_JOINT * velocity_error
        )

        torque = np.clip(
            torque_raw,
            torque_lower,
            torque_upper
        )

        saturated = (
            np.abs(torque_raw - torque)
            > 1e-9
        )

        data.ctrl[actuator_ids] = torque

        # Update acceleration and contact forces
        # for the newly applied control.

        mujoco.mj_forward(model, data)

        # ----------------------------------------------------
        # G. Contact and foot anchor analysis
        # ----------------------------------------------------

        foot_forces, contact_states = (
            read_foot_contacts()
        )

        current_feet = data.geom_xpos[
            foot_geom_ids
        ].copy()

        foot_anchor_error = np.linalg.norm(
            current_feet - foot_anchors,
            axis=1
        )

        # ----------------------------------------------------
        # H. Record data
        # ----------------------------------------------------

        history["time"].append(t)

        history["state"].append(
            int(state)
        )

        history["desired_height"].append(
            desired_height
        )

        history["desired_height_velocity"].append(
            desired_height_velocity
        )

        history["desired_height_acceleration"].append(
            desired_height_acceleration
        )

        history["base_position"].append(
            base_position.copy()
        )

        history["base_euler"].append(
            base_euler.copy()
        )

        history["base_velocity"].append(
            base_velocity.copy()
        )

        history["virtual_pose"].append(
            virtual_pose.copy()
        )

        history["body_error"].append(
            body_error.copy()
        )

        history["body_integral"].append(
            body_integral.copy()
        )

        history["q_desired"].append(
            q_desired.copy()
        )

        history["q_actual"].append(
            q_actual.copy()
        )

        history["dq_desired"].append(
            dq_desired.copy()
        )

        history["dq_actual"].append(
            dq_actual.copy()
        )

        history["torque"].append(
            torque.copy()
        )

        history["torque_raw"].append(
            torque_raw.copy()
        )

        history["saturated"].append(
            saturated.copy()
        )

        history["foot_forces"].append(
            foot_forces.copy()
        )

        history["contact_states"].append(
            contact_states.copy()
        )

        history["foot_anchor_error"].append(
            foot_anchor_error.copy()
        )

        history["ik_error"].append(
            ik_error
        )

        history["ik_iterations"].append(
            ik_iterations
        )

        history["ik_success"].append(
            ik_success
        )

        history["ik_updated"].append(
            ik_updated
        )

        # ----------------------------------------------------
        # I. Console output
        # ----------------------------------------------------

        if step % 1000 == 0:

            print(
                f"t={t:5.1f}s | "
                f"State={state.name:12s} | "
                f"Height={base_position[2]:.4f}m | "
                f"Target={desired_height:.4f}m | "
                f"Roll={np.rad2deg(base_euler[0]):6.2f}deg | "
                f"Pitch={np.rad2deg(base_euler[1]):6.2f}deg | "
                f"Contacts={np.sum(contact_states)}/4 | "
                f"IK={ik_error*1000:.3f}mm"
            )

        # ----------------------------------------------------
        # J. Physics simulation
        # ----------------------------------------------------

        mujoco.mj_step(model, data)

        if viewer is not None:

            if step % 20 == 0:

                viewer.sync()

            if REALTIME_VIEWER:

                remaining = (
                    DT
                    - (
                        time.perf_counter()
                        - step_wall_start
                    )
                )

                if remaining > 0.0:

                    time.sleep(remaining)

    else:

        completed = True


# ============================================================
# 19. Final safety check
# ============================================================

mujoco.mj_forward(model, data)

(
    final_position,
    final_euler,
    final_velocity,
    final_tilt
) = read_body_state()

if (
    not np.all(np.isfinite(data.qpos))
    or not np.all(np.isfinite(data.qvel))
):

    completed = False
    fault_reason = "Invalid final simulation state."

elif (
    final_position[2] < MIN_SAFE_HEIGHT
    or final_tilt > MAX_SAFE_TILT
    or has_nonfoot_ground_contact()
):

    completed = False
    fallen = True
    fault_reason = "Final safety check failed."

if fault_reason:

    print(
        "\nFSM transition -> FAULT"
    )

    print("Fault reason:", fault_reason)

# Stop control output after simulation.

data.ctrl[:] = 0.0

wall_time = (
    time.perf_counter() - wall_start
)

print("\n========== Simulation Finished ==========")

print("Completed:", completed)
print("Fallen:", fallen)
print("Fault reason:", fault_reason or "None")
print("Simulation time:", data.time)
print("Wall time:", wall_time)

print("IK update count:", ik_update_count)
print("IK failure count:", ik_failure_count)


# ============================================================
# 20. Convert history to NumPy arrays
# ============================================================

if len(history["time"]) == 0:

    raise RuntimeError(
        "No valid simulation data recorded. "
        f"Reason: {fault_reason}"
    )

H = {
    key: np.asarray(value)
    for key, value in history.items()
}

t = H["time"]

height = H["base_position"][:, 2]

desired_height = H["desired_height"]

height_error = (
    desired_height - height
)

roll_deg = np.rad2deg(
    H["base_euler"][:, 0]
)

pitch_deg = np.rad2deg(
    H["base_euler"][:, 1]
)

joint_error = (
    H["q_desired"]
    - H["q_actual"]
)

joint_velocity_error = (
    H["dq_desired"]
    - H["dq_actual"]
)

torque = H["torque"]

vertical_grf = (
    H["foot_forces"][:, :, 2]
)

total_fz = np.sum(
    vertical_grf,
    axis=1
)

four_foot_contact = np.all(
    H["contact_states"],
    axis=1
)

horizontal_displacement = (
    H["base_position"][:, :2]
    - initial_base_position[:2]
)

horizontal_drift = np.linalg.norm(
    horizontal_displacement,
    axis=1
)

if len(torque) > 1:

    torque_rate = np.diff(
        torque,
        axis=0
    ) / DT

else:

    torque_rate = np.zeros(
        (1, NUM_JOINTS)
    )

ik_update_mask = H[
    "ik_updated"
].astype(bool)

ik_sample_errors = H[
    "ik_error"
][ik_update_mask]


def rmse(values):

    return float(
        np.sqrt(
            np.mean(
                np.square(values)
            )
        )
    )


# ============================================================
# 21. Performance summary
# ============================================================

summary = {

    "Completed": completed,

    "Fallen": fallen,

    "Fault_Reason": fault_reason,

    "Simulation_Time_s": float(data.time),

    "Wall_Time_s": wall_time,

    "Joint_Kp": KP_JOINT,

    "Joint_Kd": KD_JOINT,

    "Interpolation_Enabled":
        ENABLE_INTERPOLATION,

    "Velocity_Target_Enabled":
        ENABLE_VELOCITY_TARGET,

    "Height_RMSE_mm":
        rmse(height_error) * 1000.0,

    "Max_Height_Error_mm":
        np.max(np.abs(height_error)) * 1000.0,

    "Roll_RMSE_deg":
        rmse(roll_deg),

    "Pitch_RMSE_deg":
        rmse(pitch_deg),

    "Joint_RMSE_rad":
        rmse(joint_error),

    "Joint_RMSE_deg":
        np.rad2deg(rmse(joint_error)),

    "Joint_Velocity_RMSE_rad_s":
        rmse(joint_velocity_error),

    "Torque_RMS_Nm":
        rmse(torque),

    "Peak_Torque_Nm":
        np.max(np.abs(torque)),

    "Torque_Rate_RMS_Nm_s":
        rmse(torque_rate),

    "Torque_Saturation_Rate_pct":
        np.mean(H["saturated"]) * 100.0,

    "Max_Drift_mm":
        np.max(horizontal_drift) * 1000.0,

    "Four_Foot_Contact_Rate_pct":
        np.mean(four_foot_contact) * 100.0,

    "IK_Update_Count":
        ik_update_count,

    "IK_Failure_Count":
        ik_failure_count,

    "IK_Success_Rate_pct":
        100.0 * (
            1.0 - ik_failure_count
            / max(ik_update_count, 1)
        ),

    "Mean_IK_Error_mm":
        np.mean(ik_sample_errors) * 1000.0
        if len(ik_sample_errors) else np.nan,

    "Max_IK_Error_mm":
        np.max(ik_sample_errors) * 1000.0
        if len(ik_sample_errors) else np.nan,

    "Mean_Total_Fz_N":
        np.mean(total_fz),

    "Support_Force_RMSE_N":
        rmse(total_fz - robot_weight),

    "Robot_Weight_N":
        robot_weight,

    "Peak_Foot_Force_N":
        np.max(vertical_grf),

    "Final_Height_m":
        final_position[2],

    "Final_Roll_deg":
        np.rad2deg(final_euler[0]),

    "Final_Pitch_deg":
        np.rad2deg(final_euler[1])
}

for i, leg in enumerate(LEG_NAMES):

    summary[f"{leg}_Mean_Fz_N"] = (
        np.mean(vertical_grf[:, i])
    )

    summary[f"{leg}_Contact_Rate_pct"] = (
        np.mean(
            H["contact_states"][:, i]
        ) * 100.0
    )

    summary[f"{leg}_Max_Anchor_Error_mm"] = (
        np.max(
            H["foot_anchor_error"][:, i]
        ) * 1000.0
    )

print("\n========== Performance Summary ==========")

for key, value in summary.items():

    if isinstance(
        value,
        (float, np.floating)
    ):

        print(
            f"{key:38s}: {value:.6f}"
        )

    else:

        print(
            f"{key:38s}: {value}"
        )


# ============================================================
# 22. Per-phase performance
# ============================================================

PHASES = [

    ("Initial_Crouch", 0.0, 3.0),

    ("Stand_Up_1", 3.0, 7.0),

    ("Stand_1", 7.0, 12.0),

    ("Crouch_Down", 12.0, 16.0),

    ("Crouch_Hold", 16.0, 19.0),

    ("Stand_Up_2", 19.0, 23.0),

    ("Final_Stand", 23.0, 30.0)
]

phase_results = []

print("\n========== Phase Performance ==========")

for phase_name, start, end in PHASES:

    mask = (
        (t >= start)
        & (t < end)
    )

    if not np.any(mask):

        continue

    result = {

        "Phase": phase_name,

        "Start_s": start,

        "End_s": end,

        "Recorded_Duration_s":
            np.sum(mask) * DT,

        "Height_RMSE_mm":
            rmse(height_error[mask]) * 1000.0,

        "Max_Height_Error_mm":
            np.max(
                np.abs(height_error[mask])
            ) * 1000.0,

        "Roll_RMSE_deg":
            rmse(roll_deg[mask]),

        "Pitch_RMSE_deg":
            rmse(pitch_deg[mask]),

        "Joint_RMSE_deg":
            np.rad2deg(
                rmse(joint_error[mask])
            ),

        "Peak_Torque_Nm":
            np.max(
                np.abs(torque[mask])
            ),

        "Mean_Total_Fz_N":
            np.mean(total_fz[mask]),

        "Support_Force_RMSE_N":
            rmse(
                total_fz[mask]
                - robot_weight
            ),

        "Four_Foot_Contact_Rate_pct":
            np.mean(
                four_foot_contact[mask]
            ) * 100.0,

        "Max_Drift_mm":
            np.max(
                horizontal_drift[mask]
            ) * 1000.0
    }

    phase_results.append(result)

    print(
        f"{phase_name:18s} | "
        f"Height RMSE="
        f"{result['Height_RMSE_mm']:.3f}mm | "
        f"Peak torque="
        f"{result['Peak_Torque_Nm']:.3f}Nm | "
        f"Contact="
        f"{result['Four_Foot_Contact_Rate_pct']:.1f}%"
    )


# ============================================================
# 23. Save CSV and raw data
# ============================================================

summary_path = (
    OUTPUT_DIR / "fsm_summary.csv"
)

with open(
    summary_path,
    "w",
    newline="",
    encoding="utf-8-sig"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=list(summary.keys())
    )

    writer.writeheader()
    writer.writerow(summary)

phase_path = (
    OUTPUT_DIR / "phase_summary.csv"
)

if phase_results:

    with open(
        phase_path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(
                phase_results[0].keys()
            )
        )

        writer.writeheader()

        writer.writerows(
            phase_results
        )

np.savez_compressed(

    OUTPUT_DIR / "fsm_history.npz",

    **H,

    joint_names=np.asarray(JOINT_NAMES),

    leg_names=np.asarray(LEG_NAMES),

    foot_anchors=foot_anchors,

    robot_mass=robot_mass,

    robot_weight=robot_weight,

    torque_lower=torque_lower,

    torque_upper=torque_upper,

    dt=DT
)


# ============================================================
# 24. Plot configuration
# ============================================================

plt.rcParams.update({

    "font.family": "DejaVu Sans",

    "font.size": 10,

    "axes.grid": True,

    "grid.alpha": 0.25,

    "axes.spines.top": False,

    "axes.spines.right": False
})

PHASE_BOUNDARIES = [
    3, 7, 12, 16, 19, 23
]

figure_count = 0


def add_phase_lines(ax):

    for boundary in PHASE_BOUNDARIES:

        if boundary <= t[-1]:

            ax.axvline(
                boundary,
                color="gray",
                linestyle=":",
                alpha=0.6
            )

    ax.set_xlim(
        0.0,
        max(t[-1], DT)
    )


def save_figure(fig, filename):

    global figure_count

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / f"{filename}.pdf",
        bbox_inches="tight"
    )

    fig.savefig(
        OUTPUT_DIR / f"{filename}.png",
        dpi=180,
        bbox_inches="tight"
    )

    plt.close(fig)

    figure_count += 1

    print("Saved:", filename)


print("\n========== Generating Figures ==========")


# ============================================================
# Figure 01 - FSM states
# ============================================================

fig, ax = plt.subplots(
    figsize=(12, 4)
)

ax.step(
    t,
    H["state"],
    where="post",
    linewidth=2
)

ax.set_yticks(
    [0, 1, 2, 3]
)

ax.set_yticklabels([
    "CROUCH",
    "STAND_UP",
    "STAND",
    "CROUCH_DOWN"
])

ax.set_xlabel("Time (s)")
ax.set_title("Finite State Machine")

add_phase_lines(ax)

save_figure(
    fig,
    "01_FSM_States"
)


# ============================================================
# Figure 02 - Quintic trajectory
# ============================================================

fig, axes = plt.subplots(
    3, 1,
    figsize=(12, 9),
    sharex=True
)

axes[0].plot(
    t,
    desired_height
)

axes[0].set_ylabel(
    "Height (m)"
)

axes[1].plot(
    t,
    H["desired_height_velocity"]
)

axes[1].set_ylabel(
    "Velocity (m/s)"
)

axes[2].plot(
    t,
    H["desired_height_acceleration"]
)

axes[2].set_ylabel(
    "Acceleration (m/s²)"
)

axes[2].set_xlabel("Time (s)")

for ax in axes:

    add_phase_lines(ax)

fig.suptitle(
    "Quintic Body Height Trajectory"
)

save_figure(
    fig,
    "02_Quintic_Trajectory"
)


# ============================================================
# Figure 03 - Body height tracking
# ============================================================

fig, ax = plt.subplots(
    figsize=(12, 5)
)

ax.plot(
    t,
    desired_height,
    "--",
    label="Desired height"
)

ax.plot(
    t,
    height,
    label="Actual height"
)

ax.plot(
    t,
    H["virtual_pose"][:, 0],
    alpha=0.8,
    label="Virtual IK height"
)

ax.set_ylabel("Height (m)")
ax.set_xlabel("Time (s)")

ax.set_title(
    "Body Height Tracking"
)

ax.legend()

add_phase_lines(ax)

save_figure(
    fig,
    "03_Body_Height_Tracking"
)


# ============================================================
# Figure 04 - Body height error
# ============================================================

fig, ax = plt.subplots(
    figsize=(12, 4)
)

ax.plot(
    t,
    height_error * 1000.0
)

ax.axhline(
    0.0,
    color="gray",
    linestyle="--"
)

ax.set_ylabel("Height error (mm)")
ax.set_xlabel("Time (s)")

ax.set_title(
    "Body Height Tracking Error"
)

add_phase_lines(ax)

save_figure(
    fig,
    "04_Body_Height_Error"
)


# ============================================================
# Figure 05 - Body orientation
# ============================================================

fig, axes = plt.subplots(
    2, 1,
    figsize=(12, 6),
    sharex=True
)

axes[0].plot(t, roll_deg)
axes[0].set_ylabel("Roll (deg)")

axes[1].plot(t, pitch_deg)
axes[1].set_ylabel("Pitch (deg)")
axes[1].set_xlabel("Time (s)")

for ax in axes:

    ax.axhline(
        0.0,
        color="gray",
        linestyle="--"
    )

    add_phase_lines(ax)

fig.suptitle(
    "Body Orientation Stability"
)

save_figure(
    fig,
    "05_Body_Orientation"
)


# ============================================================
# Figure 06 - Horizontal drift
# ============================================================

fig, axes = plt.subplots(
    2, 1,
    figsize=(12, 6),
    sharex=True
)

axes[0].plot(
    t,
    horizontal_displacement[:, 0] * 1000,
    label="X"
)

axes[0].plot(
    t,
    horizontal_displacement[:, 1] * 1000,
    label="Y"
)

axes[0].set_ylabel(
    "Displacement (mm)"
)

axes[0].legend()

axes[1].plot(
    t,
    horizontal_drift * 1000
)

axes[1].set_ylabel("Drift (mm)")
axes[1].set_xlabel("Time (s)")

for ax in axes:

    add_phase_lines(ax)

save_figure(
    fig,
    "06_Horizontal_Drift"
)


# ============================================================
# Figure 07 - Joint position tracking
# ============================================================

fig, axes = plt.subplots(
    4, 3,
    figsize=(15, 12),
    sharex=True
)

for i, ax in enumerate(axes.flat):

    ax.plot(
        t,
        np.rad2deg(
            H["q_desired"][:, i]
        ),
        "--",
        label="Desired"
    )

    ax.plot(
        t,
        np.rad2deg(
            H["q_actual"][:, i]
        ),
        label="Actual"
    )

    ax.set_title(
        JOINT_NAMES[i]
    )

    ax.set_ylabel("Angle (deg)")

    add_phase_lines(ax)

    if i >= 9:

        ax.set_xlabel("Time (s)")

axes[0, 0].legend()

save_figure(
    fig,
    "07_Joint_Position_Tracking"
)


# ============================================================
# Figure 08 - Joint tracking errors
# ============================================================

fig, axes = plt.subplots(
    4, 3,
    figsize=(15, 12),
    sharex=True
)

for i, ax in enumerate(axes.flat):

    ax.plot(
        t,
        np.rad2deg(
            joint_error[:, i]
        )
    )

    ax.axhline(
        0.0,
        color="gray",
        linestyle="--"
    )

    ax.set_title(
        JOINT_NAMES[i]
    )

    ax.set_ylabel("Error (deg)")

    add_phase_lines(ax)

    if i >= 9:

        ax.set_xlabel("Time (s)")

save_figure(
    fig,
    "08_Joint_Tracking_Errors"
)


# ============================================================
# Figure 09 - Joint velocity tracking
# ============================================================

fig, axes = plt.subplots(
    4, 3,
    figsize=(15, 12),
    sharex=True
)

for i, ax in enumerate(axes.flat):

    ax.plot(
        t,
        H["dq_desired"][:, i],
        "--",
        label="Desired"
    )

    ax.plot(
        t,
        H["dq_actual"][:, i],
        alpha=0.8,
        label="Actual"
    )

    ax.set_title(
        JOINT_NAMES[i]
    )

    ax.set_ylabel("Velocity (rad/s)")

    add_phase_lines(ax)

    if i >= 9:

        ax.set_xlabel("Time (s)")

axes[0, 0].legend()

save_figure(
    fig,
    "09_Joint_Velocity_Tracking"
)


# ============================================================
# Figure 10 - Joint torques
# ============================================================

fig, axes = plt.subplots(
    4, 3,
    figsize=(15, 12),
    sharex=True
)

for i, ax in enumerate(axes.flat):

    ax.plot(
        t,
        torque[:, i]
    )

    if np.isfinite(torque_upper[i]):

        ax.axhline(
            torque_upper[i],
            color="red",
            linestyle="--",
            alpha=0.5
        )

    if np.isfinite(torque_lower[i]):

        ax.axhline(
            torque_lower[i],
            color="red",
            linestyle="--",
            alpha=0.5
        )

    ax.set_title(
        JOINT_NAMES[i]
    )

    ax.set_ylabel("Torque (Nm)")

    add_phase_lines(ax)

    if i >= 9:

        ax.set_xlabel("Time (s)")

save_figure(
    fig,
    "10_Joint_Torques"
)


# ============================================================
# Figure 11 - IK convergence
# ============================================================

fig, axes = plt.subplots(
    3, 1,
    figsize=(12, 8),
    sharex=True
)

axes[0].plot(
    t,
    H["ik_error"] * 1000
)

axes[0].axhline(
    IK_TOLERANCE * 1000,
    color="red",
    linestyle="--",
    label="IK tolerance"
)

axes[0].set_ylabel(
    "Residual (mm)"
)

axes[0].legend()

axes[1].plot(
    t,
    H["ik_iterations"]
)

axes[1].set_ylabel(
    "Iterations"
)

axes[2].step(
    t,
    H["ik_success"].astype(int),
    where="post"
)

axes[2].set_ylabel(
    "IK success"
)

axes[2].set_yticks([0, 1])
axes[2].set_xlabel("Time (s)")

for ax in axes:

    add_phase_lines(ax)

save_figure(
    fig,
    "11_IK_Convergence"
)


# ============================================================
# Figure 12 - Foot anchor errors
# ============================================================

fig, axes = plt.subplots(
    2, 2,
    figsize=(12, 7),
    sharex=True
)

for i, ax in enumerate(axes.flat):

    ax.plot(
        t,
        H["foot_anchor_error"][:, i]
        * 1000.0
    )

    ax.set_title(
        LEG_NAMES[i]
    )

    ax.set_ylabel(
        "Anchor error (mm)"
    )

    add_phase_lines(ax)

    if i >= 2:

        ax.set_xlabel("Time (s)")

save_figure(
    fig,
    "12_Foot_Anchor_Errors"
)


# ============================================================
# Figure 13 - Vertical GRF
# ============================================================

fig, axes = plt.subplots(
    2, 2,
    figsize=(12, 7),
    sharex=True
)

for i, ax in enumerate(axes.flat):

    ax.plot(
        t,
        vertical_grf[:, i]
    )

    ax.axhline(
        robot_weight / 4.0,
        color="gray",
        linestyle="--"
    )

    ax.set_title(
        LEG_NAMES[i]
    )

    ax.set_ylabel(
        "Vertical GRF (N)"
    )

    add_phase_lines(ax)

    if i >= 2:

        ax.set_xlabel("Time (s)")

save_figure(
    fig,
    "13_Vertical_GRF"
)


# ============================================================
# Figure 14 - Total support force
# ============================================================

fig, ax = plt.subplots(
    figsize=(12, 5)
)

ax.plot(
    t,
    total_fz,
    label="Total vertical GRF"
)

ax.axhline(
    robot_weight,
    color="gray",
    linestyle="--",
    label="Robot weight"
)

ax.set_ylabel("Force (N)")
ax.set_xlabel("Time (s)")

ax.legend()

add_phase_lines(ax)

save_figure(
    fig,
    "14_Total_Support_Force"
)


# ============================================================
# Figure 15 - Foot contact states
# ============================================================

fig, ax = plt.subplots(
    figsize=(12, 4)
)

image = ax.imshow(

    H["contact_states"].T.astype(int),

    aspect="auto",

    interpolation="nearest",

    cmap="Blues",

    vmin=0,

    vmax=1,

    extent=[
        0,
        t[-1] + DT,
        3.5,
        -0.5
    ]
)

ax.set_yticks(
    range(4)
)

ax.set_yticklabels(
    LEG_NAMES
)

ax.set_xlabel("Time (s)")

ax.set_title(
    "Foot Contact States"
)

colorbar = fig.colorbar(
    image,
    ax=ax,
    ticks=[0, 1]
)

colorbar.ax.set_yticklabels([
    "Swing",
    "Contact"
])

add_phase_lines(ax)

save_figure(
    fig,
    "15_Contact_States"
)


# ============================================================
# Figure 16 - Body integral terms
# ============================================================

fig, axes = plt.subplots(
    3, 1,
    figsize=(12, 8),
    sharex=True
)

axes[0].plot(
    t,
    H["body_integral"][:, 0]
)

axes[0].set_ylabel(
    "Height integral (m s)"
)

axes[1].plot(
    t,
    np.rad2deg(
        H["body_integral"][:, 1]
    )
)

axes[1].set_ylabel(
    "Roll integral (deg s)"
)

axes[2].plot(
    t,
    np.rad2deg(
        H["body_integral"][:, 2]
    )
)

axes[2].set_ylabel(
    "Pitch integral (deg s)"
)

axes[2].set_xlabel("Time (s)")

for ax in axes:

    add_phase_lines(ax)

save_figure(
    fig,
    "16_Body_Integral_Terms"
)


# ============================================================
# Figure 17 - Torque rate
# ============================================================

fig, axes = plt.subplots(
    2, 1,
    figsize=(12, 6),
    sharex=True
)

axes[0].plot(
    t,
    np.max(
        np.abs(torque),
        axis=1
    )
)

axes[0].set_ylabel(
    "Peak torque (Nm)"
)

if len(t) > 1:

    axes[1].plot(
        t[1:],
        np.sqrt(
            np.mean(
                torque_rate**2,
                axis=1
            )
        )
    )

axes[1].set_ylabel(
    "Torque rate RMS (Nm/s)"
)

axes[1].set_xlabel("Time (s)")

for ax in axes:

    add_phase_lines(ax)

save_figure(
    fig,
    "17_Torque_Rate"
)


# ============================================================
# Figure 18 - Phase performance comparison
# ============================================================

if phase_results:

    phase_names = [
        item["Phase"]
        for item in phase_results
    ]

    phase_height_rmse = [
        item["Height_RMSE_mm"]
        for item in phase_results
    ]

    phase_peak_torque = [
        item["Peak_Torque_Nm"]
        for item in phase_results
    ]

    phase_force_rmse = [
        item["Support_Force_RMSE_N"]
        for item in phase_results
    ]

    fig, axes = plt.subplots(
        3, 1,
        figsize=(12, 10)
    )

    axes[0].bar(
        phase_names,
        phase_height_rmse
    )

    axes[0].set_ylabel(
        "Height RMSE (mm)"
    )

    axes[1].bar(
        phase_names,
        phase_peak_torque
    )

    axes[1].set_ylabel(
        "Peak torque (Nm)"
    )

    axes[2].bar(
        phase_names,
        phase_force_rmse
    )

    axes[2].set_ylabel(
        "Support force RMSE (N)"
    )

    for ax in axes:

        ax.tick_params(
            axis="x",
            rotation=15
        )

    save_figure(
        fig,
        "18_Phase_Performance"
    )


# ============================================================
# Figure 19 - Startup transient
# ============================================================

startup_mask = t <= 1.0

fig, axes = plt.subplots(
    3, 1,
    figsize=(12, 8),
    sharex=True
)

axes[0].plot(
    t[startup_mask],
    height_error[startup_mask]
    * 1000.0
)

axes[0].set_ylabel(
    "Height error (mm)"
)

for i, leg in enumerate(LEG_NAMES):

    axes[1].plot(
        t[startup_mask],
        vertical_grf[startup_mask, i],
        label=leg
    )

axes[1].set_ylabel(
    "Vertical GRF (N)"
)

axes[1].legend()

axes[2].plot(
    t[startup_mask],
    np.max(
        np.abs(
            torque[startup_mask]
        ),
        axis=1
    )
)

axes[2].set_ylabel(
    "Peak torque (Nm)"
)

axes[2].set_xlabel(
    "Time (s)"
)

save_figure(
    fig,
    "19_Startup_Transient"
)


# ============================================================
# 25. Finish
# ============================================================

print("\n" + "=" * 70)

print(
    "V6.3.6 FSM Stand-up Control Finished"
)

print("=" * 70)

print(
    "Output directory:",
    OUTPUT_DIR
)

print("Summary:", summary_path)

print("Phase summary:", phase_path)

print("Raw data: fsm_history.npz")

print(
    f"Generated {figure_count} figures."
)

print("Completed:", completed)

print("Fallen:", fallen)

print(
    "Fault reason:",
    fault_reason or "None"
)

print("=" * 70)
