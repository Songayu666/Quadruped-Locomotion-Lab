
"""
V6.3.5 - Go2 Body Pose Control

控制目标：
1. 身体高度闭环控制
2. Roll 横滚角闭环控制
3. Pitch 俯仰角闭环控制
4. 基于雅可比矩阵的数值逆运动学
5. 身体 PI 外环 + 关节 PD 内环

Simulation frequency: 1000 Hz
Body control frequency: 100 Hz
Simulation duration: 30 s
"""

# ============================================================
# 1. Import libraries
# ============================================================

import time
import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

import mujoco
import mujoco.viewer


# ============================================================
# 2. File paths
# ============================================================

CURRENT_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    Path(__file__).resolve().parents[3] / "third_party" / "mujoco_menagerie"
    / "unitree_go2"
    / "scene.xml"
)

OUTPUT_DIR = CURRENT_DIR / "results_v6_3_5"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}"
    )


# ============================================================
# 3. Simulation parameters
# ============================================================

DT = 0.001

TOTAL_TIME = 30.0

NUM_STEPS = int(TOTAL_TIME / DT)

CONTROL_FREQUENCY = 1.0 / DT

BODY_CONTROL_FREQUENCY = 100

BODY_CONTROL_INTERVAL = int(
    CONTROL_FREQUENCY / BODY_CONTROL_FREQUENCY
)

BODY_DT = DT * BODY_CONTROL_INTERVAL

ENABLE_VIEWER = True

# True: real-time visualization
# False: run as fast as possible
REAL_TIME = True

VIEWER_INTERVAL = 20

SAVE_PNG = True

SAVE_PDF = True


# ============================================================
# 4. Joint PD controller parameters
# ============================================================

JOINT_KP = 200.0

JOINT_KD = 5.0

# Joint target velocity limit
MAX_TARGET_VELOCITY = 2.0

# Smooth gain startup
GAIN_RAMP_TIME = 0.5

# Torque rate limit: Nm/s
TORQUE_RATE_LIMIT = 1000.0


# ============================================================
# 5. Body PI controller parameters
# ============================================================

# Body state order:
# [height, roll, pitch]

BODY_KP = np.array([
    0.6,       # Height
    0.8,       # Roll
    0.8        # Pitch
])

BODY_KI = np.array([
    1.0,       # Height
    1.2,       # Roll
    1.2        # Pitch
])

# Integral limits

INTEGRAL_LIMIT = np.array([
    0.04,
    np.deg2rad(8.0),
    np.deg2rad(8.0)
])

# Maximum outer-loop corrections

CORRECTION_LIMIT = np.array([
    0.025,
    np.deg2rad(5.0),
    np.deg2rad(5.0)
])

# Safe virtual body pose limits

MIN_BODY_HEIGHT = 0.20

MAX_BODY_HEIGHT = 0.33

MAX_BODY_ANGLE = np.deg2rad(12.0)


# ============================================================
# 6. Inverse kinematics parameters
# ============================================================

IK_MAX_ITERATIONS = 30

IK_TOLERANCE = 1e-4

IK_DAMPING = 0.015

IK_STEP_SIZE = 0.8

IK_MAX_JOINT_STEP = 0.15

IK_JOINT_MARGIN = 0.02


# ============================================================
# 7. Robot names
# ============================================================

LEG_NAMES = [
    "FL",
    "FR",
    "RL",
    "RR"
]

JOINT_TYPES = [
    "hip",
    "thigh",
    "calf"
]

JOINT_NAMES = [
    f"{leg}_{joint}_joint"
    for leg in LEG_NAMES
    for joint in JOINT_TYPES
]

# Actual geom names in Unitree Go2 model

FOOT_GEOM_NAMES = {
    "FL": "FL",
    "FR": "FR",
    "RL": "RL",
    "RR": "RR"
}


# ============================================================
# 8. Load MuJoCo model
# ============================================================

model = mujoco.MjModel.from_xml_path(
    str(MODEL_PATH)
)

model.opt.timestep = DT

model.opt.gravity[:] = [
    0.0,
    0.0,
    -9.81
]

data = mujoco.MjData(model)

# Independent data object for IK.
# IK calculations will not modify the actual simulation.

ik_data = mujoco.MjData(model)


print("=" * 70)
print("V6.3.5 - Go2 Body Pose Control")
print("=" * 70)

print("MuJoCo version:", mujoco.__version__)
print("Model path:", MODEL_PATH)

print("\n========== Model Information ==========")

print("nq =", model.nq)
print("nv =", model.nv)
print("nu =", model.nu)

print("Simulation timestep:", DT)
print("Joint control frequency:", CONTROL_FREQUENCY)
print("Body control frequency:", BODY_CONTROL_FREQUENCY)
print("Simulation duration:", TOTAL_TIME)
print("Simulation steps:", NUM_STEPS)


# ============================================================
# 9. Find floating base
# ============================================================

free_joint_ids = [
    j
    for j in range(model.njnt)
    if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE
]

if len(free_joint_ids) != 1:
    raise RuntimeError(
        "Expected exactly one floating base joint."
    )

base_joint_id = free_joint_ids[0]

base_body_id = int(
    model.jnt_bodyid[base_joint_id]
)

base_qpos_adr = int(
    model.jnt_qposadr[base_joint_id]
)

base_qvel_adr = int(
    model.jnt_dofadr[base_joint_id]
)

robot_mass = float(
    model.body_subtreemass[base_body_id]
)

robot_weight = robot_mass * 9.81

print("\n========== Robot Information ==========")

print("Robot mass:", robot_mass, "kg")
print("Robot weight:", robot_weight, "N")
print("Equal foot load:", robot_weight / 4, "N")


# ============================================================
# 10. Joint and actuator mapping
# ============================================================

joint_ids = []

qpos_indices = []

qvel_indices = []

actuator_indices = []

joint_lower_limits = []

joint_upper_limits = []

torque_lower_limits = []

torque_upper_limits = []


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

    actuator_candidates = [
        a
        for a in range(model.nu)
        if (
            model.actuator_trntype[a]
            == mujoco.mjtTrn.mjTRN_JOINT
            and model.actuator_trnid[a, 0] == joint_id
        )
    ]

    if len(actuator_candidates) != 1:
        raise RuntimeError(
            f"Invalid actuator mapping: {joint_name}"
        )

    actuator_id = actuator_candidates[0]

    # Validate direct torque actuator assumptions.

    if not np.isclose(
        model.actuator_gear[actuator_id, 0],
        1.0
    ):
        raise RuntimeError(
            f"Non-unit actuator gear: {joint_name}"
        )

    if (
        model.actuator_gaintype[actuator_id]
        != mujoco.mjtGain.mjGAIN_FIXED
        or not np.isclose(
            model.actuator_gainprm[actuator_id, 0],
            1.0
        )
    ):
        raise RuntimeError(
            f"Unexpected actuator gain: {joint_name}"
        )

    if (
        model.actuator_biastype[actuator_id]
        != mujoco.mjtBias.mjBIAS_NONE
    ):
        raise RuntimeError(
            f"Unexpected actuator bias: {joint_name}"
        )

    if (
        model.actuator_dyntype[actuator_id]
        != mujoco.mjtDyn.mjDYN_NONE
    ):
        raise RuntimeError(
            f"Unexpected actuator dynamics: {joint_name}"
        )

    qpos_id = int(
        model.jnt_qposadr[joint_id]
    )

    qvel_id = int(
        model.jnt_dofadr[joint_id]
    )

    joint_ids.append(joint_id)

    qpos_indices.append(qpos_id)

    qvel_indices.append(qvel_id)

    actuator_indices.append(actuator_id)

    if model.jnt_limited[joint_id]:

        q_min, q_max = model.jnt_range[joint_id]

        joint_lower_limits.append(
            q_min + IK_JOINT_MARGIN
        )

        joint_upper_limits.append(
            q_max - IK_JOINT_MARGIN
        )

    else:

        joint_lower_limits.append(-np.inf)

        joint_upper_limits.append(np.inf)

    tau_min = -30.0
    tau_max = 30.0

    # Use actual model control limits when available.

    if model.actuator_ctrllimited[actuator_id]:

        tau_min, tau_max = (
            model.actuator_ctrlrange[actuator_id]
        )

    # Also respect actuator force limits.

    if model.actuator_forcelimited[actuator_id]:

        force_min, force_max = (
            model.actuator_forcerange[actuator_id]
        )

        tau_min = max(tau_min, force_min)
        tau_max = min(tau_max, force_max)

    torque_lower_limits.append(tau_min)

    torque_upper_limits.append(tau_max)

    print(
        f"{joint_name:22s}"
        f" qpos={qpos_id:2d}"
        f" qvel={qvel_id:2d}"
        f" actuator={actuator_id:2d}"
    )


joint_ids = np.array(joint_ids, dtype=int)

qpos_indices = np.array(qpos_indices, dtype=int)

qvel_indices = np.array(qvel_indices, dtype=int)

actuator_indices = np.array(
    actuator_indices,
    dtype=int
)

joint_lower_limits = np.array(
    joint_lower_limits
)

joint_upper_limits = np.array(
    joint_upper_limits
)

torque_lower_limits = np.array(
    torque_lower_limits
)

torque_upper_limits = np.array(
    torque_upper_limits
)


# ============================================================
# 11. Foot geometry mapping
# ============================================================

foot_geom_ids = {}

foot_body_ids = {}

print("\n========== Foot Mapping ==========")

for leg in LEG_NAMES:

    geom_name = FOOT_GEOM_NAMES[leg]

    geom_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_GEOM,
        geom_name
    )

    if geom_id < 0:

        raise RuntimeError(
            f"Foot geom not found: {geom_name}"
        )

    foot_geom_ids[leg] = geom_id

    foot_body_ids[leg] = int(
        model.geom_bodyid[geom_id]
    )

    print(
        f"{leg}: geom={geom_id}, "
        f"body={foot_body_ids[leg]}"
    )


# ============================================================
# 12. Ground geometry mapping
# ============================================================

ground_geom_ids = {
    g
    for g in range(model.ngeom)
    if (
        model.geom_bodyid[g] == 0
        and model.geom_type[g]
        == mujoco.mjtGeom.mjGEOM_PLANE
    )
}

if not ground_geom_ids:

    raise RuntimeError(
        "Ground plane geometry not found."
    )

foot_id_to_index = {
    foot_geom_ids[leg]: i
    for i, leg in enumerate(LEG_NAMES)
}


# ============================================================
# 13. Rotation functions
# ============================================================

def quaternion_to_euler(quaternion):

    """
    MuJoCo quaternion order: [w, x, y, z]

    Return:
        roll, pitch, yaw (radians)
    """

    quat = np.asarray(
        quaternion,
        dtype=float
    )

    quat = quat / np.linalg.norm(quat)

    w, x, y, z = quat

    roll = np.arctan2(
        2.0 * (w * x + y * z),
        1.0 - 2.0 * (x * x + y * y)
    )

    sin_pitch = 2.0 * (
        w * y - z * x
    )

    pitch = np.arcsin(
        np.clip(sin_pitch, -1.0, 1.0)
    )

    yaw = np.arctan2(
        2.0 * (w * z + x * y),
        1.0 - 2.0 * (y * y + z * z)
    )

    return np.array([
        roll,
        pitch,
        yaw
    ])


def euler_to_quaternion(roll, pitch, yaw):

    """
    Euler angles to quaternion.
    Rotation convention: ZYX.
    """

    cr = np.cos(roll / 2.0)
    sr = np.sin(roll / 2.0)

    cp = np.cos(pitch / 2.0)
    sp = np.sin(pitch / 2.0)

    cy = np.cos(yaw / 2.0)
    sy = np.sin(yaw / 2.0)

    quaternion = np.array([

        cr * cp * cy + sr * sp * sy,

        sr * cp * cy - cr * sp * sy,

        cr * sp * cy + sr * cp * sy,

        cr * cp * sy - sr * sp * cy

    ])

    return quaternion / np.linalg.norm(
        quaternion
    )


def get_body_state(sim_data):

    position = sim_data.qpos[
        base_qpos_adr:
        base_qpos_adr + 3
    ].copy()

    quaternion = sim_data.qpos[
        base_qpos_adr + 3:
        base_qpos_adr + 7
    ].copy()

    euler = quaternion_to_euler(
        quaternion
    )

    return position, euler


# ============================================================
# 14. Initial robot configuration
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
        base_qpos_adr:
        base_qpos_adr + 3
    ] = [0.0, 0.0, 0.27]

    data.qpos[
        base_qpos_adr + 3:
        base_qpos_adr + 7
    ] = [1.0, 0.0, 0.0, 0.0]

    data.qpos[qpos_indices] = np.tile(
        [0.0, 0.9, -1.8],
        4
    )


data.qvel[:] = 0.0

data.ctrl[:] = 0.0

data.qfrc_applied[:] = 0.0

data.xfrc_applied[:] = 0.0

mujoco.mj_forward(model, data)


initial_qpos = data.qpos.copy()

initial_joint_positions = data.qpos[
    qpos_indices
].copy()

initial_base_position, initial_euler = (
    get_body_state(data)
)

initial_yaw = initial_euler[2]

HOME_HEIGHT = initial_base_position[2]

print("\n========== Initial Configuration ==========")

print(
    "Initial base position:",
    initial_base_position
)

print(
    "Initial body angles (deg):",
    np.rad2deg(initial_euler)
)

print(
    "Initial joint positions:",
    initial_joint_positions
)


# ============================================================
# 15. Record initial foot anchors
# ============================================================

# These are foot geometry center positions in world frame.
# They are used as approximate fixed stance anchors.

foot_anchors = np.zeros((4, 3))

for i, leg in enumerate(LEG_NAMES):

    geom_id = foot_geom_ids[leg]

    foot_anchors[i] = (
        data.geom_xpos[geom_id].copy()
    )

print("\n========== Foot Anchors ==========")

for i, leg in enumerate(LEG_NAMES):

    print(
        f"{leg}: {foot_anchors[i]}"
    )


# ============================================================
# 16. Smooth body reference trajectory
# ============================================================

def smoothstep(s):

    """
    Quintic interpolation.

    Position, velocity and acceleration
    are continuous at both endpoints.
    """

    s = np.clip(s, 0.0, 1.0)

    return (
        10.0 * s ** 3
        - 15.0 * s ** 4
        + 6.0 * s ** 5
    )


# Each row:
# time, height, roll(deg), pitch(deg)

WAYPOINTS = np.array([

    [0.0,  HOME_HEIGHT, 0.0,  0.0],

    [3.0,  HOME_HEIGHT, 0.0,  0.0],

    [6.0,  0.30,        0.0,  0.0],

    [9.0,  0.24,        0.0,  0.0],

    [12.0, HOME_HEIGHT, 0.0,  0.0],

    [15.0, HOME_HEIGHT, 5.0,  0.0],

    [18.0, HOME_HEIGHT, -5.0, 0.0],

    [21.0, HOME_HEIGHT, 0.0,  0.0],

    [24.0, HOME_HEIGHT, 0.0,  5.0],

    [27.0, HOME_HEIGHT, 0.0, -5.0],

    [30.0, HOME_HEIGHT, 0.0,  0.0]

])


def get_body_reference(t):

    """
    Return desired:
        [height, roll, pitch]

    Angles are converted to radians.
    """

    if t >= WAYPOINTS[-1, 0]:

        result = WAYPOINTS[-1, 1:].copy()

        result[1:] = np.deg2rad(
            result[1:]
        )

        return result

    for i in range(len(WAYPOINTS) - 1):

        t0 = WAYPOINTS[i, 0]

        t1 = WAYPOINTS[i + 1, 0]

        if t0 <= t < t1:

            start = WAYPOINTS[i, 1:]

            end = WAYPOINTS[i + 1, 1:]

            s = (t - t0) / (t1 - t0)

            alpha = smoothstep(s)

            result = (
                start + alpha * (end - start)
            )

            result[1:] = np.deg2rad(
                result[1:]
            )

            return result

    return np.array([
        HOME_HEIGHT,
        0.0,
        0.0
    ])


# ============================================================
# 17. Body outer-loop controller
# ============================================================

body_integral = np.zeros(3)


def body_pose_controller(
    reference,
    actual,
    integral
):

    """
    Body PI controller.

    Input:
        reference: desired body pose
        actual: measured body pose
        integral: accumulated error

    Output:
        virtual_pose: corrected body pose for IK
        integral: updated integral
        error: body pose error
    """

    error = reference - actual

    candidate_integral = np.clip(

        integral + error * BODY_DT,

        -INTEGRAL_LIMIT,

        INTEGRAL_LIMIT

    )

    candidate_correction = (

        BODY_KP * error

        + BODY_KI * candidate_integral

    )

    # Conditional integration anti-windup.

    lower = np.maximum(
        -CORRECTION_LIMIT,
        np.array([
            MIN_BODY_HEIGHT,
            -MAX_BODY_ANGLE,
            -MAX_BODY_ANGLE
        ]) - reference
    )

    upper = np.minimum(
        CORRECTION_LIMIT,
        np.array([
            MAX_BODY_HEIGHT,
            MAX_BODY_ANGLE,
            MAX_BODY_ANGLE
        ]) - reference
    )

    saturated_high = (
        candidate_correction > upper
    )

    saturated_low = (
        candidate_correction < lower
    )

    block_integration = (

        (saturated_high & (error > 0))

        | (saturated_low & (error < 0))

    )

    integral = np.where(

        block_integration,

        integral,

        candidate_integral

    )

    correction = (

        BODY_KP * error

        + BODY_KI * integral

    )

    correction = np.clip(
        correction,
        lower,
        upper
    )

    virtual_pose = reference + correction

    return virtual_pose, integral, error


# ============================================================
# 18. Numerical inverse kinematics
# ============================================================

def solve_inverse_kinematics(
    virtual_pose,
    q_seed
):

    """
    Find joint angles that maintain the original
    foot anchors while achieving a virtual body pose.

    The floating base is fixed at the desired pose
    inside ik_data, not in the real simulation.

    Damped Least Squares:

        delta_q =
            J.T @ inv(J @ J.T + lambda^2 I) @ error
    """

    height, roll, pitch = virtual_pose

    # Reset independent IK state.

    ik_data.qpos[:] = initial_qpos

    ik_data.qvel[:] = 0.0

    # Set virtual base position.

    ik_data.qpos[
        base_qpos_adr:
        base_qpos_adr + 3
    ] = [

        initial_base_position[0],

        initial_base_position[1],

        height

    ]

    # Set virtual base orientation.

    ik_data.qpos[
        base_qpos_adr + 3:
        base_qpos_adr + 7
    ] = euler_to_quaternion(

        roll,

        pitch,

        initial_yaw

    )

    q_solution = np.clip(

        q_seed.copy(),

        joint_lower_limits,

        joint_upper_limits

    )

    ik_data.qpos[qpos_indices] = q_solution

    jacp = np.zeros((3, model.nv))

    jacr = np.zeros((3, model.nv))

    max_error = np.inf

    for iteration in range(
        IK_MAX_ITERATIONS
    ):

        mujoco.mj_kinematics(
            model,
            ik_data
        )

        mujoco.mj_comPos(
            model,
            ik_data
        )

        errors = []

        jacobians = []

        for i, leg in enumerate(LEG_NAMES):

            geom_id = foot_geom_ids[leg]

            body_id = foot_body_ids[leg]

            foot_position = (
                ik_data.geom_xpos[geom_id].copy()
            )

            error = (

                foot_anchors[i]

                - foot_position

            )

            errors.append(error)

            # Calculate foot position Jacobian.

            mujoco.mj_jac(

                model,

                ik_data,

                jacp,

                jacr,

                foot_position,

                body_id

            )

            # Select only the 12 actuated joints.
            # Exclude the six floating base DoFs.

            joint_jacobian = jacp[
                :, qvel_indices
            ].copy()

            jacobians.append(
                joint_jacobian
            )

        error_vector = np.concatenate(
            errors
        )

        jacobian = np.vstack(
            jacobians
        )

        max_error = max(

            np.linalg.norm(e)

            for e in errors

        )

        if max_error < IK_TOLERANCE:

            break

        # Damped least-squares IK.

        damping_matrix = (

            IK_DAMPING ** 2

            * np.eye(jacobian.shape[0])

        )

        delta_q = jacobian.T @ np.linalg.solve(

            jacobian @ jacobian.T

            + damping_matrix,

            error_vector

        )

        delta_q = np.clip(

            delta_q,

            -IK_MAX_JOINT_STEP,

            IK_MAX_JOINT_STEP

        )

        q_solution += (

            IK_STEP_SIZE * delta_q

        )

        q_solution = np.clip(

            q_solution,

            joint_lower_limits,

            joint_upper_limits

        )

        ik_data.qpos[
            qpos_indices
        ] = q_solution

    # Recalculate the final IK residual.

    mujoco.mj_kinematics(
        model,
        ik_data
    )

    final_errors = []

    for i, leg in enumerate(LEG_NAMES):

        foot_position = ik_data.geom_xpos[
            foot_geom_ids[leg]
        ]

        final_errors.append(

            np.linalg.norm(

                foot_anchors[i]

                - foot_position

            )

        )

    max_error = max(final_errors)

    success = max_error < IK_TOLERANCE

    return (

        q_solution.copy(),

        max_error,

        iteration + 1,

        success

    )


# ============================================================
# 19. Ground reaction force calculation
# ============================================================

def get_ground_reaction_forces():

    forces = np.zeros((4, 3))

    contact_states = np.zeros(4)

    contact_wrench = np.zeros(6)

    for i in range(data.ncon):

        contact = data.contact[i]

        if contact.efc_address < 0:

            continue

        geom1 = int(contact.geom1)

        geom2 = int(contact.geom2)

        if (

            geom1 in ground_geom_ids

            and geom2 in foot_id_to_index

        ):

            foot_index = foot_id_to_index[
                geom2
            ]

            sign = 1.0

        elif (

            geom2 in ground_geom_ids

            and geom1 in foot_id_to_index

        ):

            foot_index = foot_id_to_index[
                geom1
            ]

            sign = -1.0

        else:

            continue

        mujoco.mj_contactForce(

            model,

            data,

            i,

            contact_wrench

        )

        contact_frame = np.asarray(
            contact.frame
        ).reshape(3, 3)

        force_world = (

            sign

            * contact_frame.T

            @ contact_wrench[:3]

        )

        forces[foot_index] += force_world

    contact_states[:] = (

        forces[:, 2] > 1.0

    ).astype(float)

    return forces, contact_states


# ============================================================
# 20. History storage
# ============================================================

history = {

    "time": [],

    "body_reference": [],

    "body_actual": [],

    "body_virtual": [],

    "body_error": [],

    "body_integral": [],

    "base_position": [],

    "joint_reference": [],

    "joint_actual": [],

    "joint_velocity": [],

    "joint_torque": [],

    "joint_error": [],

    "torque_rate": [],

    "torque_saturation": [],

    "foot_positions": [],

    "ground_forces": [],

    "contact_states": [],

    "ik_error": [],

    "ik_iterations": [],

    "ik_success": []

}


# ============================================================
# 21. Controller initial values
# ============================================================

q_ik_target = initial_joint_positions.copy()

q_desired = initial_joint_positions.copy()

previous_torque = np.zeros(12)

body_reference = np.array([

    HOME_HEIGHT,

    0.0,

    0.0

])

virtual_pose = body_reference.copy()

body_error = np.zeros(3)

ik_error = 0.0

ik_iterations = 0

ik_success = True

fallen = False

completed = False

ik_failure_count = 0

ik_update_count = 0


# ============================================================
# 22. Simulation step function
# ============================================================

def simulation_step(step):

    global body_integral
    global body_reference
    global virtual_pose
    global body_error

    global q_ik_target
    global q_desired

    global previous_torque

    global ik_error
    global ik_iterations
    global ik_success

    global ik_failure_count
    global ik_update_count

    global fallen

    t = data.time

    # Synchronize kinematics with current state.

    mujoco.mj_forward(model, data)

    base_position, euler = get_body_state(
        data
    )

    actual_pose = np.array([

        base_position[2],

        euler[0],

        euler[1]

    ])

    q = data.qpos[qpos_indices].copy()

    dq = data.qvel[qvel_indices].copy()

    # --------------------------------------------------------
    # Fall detection
    # --------------------------------------------------------

    if (

        base_position[2] < 0.15

        or abs(euler[0]) > np.deg2rad(45)

        or abs(euler[1]) > np.deg2rad(45)

        or not np.all(np.isfinite(data.qpos))

        or not np.all(np.isfinite(data.qvel))

    ):

        fallen = True

        print(
            f"\nSafety stop at t={t:.3f}s"
        )

        return False

    # --------------------------------------------------------
    # Body outer-loop: 100 Hz
    # --------------------------------------------------------

    if step % BODY_CONTROL_INTERVAL == 0:

        body_reference = get_body_reference(t)

        # Allow the robot to settle initially.

        if t < 0.5:

            virtual_pose = body_reference.copy()

            body_error = (
                body_reference - actual_pose
            )

        else:

            previous_integral = (
                body_integral.copy()
            )

            (

                virtual_pose,

                body_integral,

                body_error

            ) = body_pose_controller(

                body_reference,

                actual_pose,

                body_integral

            )

        (

            candidate_q,

            ik_error,

            ik_iterations,

            ik_success

        ) = solve_inverse_kinematics(

            virtual_pose,

            q_ik_target

        )

        ik_update_count += 1

        if ik_success:

            q_ik_target = candidate_q

        else:

            ik_failure_count += 1

            # Keep the last valid joint target
            # when IK fails.

            if t >= 0.5:

                body_integral = previous_integral

    # --------------------------------------------------------
    # Joint reference rate limiting: 1000 Hz
    # --------------------------------------------------------

    max_joint_change = (

        MAX_TARGET_VELOCITY * DT

    )

    joint_target_change = np.clip(

        q_ik_target - q_desired,

        -max_joint_change,

        max_joint_change

    )

    q_desired = (

        q_desired + joint_target_change

    )

    dq_desired = joint_target_change / DT

    # --------------------------------------------------------
    # Joint PD inner-loop: 1000 Hz
    # --------------------------------------------------------

    joint_error = q_desired - q

    velocity_error = dq_desired - dq

    # Gradually increase gains during startup.

    gain_scale = (

        0.4

        + 0.6 * smoothstep(

            t / GAIN_RAMP_TIME

        )

    )

    raw_torque = gain_scale * (

        JOINT_KP * joint_error

        + JOINT_KD * velocity_error

    )

    torque_saturation = (

        (raw_torque < torque_lower_limits)

        | (raw_torque > torque_upper_limits)

    )

    torque = np.clip(

        raw_torque,

        torque_lower_limits,

        torque_upper_limits

    )

    # Torque rate limiter.

    max_torque_change = (

        TORQUE_RATE_LIMIT * DT

    )

    torque = previous_torque + np.clip(

        torque - previous_torque,

        -max_torque_change,

        max_torque_change

    )

    torque = np.clip(

        torque,

        torque_lower_limits,

        torque_upper_limits

    )

    torque_rate = (

        torque - previous_torque

    ) / DT

    previous_torque = torque.copy()

    data.ctrl[actuator_indices] = torque

    # Recompute forces with the new control input.

    mujoco.mj_forward(model, data)

    ground_forces, contact_states = (

        get_ground_reaction_forces()

    )

    foot_positions = np.array([

        data.geom_xpos[
            foot_geom_ids[leg]
        ].copy()

        for leg in LEG_NAMES

    ])

    # --------------------------------------------------------
    # Record data
    # --------------------------------------------------------

    history["time"].append(t)

    history["body_reference"].append(
        get_body_reference(t)
    )

    history["body_actual"].append(
        actual_pose.copy()
    )

    history["body_virtual"].append(
        virtual_pose.copy()
    )

    history["body_error"].append(
        get_body_reference(t) - actual_pose
    )

    history["body_integral"].append(
        body_integral.copy()
    )

    history["base_position"].append(
        base_position.copy()
    )

    history["joint_reference"].append(
        q_desired.copy()
    )

    history["joint_actual"].append(
        q.copy()
    )

    history["joint_velocity"].append(
        dq.copy()
    )

    history["joint_torque"].append(
        torque.copy()
    )

    history["joint_error"].append(
        joint_error.copy()
    )

    history["torque_rate"].append(
        torque_rate.copy()
    )

    history["torque_saturation"].append(
        torque_saturation.copy()
    )

    history["foot_positions"].append(
        foot_positions.copy()
    )

    history["ground_forces"].append(
        ground_forces.copy()
    )

    history["contact_states"].append(
        contact_states.copy()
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

    # --------------------------------------------------------
    # Advance physics
    # --------------------------------------------------------

    mujoco.mj_step(model, data)

    if step % 1000 == 0:

        print(

            f"t={t:5.1f}s | "

            f"Height={actual_pose[0]:.4f}m | "

            f"Roll={np.rad2deg(actual_pose[1]):6.2f}deg | "

            f"Pitch={np.rad2deg(actual_pose[2]):6.2f}deg | "

            f"IK error={ik_error * 1000:.3f}mm"

        )

    return True


# ============================================================
# 23. Run simulation
# ============================================================

print("\n========== Controller Configuration ==========")

print("Joint Kp:", JOINT_KP)

print("Joint Kd:", JOINT_KD)

print("Body Kp:", BODY_KP)

print("Body Ki:", BODY_KI)

print("IK damping:", IK_DAMPING)

print("IK tolerance:", IK_TOLERANCE)

print("\n========== Start Simulation ==========")

wall_start = time.perf_counter()


if ENABLE_VIEWER:

    with mujoco.viewer.launch_passive(

        model,

        data

    ) as viewer:

        viewer.cam.distance = 1.4

        viewer.cam.azimuth = 135

        viewer.cam.elevation = -20

        viewer.cam.lookat[:] = [

            0.0,

            0.0,

            0.20

        ]

        for step in range(NUM_STEPS):

            if not viewer.is_running():

                print("\nViewer closed.")

                break

            if not simulation_step(step):

                break

            if step % VIEWER_INTERVAL == 0:

                viewer.sync()

            if REAL_TIME:

                target_wall_time = (

                    wall_start + data.time

                )

                sleep_time = (

                    target_wall_time

                    - time.perf_counter()

                )

                if sleep_time > 0:

                    time.sleep(sleep_time)

        else:

            completed = True

else:

    for step in range(NUM_STEPS):

        if not simulation_step(step):

            break

    else:

        completed = True


wall_elapsed = (

    time.perf_counter() - wall_start

)

print("\n========== Simulation Finished ==========")

print("Completed:", completed)

print("Fallen:", fallen)

print("Simulation time:", data.time)

print("Wall time:", wall_elapsed)

print("IK update count:", ik_update_count)

print("IK failure count:", ik_failure_count)


# ============================================================
# 24. Convert history to NumPy arrays
# ============================================================

if len(history["time"]) == 0:

    raise RuntimeError(
        "No simulation data recorded."
    )

for key in history:

    history[key] = np.asarray(
        history[key]
    )


t = history["time"]

reference = history["body_reference"]

actual = history["body_actual"]

virtual = history["body_virtual"]

error = history["body_error"]

joint_reference = history["joint_reference"]

joint_actual = history["joint_actual"]

joint_torque = history["joint_torque"]

joint_error = history["joint_error"]

ground_forces = history["ground_forces"]

contact_states = history["contact_states"]

base_positions = history["base_position"]

foot_positions = history["foot_positions"]

total_fz = np.sum(

    ground_forces[:, :, 2],

    axis=1

)

horizontal_drift = np.linalg.norm(

    base_positions[:, :2]

    - initial_base_position[:2],

    axis=1

)

foot_anchor_error = np.linalg.norm(

    foot_positions

    - foot_anchors[None, :, :],

    axis=2

)


# ============================================================
# 25. Evaluation metrics
# ============================================================

def rms(x):

    return float(

        np.sqrt(np.mean(np.square(x)))

    )


# Exclude startup period when possible.

evaluation_mask = t >= 3.0

if not np.any(evaluation_mask):

    evaluation_mask = np.ones(
        len(t),
        dtype=bool
    )


height_rmse = rms(

    error[evaluation_mask, 0]

)

roll_rmse = rms(

    np.rad2deg(
        error[evaluation_mask, 1]
    )

)

pitch_rmse = rms(

    np.rad2deg(
        error[evaluation_mask, 2]
    )

)

joint_rmse = rms(

    joint_error[evaluation_mask]

)

torque_rms = rms(

    joint_torque[evaluation_mask]

)

peak_torque = float(

    np.max(np.abs(joint_torque))

)

torque_rate_rms = rms(

    history["torque_rate"]

)

saturation_rate = float(

    np.mean(
        history["torque_saturation"]
    ) * 100.0

)

four_foot_contact_rate = float(

    np.mean(

        np.sum(
            contact_states,
            axis=1
        ) == 4

    ) * 100.0

)

ik_success_rate = (

    100.0

    * (ik_update_count - ik_failure_count)

    / max(ik_update_count, 1)

)

mean_ik_error = float(

    np.mean(history["ik_error"])

)

max_ik_error = float(

    np.max(history["ik_error"])

)

max_drift = float(

    np.max(horizontal_drift)

)

mean_total_fz = float(

    np.mean(
        total_fz[evaluation_mask]
    )

)

peak_foot_force = float(

    np.max(ground_forces[:, :, 2])

)


# ============================================================
# 26. Save summary
# ============================================================

summary = {

    "Completed": completed,

    "Fallen": fallen,

    "Simulation_Time_s": data.time,

    "Wall_Time_s": wall_elapsed,

    "Joint_Kp": JOINT_KP,

    "Joint_Kd": JOINT_KD,

    "Height_RMSE_mm": height_rmse * 1000,

    "Roll_RMSE_deg": roll_rmse,

    "Pitch_RMSE_deg": pitch_rmse,

    "Joint_RMSE_rad": joint_rmse,

    "Joint_RMSE_deg": np.rad2deg(joint_rmse),

    "Torque_RMS_Nm": torque_rms,

    "Peak_Torque_Nm": peak_torque,

    "Torque_Rate_RMS_Nm_s": torque_rate_rms,

    "Torque_Saturation_Rate_pct": saturation_rate,

    "Max_Drift_mm": max_drift * 1000,

    "Four_Foot_Contact_Rate_pct": (
        four_foot_contact_rate
    ),

    "IK_Success_Rate_pct": ik_success_rate,

    "Mean_IK_Error_mm": mean_ik_error * 1000,

    "Max_IK_Error_mm": max_ik_error * 1000,

    "Mean_Total_Fz_N": mean_total_fz,

    "Robot_Weight_N": robot_weight,

    "Peak_Foot_Force_N": peak_foot_force,

    "Final_Height_m": actual[-1, 0],

    "Final_Roll_deg": np.rad2deg(actual[-1, 1]),

    "Final_Pitch_deg": np.rad2deg(actual[-1, 2])

}

for i, leg in enumerate(LEG_NAMES):

    summary[f"{leg}_Mean_Fz_N"] = float(

        np.mean(
            ground_forces[
                evaluation_mask, i, 2
            ]
        )

    )

    summary[f"{leg}_Contact_Rate_pct"] = float(

        np.mean(
            contact_states[:, i]
        ) * 100

    )

    summary[f"{leg}_Max_Anchor_Error_mm"] = float(

        np.max(
            foot_anchor_error[:, i]
        ) * 1000

    )


print("\n========== Performance Summary ==========")

for key, value in summary.items():

    if isinstance(value, (float, np.floating)):

        print(f"{key:38s}: {value:.6f}")

    else:

        print(f"{key:38s}: {value}")


summary_path = (

    OUTPUT_DIR / "body_pose_summary.csv"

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


# ============================================================
# 27. Save raw simulation data
# ============================================================

np.savez_compressed(

    OUTPUT_DIR / "body_pose_history.npz",

    **history,

    joint_names=np.array(JOINT_NAMES),

    leg_names=np.array(LEG_NAMES),

    foot_anchors=foot_anchors,

    robot_mass=robot_mass,

    robot_weight=robot_weight

)


# ============================================================
# 28. Plot settings
# ============================================================

plt.rcParams.update({

    "font.size": 11,

    "axes.grid": True,

    "grid.alpha": 0.25,

    "lines.linewidth": 1.5,

    "figure.dpi": 120,

    "savefig.dpi": 300

})


def save_figure(fig, filename):

    fig.tight_layout()

    if SAVE_PDF:

        fig.savefig(

            OUTPUT_DIR / f"{filename}.pdf",

            bbox_inches="tight"

        )

    if SAVE_PNG:

        fig.savefig(

            OUTPUT_DIR / f"{filename}.png",

            bbox_inches="tight"

        )

    plt.close(fig)


def add_stage_lines(ax):

    for stage_time in np.arange(3, 30, 3):

        ax.axvline(

            stage_time,

            color="gray",

            linestyle=":",

            alpha=0.35

        )


# ============================================================
# Figure 01: Body height tracking
# ============================================================

fig, ax = plt.subplots(figsize=(11, 5))

ax.plot(

    t,

    reference[:, 0] * 1000,

    "--",

    label="Desired height"

)

ax.plot(

    t,

    actual[:, 0] * 1000,

    label="Actual height"

)

ax.plot(

    t,

    virtual[:, 0] * 1000,

    alpha=0.7,

    label="Virtual IK height"

)

add_stage_lines(ax)

ax.set_title("Body Height Tracking")

ax.set_xlabel("Time (s)")

ax.set_ylabel("Height (mm)")

ax.legend()

save_figure(

    fig,

    "01_Body_Height_Tracking"

)


# ============================================================
# Figure 02: Roll tracking
# ============================================================

fig, ax = plt.subplots(figsize=(11, 5))

ax.plot(

    t,

    np.rad2deg(reference[:, 1]),

    "--",

    label="Desired roll"

)

ax.plot(

    t,

    np.rad2deg(actual[:, 1]),

    label="Actual roll"

)

ax.plot(

    t,

    np.rad2deg(virtual[:, 1]),

    alpha=0.7,

    label="Virtual IK roll"

)

add_stage_lines(ax)

ax.set_title("Body Roll Tracking")

ax.set_xlabel("Time (s)")

ax.set_ylabel("Roll (deg)")

ax.legend()

save_figure(

    fig,

    "02_Body_Roll_Tracking"

)


# ============================================================
# Figure 03: Pitch tracking
# ============================================================

fig, ax = plt.subplots(figsize=(11, 5))

ax.plot(

    t,

    np.rad2deg(reference[:, 2]),

    "--",

    label="Desired pitch"

)

ax.plot(

    t,

    np.rad2deg(actual[:, 2]),

    label="Actual pitch"

)

ax.plot(

    t,

    np.rad2deg(virtual[:, 2]),

    alpha=0.7,

    label="Virtual IK pitch"

)

add_stage_lines(ax)

ax.set_title("Body Pitch Tracking")

ax.set_xlabel("Time (s)")

ax.set_ylabel("Pitch (deg)")

ax.legend()

save_figure(

    fig,

    "03_Body_Pitch_Tracking"

)


# ============================================================
# Figure 04: Body tracking errors
# ============================================================

fig, axes = plt.subplots(

    3, 1,

    figsize=(11, 9),

    sharex=True

)

error_values = [

    error[:, 0] * 1000,

    np.rad2deg(error[:, 1]),

    np.rad2deg(error[:, 2])

]

error_labels = [

    "Height error (mm)",

    "Roll error (deg)",

    "Pitch error (deg)"

]

for i, ax in enumerate(axes):

    ax.plot(t, error_values[i])

    ax.axhline(

        0,

        color="gray",

        linestyle="--"

    )

    add_stage_lines(ax)

    ax.set_ylabel(error_labels[i])

axes[0].set_title("Body Pose Tracking Errors")

axes[-1].set_xlabel("Time (s)")

save_figure(

    fig,

    "04_Body_Pose_Errors"

)


# ============================================================
# Figure 05: Horizontal drift
# ============================================================

fig, axes = plt.subplots(

    2, 1,

    figsize=(11, 7),

    sharex=True

)

axes[0].plot(

    t,

    (base_positions[:, 0]
     - initial_base_position[0]) * 1000,

    label="X displacement"

)

axes[0].plot(

    t,

    (base_positions[:, 1]
     - initial_base_position[1]) * 1000,

    label="Y displacement"

)

axes[0].set_ylabel("Displacement (mm)")

axes[0].legend()

axes[1].plot(

    t,

    horizontal_drift * 1000

)

axes[1].set_ylabel("Drift (mm)")

axes[1].set_xlabel("Time (s)")

axes[0].set_title("Horizontal Body Drift")

for ax in axes:

    add_stage_lines(ax)

save_figure(

    fig,

    "05_Horizontal_Drift"

)


# ============================================================
# Figure 06: Joint position tracking
# ============================================================

fig, axes = plt.subplots(

    4, 3,

    figsize=(16, 12),

    sharex=True

)

for i, ax in enumerate(axes.flat):

    ax.plot(

        t,

        np.rad2deg(joint_reference[:, i]),

        "--",

        label="Desired"

    )

    ax.plot(

        t,

        np.rad2deg(joint_actual[:, i]),

        label="Actual"

    )

    ax.set_title(JOINT_NAMES[i])

    ax.set_ylabel("Angle (deg)")

    add_stage_lines(ax)

    if i >= 9:

        ax.set_xlabel("Time (s)")

axes[0, 0].legend()

save_figure(

    fig,

    "06_Joint_Position_Tracking"

)


# ============================================================
# Figure 07: Joint tracking errors
# ============================================================

fig, axes = plt.subplots(

    4, 3,

    figsize=(16, 12),

    sharex=True

)

for i, ax in enumerate(axes.flat):

    ax.plot(

        t,

        np.rad2deg(joint_error[:, i])

    )

    ax.axhline(

        0,

        color="gray",

        linestyle="--"

    )

    ax.set_title(JOINT_NAMES[i])

    ax.set_ylabel("Error (deg)")

    if i >= 9:

        ax.set_xlabel("Time (s)")

save_figure(

    fig,

    "07_Joint_Tracking_Errors"

)


# ============================================================
# Figure 08: Joint torques
# ============================================================

fig, axes = plt.subplots(

    4, 3,

    figsize=(16, 12),

    sharex=True

)

for i, ax in enumerate(axes.flat):

    ax.plot(

        t,

        joint_torque[:, i]

    )

    ax.axhline(

        torque_upper_limits[i],

        color="red",

        linestyle="--",

        alpha=0.5

    )

    ax.axhline(

        torque_lower_limits[i],

        color="red",

        linestyle="--",

        alpha=0.5

    )

    ax.set_title(JOINT_NAMES[i])

    ax.set_ylabel("Torque (Nm)")

    if i >= 9:

        ax.set_xlabel("Time (s)")

save_figure(

    fig,

    "08_Joint_Torques"

)


# ============================================================
# Figure 09: IK convergence
# ============================================================

fig, axes = plt.subplots(

    3, 1,

    figsize=(11, 9),

    sharex=True

)

axes[0].plot(

    t,

    history["ik_error"] * 1000

)

axes[0].axhline(

    IK_TOLERANCE * 1000,

    color="red",

    linestyle="--",

    label="IK tolerance"

)

axes[0].set_ylabel("Residual (mm)")

axes[0].legend()

axes[1].plot(

    t,

    history["ik_iterations"]

)

axes[1].set_ylabel("Iterations")

axes[2].step(

    t,

    history["ik_success"].astype(int),

    where="post"

)

axes[2].set_ylabel("IK success")

axes[2].set_yticks([0, 1])

axes[2].set_xlabel("Time (s)")

axes[0].set_title("Inverse Kinematics Performance")

save_figure(

    fig,

    "09_IK_Convergence"

)


# ============================================================
# Figure 10: Foot anchor errors
# ============================================================

fig, axes = plt.subplots(

    2, 2,

    figsize=(12, 8),

    sharex=True

)

for i, ax in enumerate(axes.flat):

    ax.plot(

        t,

        foot_anchor_error[:, i] * 1000

    )

    ax.set_title(LEG_NAMES[i])

    ax.set_ylabel("Anchor error (mm)")

    ax.set_xlabel("Time (s)")

    add_stage_lines(ax)

save_figure(

    fig,

    "10_Foot_Anchor_Errors"

)


# ============================================================
# Figure 11: Vertical ground reaction forces
# ============================================================

fig, axes = plt.subplots(

    2, 2,

    figsize=(12, 8),

    sharex=True

)

for i, ax in enumerate(axes.flat):

    ax.plot(

        t,

        ground_forces[:, i, 2]

    )

    ax.axhline(

        robot_weight / 4,

        color="gray",

        linestyle="--",

        label="Equal load reference"

    )

    ax.set_title(LEG_NAMES[i])

    ax.set_ylabel("Vertical GRF (N)")

    ax.set_xlabel("Time (s)")

    add_stage_lines(ax)

axes[0, 0].legend()

save_figure(

    fig,

    "11_Vertical_GRF"

)


# ============================================================
# Figure 12: Total support force
# ============================================================

fig, ax = plt.subplots(figsize=(11, 5))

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

ax.set_title("Total Vertical Support Force")

ax.set_xlabel("Time (s)")

ax.set_ylabel("Force (N)")

ax.legend()

add_stage_lines(ax)

save_figure(

    fig,

    "12_Total_Support_Force"

)


# ============================================================
# Figure 13: Front-rear and left-right loads
# ============================================================

front_force = (

    ground_forces[:, 0, 2]

    + ground_forces[:, 1, 2]

)

rear_force = (

    ground_forces[:, 2, 2]

    + ground_forces[:, 3, 2]

)

left_force = (

    ground_forces[:, 0, 2]

    + ground_forces[:, 2, 2]

)

right_force = (

    ground_forces[:, 1, 2]

    + ground_forces[:, 3, 2]

)

fig, axes = plt.subplots(

    2, 1,

    figsize=(11, 8),

    sharex=True

)

axes[0].plot(

    t,

    front_force,

    label="Front legs"

)

axes[0].plot(

    t,

    rear_force,

    label="Rear legs"

)

axes[1].plot(

    t,

    left_force,

    label="Left legs"

)

axes[1].plot(

    t,

    right_force,

    label="Right legs"

)

for ax in axes:

    ax.axhline(

        robot_weight / 2,

        color="gray",

        linestyle="--"

    )

    ax.set_ylabel("Force (N)")

    ax.legend()

    add_stage_lines(ax)

axes[0].set_title("Ground Load Distribution")

axes[-1].set_xlabel("Time (s)")

save_figure(

    fig,

    "13_Load_Distribution"

)


# ============================================================
# Figure 14: Contact states
# ============================================================

fig, ax = plt.subplots(figsize=(11, 4))

ax.imshow(

    contact_states.T,

    aspect="auto",

    interpolation="nearest",

    extent=[

        t[0],

        t[-1],

        3.5,

        -0.5

    ],

    cmap="Blues",

    vmin=0,

    vmax=1

)

ax.set_yticks(range(4))

ax.set_yticklabels(LEG_NAMES)

ax.set_xlabel("Time (s)")

ax.set_title("Foot Contact States")

save_figure(

    fig,

    "14_Contact_States"

)


# ============================================================
# Figure 15: Body integral terms
# ============================================================

fig, axes = plt.subplots(

    3, 1,

    figsize=(11, 9),

    sharex=True

)

integral_history = history["body_integral"]

axes[0].plot(

    t,

    integral_history[:, 0]

)

axes[0].set_ylabel("Height integral (m s)")

axes[1].plot(

    t,

    np.rad2deg(integral_history[:, 1])

)

axes[1].set_ylabel("Roll integral (deg s)")

axes[2].plot(

    t,

    np.rad2deg(integral_history[:, 2])

)

axes[2].set_ylabel("Pitch integral (deg s)")

axes[2].set_xlabel("Time (s)")

axes[0].set_title("Body PI Integral Terms")

for ax in axes:

    add_stage_lines(ax)

save_figure(

    fig,

    "15_Body_Integral_Terms"

)


# ============================================================
# Figure 16: Startup contact force and torque
# ============================================================

startup_mask = t <= 1.0

fig, axes = plt.subplots(

    2, 1,

    figsize=(11, 8),

    sharex=True

)

for i, leg in enumerate(LEG_NAMES):

    axes[0].plot(

        t[startup_mask],

        ground_forces[startup_mask, i, 2],

        label=leg

    )

axes[0].set_ylabel("Vertical GRF (N)")

axes[0].legend()

axes[0].set_title("Startup Transient Response")

axes[1].plot(

    t[startup_mask],

    np.max(

        np.abs(joint_torque[startup_mask]),

        axis=1

    ),

    label="Maximum absolute joint torque"

)

axes[1].set_ylabel("Torque (Nm)")

axes[1].set_xlabel("Time (s)")

axes[1].legend()

save_figure(

    fig,

    "16_Startup_Transient"

)


# ============================================================
# 29. Finish
# ============================================================

print("\n" + "=" * 70)

print("V6.3.5 Body Pose Control Finished")

print("=" * 70)

print("Output directory:", OUTPUT_DIR)

print("Summary:", summary_path)

print("Raw data: body_pose_history.npz")

print("Generated 16 figures.")

print("Completed:", completed)

print("Fallen:", fallen)

print("=" * 70)
