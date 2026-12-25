
"""
V6.3.4 - Go2 PD Gain Optimization

Objectives:
1. PD gain grid search
2. Joint tracking evaluation
3. Floating base motion evaluation
4. Contact and friction evaluation
5. Multi-objective controller optimization
6. Automatic best gain selection
7. Baseline comparison

Environment:
    Python
    MuJoCo
    NumPy
    SciPy
    Matplotlib
"""

# ============================================================
# 1. Import libraries
# ============================================================

import csv
import time
import itertools
from pathlib import Path
from datetime import datetime

import mujoco
import numpy as np

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from scipy.spatial import ConvexHull, QhullError


# ============================================================
# 2. Configuration
# ============================================================

CURRENT_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    Path(__file__).resolve().parents[3] / "third_party" / "mujoco_menagerie"
    / "unitree_go2"
    / "scene.xml"
)

TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")

OUTPUT_DIR = (
    CURRENT_DIR
    / "results"
    / f"V6_3_4_PD_Optimization_{TIMESTAMP}"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Simulation parameters

DT = 0.001
TOTAL_TIME = 20.0
STEADY_START_TIME = 2.0

NUM_STEPS = int(round(TOTAL_TIME / DT))


# PD gain candidates


KP_LIST = list(range(10, 401, 10))

# KD: 0.5 到 10.0，步长 0.5 → 20个点
KD_LIST = [round(x, 2) for x in np.arange(0.5, 20.5, 0.5)]


# Baseline controller

BASELINE_KP = 40
BASELINE_KD = 3


# Reference body pose

DESIRED_HEIGHT = 0.27

DESIRED_ROLL = 0.0
DESIRED_PITCH = 0.0


# Fall detection thresholds

MIN_BASE_HEIGHT = 0.15

MAX_TILT_DEG = 45.0


# Contact evaluation

CONTACT_FORCE_THRESHOLD = 1.0

SLIP_SPEED_THRESHOLD = 0.01

# Evaluate support polygon every 10 simulation steps.
# PD control still runs at 1000 Hz.

MARGIN_INTERVAL = 10


# Controller selection constraints

MIN_FOUR_FOOT_CONTACT_RATE = 99.0

MAX_SATURATION_RATE = 1.0

MIN_STABILITY_MARGIN = 0.0

MAX_FRICTION_USAGE = 1.0


# Foot names from the actual Go2 XML model

LEG_NAMES = ["FL", "FR", "RL", "RR"]

JOINT_TYPES = ["hip", "thigh", "calf"]

JOINT_NAMES = [
    f"{leg}_{joint}_joint"
    for leg in LEG_NAMES
    for joint in JOINT_TYPES
]

FOOT_GEOM_NAMES = {
    "FL": ["FL"],
    "FR": ["FR"],
    "RL": ["RL"],
    "RR": ["RR"],
}


# Multi-objective evaluation weights

SCORE_WEIGHTS = {
    "joint_rmse_rad": 0.25,
    "height_rmse_m": 0.20,
    "max_drift_m": 0.15,
    "tilt_rmse_deg": 0.15,
    "torque_rms_Nm": 0.10,
    "joint_velocity_rms_rad_s": 0.05,
    "torque_rate_rms_Nm_s": 0.05,
    "mean_cumulative_slip_mm": 0.05,
}


# Prevent division by zero during normalization

NORMALIZATION_FLOORS = {
    "joint_rmse_rad": 1e-5,
    "height_rmse_m": 1e-5,
    "max_drift_m": 1e-5,
    "tilt_rmse_deg": 1e-3,
    "torque_rms_Nm": 1e-3,
    "joint_velocity_rms_rad_s": 1e-4,
    "torque_rate_rms_Nm_s": 1e-3,
    "mean_cumulative_slip_mm": 1e-3,
}


# ============================================================
# 3. Load MuJoCo model
# ============================================================

print("=" * 75)
print("V6.3.4 - Go2 PD Gain Optimization")
print("=" * 75)

print("MuJoCo version:", mujoco.__version__)
print("Model path:", MODEL_PATH)

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model file does not exist:\n{MODEL_PATH}"
    )

model = mujoco.MjModel.from_xml_path(
    str(MODEL_PATH)
)

model.opt.timestep = DT

model.opt.gravity[:] = [0.0, 0.0, -9.81]

print("\n========== Model Information ==========")

print("nq =", model.nq)
print("nv =", model.nv)
print("nu =", model.nu)

print("Simulation timestep:", DT)
print("Control frequency:", 1.0 / DT, "Hz")
print("Simulation duration:", TOTAL_TIME, "s")

print(
    "Number of gain combinations:",
    len(KP_LIST) * len(KD_LIST)
)

print(
    "Total grid search steps:",
    len(KP_LIST) * len(KD_LIST) * NUM_STEPS
)


# ============================================================
# 4. Joint and actuator mapping
# ============================================================

joint_ids = []
qpos_indices = []
qvel_indices = []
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

    matched_actuators = [
        actuator_id
        for actuator_id in range(model.nu)
        if (
            model.actuator_trntype[actuator_id]
            == mujoco.mjtTrn.mjTRN_JOINT
            and
            model.actuator_trnid[actuator_id, 0]
            == joint_id
        )
    ]

    if len(matched_actuators) != 1:
        raise RuntimeError(
            f"Invalid actuator mapping: {joint_name}"
        )

    actuator_id = matched_actuators[0]

    joint_ids.append(joint_id)

    qpos_indices.append(
        model.jnt_qposadr[joint_id]
    )

    qvel_indices.append(
        model.jnt_dofadr[joint_id]
    )

    actuator_ids.append(actuator_id)

    print(
        f"{joint_name:22s} "
        f"qpos={model.jnt_qposadr[joint_id]:2d} "
        f"qvel={model.jnt_dofadr[joint_id]:2d} "
        f"actuator={actuator_id:2d}"
    )


joint_ids = np.asarray(joint_ids, dtype=int)

qpos_indices = np.asarray(
    qpos_indices, dtype=int
)

qvel_indices = np.asarray(
    qvel_indices, dtype=int
)

actuator_ids = np.asarray(
    actuator_ids, dtype=int
)

NUM_JOINTS = len(JOINT_NAMES)


# ============================================================
# 5. Validate direct torque actuators
# ============================================================

for actuator_id in actuator_ids:

    if not np.isclose(
        model.actuator_gear[actuator_id, 0],
        1.0
    ):
        raise RuntimeError(
            "Actuator gear is not 1.0."
        )

    if model.actuator_gaintype[actuator_id] != (
        mujoco.mjtGain.mjGAIN_FIXED
    ):
        raise RuntimeError(
            "Expected fixed actuator gain."
        )

    if not np.isclose(
        model.actuator_gainprm[actuator_id, 0],
        1.0
    ):
        raise RuntimeError(
            "Actuator gain is not 1.0."
        )

    if model.actuator_biastype[actuator_id] != (
        mujoco.mjtBias.mjBIAS_NONE
    ):
        raise RuntimeError(
            "Expected actuator without bias."
        )

    if model.actuator_dyntype[actuator_id] != (
        mujoco.mjtDyn.mjDYN_NONE
    ):
        raise RuntimeError(
            "Expected actuator without dynamics."
        )


# ============================================================
# 6. Read actuator torque limits
# ============================================================

torque_lower = np.full(NUM_JOINTS, -np.inf)

torque_upper = np.full(NUM_JOINTS, np.inf)

for i, actuator_id in enumerate(actuator_ids):

    if model.actuator_ctrllimited[actuator_id]:

        torque_lower[i] = max(
            torque_lower[i],
            model.actuator_ctrlrange[actuator_id, 0]
        )

        torque_upper[i] = min(
            torque_upper[i],
            model.actuator_ctrlrange[actuator_id, 1]
        )

    if model.actuator_forcelimited[actuator_id]:

        torque_lower[i] = max(
            torque_lower[i],
            model.actuator_forcerange[actuator_id, 0]
        )

        torque_upper[i] = min(
            torque_upper[i],
            model.actuator_forcerange[actuator_id, 1]
        )

    if not (
        np.isfinite(torque_lower[i])
        and np.isfinite(torque_upper[i])
        and torque_lower[i] < torque_upper[i]
    ):
        raise RuntimeError(
            f"Invalid torque limits: {JOINT_NAMES[i]}"
        )


print("\n========== Torque Limits ==========")

for i, joint_name in enumerate(JOINT_NAMES):

    print(
        f"{joint_name:22s}: "
        f"[{torque_lower[i]:7.2f}, "
        f"{torque_upper[i]:7.2f}] Nm"
    )


# ============================================================
# 7. Floating base mapping
# ============================================================

free_joint_ids = [
    joint_id
    for joint_id in range(model.njnt)
    if model.jnt_type[joint_id]
    == mujoco.mjtJoint.mjJNT_FREE
]

if len(free_joint_ids) != 1:
    raise RuntimeError(
        "Expected exactly one floating base."
    )

base_joint_id = free_joint_ids[0]

base_body_id = model.jnt_bodyid[
    base_joint_id
]

base_qpos_adr = model.jnt_qposadr[
    base_joint_id
]

base_qvel_adr = model.jnt_dofadr[
    base_joint_id
]

robot_mass = float(
    model.body_subtreemass[base_body_id]
)

robot_weight = (
    robot_mass * abs(model.opt.gravity[2])
)

print("\n========== Robot Information ==========")

print("Base body ID:", base_body_id)

print("Robot mass:", robot_mass, "kg")

print("Robot weight:", robot_weight, "N")


# ============================================================
# 8. Foot and ground geom mapping
# ============================================================

foot_geom_to_leg = {}

print("\n========== Foot Collision Geoms ==========")

for leg_index, leg_name in enumerate(LEG_NAMES):

    for geom_name in FOOT_GEOM_NAMES[leg_name]:

        geom_id = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_GEOM,
            geom_name
        )

        if geom_id < 0:
            raise RuntimeError(
                f"Foot geom not found: {geom_name}"
            )

        foot_geom_to_leg[geom_id] = leg_index

        print(
            f"{leg_name}: "
            f"geom={geom_name}, ID={geom_id}"
        )


ground_geom_ids = set()

for geom_id in range(model.ngeom):

    if (
        model.geom_bodyid[geom_id] == 0
        and model.geom_type[geom_id]
        == mujoco.mjtGeom.mjGEOM_PLANE
    ):
        ground_geom_ids.add(geom_id)

if not ground_geom_ids:
    raise RuntimeError("No ground plane found.")


# ============================================================
# 9. Quaternion to Euler angles
# ============================================================

def quaternion_to_euler(quaternion):

    w, x, y, z = quaternion

    roll = np.arctan2(
        2.0 * (w * x + y * z),
        1.0 - 2.0 * (x * x + y * y)
    )

    pitch = np.arcsin(
        np.clip(
            2.0 * (w * y - z * x),
            -1.0,
            1.0
        )
    )

    yaw = np.arctan2(
        2.0 * (w * z + x * y),
        1.0 - 2.0 * (y * y + z * z)
    )

    return np.array([roll, pitch, yaw])


# ============================================================
# 10. Read body state
# ============================================================

def read_body_state(data):

    position = data.qpos[
        base_qpos_adr:base_qpos_adr + 3
    ].copy()

    quaternion = data.qpos[
        base_qpos_adr + 3:base_qpos_adr + 7
    ].copy()

    euler = quaternion_to_euler(quaternion)

    rotation_flat = np.zeros(9)

    mujoco.mju_quat2Mat(
        rotation_flat,
        quaternion
    )

    rotation = rotation_flat.reshape(3, 3)

    tilt = np.arccos(
        np.clip(
            rotation[2, 2],
            -1.0,
            1.0
        )
    )

    return position, euler, np.degrees(tilt)


# ============================================================
# 11. Initialize simulation
# ============================================================

def reset_simulation():

    data = mujoco.MjData(model)

    home_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_KEY,
        "home"
    )

    if home_id >= 0:

        mujoco.mj_resetDataKeyframe(
            model,
            data,
            home_id
        )

    else:

        mujoco.mj_resetData(model, data)

        data.qpos[
            base_qpos_adr:base_qpos_adr + 3
        ] = [0.0, 0.0, DESIRED_HEIGHT]

        data.qpos[
            base_qpos_adr + 3:base_qpos_adr + 7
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

    q_desired = data.qpos[
        qpos_indices
    ].copy()

    initial_position = data.qpos[
        base_qpos_adr:base_qpos_adr + 3
    ].copy()

    return data, q_desired, initial_position


# ============================================================
# 12. Read foot contact information
# ============================================================

def read_contacts(data, calculate_points=False):

    foot_forces = np.zeros((4, 3))

    normal_forces = np.zeros(4)

    friction_usage = np.zeros(4)

    slip_speeds = np.zeros(4)

    contact_points = []

    other_contacts = 0

    wrench = np.zeros(6)

    jacp = np.zeros((3, model.nv))

    jacr = np.zeros((3, model.nv))

    for contact_id in range(data.ncon):

        contact = data.contact[contact_id]

        if contact.efc_address < 0:
            continue

        geom1 = int(contact.geom1)
        geom2 = int(contact.geom2)

        if (
            geom1 in ground_geom_ids
            and geom2 in foot_geom_to_leg
        ):

            foot_geom = geom2
            sign = 1.0

        elif (
            geom2 in ground_geom_ids
            and geom1 in foot_geom_to_leg
        ):

            foot_geom = geom1
            sign = -1.0

        else:

            other_contacts += 1
            continue

        leg_index = foot_geom_to_leg[
            foot_geom
        ]

        wrench[:] = 0.0

        mujoco.mj_contactForce(
            model,
            data,
            contact_id,
            wrench
        )

        frame = np.asarray(
            contact.frame
        ).reshape(3, 3)

        force_world = (
            sign * frame.T @ wrench[:3]
        )

        foot_forces[leg_index] += force_world

        normal_force = max(
            float(wrench[0]),
            0.0
        )

        normal_forces[leg_index] += normal_force

        if normal_force <= 1e-8:
            continue

        # Circular friction utilization

        mu = float(contact.friction[0])

        tangential_force = np.linalg.norm(
            wrench[1:3]
        )

        if mu > 1e-10:

            usage = (
                tangential_force
                / (mu * normal_force)
            )

        else:

            usage = (
                np.inf
                if tangential_force > 1e-8
                else 0.0
            )

        friction_usage[leg_index] = max(
            friction_usage[leg_index],
            usage
        )

        # Contact point velocity

        body_id = model.geom_bodyid[
            foot_geom
        ]

        mujoco.mj_jac(
            model,
            data,
            jacp,
            jacr,
            contact.pos,
            body_id
        )

        point_velocity = jacp @ data.qvel

        normal = frame[0]

        tangential_velocity = (
            point_velocity
            - np.dot(
                point_velocity,
                normal
            ) * normal
        )

        slip_speed = np.linalg.norm(
            tangential_velocity
        )

        slip_speeds[leg_index] = max(
            slip_speeds[leg_index],
            slip_speed
        )

        if (
            calculate_points
            and force_world[2]
            > CONTACT_FORCE_THRESHOLD
        ):

            contact_points.append(
                contact.pos[:2].copy()
            )

    contact_states = (
        normal_forces > CONTACT_FORCE_THRESHOLD
    )

    # Only integrate contact motion for active feet.

    slip_speeds[~contact_states] = 0.0

    return (
        foot_forces,
        contact_states,
        friction_usage,
        slip_speeds,
        contact_points,
        other_contacts
    )


# ============================================================
# 13. Static stability margin
# ============================================================

def calculate_stability_margin(
    contact_points,
    com_xy
):

    if len(contact_points) < 3:
        return np.nan

    points = np.unique(
        np.asarray(contact_points),
        axis=0
    )

    if len(points) < 3:
        return np.nan

    try:

        hull = ConvexHull(points)

    except QhullError:

        return np.nan

    # Convex hull inequalities:
    #
    # normal @ point + offset <= 0
    #
    # Inside the support polygon:
    # signed margin > 0

    normals = hull.equations[:, :2]

    offsets = hull.equations[:, 2]

    distances = -(
        normals @ com_xy + offsets
    ) / np.linalg.norm(
        normals,
        axis=1
    )

    return float(np.min(distances))


# ============================================================
# 14. RMS helper function
# ============================================================

def rms(values):

    values = np.asarray(values)

    return float(
        np.sqrt(np.mean(values ** 2))
    )


# ============================================================
# 15. Run one simulation experiment
# ============================================================

def run_experiment(
    kp,
    kd,
    return_history=False
):

    data, q_desired, initial_position = (
        reset_simulation()
    )

    # History arrays

    history = {
        "time": [],
        "joint_error": [],
        "joint_velocity": [],
        "torque": [],
        "raw_torque": [],
        "saturated": [],
        "position": [],
        "euler_deg": [],
        "tilt_deg": [],
        "drift": [],
        "foot_forces": [],
        "contacts": [],
        "friction_usage": [],
        "slip_speed": [],
        "cumulative_slip": [],
        "stability_margin": [],
        "other_contacts": [],
    }

    cumulative_slip = np.zeros(4)

    fallen = False

    termination_reason = "Completed"

    last_margin = np.nan

    start_wall_time = time.perf_counter()

    for step in range(NUM_STEPS + 1):

        # ----------------------------------------------------
        # 15.1 Read current joint state
        # ----------------------------------------------------

        q = data.qpos[
            qpos_indices
        ].copy()

        dq = data.qvel[
            qvel_indices
        ].copy()

        error = q_desired - q

        # ----------------------------------------------------
        # 15.2 PD control
        # ----------------------------------------------------

        raw_torque = (
            kp * error
            - kd * dq
        )

        torque = np.clip(
            raw_torque,
            torque_lower,
            torque_upper
        )

        saturated = (
            np.abs(raw_torque - torque)
            > 1e-8
        )

        data.ctrl[:] = 0.0

        data.ctrl[actuator_ids] = torque

        # Refresh forces using current state and control.

        mujoco.mj_forward(model, data)

        # ----------------------------------------------------
        # 15.3 Read floating base state
        # ----------------------------------------------------

        position, euler, tilt_deg = (
            read_body_state(data)
        )

        euler_deg = np.degrees(euler)

        drift = np.linalg.norm(
            position[:2]
            - initial_position[:2]
        )

        # ----------------------------------------------------
        # 15.4 Read contact information
        # ----------------------------------------------------

        calculate_points = (
            step % MARGIN_INTERVAL == 0
        )

        (
            foot_forces,
            contacts,
            friction_usage,
            slip_speed,
            contact_points,
            other_contacts
        ) = read_contacts(
            data,
            calculate_points
        )

        # ----------------------------------------------------
        # 15.5 Static stability margin
        # ----------------------------------------------------

        if calculate_points:

            com_xy = data.subtree_com[
                base_body_id,
                :2
            ].copy()

            last_margin = (
                calculate_stability_margin(
                    contact_points,
                    com_xy
                )
            )

        # Integrate using trapezoidal rule.
        # No integration at t = 0.

        if step > 0:

            previous_speed = (
                history["slip_speed"][-1]
            )

            cumulative_slip += (
                0.5
                * (previous_speed + slip_speed)
                * DT
            )

        # ----------------------------------------------------
        # 15.6 Save data
        # ----------------------------------------------------

        history["time"].append(
            float(data.time)
        )

        history["joint_error"].append(
            error.copy()
        )

        history["joint_velocity"].append(
            dq.copy()
        )

        history["torque"].append(
            torque.copy()
        )

        history["raw_torque"].append(
            raw_torque.copy()
        )

        history["saturated"].append(
            saturated.copy()
        )

        history["position"].append(
            position.copy()
        )

        history["euler_deg"].append(
            euler_deg.copy()
        )

        history["tilt_deg"].append(
            tilt_deg
        )

        history["drift"].append(
            drift
        )

        history["foot_forces"].append(
            foot_forces.copy()
        )

        history["contacts"].append(
            contacts.copy()
        )

        history["friction_usage"].append(
            friction_usage.copy()
        )

        history["slip_speed"].append(
            slip_speed.copy()
        )

        history["cumulative_slip"].append(
            cumulative_slip.copy()
        )

        history["stability_margin"].append(
            last_margin
        )

        history["other_contacts"].append(
            other_contacts
        )

        # ----------------------------------------------------
        # 15.7 Fall detection
        # ----------------------------------------------------

        if not (
            np.all(np.isfinite(data.qpos))
            and np.all(np.isfinite(data.qvel))
            and np.all(np.isfinite(torque))
        ):

            fallen = True

            termination_reason = (
                "Non-finite state"
            )

            break

        if position[2] < MIN_BASE_HEIGHT:

            fallen = True

            termination_reason = (
                "Base height too low"
            )

            break

        if tilt_deg > MAX_TILT_DEG:

            fallen = True

            termination_reason = (
                "Excessive body tilt"
            )

            break

        if step == NUM_STEPS:
            break

        # ----------------------------------------------------
        # 15.8 Physics simulation
        # ----------------------------------------------------

        previous_time = float(data.time)

        mujoco.mj_step(model, data)

        # Detect unexpected numerical resets.

        if not np.isclose(
            data.time,
            previous_time + DT,
            atol=1e-8,
            rtol=0.0
        ):

            fallen = True

            termination_reason = (
                "Unexpected simulation time reset"
            )

            break

    # Convert lists to NumPy arrays.

    history = {
        key: np.asarray(value)
        for key, value in history.items()
    }

    t = history["time"]

    # Use 2-20 s for steady-window metrics.

    steady_mask = (
        t >= STEADY_START_TIME - 1e-9
    )

    if not np.any(steady_mask):

        steady_mask = np.ones(
            len(t),
            dtype=bool
        )

    # Torque rate:
    # difference between adjacent control commands.

    torque_rate = (
        np.diff(
            history["torque"],
            axis=0
        ) / DT
    )

    torque_rate_mask = (
        t[1:] >= STEADY_START_TIME - 1e-9
    )

    if (
        len(torque_rate) > 0
        and np.any(torque_rate_mask)
    ):

        torque_rate_rms = rms(
            torque_rate[torque_rate_mask]
        )

    elif len(torque_rate) > 0:

        torque_rate_rms = rms(torque_rate)

    else:

        torque_rate_rms = np.nan

    # Contact metrics

    four_foot_contact = np.all(
        history["contacts"],
        axis=1
    )

    # Stability margin is sampled at 100 Hz.

    sampled_indices = np.arange(
        0,
        len(t),
        MARGIN_INTERVAL
    )

    sampled_margins = history[
        "stability_margin"
    ][sampled_indices]

    valid_margins = sampled_margins[
        np.isfinite(sampled_margins)
    ]

    if len(valid_margins) > 0:

        min_margin = float(
            np.min(valid_margins)
        )

        mean_margin = float(
            np.mean(valid_margins)
        )

    else:

        min_margin = np.nan

        mean_margin = np.nan

    valid_margin_rate = (
        100.0
        * len(valid_margins)
        / len(sampled_margins)
    )

    # Support force metrics

    total_fz = np.sum(
        history["foot_forces"][:, :, 2],
        axis=1
    )

    mean_foot_fz = np.mean(
        history["foot_forces"][
            steady_mask, :, 2
        ],
        axis=0
    )

    final_position = history[
        "position"
    ][-1]

    final_euler = history[
        "euler_deg"
    ][-1]

    completed = (
        not fallen
        and t[-1] >= TOTAL_TIME - 1e-6
    )

    # --------------------------------------------------------
    # 15.9 Build experiment result
    # --------------------------------------------------------

    result = {

        "kp": float(kp),

        "kd": float(kd),

        "completed": int(completed),

        "fallen": int(fallen),

        "termination_reason": (
            termination_reason
        ),

        "simulation_time_s": float(t[-1]),

        "wall_time_s": (
            time.perf_counter()
            - start_wall_time
        ),

        "joint_rmse_rad": rms(
            history["joint_error"][
                steady_mask
            ]
        ),

        "height_rmse_m": rms(
            history["position"][
                steady_mask, 2
            ] - DESIRED_HEIGHT
        ),

        "max_drift_m": float(
            np.max(history["drift"])
        ),

        "final_drift_m": float(
            history["drift"][-1]
        ),

        "tilt_rmse_deg": rms(
            history["tilt_deg"][
                steady_mask
            ]
        ),

        "torque_rms_Nm": rms(
            history["torque"][
                steady_mask
            ]
        ),

        "joint_velocity_rms_rad_s": rms(
            history["joint_velocity"][
                steady_mask
            ]
        ),

        "torque_rate_rms_Nm_s": (
            torque_rate_rms
        ),

        "mean_cumulative_slip_mm": float(
            np.mean(cumulative_slip)
            * 1000.0
        ),

        "final_height_m": float(
            final_position[2]
        ),

        "final_height_error_m": float(
            abs(
                final_position[2]
                - DESIRED_HEIGHT
            )
        ),

        "final_x_m": float(
            final_position[0]
        ),

        "final_y_m": float(
            final_position[1]
        ),

        "final_roll_deg": float(
            final_euler[0]
        ),

        "final_pitch_deg": float(
            final_euler[1]
        ),

        "final_yaw_deg": float(
            final_euler[2]
        ),

        "max_tilt_deg": float(
            np.max(history["tilt_deg"])
        ),

        "max_torque_Nm": float(
            np.max(
                np.abs(history["torque"])
            )
        ),

        "saturation_rate_percent": float(
            np.mean(history["saturated"])
            * 100.0
        ),

        "four_foot_contact_rate_percent": float(
            np.mean(four_foot_contact)
            * 100.0
        ),

        "min_stability_margin_m": (
            min_margin
        ),

        "mean_stability_margin_m": (
            mean_margin
        ),

        "valid_margin_rate_percent": (
            valid_margin_rate
        ),

        "max_friction_usage": float(
            np.max(history["friction_usage"])
        ),

        "slip_rate_percent": float(
            np.mean(
                history["slip_speed"]
                > SLIP_SPEED_THRESHOLD
            ) * 100.0
        ),

        "mean_total_fz_N": float(
            np.mean(total_fz[steady_mask])
        ),

        "mean_support_force_error_N": float(
            np.mean(
                np.abs(
                    total_fz[steady_mask]
                    - robot_weight
                )
            )
        ),

        "front_load_percent": float(
            100.0
            * np.sum(mean_foot_fz[:2])
            / max(
                np.sum(mean_foot_fz),
                1e-8
            )
        ),

        "max_other_contacts": int(
            np.max(history["other_contacts"])
        ),
    }

    result["joint_rmse_deg"] = (
        np.degrees(
            result["joint_rmse_rad"]
        )
    )

    for leg_index, leg_name in enumerate(
        LEG_NAMES
    ):

        result[
            f"{leg_name}_mean_fz_N"
        ] = float(
            mean_foot_fz[leg_index]
        )

        result[
            f"{leg_name}_cumulative_slip_mm"
        ] = float(
            cumulative_slip[leg_index]
            * 1000.0
        )

    if return_history:

        return result, history

    return result, None


# ============================================================
# 16. Check controller feasibility
# ============================================================

def check_feasibility(result):

    reasons = []

    if not result["completed"]:

        reasons.append("Incomplete")

    if result["fallen"]:

        reasons.append("Fallen")

    if (
        result["four_foot_contact_rate_percent"]
        < MIN_FOUR_FOOT_CONTACT_RATE
    ):

        reasons.append("Low contact rate")

    if (
        result["saturation_rate_percent"]
        > MAX_SATURATION_RATE
    ):

        reasons.append("Torque saturation")

    if (
        not np.isfinite(
            result["min_stability_margin_m"]
        )
        or result["min_stability_margin_m"]
        <= MIN_STABILITY_MARGIN
    ):

        reasons.append("Invalid stability margin")

    if (
        result["valid_margin_rate_percent"]
        < 99.0
    ):

        reasons.append("Missing support polygon")

    if (
        not np.isfinite(
            result["max_friction_usage"]
        )
        or result["max_friction_usage"]
        > MAX_FRICTION_USAGE
    ):

        reasons.append("Friction limit")

    if result["max_other_contacts"] > 0:

        reasons.append("Other body contacts")

    for metric in SCORE_WEIGHTS:

        if not np.isfinite(result[metric]):

            reasons.append(
                f"Invalid metric: {metric}"
            )

    return (
        len(reasons) == 0,
        "; ".join(reasons)
        if reasons
        else "Feasible"
    )


# ============================================================
# 17. Calculate multi-objective score
# ============================================================

def calculate_score(result, baseline):

    score = 0.0

    for metric, weight in (
        SCORE_WEIGHTS.items()
    ):

        denominator = max(
            abs(baseline[metric]),
            NORMALIZATION_FLOORS[metric]
        )

        # Offset numerator if the normalization
        # floor is active, preserving baseline = 1.

        normalized_value = (
            1.0
            + (
                result[metric]
                - baseline[metric]
            ) / denominator
        )

        score += (
            weight * normalized_value
        )

    return float(score)


# ============================================================
# 18. CSV export helper
# ============================================================

def save_csv(rows, filename):

    if not rows:
        return

    fieldnames = list(
        dict.fromkeys(
            key
            for row in rows
            for key in row.keys()
        )
    )

    with open(
        OUTPUT_DIR / filename,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        writer.writerows(rows)


# ============================================================
# 19. Run grid search
# ============================================================

gain_combinations = list(
    itertools.product(
        KP_LIST,
        KD_LIST
    )
)

# Run baseline first for immediate validation.

baseline_pair = (
    BASELINE_KP,
    BASELINE_KD
)

if baseline_pair not in gain_combinations:

    raise RuntimeError(
        "Baseline must be included in grid."
    )

gain_combinations.remove(
    baseline_pair
)

gain_combinations.insert(
    0,
    baseline_pair
)

all_results = []

baseline_result = None

baseline_history = None

grid_start_time = time.perf_counter()

print("\n========== Grid Search Start ==========")

for index, (kp, kd) in enumerate(
    gain_combinations,
    start=1
):

    is_baseline = (
        kp == BASELINE_KP
        and kd == BASELINE_KD
    )

    print(
        f"\n[{index:02d}/"
        f"{len(gain_combinations):02d}] "
        f"Kp={kp:6.1f}, Kd={kd:5.1f}",
        flush=True
    )

    result, history = run_experiment(
        kp,
        kd,
        return_history=is_baseline
    )

    feasible, reason = (
        check_feasibility(result)
    )

    result["feasible"] = int(feasible)

    result["feasibility_reason"] = reason

    if is_baseline:

        baseline_result = result.copy()

        baseline_history = history

        if not feasible:

            save_csv(
                [result],
                "baseline_failed.csv"
            )

            raise RuntimeError(
                "Baseline failed validation: "
                + reason
            )

        np.savez_compressed(
            OUTPUT_DIR / "baseline_history.npz",
            **baseline_history
        )

    if feasible:

        result["score"] = calculate_score(
            result,
            baseline_result
        )

    else:

        result["score"] = np.nan

    all_results.append(result)

    # Save partial results after every experiment.

    save_csv(
        all_results,
        "grid_search_progress.csv"
    )

    elapsed = (
        time.perf_counter()
        - grid_start_time
    )

    remaining = (
        elapsed / index
        * (
            len(gain_combinations)
            - index
        )
    )

    print(
        f"  Completed: {result['completed']} | "
        f"Feasible: {result['feasible']}"
    )

    print(
        f"  Joint RMSE: "
        f"{result['joint_rmse_deg']:.4f} deg"
    )

    print(
        f"  Final height: "
        f"{result['final_height_m']:.5f} m"
    )

    print(
        f"  Max drift: "
        f"{result['max_drift_m'] * 1000:.3f} mm"
    )

    print(
        f"  Final pitch: "
        f"{result['final_pitch_deg']:.4f} deg"
    )

    print(
        f"  Peak torque: "
        f"{result['max_torque_Nm']:.3f} Nm"
    )

    print(
        f"  Score: "
        f"{result['score']:.6f}"
    )

    print(
        f"  Reason: {reason}"
    )

    print(
        f"  Elapsed: {elapsed:.1f}s | "
        f"Estimated remaining: "
        f"{remaining:.1f}s",
        flush=True
    )


# ============================================================
# 20. Select best controller
# ============================================================

feasible_results = [
    result
    for result in all_results
    if result["feasible"]
]

if not feasible_results:

    raise RuntimeError(
        "No feasible controller found."
    )

ranked_results = sorted(
    feasible_results,
    key=lambda result: result["score"]
)

for rank, result in enumerate(
    ranked_results,
    start=1
):

    result["rank"] = rank

best_result = ranked_results[0]

baseline_result = next(
    result
    for result in all_results
    if (
        result["kp"] == BASELINE_KP
        and result["kd"] == BASELINE_KD
    )
)

best_kp = best_result["kp"]

best_kd = best_result["kd"]

save_csv(
    all_results,
    "grid_search_results.csv"
)

save_csv(
    ranked_results,
    "ranked_feasible_results.csv"
)

save_csv(
    [best_result],
    "best_controller.csv"
)

save_csv(
    [baseline_result],
    "baseline_controller.csv"
)

print("\n========== Top 10 Controllers ==========")

for result in ranked_results[:10]:

    print(
        f"Rank {result['rank']:2d} | "
        f"Kp={result['kp']:6.1f} | "
        f"Kd={result['kd']:5.1f} | "
        f"Score={result['score']:.6f} | "
        f"RMSE={result['joint_rmse_deg']:.3f} deg"
    )

print("\n========== Best Controller ==========")

print("Best Kp:", best_kp)
print("Best Kd:", best_kd)

print(
    "Best score:",
    best_result["score"]
)

print(
    "Feasible controllers:",
    len(feasible_results),
    "/",
    len(all_results)
)


# ============================================================
# 21. Re-run best controller
# ============================================================

print("\nRe-running best controller...")

best_retest, best_history = run_experiment(
    best_kp,
    best_kd,
    return_history=True
)

best_retest["score"] = calculate_score(
    best_retest,
    baseline_result
)

retest_feasible, retest_reason = (
    check_feasibility(best_retest)
)

best_retest["feasible"] = int(
    retest_feasible
)

best_retest["feasibility_reason"] = (
    retest_reason
)

save_csv(
    [best_retest],
    "best_controller_retest.csv"
)

np.savez_compressed(
    OUTPUT_DIR / "best_history.npz",
    **best_history
)

print(
    "Best controller retest score:",
    best_retest["score"]
)

print(
    "Retest score difference:",
    abs(
        best_retest["score"]
        - best_result["score"]
    )
)

print("Retest feasible:", retest_feasible)

if not retest_feasible:

    print(
        "WARNING: Best controller did not "
        "pass the repeated simulation."
    )


# ============================================================
# 22. Plot configuration
# ============================================================

plt.rcParams.update({

    "font.size": 11,

    "axes.titlesize": 13,

    "axes.labelsize": 11,

    "figure.dpi": 120,

    "savefig.dpi": 300,

    "axes.grid": True,

    "grid.alpha": 0.25,

    "pdf.fonttype": 42,

})


def save_figure(fig, name):

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / f"{name}.pdf",
        bbox_inches="tight"
    )

    fig.savefig(
        OUTPUT_DIR / f"{name}.png",
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Saved:", name)


# ============================================================
# 23. Heatmap function
# ============================================================

def plot_heatmap(
    metric,
    title,
    colorbar_label,
    filename,
    multiplier=1.0,
    cmap="viridis_r",
    decimals=3,
    feasible_only=False
):

    matrix = np.full(
        (
            len(KP_LIST),
            len(KD_LIST)
        ),
        np.nan
    )

    feasibility_matrix = np.zeros(
        matrix.shape,
        dtype=bool
    )

    for result in all_results:

        i = KP_LIST.index(
            result["kp"]
        )

        j = KD_LIST.index(
            result["kd"]
        )

        feasibility_matrix[i, j] = bool(
            result["feasible"]
        )

        if (
            feasible_only
            and not result["feasible"]
        ):

            continue

        value = result.get(
            metric,
            np.nan
        )

        if np.isfinite(value):

            matrix[i, j] = (
                value * multiplier
            )

    fig, ax = plt.subplots(
        figsize=(10, 7)
    )

    color_map = plt.get_cmap(
        cmap
    ).copy()

    color_map.set_bad("#dddddd")

    image = ax.imshow(
        np.ma.masked_invalid(matrix),
        cmap=color_map,
        aspect="auto",
        origin="lower"
    )

    ax.set_xticks(
        np.arange(len(KD_LIST))
    )

    ax.set_xticklabels(KD_LIST)

    ax.set_yticks(
        np.arange(len(KP_LIST))
    )

    ax.set_yticklabels(KP_LIST)

    ax.set_xlabel("Kd")

    ax.set_ylabel("Kp")

    ax.set_title(title)

    ax.grid(False)

    for i in range(len(KP_LIST)):

        for j in range(len(KD_LIST)):

            value = matrix[i, j]

            if np.isfinite(value):

                label = (
                    f"{value:.{decimals}f}"
                )

                if not feasibility_matrix[i, j]:

                    label += "\nX"

                color_value = image.cmap(
                    image.norm(value)
                )

                luminance = (
                    0.299 * color_value[0]
                    + 0.587 * color_value[1]
                    + 0.114 * color_value[2]
                )

                text_color = (
                    "black"
                    if luminance > 0.55
                    else "white"
                )

            else:

                label = "N/A"

                text_color = "black"

            ax.text(
                j,
                i,
                label,
                ha="center",
                va="center",
                fontsize=8,
                color=text_color
            )

    # Mark baseline with blue rectangle.

    baseline_i = KP_LIST.index(
        BASELINE_KP
    )

    baseline_j = KD_LIST.index(
        BASELINE_KD
    )

    baseline_rect = plt.Rectangle(
        (
            baseline_j - 0.48,
            baseline_i - 0.48
        ),
        0.96,
        0.96,
        fill=False,
        edgecolor="deepskyblue",
        linewidth=2.5,
        label="Baseline"
    )

    ax.add_patch(baseline_rect)

    # Mark selected best controller.

    best_i = KP_LIST.index(best_kp)

    best_j = KD_LIST.index(best_kd)

    best_rect = plt.Rectangle(
        (
            best_j - 0.42,
            best_i - 0.42
        ),
        0.84,
        0.84,
        fill=False,
        edgecolor="red",
        linewidth=2.5,
        label="Best"
    )

    ax.add_patch(best_rect)

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.10),
        ncol=2
    )

    colorbar = fig.colorbar(
        image,
        ax=ax
    )

    colorbar.set_label(
        colorbar_label
    )

    save_figure(
        fig,
        filename
    )


# ============================================================
# 24. Generate parameter heatmaps
# ============================================================

print("\n========== Generate Figures ==========")

plot_heatmap(
    "joint_rmse_deg",
    "Joint Tracking RMSE",
    "RMSE (deg)",
    "01_Joint_RMSE_Heatmap"
)

plot_heatmap(
    "height_rmse_m",
    "Base Height RMSE",
    "RMSE (mm)",
    "02_Height_RMSE_Heatmap",
    multiplier=1000.0,
    decimals=2
)

plot_heatmap(
    "max_drift_m",
    "Maximum Horizontal Drift",
    "Drift (mm)",
    "03_Drift_Heatmap",
    multiplier=1000.0,
    decimals=2
)

plot_heatmap(
    "tilt_rmse_deg",
    "Body Tilt RMSE",
    "Tilt RMSE (deg)",
    "04_Tilt_RMSE_Heatmap"
)

plot_heatmap(
    "max_torque_Nm",
    "Peak Joint Torque",
    "Torque (Nm)",
    "05_Peak_Torque_Heatmap"
)

plot_heatmap(
    "torque_rms_Nm",
    "Joint Torque RMS",
    "Torque RMS (Nm)",
    "06_Torque_RMS_Heatmap"
)

plot_heatmap(
    "saturation_rate_percent",
    "Torque Saturation Rate",
    "Saturation (%)",
    "07_Saturation_Heatmap"
)

plot_heatmap(
    "four_foot_contact_rate_percent",
    "Four Foot Contact Rate",
    "Contact rate (%)",
    "08_Contact_Rate_Heatmap",
    cmap="viridis",
    decimals=2
)

plot_heatmap(
    "min_stability_margin_m",
    "Minimum Static Stability Margin",
    "Margin (mm)",
    "09_Stability_Margin_Heatmap",
    multiplier=1000.0,
    cmap="viridis",
    decimals=2
)

plot_heatmap(
    "mean_cumulative_slip_mm",
    "Mean Cumulative Tangential Motion",
    "Distance (mm)",
    "10_Cumulative_Slip_Heatmap"
)

plot_heatmap(
    "max_friction_usage",
    "Maximum Circular Friction Utilization",
    "Friction ratio",
    "11_Friction_Heatmap"
)

plot_heatmap(
    "score",
    "Multi-objective Controller Score",
    "Normalized score",
    "12_Overall_Score_Heatmap",
    feasible_only=True
)

plot_heatmap(
    "feasible",
    "Controller Feasibility",
    "0 = Infeasible, 1 = Feasible",
    "13_Feasibility_Heatmap",
    cmap="RdYlGn",
    decimals=0
)

plot_heatmap(
    "joint_velocity_rms_rad_s",
    "Joint Velocity RMS",
    "Velocity (rad/s)",
    "14_Joint_Velocity_Heatmap",
    decimals=4
)

plot_heatmap(
    "torque_rate_rms_Nm_s",
    "Torque Rate RMS",
    "Torque rate (Nm/s)",
    "15_Torque_Rate_Heatmap",
    decimals=2
)


# ============================================================
# 25. Baseline vs best comparison
# ============================================================

baseline_label = (
    f"Baseline ({BASELINE_KP}, "
    f"{BASELINE_KD})"
)

best_label = (
    f"Best ({best_kp:g}, "
    f"{best_kd:g})"
)


def plot_comparison(
    ax,
    history_key,
    ylabel,
    title,
    column=None,
    multiplier=1.0,
    reference=None
):

    for history, label in [

        (
            baseline_history,
            baseline_label
        ),

        (
            best_history,
            best_label
        )

    ]:

        values = history[history_key]

        if column is not None:

            values = values[:, column]

        ax.plot(
            history["time"],
            values * multiplier,
            label=label,
            linewidth=1.5
        )

    if reference is not None:

        ax.axhline(
            reference,
            linestyle="--",
            color="black",
            alpha=0.6,
            label="Reference"
        )

    ax.set_title(title)

    ax.set_xlabel("Time (s)")

    ax.set_ylabel(ylabel)

    ax.legend()


# ============================================================
# 26. Compare body motion
# ============================================================

fig, axes = plt.subplots(
    4,
    1,
    figsize=(11, 13)
)

plot_comparison(
    axes[0],
    "position",
    "Height (m)",
    "Base Height",
    column=2,
    reference=DESIRED_HEIGHT
)

plot_comparison(
    axes[1],
    "drift",
    "Drift (mm)",
    "Horizontal Drift",
    multiplier=1000.0
)

plot_comparison(
    axes[2],
    "euler_deg",
    "Pitch (deg)",
    "Body Pitch",
    column=1,
    reference=0.0
)

plot_comparison(
    axes[3],
    "euler_deg",
    "Roll (deg)",
    "Body Roll",
    column=0,
    reference=0.0
)

save_figure(
    fig,
    "16_Baseline_vs_Best_Base_Motion"
)


# ============================================================
# 27. Compare joint tracking
# ============================================================

fig, axes = plt.subplots(
    4,
    3,
    figsize=(16, 12)
)

for i, ax in enumerate(axes.flat):

    ax.plot(
        baseline_history["time"],
        np.degrees(
            baseline_history[
                "joint_error"
            ][:, i]
        ),
        label=baseline_label
    )

    ax.plot(
        best_history["time"],
        np.degrees(
            best_history[
                "joint_error"
            ][:, i]
        ),
        label=best_label
    )

    ax.axhline(
        0.0,
        linestyle="--",
        color="black",
        alpha=0.5
    )

    ax.set_title(JOINT_NAMES[i])

    ax.set_xlabel("Time (s)")

    ax.set_ylabel("Error (deg)")

    if i == 0:

        ax.legend(fontsize=8)

save_figure(
    fig,
    "17_Baseline_vs_Best_Joint_Error"
)


# ============================================================
# 28. Compare joint torque
# ============================================================

fig, axes = plt.subplots(
    4,
    3,
    figsize=(16, 12)
)

for i, ax in enumerate(axes.flat):

    ax.plot(
        baseline_history["time"],
        baseline_history[
            "torque"
        ][:, i],
        label=baseline_label
    )

    ax.plot(
        best_history["time"],
        best_history[
            "torque"
        ][:, i],
        label=best_label
    )

    ax.axhline(
        torque_upper[i],
        linestyle="--",
        color="red",
        alpha=0.5
    )

    ax.axhline(
        torque_lower[i],
        linestyle="--",
        color="red",
        alpha=0.5
    )

    ax.set_title(JOINT_NAMES[i])

    ax.set_xlabel("Time (s)")

    ax.set_ylabel("Torque (Nm)")

    if i == 0:

        ax.legend(fontsize=8)

save_figure(
    fig,
    "18_Baseline_vs_Best_Joint_Torque"
)


# ============================================================
# 29. Compare foot vertical forces
# ============================================================

fig, axes = plt.subplots(
    2,
    2,
    figsize=(12, 8)
)

for i, ax in enumerate(axes.flat):

    ax.plot(
        baseline_history["time"],
        baseline_history[
            "foot_forces"
        ][:, i, 2],
        label=baseline_label
    )

    ax.plot(
        best_history["time"],
        best_history[
            "foot_forces"
        ][:, i, 2],
        label=best_label
    )

    ax.axhline(
        robot_weight / 4.0,
        linestyle="--",
        color="black",
        alpha=0.5,
        label="Equal load reference"
    )

    ax.set_title(LEG_NAMES[i])

    ax.set_xlabel("Time (s)")

    ax.set_ylabel("Vertical force (N)")

    ax.legend(fontsize=8)

save_figure(
    fig,
    "19_Baseline_vs_Best_Vertical_GRF"
)


# ============================================================
# 30. Compare stability margin
# ============================================================

fig, ax = plt.subplots(
    figsize=(11, 5)
)

plot_comparison(
    ax,
    "stability_margin",
    "Margin (mm)",
    "Static Stability Margin",
    multiplier=1000.0,
    reference=0.0
)

save_figure(
    fig,
    "20_Baseline_vs_Best_Stability_Margin"
)


# ============================================================
# 31. Compare cumulative slip
# ============================================================

fig, axes = plt.subplots(
    2,
    2,
    figsize=(12, 8)
)

for i, ax in enumerate(axes.flat):

    plot_comparison(
        ax,
        "cumulative_slip",
        "Distance (mm)",
        f"{LEG_NAMES[i]} Tangential Motion",
        column=i,
        multiplier=1000.0
    )

save_figure(
    fig,
    "21_Baseline_vs_Best_Cumulative_Slip"
)


# ============================================================
# 32. Compare overall performance
# ============================================================

metric_names = list(
    SCORE_WEIGHTS.keys()
)

short_labels = [

    "Joint RMSE",

    "Height RMSE",

    "Max drift",

    "Tilt RMSE",

    "Torque RMS",

    "Joint velocity",

    "Torque rate",

    "Tangential motion"

]

baseline_normalized = np.ones(
    len(metric_names)
)

best_normalized = []

comparison_rows = []

for metric in metric_names:

    baseline_value = baseline_result[
        metric
    ]

    best_value = best_result[
        metric
    ]

    denominator = max(
        abs(baseline_value),
        NORMALIZATION_FLOORS[metric]
    )

    ratio = (
        1.0
        + (
            best_value
            - baseline_value
        ) / denominator
    )

    best_normalized.append(ratio)

    if abs(baseline_value) > 1e-12:

        improvement = (
            (
                baseline_value
                - best_value
            )
            / abs(baseline_value)
            * 100.0
        )

    else:

        improvement = np.nan

    comparison_rows.append({

        "metric": metric,

        "weight": SCORE_WEIGHTS[metric],

        "baseline": baseline_value,

        "best": best_value,

        "normalized_cost": ratio,

        "improvement_percent": improvement

    })


save_csv(
    comparison_rows,
    "baseline_vs_best_comparison.csv"
)

x = np.arange(
    len(metric_names)
)

bar_width = 0.36

fig, ax = plt.subplots(
    figsize=(13, 6)
)

ax.bar(
    x - bar_width / 2,
    baseline_normalized,
    bar_width,
    label=baseline_label
)

ax.bar(
    x + bar_width / 2,
    best_normalized,
    bar_width,
    label=best_label
)

ax.axhline(
    1.0,
    color="black",
    linestyle="--",
    alpha=0.6
)

ax.set_xticks(x)

ax.set_xticklabels(
    short_labels,
    rotation=25,
    ha="right"
)

ax.set_ylabel("Normalized cost")

ax.set_title(
    "Baseline vs Best Controller"
)

ax.legend()

save_figure(
    fig,
    "22_Normalized_Performance_Comparison"
)


# ============================================================
# 33. Top 10 controller ranking
# ============================================================

top_results = ranked_results[:10]

labels = [

    f"Kp={r['kp']:g}, Kd={r['kd']:g}"

    for r in top_results

]

scores = [

    r["score"]

    for r in top_results

]

fig, ax = plt.subplots(
    figsize=(10, 6)
)

ax.barh(
    labels,
    scores
)

ax.invert_yaxis()

ax.axvline(
    1.0,
    color="red",
    linestyle="--",
    label="Baseline score"
)

ax.set_xlabel("Overall score")

ax.set_title(
    "Top 10 Feasible PD Controllers"
)

ax.legend()

save_figure(
    fig,
    "23_Top10_Controller_Ranking"
)


# ============================================================
# 34. Gain sensitivity curves
# ============================================================

fig, axes = plt.subplots(
    1,
    2,
    figsize=(14, 5)
)

for kd in KD_LIST:

    values = []

    for kp in KP_LIST:

        result = next(

            r for r in all_results

            if (
                r["kp"] == kp
                and r["kd"] == kd
            )

        )

        values.append(
            result["score"]
        )

    axes[0].plot(
        KP_LIST,
        values,
        marker="o",
        label=f"Kd={kd}"
    )

axes[0].set_xlabel("Kp")

axes[0].set_ylabel("Overall score")

axes[0].set_title(
    "Sensitivity to Kp"
)

axes[0].legend(fontsize=8)

for kp in KP_LIST:

    values = []

    for kd in KD_LIST:

        result = next(

            r for r in all_results

            if (
                r["kp"] == kp
                and r["kd"] == kd
            )

        )

        values.append(
            result["score"]
        )

    axes[1].plot(
        KD_LIST,
        values,
        marker="o",
        label=f"Kp={kp}"
    )

axes[1].set_xlabel("Kd")

axes[1].set_ylabel("Overall score")

axes[1].set_title(
    "Sensitivity to Kd"
)

axes[1].legend(fontsize=8)

save_figure(
    fig,
    "24_Gain_Sensitivity"
)


# ============================================================
# 35. Final report
# ============================================================

print("\n" + "=" * 75)

print("V6.3.4 - FINAL OPTIMIZATION REPORT")

print("=" * 75)

print(
    f"Total experiments: "
    f"{len(all_results)}"
)

print(
    f"Feasible experiments: "
    f"{len(feasible_results)}"
)

print(
    f"Infeasible experiments: "
    f"{len(all_results) - len(feasible_results)}"
)

print(
    f"Baseline Kp: {BASELINE_KP}"
)

print(
    f"Baseline Kd: {BASELINE_KD}"
)

print(
    f"Best Kp: {best_kp}"
)

print(
    f"Best Kd: {best_kd}"
)

print(
    f"Baseline score: "
    f"{baseline_result['score']:.6f}"
)

print(
    f"Best score: "
    f"{best_result['score']:.6f}"
)

print(
    f"Weighted cost reduction: "
    f"{(1.0 - best_result['score']) * 100:.2f}%"
)

print("\n========== Metric Comparison ==========")

print(
    f"{'Metric':36s}"
    f"{'Baseline':>13s}"
    f"{'Best':>13s}"
    f"{'Change':>12s}"
)

for row in comparison_rows:

    print(
        f"{row['metric']:36s}"
        f"{row['baseline']:13.6f}"
        f"{row['best']:13.6f}"
        f"{row['improvement_percent']:11.2f}%"
    )

print("\n========== Best Controller Details ==========")

for key, value in best_result.items():

    if isinstance(
        value,
        (float, np.floating)
    ):

        print(
            f"{key:42s}: "
            f"{value:.6f}"
        )

    else:

        print(
            f"{key:42s}: {value}"
        )

print("\n========== Output Directory ==========")

print(OUTPUT_DIR)

print(
    "\nTotal wall time:",
    time.perf_counter() - grid_start_time,
    "seconds"
)

print("\nV6.3.4 Finished.")
