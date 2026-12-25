
import csv
import time
from pathlib import Path
from datetime import datetime

import mujoco
import mujoco.viewer
import numpy as np
import matplotlib.pyplot as plt

from scipy.spatial import ConvexHull


# =========================================================
# V6.3.3 - Go2 Contact and Ground Reaction Force Analysis
# =========================================================


# =========================================================
# 1. Configuration
# =========================================================

CURRENT_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    Path(__file__).resolve().parents[3] / "third_party" / "mujoco_menagerie"
    / "unitree_go2"
    / "scene.xml"
)

if not MODEL_PATH.is_file():
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}"
    )

TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")

OUTPUT_DIR = (
    CURRENT_DIR
    / "results"
    / f"V6_3_3_Contact_{TIMESTAMP}"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DT = 0.001
T = 20.0

KP = 40.0
KD = 3.0

ENABLE_VIEWER = True
REAL_TIME = True

VIEWER_UPDATE_INTERVAL = 20

CONTACT_FORCE_THRESHOLD = 1.0
SLIP_SPEED_THRESHOLD = 0.01

MIN_BASE_HEIGHT = 0.12
MAX_TILT_DEG = 45.0

LEGS = ["FL", "FR", "RL", "RR"]

JOINT_NAMES = [
    f"{leg}_{joint}_joint"
    for leg in LEGS
    for joint in ["hip", "thigh", "calf"]
]

FOOT_GEOM_NAMES = {
    "FL": ["FL"],
    "FR": ["FR"],
    "RL": ["RL"],
    "RR": ["RR"],
}

# =========================================================
# 2. Load MuJoCo model
# =========================================================

print("=" * 65)
print("V6.3.3 - Go2 Contact Analysis")
print("=" * 65)

print("MuJoCo version:", mujoco.__version__)
print("Model path:", MODEL_PATH)

model = mujoco.MjModel.from_xml_path(
    str(MODEL_PATH)
)

model.opt.timestep = DT
model.opt.gravity[:] = [0.0, 0.0, -9.81]

data = mujoco.MjData(model)

steps = int(round(T / DT))

print("\n========== Model Information ==========")

print("nq =", model.nq)
print("nv =", model.nv)
print("nu =", model.nu)

print("Simulation timestep:", DT)
print("Control frequency:", 1.0 / DT, "Hz")
print("Simulation duration:", T, "s")
print("Simulation steps:", steps)


# =========================================================
# 3. Joint and actuator mapping
# =========================================================

def get_id(obj_type, name):

    obj_id = mujoco.mj_name2id(
        model,
        obj_type,
        name
    )

    if obj_id < 0:
        raise ValueError(
            f"Cannot find object: {name}"
        )

    return obj_id


joint_ids = np.array([
    get_id(
        mujoco.mjtObj.mjOBJ_JOINT,
        name
    )
    for name in JOINT_NAMES
])

qpos_ids = model.jnt_qposadr[joint_ids]
qvel_ids = model.jnt_dofadr[joint_ids]

actuator_ids = []

for joint_id in joint_ids:

    matches = [
        a
        for a in range(model.nu)
        if (
            model.actuator_trntype[a]
            == mujoco.mjtTrn.mjTRN_JOINT
            and model.actuator_trnid[a, 0]
            == joint_id
        )
    ]

    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one actuator for joint {joint_id}"
        )

    actuator_ids.append(matches[0])

actuator_ids = np.asarray(
    actuator_ids,
    dtype=int
)

print("\n========== Joint Mapping ==========")

for i, name in enumerate(JOINT_NAMES):

    print(
        f"{i:2d} "
        f"{name:22s} "
        f"qpos={qpos_ids[i]:2d} "
        f"qvel={qvel_ids[i]:2d} "
        f"actuator={actuator_ids[i]:2d}"
    )


# =========================================================
# 4. Verify actuator configuration
# =========================================================

for actuator_id in actuator_ids:

    valid = (
        model.actuator_gaintype[actuator_id]
        == mujoco.mjtGain.mjGAIN_FIXED

        and model.actuator_biastype[actuator_id]
        == mujoco.mjtBias.mjBIAS_NONE

        and model.actuator_dyntype[actuator_id]
        == mujoco.mjtDyn.mjDYN_NONE

        and np.isclose(
            model.actuator_gainprm[actuator_id, 0],
            1.0
        )

        and np.isclose(
            model.actuator_gear[actuator_id, 0],
            1.0
        )
    )

    if not valid:

        raise RuntimeError(
            "This script requires direct torque "
            "actuators with unit gain and gear."
        )


# =========================================================
# 5. Floating base information
# =========================================================

free_joints = np.where(
    model.jnt_type
    == mujoco.mjtJoint.mjJNT_FREE
)[0]

if len(free_joints) != 1:

    raise RuntimeError(
        "Expected exactly one floating base."
    )

base_joint_id = free_joints[0]

base_body_id = model.jnt_bodyid[
    base_joint_id
]

base_qpos_id = model.jnt_qposadr[
    base_joint_id
]

base_qvel_id = model.jnt_dofadr[
    base_joint_id
]

robot_mass = float(
    model.body_subtreemass[base_body_id]
)

robot_weight = (
    robot_mass
    * abs(model.opt.gravity[2])
)

print("\n========== Robot Information ==========")

print("Robot mass:", robot_mass, "kg")
print("Robot weight:", robot_weight, "N")

print(
    "Equal foot load reference:",
    robot_weight / 4.0,
    "N"
)


# =========================================================
# 6. Initial standing configuration
# =========================================================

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

    print("\nUsing home keyframe.")

else:

    mujoco.mj_resetData(
        model,
        data
    )

    data.qpos[
        base_qpos_id:base_qpos_id + 3
    ] = [0.0, 0.0, 0.27]

    data.qpos[
        base_qpos_id + 3:base_qpos_id + 7
    ] = [1.0, 0.0, 0.0, 0.0]

    data.qpos[qpos_ids] = np.tile(
        [0.0, 0.9, -1.8],
        4
    )

    print("\nUsing default standing pose.")

data.qvel[:] = 0.0
data.ctrl[:] = 0.0

mujoco.mj_forward(
    model,
    data
)

q_des = data.qpos[qpos_ids].copy()

dq_des = np.zeros(12)

initial_base_position = data.qpos[
    base_qpos_id:base_qpos_id + 3
].copy()

print("\n========== Target Joint Positions ==========")

for i, name in enumerate(JOINT_NAMES):

    print(
        f"{name:22s}: "
        f"{q_des[i]:8.4f} rad"
    )

print(
    "Initial base position:",
    initial_base_position
)


# =========================================================
# 7. Actuator torque limits
# =========================================================

torque_lower = np.full(12, -np.inf)
torque_upper = np.full(12, np.inf)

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

if np.any(torque_lower > torque_upper):

    raise RuntimeError(
        "Inconsistent actuator limits."
    )

print("\n========== Torque Limits ==========")

for i, name in enumerate(JOINT_NAMES):

    print(
        f"{name:22s}: "
        f"[{torque_lower[i]:7.2f}, "
        f"{torque_upper[i]:7.2f}] Nm"
    )


# =========================================================
# 8. Identify foot collision geoms
# =========================================================

foot_geom_ids = {}

for leg in LEGS:

    ids = []

    if FOOT_GEOM_NAMES[leg]:

        ids = [
            get_id(
                mujoco.mjtObj.mjOBJ_GEOM,
                name
            )
            for name in FOOT_GEOM_NAMES[leg]
        ]

    else:

        for geom_id in range(model.ngeom):

            geom_name = (
                mujoco.mj_id2name(
                    model,
                    mujoco.mjtObj.mjOBJ_GEOM,
                    geom_id
                )
                or ""
            )

            body_id = model.geom_bodyid[
                geom_id
            ]

            body_name = (
                mujoco.mj_id2name(
                    model,
                    mujoco.mjtObj.mjOBJ_BODY,
                    body_id
                )
                or ""
            )

            combined = (
                geom_name + " " + body_name
            ).lower()

            collision_enabled = (
                model.geom_contype[geom_id] != 0
                or
                model.geom_conaffinity[geom_id] != 0
            )

            if (
                leg.lower() in combined
                and "foot" in combined
                and collision_enabled
            ):

                ids.append(geom_id)

    if not ids:

        print("\nAvailable collision geoms:")

        for geom_id in range(model.ngeom):

            if (
                model.geom_contype[geom_id] == 0
                and
                model.geom_conaffinity[geom_id] == 0
            ):
                continue

            print(
                geom_id,
                mujoco.mj_id2name(
                    model,
                    mujoco.mjtObj.mjOBJ_GEOM,
                    geom_id
                ),
                mujoco.mj_id2name(
                    model,
                    mujoco.mjtObj.mjOBJ_BODY,
                    model.geom_bodyid[geom_id]
                )
            )

        raise RuntimeError(
            f"No foot collision geom found for {leg}. "
            "Check FOOT_GEOM_NAMES."
        )

    foot_geom_ids[leg] = set(ids)

print("\n========== Foot Collision Geoms ==========")

for leg in LEGS:

    print(
        leg,
        [
            mujoco.mj_id2name(
                model,
                mujoco.mjtObj.mjOBJ_GEOM,
                geom_id
            )
            for geom_id in foot_geom_ids[leg]
        ]
    )


# =========================================================
# 9. Identify ground collision geoms
# =========================================================

ground_geom_ids = {
    geom_id
    for geom_id in range(model.ngeom)
    if (
        model.geom_type[geom_id]
        == mujoco.mjtGeom.mjGEOM_PLANE

        and model.geom_bodyid[geom_id] == 0
    )
}

if not ground_geom_ids:

    raise RuntimeError(
        "No fixed ground plane found."
    )

print("\n========== Ground Geoms ==========")

for geom_id in ground_geom_ids:

    print(
        geom_id,
        mujoco.mj_id2name(
            model,
            mujoco.mjtObj.mjOBJ_GEOM,
            geom_id
        )
    )


# =========================================================
# 10. Quaternion to Euler angles
# =========================================================

def quaternion_to_euler(quat):

    w, x, y, z = quat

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

    return np.degrees(
        [roll, pitch, yaw]
    )


# =========================================================
# 11. Support polygon and stability margin
# =========================================================

def calculate_stability_margin(
    contact_points,
    com_xy
):

    if len(contact_points) < 3:

        return np.nan

    points = np.asarray(
        contact_points,
        dtype=float
    ).reshape(-1, 2)

    points = np.unique(
        points,
        axis=0
    )

    if len(points) < 3:

        return np.nan

    centered_points = (
        points - points.mean(axis=0)
    )

    if np.linalg.matrix_rank(
        centered_points
    ) < 2:

        return np.nan

    hull = ConvexHull(points)

    normals = hull.equations[:, :2]

    offsets = hull.equations[:, 2]

    distances = -(
        normals @ com_xy + offsets
    ) / np.linalg.norm(
        normals,
        axis=1
    )

    return float(
        np.min(distances)
    )


# =========================================================
# 12. Read foot-ground contact information
# =========================================================

def read_contact_information():

    forces = np.zeros((4, 3))

    normal_forces = np.zeros(4)

    friction_usage = np.zeros(4)

    slip_speed = np.zeros(4)

    contact_counts = np.zeros(
        4,
        dtype=int
    )

    foot_position_sum = np.zeros((4, 3))

    foot_position_weight = np.zeros(4)

    contact_points = []

    cop_numerator = np.zeros(2)

    cop_denominator = 0.0

    generalized_force = np.zeros(
        model.nv
    )

    other_active_contacts = 0

    for contact_id in range(data.ncon):

        contact = data.contact[
            contact_id
        ]

        if contact.efc_address < 0:

            continue

        geom1 = int(contact.geom1)
        geom2 = int(contact.geom2)

        leg_index = None

        foot_geom = None

        force_sign = 0.0

        # ---------------------------------------------
        # Identify which foot is in contact
        # ---------------------------------------------

        for i, leg in enumerate(LEGS):

            if (
                geom1 in ground_geom_ids
                and
                geom2 in foot_geom_ids[leg]
            ):

                leg_index = i
                foot_geom = geom2
                force_sign = 1.0

                break

            if (
                geom2 in ground_geom_ids
                and
                geom1 in foot_geom_ids[leg]
            ):

                leg_index = i
                foot_geom = geom1
                force_sign = -1.0

                break

        if leg_index is None:

            other_active_contacts += 1

            continue

        # ---------------------------------------------
        # Read contact force and moment
        # ---------------------------------------------

        wrench_local = np.zeros(6)

        mujoco.mj_contactForce(
            model,
            data,
            contact_id,
            wrench_local
        )

        contact_frame = contact.frame.reshape(
            3,
            3
        )

        force_world = force_sign * (
            contact_frame.T
            @ wrench_local[:3]
        )

        moment_world = force_sign * (
            contact_frame.T
            @ wrench_local[3:]
        )

        normal_force = max(
            float(wrench_local[0]),
            0.0
        )

        forces[leg_index] += force_world

        normal_forces[
            leg_index
        ] += normal_force

        if normal_force <= 1e-8:

            continue

        contact_counts[leg_index] += 1

        # ---------------------------------------------
        # Friction utilization
        # ---------------------------------------------

        tangential_force = np.linalg.norm(
            wrench_local[1:3]
        )

        mu = float(
            contact.friction[0]
        )

        friction_ratio = (
            tangential_force
            / max(
                mu * normal_force,
                1e-12
            )
        )

        friction_usage[leg_index] = max(
            friction_usage[leg_index],
            friction_ratio
        )

        # ---------------------------------------------
        # Contact point position
        # ---------------------------------------------

        point = contact.pos.copy()

        body_id = model.geom_bodyid[
            foot_geom
        ]

        foot_position_sum[leg_index] += (
            normal_force * point
        )

        foot_position_weight[
            leg_index
        ] += normal_force

        # ---------------------------------------------
        # Contact Jacobian
        # ---------------------------------------------

        jacp = np.zeros(
            (3, model.nv)
        )

        jacr = np.zeros(
            (3, model.nv)
        )

        mujoco.mj_jac(
            model,
            data,
            jacp,
            jacr,
            point,
            body_id
        )

        # ---------------------------------------------
        # Contact point velocity
        # ---------------------------------------------

        point_velocity = (
            jacp @ data.qvel
        )

        normal = contact_frame[0]

        normal_velocity = (
            np.dot(
                point_velocity,
                normal
            ) * normal
        )

        tangent_velocity = (
            point_velocity
            - normal_velocity
        )

        current_slip_speed = (
            np.linalg.norm(
                tangent_velocity
            )
        )

        slip_speed[leg_index] = max(
            slip_speed[leg_index],
            current_slip_speed
        )

        # ---------------------------------------------
        # Generalized contact force
        # ---------------------------------------------

        generalized_force += (
            jacp.T @ force_world
            +
            jacr.T @ moment_world
        )

        # ---------------------------------------------
        # Support polygon
        # ---------------------------------------------

        if (
            force_world[2]
            > CONTACT_FORCE_THRESHOLD
        ):

            contact_points.append(
                point[:2].copy()
            )

        # ---------------------------------------------
        # Center of pressure
        # ---------------------------------------------

        if force_world[2] > 0.0:

            cop_numerator += (
                force_world[2]
                * point[:2]
            )

            cop_denominator += (
                force_world[2]
            )

    # -----------------------------------------------------
    # Contact state
    # -----------------------------------------------------

    contact_state = (
        normal_forces
        > CONTACT_FORCE_THRESHOLD
    )

    slip_state = (
        contact_state
        &
        (
            slip_speed
            > SLIP_SPEED_THRESHOLD
        )
    )

    # -----------------------------------------------------
    # Representative foot contact position
    # -----------------------------------------------------

    foot_positions = np.full(
        (4, 3),
        np.nan
    )

    for i in range(4):

        if foot_position_weight[i] > 1e-8:

            foot_positions[i] = (
                foot_position_sum[i]
                / foot_position_weight[i]
            )

    # -----------------------------------------------------
    # Center of pressure
    # -----------------------------------------------------

    if cop_denominator > 1e-8:

        cop = (
            cop_numerator
            / cop_denominator
        )

    else:

        cop = np.full(
            2,
            np.nan
        )

    # -----------------------------------------------------
    # Center of mass
    # -----------------------------------------------------

    com = data.subtree_com[
        base_body_id
    ].copy()

    stability_margin = (
        calculate_stability_margin(
            contact_points,
            com[:2]
        )
    )

    return {
        "forces": forces,
        "normal_forces": normal_forces,
        "contact": contact_state,
        "contact_counts": contact_counts,
        "friction_usage": friction_usage,
        "slip_speed": slip_speed,
        "slip_state": slip_state,
        "foot_positions": foot_positions,
        "cop": cop,
        "com": com,
        "margin": stability_margin,
        "generalized_force": generalized_force,
        "other_active_contacts": other_active_contacts,
    }


# =========================================================
# 13. History initialization
# =========================================================

history = {
    "time": [],
    "base_position": [],
    "base_euler": [],
    "base_linear_velocity": [],
    "base_angular_velocity": [],
    "joint_position": [],
    "joint_velocity": [],
    "joint_error": [],
    "torque": [],
    "torque_saturated": [],
    "forces": [],
    "normal_forces": [],
    "contact": [],
    "contact_counts": [],
    "friction_usage": [],
    "slip_speed": [],
    "slip_state": [],
    "cumulative_slip_distance": [],
    "foot_positions": [],
    "cop": [],
    "com": [],
    "margin": [],
    "contact_force_error": [],
    "other_active_contacts": [],
}

cumulative_slip_distance = np.zeros(4)

previous_contact = np.zeros(
    4,
    dtype=bool
)

previous_slip_speed = np.zeros(4)

previous_time = None

fallen = False

termination_reason = "Completed"


# =========================================================
# 14. PD controller
# =========================================================

def pd_controller():

    q = data.qpos[qpos_ids].copy()

    dq = data.qvel[qvel_ids].copy()

    error = q_des - q

    velocity_error = dq_des - dq

    torque_raw = (
        KP * error
        +
        KD * velocity_error
    )

    torque = np.clip(
        torque_raw,
        torque_lower,
        torque_upper
    )

    saturated = (
        np.abs(
            torque_raw - torque
        ) > 1e-8
    )

    return (
        q,
        dq,
        error,
        torque,
        saturated
    )


# =========================================================
# 15. Fall detection
# =========================================================

def check_fall():

    base_height = data.qpos[
        base_qpos_id + 2
    ]

    rotation = data.xmat[
        base_body_id
    ].reshape(3, 3)

    # Angle between body Z axis and world Z axis
    tilt_deg = np.degrees(
        np.arccos(
            np.clip(
                rotation[2, 2],
                -1.0,
                1.0
            )
        )
    )

    if base_height < MIN_BASE_HEIGHT:

        return True, "Base height too low"

    if tilt_deg > MAX_TILT_DEG:

        return True, "Excessive body tilt"

    if not np.all(
        np.isfinite(data.qpos)
    ):

        return True, "Invalid simulation state"

    return False, ""


# =========================================================
# 16. Simulation loop
# =========================================================

def run_simulation(viewer=None):

    global fallen
    global termination_reason
    global previous_contact
    global previous_slip_speed
    global previous_time
    global cumulative_slip_distance

    wall_start = time.perf_counter()

    print("\n========== Simulation Start ==========")

    for step in range(steps + 1):

        if viewer is not None:

            if not viewer.is_running():

                termination_reason = "Viewer closed"

                break

        # -------------------------------------------------
        # PD control
        # -------------------------------------------------

        (
            q,
            dq,
            error,
            torque,
            saturated
        ) = pd_controller()

        data.ctrl[actuator_ids] = torque

        # -------------------------------------------------
        # Synchronize dynamics and contact information
        # -------------------------------------------------

        mujoco.mj_forward(
            model,
            data
        )

        # -------------------------------------------------
        # Read floating base state
        # -------------------------------------------------

        base_position = data.qpos[
            base_qpos_id:
            base_qpos_id + 3
        ].copy()

        quaternion = data.qpos[
            base_qpos_id + 3:
            base_qpos_id + 7
        ].copy()

        euler = quaternion_to_euler(
            quaternion
        )

        body_velocity = np.zeros(6)

        mujoco.mj_objectVelocity(
            model,
            data,
            mujoco.mjtObj.mjOBJ_BODY,
            base_body_id,
            body_velocity,
            0
        )

        base_angular_velocity = (
            body_velocity[:3].copy()
        )

        base_linear_velocity = (
            body_velocity[3:].copy()
        )

        # -------------------------------------------------
        # Read contact information
        # -------------------------------------------------

        result = read_contact_information()

        # -------------------------------------------------
        # Cumulative tangential contact motion
        # -------------------------------------------------

        if previous_time is not None:

            sample_dt = (
                data.time - previous_time
            )

            continuous_contact = (
                previous_contact
                & result["contact"]
            )

            cumulative_slip_distance += (
                0.5
                *
                (
                    previous_slip_speed
                    + result["slip_speed"]
                )
                * sample_dt
                * continuous_contact
            )

        previous_time = float(data.time)

        previous_contact = (
            result["contact"].copy()
        )

        previous_slip_speed = (
            result["slip_speed"].copy()
        )

        # -------------------------------------------------
        # Generalized contact force diagnostic
        # -------------------------------------------------

        contact_force_error = np.linalg.norm(
            result["generalized_force"]
            -
            data.qfrc_constraint
        )

        # -------------------------------------------------
        # Save data
        # -------------------------------------------------

        history["time"].append(
            float(data.time)
        )

        history["base_position"].append(
            base_position
        )

        history["base_euler"].append(
            euler
        )

        history["base_linear_velocity"].append(
            base_linear_velocity
        )

        history["base_angular_velocity"].append(
            base_angular_velocity
        )

        history["joint_position"].append(q)

        history["joint_velocity"].append(dq)

        history["joint_error"].append(error)

        history["torque"].append(
            torque.copy()
        )

        history["torque_saturated"].append(
            saturated.copy()
        )

        for key in [
            "forces",
            "normal_forces",
            "contact",
            "contact_counts",
            "friction_usage",
            "slip_speed",
            "slip_state",
            "foot_positions",
            "cop",
            "com",
            "margin",
            "other_active_contacts",
        ]:

            history[key].append(
                result[key]
            )

        history[
            "cumulative_slip_distance"
        ].append(
            cumulative_slip_distance.copy()
        )

        history[
            "contact_force_error"
        ].append(
            contact_force_error
        )

        # -------------------------------------------------
        # Fall detection
        # -------------------------------------------------

        fallen, reason = check_fall()

        if fallen:

            termination_reason = reason

            print(
                f"\nFall detected at "
                f"t={data.time:.3f}s: {reason}"
            )

            break

        # -------------------------------------------------
        # Print simulation information
        # -------------------------------------------------

        if step % int(1.0 / DT) == 0:

            total_fz = np.sum(
                result["forces"][:, 2]
            )

            front_fz = np.sum(
                result["forces"][:2, 2]
            )

            rear_fz = np.sum(
                result["forces"][2:, 2]
            )

            print(
                f"t={data.time:6.2f}s | "
                f"Height={base_position[2]:.4f}m | "
                f"Pitch={euler[1]:7.3f}deg | "
                f"Fz={total_fz:7.2f}N | "
                f"Front={front_fz:7.2f}N | "
                f"Rear={rear_fz:7.2f}N | "
                f"Contacts={result['contact'].sum()}"
            )

        # -------------------------------------------------
        # Update viewer
        # -------------------------------------------------

        if viewer is not None:

            if step % VIEWER_UPDATE_INTERVAL == 0:

                viewer.sync()

        # Record final state without an extra integration
        if step == steps:

            break

        # -------------------------------------------------
        # MuJoCo simulation step
        # -------------------------------------------------

        mujoco.mj_step(
            model,
            data
        )

        # -------------------------------------------------
        # Real-time synchronization
        # -------------------------------------------------

        if viewer is not None and REAL_TIME:

            target_wall_time = (
                wall_start + data.time
            )

            sleep_time = (
                target_wall_time
                - time.perf_counter()
            )

            if sleep_time > 0:

                time.sleep(
                    sleep_time
                )

    print("\n========== Simulation End ==========")

    print(
        "Termination reason:",
        termination_reason
    )

    print(
        "Simulation time:",
        data.time,
        "s"
    )


# =========================================================
# 17. Launch simulation
# =========================================================

if ENABLE_VIEWER:

    with mujoco.viewer.launch_passive(
        model,
        data
    ) as viewer:

        viewer.cam.distance = 1.5
        viewer.cam.azimuth = 135
        viewer.cam.elevation = -20

        viewer.cam.lookat[:] = [
            0.0,
            0.0,
            0.25
        ]

        run_simulation(viewer)

else:

    run_simulation()


# =========================================================
# 18. Convert history to NumPy arrays
# =========================================================

if not history["time"]:

    raise RuntimeError(
        "No simulation data recorded."
    )

for key in history:

    history[key] = np.asarray(
        history[key]
    )

t = history["time"]

forces = history["forces"]

fz = forces[:, :, 2]

total_fz = np.sum(
    fz,
    axis=1
)

front_fz = (
    fz[:, 0] + fz[:, 1]
)

rear_fz = (
    fz[:, 2] + fz[:, 3]
)

left_fz = (
    fz[:, 0] + fz[:, 2]
)

right_fz = (
    fz[:, 1] + fz[:, 3]
)

base_position = history[
    "base_position"
]

base_euler = history[
    "base_euler"
]

steady = t >= 2.0

if not steady.any():

    steady = np.ones(
        len(t),
        dtype=bool
    )

    print(
        "Warning: No samples after 2 seconds. "
        "Using all samples for statistics."
    )


# =========================================================
# 19. Save raw NPZ data
# =========================================================

np.savez_compressed(
    OUTPUT_DIR / "contact_history.npz",
    **history,
    leg_names=np.asarray(LEGS),
    joint_names=np.asarray(JOINT_NAMES),
    q_des=q_des,
    kp=KP,
    kd=KD,
    dt=DT,
    robot_mass=robot_mass,
    robot_weight=robot_weight
)

print("\nNPZ data saved.")


# =========================================================
# 20. Plot settings
# =========================================================

plt.rcParams.update({
    "font.size": 11,
    "figure.dpi": 130,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "lines.linewidth": 1.5,
})

COLORS = [
    "tab:blue",
    "tab:orange",
    "tab:green",
    "tab:red"
]


def save_figure(fig, filename):

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / f"{filename}.pdf",
        bbox_inches="tight"
    )

    fig.savefig(
        OUTPUT_DIR / f"{filename}.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Saved: {filename}")


# =========================================================
# Figure 01 - Contact States
# =========================================================

fig, ax = plt.subplots(
    figsize=(11, 5)
)

for i, leg in enumerate(LEGS):

    ax.step(
        t,
        history["contact"][:, i].astype(float)
        + 1.5 * i,
        where="post",
        color=COLORS[i],
        label=leg
    )

ax.set_yticks(
    np.arange(4) * 1.5 + 0.5,
    LEGS
)

ax.set_title(
    "Go2 Foot Contact States"
)

ax.set_xlabel("Time (s)")

ax.set_ylabel("Foot")

ax.legend(
    loc="upper right"
)

save_figure(
    fig,
    "01_Contact_States"
)


# =========================================================
# Figure 02 - Vertical Ground Reaction Forces
# =========================================================

fig, ax = plt.subplots(
    figsize=(11, 5)
)

for i, leg in enumerate(LEGS):

    ax.plot(
        t,
        fz[:, i],
        color=COLORS[i],
        label=leg
    )

ax.axhline(
    robot_weight / 4.0,
    color="black",
    linestyle="--",
    label="Equal load reference"
)

ax.set_title(
    "Vertical Ground Reaction Forces"
)

ax.set_xlabel("Time (s)")

ax.set_ylabel("Vertical Force (N)")

ax.legend()

save_figure(
    fig,
    "02_Vertical_GRF"
)


# =========================================================
# Figure 03 - Total Support Force
# =========================================================

fig, ax = plt.subplots(
    figsize=(11, 5)
)

ax.plot(
    t,
    total_fz,
    label="Total Vertical GRF"
)

ax.axhline(
    robot_weight,
    color="red",
    linestyle="--",
    label="Robot Weight"
)

ax.set_title(
    "Total Support Force vs Robot Weight"
)

ax.set_xlabel("Time (s)")

ax.set_ylabel("Force (N)")

ax.legend()

save_figure(
    fig,
    "03_Total_Support_Force"
)


# =========================================================
# Figure 04 - Load Distribution
# =========================================================

fig, axes = plt.subplots(
    2,
    1,
    figsize=(11, 8),
    sharex=True
)

axes[0].plot(
    t,
    front_fz,
    label="Front Legs"
)

axes[0].plot(
    t,
    rear_fz,
    label="Rear Legs"
)

axes[0].axhline(
    robot_weight / 2.0,
    color="black",
    linestyle="--",
    label="Equal Load"
)

axes[0].set_title(
    "Front vs Rear Load Distribution"
)

axes[0].set_ylabel("Force (N)")

axes[0].legend()

axes[1].plot(
    t,
    left_fz,
    label="Left Legs"
)

axes[1].plot(
    t,
    right_fz,
    label="Right Legs"
)

axes[1].axhline(
    robot_weight / 2.0,
    color="black",
    linestyle="--"
)

axes[1].set_title(
    "Left vs Right Load Distribution"
)

axes[1].set_xlabel("Time (s)")

axes[1].set_ylabel("Force (N)")

axes[1].legend()

save_figure(
    fig,
    "04_Front_Rear_Load"
)


# =========================================================
# Figure 05 - Horizontal Ground Reaction Forces
# =========================================================

fig, axes = plt.subplots(
    2,
    1,
    figsize=(11, 8),
    sharex=True
)

for i, leg in enumerate(LEGS):

    axes[0].plot(
        t,
        forces[:, i, 0],
        color=COLORS[i],
        label=leg
    )

    axes[1].plot(
        t,
        forces[:, i, 1],
        color=COLORS[i],
        label=leg
    )

axes[0].set_title(
    "Horizontal Ground Reaction Forces"
)

axes[0].set_ylabel("Fx (N)")

axes[1].set_ylabel("Fy (N)")

axes[1].set_xlabel("Time (s)")

for ax in axes:

    ax.legend()

save_figure(
    fig,
    "05_Horizontal_GRF"
)


# =========================================================
# Figure 06 - Friction Utilization
# =========================================================

fig, ax = plt.subplots(
    figsize=(11, 5)
)

for i, leg in enumerate(LEGS):

    values = np.where(
        history["contact"][:, i],
        history["friction_usage"][:, i],
        np.nan
    )

    ax.plot(
        t,
        values,
        color=COLORS[i],
        label=leg
    )

ax.axhline(
    1.0,
    color="red",
    linestyle="--",
    label="Circular Friction Limit"
)

ax.set_title(
    "Contact Friction Utilization"
)

ax.set_xlabel("Time (s)")

ax.set_ylabel("Friction Ratio")

ax.legend()

save_figure(
    fig,
    "06_Friction_Utilization"
)


# =========================================================
# Figure 07 - Foot Slip Speed
# =========================================================

fig, ax = plt.subplots(
    figsize=(11, 5)
)

for i, leg in enumerate(LEGS):

    values = np.where(
        history["contact"][:, i],
        history["slip_speed"][:, i],
        np.nan
    )

    ax.plot(
        t,
        values,
        color=COLORS[i],
        label=leg
    )

ax.axhline(
    SLIP_SPEED_THRESHOLD,
    color="red",
    linestyle="--",
    label="Slip Threshold"
)

ax.set_title(
    "Foot Contact Tangential Speed"
)

ax.set_xlabel("Time (s)")

ax.set_ylabel("Speed (m/s)")

ax.legend()

save_figure(
    fig,
    "07_Foot_Slip_Speed"
)


# =========================================================
# Figure 08 - CoM vs CoP
# =========================================================

fig, axes = plt.subplots(
    2,
    1,
    figsize=(11, 8),
    sharex=True
)

for i, axis_name in enumerate(
    ["X", "Y"]
):

    axes[i].plot(
        t,
        history["com"][:, i],
        label="CoM"
    )

    axes[i].plot(
        t,
        history["cop"][:, i],
        linestyle="--",
        label="CoP"
    )

    axes[i].set_ylabel(
        f"{axis_name} Position (m)"
    )

    axes[i].legend()

axes[0].set_title(
    "Center of Mass vs Center of Pressure"
)

axes[1].set_xlabel("Time (s)")

save_figure(
    fig,
    "08_CoM_vs_CoP"
)


# =========================================================
# Figure 09 - Stability Margin
# =========================================================

fig, ax = plt.subplots(
    figsize=(11, 5)
)

ax.plot(
    t,
    history["margin"] * 1000.0,
    label="Stability Margin"
)

ax.axhline(
    0.0,
    color="red",
    linestyle="--",
    label="Support Boundary"
)

ax.set_title(
    "Static Stability Margin"
)

ax.set_xlabel("Time (s)")

ax.set_ylabel("Margin (mm)")

ax.legend()

save_figure(
    fig,
    "09_Stability_Margin"
)


# =========================================================
# Figure 10 - Base Motion
# =========================================================

fig, axes = plt.subplots(
    3,
    1,
    figsize=(11, 10),
    sharex=True
)

axes[0].plot(
    t,
    base_position[:, 0],
    label="Base X"
)

axes[0].set_ylabel(
    "X Position (m)"
)

axes[0].legend()

axes[1].plot(
    t,
    base_position[:, 2],
    label="Base Height"
)

axes[1].axhline(
    initial_base_position[2],
    color="red",
    linestyle="--",
    label="Initial Height"
)

axes[1].set_ylabel(
    "Height (m)"
)

axes[1].legend()

axes[2].plot(
    t,
    base_euler[:, 1],
    label="Pitch"
)

axes[2].axhline(
    0.0,
    color="red",
    linestyle="--"
)

axes[2].set_ylabel(
    "Pitch (deg)"
)

axes[2].set_xlabel(
    "Time (s)"
)

axes[2].legend()

axes[0].set_title(
    "Floating Base Motion"
)

save_figure(
    fig,
    "10_Base_Motion"
)


# =========================================================
# Figure 11 - Contact Jacobian Residual
# =========================================================

fig, ax = plt.subplots(
    figsize=(11, 5)
)

ax.semilogy(
    t,
    np.maximum(
        history["contact_force_error"],
        1e-16
    ),
    label="Generalized Force Residual"
)

ax.set_title(
    "Contact Jacobian Generalized Force Residual"
)

ax.set_xlabel("Time (s)")

ax.set_ylabel(
    "Residual Norm (mixed units)"
)

ax.legend()

save_figure(
    fig,
    "11_Contact_Jacobian_Residual"
)


# =========================================================
# Figure 12 - Cumulative Slip Distance
# =========================================================

fig, ax = plt.subplots(
    figsize=(11, 5)
)

for i, leg in enumerate(LEGS):

    ax.plot(
        t,
        history[
            "cumulative_slip_distance"
        ][:, i] * 1000.0,
        color=COLORS[i],
        label=leg
    )

ax.set_title(
    "Cumulative Tangential Contact Motion"
)

ax.set_xlabel("Time (s)")

ax.set_ylabel("Cumulative Distance (mm)")

ax.legend()

save_figure(
    fig,
    "12_Cumulative_Slip_Distance"
)


# =========================================================
# 21. Numerical statistics
# =========================================================

valid_margin = history["margin"][
    steady
]

valid_margin = valid_margin[
    np.isfinite(valid_margin)
]

com_cop_error = np.linalg.norm(
    history["com"][:, :2]
    -
    history["cop"],
    axis=1
)

valid_com_cop = (
    steady
    &
    np.isfinite(com_cop_error)
)

mean_support_force = np.mean(
    total_fz[steady]
)

support_force_error = np.mean(
    np.abs(
        total_fz[steady]
        - robot_weight
    )
)

base_displacement = (
    base_position[-1]
    -
    base_position[0]
)

summary = {

    "robot_mass_kg":
        robot_mass,

    "robot_weight_N":
        robot_weight,

    "simulation_time_s":
        float(t[-1]),

    "simulation_completed":
        int(
            termination_reason == "Completed"
        ),

    "fallen":
        int(fallen),

    "termination_reason":
        termination_reason,

    "kp":
        KP,

    "kd":
        KD,

    "mean_total_fz_N":
        mean_support_force,

    "mean_support_force_error_N":
        support_force_error,

    "mean_support_force_error_percent":
        100.0
        * support_force_error
        / robot_weight,

    "mean_front_fz_N":
        np.mean(front_fz[steady]),

    "mean_rear_fz_N":
        np.mean(rear_fz[steady]),

    "mean_left_fz_N":
        np.mean(left_fz[steady]),

    "mean_right_fz_N":
        np.mean(right_fz[steady]),

    "front_load_percent":
        100.0
        * np.mean(front_fz[steady])
        / max(mean_support_force, 1e-12),

    "rear_load_percent":
        100.0
        * np.mean(rear_fz[steady])
        / max(mean_support_force, 1e-12),

    "four_foot_contact_rate_percent":
        100.0
        * np.mean(
            np.all(
                history["contact"][steady],
                axis=1
            )
        ),

    "base_x_final_m":
        base_position[-1, 0],

    "base_y_final_m":
        base_position[-1, 1],

    "base_z_final_m":
        base_position[-1, 2],

    "base_x_displacement_m":
        base_displacement[0],

    "base_y_displacement_m":
        base_displacement[1],

    "base_z_displacement_m":
        base_displacement[2],

    "roll_final_deg":
        base_euler[-1, 0],

    "pitch_final_deg":
        base_euler[-1, 1],

    "yaw_final_deg":
        base_euler[-1, 2],

    "joint_rmse_rad":
        np.sqrt(
            np.mean(
                history["joint_error"][steady]
                ** 2
            )
        ),

    "joint_rmse_deg":
        np.degrees(
            np.sqrt(
                np.mean(
                    history["joint_error"][steady]
                    ** 2
                )
            )
        ),

    "max_torque_Nm":
        np.max(
            np.abs(
                history["torque"]
            )
        ),

    "torque_saturation_rate_percent":
        100.0
        * np.mean(
            history["torque_saturated"]
        ),

    "mean_contact_force_residual":
        np.mean(
            history[
                "contact_force_error"
            ][steady]
        ),

    "max_contact_force_residual":
        np.max(
            history[
                "contact_force_error"
            ][steady]
        ),

    "min_stability_margin_m":
        np.min(valid_margin)
        if len(valid_margin)
        else np.nan,

    "mean_stability_margin_m":
        np.mean(valid_margin)
        if len(valid_margin)
        else np.nan,

    "valid_margin_rate_percent":
        100.0
        * len(valid_margin)
        / np.sum(steady),

    "mean_com_cop_error_m":
        np.mean(
            com_cop_error[valid_com_cop]
        )
        if valid_com_cop.any()
        else np.nan,

    "max_other_active_contacts":
        np.max(
            history["other_active_contacts"]
        ),
}


# =========================================================
# 22. Individual foot statistics
# =========================================================

for i, leg in enumerate(LEGS):

    active = (
        steady
        &
        history["contact"][:, i]
    )

    summary[f"{leg}_mean_fz_N"] = (
        np.mean(
            fz[steady, i]
        )
    )

    summary[f"{leg}_max_fz_N"] = (
        np.max(
            fz[:, i]
        )
    )

    summary[
        f"{leg}_contact_rate_percent"
    ] = (
        100.0
        * np.mean(
            history["contact"][steady, i]
        )
    )

    summary[
        f"{leg}_slip_rate_percent"
    ] = (
        100.0
        * np.mean(
            history["slip_state"][active, i]
        )
        if active.any()
        else np.nan
    )

    summary[
        f"{leg}_mean_slip_speed_mps"
    ] = (
        np.mean(
            history["slip_speed"][active, i]
        )
        if active.any()
        else np.nan
    )

    summary[
        f"{leg}_max_slip_speed_mps"
    ] = (
        np.max(
            history["slip_speed"][active, i]
        )
        if active.any()
        else np.nan
    )

    summary[
        f"{leg}_max_friction_usage"
    ] = (
        np.max(
            history["friction_usage"][active, i]
        )
        if active.any()
        else np.nan
    )

    summary[
        f"{leg}_mean_friction_usage"
    ] = (
        np.mean(
            history["friction_usage"][active, i]
        )
        if active.any()
        else np.nan
    )

    summary[
        f"{leg}_cumulative_slip_distance_mm"
    ] = (
        history[
            "cumulative_slip_distance"
        ][-1, i]
        * 1000.0
    )


# =========================================================
# 23. Save summary CSV
# =========================================================

summary_path = (
    OUTPUT_DIR
    / "contact_summary.csv"
)

with open(
    summary_path,
    "w",
    newline="",
    encoding="utf-8-sig"
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "Metric",
        "Value"
    ])

    for key, value in summary.items():

        writer.writerow([
            key,
            value
        ])


# =========================================================
# 24. Save time-series CSV
# =========================================================

timeseries_path = (
    OUTPUT_DIR
    / "contact_timeseries.csv"
)

header = [

    "time_s",

    "base_x_m",
    "base_y_m",
    "base_z_m",

    "roll_deg",
    "pitch_deg",
    "yaw_deg",

    "com_x_m",
    "com_y_m",
    "com_z_m",

    "cop_x_m",
    "cop_y_m",

    "total_fz_N",
    "front_fz_N",
    "rear_fz_N",

    "stability_margin_m",

    "contact_force_residual",

    "other_active_contacts",
]

for leg in LEGS:

    header.extend([

        f"{leg}_contact",

        f"{leg}_fx_N",
        f"{leg}_fy_N",
        f"{leg}_fz_N",

        f"{leg}_friction_usage",

        f"{leg}_slip_speed_mps",

        f"{leg}_cumulative_slip_mm",

        f"{leg}_contact_x_m",
        f"{leg}_contact_y_m",
        f"{leg}_contact_z_m",
    ])

with open(
    timeseries_path,
    "w",
    newline="",
    encoding="utf-8-sig"
) as f:

    writer = csv.writer(f)

    writer.writerow(header)

    for k in range(len(t)):

        row = [

            t[k],

            *base_position[k],

            *base_euler[k],

            *history["com"][k],

            *history["cop"][k],

            total_fz[k],

            front_fz[k],

            rear_fz[k],

            history["margin"][k],

            history["contact_force_error"][k],

            history["other_active_contacts"][k],
        ]

        for i in range(4):

            row.extend([

                int(
                    history["contact"][k, i]
                ),

                *forces[k, i],

                history[
                    "friction_usage"
                ][k, i],

                history[
                    "slip_speed"
                ][k, i],

                history[
                    "cumulative_slip_distance"
                ][k, i] * 1000.0,

                *history[
                    "foot_positions"
                ][k, i],
            ])

        writer.writerow(row)


# =========================================================
# 25. Print final report
# =========================================================

print("\n" + "=" * 65)

print(
    "V6.3.3 - FINAL CONTACT ANALYSIS REPORT"
)

print("=" * 65)

for key, value in summary.items():

    if isinstance(
        value,
        (
            int,
            float,
            np.integer,
            np.floating
        )
    ):

        print(
            f"{key:42s}: "
            f"{value:.6f}"
        )

    else:

        print(
            f"{key:42s}: "
            f"{value}"
        )

print("\n========== Output Files ==========")

for path in sorted(
    OUTPUT_DIR.iterdir()
):

    print(path.name)

print("\nResults saved to:")

print(
    OUTPUT_DIR.resolve()
)

print("\nV6.3.3 Finished.")
