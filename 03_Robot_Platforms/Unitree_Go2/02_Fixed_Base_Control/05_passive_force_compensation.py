
import csv
from pathlib import Path
from datetime import datetime

import numpy as np
import matplotlib.pyplot as plt
import mujoco


# ==================================================
# 1. Experiment configuration
# ==================================================

dt = 0.001
total_time = 30.0

# Options: "static", "single", "all"
control_mode = "single"

selected_joint = "FL_thigh_joint"

frequency = 0.5
omega = 2.0 * np.pi * frequency

KP = 30.0
KI = 5.0
KD = 2.0

integral_limit = 0.5

gravity_scale = 1.0
inertia_scale = 1.0
velocity_scale = 1.0
passive_scale = 1.0

base_height = 0.8

# Show figures after saving
show_figures = True

controller_types = [
    "PD",
    "PID",
    "PD_G",
    "PD_FF",
    "PD_FF_Passive"
]

steps = int(round(total_time / dt))

print("MuJoCo version:", mujoco.__version__)


# ==================================================
# 2. File paths
# ==================================================

current_dir = Path(__file__).resolve().parent

xml_path = (
    Path(__file__).resolve().parents[3] / "third_party" / "mujoco_menagerie"
    / "unitree_go2"
    / "scene.xml"
)

if not xml_path.exists():
    raise FileNotFoundError(
        f"Model not found: {xml_path}"
    )

timestamp = datetime.now().strftime(
    "%Y%m%d_%H%M%S"
)

save_dir = (
    current_dir
    / "results"
    / f"V6_2_4_{control_mode}_{frequency}Hz_{timestamp}"
)

save_dir.mkdir(
    parents=True,
    exist_ok=True
)


# ==================================================
# 3. Load Go2 model and fix base
# ==================================================

spec = mujoco.MjSpec.from_file(
    str(xml_path)
)

spec.worldbody.add_site(
    name="fixed_base_site",
    pos=[0, 0, base_height],
    quat=[1, 0, 0, 0]
)

base_body = spec.body("base")

base_body.add_site(
    name="robot_base_site",
    pos=[0, 0, 0],
    quat=[1, 0, 0, 0]
)

spec.add_equality(
    name="fixed_base",
    type=mujoco.mjtEq.mjEQ_WELD,
    objtype=mujoco.mjtObj.mjOBJ_SITE,
    name1="fixed_base_site",
    name2="robot_base_site"
)

model = spec.compile()

model.opt.timestep = dt
model.opt.gravity[:] = [0, 0, -9.81]

num_joints = model.nu

if num_joints != 12:
    raise ValueError("Expected 12 actuators.")

print("\n========== Model Information ==========")

print("nq =", model.nq)
print("nv =", model.nv)
print("nu =", model.nu)


# ==================================================
# 4. Joint and actuator mapping
# ==================================================

if not np.all(
    model.actuator_trntype
    == mujoco.mjtTrn.mjTRN_JOINT
):
    raise ValueError("Expected joint transmissions.")

joint_ids = model.actuator_trnid[:, 0].copy()

qpos_indices = model.jnt_qposadr[
    joint_ids
].copy()

qvel_indices = model.jnt_dofadr[
    joint_ids
].copy()

joint_names = [
    mujoco.mj_id2name(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        int(j)
    )
    for j in joint_ids
]

if len(np.unique(joint_ids)) != num_joints:
    raise ValueError("Duplicate joint mapping.")

if not np.all(
    model.jnt_type[joint_ids]
    == mujoco.mjtJoint.mjJNT_HINGE
):
    raise ValueError("Expected hinge joints.")

if not np.allclose(
    model.actuator_gear[:, 0], 1.0
):
    raise ValueError("Expected unit actuator gear.")

if not np.all(
    model.actuator_dyntype
    == mujoco.mjtDyn.mjDYN_NONE
):
    raise ValueError("Unexpected actuator dynamics.")

if not np.all(
    model.actuator_gaintype
    == mujoco.mjtGain.mjGAIN_FIXED
):
    raise ValueError("Expected fixed actuator gain.")

if not np.allclose(
    model.actuator_gainprm[:, 0], 1.0
):
    raise ValueError("Expected unit actuator gain.")

if not np.all(
    model.actuator_biastype
    == mujoco.mjtBias.mjBIAS_NONE
):
    raise ValueError("Expected zero actuator bias.")

if not np.all(model.actuator_ctrllimited):
    raise ValueError("Expected actuator control limits.")

torque_min = model.actuator_ctrlrange[:, 0].copy()
torque_max = model.actuator_ctrlrange[:, 1].copy()

for j, name in enumerate(joint_names):

    print(
        f"{j:2d} {name:20s}"
        f" qpos={qpos_indices[j]}"
        f" qvel={qvel_indices[j]}"
    )


# ==================================================
# 5. NEW: Inspect passive parameters
# ==================================================

print("\n========== Joint Passive Parameters ==========")

for j, name in enumerate(joint_names):

    dof_id = qvel_indices[j]
    joint_id = joint_ids[j]

    print(
        f"{name:22s}"
        f" damping={model.dof_damping[dof_id]}"
        f" armature={model.dof_armature[dof_id]}"
        f" frictionloss={model.dof_frictionloss[dof_id]}"
        f" stiffness={model.jnt_stiffness[joint_id]}"
    )

# Save joint parameters
with open(
    save_dir / "joint_parameters.csv",
    "w",
    newline="",
    encoding="utf-8-sig"
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "Joint",
        "Damping",
        "Armature",
        "Frictionloss",
        "Stiffness",
        "Torque_Min",
        "Torque_Max"
    ])

    for j, name in enumerate(joint_names):

        dof_id = qvel_indices[j]
        joint_id = joint_ids[j]

        writer.writerow([
            name,
            model.dof_damping[dof_id],
            model.dof_armature[dof_id],
            model.dof_frictionloss[dof_id],
            model.jnt_stiffness[joint_id],
            torque_min[j],
            torque_max[j]
        ])


# ==================================================
# 6. Reset robot
# ==================================================

def reset_robot(data):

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

        for j, name in enumerate(joint_names):

            if "hip" in name:
                data.qpos[qpos_indices[j]] = 0.0

            elif "thigh" in name:
                data.qpos[qpos_indices[j]] = 0.9

            elif "calf" in name:
                data.qpos[qpos_indices[j]] = -1.8

    data.qpos[:3] = [0, 0, base_height]
    data.qpos[3:7] = [1, 0, 0, 0]

    data.qvel[:] = 0.0
    data.ctrl[:] = 0.0

    data.qfrc_applied[:] = 0.0
    data.xfrc_applied[:] = 0.0

    mujoco.mj_forward(model, data)


initial_data = mujoco.MjData(model)

reset_robot(initial_data)

default_q = initial_data.qpos[
    qpos_indices
].copy()


# ==================================================
# 7. Desired trajectory
# ==================================================

amplitude = np.zeros(num_joints)

if control_mode == "static":

    amplitude[:] = 0.0

elif control_mode == "single":

    selected_index = joint_names.index(
        selected_joint
    )

    amplitude[selected_index] = 0.2

elif control_mode == "all":

    for j, name in enumerate(joint_names):

        if "hip" in name:
            amplitude[j] = 0.1

        elif "thigh" in name:
            amplitude[j] = 0.2

        elif "calf" in name:
            amplitude[j] = 0.3

else:

    raise ValueError("Unknown control mode.")


# Check trajectory limits
joint_lower = model.jnt_range[joint_ids, 0]
joint_upper = model.jnt_range[joint_ids, 1]

limited = model.jnt_limited[joint_ids].astype(bool)

if np.any(
    limited & (
        (default_q - amplitude < joint_lower)
        | (default_q + amplitude > joint_upper)
    )
):

    raise ValueError(
        "Trajectory exceeds joint limits."
    )


def desired_trajectory(t):

    q_desired = (
        default_q
        + amplitude * np.sin(omega * t)
    )

    dq_desired = (
        amplitude
        * omega
        * np.cos(omega * t)
    )

    ddq_desired = (
        -amplitude
        * omega ** 2
        * np.sin(omega * t)
    )

    return (
        q_desired,
        dq_desired,
        ddq_desired
    )


# ==================================================
# 8. Controller parameters
# ==================================================

kp = np.full(num_joints, KP)
ki = np.full(num_joints, KI)
kd = np.full(num_joints, KD)

gravity_data = mujoco.MjData(model)

mass_matrix = np.zeros(
    (model.nv, model.nv),
    dtype=np.float64
)

desired_qacc = np.zeros(
    model.nv,
    dtype=np.float64
)


# ==================================================
# 9. MuJoCo mass matrix compatibility
# ==================================================

try:

    # New API: MuJoCo 4.2.0
    mujoco.mj_fullM(
        model,
        initial_data,
        mass_matrix
    )

    mass_matrix_api = "new"

except TypeError:

    # Old API
    if not hasattr(initial_data, "qM"):

        raise RuntimeError(
            "Unsupported mj_fullM API.\n"
            + str(mujoco.mj_fullM.__doc__)
        )

    mujoco.mj_fullM(
        model,
        mass_matrix,
        initial_data.qM
    )

    mass_matrix_api = "old"


if not np.all(np.isfinite(mass_matrix)):
    raise RuntimeError("Invalid mass matrix.")

if not np.allclose(
    mass_matrix,
    mass_matrix.T,
    atol=1e-8
):
    raise RuntimeError("Mass matrix is not symmetric.")

if np.min(np.linalg.eigvalsh(mass_matrix)) <= 0:
    raise RuntimeError("Mass matrix is not positive definite.")

print("\n========== Dynamics API Check ==========")

print("Mass matrix API:", mass_matrix_api)
print("Mass matrix shape:", mass_matrix.shape)
print("Mass matrix check: PASSED")


def update_mass_matrix(data):

    if mass_matrix_api == "new":

        mujoco.mj_fullM(
            model,
            data,
            mass_matrix
        )

    else:

        mujoco.mj_fullM(
            model,
            mass_matrix,
            data.qM
        )

    return mass_matrix


# ==================================================
# 10. Gravity compensation
# ==================================================

def calculate_gravity_torque(data):

    gravity_data.qpos[:] = data.qpos
    gravity_data.qvel[:] = 0.0

    gravity_data.ctrl[:] = 0.0
    gravity_data.qfrc_applied[:] = 0.0
    gravity_data.xfrc_applied[:] = 0.0

    mujoco.mj_forward(
        model,
        gravity_data
    )

    gravity_torque = gravity_data.qfrc_bias[
        qvel_indices
    ].copy()

    return gravity_torque


# ==================================================
# 11. Dynamics terms
# ==================================================

def calculate_dynamics_terms(
    data,
    ddq_desired
):

    # The caller has refreshed dynamics
    # using mj_forward before this function.

    M = update_mass_matrix(data)

    desired_qacc[:] = 0.0

    desired_qacc[qvel_indices] = ddq_desired

    # ----------------------------------------------
    # 11.1 Inertia compensation
    # ----------------------------------------------

    inertia_full = M @ desired_qacc

    inertia_torque = inertia_full[
        qvel_indices
    ].copy()

    # ----------------------------------------------
    # 11.2 Gravity and velocity-dependent terms
    # ----------------------------------------------

    bias_torque = data.qfrc_bias[
        qvel_indices
    ].copy()

    gravity_torque = calculate_gravity_torque(
        data
    )

    velocity_torque = (
        bias_torque - gravity_torque
    )

    # ----------------------------------------------
    # 11.3 NEW: Actual passive force
    # ----------------------------------------------

    passive_force = data.qfrc_passive[
        qvel_indices
    ].copy()

    # ----------------------------------------------
    # 11.4 NEW: Passive compensation
    # ----------------------------------------------

    passive_compensation = -passive_force

    return (
        inertia_torque,
        velocity_torque,
        gravity_torque,
        passive_compensation
    )


# ==================================================
# 12. NEW: Dynamics equation residual
# ==================================================

def calculate_dynamics_residual(data):

    M = update_mass_matrix(data)

    # M(q) * qacc + bias
    left = (
        M @ data.qacc
        + data.qfrc_bias
    )

    # This experiment has no external Cartesian
    # forces: xfrc_applied is zero.
    right = (
        data.qfrc_actuator
        + data.qfrc_passive
        + data.qfrc_constraint
        + data.qfrc_applied
    )

    residual = left - right

    return residual[qvel_indices].copy()


# ==================================================
# 13. Run one experiment
# ==================================================

def run_experiment(controller_type):

    data = mujoco.MjData(model)

    reset_robot(data)

    integral_error = np.zeros(num_joints)

    history = {
        "time": [],
        "q": [],
        "dq": [],
        "qacc": [],
        "q_desired": [],
        "dq_desired": [],
        "ddq_desired": [],
        "error": [],
        "velocity_error": [],
        "torque": [],
        "p_torque": [],
        "i_torque": [],
        "d_torque": [],
        "g_torque": [],
        "m_torque": [],
        "c_torque": [],
        "passive_torque": [],
        "actual_passive_force": [],
        "estimated_damping_force": [],
        "constraint_force": [],
        "dynamics_residual": [],
        "saturated": [],
        "base_position": [],
        "base_quaternion": []
    }

    print(
        f"\n========== Running "
        f"{controller_type} =========="
    )

    for step in range(steps):

        t = data.time

        # Refresh current-state dynamics
        mujoco.mj_forward(model, data)

        # ------------------------------------------
        # 13.1 Actual joint states
        # ------------------------------------------

        q = data.qpos[qpos_indices].copy()

        dq = data.qvel[qvel_indices].copy()

        # ------------------------------------------
        # 13.2 Desired joint states
        # ------------------------------------------

        (
            q_desired,
            dq_desired,
            ddq_desired
        ) = desired_trajectory(t)

        # ------------------------------------------
        # 13.3 Tracking errors
        # ------------------------------------------

        position_error = q_desired - q

        velocity_error = dq_desired - dq

        # ------------------------------------------
        # 13.4 Feedback torque
        # ------------------------------------------

        p_torque = kp * position_error

        d_torque = kd * velocity_error

        i_torque = np.zeros(num_joints)

        g_torque = np.zeros(num_joints)

        m_torque = np.zeros(num_joints)

        c_torque = np.zeros(num_joints)

        passive_torque = np.zeros(num_joints)

        # ------------------------------------------
        # Controller 1: PD
        # ------------------------------------------

        if controller_type == "PD":

            pass

        # ------------------------------------------
        # Controller 2: PID
        # ------------------------------------------

        elif controller_type == "PID":

            integral_error += (
                position_error * dt
            )

            integral_error = np.clip(
                integral_error,
                -integral_limit,
                integral_limit
            )

            i_torque = ki * integral_error

        # ------------------------------------------
        # Controller 3: PD + Gravity
        # ------------------------------------------

        elif controller_type == "PD_G":

            g_torque = (
                gravity_scale
                * calculate_gravity_torque(data)
            )

        # ------------------------------------------
        # Controller 4 and 5
        # ------------------------------------------

        elif controller_type in [
            "PD_FF",
            "PD_FF_Passive"
        ]:

            (
                m_torque,
                c_torque,
                g_torque,
                passive_compensation
            ) = calculate_dynamics_terms(
                data,
                ddq_desired
            )

            m_torque *= inertia_scale

            c_torque *= velocity_scale

            g_torque *= gravity_scale

            # NEW: Only controller 5 compensates
            # the passive generalized force.
            if controller_type == "PD_FF_Passive":

                passive_torque = (
                    passive_scale
                    * passive_compensation
                )

        else:

            raise ValueError(
                "Unknown controller."
            )

        # ------------------------------------------
        # 13.5 Total control torque
        # ------------------------------------------

        raw_torque = (
            p_torque
            + i_torque
            + d_torque
            + g_torque
            + m_torque
            + c_torque
            + passive_torque
        )

        if not np.all(np.isfinite(raw_torque)):

            raise RuntimeError(
                f"Invalid torque at t={t:.3f}s"
            )

        saturated = (
            (raw_torque > torque_max)
            | (raw_torque < torque_min)
        )

        torque = np.clip(
            raw_torque,
            torque_min,
            torque_max
        )

        data.ctrl[:] = torque

        # Refresh acceleration and force terms
        # after applying the current control.
        mujoco.mj_forward(model, data)

        # ------------------------------------------
        # 13.6 NEW: Diagnostic forces
        # ------------------------------------------

        actual_passive_force = data.qfrc_passive[
            qvel_indices
        ].copy()

        # Estimated linear damping force:
        # tau_damping = -B * dq
        estimated_damping_force = (
            -model.dof_damping[qvel_indices]
            * dq
        )

        constraint_force = data.qfrc_constraint[
            qvel_indices
        ].copy()

        dynamics_residual = (
            calculate_dynamics_residual(data)
        )

        # ------------------------------------------
        # 13.7 Record data
        # ------------------------------------------

        history["time"].append(t)

        history["q"].append(q)

        history["dq"].append(dq)

        history["qacc"].append(
            data.qacc[qvel_indices].copy()
        )

        history["q_desired"].append(
            q_desired.copy()
        )

        history["dq_desired"].append(
            dq_desired.copy()
        )

        history["ddq_desired"].append(
            ddq_desired.copy()
        )

        history["error"].append(
            position_error.copy()
        )

        history["velocity_error"].append(
            velocity_error.copy()
        )

        history["torque"].append(
            torque.copy()
        )

        history["p_torque"].append(
            p_torque.copy()
        )

        history["i_torque"].append(
            i_torque.copy()
        )

        history["d_torque"].append(
            d_torque.copy()
        )

        history["g_torque"].append(
            g_torque.copy()
        )

        history["m_torque"].append(
            m_torque.copy()
        )

        history["c_torque"].append(
            c_torque.copy()
        )

        history["passive_torque"].append(
            passive_torque.copy()
        )

        history["actual_passive_force"].append(
            actual_passive_force
        )

        history["estimated_damping_force"].append(
            estimated_damping_force
        )

        history["constraint_force"].append(
            constraint_force
        )

        history["dynamics_residual"].append(
            dynamics_residual
        )

        history["saturated"].append(
            saturated.copy()
        )

        history["base_position"].append(
            data.qpos[:3].copy()
        )

        history["base_quaternion"].append(
            data.qpos[3:7].copy()
        )

        # ------------------------------------------
        # 13.8 Physics simulation
        # ------------------------------------------

        mujoco.mj_step(model, data)

        if not (
            np.all(np.isfinite(data.qpos))
            and np.all(np.isfinite(data.qvel))
        ):

            raise RuntimeError(
                f"Invalid simulation state "
                f"at t={t:.3f}s"
            )

        expected_time = (step + 1) * dt

        if not np.isclose(
            data.time,
            expected_time,
            rtol=0,
            atol=1e-7
        ):

            raise RuntimeError(
                "Unexpected simulation time reset."
            )

        if (
            (step + 1) % 5000 == 0
            or step + 1 == steps
        ):

            print(
                f"Progress: "
                f"{100 * (step + 1) / steps:.1f}%"
            )

    for key in history:

        history[key] = np.asarray(
            history[key]
        )

    return history


# ==================================================
# 14. Run all five controllers
# ==================================================

results = {}

for controller_type in controller_types:

    result = run_experiment(
        controller_type
    )

    results[controller_type] = result

    np.savez_compressed(
        save_dir / f"{controller_type}_raw_data.npz",
        **result
    )

    print(
        f"{controller_type} data saved."
    )


# ==================================================
# 15. Calculate statistics
# ==================================================

statistics = {}

for name, result in results.items():

    error = result["error"]

    velocity_error = result["velocity_error"]

    torque = result["torque"]

    mask = (
        result["time"] >= total_time - 10.0
    )

    base_error = np.linalg.norm(
        result["base_position"]
        - np.array([0, 0, base_height]),
        axis=1
    )

    quaternion_w = np.clip(
        np.abs(result["base_quaternion"][:, 0]),
        0.0,
        1.0
    )

    base_angle_error = (
        2.0 * np.arccos(quaternion_w)
    )

    feedback_torque = (
        result["p_torque"]
        + result["i_torque"]
        + result["d_torque"]
    )

    feedforward_torque = (
        result["m_torque"]
        + result["c_torque"]
        + result["g_torque"]
        + result["passive_torque"]
    )

    statistics[name] = {

        "rmse": np.sqrt(
            np.mean(error ** 2, axis=0)
        ),

        "mae": np.mean(
            np.abs(error),
            axis=0
        ),

        "late_rmse": np.sqrt(
            np.mean(
                error[mask] ** 2,
                axis=0
            )
        ),

        "late_mae": np.mean(
            np.abs(error[mask]),
            axis=0
        ),

        "late_bias": np.mean(
            error[mask],
            axis=0
        ),

        "late_error_std": np.std(
            error[mask],
            axis=0
        ),

        "velocity_rmse": np.sqrt(
            np.mean(
                velocity_error ** 2,
                axis=0
            )
        ),

        "max_error": np.max(
            np.abs(error),
            axis=0
        ),

        "peak_torque": np.max(
            np.abs(torque),
            axis=0
        ),

        "saturation": 100 * np.mean(
            result["saturated"],
            axis=0
        ),

        "feedback_rms": np.sqrt(
            np.mean(
                feedback_torque[mask] ** 2,
                axis=0
            )
        ),

        "feedforward_rms": np.sqrt(
            np.mean(
                feedforward_torque[mask] ** 2,
                axis=0
            )
        ),

        "passive_force_rms": np.sqrt(
            np.mean(
                result["actual_passive_force"][mask] ** 2,
                axis=0
            )
        ),

        "constraint_force_rms": np.sqrt(
            np.mean(
                result["constraint_force"][mask] ** 2,
                axis=0
            )
        ),

        "dynamics_residual_rms": np.sqrt(
            np.mean(
                result["dynamics_residual"] ** 2,
                axis=0
            )
        ),

        "overall_rmse": np.sqrt(
            np.mean(error ** 2)
        ),

        "base_error": np.max(
            base_error
        ),

        "base_angle_error": np.max(
            base_angle_error
        )
    }


# ==================================================
# 16. Print overall comparison
# ==================================================

print("\n========== Overall Comparison ==========")

for name, stat in statistics.items():

    print(
        f"{name:16s}"
        f" RMSE={stat['overall_rmse']:.8f} rad"
        f" BaseError={stat['base_error']:.6f} m"
        f" BaseAngle={stat['base_angle_error']:.6f} rad"
    )


print("\n========== Joint RMSE ==========")

print(
    f"{'Joint':22s}"
    + "".join(
        f"{name:>17s}"
        for name in controller_types
    )
)

for j, joint_name in enumerate(joint_names):

    row = f"{joint_name:22s}"

    for name in controller_types:

        row += (
            f"{statistics[name]['rmse'][j]:17.8f}"
        )

    print(row)


# ==================================================
# 17. NEW: FL_thigh error diagnosis
# ==================================================

j = joint_names.index(selected_joint)

print(
    f"\n========== {selected_joint} Analysis =========="
)

for name in controller_types:

    stat = statistics[name]

    print(
        f"{name:16s}"
        f" RMSE={stat['rmse'][j]:.8f}"
        f" LateRMSE={stat['late_rmse'][j]:.8f}"
        f" Bias={stat['late_bias'][j]:.8f}"
        f" Std={stat['late_error_std'][j]:.8f}"
        f" VelocityRMSE={stat['velocity_rmse'][j]:.8f}"
    )


def print_improvement(
    baseline,
    new_controller,
    joint_index
):

    old_rmse = statistics[baseline][
        "rmse"
    ][joint_index]

    new_rmse = statistics[new_controller][
        "rmse"
    ][joint_index]

    if old_rmse > 1e-12:

        improvement = (
            (old_rmse - new_rmse)
            / old_rmse
            * 100.0
        )

        print(
            f"{new_controller} vs {baseline}: "
            f"{improvement:.4f}%"
        )


print("\n========== RMSE Improvement ==========")

for baseline in [
    "PD",
    "PID",
    "PD_G",
    "PD_FF"
]:

    print_improvement(
        baseline,
        "PD_FF_Passive",
        j
    )


# ==================================================
# 18. NEW: Force component diagnosis
# ==================================================

print("\n========== Force Component RMS ==========")

for name in [
    "PD_FF",
    "PD_FF_Passive"
]:

    result = results[name]

    mask = (
        result["time"] >= total_time - 10.0
    )

    print(f"\nController: {name}")

    for key in [
        "p_torque",
        "d_torque",
        "g_torque",
        "m_torque",
        "c_torque",
        "passive_torque",
        "actual_passive_force",
        "estimated_damping_force",
        "constraint_force",
        "dynamics_residual"
    ]:

        values = result[key][mask, j]

        rms = np.sqrt(
            np.mean(values ** 2)
        )

        print(
            f"{key:28s}: {rms:.8f} Nm"
        )


# ==================================================
# 19. Save CSV statistics
# ==================================================

metric_keys = [
    "rmse",
    "mae",
    "late_rmse",
    "late_mae",
    "late_bias",
    "late_error_std",
    "velocity_rmse",
    "max_error",
    "peak_torque",
    "saturation",
    "feedback_rms",
    "feedforward_rms",
    "passive_force_rms",
    "constraint_force_rms",
    "dynamics_residual_rms"
]

with open(
    save_dir / "joint_statistics.csv",
    "w",
    newline="",
    encoding="utf-8-sig"
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "Controller",
        "Joint",
        *metric_keys
    ])

    for name, stat in statistics.items():

        for j, joint_name in enumerate(joint_names):

            writer.writerow([
                name,
                joint_name,
                *[
                    stat[key][j]
                    for key in metric_keys
                ]
            ])


with open(
    save_dir / "overall_statistics.csv",
    "w",
    newline="",
    encoding="utf-8-sig"
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "Controller",
        "Overall_RMSE_rad",
        "Max_Base_Position_Error_m",
        "Max_Base_Orientation_Error_rad"
    ])

    for name, stat in statistics.items():

        writer.writerow([
            name,
            stat["overall_rmse"],
            stat["base_error"],
            stat["base_angle_error"]
        ])


# ==================================================
# 20. Plot configuration
# ==================================================

colors = {
    "PD": "tab:blue",
    "PID": "tab:orange",
    "PD_G": "tab:green",
    "PD_FF": "tab:red",
    "PD_FF_Passive": "tab:purple"
}

labels = {
    "PD": "PD",
    "PID": "PID",
    "PD_G": "PD + Gravity",
    "PD_FF": "PD + Dynamics FF",
    "PD_FF_Passive": "PD + FF + Passive"
}

figures = {}

reference = results["PD"]

# Downsample only for plotting.
# All statistics use full-resolution data.
plot_stride = 10


def format_axis(
    ax,
    title,
    ylabel,
    legend=True
):

    ax.set_title(title)

    ax.set_xlabel("Time (s)")

    ax.set_ylabel(ylabel)

    ax.grid(True, alpha=0.3)

    if legend:

        # Fixed legend location:
        # avoid slow loc="best" warnings.
        ax.legend(
            loc="upper right",
            fontsize=7
        )


def finish_figure(fig, title, filename):

    fig.suptitle(title)

    fig.tight_layout(
        rect=[0, 0, 1, 0.97]
    )

    figures[filename] = fig


# ==================================================
# 21. Figure 1: Position tracking
# ==================================================

fig1, axes1 = plt.subplots(
    4, 3,
    figsize=(17, 12),
    sharex=True
)

for j, ax in enumerate(axes1.flat):

    ax.plot(
        reference["time"][::plot_stride],
        reference["q_desired"][::plot_stride, j],
        "k--",
        label="Desired"
    )

    for name, result in results.items():

        ax.plot(
            result["time"][::plot_stride],
            result["q"][::plot_stride, j],
            color=colors[name],
            label=labels[name]
        )

    format_axis(
        ax,
        joint_names[j],
        "Position (rad)"
    )

finish_figure(
    fig1,
    "Position Tracking Comparison",
    "01_Tracking"
)


# ==================================================
# 22. Figure 2: Position error
# ==================================================

fig2, axes2 = plt.subplots(
    4, 3,
    figsize=(17, 12),
    sharex=True
)

for j, ax in enumerate(axes2.flat):

    for name, result in results.items():

        ax.plot(
            result["time"][::plot_stride],
            result["error"][::plot_stride, j],
            color=colors[name],
            label=labels[name]
        )

    ax.axhline(
        0,
        color="black",
        linestyle="--"
    )

    format_axis(
        ax,
        joint_names[j],
        "Error (rad)"
    )

finish_figure(
    fig2,
    "Position Error Comparison",
    "02_Position_Error"
)


# ==================================================
# 23. Figure 3: Total control torque
# ==================================================

fig3, axes3 = plt.subplots(
    4, 3,
    figsize=(17, 12),
    sharex=True
)

for j, ax in enumerate(axes3.flat):

    for name, result in results.items():

        ax.plot(
            result["time"][::plot_stride],
            result["torque"][::plot_stride, j],
            color=colors[name],
            label=labels[name]
        )

    format_axis(
        ax,
        joint_names[j],
        "Torque (Nm)"
    )

finish_figure(
    fig3,
    "Control Torque Comparison",
    "03_Torque_Comparison"
)


# ==================================================
# 24. Figure 4: Full torque decomposition
# ==================================================

result = results["PD_FF_Passive"]

fig4, axes4 = plt.subplots(
    4, 3,
    figsize=(17, 12),
    sharex=True
)

torque_components = [
    ("p_torque", "P Torque"),
    ("d_torque", "D Torque"),
    ("g_torque", "Gravity"),
    ("m_torque", "Inertia"),
    ("c_torque", "Velocity"),
    ("passive_torque", "Passive Compensation")
]

for j, ax in enumerate(axes4.flat):

    for key, label in torque_components:

        ax.plot(
            result["time"][::plot_stride],
            result[key][::plot_stride, j],
            label=label
        )

    ax.plot(
        result["time"][::plot_stride],
        result["torque"][::plot_stride, j],
        "k--",
        label="Total Torque"
    )

    format_axis(
        ax,
        joint_names[j],
        "Torque (Nm)"
    )

finish_figure(
    fig4,
    "Full Dynamics and Passive Compensation",
    "04_Full_Dynamics_Decomposition"
)


# ==================================================
# 25. Figure 5: Passive force diagnosis
# ==================================================

fig5, axes5 = plt.subplots(
    4, 3,
    figsize=(17, 12),
    sharex=True
)

result = results["PD_FF_Passive"]

for j, ax in enumerate(axes5.flat):

    ax.plot(
        result["time"][::plot_stride],
        result["actual_passive_force"][::plot_stride, j],
        label="Actual Passive Force"
    )

    ax.plot(
        result["time"][::plot_stride],
        result["estimated_damping_force"][::plot_stride, j],
        "--",
        label="Estimated Linear Damping"
    )

    ax.plot(
        result["time"][::plot_stride],
        result["passive_torque"][::plot_stride, j],
        label="Passive Compensation"
    )

    format_axis(
        ax,
        joint_names[j],
        "Torque (Nm)"
    )

finish_figure(
    fig5,
    "Passive Force and Damping Diagnosis",
    "05_Passive_Force_Diagnosis"
)


# ==================================================
# 26. Figure 6: Statistical comparison
# ==================================================

fig6, axes6 = plt.subplots(
    6, 1,
    figsize=(17, 21)
)

x = np.arange(num_joints)

width = 0.8 / len(controller_types)

metrics = [
    (
        "rmse",
        "Full Duration RMSE",
        "RMSE (rad)"
    ),
    (
        "late_rmse",
        "Last 10s RMSE",
        "RMSE (rad)"
    ),
    (
        "late_error_std",
        "Last 10s Error Standard Deviation",
        "STD (rad)"
    ),
    (
        "velocity_rmse",
        "Velocity RMSE",
        "RMSE (rad/s)"
    ),
    (
        "peak_torque",
        "Peak Torque",
        "Torque (Nm)"
    ),
    (
        "saturation",
        "Saturation Rate",
        "Rate (%)"
    )
]

for ax, (key, title, ylabel) in zip(
    axes6,
    metrics
):

    for i, name in enumerate(controller_types):

        offset = (
            i - (len(controller_types) - 1) / 2
        ) * width

        ax.bar(
            x + offset,
            statistics[name][key],
            width,
            color=colors[name],
            label=labels[name]
        )

    ax.set_title(title)

    ax.set_ylabel(ylabel)

    ax.set_xticks(x)

    ax.set_xticklabels(
        joint_names,
        rotation=45,
        ha="right"
    )

    ax.grid(
        True,
        axis="y",
        alpha=0.3
    )

    ax.legend(
        loc="upper right",
        fontsize=8
    )

axes6[-1].set_ylim(0, 100)

finish_figure(
    fig6,
    "Controller Statistical Comparison",
    "06_Statistics"
)


# ==================================================
# 27. Figure 7: Key joints
# ==================================================

key_joints = [
    "FL_hip_joint",
    "FL_thigh_joint",
    "FL_calf_joint"
]

fig7, axes7 = plt.subplots(
    3, 2,
    figsize=(15, 11)
)

for row, joint_name in enumerate(key_joints):

    j = joint_names.index(joint_name)

    for name, result in results.items():

        axes7[row, 0].plot(
            result["time"][::plot_stride],
            result["error"][::plot_stride, j],
            color=colors[name],
            label=labels[name]
        )

        mask = (
            result["time"] >= total_time - 4.0
        )

        axes7[row, 1].plot(
            result["time"][mask],
            result["error"][mask, j],
            color=colors[name],
            label=labels[name]
        )

    for col in range(2):

        ax = axes7[row, col]

        ax.axhline(
            0,
            color="black",
            linestyle="--"
        )

        suffix = (
            "Full Duration"
            if col == 0
            else "Last 4 Seconds"
        )

        format_axis(
            ax,
            f"{joint_name}: {suffix}",
            "Error (rad)"
        )

finish_figure(
    fig7,
    "Key Joint Error Analysis",
    "07_Key_Joints"
)


# ==================================================
# 28. Figure 8: FL_thigh detailed analysis
# ==================================================

j = joint_names.index(selected_joint)

fig8, axes8 = plt.subplots(
    4, 2,
    figsize=(16, 15)
)

mask = (
    reference["time"] >= total_time - 4.0
)

axes8[0, 0].plot(
    reference["time"][mask],
    reference["q_desired"][mask, j],
    "k--",
    label="Desired"
)

axes8[0, 1].plot(
    reference["time"][mask],
    reference["dq_desired"][mask, j],
    "k--",
    label="Desired"
)

for name, result in results.items():

    mask = (
        result["time"] >= total_time - 4.0
    )

    t = result["time"][mask]

    axes8[0, 0].plot(
        t,
        result["q"][mask, j],
        color=colors[name],
        label=labels[name]
    )

    axes8[0, 1].plot(
        t,
        result["dq"][mask, j],
        color=colors[name],
        label=labels[name]
    )

    axes8[1, 0].plot(
        t,
        result["error"][mask, j],
        color=colors[name],
        label=labels[name]
    )

    axes8[1, 1].plot(
        t,
        result["velocity_error"][mask, j],
        color=colors[name],
        label=labels[name]
    )

    axes8[2, 0].plot(
        t,
        result["torque"][mask, j],
        color=colors[name],
        label=labels[name]
    )

    feedback = (
        result["p_torque"][:, j]
        + result["i_torque"][:, j]
        + result["d_torque"][:, j]
    )

    axes8[2, 1].plot(
        t,
        feedback[mask],
        color=colors[name],
        label=labels[name]
    )


# Detailed force components
result = results["PD_FF_Passive"]

mask = (
    result["time"] >= total_time - 4.0
)

for key, label in [
    ("g_torque", "Gravity"),
    ("m_torque", "Inertia"),
    ("c_torque", "Velocity"),
    ("passive_torque", "Passive Compensation")
]:

    axes8[3, 0].plot(
        result["time"][mask],
        result[key][mask, j],
        label=label
    )

axes8[3, 1].plot(
    result["time"][mask],
    result["actual_passive_force"][mask, j],
    label="Actual Passive Force"
)

axes8[3, 1].plot(
    result["time"][mask],
    result["estimated_damping_force"][mask, j],
    "--",
    label="Estimated Damping"
)

axes8[3, 1].plot(
    result["time"][mask],
    result["passive_torque"][mask, j],
    label="Passive Compensation"
)

plot_info = [
    ("Position Tracking", "Position (rad)"),
    ("Velocity Tracking", "Velocity (rad/s)"),
    ("Position Error", "Error (rad)"),
    ("Velocity Error", "Error (rad/s)"),
    ("Total Control Torque", "Torque (Nm)"),
    ("Feedback Torque", "Torque (Nm)"),
    ("Feedforward Components", "Torque (Nm)"),
    ("Passive Force Diagnosis", "Torque (Nm)")
]

for ax, (title, ylabel) in zip(
    axes8.flat,
    plot_info
):

    format_axis(
        ax,
        title,
        ylabel
    )

finish_figure(
    fig8,
    f"{selected_joint} Detailed Analysis",
    "08_FL_Thigh_Detailed"
)


# ==================================================
# 29. Figure 9: Feedback vs feedforward
# ==================================================

fig9, axes9 = plt.subplots(
    3, 2,
    figsize=(15, 11)
)

for row, joint_name in enumerate(key_joints):

    j = joint_names.index(joint_name)

    for col, name in enumerate([
        "PD_FF",
        "PD_FF_Passive"
    ]):

        result = results[name]

        mask = (
            result["time"] >= total_time - 4.0
        )

        feedback = (
            result["p_torque"][:, j]
            + result["d_torque"][:, j]
        )

        feedforward = (
            result["m_torque"][:, j]
            + result["c_torque"][:, j]
            + result["g_torque"][:, j]
            + result["passive_torque"][:, j]
        )

        ax = axes9[row, col]

        ax.plot(
            result["time"][mask],
            feedback[mask],
            label="PD Feedback"
        )

        ax.plot(
            result["time"][mask],
            feedforward[mask],
            label="Feedforward"
        )

        ax.plot(
            result["time"][mask],
            result["torque"][mask, j],
            "k--",
            label="Total Torque"
        )

        format_axis(
            ax,
            f"{joint_name}: {name}",
            "Torque (Nm)"
        )

finish_figure(
    fig9,
    "Feedback vs Feedforward Comparison",
    "09_Feedback_vs_Feedforward"
)


# ==================================================
# 30. Figure 10: Base constraint verification
# ==================================================

fig10, axes10 = plt.subplots(
    4, 1,
    figsize=(12, 10),
    sharex=True
)

for name, result in results.items():

    for axis in range(3):

        axes10[axis].plot(
            result["time"][::plot_stride],
            result["base_position"][::plot_stride, axis],
            color=colors[name],
            label=labels[name]
        )

    angle_error = 2.0 * np.arccos(
        np.clip(
            np.abs(
                result["base_quaternion"][:, 0]
            ),
            0.0,
            1.0
        )
    )

    axes10[3].plot(
        result["time"][::plot_stride],
        angle_error[::plot_stride],
        color=colors[name],
        label=labels[name]
    )

for axis in range(3):

    target = (
        base_height if axis == 2 else 0.0
    )

    axes10[axis].axhline(
        target,
        color="black",
        linestyle="--"
    )

    format_axis(
        axes10[axis],
        f"Base {'XYZ'[axis]}",
        "Position (m)"
    )

format_axis(
    axes10[3],
    "Base Orientation Error",
    "Angle (rad)"
)

finish_figure(
    fig10,
    "Base Constraint Verification",
    "10_Base_Constraint"
)


# ==================================================
# 31. Figure 11: Dynamics equation residual
# ==================================================

fig11, axes11 = plt.subplots(
    4, 3,
    figsize=(17, 12),
    sharex=True
)

for j, ax in enumerate(axes11.flat):

    for name in [
        "PD_FF",
        "PD_FF_Passive"
    ]:

        result = results[name]

        ax.plot(
            result["time"][::plot_stride],
            result["dynamics_residual"][::plot_stride, j],
            color=colors[name],
            label=labels[name]
        )

    ax.axhline(
        0,
        color="black",
        linestyle="--"
    )

    format_axis(
        ax,
        joint_names[j],
        "Residual (Nm)"
    )

finish_figure(
    fig11,
    "Dynamics Equation Residual",
    "11_Dynamics_Residual"
)


# ==================================================
# 32. Figure 12: Overall RMSE comparison
# ==================================================

fig12, ax12 = plt.subplots(
    figsize=(11, 6)
)

overall_values = [
    statistics[name]["overall_rmse"]
    for name in controller_types
]

bars = ax12.bar(
    controller_types,
    overall_values,
    color=[
        colors[name]
        for name in controller_types
    ]
)

for bar, value in zip(
    bars,
    overall_values
):

    ax12.text(
        bar.get_x() + bar.get_width() / 2,
        value,
        f"{value:.6f}",
        ha="center",
        va="bottom",
        fontsize=10
    )

ax12.set_ylabel("Overall RMSE (rad)")

ax12.set_ylim(
    0,
    max(overall_values) * 1.2 + 1e-12
)

ax12.grid(
    True,
    axis="y",
    alpha=0.3
)

finish_figure(
    fig12,
    "Overall Controller Performance",
    "12_Overall_RMSE"
)


# ==================================================
# 33. Save all figures
# ==================================================

for name, fig in figures.items():

    fig.savefig(
        save_dir / f"{name}.pdf",
        bbox_inches="tight"
    )

    fig.savefig(
        save_dir / f"{name}.png",
        dpi=180,
        bbox_inches="tight"
    )

    print("Saved:", name)


# ==================================================
# 34. Save experiment configuration
# ==================================================

config = {
    "MuJoCo_version": mujoco.__version__,
    "mass_matrix_api": mass_matrix_api,
    "model_path": str(xml_path),
    "control_mode": control_mode,
    "selected_joint": selected_joint,
    "dt": dt,
    "total_time": total_time,
    "frequency": frequency,
    "KP": KP,
    "KI": KI,
    "KD": KD,
    "integral_limit": integral_limit,
    "gravity_scale": gravity_scale,
    "inertia_scale": inertia_scale,
    "velocity_scale": velocity_scale,
    "passive_scale": passive_scale,
    "base_height": base_height,
    "plot_stride": plot_stride
}

with open(
    save_dir / "experiment_config.txt",
    "w",
    encoding="utf-8"
) as file:

    for key, value in config.items():

        file.write(
            f"{key}: {value}\n"
        )


print("\n========== Finished ==========")

print("All experiments completed.")

print("Results saved to:")

print(save_dir)

if show_figures:

    plt.show()

else:

    plt.close("all")
