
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

# Dynamics compensation coefficients
gravity_scale = 1.0
inertia_scale = 1.0
velocity_scale = 1.0

base_height = 0.8

controller_types = [
    "PD",
    "PID",
    "PD_G",
    "PD_FF"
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
    / f"V6_2_3_{control_mode}_{frequency}Hz_{timestamp}"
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
# 5. Reset robot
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

    # Base position
    data.qpos[:3] = [0, 0, base_height]

    # Base orientation: quaternion (w, x, y, z)
    data.qpos[3:7] = [1, 0, 0, 0]

    # Reset velocities and forces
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
# 6. Desired trajectory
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


# Check joint limits
joint_lower = model.jnt_range[joint_ids, 0]
joint_upper = model.jnt_range[joint_ids, 1]

limited = model.jnt_limited[
    joint_ids
].astype(bool)

if np.any(
    limited & (
        (default_q - amplitude < joint_lower)
        | (default_q + amplitude > joint_upper)
    )
):
    raise ValueError("Trajectory exceeds joint limits.")


def desired_trajectory(t):

    # Desired position
    q_desired = (
        default_q
        + amplitude * np.sin(omega * t)
    )

    # Desired velocity
    dq_desired = (
        amplitude
        * omega
        * np.cos(omega * t)
    )

    # Desired acceleration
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
# 7. Controller parameters
# ==================================================

kp = np.full(num_joints, KP)
ki = np.full(num_joints, KI)
kd = np.full(num_joints, KD)

# Separate data object for gravity calculation
gravity_data = mujoco.MjData(model)

# Full mass matrix: 18 x 18
mass_matrix = np.zeros(
    (model.nv, model.nv),
    dtype=np.float64
)

# Generalized desired acceleration: 18 dimensions
desired_qacc = np.zeros(
    model.nv,
    dtype=np.float64
)


# ==================================================
# 8. Mass matrix API compatibility
# FIXED: Support old and new MuJoCo APIs
# ==================================================

try:

    # New MuJoCo API
    mujoco.mj_fullM(
        model,
        initial_data,
        mass_matrix
    )

    mass_matrix_api = "new"

except TypeError:

    # Old MuJoCo API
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


# Check the mass matrix before running experiments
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
# 9. Gravity compensation
# ==================================================

def calculate_gravity_torque(data):

    # Copy current robot configuration
    gravity_data.qpos[:] = data.qpos

    # Remove velocity-dependent dynamics
    gravity_data.qvel[:] = 0.0

    gravity_data.ctrl[:] = 0.0
    gravity_data.qfrc_applied[:] = 0.0
    gravity_data.xfrc_applied[:] = 0.0

    mujoco.mj_forward(
        model,
        gravity_data
    )

    # When velocity = 0:
    # qfrc_bias = G(q)

    gravity_torque = gravity_data.qfrc_bias[
        qvel_indices
    ].copy()

    return gravity_torque


# ==================================================
# 10. Full rigid-body dynamics feedforward
# ==================================================

def calculate_dynamics_terms(
    data,
    ddq_desired
):

    # Refresh dynamics at the current state
    mujoco.mj_forward(model, data)

    # FIXED: Compatible mass matrix calculation
    M = update_mass_matrix(data)

    # Desired base acceleration = 0
    desired_qacc[:] = 0.0

    # Insert 12 desired joint accelerations
    desired_qacc[qvel_indices] = ddq_desired

    # ----------------------------------------------
    # 10.1 Inertia torque
    # M(q) @ ddq_desired
    # ----------------------------------------------

    inertia_full = M @ desired_qacc

    inertia_torque = inertia_full[
        qvel_indices
    ].copy()

    # ----------------------------------------------
    # 10.2 Bias torque
    # C(q, dq) @ dq + G(q)
    # ----------------------------------------------

    bias_torque = data.qfrc_bias[
        qvel_indices
    ].copy()

    # ----------------------------------------------
    # 10.3 Gravity torque
    # G(q)
    # ----------------------------------------------

    gravity_torque = calculate_gravity_torque(
        data
    )

    # ----------------------------------------------
    # 10.4 Velocity-dependent torque
    # C(q, dq) @ dq
    # ----------------------------------------------

    velocity_torque = (
        bias_torque - gravity_torque
    )

    return (
        inertia_torque,
        velocity_torque,
        gravity_torque
    )


# ==================================================
# 11. Run one experiment
# ==================================================

def run_experiment(controller_type):

    data = mujoco.MjData(model)

    reset_robot(data)

    integral_error = np.zeros(num_joints)

    history = {
        "time": [],
        "q": [],
        "dq": [],
        "q_desired": [],
        "dq_desired": [],
        "ddq_desired": [],
        "error": [],
        "torque": [],
        "p_torque": [],
        "i_torque": [],
        "d_torque": [],
        "g_torque": [],
        "m_torque": [],
        "c_torque": [],
        "saturated": [],
        "base_position": [],
        "base_quaternion": []
    }

    print(
        f"\n========== Running {controller_type} =========="
    )

    for step in range(steps):

        t = data.time

        # ------------------------------------------
        # 11.1 Actual joint states
        # ------------------------------------------

        q = data.qpos[qpos_indices].copy()

        dq = data.qvel[qvel_indices].copy()

        # ------------------------------------------
        # 11.2 Desired joint states
        # ------------------------------------------

        (
            q_desired,
            dq_desired,
            ddq_desired
        ) = desired_trajectory(t)

        # ------------------------------------------
        # 11.3 Tracking errors
        # ------------------------------------------

        position_error = q_desired - q

        velocity_error = dq_desired - dq

        # ------------------------------------------
        # 11.4 Feedback torque
        # ------------------------------------------

        p_torque = kp * position_error

        d_torque = kd * velocity_error

        i_torque = np.zeros(num_joints)

        g_torque = np.zeros(num_joints)

        m_torque = np.zeros(num_joints)

        c_torque = np.zeros(num_joints)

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
        # Controller 4: PD + Dynamics Feedforward
        # ------------------------------------------

        elif controller_type == "PD_FF":

            (
                m_torque,
                c_torque,
                g_torque
            ) = calculate_dynamics_terms(
                data,
                ddq_desired
            )

            m_torque *= inertia_scale

            c_torque *= velocity_scale

            g_torque *= gravity_scale

        else:

            raise ValueError(
                "Unknown controller."
            )

        # ------------------------------------------
        # 11.5 Total control torque
        # ------------------------------------------

        raw_torque = (
            p_torque
            + i_torque
            + d_torque
            + g_torque
            + m_torque
            + c_torque
        )

        if not np.all(np.isfinite(raw_torque)):

            raise RuntimeError(
                f"Invalid torque at t={t:.3f}s"
            )

        # Torque saturation
        saturated = (
            (raw_torque > torque_max)
            | (raw_torque < torque_min)
        )

        torque = np.clip(
            raw_torque,
            torque_min,
            torque_max
        )

        # Send torque to actuators
        data.ctrl[:] = torque

        # ------------------------------------------
        # 11.6 Record simulation data
        # ------------------------------------------

        history["time"].append(t)

        history["q"].append(q)
        history["dq"].append(dq)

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
        # 11.7 Physics simulation
        # ------------------------------------------

        mujoco.mj_step(model, data)

        if not (
            np.all(np.isfinite(data.qpos))
            and np.all(np.isfinite(data.qvel))
        ):

            raise RuntimeError(
                f"Invalid simulation state at t={t:.3f}s"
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

        if (step + 1) % 5000 == 0:

            print(
                f"Progress: "
                f"{100 * (step + 1) / steps:.1f}%"
            )

    # Convert lists to NumPy arrays
    for key in history:

        history[key] = np.asarray(
            history[key]
        )

    return history


# ==================================================
# 12. Run four controllers
# ==================================================

results = {}

for controller_type in controller_types:

    result = run_experiment(
        controller_type
    )

    results[controller_type] = result

    # Save immediately after each experiment
    # Prevent losing completed results if a later
    # controller encounters an error.
    np.savez_compressed(
        save_dir / f"{controller_type}_raw_data.npz",
        **result
    )

    print(
        f"{controller_type} data saved."
    )


# ==================================================
# 13. Statistics
# ==================================================

statistics = {}

for name, result in results.items():

    error = result["error"]

    torque = result["torque"]

    # Last 10 seconds
    mask = (
        result["time"] >= total_time - 10.0
    )

    # Base position error
    base_error = np.linalg.norm(
        result["base_position"]
        - np.array([0, 0, base_height]),
        axis=1
    )

    # Base orientation error
    quaternion_w = np.clip(
        np.abs(result["base_quaternion"][:, 0]),
        0.0,
        1.0
    )

    base_angle_error = (
        2.0 * np.arccos(quaternion_w)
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

        "late_bias": np.mean(
            error[mask],
            axis=0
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
# 14. Print comparison
# ==================================================

print("\n========== Overall Comparison ==========")

for name, stat in statistics.items():

    print(
        f"{name:6s}"
        f" RMSE={stat['overall_rmse']:.6f} rad"
        f" BaseError={stat['base_error']:.6f} m"
        f" BaseAngle={stat['base_angle_error']:.6f} rad"
    )


print("\n========== Joint RMSE ==========")

print(
    f"{'Joint':22s}"
    + "".join(
        f"{name:>12s}"
        for name in controller_types
    )
)

for j, joint_name in enumerate(joint_names):

    row = f"{joint_name:22s}"

    for name in controller_types:

        row += (
            f"{statistics[name]['rmse'][j]:12.6f}"
        )

    print(row)


# ==================================================
# 15. FL_thigh improvement analysis
# ==================================================

j = joint_names.index("FL_thigh_joint")

pd_rmse = statistics["PD"]["rmse"][j]

pid_rmse = statistics["PID"]["rmse"][j]

gravity_rmse = statistics["PD_G"]["rmse"][j]

ff_rmse = statistics["PD_FF"]["rmse"][j]

print("\n========== FL_thigh Analysis ==========")

print(f"PD RMSE:     {pd_rmse:.8f} rad")
print(f"PID RMSE:    {pid_rmse:.8f} rad")
print(f"PD_G RMSE:   {gravity_rmse:.8f} rad")
print(f"PD_FF RMSE:  {ff_rmse:.8f} rad")

if pd_rmse > 1e-12:

    improvement = (
        (pd_rmse - ff_rmse)
        / pd_rmse
        * 100
    )

    print(
        f"PD_FF vs PD: {improvement:.2f}%"
    )

if gravity_rmse > 1e-12:

    improvement = (
        (gravity_rmse - ff_rmse)
        / gravity_rmse
        * 100
    )

    print(
        f"PD_FF vs PD_G: {improvement:.2f}%"
    )


# ==================================================
# 16. Save CSV statistics
# ==================================================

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
        "RMSE_rad",
        "MAE_rad",
        "Last10s_RMSE_rad",
        "Last10s_Bias_rad",
        "Max_Error_rad",
        "Peak_Torque_Nm",
        "Saturation_Percent"
    ])

    for name, stat in statistics.items():

        for j, joint_name in enumerate(joint_names):

            writer.writerow([
                name,
                joint_name,
                stat["rmse"][j],
                stat["mae"][j],
                stat["late_rmse"][j],
                stat["late_bias"][j],
                stat["max_error"][j],
                stat["peak_torque"][j],
                stat["saturation"][j]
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
# 17. Plot settings
# ==================================================

colors = {
    "PD": "tab:blue",
    "PID": "tab:orange",
    "PD_G": "tab:green",
    "PD_FF": "tab:red"
}

labels = {
    "PD": "PD",
    "PID": "PID",
    "PD_G": "PD + Gravity",
    "PD_FF": "PD + Dynamics FF"
}

figures = {}


# ==================================================
# 18. Figure 1: Position tracking
# ==================================================

fig1, axes1 = plt.subplots(
    4, 3,
    figsize=(17, 12),
    sharex=True
)

reference = results["PD"]

for j, ax in enumerate(axes1.flat):

    ax.plot(
        reference["time"],
        reference["q_desired"][:, j],
        "k--",
        label="Desired"
    )

    for name, result in results.items():

        ax.plot(
            result["time"],
            result["q"][:, j],
            color=colors[name],
            label=labels[name]
        )

    ax.set_title(joint_names[j])
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Position (rad)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7)

fig1.suptitle(
    "Position Tracking Comparison"
)

fig1.tight_layout(
    rect=[0, 0, 1, 0.97]
)

figures["01_Tracking"] = fig1


# ==================================================
# 19. Figure 2: Position error
# ==================================================

fig2, axes2 = plt.subplots(
    4, 3,
    figsize=(17, 12),
    sharex=True
)

for j, ax in enumerate(axes2.flat):

    for name, result in results.items():

        ax.plot(
            result["time"],
            result["error"][:, j],
            color=colors[name],
            label=labels[name]
        )

    ax.axhline(
        0,
        color="black",
        linestyle="--"
    )

    ax.set_title(joint_names[j])
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Error (rad)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7)

fig2.suptitle(
    "Position Error Comparison"
)

fig2.tight_layout(
    rect=[0, 0, 1, 0.97]
)

figures["02_Position_Error"] = fig2


# ==================================================
# 20. Figure 3: Dynamics torque decomposition
# ==================================================

result = results["PD_FF"]

fig3, axes3 = plt.subplots(
    4, 3,
    figsize=(17, 12),
    sharex=True
)

for j, ax in enumerate(axes3.flat):

    ax.plot(
        result["time"],
        result["p_torque"][:, j],
        label="P Torque"
    )

    ax.plot(
        result["time"],
        result["d_torque"][:, j],
        label="D Torque"
    )

    ax.plot(
        result["time"],
        result["m_torque"][:, j],
        label="Inertia Torque"
    )

    ax.plot(
        result["time"],
        result["c_torque"][:, j],
        label="Velocity Torque"
    )

    ax.plot(
        result["time"],
        result["g_torque"][:, j],
        label="Gravity Torque"
    )

    ax.plot(
        result["time"],
        result["torque"][:, j],
        "k--",
        label="Total Limited Torque"
    )

    ax.set_title(joint_names[j])
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Torque (Nm)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7)

fig3.suptitle(
    "Dynamics Feedforward Decomposition"
)

fig3.tight_layout(
    rect=[0, 0, 1, 0.97]
)

figures["03_Dynamics_Decomposition"] = fig3


# ==================================================
# 21. Figure 4: Statistical comparison
# ==================================================

fig4, axes4 = plt.subplots(
    4, 1,
    figsize=(16, 15)
)

x = np.arange(num_joints)

width = 0.8 / len(controller_types)

metrics = [

    (
        "rmse",
        "Full Duration Joint RMSE",
        "RMSE (rad)"
    ),

    (
        "late_rmse",
        "Last 10s RMSE",
        "RMSE (rad)"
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
    axes4,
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

    ax.legend()

axes4[-1].set_ylim(0, 100)

fig4.tight_layout()

figures["04_Statistics"] = fig4


# ==================================================
# 22. Figure 5: Key joints
# ==================================================

key_joints = [
    "FL_hip_joint",
    "FL_thigh_joint",
    "FL_calf_joint"
]

fig5, axes5 = plt.subplots(
    3, 2,
    figsize=(15, 11)
)

for row, joint_name in enumerate(key_joints):

    j = joint_names.index(joint_name)

    for name, result in results.items():

        # Full duration
        axes5[row, 0].plot(
            result["time"],
            result["error"][:, j],
            color=colors[name],
            label=labels[name]
        )

        # Last four seconds
        mask = (
            result["time"] >= total_time - 4.0
        )

        axes5[row, 1].plot(
            result["time"][mask],
            result["error"][mask, j],
            color=colors[name],
            label=labels[name]
        )

    axes5[row, 0].set_title(
        f"{joint_name}: Full Duration"
    )

    axes5[row, 1].set_title(
        f"{joint_name}: Last 4 Seconds"
    )

    for ax in axes5[row]:

        ax.axhline(
            0,
            color="black",
            linestyle="--"
        )

        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Error (rad)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

fig5.tight_layout()

figures["05_Key_Joints"] = fig5


# ==================================================
# 23. Figure 6: Total torque comparison
# ==================================================

fig6, axes6 = plt.subplots(
    4, 3,
    figsize=(17, 12),
    sharex=True
)

for j, ax in enumerate(axes6.flat):

    for name, result in results.items():

        ax.plot(
            result["time"],
            result["torque"][:, j],
            color=colors[name],
            label=labels[name]
        )

    ax.set_title(joint_names[j])
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Torque (Nm)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7)

fig6.suptitle(
    "Control Torque Comparison"
)

fig6.tight_layout(
    rect=[0, 0, 1, 0.97]
)

figures["06_Torque_Comparison"] = fig6


# ==================================================
# 24. Figure 7: Base constraint verification
# ==================================================

fig7, axes7 = plt.subplots(
    4, 1,
    figsize=(12, 10),
    sharex=True
)

for name, result in results.items():

    for axis in range(3):

        axes7[axis].plot(
            result["time"],
            result["base_position"][:, axis],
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

    axes7[3].plot(
        result["time"],
        angle_error,
        color=colors[name],
        label=labels[name]
    )

for axis in range(3):

    target = (
        base_height if axis == 2 else 0.0
    )

    axes7[axis].axhline(
        target,
        color="black",
        linestyle="--"
    )

    axes7[axis].set_ylabel(
        f"Base {'XYZ'[axis]} (m)"
    )

axes7[3].set_ylabel(
    "Orientation error (rad)"
)

axes7[3].set_xlabel("Time (s)")

for ax in axes7:

    ax.grid(True, alpha=0.3)
    ax.legend()

fig7.suptitle(
    "Base Constraint Verification"
)

fig7.tight_layout(
    rect=[0, 0, 1, 0.97]
)

figures["07_Base_Constraint"] = fig7


# ==================================================
# 25. Figure 8: FL_thigh detailed analysis
# ==================================================

j = joint_names.index("FL_thigh_joint")

fig8, axes8 = plt.subplots(
    3, 2,
    figsize=(15, 11)
)

# Last four seconds
mask = (
    reference["time"] >= total_time - 4.0
)

# Position tracking
axes8[0, 0].plot(
    reference["time"][mask],
    reference["q_desired"][mask, j],
    "k--",
    label="Desired"
)

# Velocity tracking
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

    axes8[0, 0].plot(
        result["time"][mask],
        result["q"][mask, j],
        color=colors[name],
        label=labels[name]
    )

    axes8[0, 1].plot(
        result["time"][mask],
        result["dq"][mask, j],
        color=colors[name],
        label=labels[name]
    )

    axes8[1, 0].plot(
        result["time"][mask],
        result["error"][mask, j],
        color=colors[name],
        label=labels[name]
    )

    axes8[1, 1].plot(
        result["time"][mask],
        result["torque"][mask, j],
        color=colors[name],
        label=labels[name]
    )


# Dynamics feedforward decomposition
result = results["PD_FF"]

mask = (
    result["time"] >= total_time - 4.0
)

for key, label in [
    ("m_torque", "Inertia"),
    ("c_torque", "Velocity"),
    ("g_torque", "Gravity")
]:

    axes8[2, 0].plot(
        result["time"][mask],
        result[key][mask, j],
        label=label
    )


# Feedback vs feedforward torque
feedback = (
    result["p_torque"][:, j]
    + result["d_torque"][:, j]
)

feedforward = (
    result["m_torque"][:, j]
    + result["c_torque"][:, j]
    + result["g_torque"][:, j]
)

axes8[2, 1].plot(
    result["time"][mask],
    feedback[mask],
    label="PD Feedback"
)

axes8[2, 1].plot(
    result["time"][mask],
    feedforward[mask],
    label="Dynamics Feedforward"
)

axes8[2, 1].plot(
    result["time"][mask],
    result["torque"][mask, j],
    "k--",
    label="Total Torque"
)

plot_info = [
    ("Position Tracking", "Position (rad)"),
    ("Velocity Tracking", "Velocity (rad/s)"),
    ("Position Error", "Error (rad)"),
    ("Control Torque", "Torque (Nm)"),
    ("Dynamics Decomposition", "Torque (Nm)"),
    ("Feedback vs Feedforward", "Torque (Nm)")
]

for ax, (title, ylabel) in zip(
    axes8.flat,
    plot_info
):

    ax.set_title(title)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

fig8.suptitle(
    "FL_thigh_joint Detailed Analysis"
)

fig8.tight_layout(
    rect=[0, 0, 1, 0.97]
)

figures["08_FL_Thigh_Detailed"] = fig8


# ==================================================
# 26. Save all figures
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
# 27. Save experiment configuration
# ==================================================

with open(
    save_dir / "experiment_config.txt",
    "w",
    encoding="utf-8"
) as file:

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
        "base_height": base_height
    }

    for key, value in config.items():

        file.write(
            f"{key}: {value}\n"
        )


print("\n========== Finished ==========")

print("All experiments completed.")

print("Results saved to:")

print(save_dir)

plt.show()
