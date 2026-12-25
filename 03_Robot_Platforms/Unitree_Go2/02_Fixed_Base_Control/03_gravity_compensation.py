
import time
import csv
from pathlib import Path
from datetime import datetime

import numpy as np
import matplotlib.pyplot as plt

import mujoco
import mujoco.viewer


# ==================================================
# 1. File paths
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

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

save_dir = (
    current_dir
    / "results"
    / f"V6_2_2_{timestamp}"
)

save_dir.mkdir(parents=True, exist_ok=True)


# ==================================================
# 2. Experimental parameters
# ==================================================

total_time = 30.0
dt = 0.001

# "static", "single", or "all"
control_mode = "single"

selected_joint = "FL_thigh_joint"

frequency = 0.5
omega = 2 * np.pi * frequency

# Controller gains
KP = 30.0
KI = 5.0
KD = 2.0

integral_limit = 0.5

# Gravity compensation coefficient
gravity_scale = 1.0

# Run all three controllers
controller_types = [
    "PD",
    "PID",
    "PD_G"
]

# False: fast simulation
# True: show MuJoCo viewer
show_viewer = False

base_height = 0.8


# ==================================================
# 3. Load Go2 model
# ==================================================

spec = mujoco.MjSpec.from_file(str(xml_path))

# Create a fixed site in world coordinates
spec.worldbody.add_site(
    name="fixed_base_site",
    pos=[0, 0, base_height],
    quat=[1, 0, 0, 0]
)

# Create a site on robot base
base_body = spec.body("base")

base_body.add_site(
    name="robot_base_site",
    pos=[0, 0, 0],
    quat=[1, 0, 0, 0]
)

# Weld the two sites together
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

steps = int(round(total_time / dt))

# NEW: Independent data for gravity calculation
gravity_data = mujoco.MjData(model)


# ==================================================
# 4. Joint and actuator mapping
# ==================================================

num_joints = model.nu

if num_joints != 12:
    raise ValueError(
        f"Expected 12 actuators, got {num_joints}"
    )

if not np.all(
    model.actuator_trntype
    == mujoco.mjtTrn.mjTRN_JOINT
):
    raise ValueError(
        "Expected direct joint transmissions."
    )

joint_ids = model.actuator_trnid[:, 0].copy()

qpos_indices = model.jnt_qposadr[joint_ids].copy()

qvel_indices = model.jnt_dofadr[joint_ids].copy()

joint_names = [
    mujoco.mj_id2name(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        int(joint_id)
    )
    for joint_id in joint_ids
]

if len(np.unique(joint_ids)) != num_joints:
    raise ValueError("Duplicate joint mapping.")

if not np.all(
    model.jnt_type[joint_ids]
    == mujoco.mjtJoint.mjJNT_HINGE
):
    raise ValueError("Expected hinge joints.")

# Check direct torque actuator assumptions
if not np.allclose(
    model.actuator_gear[:, 0], 1.0
):
    raise ValueError(
        "Expected actuator gear ratio = 1."
    )

if not np.all(
    model.actuator_dyntype
    == mujoco.mjtDyn.mjDYN_NONE
):
    raise ValueError(
        "Expected actuators without activation dynamics."
    )

if not np.all(
    model.actuator_gaintype
    == mujoco.mjtGain.mjGAIN_FIXED
):
    raise ValueError("Expected fixed actuator gain.")

if not np.allclose(
    model.actuator_gainprm[:, 0], 1.0
):
    raise ValueError("Expected actuator gain = 1.")

if not np.all(
    model.actuator_biastype
    == mujoco.mjtBias.mjBIAS_NONE
):
    raise ValueError("Expected zero actuator bias.")

if not np.all(model.actuator_ctrllimited):
    raise ValueError(
        "Some actuators have no control limits."
    )

torque_min = model.actuator_ctrlrange[:, 0].copy()
torque_max = model.actuator_ctrlrange[:, 1].copy()

print("========== Model Information ==========")
print(f"nq = {model.nq}")
print(f"nv = {model.nv}")
print(f"nu = {model.nu}")

for j in range(num_joints):

    print(
        f"{j:2d}: {joint_names[j]:20s}"
        f" qpos={qpos_indices[j]}"
        f" qvel={qvel_indices[j]}"
        f" torque=[{torque_min[j]:.2f},"
        f" {torque_max[j]:.2f}]"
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
            model, data, home_id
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

default_q = (
    initial_data.qpos[qpos_indices].copy()
)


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

# Check desired trajectory against joint limits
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
        "Desired trajectory exceeds joint limits."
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

    return q_desired, dq_desired


# ==================================================
# 7. Controller parameters
# ==================================================

kp = np.full(num_joints, KP)
ki = np.full(num_joints, KI)
kd = np.full(num_joints, KD)


# ==================================================
# 8. Gravity compensation
# NEW
# ==================================================

def calculate_gravity_torque(data):

    # Copy current robot configuration
    gravity_data.qpos[:] = data.qpos

    # Remove velocity-dependent dynamics
    gravity_data.qvel[:] = 0.0

    gravity_data.ctrl[:] = 0.0

    gravity_data.qfrc_applied[:] = 0.0
    gravity_data.xfrc_applied[:] = 0.0

    # Recompute dynamics without advancing time
    mujoco.mj_forward(model, gravity_data)

    # Extract joint gravity terms
    gravity_torque = (
        gravity_data.qfrc_bias[qvel_indices].copy()
    )

    return gravity_torque


# Print initial gravity compensation
initial_gravity = calculate_gravity_torque(
    initial_data
)

print("\n========== Initial Gravity Torque ==========")

for j in range(num_joints):

    print(
        f"{joint_names[j]:20s}: "
        f"{initial_gravity[j]:+.6f} Nm"
    )


# ==================================================
# 9. Run one controller experiment
# ==================================================

def run_experiment(controller_type):

    if controller_type not in ["PD", "PID", "PD_G"]:
        raise ValueError("Unknown controller.")

    # Independent initial state for each experiment
    data = mujoco.MjData(model)

    reset_robot(data)

    integral_error = np.zeros(num_joints)

    history = {
        "time": [],
        "q": [],
        "dq": [],
        "q_desired": [],
        "dq_desired": [],
        "error": [],
        "torque": [],
        "p_torque": [],
        "i_torque": [],
        "d_torque": [],
        "g_torque": [],
        "saturated": [],
        "base_position": []
    }

    def simulation_step():

        nonlocal integral_error

        t = data.time

        # Current joint states
        q = data.qpos[qpos_indices].copy()
        dq = data.qvel[qvel_indices].copy()

        # Desired joint states
        q_desired, dq_desired = (
            desired_trajectory(t)
        )

        # Tracking errors
        position_error = q_desired - q
        velocity_error = dq_desired - dq

        # P and D terms
        p_torque = kp * position_error
        d_torque = kd * velocity_error

        # Initialize I and G terms
        i_torque = np.zeros(num_joints)
        g_torque = np.zeros(num_joints)

        # ------------------------------------------
        # PID controller
        # ------------------------------------------

        if controller_type == "PID":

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
        # PD + Gravity Compensation
        # NEW
        # ------------------------------------------

        elif controller_type == "PD_G":

            g_torque = (
                gravity_scale
                * calculate_gravity_torque(data)
            )

        # ------------------------------------------
        # Total control torque
        # ------------------------------------------

        raw_torque = (
            p_torque
            + i_torque
            + d_torque
            + g_torque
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

        # Send control commands
        data.ctrl[:] = torque

        # ------------------------------------------
        # Record data before physics step
        # ------------------------------------------

        history["time"].append(t)

        history["q"].append(q.copy())
        history["dq"].append(dq.copy())

        history["q_desired"].append(
            q_desired.copy()
        )

        history["dq_desired"].append(
            dq_desired.copy()
        )

        history["error"].append(
            position_error.copy()
        )

        history["torque"].append(torque.copy())

        history["p_torque"].append(p_torque.copy())
        history["i_torque"].append(i_torque.copy())
        history["d_torque"].append(d_torque.copy())
        history["g_torque"].append(g_torque.copy())

        history["saturated"].append(
            saturated.copy()
        )

        history["base_position"].append(
            data.qpos[:3].copy()
        )

        # Advance physics simulation
        mujoco.mj_step(model, data)

        if not np.all(np.isfinite(data.qpos)):
            raise RuntimeError(
                "Non-finite simulation state."
            )

    print(
        f"\n========== Running {controller_type} =========="
    )

    wall_start = time.perf_counter()

    if show_viewer:

        with mujoco.viewer.launch_passive(
            model, data
        ) as viewer:

            for step in range(steps):

                if not viewer.is_running():
                    break

                step_start = time.perf_counter()

                simulation_step()

                if step % 20 == 0:
                    viewer.sync()

                elapsed = (
                    time.perf_counter() - step_start
                )

                if elapsed < dt:
                    time.sleep(dt - elapsed)

    else:

        for step in range(steps):

            simulation_step()

            if (step + 1) % 5000 == 0:

                print(
                    f"Progress: "
                    f"{100 * (step + 1) / steps:.1f}%"
                )

    # Reject incomplete experiments
    if len(history["time"]) != steps:

        raise RuntimeError(
            f"{controller_type} experiment incomplete. "
            "Use show_viewer=False for comparison."
        )

    for key in history:

        history[key] = np.asarray(history[key])

    print(
        f"Simulation time: {data.time:.3f} s"
    )

    print(
        f"Wall time: "
        f"{time.perf_counter() - wall_start:.3f} s"
    )

    return history


# ==================================================
# 10. Run all experiments
# ==================================================

results = {}

for controller_type in controller_types:

    results[controller_type] = (
        run_experiment(controller_type)
    )


# ==================================================
# 11. Calculate performance metrics
# ==================================================

statistics = {}

for name, result in results.items():

    errors = result["error"]
    torques = result["torque"]

    # Last 5 seconds
    late_mask = (
        result["time"] >= total_time - 5.0
    )

    # Last 10 seconds:
    # 5 complete cycles at 0.5 Hz
    cycle_mask = (
        result["time"] >= total_time - 10.0
    )

    base_target = np.array(
        [0, 0, base_height]
    )

    base_error = np.linalg.norm(
        result["base_position"] - base_target,
        axis=1
    )

    statistics[name] = {

        "rmse": np.sqrt(
            np.mean(errors ** 2, axis=0)
        ),

        "mae": np.mean(
            np.abs(errors), axis=0
        ),

        "late_mae": np.mean(
            np.abs(errors[late_mask]), axis=0
        ),

        "mean_bias": np.mean(
            errors[cycle_mask], axis=0
        ),

        "late_rmse": np.sqrt(
            np.mean(
                errors[cycle_mask] ** 2,
                axis=0
            )
        ),

        "peak_torque": np.max(
            np.abs(torques), axis=0
        ),

        "saturation": 100 * np.mean(
            result["saturated"], axis=0
        ),

        "overall_rmse": np.sqrt(
            np.mean(errors ** 2)
        ),

        "max_base_error": np.max(base_error)
    }


# ==================================================
# 12. Print results
# ==================================================

print("\n========== Overall Comparison ==========")

for name, stat in statistics.items():

    print(
        f"{name:6s}"
        f" RMSE={stat['overall_rmse']:.6f} rad"
        f" Peak torque={np.max(stat['peak_torque']):.4f} Nm"
        f" Saturation={np.max(stat['saturation']):.4f}%"
        f" Base error={stat['max_base_error']:.6f} m"
    )

print("\n========== Joint RMSE Comparison ==========")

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
# 13. Save numerical results
# ==================================================

csv_path = save_dir / "joint_statistics.csv"

with open(
    csv_path,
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
        "Last5s_MAE_rad",
        "Last10s_Mean_Bias_rad",
        "Last10s_RMSE_rad",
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
                stat["late_mae"][j],
                stat["mean_bias"][j],
                stat["late_rmse"][j],
                stat["peak_torque"][j],
                stat["saturation"][j]
            ])

# Save raw numerical data
for name, result in results.items():

    np.savez_compressed(
        save_dir / f"{name}_raw_data.npz",
        **result
    )


# ==================================================
# 14. Plot configuration
# ==================================================

colors = {
    "PD": "tab:blue",
    "PID": "tab:orange",
    "PD_G": "tab:green"
}

labels = {
    "PD": "PD",
    "PID": "PID",
    "PD_G": "PD + Gravity"
}

figures = {}

reference = results[controller_types[0]]


# ==================================================
# 15. Figure 1: Position tracking comparison
# ==================================================

fig1, axes1 = plt.subplots(
    4, 3,
    figsize=(17, 12),
    sharex=True
)

for j, ax in enumerate(axes1.flat):

    ax.plot(
        reference["time"],
        reference["q_desired"][:, j],
        "k--",
        linewidth=1.5,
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
    ax.legend(fontsize=8)

fig1.suptitle("Joint Position Tracking Comparison")
fig1.tight_layout(rect=[0, 0, 1, 0.97])

figures["01_Tracking"] = fig1


# ==================================================
# 16. Figure 2: Position error comparison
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

    ax.axhline(0, color="black", linestyle="--")

    ax.set_title(joint_names[j])
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Error (rad)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

fig2.suptitle("Joint Position Error Comparison")
fig2.tight_layout(rect=[0, 0, 1, 0.97])

figures["02_Position_Error"] = fig2


# ==================================================
# 17. Figure 3: Control torque comparison
# ==================================================

fig3, axes3 = plt.subplots(
    4, 3,
    figsize=(17, 12),
    sharex=True
)

for j, ax in enumerate(axes3.flat):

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
    ax.legend(fontsize=8)

fig3.suptitle("Joint Control Torque Comparison")
fig3.tight_layout(rect=[0, 0, 1, 0.97])

figures["03_Control_Torque"] = fig3


# ==================================================
# 18. Figure 4: Gravity compensation decomposition
# ==================================================

if "PD_G" in results:

    result = results["PD_G"]

    fig4, axes4 = plt.subplots(
        4, 3,
        figsize=(17, 12),
        sharex=True
    )

    for j, ax in enumerate(axes4.flat):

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
        ax.legend(fontsize=8)

    fig4.suptitle(
        "PD + Gravity Torque Decomposition"
    )

    fig4.tight_layout(rect=[0, 0, 1, 0.97])

    figures["04_Gravity_Decomposition"] = fig4


# ==================================================
# 19. Figure 5: Statistical comparison
# ==================================================

fig5, axes5 = plt.subplots(
    4, 1,
    figsize=(16, 15)
)

x = np.arange(num_joints)

width = 0.8 / len(controller_types)

metrics = [
    ("rmse", "Joint RMSE", "RMSE (rad)"),
    ("late_mae", "Last 5s MAE", "MAE (rad)"),
    ("peak_torque", "Peak Torque", "Torque (Nm)"),
    ("saturation", "Saturation Rate", "Rate (%)")
]

for ax, (key, title, ylabel) in zip(
    axes5, metrics
):

    for i, name in enumerate(controller_types):

        offset = (
            i - (len(controller_types) - 1) / 2
        ) * width

        ax.bar(
            x + offset,
            statistics[name][key],
            width,
            label=labels[name],
            color=colors[name]
        )

    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xticks(x)

    ax.set_xticklabels(
        joint_names,
        rotation=45,
        ha="right"
    )

    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)

axes5[3].set_ylim(0, 100)

fig5.tight_layout()

figures["05_Statistics"] = fig5


# ==================================================
# 20. Figure 6: Key joint comparison
# ==================================================

key_joints = [
    "FL_hip_joint",
    "FL_thigh_joint",
    "FL_calf_joint"
]

fig6, axes6 = plt.subplots(
    3, 2,
    figsize=(15, 11)
)

for row, joint_name in enumerate(key_joints):

    j = joint_names.index(joint_name)

    for name, result in results.items():

        # Full-duration error
        axes6[row, 0].plot(
            result["time"],
            result["error"][:, j],
            color=colors[name],
            label=labels[name]
        )

        # Last 4 seconds: two cycles at 0.5 Hz
        mask = (
            result["time"] >= total_time - 4.0
        )

        axes6[row, 1].plot(
            result["time"][mask],
            result["error"][mask, j],
            color=colors[name],
            label=labels[name]
        )

    axes6[row, 0].set_title(
        f"{joint_name}: Full Duration"
    )

    axes6[row, 1].set_title(
        f"{joint_name}: Last 4 Seconds"
    )

    for ax in axes6[row]:

        ax.axhline(
            0,
            color="black",
            linestyle="--"
        )

        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Error (rad)")
        ax.grid(True, alpha=0.3)
        ax.legend()

fig6.tight_layout()

figures["06_Key_Joints"] = fig6


# ==================================================
# 21. Figure 7: Base position
# ==================================================

fig7, axes7 = plt.subplots(
    3, 1,
    figsize=(12, 9),
    sharex=True
)

for axis_id, ax in enumerate(axes7):

    for name, result in results.items():

        ax.plot(
            result["time"],
            result["base_position"][:, axis_id],
            color=colors[name],
            label=labels[name]
        )

    target = base_height if axis_id == 2 else 0.0

    ax.axhline(
        target,
        color="black",
        linestyle="--",
        label="Target"
    )

    ax.set_ylabel(
        f"Base {'XYZ'[axis_id]} (m)"
    )

    ax.grid(True, alpha=0.3)
    ax.legend()

axes7[-1].set_xlabel("Time (s)")

fig7.suptitle("Fixed Base Position Verification")
fig7.tight_layout(rect=[0, 0, 1, 0.96])

figures["07_Base_Position"] = fig7


# ==================================================
# 22. Save all figures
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

    print(f"Saved: {name}")


# ==================================================
# 23. Finish
# ==================================================

print("\n========== All Experiments Finished ==========")

print(f"Results saved to:\n{save_dir}")

plt.show()
