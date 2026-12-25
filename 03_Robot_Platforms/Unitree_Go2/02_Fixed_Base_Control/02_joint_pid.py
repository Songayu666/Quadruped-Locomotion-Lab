import time
from pathlib import Path
from datetime import datetime

import numpy as np
import matplotlib.pyplot as plt

import mujoco
import mujoco.viewer


# ==============================
# 1. File paths
# ==============================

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


# ==============================
# 2. Load Go2 model
# ==============================

spec = mujoco.MjSpec.from_file(str(xml_path))

# Fix robot base at 0.8 m
base_body = spec.body("base")

base_body.pos = [0, 0, 0.8]
base_body.quat = [1, 0, 0, 0]

# Fix base to world
spec.add_equality(
    name="fix_base",
    type=mujoco.mjtEq.mjEQ_WELD,
    objtype=mujoco.mjtObj.mjOBJ_BODY,
    name1="base",
    name2="world",
    data=[
        0, 0, 0,
        0, 0, -0.8,
        1, 0, 0, 0,
        1,
        0
    ]
)

model = spec.compile()
data = mujoco.MjData(model)


# ==============================
# 3. Simulation parameters
# ==============================

model.opt.timestep = 0.001

# Normal gravity
model.opt.gravity[:] = [0, 0, -9.81]

dt = model.opt.timestep

total_time = 30.0

steps = int(total_time / dt)

control_frequency = 1.0 / dt

# True: show MuJoCo window
# False: run simulation directly
show_viewer = False


# ==============================
# 4. Joint and actuator mapping
# ==============================

num_joints = model.nu

joint_names = []
joint_ids = []
qpos_indices = []
qvel_indices = []

for actuator_id in range(num_joints):

    joint_id = int(
        model.actuator_trnid[actuator_id, 0]
    )

    joint_name = mujoco.mj_id2name(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        joint_id
    )

    joint_ids.append(joint_id)

    joint_names.append(joint_name)

    qpos_indices.append(
        model.jnt_qposadr[joint_id]
    )

    qvel_indices.append(
        model.jnt_dofadr[joint_id]
    )

qpos_indices = np.array(qpos_indices)

qvel_indices = np.array(qvel_indices)

if num_joints != 12:
    raise ValueError(
        f"Expected 12 actuators, got {num_joints}"
    )

print("========== Joint Mapping ==========")

for j in range(num_joints):

    print(
        f"{j:2d}: {joint_names[j]:20s}"
        f" qpos={qpos_indices[j]}"
        f" qvel={qvel_indices[j]}"
    )


# ==============================
# 5. Initial robot states
# ==============================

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

    # Default joint positions
    for j, name in enumerate(joint_names):

        if "hip" in name:
            data.qpos[qpos_indices[j]] = 0.0

        elif "thigh" in name:
            data.qpos[qpos_indices[j]] = 0.9

        elif "calf" in name:
            data.qpos[qpos_indices[j]] = -1.8


# Set base position and orientation
data.qpos[:3] = [0, 0, 0.8]

data.qpos[3:7] = [1, 0, 0, 0]

# Initial velocities
data.qvel[:] = 0.0

data.ctrl[:] = 0.0

mujoco.mj_forward(model, data)

# Save default joint positions
default_q = data.qpos[qpos_indices].copy()

print("\n========== Default Positions ==========")

for j in range(num_joints):

    print(
        f"{joint_names[j]:20s}: "
        f"{default_q[j]:.4f} rad"
    )


# ==============================
# 6. PID controller parameters
# ==============================

# NEW: Controller selection
controller_type = "PID"  # "PD" or "PID"

kp = np.full(num_joints, 30.0)

ki = np.full(num_joints, 5.0)  # NEW

kd = np.full(num_joints, 2.0)

# NEW: Integral error initialization
integral_error = np.zeros(num_joints)

# NEW: Integral limitation
integral_limit = 0.5

if controller_type not in ["PD", "PID"]:

    raise ValueError(
        "controller_type must be PD or PID"
    )


# ==============================
# 7. Torque limitations
# ==============================

torque_min = model.actuator_ctrlrange[:, 0].copy()

torque_max = model.actuator_ctrlrange[:, 1].copy()

if not np.all(model.actuator_ctrllimited):

    raise ValueError(
        "Some actuators have no control limits."
    )

print("\n========== Torque Limits ==========")

for j in range(num_joints):

    print(
        f"{joint_names[j]:20s}: "
        f"[{torque_min[j]:.2f}, "
        f"{torque_max[j]:.2f}]"
    )


# ==============================
# 8. Trajectory parameters
# ==============================

control_mode = "single"  # "single" or "all"

selected_joint = "FL_thigh_joint"

frequency = 0.5

omega = 2 * np.pi * frequency

amplitude = np.zeros(num_joints)

if control_mode == "single":

    if selected_joint not in joint_names:

        raise ValueError(
            f"Joint not found: {selected_joint}"
        )

    selected_index = joint_names.index(
        selected_joint
    )

    amplitude[selected_index] = 0.2

elif control_mode == "all":

    amplitude[:] = 0.2

else:

    raise ValueError(
        "control_mode must be single or all"
    )


# ==============================
# 9. Data recording
# ==============================

time_history = []

q_history = []
dq_history = []

q_desired_history = []
dq_desired_history = []

error_history = []
torque_history = []

base_position_history = []

# NEW: PID data recording
p_torque_history = []
i_torque_history = []
d_torque_history = []

integral_error_history = []


# ==============================
# 10. Single simulation step
# ==============================

def simulation_step():

    global integral_error

    # Current simulation time
    t = data.time

    # --------------------------
    # Current joint states
    # --------------------------

    q = data.qpos[qpos_indices].copy()

    dq = data.qvel[qvel_indices].copy()

    # --------------------------
    # Desired trajectory
    # --------------------------

    q_desired = (
        default_q
        + amplitude * np.sin(omega * t)
    )

    dq_desired = (
        amplitude
        * omega
        * np.cos(omega * t)
    )

    # --------------------------
    # Tracking errors
    # --------------------------

    position_error = q_desired - q

    velocity_error = dq_desired - dq

    # --------------------------
    # P term
    # --------------------------

    p_torque = kp * position_error

    # --------------------------
    # I term (NEW)
    # --------------------------

    if controller_type == "PID":

        integral_error += position_error * dt

        # Integral limitation
        integral_error = np.clip(
            integral_error,
            -integral_limit,
            integral_limit
        )

        i_torque = ki * integral_error

    else:

        i_torque = np.zeros(num_joints)

    # --------------------------
    # D term
    # --------------------------

    d_torque = kd * velocity_error

    # --------------------------
    # PID controller (NEW)
    # --------------------------

    torque = (
        p_torque
        + i_torque
        + d_torque
    )

    # --------------------------
    # Torque limitation
    # --------------------------

    torque = np.clip(
        torque,
        torque_min,
        torque_max
    )

    # --------------------------
    # Send torque to MuJoCo
    # --------------------------

    data.ctrl[:] = torque

    # --------------------------
    # Record simulation data
    # --------------------------

    time_history.append(t)

    q_history.append(q.copy())

    dq_history.append(dq.copy())

    q_desired_history.append(
        q_desired.copy()
    )

    dq_desired_history.append(
        dq_desired.copy()
    )

    error_history.append(
        position_error.copy()
    )

    torque_history.append(
        torque.copy()
    )

    base_position_history.append(
        data.qpos[:3].copy()
    )

    # NEW: PID torque decomposition
    p_torque_history.append(
        p_torque.copy()
    )

    i_torque_history.append(
        i_torque.copy()
    )

    d_torque_history.append(
        d_torque.copy()
    )

    integral_error_history.append(
        integral_error.copy()
    )

    # --------------------------
    # Physics simulation
    # --------------------------

    mujoco.mj_step(model, data)


# ==============================
# 11. Run simulation
# ==============================

print("\n========== Simulation Start ==========")

print(f"Controller: {controller_type}")

print(f"Control mode: {control_mode}")

print(f"Frequency: {frequency} Hz")

print(f"Control frequency: {control_frequency} Hz")

print(f"Total time: {total_time} s")

print(f"Kp: {kp[0]}")

print(f"Ki: {ki[0] if controller_type == 'PID' else 0.0}")

print(f"Kd: {kd[0]}")


if show_viewer:

    with mujoco.viewer.launch_passive(
        model,
        data
    ) as viewer:

        for step in range(steps):

            if not viewer.is_running():
                break

            step_start = time.perf_counter()

            simulation_step()

            # Refresh visualization at about 60 Hz
            if step % max(1, int(1 / (60 * dt))) == 0:

                viewer.sync()

            elapsed = (
                time.perf_counter() - step_start
            )

            remaining_time = dt - elapsed

            if remaining_time > 0:

                time.sleep(remaining_time)

else:

    for step in range(steps):

        simulation_step()

        if (step + 1) % 5000 == 0:

            print(
                f"Progress: "
                f"{(step + 1) / steps * 100:.1f}%"
            )

print("\n========== Simulation Finished ==========")

if len(time_history) == 0:

    raise RuntimeError(
        "No simulation data recorded."
    )


# ==============================
# 12. Convert lists to arrays
# ==============================

times = np.array(time_history)

positions = np.array(q_history)

velocities = np.array(dq_history)

desired_positions = np.array(
    q_desired_history
)

desired_velocities = np.array(
    dq_desired_history
)

errors = np.array(error_history)

torques = np.array(torque_history)

base_positions = np.array(
    base_position_history
)

# NEW: PID arrays
p_torques = np.array(p_torque_history)

i_torques = np.array(i_torque_history)

d_torques = np.array(d_torque_history)

integral_errors = np.array(
    integral_error_history
)


# ==============================
# 13. Performance evaluation
# ==============================

# Joint RMSE
joint_rmse = np.sqrt(
    np.mean(errors ** 2, axis=0)
)

# Joint MAE
joint_mae = np.mean(
    np.abs(errors),
    axis=0
)

# Maximum position error
joint_max_error = np.max(
    np.abs(errors),
    axis=0
)

# Peak control torque
joint_peak_torque = np.max(
    np.abs(torques),
    axis=0
)

# Overall RMSE
overall_rmse = np.sqrt(
    np.mean(errors ** 2)
)

# Overall MAE
overall_mae = np.mean(
    np.abs(errors)
)

# Torque saturation rate
saturation_mask = (
    (torques >= torque_max - 1e-6)
    |
    (torques <= torque_min + 1e-6)
)

joint_saturation_rate = np.mean(
    saturation_mask,
    axis=0
) * 100

# NEW: Last 5 seconds
steady_state_mask = (
    times >= times[-1] - 5.0
)

# NEW: Late-window mean absolute error
joint_steady_error = np.mean(
    np.abs(errors[steady_state_mask]),
    axis=0
)

# NEW: Mean signed position error
joint_mean_bias = np.mean(
    errors[steady_state_mask],
    axis=0
)

# NEW: Mean absolute PID torque components
mean_p_torque = np.mean(
    np.abs(p_torques[steady_state_mask]),
    axis=0
)

mean_i_torque = np.mean(
    np.abs(i_torques[steady_state_mask]),
    axis=0
)

mean_d_torque = np.mean(
    np.abs(d_torques[steady_state_mask]),
    axis=0
)


# ==============================
# 14. Print experimental results
# ==============================

print("\n========== Overall Results ==========")

print(f"Controller: {controller_type}")

print(f"Actual simulation time: {data.time:.3f} s")

print(f"Overall RMSE: {overall_rmse:.6f} rad")

print(f"Overall MAE: {overall_mae:.6f} rad")

print(
    f"Maximum torque: "
    f"{np.max(joint_peak_torque):.6f} Nm"
)

print(
    f"Maximum saturation rate: "
    f"{np.max(joint_saturation_rate):.4f}%"
)

print("\n========== Joint Results ==========")

for j in range(num_joints):

    print(f"\nJoint: {joint_names[j]}")

    print(
        f"  RMSE: "
        f"{joint_rmse[j]:.6f} rad"
    )

    print(
        f"  MAE: "
        f"{joint_mae[j]:.6f} rad"
    )

    print(
        f"  Max error: "
        f"{joint_max_error[j]:.6f} rad"
    )

    print(
        f"  Last 5s MAE: "
        f"{joint_steady_error[j]:.6f} rad"
    )

    print(
        f"  Last 5s mean bias: "
        f"{joint_mean_bias[j]:.6f} rad"
    )

    print(
        f"  Peak torque: "
        f"{joint_peak_torque[j]:.6f} Nm"
    )

    print(
        f"  Saturation rate: "
        f"{joint_saturation_rate[j]:.4f}%"
    )

    print(
        f"  Mean |P torque|: "
        f"{mean_p_torque[j]:.6f} Nm"
    )

    print(
        f"  Mean |I torque|: "
        f"{mean_i_torque[j]:.6f} Nm"
    )

    print(
        f"  Mean |D torque|: "
        f"{mean_d_torque[j]:.6f} Nm"
    )


# ==============================
# 15. Figure 1: Position tracking
# ==============================

fig1, axes1 = plt.subplots(
    4, 3,
    figsize=(16, 12),
    sharex=True
)

for j in range(num_joints):

    ax = axes1.flat[j]

    ax.plot(
        times,
        desired_positions[:, j],
        "--",
        label="Desired"
    )

    ax.plot(
        times,
        positions[:, j],
        label="Actual"
    )

    ax.set_title(joint_names[j])

    ax.set_xlabel("Time (s)")

    ax.set_ylabel("Position (rad)")

    ax.legend()

    ax.grid(True)

fig1.suptitle(
    f"Go2 {controller_type} Position Tracking",
    fontsize=16
)

fig1.tight_layout(
    rect=[0, 0, 1, 0.96]
)


# ==============================
# 16. Figure 2: Control torque
# ==============================

fig2, axes2 = plt.subplots(
    4, 3,
    figsize=(16, 12),
    sharex=True
)

for j in range(num_joints):

    ax = axes2.flat[j]

    ax.plot(
        times,
        torques[:, j],
        label="Control Torque"
    )

    ax.axhline(
        torque_max[j],
        color="red",
        linestyle="--",
        label="Upper Limit"
    )

    ax.axhline(
        torque_min[j],
        color="red",
        linestyle="--",
        label="Lower Limit"
    )

    ax.set_title(joint_names[j])

    ax.set_xlabel("Time (s)")

    ax.set_ylabel("Torque (Nm)")

    ax.legend()

    ax.grid(True)

fig2.suptitle(
    f"Go2 {controller_type} Control Torque",
    fontsize=16
)

fig2.tight_layout(
    rect=[0, 0, 1, 0.96]
)


# ==============================
# 17. Figure 3: Statistics
# ==============================

fig3, axes3 = plt.subplots(
    4, 1,
    figsize=(14, 15)
)

x = np.arange(num_joints)

# RMSE
axes3[0].bar(
    x,
    joint_rmse
)

axes3[0].set_title(
    "Joint RMSE"
)

axes3[0].set_ylabel(
    "RMSE (rad)"
)

# Last 5 seconds MAE
axes3[1].bar(
    x,
    joint_steady_error
)

axes3[1].set_title(
    "Last 5 Seconds Mean Absolute Error"
)

axes3[1].set_ylabel(
    "Error (rad)"
)

# Peak torque
axes3[2].bar(
    x,
    joint_peak_torque
)

axes3[2].set_title(
    "Peak Control Torque"
)

axes3[2].set_ylabel(
    "Torque (Nm)"
)

# Saturation rate
axes3[3].bar(
    x,
    joint_saturation_rate
)

axes3[3].set_title(
    "Torque Saturation Rate"
)

axes3[3].set_ylabel(
    "Saturation (%)"
)

axes3[3].set_ylim(0, 100)

for ax in axes3:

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

fig3.suptitle(
    f"Go2 {controller_type} Statistics",
    fontsize=16
)

fig3.tight_layout(
    rect=[0, 0, 1, 0.97]
)


# ==============================
# 18. Figure 4: Base position
# ==============================

fig4, ax4 = plt.subplots(
    figsize=(10, 6)
)

ax4.plot(
    times,
    base_positions[:, 0],
    label="Base X"
)

ax4.plot(
    times,
    base_positions[:, 1],
    label="Base Y"
)

ax4.plot(
    times,
    base_positions[:, 2],
    label="Base Z"
)

ax4.set_title(
    "Go2 Base Position"
)

ax4.set_xlabel(
    "Time (s)"
)

ax4.set_ylabel(
    "Position (m)"
)

ax4.legend()

ax4.grid(True)

fig4.tight_layout()


# ==============================
# 19. Figure 5: PID decomposition
# NEW
# ==============================

fig5, axes5 = plt.subplots(
    4, 3,
    figsize=(16, 12),
    sharex=True
)

for j in range(num_joints):

    ax = axes5.flat[j]

    ax.plot(
        times,
        p_torques[:, j],
        label="P Torque"
    )

    ax.plot(
        times,
        i_torques[:, j],
        label="I Torque"
    )

    ax.plot(
        times,
        d_torques[:, j],
        label="D Torque"
    )

    ax.plot(
        times,
        torques[:, j],
        "--",
        color="black",
        label="Total Limited Torque"
    )

    ax.set_title(
        joint_names[j]
    )

    ax.set_xlabel(
        "Time (s)"
    )

    ax.set_ylabel(
        "Torque (Nm)"
    )

    ax.legend()

    ax.grid(True)

fig5.suptitle(
    f"Go2 {controller_type} Torque Decomposition",
    fontsize=16
)

fig5.tight_layout(
    rect=[0, 0, 1, 0.96]
)


# ==============================
# 20. Save experimental figures
# ==============================

timestamp = datetime.now().strftime(
    "%Y%m%d_%H%M%S"
)

effective_ki = (
    ki[0]
    if controller_type == "PID"
    else 0.0
)

prefix = (
    f"V6_2_1_{controller_type}"
    f"_{control_mode}"
    f"_Kp{kp[0]}"
    f"_Ki{effective_ki}"
    f"_Kd{kd[0]}"
    f"_Freq{frequency}Hz"
    f"_{timestamp}"
)

figures = {
    "Tracking": fig1,
    "Torque": fig2,
    "Statistics": fig3,
    "Base_Position": fig4,
    "PID_Decomposition": fig5
}

for name, fig in figures.items():

    save_path = (
        current_dir
        / f"{prefix}_{name}.pdf"
    )

    fig.savefig(
        save_path,
        bbox_inches="tight"
    )

    print(f"Saved: {save_path.name}")


# ==============================
# 21. Show all figures
# ==============================

plt.show()