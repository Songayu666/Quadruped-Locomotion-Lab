
import numpy as np
import matplotlib.pyplot as plt

import mujoco
import mujoco.viewer

import time

from pathlib import Path
from datetime import datetime


# ==============================
# 1. File paths
# ==============================
current_dir = Path(__file__).resolve().parent

xml_path = (
    Path(__file__).resolve().parents[3] / "third_party" / "mujoco_menagerie"
    / "unitree_go2"
    / "scene.xml"
)


# ==============================
# 2. Load robot and add constraint
# ==============================
spec = mujoco.MjSpec.from_file(
    str(xml_path)
)

# Fix robot base in the air
spec.worldbody.add_site(
    name="fixed_base_site",
    pos=[0, 0, 0.8]
)

base_body = spec.body("base")

base_body.add_site(
    name="robot_base_site",
    pos=[0, 0, 0]
)

spec.add_equality(
    name="fixed_base",
    type=mujoco.mjtEq.mjEQ_WELD,
    objtype=mujoco.mjtObj.mjOBJ_SITE,
    name1="fixed_base_site",
    name2="robot_base_site"
)

model = spec.compile()

data = mujoco.MjData(model)


# ==============================
# 3. Simulation parameters
# ==============================
model.opt.timestep = 0.001

dt = model.opt.timestep

total_time = 10.0

steps = int(round(total_time / dt))

num_joints = model.nu

show_viewer = True

# "single" or "all"
control_mode = "single"

selected_joint = "FL_thigh_joint"


# ==============================
# 4. Joint mapping
# ==============================
joint_ids = model.actuator_trnid[:, 0]

qpos_ids = model.jnt_qposadr[joint_ids]

qvel_ids = model.jnt_dofadr[joint_ids]

joint_names = [
    mujoco.mj_id2name(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        int(joint_id)
    )
    for joint_id in joint_ids
]

assert num_joints == 12

assert len(np.unique(joint_ids)) == num_joints

assert np.all(
    model.jnt_type[joint_ids]
    == mujoco.mjtJoint.mjJNT_HINGE
)

assert np.allclose(
    model.actuator_gear[:, 0], 1.0
)

assert np.all(
    model.actuator_ctrllimited
)


# ==============================
# 5. Initialize robot
# ==============================
key_id = mujoco.mj_name2id(
    model,
    mujoco.mjtObj.mjOBJ_KEY,
    "home"
)

if key_id < 0:
    raise RuntimeError("Home keyframe not found.")

mujoco.mj_resetDataKeyframe(
    model, data, key_id
)

# Set initial base position
data.qpos[:3] = [0, 0, 0.8]

data.qpos[3:7] = [1, 0, 0, 0]

data.qvel[:] = 0.0

data.ctrl[:] = 0.0

mujoco.mj_forward(model, data)

default_q = data.qpos[qpos_ids].copy()


# ==============================
# 6. PD controller parameters
# ==============================
kp = np.full(num_joints, 30.0)

kd = np.full(num_joints, 2.0)

torque_min = model.actuator_ctrlrange[:, 0].copy()

torque_max = model.actuator_ctrlrange[:, 1].copy()

joint_min = model.jnt_range[joint_ids, 0].copy()

joint_max = model.jnt_range[joint_ids, 1].copy()


# ==============================
# 7. Trajectory parameters
# ==============================
frequency = 0.5

omega = 2 * np.pi * frequency

amplitude = np.zeros(num_joints)

phase = np.zeros(num_joints)

if control_mode == "single":

    selected_id = joint_names.index(
        selected_joint
    )

    amplitude[selected_id] = 0.2

elif control_mode == "all":

    for j, name in enumerate(joint_names):

        if "hip_joint" in name:
            amplitude[j] = 0.1

        elif "thigh_joint" in name:
            amplitude[j] = 0.2

        elif "calf_joint" in name:
            amplitude[j] = 0.3

else:
    raise ValueError("Unknown control mode.")


# Check desired joint limits
if np.any(default_q - amplitude < joint_min):
    raise ValueError("Target below joint limit.")

if np.any(default_q + amplitude > joint_max):
    raise ValueError("Target above joint limit.")


# ==============================
# 8. Data recording
# ==============================
time_history = []

q_history = []
dq_history = []

q_desired_history = []
dq_desired_history = []

torque_history = []
error_history = []

base_position_history = []


# ==============================
# 9. Single simulation step
# ==============================
def simulation_step():

    t = data.time

    # Read current joint states
    q = data.qpos[qpos_ids].copy()

    dq = data.qvel[qvel_ids].copy()

    # Generate desired trajectory
    q_desired = (
        default_q
        + amplitude * np.sin(
            omega * t + phase
        )
    )

    dq_desired = (
        amplitude * omega * np.cos(
            omega * t + phase
        )
    )

    # Calculate tracking errors
    position_error = q_desired - q

    velocity_error = dq_desired - dq

    # Vectorized PD controller
    torque = (
        kp * position_error
        + kd * velocity_error
    )

    # Individual torque limits
    torque = np.clip(
        torque,
        torque_min,
        torque_max
    )

    # Send commands to 12 motors
    data.ctrl[:] = torque

    # Record data
    time_history.append(t)

    q_history.append(q.copy())
    dq_history.append(dq.copy())

    q_desired_history.append(
        q_desired.copy()
    )

    dq_desired_history.append(
        dq_desired.copy()
    )

    torque_history.append(
        torque.copy()
    )

    error_history.append(
        position_error.copy()
    )

    base_position_history.append(
        data.qpos[:3].copy()
    )

    # Advance MuJoCo simulation
    mujoco.mj_step(model, data)


# ==============================
# 10. Run simulation
# ==============================
print("========== Simulation Information ==========")

print(f"Control mode: {control_mode}")
print(f"Number of motors: {num_joints}")
print(f"Control frequency: {1 / dt:.0f} Hz")
print(f"Trajectory frequency: {frequency} Hz")
print(f"Default joint positions: {default_q}")

if show_viewer:

    with mujoco.viewer.launch_passive(
        model, data
    ) as viewer:

        viewer.cam.distance = 2.0
        viewer.cam.azimuth = 135
        viewer.cam.elevation = -15
        viewer.cam.lookat[:] = [0, 0, 0.6]

        wall_start = time.perf_counter()

        for step in range(steps):

            if not viewer.is_running():
                break

            simulation_step()

            # Refresh viewer at 50 Hz
            if step % 20 == 0:
                viewer.sync()

            # Approximate real-time simulation
            target_time = (
                wall_start + (step + 1) * dt
            )

            remaining_time = (
                target_time - time.perf_counter()
            )

            if remaining_time > 0:
                time.sleep(remaining_time)

else:

    for step in range(steps):

        simulation_step()


# ==============================
# 11. Convert data to arrays
# ==============================
if len(time_history) == 0:
    raise RuntimeError("No data recorded.")

times = np.array(time_history)

positions = np.array(q_history)

velocities = np.array(dq_history)

desired_positions = np.array(
    q_desired_history
)

desired_velocities = np.array(
    dq_desired_history
)

torques = np.array(torque_history)

errors = np.array(error_history)

base_positions = np.array(
    base_position_history
)


# ==============================
# 12. Performance evaluation
# ==============================
joint_rmse = np.sqrt(
    np.mean(errors ** 2, axis=0)
)

joint_mae = np.mean(
    np.abs(errors), axis=0
)

joint_max_error = np.max(
    np.abs(errors), axis=0
)

joint_peak_torque = np.max(
    np.abs(torques), axis=0
)

saturation_mask = (
    (torques >= torque_max - 1e-6)
    | (torques <= torque_min + 1e-6)
)

joint_saturation_rate = np.mean(
    saturation_mask,
    axis=0
) * 100

overall_rmse = np.sqrt(
    np.mean(errors ** 2)
)

print("\n========== Tracking Results ==========")

for j in range(num_joints):

    print(
        f"{joint_names[j]:18s} | "
        f"RMSE: {joint_rmse[j]:.5f} rad | "
        f"MAE: {joint_mae[j]:.5f} rad | "
        f"Peak torque: {joint_peak_torque[j]:.3f} Nm | "
        f"Saturation: {joint_saturation_rate[j]:.2f}%"
    )

print(f"\nOverall RMSE: {overall_rmse:.6f} rad")

print(f"Simulation time: {data.time:.3f} s")


# ==============================
# 13. Position tracking figures
# ==============================
fig1, axes1 = plt.subplots(
    4, 3,
    figsize=(16, 12),
    sharex=True
)

for j, ax in enumerate(axes1.flat):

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

    ax.set_ylabel("Position (rad)")

    ax.set_xlabel("Time (s)")

    ax.legend(fontsize=8)

    ax.grid(True)

fig1.suptitle(
    f"V6.2 Go2 Joint Tracking | "
    f"{control_mode} | "
    f"{frequency} Hz"
)

fig1.tight_layout()


# ==============================
# 14. Torque figures
# ==============================
fig2, axes2 = plt.subplots(
    4, 3,
    figsize=(16, 12),
    sharex=True
)

for j, ax in enumerate(axes2.flat):

    ax.plot(
        times,
        torques[:, j],
        label="Control Torque"
    )

    ax.axhline(
        torque_max[j],
        color="red",
        linestyle="--"
    )

    ax.axhline(
        torque_min[j],
        color="red",
        linestyle="--"
    )

    ax.set_title(joint_names[j])

    ax.set_ylabel("Torque (Nm)")

    ax.set_xlabel("Time (s)")

    ax.grid(True)

fig2.suptitle("V6.2 Go2 Joint Torques")

fig2.tight_layout()


# ==============================
# 15. Performance statistics
# ==============================
fig3, axes3 = plt.subplots(
    3, 1,
    figsize=(14, 12)
)

x = np.arange(num_joints)

axes3[0].bar(x, joint_rmse)

axes3[0].set_ylabel("RMSE (rad)")

axes3[0].set_title("Joint Tracking Error")

axes3[1].bar(x, joint_peak_torque)

axes3[1].set_ylabel("Peak Torque (Nm)")

axes3[1].set_title("Peak Control Torque")

axes3[2].bar(x, joint_saturation_rate)

axes3[2].set_ylabel("Saturation (%)")

axes3[2].set_title("Torque Saturation Rate")

for ax in axes3:

    ax.set_xticks(x)

    ax.set_xticklabels(
        joint_names,
        rotation=45,
        ha="right"
    )

    ax.grid(True, axis="y")

fig3.tight_layout()


# ==============================
# 16. Base position figure
# ==============================
fig4, ax4 = plt.subplots(
    figsize=(10, 5)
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

ax4.set_xlabel("Time (s)")

ax4.set_ylabel("Position (m)")

ax4.set_title("Fixed Base Position")

ax4.legend()

ax4.grid(True)

fig4.tight_layout()


# ==============================
# 17. Save results
# ==============================
timestamp = datetime.now().strftime(
    "%Y%m%d_%H%M%S"
)

save_dir = current_dir / "results"

save_dir.mkdir(exist_ok=True)

prefix = (
    f"V6_2_{control_mode}"
    f"_Freq{frequency}Hz"
    f"_{timestamp}"
)

figures = {
    "Tracking": fig1,
    "Torque": fig2,
    "Statistics": fig3,
    "Base_Position": fig4
}

for name, fig in figures.items():

    png_path = save_dir / (
        f"{prefix}_{name}.png"
    )

    pdf_path = save_dir / (
        f"{prefix}_{name}.pdf"
    )

    fig.savefig(
        png_path,
        dpi=300,
        bbox_inches="tight"
    )

    fig.savefig(
        pdf_path,
        bbox_inches="tight"
    )

    print(f"Saved: {pdf_path}")

plt.show()
