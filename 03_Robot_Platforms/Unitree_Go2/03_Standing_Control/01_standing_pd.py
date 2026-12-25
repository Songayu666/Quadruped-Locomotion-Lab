import time
import csv
from pathlib import Path
from datetime import datetime

import numpy as np
import matplotlib.pyplot as plt

import mujoco
import mujoco.viewer


# ==================================================
# 1. Experiment configuration
# ==================================================

dt = 0.001
total_time = 20.0

KP = 40.0
KD = 3.0

show_viewer = True

# Fall detection thresholds
min_base_height = 0.15
max_tilt_angle = np.deg2rad(45.0)

steps = int(round(total_time / dt))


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
    / f"V6_3_1_Standing_{timestamp}"
)

save_dir.mkdir(
    parents=True,
    exist_ok=True
)


# ==================================================
# 3. Load floating-base robot
# ==================================================

# NEW:
# Load the original model directly.
# No weld constraint is added.

model = mujoco.MjModel.from_xml_path(
    str(xml_path)
)

data = mujoco.MjData(model)

model.opt.timestep = dt
model.opt.gravity[:] = [0, 0, -9.81]

num_joints = model.nu

assert num_joints == 12
assert model.nq == 19
assert model.nv == 18

print("========== Model Information ==========")

print("MuJoCo version:", mujoco.__version__)
print("nq =", model.nq)
print("nv =", model.nv)
print("nu =", model.nu)

print(
    f"Robot mass: "
    f"{model.body_mass.sum():.3f} kg"
)

print(f"Control frequency: {1 / dt:.0f} Hz")


# ==================================================
# 4. Joint and actuator mapping
# ==================================================

assert np.all(
    model.actuator_trntype
    == mujoco.mjtTrn.mjTRN_JOINT
)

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
        int(joint_id)
    )
    for joint_id in joint_ids
]

assert len(np.unique(joint_ids)) == num_joints

assert np.all(
    model.jnt_type[joint_ids]
    == mujoco.mjtJoint.mjJNT_HINGE
)

assert np.allclose(
    model.actuator_gear[:, 0], 1.0
)

assert np.all(
    model.actuator_dyntype
    == mujoco.mjtDyn.mjDYN_NONE
)

assert np.all(
    model.actuator_gaintype
    == mujoco.mjtGain.mjGAIN_FIXED
)

assert np.allclose(
    model.actuator_gainprm[:, 0], 1.0
)

assert np.all(
    model.actuator_biastype
    == mujoco.mjtBias.mjBIAS_NONE
)

assert np.all(model.actuator_ctrllimited)

torque_min = model.actuator_ctrlrange[
    :, 0
].copy()

torque_max = model.actuator_ctrlrange[
    :, 1
].copy()

for j, name in enumerate(joint_names):

    print(
        f"{j:2d} {name:22s}"
        f" qpos={qpos_indices[j]}"
        f" qvel={qvel_indices[j]}"
    )


# ==================================================
# 5. Initialize standing pose
# ==================================================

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

    # Fallback initial pose
    data.qpos[:3] = [0.0, 0.0, 0.27]

    data.qpos[3:7] = [
        1.0, 0.0, 0.0, 0.0
    ]

    for j, name in enumerate(joint_names):

        if "hip" in name:
            data.qpos[qpos_indices[j]] = 0.0

        elif "thigh" in name:
            data.qpos[qpos_indices[j]] = 0.9

        elif "calf" in name:
            data.qpos[qpos_indices[j]] = -1.8

# Reset velocities and control inputs
data.qvel[:] = 0.0
data.ctrl[:] = 0.0

data.qfrc_applied[:] = 0.0
data.xfrc_applied[:] = 0.0

mujoco.mj_forward(model, data)

# Desired joint position
q_desired = data.qpos[
    qpos_indices
].copy()

# Desired joint velocity
dq_desired = np.zeros(num_joints)

initial_base_position = data.qpos[:3].copy()

initial_base_height = data.qpos[2]

print("\n========== Initial Standing Pose ==========")

print(
    f"Initial base height: "
    f"{initial_base_height:.4f} m"
)

for j, name in enumerate(joint_names):

    print(
        f"{name:22s}: "
        f"{q_desired[j]:.4f} rad"
    )


# ==================================================
# 6. PD controller parameters
# ==================================================

kp = np.full(num_joints, KP)

kd = np.full(num_joints, KD)


# ==================================================
# 7. Quaternion to Euler angles
# ==================================================

def quaternion_to_euler(quaternion):

    w, x, y, z = quaternion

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


# ==================================================
# 8. Data recording
# ==================================================

time_history = []

q_history = []
dq_history = []

error_history = []

torque_history = []
raw_torque_history = []

base_position_history = []
base_velocity_history = []

base_euler_history = []
contact_history = []

fallen = False
fall_time = None


# ==================================================
# 9. Single simulation step
# ==================================================

def simulation_step():

    global fallen
    global fall_time

    # Current simulation time
    t = data.time

    # Read joint states
    q = data.qpos[
        qpos_indices
    ].copy()

    dq = data.qvel[
        qvel_indices
    ].copy()

    # Joint tracking errors
    position_error = q_desired - q

    velocity_error = dq_desired - dq

    # PD control
    raw_torque = (
        kp * position_error
        + kd * velocity_error
    )

    # Torque limitation
    torque = np.clip(
        raw_torque,
        torque_min,
        torque_max
    )

    # Send commands to motors
    data.ctrl[:] = torque

    # Read floating-base states
    base_position = data.qpos[:3].copy()

    base_quaternion = data.qpos[3:7].copy()

    base_velocity = data.qvel[:3].copy()

    base_euler = quaternion_to_euler(
        base_quaternion
    )

    # Body tilt relative to world vertical
    w, x, y, z = base_quaternion

    tilt_angle = np.arccos(
        np.clip(
            1.0 - 2.0 * (x * x + y * y),
            -1.0,
            1.0
        )
    )

    # Record current states
    time_history.append(t)

    q_history.append(q)
    dq_history.append(dq)

    error_history.append(position_error)

    torque_history.append(torque.copy())

    raw_torque_history.append(
        raw_torque.copy()
    )

    base_position_history.append(
        base_position
    )

    base_velocity_history.append(
        base_velocity
    )

    base_euler_history.append(
        base_euler
    )

    contact_history.append(data.ncon)

    # Fall detection
    if (
        base_position[2] < min_base_height
        or tilt_angle > max_tilt_angle
    ):

        fallen = True
        fall_time = t

        return

    # Advance physics simulation
    mujoco.mj_step(model, data)


# ==================================================
# 10. Run simulation
# ==================================================

print("\n========== Standing Experiment ==========")

print(f"Kp = {KP}")
print(f"Kd = {KD}")
print(f"Duration = {total_time} s")

if show_viewer:

    with mujoco.viewer.launch_passive(
        model, data
    ) as viewer:

        viewer.cam.distance = 2.0
        viewer.cam.azimuth = 135
        viewer.cam.elevation = -20

        viewer.cam.lookat[:] = [
            0.0, 0.0, 0.25
        ]

        for i in range(steps):

            if not viewer.is_running():
                break

            start_time = time.perf_counter()

            simulation_step()

            # Viewer refresh at 50 Hz
            if i % 20 == 0:
                viewer.sync()

            if fallen:
                break

            elapsed_time = (
                time.perf_counter()
                - start_time
            )

            remaining_time = dt - elapsed_time

            if remaining_time > 0:
                time.sleep(remaining_time)

else:

    for i in range(steps):

        simulation_step()

        if fallen:
            break


# ==================================================
# 11. Convert recorded data
# ==================================================

if len(time_history) == 0:

    raise RuntimeError(
        "No simulation data recorded."
    )

times = np.asarray(time_history)

positions = np.asarray(q_history)

velocities = np.asarray(dq_history)

errors = np.asarray(error_history)

torques = np.asarray(torque_history)

raw_torques = np.asarray(raw_torque_history)

base_positions = np.asarray(
    base_position_history
)

base_velocities = np.asarray(
    base_velocity_history
)

base_euler = np.asarray(
    base_euler_history
)

base_euler_deg = np.rad2deg(
    base_euler
)

contacts = np.asarray(contact_history)

# Exclude the first 2 seconds
# for steady-state evaluation

steady_mask = times >= 2.0

if not np.any(steady_mask):
    steady_mask = np.ones(
        len(times),
        dtype=bool
    )


# ==================================================
# 12. Performance evaluation
# ==================================================

joint_rmse = np.sqrt(
    np.mean(errors ** 2, axis=0)
)

overall_rmse = np.sqrt(
    np.mean(errors ** 2)
)

steady_rmse = np.sqrt(
    np.mean(
        errors[steady_mask] ** 2
    )
)

peak_torque = np.max(
    np.abs(torques)
)

saturated = (
    (raw_torques < torque_min)
    | (raw_torques > torque_max)
)

saturation_rate = (
    np.mean(saturated) * 100.0
)

mean_height = np.mean(
    base_positions[steady_mask, 2]
)

height_std = np.std(
    base_positions[steady_mask, 2]
)

max_roll = np.max(
    np.abs(base_euler_deg[:, 0])
)

max_pitch = np.max(
    np.abs(base_euler_deg[:, 1])
)

horizontal_displacement = np.linalg.norm(
    base_positions[:, :2]
    - initial_base_position[:2],
    axis=1
)

max_horizontal_drift = np.max(
    horizontal_displacement
)

completed = (
    not fallen
    and len(times) == steps
)

print("\n========== Standing Results ==========")

if fallen:

    print("Status: FALLEN")

    print(
        f"Fall time: {fall_time:.3f} s"
    )

elif completed:

    print("Status: COMPLETED WITHOUT FALL")

else:

    print("Status: INTERRUPTED")

print(
    f"Simulation time: "
    f"{data.time:.3f} s"
)

print(
    f"Overall RMSE: "
    f"{overall_rmse:.6f} rad"
)

print(
    f"Steady-state RMSE: "
    f"{steady_rmse:.6f} rad"
)

print(
    f"Mean base height: "
    f"{mean_height:.6f} m"
)

print(
    f"Height STD: "
    f"{height_std:.6f} m"
)

print(
    f"Max roll: "
    f"{max_roll:.4f} deg"
)

print(
    f"Max pitch: "
    f"{max_pitch:.4f} deg"
)

print(
    f"Max horizontal drift: "
    f"{max_horizontal_drift:.6f} m"
)

print(
    f"Peak torque: "
    f"{peak_torque:.4f} Nm"
)

print(
    f"Torque saturation rate: "
    f"{saturation_rate:.4f}%"
)

print("\n========== Joint RMSE ==========")

for j, name in enumerate(joint_names):

    print(
        f"{name:22s}: "
        f"{joint_rmse[j]:.6f} rad"
    )


# ==================================================
# 13. Save experiment statistics
# ==================================================

with open(
    save_dir / "standing_summary.csv",
    "w",
    newline="",
    encoding="utf-8-sig"
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "Metric", "Value"
    ])

    writer.writerows([
        ["KP", KP],
        ["KD", KD],
        ["Completed", completed],
        ["Fallen", fallen],
        ["Fall_Time_s", fall_time],
        ["Simulation_Time_s", data.time],
        ["Overall_RMSE_rad", overall_rmse],
        ["Steady_RMSE_rad", steady_rmse],
        ["Mean_Height_m", mean_height],
        ["Height_STD_m", height_std],
        ["Max_Roll_deg", max_roll],
        ["Max_Pitch_deg", max_pitch],
        ["Max_Drift_m", max_horizontal_drift],
        ["Peak_Torque_Nm", peak_torque],
        ["Saturation_Rate_pct", saturation_rate]
    ])


# ==================================================
# 14. Save raw simulation data
# ==================================================

np.savez_compressed(
    save_dir / "standing_data.npz",

    time=times,

    joint_names=np.array(joint_names),

    q=positions,
    dq=velocities,

    q_desired=q_desired,

    error=errors,

    torque=torques,
    raw_torque=raw_torques,

    base_position=base_positions,
    base_velocity=base_velocities,

    base_euler_deg=base_euler_deg,

    contacts=contacts
)


# ==================================================
# 15. Plot joint position tracking
# ==================================================

fig, axes = plt.subplots(
    4, 3,
    figsize=(15, 10),
    sharex=True
)

for j, ax in enumerate(axes.flat):

    ax.plot(
        times,
        positions[:, j],
        label="Actual"
    )

    ax.axhline(
        q_desired[j],
        color="red",
        linestyle="--",
        label="Desired"
    )

    ax.set_title(joint_names[j])

    ax.set_ylabel("Position (rad)")
    ax.set_xlabel("Time (s)")

    ax.grid(True)
    ax.legend(fontsize=8)

fig.suptitle(
    "Go2 Standing: Joint Position Tracking"
)

fig.tight_layout()

fig.savefig(
    save_dir / "01_Joint_Tracking.pdf"
)


# ==================================================
# 16. Plot joint errors
# ==================================================

fig, axes = plt.subplots(
    4, 3,
    figsize=(15, 10),
    sharex=True
)

for j, ax in enumerate(axes.flat):

    ax.plot(
        times,
        errors[:, j]
    )

    ax.axhline(
        0,
        color="black",
        linestyle="--"
    )

    ax.set_title(joint_names[j])

    ax.set_ylabel("Error (rad)")
    ax.set_xlabel("Time (s)")

    ax.grid(True)

fig.suptitle(
    "Go2 Standing: Joint Position Error"
)

fig.tight_layout()

fig.savefig(
    save_dir / "02_Joint_Error.pdf"
)


# ==================================================
# 17. Plot control torque
# ==================================================

fig, axes = plt.subplots(
    4, 3,
    figsize=(15, 10),
    sharex=True
)

for j, ax in enumerate(axes.flat):

    ax.plot(
        times,
        torques[:, j]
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

fig.suptitle(
    "Go2 Standing: Control Torque"
)

fig.tight_layout()

fig.savefig(
    save_dir / "03_Control_Torque.pdf"
)


# ==================================================
# 18. Plot base position
# ==================================================

fig, axes = plt.subplots(
    3, 1,
    figsize=(12, 8),
    sharex=True
)

labels = [
    "Base X",
    "Base Y",
    "Base Z"
]

for j, ax in enumerate(axes):

    ax.plot(
        times,
        base_positions[:, j]
    )

    ax.axhline(
        initial_base_position[j],
        color="red",
        linestyle="--",
        label="Initial Position"
    )

    ax.set_title(labels[j])
    ax.set_ylabel("Position (m)")

    ax.grid(True)
    ax.legend()

axes[-1].set_xlabel("Time (s)")

fig.suptitle(
    "Floating Base Position"
)

fig.tight_layout()

fig.savefig(
    save_dir / "04_Base_Position.pdf"
)


# ==================================================
# 19. Plot base orientation
# ==================================================

fig, axes = plt.subplots(
    3, 1,
    figsize=(12, 8),
    sharex=True
)

labels = [
    "Roll",
    "Pitch",
    "Yaw"
]

for j, ax in enumerate(axes):

    ax.plot(
        times,
        base_euler_deg[:, j]
    )

    ax.axhline(
        0,
        color="black",
        linestyle="--"
    )

    ax.set_title(labels[j])
    ax.set_ylabel("Angle (deg)")

    ax.grid(True)

axes[-1].set_xlabel("Time (s)")

fig.suptitle(
    "Floating Base Orientation"
)

fig.tight_layout()

fig.savefig(
    save_dir / "05_Base_Orientation.pdf"
)


# ==================================================
# 20. Plot contact count
# ==================================================

fig, ax = plt.subplots(
    figsize=(12, 4)
)

ax.plot(
    times,
    contacts
)

ax.set_title(
    "Number of MuJoCo Contact Points"
)

ax.set_xlabel("Time (s)")
ax.set_ylabel("Contact Count")

ax.grid(True)

fig.tight_layout()

fig.savefig(
    save_dir / "06_Contact_Count.pdf"
)


# ==================================================
# 21. Plot standing statistics
# ==================================================

fig, axes = plt.subplots(
    2, 1,
    figsize=(13, 8)
)

axes[0].bar(
    joint_names,
    joint_rmse
)

axes[0].set_title(
    "Joint Position RMSE"
)

axes[0].set_ylabel("RMSE (rad)")

axes[0].tick_params(
    axis="x",
    rotation=45
)

axes[0].grid(
    True,
    axis="y"
)

axes[1].plot(
    times,
    horizontal_displacement
)

axes[1].set_title(
    "Horizontal Base Displacement"
)

axes[1].set_xlabel("Time (s)")
axes[1].set_ylabel("Displacement (m)")

axes[1].grid(True)

fig.tight_layout()

fig.savefig(
    save_dir / "07_Standing_Statistics.pdf"
)

print(
    f"\nResults saved to:\n{save_dir}"
)

plt.show()