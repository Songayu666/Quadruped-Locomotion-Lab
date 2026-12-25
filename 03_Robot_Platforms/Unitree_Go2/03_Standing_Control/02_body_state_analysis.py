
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
    raise FileNotFoundError(xml_path)

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

save_dir = (
    current_dir
    / "results"
    / f"V6_3_2_Body_State_{timestamp}"
)

save_dir.mkdir(parents=True, exist_ok=True)


# ==================================================
# 3. Load robot model
# ==================================================

model = mujoco.MjModel.from_xml_path(str(xml_path))
data = mujoco.MjData(model)

model.opt.timestep = dt
model.opt.gravity[:] = [0.0, 0.0, -9.81]

assert model.nq == 19
assert model.nv == 18
assert model.nu == 12

num_joints = model.nu

print("========== Model Information ==========")
print("MuJoCo version:", mujoco.__version__)
print("nq =", model.nq)
print("nv =", model.nv)
print("nu =", model.nu)
print(f"Robot mass: {model.body_mass.sum():.4f} kg")


# ==================================================
# 4. Joint and actuator mapping
# ==================================================

assert np.all(
    model.actuator_trntype
    == mujoco.mjtTrn.mjTRN_JOINT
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

assert len(np.unique(joint_ids)) == num_joints

assert np.all(
    model.jnt_type[joint_ids]
    == mujoco.mjtJoint.mjJNT_HINGE
)

assert np.allclose(model.actuator_gear[:, 0], 1.0)

assert np.all(
    model.actuator_dyntype
    == mujoco.mjtDyn.mjDYN_NONE
)

assert np.all(
    model.actuator_gaintype
    == mujoco.mjtGain.mjGAIN_FIXED
)

assert np.allclose(model.actuator_gainprm[:, 0], 1.0)

assert np.all(
    model.actuator_biastype
    == mujoco.mjtBias.mjBIAS_NONE
)

assert np.all(model.actuator_ctrllimited)

torque_min = model.actuator_ctrlrange[:, 0].copy()
torque_max = model.actuator_ctrlrange[:, 1].copy()


# ==================================================
# 5. Find floating-base body
# ==================================================

free_joint_ids = np.flatnonzero(
    model.jnt_type == mujoco.mjtJoint.mjJNT_FREE
)

assert len(free_joint_ids) == 1

free_joint_id = int(free_joint_ids[0])

base_body_id = int(
    model.jnt_bodyid[free_joint_id]
)

base_qpos_adr = int(
    model.jnt_qposadr[free_joint_id]
)

base_qvel_adr = int(
    model.jnt_dofadr[free_joint_id]
)

base_name = mujoco.mj_id2name(
    model,
    mujoco.mjtObj.mjOBJ_BODY,
    base_body_id
)

print("\n========== Floating Base ==========")
print("Base body name:", base_name)
print("Base body ID:", base_body_id)
print("Base qpos address:", base_qpos_adr)
print("Base qvel address:", base_qvel_adr)


# ==================================================
# 6. Initialize standing pose
# ==================================================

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

    data.qpos[
        base_qpos_adr:base_qpos_adr + 3
    ] = [0.0, 0.0, 0.27]

    data.qpos[
        base_qpos_adr + 3:base_qpos_adr + 7
    ] = [1.0, 0.0, 0.0, 0.0]

    for j, name in enumerate(joint_names):

        if "hip" in name:
            data.qpos[qpos_indices[j]] = 0.0

        elif "thigh" in name:
            data.qpos[qpos_indices[j]] = 0.9

        elif "calf" in name:
            data.qpos[qpos_indices[j]] = -1.8

data.qvel[:] = 0.0
data.ctrl[:] = 0.0

data.qfrc_applied[:] = 0.0
data.xfrc_applied[:] = 0.0

mujoco.mj_forward(model, data)

q_desired = data.qpos[qpos_indices].copy()
dq_desired = np.zeros(num_joints)

kp = np.full(num_joints, KP)
kd = np.full(num_joints, KD)

initial_base_position = data.qpos[
    base_qpos_adr:base_qpos_adr + 3
].copy()


# ==================================================
# 7. Quaternion to Euler angles
# ==================================================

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


# ==================================================
# 8. Quaternion to rotation matrix
# ==================================================

def quaternion_to_rotation_matrix(quaternion):

    matrix = np.zeros(9)

    mujoco.mju_quat2Mat(
        matrix,
        quaternion
    )

    return matrix.reshape(3, 3)


# ==================================================
# 9. Rotation convention self-test
# ==================================================

test_quaternion = np.array([
    np.cos(np.pi / 4),
    0.0,
    0.0,
    np.sin(np.pi / 4)
])

test_rotation = quaternion_to_rotation_matrix(
    test_quaternion
)

test_body_velocity = np.array([1.0, 0.0, 0.0])

test_world_velocity = (
    test_rotation @ test_body_velocity
)

assert np.allclose(
    test_world_velocity,
    [0.0, 1.0, 0.0],
    atol=1e-10
)

print("\n========== Rotation Self-test ==========")
print("Yaw 90 degrees")
print("Body velocity:", test_body_velocity)
print("World velocity:", test_world_velocity)
print("Rotation self-test: PASSED")


# ==================================================
# 10. Body state observation
# ==================================================

def get_body_state():

    # ------------------------------
    # Base position and quaternion
    # ------------------------------

    position = data.qpos[
        base_qpos_adr:base_qpos_adr + 3
    ].copy()

    quaternion = data.qpos[
        base_qpos_adr + 3:base_qpos_adr + 7
    ].copy()

    euler = quaternion_to_euler(quaternion)

    R_WB = quaternion_to_rotation_matrix(
        quaternion
    )

    # ------------------------------
    # Linear velocity
    # ------------------------------

    linear_velocity_world = data.qvel[
        base_qvel_adr:base_qvel_adr + 3
    ].copy()

    linear_velocity_body = (
        R_WB.T @ linear_velocity_world
    )

    # ------------------------------
    # Angular velocity
    # ------------------------------

    angular_velocity_body = data.qvel[
        base_qvel_adr + 3:base_qvel_adr + 6
    ].copy()

    angular_velocity_world = (
        R_WB @ angular_velocity_body
    )

    # ------------------------------
    # Projected gravity
    # ------------------------------

    gravity_world = model.opt.gravity.copy()

    gravity_world /= np.linalg.norm(
        gravity_world
    )

    projected_gravity = (
        R_WB.T @ gravity_world
    )

    # ------------------------------
    # Center of mass
    # ------------------------------

    com_position = data.subtree_com[
        base_body_id
    ].copy()

    com_relative_world = (
        com_position - position
    )

    com_relative_body = (
        R_WB.T @ com_relative_world
    )

    # ------------------------------
    # Numerical consistency checks
    # ------------------------------

    quaternion_norm_error = abs(
        np.linalg.norm(quaternion) - 1.0
    )

    orthogonality_error = np.linalg.norm(
        R_WB.T @ R_WB - np.eye(3)
    )

    determinant_error = abs(
        np.linalg.det(R_WB) - 1.0
    )

    gravity_norm_error = abs(
        np.linalg.norm(projected_gravity) - 1.0
    )

    reconstructed_velocity = (
        R_WB @ linear_velocity_body
    )

    velocity_transform_error = np.linalg.norm(
        reconstructed_velocity
        - linear_velocity_world
    )

    # Compare quaternion rotation with MuJoCo xmat
    rotation_reference = data.xmat[
        base_body_id
    ].reshape(3, 3)

    rotation_reference_error = np.linalg.norm(
        R_WB - rotation_reference
    )

    # Angle between body Z and world Z
    tilt_angle = np.arccos(
        np.clip(R_WB[2, 2], -1.0, 1.0)
    )

    return {
        "position": position,
        "quaternion": quaternion,
        "euler_deg": np.rad2deg(euler),
        "rotation_matrix": R_WB,

        "linear_velocity_world":
            linear_velocity_world,

        "linear_velocity_body":
            linear_velocity_body,

        "angular_velocity_world":
            angular_velocity_world,

        "angular_velocity_body":
            angular_velocity_body,

        "projected_gravity":
            projected_gravity,

        "com_position":
            com_position,

        "com_relative_body":
            com_relative_body,

        "tilt_angle_deg":
            np.rad2deg(tilt_angle),

        "quaternion_norm_error":
            quaternion_norm_error,

        "orthogonality_error":
            orthogonality_error,

        "determinant_error":
            determinant_error,

        "gravity_norm_error":
            gravity_norm_error,

        "velocity_transform_error":
            velocity_transform_error,

        "rotation_reference_error":
            rotation_reference_error
    }


# ==================================================
# 11. Initial body state
# ==================================================

initial_state = get_body_state()

print("\n========== Initial Body State ==========")

for key in [
    "position",
    "quaternion",
    "euler_deg",
    "rotation_matrix",
    "projected_gravity",
    "com_position",
    "com_relative_body"
]:

    print(f"{key}:\n{initial_state[key]}")


# ==================================================
# 12. Data recording
# ==================================================

history = {}

fallen = False
fall_time = None


def record(key, value):

    if key not in history:
        history[key] = []

    history[key].append(
        np.array(value, copy=True)
    )


# ==================================================
# 13. Single simulation step
# ==================================================

def simulation_step():

    global fallen
    global fall_time

    # Refresh derived quantities so that qpos,
    # xmat and subtree_com refer to the same state.
    mujoco.mj_forward(model, data)

    t = data.time

    q = data.qpos[qpos_indices].copy()
    dq = data.qvel[qvel_indices].copy()

    position_error = q_desired - q
    velocity_error = dq_desired - dq

    # Original PD controller
    raw_torque = (
        kp * position_error
        + kd * velocity_error
    )

    torque = np.clip(
        raw_torque,
        torque_min,
        torque_max
    )

    data.ctrl[:] = torque

    # New body state observation
    state = get_body_state()

    record("time", t)
    record("q", q)
    record("dq", dq)
    record("error", position_error)
    record("torque", torque)
    record("raw_torque", raw_torque)
    record("contacts", data.ncon)

    for key, value in state.items():
        record(key, value)

    # Fall detection
    if (
        state["position"][2] < min_base_height
        or state["tilt_angle_deg"]
        > np.rad2deg(max_tilt_angle)
    ):

        fallen = True
        fall_time = t
        return

    mujoco.mj_step(model, data)


# ==================================================
# 14. Run simulation
# ==================================================

print("\n========== Simulation Started ==========")

if show_viewer:

    with mujoco.viewer.launch_passive(
        model, data
    ) as viewer:

        viewer.cam.distance = 2.0
        viewer.cam.azimuth = 135
        viewer.cam.elevation = -20
        viewer.cam.lookat[:] = [0.0, 0.0, 0.25]

        for i in range(steps):

            if not viewer.is_running():
                break

            start_time = time.perf_counter()

            simulation_step()

            if i % 20 == 0:
                viewer.sync()

            if fallen:
                break

            elapsed = (
                time.perf_counter() - start_time
            )

            remaining = dt - elapsed

            if remaining > 0:
                time.sleep(remaining)

else:

    for i in range(steps):

        simulation_step()

        if fallen:
            break


# ==================================================
# 15. Convert recorded data
# ==================================================

if not history:
    raise RuntimeError("No simulation data recorded.")

results = {
    key: np.asarray(value)
    for key, value in history.items()
}

times = results["time"]

steady_mask = times >= 2.0

if not np.any(steady_mask):
    steady_mask = np.ones(len(times), dtype=bool)

completed = (
    not fallen
    and len(times) == steps
)

base_positions = results["position"]
base_euler = results["euler_deg"]

linear_world = results["linear_velocity_world"]
linear_body = results["linear_velocity_body"]

angular_world = results["angular_velocity_world"]
angular_body = results["angular_velocity_body"]

projected_gravity = results["projected_gravity"]

com_positions = results["com_position"]

horizontal_displacement = np.linalg.norm(
    base_positions[:, :2]
    - initial_base_position[:2],
    axis=1
)


# ==================================================
# 16. Performance evaluation
# ==================================================

overall_rmse = np.sqrt(
    np.mean(results["error"] ** 2)
)

steady_rmse = np.sqrt(
    np.mean(
        results["error"][steady_mask] ** 2
    )
)

peak_torque = np.max(
    np.abs(results["torque"])
)

saturation_rate = 100.0 * np.mean(
    (results["raw_torque"] < torque_min)
    | (results["raw_torque"] > torque_max)
)

mean_height = np.mean(
    base_positions[steady_mask, 2]
)

height_std = np.std(
    base_positions[steady_mask, 2]
)

linear_speed = np.linalg.norm(
    linear_body, axis=1
)

angular_speed = np.linalg.norm(
    angular_body, axis=1
)

summary = {
    "KP": KP,
    "KD": KD,
    "Completed": completed,
    "Fallen": fallen,
    "Fall_Time_s": fall_time,
    "Simulation_Time_s": data.time,

    "Overall_RMSE_rad": overall_rmse,
    "Steady_RMSE_rad": steady_rmse,

    "Mean_Height_m": mean_height,
    "Height_STD_m": height_std,

    "Final_Height_m": base_positions[-1, 2],

    "Max_Roll_deg":
        np.max(np.abs(base_euler[:, 0])),

    "Max_Pitch_deg":
        np.max(np.abs(base_euler[:, 1])),

    "Max_Yaw_deg":
        np.max(np.abs(base_euler[:, 2])),

    "Max_Drift_m":
        np.max(horizontal_displacement),

    "Peak_Torque_Nm":
        peak_torque,

    "Saturation_Rate_pct":
        saturation_rate,

    "Peak_Linear_Speed_m_s":
        np.max(linear_speed),

    "Steady_Linear_Speed_m_s":
        np.mean(linear_speed[steady_mask]),

    "Peak_Angular_Speed_rad_s":
        np.max(angular_speed),

    "Steady_Angular_Speed_rad_s":
        np.mean(angular_speed[steady_mask]),

    "Final_Gravity_X":
        projected_gravity[-1, 0],

    "Final_Gravity_Y":
        projected_gravity[-1, 1],

    "Final_Gravity_Z":
        projected_gravity[-1, 2],

    "Final_CoM_X_m":
        com_positions[-1, 0],

    "Final_CoM_Y_m":
        com_positions[-1, 1],

    "Final_CoM_Z_m":
        com_positions[-1, 2]
}

print("\n========== Standing Results ==========")

for key, value in summary.items():

    if isinstance(value, (float, np.floating)):
        print(f"{key}: {value:.8f}")

    else:
        print(f"{key}: {value}")


# ==================================================
# 17. Numerical validation
# ==================================================

validation_keys = [
    "quaternion_norm_error",
    "orthogonality_error",
    "determinant_error",
    "gravity_norm_error",
    "velocity_transform_error",
    "rotation_reference_error"
]

print("\n========== Numerical Validation ==========")

for key in validation_keys:

    max_error = np.max(results[key])

    summary[f"Max_{key}"] = max_error

    status = (
        "PASS"
        if max_error < 1e-8
        else "CHECK"
    )

    print(
        f"{key:30s}: "
        f"{max_error:.3e} [{status}]"
    )


# ==================================================
# 18. Final body state
# ==================================================

print("\n========== Final Body State ==========")

for key in [
    "position",
    "quaternion",
    "euler_deg",
    "rotation_matrix",
    "linear_velocity_world",
    "linear_velocity_body",
    "angular_velocity_world",
    "angular_velocity_body",
    "projected_gravity",
    "com_position",
    "com_relative_body"
]:

    print(f"{key}:\n{results[key][-1]}")


# ==================================================
# 19. Save numerical results
# ==================================================

with open(
    save_dir / "body_state_summary.csv",
    "w",
    newline="",
    encoding="utf-8-sig"
) as file:

    writer = csv.writer(file)
    writer.writerow(["Metric", "Value"])

    writer.writerows(summary.items())

np.savez_compressed(
    save_dir / "body_state_data.npz",
    joint_names=np.array(joint_names),
    q_desired=q_desired,
    **results
)


# ==================================================
# 20. Plot helper
# ==================================================

def plot_components(
    values,
    labels,
    unit,
    title,
    filename,
    reference=None
):

    n = values.shape[1]

    fig, axes = plt.subplots(
        n, 1,
        figsize=(12, 2.5 * n),
        sharex=True
    )

    axes = np.atleast_1d(axes)

    for j, ax in enumerate(axes):

        ax.plot(
            times,
            values[:, j],
            label="Actual"
        )

        if reference is not None:

            ax.axhline(
                reference[j],
                color="red",
                linestyle="--",
                label="Reference"
            )

            ax.legend()

        ax.set_title(labels[j])
        ax.set_ylabel(unit)
        ax.grid(True)

    axes[-1].set_xlabel("Time (s)")

    fig.suptitle(title)
    fig.tight_layout()

    fig.savefig(save_dir / filename)


# ==================================================
# 21. Plot base position
# ==================================================

plot_components(
    base_positions,
    ["Base X", "Base Y", "Base Z"],
    "Position (m)",
    "Floating Base Position",
    "01_Base_Position.pdf",
    reference=initial_base_position
)


# ==================================================
# 22. Plot Euler angles
# ==================================================

plot_components(
    base_euler,
    ["Roll", "Pitch", "Yaw"],
    "Angle (deg)",
    "Floating Base Orientation",
    "02_Euler_Angles.pdf",
    reference=[0, 0, 0]
)


# ==================================================
# 23. Plot quaternion
# ==================================================

plot_components(
    results["quaternion"],
    ["Quaternion W", "Quaternion X",
     "Quaternion Y", "Quaternion Z"],
    "Value",
    "Base Quaternion",
    "03_Quaternion.pdf",
    reference=[1, 0, 0, 0]
)


# ==================================================
# 24. Plot world/body linear velocity
# ==================================================

fig, axes = plt.subplots(
    3, 1,
    figsize=(12, 8),
    sharex=True
)

for j, ax in enumerate(axes):

    ax.plot(
        times,
        linear_world[:, j],
        label="World Frame"
    )

    ax.plot(
        times,
        linear_body[:, j],
        linestyle="--",
        label="Body Frame"
    )

    ax.set_title(["Vx", "Vy", "Vz"][j])
    ax.set_ylabel("Velocity (m/s)")
    ax.grid(True)
    ax.legend()

axes[-1].set_xlabel("Time (s)")

fig.suptitle("World vs Body Linear Velocity")
fig.tight_layout()

fig.savefig(
    save_dir / "04_Linear_Velocity.pdf"
)


# ==================================================
# 25. Plot world/body angular velocity
# ==================================================

fig, axes = plt.subplots(
    3, 1,
    figsize=(12, 8),
    sharex=True
)

for j, ax in enumerate(axes):

    ax.plot(
        times,
        angular_world[:, j],
        label="World Frame"
    )

    ax.plot(
        times,
        angular_body[:, j],
        linestyle="--",
        label="Body Frame"
    )

    ax.set_title(["Wx", "Wy", "Wz"][j])
    ax.set_ylabel("Angular Velocity (rad/s)")
    ax.grid(True)
    ax.legend()

axes[-1].set_xlabel("Time (s)")

fig.suptitle("World vs Body Angular Velocity")
fig.tight_layout()

fig.savefig(
    save_dir / "05_Angular_Velocity.pdf"
)


# ==================================================
# 26. Plot projected gravity
# ==================================================

plot_components(
    projected_gravity,
    ["Gravity X", "Gravity Y", "Gravity Z"],
    "Normalized Gravity",
    "Projected Gravity in Body Frame",
    "06_Projected_Gravity.pdf",
    reference=[0, 0, -1]
)


# ==================================================
# 27. Plot rotation matrix
# ==================================================

fig, axes = plt.subplots(
    3, 3,
    figsize=(13, 9),
    sharex=True
)

rotation_matrices = results["rotation_matrix"]

for i in range(3):

    for j in range(3):

        ax = axes[i, j]

        ax.plot(
            times,
            rotation_matrices[:, i, j]
        )

        ax.axhline(
            float(i == j),
            color="red",
            linestyle="--"
        )

        ax.set_title(f"R[{i}, {j}]")
        ax.set_xlabel("Time (s)")
        ax.grid(True)

fig.suptitle("Body-to-World Rotation Matrix")
fig.tight_layout()

fig.savefig(
    save_dir / "07_Rotation_Matrix.pdf"
)


# ==================================================
# 28. Plot center of mass
# ==================================================

fig, axes = plt.subplots(
    3, 1,
    figsize=(12, 8),
    sharex=True
)

for j, ax in enumerate(axes):

    ax.plot(
        times,
        base_positions[:, j],
        label="Base Position"
    )

    ax.plot(
        times,
        com_positions[:, j],
        linestyle="--",
        label="Center of Mass"
    )

    ax.set_title(["X", "Y", "Z"][j])
    ax.set_ylabel("Position (m)")
    ax.grid(True)
    ax.legend()

axes[-1].set_xlabel("Time (s)")

fig.suptitle("Base Position vs Center of Mass")
fig.tight_layout()

fig.savefig(
    save_dir / "08_Center_of_Mass.pdf"
)


# ==================================================
# 29. Plot relative center of mass
# ==================================================

plot_components(
    results["com_relative_body"],
    ["CoM Relative X",
     "CoM Relative Y",
     "CoM Relative Z"],
    "Position (m)",
    "Center of Mass Relative to Body Frame",
    "09_Relative_CoM.pdf"
)


# ==================================================
# 30. Plot numerical validation
# ==================================================

fig, axes = plt.subplots(
    3, 2,
    figsize=(14, 10),
    sharex=True
)

for ax, key in zip(
    axes.flat,
    validation_keys
):

    ax.semilogy(
        times,
        np.maximum(results[key], 1e-18)
    )

    ax.axhline(
        1e-8,
        color="red",
        linestyle="--",
        label="Tolerance"
    )

    ax.set_title(key.replace("_", " "))
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Numerical Error")
    ax.grid(True)
    ax.legend()

fig.suptitle("Body State Numerical Validation")
fig.tight_layout()

fig.savefig(
    save_dir / "10_Numerical_Validation.pdf"
)


# ==================================================
# 31. Plot body motion statistics
# ==================================================

fig, axes = plt.subplots(
    3, 1,
    figsize=(12, 9),
    sharex=True
)

axes[0].plot(times, linear_speed)
axes[0].set_title("Base Linear Speed")
axes[0].set_ylabel("Speed (m/s)")

axes[1].plot(times, angular_speed)
axes[1].set_title("Base Angular Speed")
axes[1].set_ylabel("Speed (rad/s)")

axes[2].plot(
    times,
    results["tilt_angle_deg"]
)

axes[2].set_title("Body Tilt Angle")
axes[2].set_ylabel("Angle (deg)")

for ax in axes:
    ax.grid(True)

axes[-1].set_xlabel("Time (s)")

fig.tight_layout()

fig.savefig(
    save_dir / "11_Body_Motion_Statistics.pdf"
)

print(f"\nResults saved to:\n{save_dir}")

plt.show()
