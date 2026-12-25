
import numpy as np
import mujoco

from pathlib import Path


# ==============================
# 1. Load robot
# ==============================
current_dir = Path(__file__).resolve().parent

xml_path = (
    Path(__file__).resolve().parents[3] / "third_party" / "mujoco_menagerie"
    / "unitree_go2"
    / "scene.xml"
)

model = mujoco.MjModel.from_xml_path(
    str(xml_path)
)

data = mujoco.MjData(model)

key_id = mujoco.mj_name2id(
    model,
    mujoco.mjtObj.mjOBJ_KEY,
    "home"
)

if key_id >= 0:
    mujoco.mj_resetDataKeyframe(
        model, data, key_id
    )

data.ctrl[:] = 0.0

mujoco.mj_forward(model, data)


# ==============================
# 2. Basic information
# ==============================
print("\n========== Basic Information ==========")

print(f"nq: {model.nq}")
print(f"nv: {model.nv}")
print(f"nu: {model.nu}")
print(f"Mass: {model.body_mass.sum():.3f} kg")


# ==============================
# 3. Joint information
# ==============================
print("\n========== Joint Information ==========")

for joint_id in range(model.njnt):

    joint_name = mujoco.mj_id2name(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        joint_id
    )

    qpos_id = model.jnt_qposadr[joint_id]

    qvel_id = model.jnt_dofadr[joint_id]

    joint_range = model.jnt_range[joint_id]

    print(
        f"Joint ID: {joint_id:2d} | "
        f"Name: {str(joint_name):18s} | "
        f"qpos ID: {qpos_id:2d} | "
        f"qvel ID: {qvel_id:2d} | "
        f"Range: {joint_range}"
    )


# ==============================
# 4. Actuator information
# ==============================
print("\n========== Actuator Information ==========")

for actuator_id in range(model.nu):

    actuator_name = mujoco.mj_id2name(
        model,
        mujoco.mjtObj.mjOBJ_ACTUATOR,
        actuator_id
    )

    joint_id = model.actuator_trnid[
        actuator_id, 0
    ]

    joint_name = mujoco.mj_id2name(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        joint_id
    )

    ctrl_range = model.actuator_ctrlrange[
        actuator_id
    ]

    print(
        f"Motor ID: {actuator_id:2d} | "
        f"Motor: {actuator_name:12s} | "
        f"Joint: {joint_name:18s} | "
        f"Control range: {ctrl_range}"
    )


# ==============================
# 5. Robot base states
# ==============================
base_position = data.qpos[:3].copy()

base_quaternion = data.qpos[3:7].copy()

base_linear_velocity = data.qvel[:3].copy()

base_angular_velocity = data.qvel[3:6].copy()

print("\n========== Base States ==========")

print("Base position:", base_position)

print("Base quaternion:", base_quaternion)

print("Base linear velocity:", base_linear_velocity)

print("Base angular velocity:", base_angular_velocity)


# ==============================
# 6. Read motor joint states
# ==============================
joint_ids = model.actuator_trnid[:, 0]

qpos_ids = model.jnt_qposadr[joint_ids]

qvel_ids = model.jnt_dofadr[joint_ids]

joint_positions = data.qpos[qpos_ids].copy()

joint_velocities = data.qvel[qvel_ids].copy()

print("\n========== Motor Joint States ==========")

print("Joint IDs:", joint_ids)

print("qpos IDs:", qpos_ids)

print("qvel IDs:", qvel_ids)

print("Joint positions:", joint_positions)

print("Joint velocities:", joint_velocities)

print(
    "Joint positions (degree):",
    np.rad2deg(joint_positions)
)
