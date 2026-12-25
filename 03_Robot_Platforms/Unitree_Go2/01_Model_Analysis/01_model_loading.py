
import mujoco
import mujoco.viewer

from pathlib import Path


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
# 2. Load robot model
# ==============================
model = mujoco.MjModel.from_xml_path(
    str(xml_path)
)

data = mujoco.MjData(model)


# ==============================
# 3. Initialize robot pose
# ==============================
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
# 4. Model information
# ==============================
print("========== Robot Information ==========")

print(f"nq: {model.nq}")
print(f"nv: {model.nv}")
print(f"nu: {model.nu}")

print(f"Number of bodies: {model.nbody}")
print(f"Number of joints: {model.njnt}")

print(f"Robot mass: {model.body_mass.sum():.3f} kg")

print(f"Timestep: {model.opt.timestep} s")

print(f"qpos: {data.qpos}")
print(f"qvel: {data.qvel}")


# ==============================
# 5. Launch MuJoCo viewer
# ==============================
mujoco.viewer.launch(model, data)
