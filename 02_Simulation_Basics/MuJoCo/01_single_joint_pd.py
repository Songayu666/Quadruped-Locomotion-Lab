import numpy as np
import matplotlib.pyplot as plt
import mujoco
import mujoco.viewer
import time

from pathlib import Path


# ==============================
# 1. File paths
# ==============================
current_dir = Path(__file__).resolve().parent

xml_path = current_dir / "single_joint.xml"


# ==============================
# 2. Load MuJoCo model
# ==============================
model = mujoco.MjModel.from_xml_path(
    str(xml_path)
)

data = mujoco.MjData(model)


# ==============================
# 3. Simulation parameters
# ==============================
dt = model.opt.timestep

total_time = 50.0

steps = int(round(total_time / dt))

torque_limit = 30.0

# True: show robot simulation
# False: run without visualization
show_viewer = True


# ==============================
# 4. PD controller parameters
# ==============================
kp = 20.0
kd = 2.0

# ==============================
# 5. Initial states
# ==============================
data.qpos[0] = 0.0
data.qvel[0] = 0.0

mujoco.mj_forward(model, data)


# ==============================
# 6. Trajectory parameters
# ==============================
amplitude = 1.0
frequency = 0.5

omega = 2 * np.pi * frequency


# ==============================
# 7. Data recording
# ==============================
time_history = []

q_history = []
dq_history = []

q_desired_history = []
dq_desired_history = []

torque_history = []
error_history = []


# ==============================
# 8. Single simulation step
# ==============================
def simulation_step():

    # Current simulation time
    t = data.time

    # Read current joint states
    q = data.qpos[0]
    dq = data.qvel[0]

    # Generate desired trajectory
    q_desired = amplitude * np.sin(
        omega * t
    )

    dq_desired = amplitude * omega * np.cos(
        omega * t
    )

    # Calculate tracking errors
    position_error = q_desired - q

    velocity_error = dq_desired - dq

    # PD controller
    torque = (
        kp * position_error
        + kd * velocity_error
    )

    # Torque limitation
    torque = np.clip(
        torque,
        -torque_limit,
        torque_limit
    )

    # Send torque to MuJoCo motor
    data.ctrl[0] = torque

    # Record current states
    time_history.append(t)

    q_history.append(q)
    dq_history.append(dq)

    q_desired_history.append(q_desired)
    dq_desired_history.append(dq_desired)

    torque_history.append(torque)
    error_history.append(position_error)

    # Advance physics simulation
    mujoco.mj_step(model, data)


# ==============================
# 9. Run simulation
# ==============================
print("========== Model Information ==========")

print(f"nq: {model.nq}")
print(f"nv: {model.nv}")
print(f"nu: {model.nu}")

print(f"Simulation dt: {dt}")
print(f"Simulation steps: {steps}")

if show_viewer:

    with mujoco.viewer.launch_passive(
        model, data
    ) as viewer:

        for i in range(steps):

            if not viewer.is_running():
                break

            start_time = time.perf_counter()

            simulation_step()

            # Refresh visualization at 50 Hz
            if i % 20 == 0:
                viewer.sync()

            # Approximate real-time simulation
            elapsed_time = (
                time.perf_counter() - start_time
            )

            remaining_time = dt - elapsed_time

            if remaining_time > 0:
                time.sleep(remaining_time)

else:

    for i in range(steps):

        simulation_step()


# ==============================
# 10. Performance evaluation
# ==============================
if len(error_history) == 0:
    raise RuntimeError(
        "No simulation data was recorded."
    )

errors = np.array(error_history)

torques = np.array(torque_history)

rmse = np.sqrt(
    np.mean(errors ** 2)
)

mae = np.mean(
    np.abs(errors)
)

max_error = np.max(
    np.abs(errors)
)

peak_torque = np.max(
    np.abs(torques)
)

saturation_rate = np.mean(
    np.abs(torques) >= torque_limit - 1e-6
) * 100


print("\n========== Tracking Results ==========")

print(f"Kp: {kp}")
print(f"Kd: {kd}")
print(f"Frequency: {frequency} Hz")

print(f"Recorded steps: {len(errors)}")
print(f"Simulation time: {data.time:.3f} s")

print(f"RMSE: {rmse:.6f} rad")
print(f"MAE: {mae:.6f} rad")
print(f"Max Error: {max_error:.6f} rad")

print(f"Peak Torque: {peak_torque:.4f} Nm")

print(
    f"Torque Saturation Rate: "
    f"{saturation_rate:.2f}%"
)


# ==============================
# 11. Visualization
# ==============================
fig, axes = plt.subplots(
    4, 1,
    figsize=(12, 10),
    sharex=True
)

# Position tracking
axes[0].plot(
    time_history,
    q_desired_history,
    "--",
    label="Desired Position"
)

axes[0].plot(
    time_history,
    q_history,
    label="Actual Position"
)

axes[0].set_ylabel("Position (rad)")
axes[0].legend()
axes[0].grid(True)


# Velocity tracking
axes[1].plot(
    time_history,
    dq_desired_history,
    "--",
    label="Desired Velocity"
)

axes[1].plot(
    time_history,
    dq_history,
    label="Actual Velocity"
)

axes[1].set_ylabel("Velocity (rad/s)")
axes[1].legend()
axes[1].grid(True)


# Control torque
axes[2].plot(
    time_history,
    torque_history,
    label="Control Torque"
)

axes[2].axhline(
    torque_limit,
    color="red",
    linestyle="--",
    label="Torque Limit"
)

axes[2].axhline(
    -torque_limit,
    color="red",
    linestyle="--"
)

axes[2].set_ylabel("Torque (Nm)")
axes[2].legend()
axes[2].grid(True)


# Tracking error
axes[3].plot(
    time_history,
    error_history,
    label="Position Error"
)

axes[3].set_xlabel("Time (s)")
axes[3].set_ylabel("Error (rad)")
axes[3].legend()
axes[3].grid(True)


fig.suptitle(
    "V6.1 - MuJoCo Single Joint PD Control"
)

plt.tight_layout()


# ==============================
# 12. Save results
# ==============================
save_path = current_dir / (
    f"V6_1_Frequency_{frequency}Hz.png"
)

fig.savefig(
    save_path,
    dpi=300,
    bbox_inches="tight"
)

pdf_path = save_path.with_suffix(".pdf")

fig.savefig(
    pdf_path,
    bbox_inches="tight"
)

print(f"\nPNG saved to: {save_path}")
print(f"PDF saved to: {pdf_path}")

plt.show()
