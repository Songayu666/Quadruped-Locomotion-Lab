
import numpy as np
import matplotlib.pyplot as plt

# ==============================
# 1. Simulation parameters
# ==============================

dt = 0.001
total_time = 5.0
steps = int(total_time / dt)

# ==============================
# 2. Motor parameters
# ==============================

inertia = 0.1
damping = 0.1
torque_limit = 30.0

# ==============================
# 3. PD controller parameters
# ==============================

kp = 20.0
kd = 2.0

# ==============================
# 4. Initial and target states
# ==============================

q = 0.0
dq = 0.0

control_frequency = 1 / dt
frequency = 0.5
amplitude = 1.0

omega = 2 * np.pi * frequency

# ==============================
# 5. External disturbance parameters
# NEW
# ==============================

disturbance_start = 2.0
disturbance_duration = 0.2
disturbance_amplitude = 10.0

disturbance_end = disturbance_start + disturbance_duration

# ==============================
# 6. Data recording
# ==============================

time_history = []
q_history = []
dq_history = []
torque_history = []
error_history = []

q_desired_history = []
dq_desired_history = []

# NEW: Record external disturbance
external_torque_history = []

# ==============================
# 7. Control loop
# ==============================

for step in range(steps):

    t = step * dt

    # Generate desired trajectory
    q_desired = amplitude * np.sin(omega * t)
    dq_desired = amplitude * omega * np.cos(omega * t)

    # NEW: Generate external disturbance
    if disturbance_start <= t < disturbance_end:
        external_torque = disturbance_amplitude
    else:
        external_torque = 0.0

    # Calculate tracking errors
    position_error = q_desired - q
    velocity_error = dq_desired - dq

    # PD controller
    torque = kp * position_error + kd * velocity_error

    # Torque limitation
    torque = np.clip(torque, -torque_limit, torque_limit)

    # Record current state
    time_history.append(t)
    q_history.append(q)
    dq_history.append(dq)
    torque_history.append(torque)
    error_history.append(position_error)

    q_desired_history.append(q_desired)
    dq_desired_history.append(dq_desired)

    # NEW: Record external disturbance
    external_torque_history.append(external_torque)

    # MODIFIED: Motor dynamics with disturbance
    ddq = (torque + external_torque - damping * dq) / inertia

    # Update velocity and position
    dq = dq + ddq * dt
    q = q + dq * dt

# ==============================
# 8. Performance evaluation
# ==============================

errors = np.array(error_history)

# Overall tracking performance
rmse = np.sqrt(np.mean(errors ** 2))
mae = np.mean(np.abs(errors))
max_error = np.max(np.abs(errors))
peak_torque = np.max(np.abs(torque_history))

# NEW: Calculate RMSE during disturbance
times = np.array(time_history)

disturbance_mask = (
    (times >= disturbance_start)
    & (times < disturbance_end)
)

if np.any(disturbance_mask):
    disturbance_rmse = np.sqrt(
        np.mean(errors[disturbance_mask] ** 2)
    )
else:
    disturbance_rmse = np.nan

# Print results
print("========== V3.0 Disturbance Results ==========")

print(f"Control frequency: {control_frequency:.0f} Hz")
print(f"Trajectory frequency: {frequency:.2f} Hz")

print(f"Kp: {kp}")
print(f"Kd: {kd}")

print(f"Disturbance amplitude: {disturbance_amplitude:.2f} Nm")
print(f"Disturbance start: {disturbance_start:.2f} s")
print(f"Disturbance duration: {disturbance_duration:.2f} s")

print(f"Final position: {q:.4f} rad")
print(f"Final velocity: {dq:.4f} rad/s")

print(f"Tracking RMSE: {rmse:.4f} rad")
print(f"Tracking MAE: {mae:.4f} rad")
print(f"Max error: {max_error:.4f} rad")
print(f"Peak torque: {peak_torque:.4f} Nm")

# NEW
print(f"Disturbance RMSE: {disturbance_rmse:.4f} rad")

# ==============================
# 9. Visualization
# ==============================

# MODIFIED: 4 plots -> 5 plots
fig, axes = plt.subplots(
    5, 1,
    figsize=(10, 14),
    sharex=True
)

# Figure 1: Position tracking
axes[0].plot(
    time_history,
    q_history,
    label="Actual Position"
)

axes[0].plot(
    time_history,
    q_desired_history,
    linestyle="--",
    label="Target Position"
)

axes[0].set_ylabel("Position (rad)")
axes[0].legend()
axes[0].grid()

# Figure 2: Velocity tracking
axes[1].plot(
    time_history,
    dq_history,
    label="Actual Velocity"
)

axes[1].plot(
    time_history,
    dq_desired_history,
    linestyle="--",
    label="Target Velocity"
)

axes[1].set_ylabel("Velocity (rad/s)")
axes[1].legend()
axes[1].grid()

# Figure 3: Control torque
axes[2].plot(
    time_history,
    torque_history,
    label="Motor Torque"
)

axes[2].set_ylabel("Torque (Nm)")
axes[2].legend()
axes[2].grid()

# Figure 4: Tracking error
axes[3].plot(
    time_history,
    error_history,
    label="Position Error"
)

axes[3].set_ylabel("Error (rad)")
axes[3].legend()
axes[3].grid()

# NEW: Figure 5: External disturbance
axes[4].plot(
    time_history,
    external_torque_history,
    color="red",
    label="External Torque"
)

axes[4].set_ylabel("Disturbance (Nm)")
axes[4].set_xlabel("Time (s)")
axes[4].legend()
axes[4].grid()

# NEW: Highlight disturbance period
for ax in axes:

    ax.axvspan(
        disturbance_start,
        disturbance_end,
        color="red",
        alpha=0.15
    )

plt.tight_layout()
plt.savefig("external_disturbance.png", dpi=300)
plt.show()
