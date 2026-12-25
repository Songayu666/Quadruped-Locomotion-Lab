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
# 4. Initial states
# ==============================
q = 0.0
dq = 0.0

# ==============================
# 5. Trajectory parameters
# ==============================
amplitude = 1.0
frequency = 0.5
omega = 2 * np.pi * frequency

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

# ==============================
# 7. Simulation loop
# ==============================
for i in range(steps):

    t = i * dt

    # Generate desired trajectory
    q_desired = amplitude * np.sin(omega * t)

    dq_desired = amplitude * omega * np.cos(omega * t)

    # Calculate tracking errors
    position_error = q_desired - q
    velocity_error = dq_desired - dq

    # PD controller
    torque = kp * position_error + kd * velocity_error

    # Torque limitation
    torque = np.clip(torque, -torque_limit, torque_limit)

    # Record current states
    time_history.append(t)
    q_history.append(q)
    dq_history.append(dq)
    torque_history.append(torque)
    error_history.append(position_error)

    q_desired_history.append(q_desired)
    dq_desired_history.append(dq_desired)

    # Motor dynamics
    ddq = (torque - damping * dq) / inertia

    # Update states
    dq = dq + ddq * dt
    q = q + dq * dt

# ==============================
# 8. Performance evaluation
# ==============================
error_history = np.array(error_history)

rmse = np.sqrt(np.mean(error_history ** 2))

mae = np.mean(np.abs(error_history))

max_error = np.max(np.abs(error_history))

peak_torque = np.max(np.abs(torque_history))

print("========== Tracking Results ==========")
print(f"Kp: {kp}")
print(f"Kd: {kd}")
print(f"Frequency: {frequency} Hz")
print(f"RMSE: {rmse:.4f} rad")
print(f"MAE: {mae:.4f} rad")
print(f"Max Error: {max_error:.4f} rad")
print(f"Peak Torque: {peak_torque:.4f} N·m")

# ==============================
# 9. Visualization
# ==============================
plt.figure(figsize=(12, 10))

# Position tracking
plt.subplot(4, 1, 1)

plt.plot(time_history, q_desired_history,
         "--", label="Desired Position")

plt.plot(time_history, q_history,
         label="Actual Position")

plt.ylabel("Position (rad)")
plt.legend()
plt.grid(True)

# Velocity tracking
plt.subplot(4, 1, 2)

plt.plot(time_history, dq_desired_history,
         "--", label="Desired Velocity")

plt.plot(time_history, dq_history,
         label="Actual Velocity")

plt.ylabel("Velocity (rad/s)")
plt.legend()
plt.grid(True)

# Control torque
plt.subplot(4, 1, 3)

plt.plot(time_history, torque_history,
         label="Control Torque")

plt.ylabel("Torque (N·m)")
plt.legend()
plt.grid(True)

# Tracking error
plt.subplot(4, 1, 4)

plt.plot(time_history, error_history,
         label="Position Error")

plt.xlabel("Time (s)")
plt.ylabel("Error (rad)")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig("trajectory_tracking.png")
plt.show()