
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

q_desired = 1.0
dq_desired = 0.0

# ==============================
# 5. Data recording
# ==============================

time_history = []
q_history = []
dq_history = []
torque_history = []
error_history = []

# ==============================
# 6. Control loop
# ==============================

for step in range(steps):

    t = step * dt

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

    # Motor dynamics
    ddq = (torque - damping * dq) / inertia

    # Update velocity and position
    dq = dq + ddq * dt
    q = q + dq * dt

# ==============================
# 7. Calculate RMSE
# ==============================

errors = np.array(error_history)

rmse = np.sqrt(np.mean(errors ** 2))

print(f"Final position: {q:.4f} rad")
print(f"Final velocity: {dq:.4f} rad/s")
print(f"Tracking RMSE: {rmse:.4f} rad")

# ==============================
# 8. Visualization
# ==============================

fig, axes = plt.subplots(3, 1, figsize=(10, 9))

axes[0].plot(time_history, q_history, label="Actual")
axes[0].axhline(q_desired, linestyle="--", label="Target")
axes[0].set_ylabel("Position (rad)")
axes[0].legend()
axes[0].grid()

axes[1].plot(time_history, dq_history)
axes[1].set_ylabel("Velocity (rad/s)")
axes[1].grid()

axes[2].plot(time_history, torque_history)
axes[2].set_ylabel("Torque (Nm)")
axes[2].set_xlabel("Time (s)")
axes[2].grid()

plt.tight_layout()
plt.show()
