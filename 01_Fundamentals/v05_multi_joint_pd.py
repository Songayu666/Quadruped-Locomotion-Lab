
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime

# ==============================
# 1. Simulation parameters
# 仿真参数
# ==============================
dt = 0.001
total_time = 5.0
steps = int(total_time / dt)

num_joints = 12
num_legs = 4
control_frequency = 1 / dt

# ==============================
# 2. Joint names
# 关节名称
# ==============================
joint_names = [
    "FL_Hip", "FL_Thigh", "FL_Calf",
    "FR_Hip", "FR_Thigh", "FR_Calf",
    "RL_Hip", "RL_Thigh", "RL_Calf",
    "RR_Hip", "RR_Thigh", "RR_Calf"
]

leg_names = ["FL", "FR", "RL", "RR"]

# ==============================
# 3. Motor parameters
# 电机参数
# ==============================
nominal_inertia = np.tile(
    [0.05, 0.10, 0.08], 4
)

nominal_damping = np.tile(
    [0.08, 0.10, 0.08], 4
)

torque_limit = np.tile(
    [23.0, 30.0, 30.0], 4
)

# ==============================
# 4. PD controller parameters
# PD控制器参数
# ==============================
kp = np.tile(
    [20.0, 30.0, 40.0], 4
)

kd = np.tile(
    [1.5, 2.0, 2.5], 4
)

# ==============================
# 5. Trajectory parameters
# 目标轨迹参数
# ==============================
frequency = 5
omega = 2 * np.pi * frequency

# Default joint positions
default_q = np.tile(
    [0.0, 0.8, -1.5], 4
)

# Joint amplitudes
amplitude = np.tile(
    [0.1, 0.3, 0.5], 4
)

# Trot gait phase
leg_phase = np.array([
    0.0,
    np.pi,
    np.pi,
    0.0
])

# Convert 4 leg phases to 12 joint phases
joint_phase = np.repeat(
    leg_phase, 3
)

# ==============================
# 6. External disturbance
# 外部扰动
# ==============================
disturbance_start = 2.0
disturbance_duration = 0.2

disturbance_end = (
    disturbance_start
    + disturbance_duration
)

# 0表示关闭外部扰动
disturbance_amplitude = 0.0

# Apply disturbance to FL_Thigh
disturbance_joint = 1

# ==============================
# 7. Domain randomization
# 参数随机化
# ==============================
num_trials = 100
random_seed = 42

rng = np.random.default_rng(
    random_seed
)

# Inertia: 50% ~ 150%
inertia_scale_min = 0.5
inertia_scale_max = 1.5

# Damping: 50% ~ 200%
damping_scale_min = 0.5
damping_scale_max = 2.0

rmse_threshold = 0.05

# ==============================
# 8. Generate target trajectory
# 生成12关节目标轨迹
# ==============================

def generate_trajectory(t):

    q_desired = (
        default_q
        + amplitude
        * np.sin(omega * t + joint_phase)
    )

    dq_desired = (
        amplitude
        * omega
        * np.cos(omega * t + joint_phase)
    )

    return q_desired, dq_desired


# ==============================
# 9. Simulation function
# 单次12关节仿真
# ==============================

def simulate(inertia, damping):

    # Initial joint states
    q = default_q.copy()
    dq = np.zeros(num_joints)

    # Preallocate history arrays
    time_history = np.zeros(steps)

    q_history = np.zeros(
        (steps, num_joints)
    )

    dq_history = np.zeros(
        (steps, num_joints)
    )

    q_desired_history = np.zeros(
        (steps, num_joints)
    )

    dq_desired_history = np.zeros(
        (steps, num_joints)
    )

    torque_history = np.zeros(
        (steps, num_joints)
    )

    error_history = np.zeros(
        (steps, num_joints)
    )

    external_torque_history = np.zeros(
        (steps, num_joints)
    )

    # Simulation loop
    for i in range(steps):

        t = i * dt

        # Generate desired trajectory
        q_desired, dq_desired = (
            generate_trajectory(t)
        )

        # Calculate tracking errors
        position_error = q_desired - q

        velocity_error = dq_desired - dq

        # Vectorized PD controller
        torque = (
            kp * position_error
            + kd * velocity_error
        )

        # Joint-specific torque limitation
        torque = np.clip(
            torque,
            -torque_limit,
            torque_limit
        )

        # External disturbance
        external_torque = np.zeros(
            num_joints
        )

        if disturbance_start <= t < disturbance_end:

            external_torque[disturbance_joint] = (
                disturbance_amplitude
            )

        # Record current states
        time_history[i] = t

        q_history[i] = q

        dq_history[i] = dq

        q_desired_history[i] = q_desired

        dq_desired_history[i] = dq_desired

        torque_history[i] = torque

        error_history[i] = position_error

        external_torque_history[i] = (
            external_torque
        )

        # Vectorized joint dynamics
        ddq = (
            torque
            + external_torque
            - damping * dq
        ) / inertia

        # Update joint states
        dq = dq + ddq * dt

        q = q + dq * dt

    # ==========================
    # Performance evaluation
    # ==========================

    # RMSE of each joint
    joint_rmse = np.sqrt(
        np.mean(error_history ** 2, axis=0)
    )

    # MAE of each joint
    joint_mae = np.mean(
        np.abs(error_history),
        axis=0
    )

    # Maximum error of each joint
    joint_max_error = np.max(
        np.abs(error_history),
        axis=0
    )

    # Peak torque of each joint
    joint_peak_torque = np.max(
        np.abs(torque_history),
        axis=0
    )

    # Overall RMSE
    overall_rmse = np.sqrt(
        np.mean(error_history ** 2)
    )

    overall_mae = np.mean(
        np.abs(error_history)
    )

    max_error = np.max(
        np.abs(error_history)
    )

    peak_torque = np.max(
        np.abs(torque_history)
    )

    # Reshape errors:
    # (5000, 12) -> (5000, 4, 3)
    leg_errors = error_history.reshape(
        steps, num_legs, 3
    )

    # RMSE of each leg
    leg_rmse = np.sqrt(
        np.mean(
            leg_errors ** 2,
            axis=(0, 2)
        )
    )

    # Disturbance window RMSE
    disturbance_mask = (
        (time_history >= disturbance_start)
        & (time_history < disturbance_end)
    )

    if np.any(disturbance_mask):

        disturbance_rmse = np.sqrt(
            np.mean(
                error_history[
                    disturbance_mask
                ] ** 2
            )
        )

    else:

        disturbance_rmse = np.nan

    # Torque saturation rate
    saturation_mask = (
        np.abs(torque_history)
        >= torque_limit
    )

    saturation_rate = (
        np.mean(saturation_mask) * 100
    )

    # Return simulation results
    return {
        "inertia": inertia.copy(),
        "damping": damping.copy(),

        "time": time_history,

        "q": q_history,
        "dq": dq_history,

        "q_desired": q_desired_history,
        "dq_desired": dq_desired_history,

        "torque": torque_history,
        "error": error_history,

        "external_torque":
            external_torque_history,

        "joint_rmse": joint_rmse,
        "joint_mae": joint_mae,
        "joint_max_error": joint_max_error,
        "joint_peak_torque": joint_peak_torque,

        "leg_rmse": leg_rmse,

        "rmse": overall_rmse,
        "mae": overall_mae,
        "max_error": max_error,
        "peak_torque": peak_torque,

        "disturbance_rmse": disturbance_rmse,
        "saturation_rate": saturation_rate
    }


# ==============================
# 10. Baseline experiment
# 标准参数实验
# ==============================

baseline = simulate(
    nominal_inertia,
    nominal_damping
)

print("========== Baseline Results ==========")

print(f"Number of Joints: {num_joints}")

print(
    f"Control Frequency: "
    f"{control_frequency:.0f} Hz"
)

print(
    f"Overall RMSE: "
    f"{baseline['rmse']:.6f} rad"
)

print(
    f"Overall MAE: "
    f"{baseline['mae']:.6f} rad"
)

print(
    f"Max Error: "
    f"{baseline['max_error']:.6f} rad"
)

print(
    f"Peak Torque: "
    f"{baseline['peak_torque']:.6f} Nm"
)

print(
    f"Saturation Rate: "
    f"{baseline['saturation_rate']:.4f}%"
)

print("\n========== Joint Results ==========")

for j in range(num_joints):

    print(
        f"{joint_names[j]:12s} | "
        f"RMSE: "
        f"{baseline['joint_rmse'][j]:.6f} | "
        f"Peak Torque: "
        f"{baseline['joint_peak_torque'][j]:.4f}"
    )

# Print array shapes
print("\n========== Array Shapes ==========")

print("Inertia:", nominal_inertia.shape)

print("Kp:", kp.shape)

print("Position History:", baseline["q"].shape)

print("Torque History:", baseline["torque"].shape)

print("Joint RMSE:", baseline["joint_rmse"].shape)

print("Leg RMSE:", baseline["leg_rmse"].shape)

# ==============================
# 11. Randomized experiments
# 批量随机化实验
# ==============================

results = []

print("\n========== Randomized Trials ==========")

for trial in range(num_trials):

    # Generate 12 random inertia scales
    inertia_scale = rng.uniform(
        inertia_scale_min,
        inertia_scale_max,
        size=num_joints
    )

    # Generate 12 random damping scales
    damping_scale = rng.uniform(
        damping_scale_min,
        damping_scale_max,
        size=num_joints
    )

    # Randomized physical parameters
    inertia = (
        nominal_inertia * inertia_scale
    )

    damping = (
        nominal_damping * damping_scale
    )

    # Run one simulation
    result = simulate(
        inertia,
        damping
    )

    # Store experiment metrics only
    # Avoid saving all time-series arrays
    results.append({

        "inertia": inertia.copy(),
        "damping": damping.copy(),

        "rmse": result["rmse"],
        "mae": result["mae"],
        "max_error": result["max_error"],
        "peak_torque": result["peak_torque"],

        "joint_rmse": result["joint_rmse"],

        "leg_rmse": result["leg_rmse"],

        "saturation_rate":
            result["saturation_rate"]
    })

    print(
        f"Trial {trial + 1:03d}/{num_trials} | "
        f"RMSE={result['rmse']:.6f} rad"
    )

# ==============================
# 12. Collect experimental data
# 提取批量实验数据
# ==============================

rmse_history = []
mae_history = []
max_error_history = []
peak_torque_history = []

joint_rmse_history = []
leg_rmse_history = []

inertia_history = []
damping_history = []

saturation_history = []

for result in results:

    rmse_history.append(
        result["rmse"]
    )

    mae_history.append(
        result["mae"]
    )

    max_error_history.append(
        result["max_error"]
    )

    peak_torque_history.append(
        result["peak_torque"]
    )

    joint_rmse_history.append(
        result["joint_rmse"]
    )

    leg_rmse_history.append(
        result["leg_rmse"]
    )

    inertia_history.append(
        result["inertia"]
    )

    damping_history.append(
        result["damping"]
    )

    saturation_history.append(
        result["saturation_rate"]
    )

# Convert to NumPy arrays
rmse_history = np.array(rmse_history)
mae_history = np.array(mae_history)

max_error_history = np.array(
    max_error_history
)

peak_torque_history = np.array(
    peak_torque_history
)

joint_rmse_history = np.array(
    joint_rmse_history
)

leg_rmse_history = np.array(
    leg_rmse_history
)

inertia_history = np.array(
    inertia_history
)

damping_history = np.array(
    damping_history
)

saturation_history = np.array(
    saturation_history
)

# ==============================
# 13. Statistical analysis
# 统计分析
# ==============================

mean_rmse = np.mean(rmse_history)

std_rmse = np.std(rmse_history)

min_rmse = np.min(rmse_history)

max_rmse = np.max(rmse_history)

p95_rmse = np.percentile(
    rmse_history, 95
)

# Mean and std of each joint RMSE
mean_joint_rmse = np.mean(
    joint_rmse_history,
    axis=0
)

std_joint_rmse = np.std(
    joint_rmse_history,
    axis=0
)

# Mean and std of each leg RMSE
mean_leg_rmse = np.mean(
    leg_rmse_history,
    axis=0
)

std_leg_rmse = np.std(
    leg_rmse_history,
    axis=0
)

# Best and worst trial
best_index = np.argmin(
    rmse_history
)

worst_index = np.argmax(
    rmse_history
)

# Re-run best and worst trials
# to obtain full trajectories
best_result = simulate(
    results[best_index]["inertia"],
    results[best_index]["damping"]
)

worst_result = simulate(
    results[worst_index]["inertia"],
    results[worst_index]["damping"]
)

# Success rate based on overall RMSE
success_mask = (
    rmse_history <= rmse_threshold
)

success_count = np.sum(
    success_mask
)

success_rate = (
    np.mean(success_mask) * 100
)

# Most difficult joint
worst_joint_index = np.argmax(
    mean_joint_rmse
)

# ==============================
# 14. Print statistical results
# 输出统计结果
# ==============================

print("\n========== V5.0 Results ==========")

print(f"Number of Trials: {num_trials}")

print(f"Random Seed: {random_seed}")

print(
    f"Baseline RMSE: "
    f"{baseline['rmse']:.6f} rad"
)

print(f"Mean RMSE: {mean_rmse:.6f} rad")

print(f"Std RMSE: {std_rmse:.6f} rad")

print(f"Min RMSE: {min_rmse:.6f} rad")

print(f"Max RMSE: {max_rmse:.6f} rad")

print(f"P95 RMSE: {p95_rmse:.6f} rad")

print(
    f"Mean Saturation Rate: "
    f"{np.mean(saturation_history):.4f}%"
)

print(
    f"Successful Trials: "
    f"{success_count}/{num_trials}"
)

print(f"Success Rate: {success_rate:.2f}%")

print(f"Best Trial: {best_index + 1}")

print(f"Worst Trial: {worst_index + 1}")

print(
    f"Highest Mean RMSE Joint: "
    f"{joint_names[worst_joint_index]}"
)

print("\n========== Leg RMSE ==========")

for j in range(num_legs):

    print(
        f"{leg_names[j]} | "
        f"RMSE={mean_leg_rmse[j]:.6f} rad"
    )

# ==============================
# 15. Visualization
# 可视化
# ==============================

# Figure 1: All joint trajectories
plt.figure(figsize=(16, 12))

for j in range(num_joints):

    plt.subplot(4, 3, j + 1)

    plt.plot(
        baseline["time"],
        baseline["q_desired"][:, j],
        "--",
        color="black",
        label="Desired"
    )

    plt.plot(
        baseline["time"],
        baseline["q"][:, j],
        label="Baseline"
    )

    plt.plot(
        worst_result["time"],
        worst_result["q"][:, j],
        alpha=0.8,
        label="Worst Trial"
    )

    plt.title(joint_names[j])

    plt.xlabel("Time (s)")

    plt.ylabel("Position (rad)")

    plt.grid(True)

    if j == 0:

        plt.legend()

    if (
        disturbance_amplitude != 0
        and j == disturbance_joint
    ):

        plt.axvspan(
            disturbance_start,
            disturbance_end,
            color="red",
            alpha=0.15
        )

plt.suptitle(
    "V5.0 - Twelve Joint Position Tracking",
    fontsize=16
)

plt.tight_layout(
    rect=[0, 0, 1, 0.97]
)

fig_tracking = plt.gcf()


# Figure 2: All joint control torques
plt.figure(figsize=(16, 12))

for j in range(num_joints):

    plt.subplot(4, 3, j + 1)

    plt.plot(
        baseline["time"],
        baseline["torque"][:, j],
        label="Baseline"
    )

    plt.plot(
        worst_result["time"],
        worst_result["torque"][:, j],
        alpha=0.8,
        label="Worst Trial"
    )

    plt.axhline(
        torque_limit[j],
        color="red",
        linestyle="--"
    )

    plt.axhline(
        -torque_limit[j],
        color="red",
        linestyle="--"
    )

    plt.title(joint_names[j])

    plt.xlabel("Time (s)")

    plt.ylabel("Torque (Nm)")

    plt.grid(True)

    if j == 0:

        plt.legend()

plt.suptitle(
    "V5.0 - Twelve Joint Control Torques",
    fontsize=16
)

plt.tight_layout(
    rect=[0, 0, 1, 0.97]
)

fig_torque = plt.gcf()


# Figure 3: Statistical results
plt.figure(figsize=(15, 12))

# ------------------------------
# Subplot 1: Joint RMSE
# ------------------------------
plt.subplot(3, 2, 1)

x = np.arange(num_joints)

plt.bar(
    x,
    mean_joint_rmse,
    yerr=std_joint_rmse,
    capsize=3,
    label="Randomized Mean ± SD"
)

plt.scatter(
    x,
    baseline["joint_rmse"],
    color="red",
    label="Baseline",
    zorder=3
)

plt.xticks(
    x,
    joint_names,
    rotation=45,
    ha="right"
)

plt.ylabel("RMSE (rad)")

plt.title("Joint RMSE Comparison")

plt.legend()

plt.grid(True, axis="y")


# ------------------------------
# Subplot 2: Leg RMSE
# ------------------------------
plt.subplot(3, 2, 2)

plt.bar(
    leg_names,
    mean_leg_rmse,
    yerr=std_leg_rmse,
    capsize=5
)

plt.ylabel("RMSE (rad)")

plt.title("Leg RMSE Comparison")

plt.grid(True, axis="y")


# ------------------------------
# Subplot 3: Trial RMSE
# ------------------------------
plt.subplot(3, 2, 3)

plt.plot(
    range(1, num_trials + 1),
    rmse_history,
    marker=".",
    label="Randomized Trials"
)

plt.axhline(
    baseline["rmse"],
    color="red",
    linestyle="--",
    label="Baseline"
)

plt.axhline(
    rmse_threshold,
    color="green",
    linestyle=":",
    label="Success Threshold"
)

plt.xlabel("Trial")

plt.ylabel("RMSE (rad)")

plt.title("Randomized Trial RMSE")

plt.legend()

plt.grid(True)


# ------------------------------
# Subplot 4: RMSE distribution
# ------------------------------
plt.subplot(3, 2, 4)

plt.hist(
    rmse_history,
    bins=15,
    edgecolor="black",
    alpha=0.7
)

plt.axvline(
    mean_rmse,
    color="red",
    linestyle="--",
    label="Mean RMSE"
)

plt.axvline(
    p95_rmse,
    color="orange",
    linestyle="--",
    label="P95 RMSE"
)

plt.xlabel("RMSE (rad)")

plt.ylabel("Count")

plt.title("RMSE Distribution")

plt.legend()

plt.grid(True)


# ------------------------------
# Subplot 5: Joint RMSE heatmap
# ------------------------------
plt.subplot(3, 2, 5)

plt.imshow(
    joint_rmse_history.T,
    aspect="auto",
    cmap="viridis",
    origin="upper",
    extent=[
        0.5,
        num_trials + 0.5,
        num_joints - 0.5,
        -0.5
    ]
)

plt.colorbar(
    label="RMSE (rad)"
)

plt.yticks(
    np.arange(num_joints),
    joint_names
)

plt.xlabel("Trial")

plt.title("Joint RMSE Heatmap")


# ------------------------------
# Subplot 6: Tracking error
# ------------------------------
plt.subplot(3, 2, 6)

baseline_time_rmse = np.sqrt(
    np.mean(
        baseline["error"] ** 2,
        axis=1
    )
)

best_time_rmse = np.sqrt(
    np.mean(
        best_result["error"] ** 2,
        axis=1
    )
)

worst_time_rmse = np.sqrt(
    np.mean(
        worst_result["error"] ** 2,
        axis=1
    )
)

plt.plot(
    baseline["time"],
    baseline_time_rmse,
    label="Baseline"
)

plt.plot(
    best_result["time"],
    best_time_rmse,
    label="Best Trial"
)

plt.plot(
    worst_result["time"],
    worst_time_rmse,
    label="Worst Trial"
)

plt.xlabel("Time (s)")

plt.ylabel("Instantaneous RMSE (rad)")

plt.title("Overall Tracking Error")

plt.legend()

plt.grid(True)

if disturbance_amplitude != 0:

    plt.axvspan(
        disturbance_start,
        disturbance_end,
        color="red",
        alpha=0.15
    )

plt.suptitle(
    "V5.0 - Multi-Joint Robustness Evaluation",
    fontsize=16
)

plt.tight_layout(
    rect=[0, 0, 1, 0.97]
)

fig_statistics = plt.gcf()


# ==============================
# 16. Create results directory
# 创建结果文件夹
# ==============================

save_dir = Path(__file__).resolve().parent

result_dir = save_dir / "results"

result_dir.mkdir(
    parents=True,
    exist_ok=True
)

timestamp = datetime.now().strftime(
    "%Y%m%d_%H%M%S_%f"
)

filename = (
    f"V5_Seed{random_seed}"
    f"_Trials{num_trials}"
    f"_Dist{disturbance_amplitude}"
    f"_{timestamp}"
)

# ==============================
# 17. Save figures
# 保存PNG和PDF图片
# ==============================

figures = {
    "tracking": fig_tracking,
    "torque": fig_torque,
    "statistics": fig_statistics
}

for name, fig in figures.items():

    png_path = result_dir / (
        f"{filename}_{name}.png"
    )

    pdf_path = result_dir / (
        f"{filename}_{name}.pdf"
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

# ==============================
# 18. Save trial CSV
# 保存每轮实验数据
# ==============================

trial_csv_path = result_dir / (
    f"{filename}_trials.csv"
)

trial_csv_data = np.column_stack((

    np.arange(1, num_trials + 1),

    rmse_history,

    mae_history,

    max_error_history,

    peak_torque_history,

    saturation_history,

    success_mask.astype(int)

))

np.savetxt(

    trial_csv_path,

    trial_csv_data,

    delimiter=",",

    header=(
        "Trial,RMSE,MAE,Max_Error,"
        "Peak_Torque,Saturation_Rate,Success"
    ),

    comments="",

    fmt=[
        "%d",
        "%.6f",
        "%.6f",
        "%.6f",
        "%.6f",
        "%.6f",
        "%d"
    ]
)

# ==============================
# 19. Save joint RMSE CSV
# 保存12关节误差数据
# ==============================

joint_csv_path = result_dir / (
    f"{filename}_joint_rmse.csv"
)

joint_csv_data = np.column_stack((

    np.arange(1, num_trials + 1),

    joint_rmse_history

))

np.savetxt(

    joint_csv_path,

    joint_csv_data,

    delimiter=",",

    header=(
        "Trial," + ",".join(joint_names)
    ),

    comments="",

    fmt=["%d"] + ["%.6f"] * num_joints

)

# ==============================
# 20. Save randomized parameters
# 保存每轮随机化物理参数
# ==============================

parameter_csv_path = result_dir / (
    f"{filename}_parameters.csv"
)

parameter_csv_data = np.column_stack((

    np.arange(1, num_trials + 1),

    inertia_history,

    damping_history

))

parameter_header = (
    ["Trial"]
    + ["J_" + name for name in joint_names]
    + ["b_" + name for name in joint_names]
)

np.savetxt(

    parameter_csv_path,

    parameter_csv_data,

    delimiter=",",

    header=",".join(parameter_header),

    comments="",

    fmt=["%d"] + ["%.6f"] * 24

)

# ==============================
# 21. Save baseline trajectory
# 保存标准实验的完整位置轨迹
# ==============================

trajectory_csv_path = result_dir / (
    f"{filename}_trajectory.csv"
)

trajectory_csv_data = np.column_stack((

    baseline["time"],

    baseline["q"],

    baseline["q_desired"],

    baseline["dq"],

    baseline["torque"]

))

trajectory_header = (
    ["Time"]
    + ["q_" + name for name in joint_names]
    + ["qd_" + name for name in joint_names]
    + ["dq_" + name for name in joint_names]
    + ["tau_" + name for name in joint_names]
)

np.savetxt(

    trajectory_csv_path,

    trajectory_csv_data,

    delimiter=",",

    header=",".join(trajectory_header),

    comments="",

    fmt="%.6f"

)

# ==============================
# 22. Save summary report
# 保存实验报告
# ==============================

summary_path = result_dir / (
    f"{filename}_summary.txt"
)

with open(
    summary_path,
    "w",
    encoding="utf-8"
) as f:

    f.write(
        "V5.0 Multi-Joint Control Results\n"
    )

    f.write("=" * 50 + "\n")

    f.write(f"Timestamp: {timestamp}\n")

    f.write(f"Number of Joints: {num_joints}\n")

    f.write(f"Number of Trials: {num_trials}\n")

    f.write(f"Random Seed: {random_seed}\n")

    f.write(f"Time Step: {dt}\n")

    f.write(f"Simulation Time: {total_time}\n")

    f.write(f"Frequency: {frequency}\n")

    f.write(f"Kp: {kp.tolist()}\n")

    f.write(f"Kd: {kd.tolist()}\n")

    f.write(
        f"Nominal Inertia: "
        f"{nominal_inertia.tolist()}\n"
    )

    f.write(
        f"Nominal Damping: "
        f"{nominal_damping.tolist()}\n"
    )

    f.write(
        f"Torque Limit: "
        f"{torque_limit.tolist()}\n"
    )

    f.write(
        f"Default Position: "
        f"{default_q.tolist()}\n"
    )

    f.write(
        f"Trajectory Amplitude: "
        f"{amplitude.tolist()}\n"
    )

    f.write(
        f"Joint Phase: "
        f"{joint_phase.tolist()}\n"
    )

    f.write(
        f"Inertia Scale: "
        f"[{inertia_scale_min}, "
        f"{inertia_scale_max}]\n"
    )

    f.write(
        f"Damping Scale: "
        f"[{damping_scale_min}, "
        f"{damping_scale_max}]\n"
    )

    f.write(
        f"Disturbance Joint: "
        f"{joint_names[disturbance_joint]}\n"
    )

    f.write(
        f"Disturbance Amplitude: "
        f"{disturbance_amplitude} Nm\n"
    )

    f.write(
        f"Disturbance Start: "
        f"{disturbance_start} s\n"
    )

    f.write(
        f"Disturbance Duration: "
        f"{disturbance_duration} s\n"
    )

    f.write("\n========== Performance ==========\n")

    f.write(
        f"Baseline RMSE: "
        f"{baseline['rmse']:.6f}\n"
    )

    f.write(f"Mean RMSE: {mean_rmse:.6f}\n")

    f.write(f"Std RMSE: {std_rmse:.6f}\n")

    f.write(f"Min RMSE: {min_rmse:.6f}\n")

    f.write(f"Max RMSE: {max_rmse:.6f}\n")

    f.write(f"P95 RMSE: {p95_rmse:.6f}\n")

    f.write(
        f"Success Threshold: "
        f"{rmse_threshold}\n"
    )

    f.write(
        f"Success Rate: "
        f"{success_rate:.2f}%\n"
    )

    f.write(
        f"Mean Saturation Rate: "
        f"{np.mean(saturation_history):.4f}%\n"
    )

    f.write(f"Best Trial: {best_index + 1}\n")

    f.write(f"Worst Trial: {worst_index + 1}\n")

    f.write("\n========== Joint RMSE ==========\n")

    for j in range(num_joints):

        f.write(
            f"{joint_names[j]}: "
            f"{mean_joint_rmse[j]:.6f} "
            f"+/- {std_joint_rmse[j]:.6f}\n"
        )

    f.write("\n========== Leg RMSE ==========\n")

    for j in range(num_legs):

        f.write(
            f"{leg_names[j]}: "
            f"{mean_leg_rmse[j]:.6f} "
            f"+/- {std_leg_rmse[j]:.6f}\n"
        )

# ==============================
# 23. Print saved paths
# 输出保存路径
# ==============================

print("\n========== Files Saved ==========")

print(f"Results Directory: {result_dir}")

print(f"Trial CSV: {trial_csv_path}")

print(f"Joint CSV: {joint_csv_path}")

print(f"Parameter CSV: {parameter_csv_path}")

print(f"Trajectory CSV: {trajectory_csv_path}")

print(f"Summary Report: {summary_path}")

plt.show()
