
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

control_frequency = 1 / dt

# ==============================
# 2. Nominal motor parameters
# 标准电机参数
# ==============================
nominal_inertia = 0.1
nominal_damping = 0.1
torque_limit = 30.0

# ==============================
# 3. PD controller parameters
# PD控制器参数
# ==============================
kp = 20.0
kd = 2.0

# ==============================
# 4. Trajectory parameters
# 目标轨迹参数
# ==============================
amplitude = 1.0
frequency = 0.5
omega = 2 * np.pi * frequency

# ==============================
# 5. External disturbance
# 外部扰动参数
# ==============================
disturbance_start = 2.0
disturbance_duration = 0.2

# 0表示关闭外部扰动
# 修改为10.0即可开启外部扰动
disturbance_amplitude = 0.0

disturbance_end = (
    disturbance_start + disturbance_duration
)

# ==============================
# 6. Domain randomization
# 参数随机化
# ==============================
num_trials = 100

inertia_min = 0.05
inertia_max = 0.15

damping_min = 0.05
damping_max = 0.20

random_seed = 42

rng = np.random.default_rng(random_seed)

# RMSE达标判定阈值
rmse_threshold = 0.05

# ==============================
# 7. Simulation function
# 单次仿真函数
# ==============================

def simulate(inertia, damping):

    # Initial states
    # 每次仿真重新初始化状态
    q = 0.0
    dq = 0.0

    # Data recording
    time_history = []
    q_history = []
    dq_history = []
    torque_history = []
    error_history = []

    q_desired_history = []
    dq_desired_history = []
    external_torque_history = []

    # ==========================
    # Simulation loop
    # ==========================
    for i in range(steps):

        t = i * dt

        # Generate desired trajectory
        q_desired = amplitude * np.sin(omega * t)

        dq_desired = (
            amplitude * omega * np.cos(omega * t)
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

        # External disturbance
        if disturbance_start <= t < disturbance_end:

            external_torque = disturbance_amplitude

        else:

            external_torque = 0.0

        # Record current states
        time_history.append(t)

        q_history.append(q)

        dq_history.append(dq)

        torque_history.append(torque)

        error_history.append(position_error)

        q_desired_history.append(q_desired)

        dq_desired_history.append(dq_desired)

        external_torque_history.append(
            external_torque
        )

        # Motor dynamics
        ddq = (
            torque
            + external_torque
            - damping * dq
        ) / inertia

        # Update states
        dq = dq + ddq * dt

        q = q + dq * dt

    # ==========================
    # Performance evaluation
    # ==========================

    times = np.array(time_history)

    errors = np.array(error_history)

    rmse = np.sqrt(np.mean(errors ** 2))

    mae = np.mean(np.abs(errors))

    max_error = np.max(np.abs(errors))

    peak_torque = np.max(
        np.abs(torque_history)
    )

    # Disturbance RMSE
    disturbance_mask = (
        (times >= disturbance_start)
        & (times < disturbance_end)
    )

    if np.any(disturbance_mask):

        disturbance_rmse = np.sqrt(
            np.mean(
                errors[disturbance_mask] ** 2
            )
        )

    else:

        disturbance_rmse = np.nan

    # Return simulation results
    return {

        # Physical parameters
        "inertia": inertia,
        "damping": damping,

        # Performance metrics
        "rmse": rmse,
        "mae": mae,
        "max_error": max_error,
        "peak_torque": peak_torque,
        "disturbance_rmse": disturbance_rmse,

        # State history
        "time": times,
        "q": np.array(q_history),
        "dq": np.array(dq_history),

        # Desired trajectory
        "q_desired": np.array(q_desired_history),

        "dq_desired": np.array(
            dq_desired_history
        ),

        # Control and error history
        "torque": np.array(torque_history),

        "error": errors,

        "external_torque": np.array(
            external_torque_history
        )
    }


# ==============================
# 8. Baseline experiment
# 标准参数基准实验
# ==============================

baseline = simulate(
    nominal_inertia,
    nominal_damping
)

print("========== Baseline Results ==========")

print(f"Control Frequency: {control_frequency:.0f} Hz")

print(f"Trajectory Frequency: {frequency:.2f} Hz")

print(f"Kp: {kp}")

print(f"Kd: {kd}")

print(f"Inertia: {baseline['inertia']:.4f}")

print(f"Damping: {baseline['damping']:.4f}")

print(f"RMSE: {baseline['rmse']:.4f} rad")

print(f"MAE: {baseline['mae']:.4f} rad")

print(f"Max Error: {baseline['max_error']:.4f} rad")

print(f"Peak Torque: {baseline['peak_torque']:.4f} Nm")

print(f"Disturbance: {disturbance_amplitude:.2f} Nm")


# ==============================
# 9. Randomized experiments
# 批量随机化实验
# ==============================

results = []

print("\n========== Randomized Experiments ==========")

for trial in range(num_trials):

    # Randomize inertia
    inertia = rng.uniform(
        inertia_min,
        inertia_max
    )

    # Randomize damping
    damping = rng.uniform(
        damping_min,
        damping_max
    )

    # Run one simulation
    result = simulate(
        inertia,
        damping
    )

    # Save experiment result
    results.append(result)

    # Print experiment progress
    print(
        f"Trial {trial + 1:03d}/{num_trials} | "
        f"J={inertia:.4f} | "
        f"b={damping:.4f} | "
        f"RMSE={result['rmse']:.4f}"
    )


# ==============================
# 10. Collect experimental data
# 提取各轮实验结果
# ==============================

inertia_history = []
damping_history = []

rmse_history = []
mae_history = []

max_error_history = []
peak_torque_history = []
disturbance_rmse_history = []

for result in results:

    inertia_history.append(
        result["inertia"]
    )

    damping_history.append(
        result["damping"]
    )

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

    disturbance_rmse_history.append(
        result["disturbance_rmse"]
    )

# Convert lists to NumPy arrays
inertia_history = np.array(inertia_history)

damping_history = np.array(damping_history)

rmse_history = np.array(rmse_history)

mae_history = np.array(mae_history)

max_error_history = np.array(max_error_history)

peak_torque_history = np.array(
    peak_torque_history
)

disturbance_rmse_history = np.array(
    disturbance_rmse_history
)


# ==============================
# 11. Statistical analysis
# 统计分析
# ==============================

# Mean
mean_rmse = np.mean(rmse_history)

# Standard deviation
std_rmse = np.std(rmse_history)

# Minimum and maximum
min_rmse = np.min(rmse_history)

max_rmse = np.max(rmse_history)

# Percentile
p95_rmse = np.percentile(
    rmse_history,
    95
)

# Other performance metrics
mean_mae = np.mean(mae_history)

mean_max_error = np.mean(
    max_error_history
)

mean_peak_torque = np.mean(
    peak_torque_history
)

max_peak_torque = np.max(
    peak_torque_history
)

# Find best and worst trials
best_index = np.argmin(rmse_history)

worst_index = np.argmax(rmse_history)

best_result = results[best_index]

worst_result = results[worst_index]

# Calculate success rate
success_mask = (
    rmse_history <= rmse_threshold
)

success_count = np.sum(success_mask)

success_rate = np.mean(success_mask) * 100

# RMSE change compared with baseline
if baseline["rmse"] > 0:

    rmse_change = (
        (mean_rmse - baseline["rmse"])
        / baseline["rmse"]
        * 100
    )

else:

    rmse_change = np.nan


# ==============================
# 12. Print statistical results
# 输出统计结果
# ==============================

print("\n========== Randomization Results ==========")

print(f"Random Seed: {random_seed}")

print(f"Number of Trials: {num_trials}")

print(
    f"Inertia Range: "
    f"[{inertia_min}, {inertia_max}]"
)

print(
    f"Damping Range: "
    f"[{damping_min}, {damping_max}]"
)

print(f"Baseline RMSE: {baseline['rmse']:.4f} rad")

print(f"Mean RMSE: {mean_rmse:.4f} rad")

print(f"Std RMSE: {std_rmse:.4f} rad")

print(f"Min RMSE: {min_rmse:.4f} rad")

print(f"Max RMSE: {max_rmse:.4f} rad")

print(f"P95 RMSE: {p95_rmse:.4f} rad")

print(f"Mean MAE: {mean_mae:.4f} rad")

print(f"Mean Max Error: {mean_max_error:.4f} rad")

print(f"Mean Peak Torque: {mean_peak_torque:.4f} Nm")

print(f"Max Peak Torque: {max_peak_torque:.4f} Nm")

print(f"RMSE Change: {rmse_change:.2f}%")

print(f"Success Threshold: {rmse_threshold:.4f} rad")

print(f"Successful Trials: {success_count}/{num_trials}")

print(f"Success Rate: {success_rate:.2f}%")

# Best trial
print("\n========== Best Trial ==========")

print(f"Trial: {best_index + 1}")

print(f"Inertia: {best_result['inertia']:.4f}")

print(f"Damping: {best_result['damping']:.4f}")

print(f"RMSE: {best_result['rmse']:.4f} rad")

# Worst trial
print("\n========== Worst Trial ==========")

print(f"Trial: {worst_index + 1}")

print(f"Inertia: {worst_result['inertia']:.4f}")

print(f"Damping: {worst_result['damping']:.4f}")

print(f"RMSE: {worst_result['rmse']:.4f} rad")


# ==============================
# 13. Visualization
# 实验结果可视化
# ==============================

plt.figure(figsize=(14, 20))

# ------------------------------
# Figure 1: Position tracking
# 位置轨迹跟踪
# ------------------------------

plt.subplot(8, 1, 1)

plt.plot(
    baseline["time"],
    baseline["q_desired"],
    "--",
    color="black",
    label="Desired Position"
)

plt.plot(
    baseline["time"],
    baseline["q"],
    label="Baseline"
)

plt.plot(
    best_result["time"],
    best_result["q"],
    label="Best Trial"
)

plt.plot(
    worst_result["time"],
    worst_result["q"],
    label="Worst Trial"
)

plt.title("Position Tracking")

plt.ylabel("Position (rad)")

plt.legend()

plt.grid(True)


# ------------------------------
# Figure 2: Velocity tracking
# 速度轨迹跟踪
# ------------------------------

plt.subplot(8, 1, 2)

plt.plot(
    baseline["time"],
    baseline["dq_desired"],
    "--",
    color="black",
    label="Desired Velocity"
)

plt.plot(
    baseline["time"],
    baseline["dq"],
    label="Baseline"
)

plt.plot(
    best_result["time"],
    best_result["dq"],
    label="Best Trial"
)

plt.plot(
    worst_result["time"],
    worst_result["dq"],
    label="Worst Trial"
)

plt.title("Velocity Tracking")

plt.ylabel("Velocity (rad/s)")

plt.legend()

plt.grid(True)


# ------------------------------
# Figure 3: Control torque
# 电机控制力矩
# ------------------------------

plt.subplot(8, 1, 3)

plt.plot(
    baseline["time"],
    baseline["torque"],
    label="Baseline"
)

plt.plot(
    best_result["time"],
    best_result["torque"],
    label="Best Trial"
)

plt.plot(
    worst_result["time"],
    worst_result["torque"],
    label="Worst Trial"
)

plt.axhline(
    torque_limit,
    color="red",
    linestyle="--",
    label="Torque Limit"
)

plt.axhline(
    -torque_limit,
    color="red",
    linestyle="--"
)

plt.title("Control Torque")

plt.ylabel("Torque (Nm)")

plt.legend()

plt.grid(True)


# ------------------------------
# Figure 4: Tracking error
# 位置跟踪误差
# ------------------------------

plt.subplot(8, 1, 4)

plt.plot(
    baseline["time"],
    baseline["error"],
    label="Baseline"
)

plt.plot(
    best_result["time"],
    best_result["error"],
    label="Best Trial"
)

plt.plot(
    worst_result["time"],
    worst_result["error"],
    label="Worst Trial"
)

plt.title("Tracking Error")

plt.xlabel("Time (s)")

plt.ylabel("Error (rad)")

plt.legend()

plt.grid(True)


# ------------------------------
# Figure 5: RMSE of all trials
# 所有随机实验的RMSE
# ------------------------------

plt.subplot(8, 1, 5)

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
    label="Baseline RMSE"
)

plt.axhline(
    mean_rmse,
    color="orange",
    linestyle="--",
    label="Mean RMSE"
)

plt.axhline(
    rmse_threshold,
    color="green",
    linestyle=":",
    label="Success Threshold"
)

plt.title("RMSE of Randomized Trials")

plt.xlabel("Trial")

plt.ylabel("RMSE (rad)")

plt.legend()

plt.grid(True)


# ------------------------------
# Figure 6: RMSE distribution
# RMSE分布直方图
# ------------------------------

plt.subplot(8, 1, 6)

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

plt.title("RMSE Distribution")

plt.xlabel("RMSE (rad)")

plt.ylabel("Count")

plt.legend()

plt.grid(True)


# ------------------------------
# Figure 7: Inertia vs RMSE
# 转动惯量与RMSE的关系
# ------------------------------

plt.subplot(8, 1, 7)

plt.scatter(
    inertia_history,
    rmse_history,
    alpha=0.7
)

plt.title("Inertia vs RMSE")

plt.xlabel("Inertia (kg m^2)")

plt.ylabel("RMSE (rad)")

plt.grid(True)


# ------------------------------
# Figure 8: Damping vs RMSE
# 阻尼系数与RMSE的关系
# ------------------------------

plt.subplot(8, 1, 8)

plt.scatter(
    damping_history,
    rmse_history,
    alpha=0.7
)

plt.title("Damping vs RMSE")

plt.xlabel("Damping (N m s/rad)")

plt.ylabel("RMSE (rad)")

plt.grid(True)


# Highlight disturbance period
# 仅在开启外部扰动时绘制阴影
if disturbance_amplitude != 0:

    for i in range(1, 5):

        plt.subplot(8, 1, i)

        plt.axvspan(
            disturbance_start,
            disturbance_end,
            color="red",
            alpha=0.15
        )


# Overall figure title
plt.suptitle(
    f"V4.0 Domain Randomization | "
    f"Kp={kp}, Kd={kd}, Trials={num_trials}",
    fontsize=16
)

plt.tight_layout(
    rect=[0, 0, 1, 0.98]
)


# ==============================
# 14. Save experimental results
# 自动保存实验结果
# ==============================

# Get current Python file directory
save_dir = Path(__file__).resolve().parent

# Create results folder
result_dir = save_dir / "results"

result_dir.mkdir(
    parents=True,
    exist_ok=True
)

# Generate timestamp
timestamp = datetime.now().strftime(
    "%Y%m%d_%H%M%S_%f"
)

# Generate filename
filename = (
    f"V4_Kp{kp}_Kd{kd}"
    f"_Seed{random_seed}"
    f"_Trials{num_trials}"
    f"_Dist{disturbance_amplitude}"
    f"_{timestamp}"
)

# Save PNG figure
png_path = result_dir / f"{filename}.png"

plt.savefig(
    png_path,
    dpi=300,
    bbox_inches="tight"
)

# Save PDF figure
pdf_path = result_dir / f"{filename}.pdf"

plt.savefig(
    pdf_path,
    bbox_inches="tight"
)


# ==============================
# 15. Save CSV data
# 保存每轮实验的原始统计数据
# ==============================

csv_path = result_dir / f"{filename}.csv"

# Combine all experiment data
csv_data = np.column_stack((

    np.arange(1, num_trials + 1),

    inertia_history,

    damping_history,

    rmse_history,

    mae_history,

    max_error_history,

    peak_torque_history,

    disturbance_rmse_history,

    success_mask.astype(int)

))

# Save data to CSV
np.savetxt(

    csv_path,

    csv_data,

    delimiter=",",

    header=(
        "Trial,Inertia,Damping,RMSE,MAE,"
        "Max_Error,Peak_Torque,"
        "Disturbance_Window_RMSE,Success"
    ),

    comments="",

    fmt=[
        "%d",
        "%.6f",
        "%.6f",
        "%.6f",
        "%.6f",
        "%.6f",
        "%.6f",
        "%.6f",
        "%d"
    ]

)


# ==============================
# 16. Save summary report
# 保存实验统计报告
# ==============================

summary_path = result_dir / f"{filename}_summary.txt"

with open(summary_path, "w", encoding="utf-8") as f:

    f.write("V4.0 Domain Randomization Results\n")

    f.write("=" * 50 + "\n")

    f.write(f"Timestamp: {timestamp}\n")

    f.write(f"Random Seed: {random_seed}\n")

    f.write(f"Number of Trials: {num_trials}\n")

    f.write(f"Simulation Time: {total_time} s\n")

    f.write(f"Time Step: {dt} s\n")

    f.write(f"Control Frequency: {control_frequency} Hz\n")

    f.write(f"Trajectory Frequency: {frequency} Hz\n")

    f.write(f"Trajectory Amplitude: {amplitude} rad\n")

    f.write(f"Kp: {kp}\n")

    f.write(f"Kd: {kd}\n")

    f.write(f"Torque Limit: {torque_limit} Nm\n")

    f.write(f"Nominal Inertia: {nominal_inertia}\n")

    f.write(f"Nominal Damping: {nominal_damping}\n")

    f.write(
        f"Inertia Range: "
        f"[{inertia_min}, {inertia_max}]\n"
    )

    f.write(
        f"Damping Range: "
        f"[{damping_min}, {damping_max}]\n"
    )

    f.write(
        f"Disturbance Amplitude: "
        f"{disturbance_amplitude} Nm\n"
    )

    f.write(f"Disturbance Start: {disturbance_start} s\n")

    f.write(
        f"Disturbance Duration: "
        f"{disturbance_duration} s\n"
    )

    f.write("\nPerformance Metrics\n")

    f.write("-" * 50 + "\n")

    f.write(f"Baseline RMSE: {baseline['rmse']:.6f} rad\n")

    f.write(f"Mean RMSE: {mean_rmse:.6f} rad\n")

    f.write(f"Std RMSE: {std_rmse:.6f} rad\n")

    f.write(f"Min RMSE: {min_rmse:.6f} rad\n")

    f.write(f"Max RMSE: {max_rmse:.6f} rad\n")

    f.write(f"P95 RMSE: {p95_rmse:.6f} rad\n")

    f.write(f"Mean MAE: {mean_mae:.6f} rad\n")

    f.write(f"Mean Max Error: {mean_max_error:.6f} rad\n")

    f.write(f"Mean Peak Torque: {mean_peak_torque:.6f} Nm\n")

    f.write(f"Max Peak Torque: {max_peak_torque:.6f} Nm\n")

    f.write(f"RMSE Change: {rmse_change:.2f}%\n")

    f.write(f"Success Threshold: {rmse_threshold} rad\n")

    f.write(
        f"Successful Trials: "
        f"{success_count}/{num_trials}\n"
    )

    f.write(f"Success Rate: {success_rate:.2f}%\n")

    f.write("\nBest Trial\n")

    f.write("-" * 50 + "\n")

    f.write(f"Trial: {best_index + 1}\n")

    f.write(f"Inertia: {best_result['inertia']:.6f}\n")

    f.write(f"Damping: {best_result['damping']:.6f}\n")

    f.write(f"RMSE: {best_result['rmse']:.6f} rad\n")

    f.write("\nWorst Trial\n")

    f.write("-" * 50 + "\n")

    f.write(f"Trial: {worst_index + 1}\n")

    f.write(f"Inertia: {worst_result['inertia']:.6f}\n")

    f.write(f"Damping: {worst_result['damping']:.6f}\n")

    f.write(f"RMSE: {worst_result['rmse']:.6f} rad\n")


# ==============================
# 17. Print saved file paths
# 输出保存路径
# ==============================

print("\n========== Files Saved ==========")

print(f"Results Directory: {result_dir}")

print(f"PNG Figure: {png_path}")

print(f"PDF Figure: {pdf_path}")

print(f"CSV Data: {csv_path}")

print(f"Summary Report: {summary_path}")

# Display figure
plt.show()
