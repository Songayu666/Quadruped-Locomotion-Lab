# Quadruped Locomotion Lab — Learning Roadmap

# 四足机器人运动控制与强化学习路线

> From Zero to Cross-Platform Quadruped Locomotion

## 1. 项目目标 / Mission

从零基础出发，以 Unitree Go2 为首个验证平台，逐步掌握机器人建模、传统控制、优化控制、强化学习、感知运动控制和真机部署，最终构建可扩展的跨平台四足机器人控制框架。

长期目标不是让所有机器人直接运行同一组关节参数，而是复用控制算法、训练流程、评估工具与部署接口，并针对不同本体进行适配。平台支持取决于模型、SDK、控制权限和安全条件。

## 2. 总体技术路线

```mermaid
flowchart TD
    A[Python and Mathematics] --> B[Joint PD and Dynamics]
    B --> C[MuJoCo and Go2]
    C --> D[Standing and Gait Control]
    D --> E[SRBM and Centroidal Dynamics]
    E --> F[QP-WBC]
    F --> G[MPC]
    G --> H[PPO and AMP]
    H --> I[Perceptive Locomotion]
    I --> J[Sim-to-Sim and Sim-to-Real]
    J --> K[Cross-Platform Robot Adapters]
```

状态说明：`[x]` 表示已有学习实现，不代表所有实验通过验收；`[ ]` 表示待完成或待验证。当前阶段依据已有项目记录标记，后续以实验结果更新。

## 3. 基础阶段 / Foundations

### V0 — 编程与数学基础（贯穿全程）

- [ ] Python、NumPy、SciPy、Matplotlib、Git、Linux 基础
- [ ] 向量、矩阵、坐标变换、旋转矩阵、四元数
- [ ] 微积分、常微分方程、数值积分、概率统计
- [ ] 雅可比矩阵、最小二乘、优化与约束
- [ ] PyTorch、自动微分、GPU 张量计算

验收：能够独立解释控制循环、矩阵维度和仿真状态，并编写数值测试。

### V1–V5 — 关节控制基础

| 状态 | 章节 | 内容 | 文件 |
|---|---|---|---|
| 已实现 | V1 | 单关节 PD 定点控制 | `v01_single_joint_pd.py` |
| 已实现 | V2 | 正弦轨迹跟踪 | `v02_trajectory_tracking.py` |
| 已实现 | V3 | 外部扰动 | `v03_external_disturbance.py` |
| 已实现 | V4 | 参数域随机化 | `v04_domain_randomization.py` |
| 已实现 | V5 | 12 关节独立 PD 控制 | `v05_multi_joint_pd.py` |

验收：理解惯量、阻尼、力矩饱和、跟踪误差、RMSE 和参数随机化；注意 V5 独立关节模型并非完整四足动力学模型。

## 4. V6 — Go2 物理仿真与传统运动控制

### V6.1 — MuJoCo 基础

- [x] V6.1.1 单关节物理仿真
- [x] V6.1.2 Go2 模型加载
- [x] V6.1.3 关节、执行器、质量与状态索引分析

验收：正确识别浮动基座、12 个驱动关节、qpos/qvel 与执行器映射。

### V6.2 — 固定基座控制

- [x] V6.2.0 PD 控制
- [x] V6.2.1 PID 控制
- [x] V6.2.2 重力补偿
- [x] V6.2.3 动力学前馈
- [x] V6.2.4 被动力补偿

验收：在相同轨迹和初始条件下比较 PD、PID 与前馈补偿，报告误差、力矩和饱和率。

### V6.3 — 浮动基座与站立控制

- [x] V6.3.1 自主站立
- [x] V6.3.2 机身状态分析
- [x] V6.3.3 足端接触力与支撑区域分析
- [x] V6.3.4 PD 参数搜索
- [x] V6.3.5 机身位姿控制与逆运动学
- [x] V6.3.6 FSM 起立与下蹲
- [x] V6.3.7 控制模块消融
- [x] V6.3.8 鲁棒性测试
- [x] V6.3.9 测量滤波与力矩变化率限制

验收：记录机身高度、姿态、接触状态、足端滑移及外扰恢复能力。

### V6.4 — 步态与质心动力学

| 章节 | 实验内容 | 状态 |
|---|---|---|
| V6.4.1.1 | 单腿摆动 | 已实现 |
| V6.4.1.2 | 摆动轨迹优化 | 已实现 |
| V6.4.1.3 | 摆动参数搜索 | 已实现 |
| V6.4.2.1 | Walk 基线 | 已实现 |
| V6.4.2.2 | Walk 可视化 | 已实现 |
| V6.4.2.3 | Walk 效率优化 | 已实现 |
| V6.4.2.4 | Walk 参数搜索 | 已实现 |
| V6.4.2.5 | 原地踏步 | 已实现 |
| V6.4.2.6 | 踏步稳定性 | 已实现 |
| V6.4.2.7 | 自适应卸载 | 已实现 |
| V6.4.2.8 | 前进行走 | 已实现 |
| V6.4.3.1 | 对角 Trot | 已实现，待完整验收 |
| V6.4.4.1 | SRBM 与质心动力学验证 | 当前阶段 |
| V6.4.4.2 | 期望质心加速度与合力、合力矩 | 待开展 |
| V6.4.4.3 | 地面反作用力分配 | 待开展 |
| V6.4.4.4 | 摩擦锥与接触约束 | 待开展 |
| V6.4.4.5 | 动力学 Trot | 待开展 |

验收：比较实际与预测质心动力学，验证接触切换、步态连续性、速度跟踪和扰动恢复；准静态对角踏步不等同于高速动态 Trot。

### V6.5 — QP-WBC 全身控制

- [ ] V6.5.1 二次规划、等式与不等式约束
- [ ] V6.5.2 接触力 QP 与摩擦约束
- [ ] V6.5.3 雅可比转置与关节力矩映射
- [ ] V6.5.4 浮动基座全身逆动力学
- [ ] V6.5.5 多任务 WBC 与优先级
- [ ] V6.5.6 消融、求解时间与鲁棒性评估

验收：检查动力学残差、接触约束、力矩限制、求解可行率和控制周期。

### V6.6 — MPC 模型预测控制

- [ ] V6.6.1 SRBM 状态空间建模与离散化
- [ ] V6.6.2 预测时域、代价函数与滚动优化
- [ ] V6.6.3 接触序列与预测接触力优化
- [ ] V6.6.4 MPC + WBC 联合控制
- [ ] V6.6.5 速度、转向、扰动和不同地面测试

验收：与非预测控制器比较跟踪误差、能耗、稳定性及实时性。

## 5. V7 — 强化学习运动控制 / Reinforcement Learning

### V7.1 — RL 基础

- [ ] MDP、奖励、价值函数、策略梯度、Actor-Critic、GAE
- [ ] PPO 从零实现与简单环境验证

### V7.2 — Go2 PPO

- [ ] Gymnasium 风格环境接口、观测与动作空间
- [ ] 关节目标动作与 PD 内环
- [ ] 奖励设计、终止条件、训练日志与模型保存
- [ ] GPU 并行训练（Isaac Lab 等）与吞吐量评估
- [ ] 速度指令跟踪、转向、站立与步态学习

### V7.3 — 鲁棒与高级策略

- [ ] 质量、惯量、摩擦、执行器参数随机化
- [ ] 噪声、时延、外力、观测偏差
- [ ] 历史观测、状态估计、在线适应
- [ ] AMP 模仿运动先验、能耗优化、课程学习
- [ ] 可选：MPC/WBC 教师策略蒸馏与残差强化学习

验收：多个独立随机种子、独立测试地形、固定评估协议；报告成功率、速度误差、能耗与失败案例，不以训练奖励单独判断性能。

## 6. V8 — 感知运动控制 / Perceptive Locomotion

- [ ] 深度相机、LiDAR、IMU 与坐标标定
- [ ] 地形高度图、可通行区域与落足点规划
- [ ] 本体感知与外部感知融合
- [ ] 台阶、坡面、碎石与障碍地形课程训练
- [ ] 感知缺失、遮挡和噪声下的鲁棒性
- [ ] 可选：SLAM、导航与高层任务指令

验收：在未见地形上评估通过率、足端碰撞、滑移、能耗及感知延迟。

## 7. V9 — Sim-to-Sim 与 Sim-to-Real

- [ ] V9.1 MuJoCo 与 Isaac Lab 模型、坐标系、关节顺序一致性
- [ ] V9.2 策略导出与独立推理测试（ONNX/TorchScript 等）
- [ ] V9.3 SDK/ROS 2 接口、通信与状态时间戳
- [ ] V9.4 控制频率、动作缩放、PD 参数及执行器辨识
- [ ] V9.5 仿真回放、硬件在环（条件允许时）
- [ ] V9.6 真机安全验证、低速站立与行走
- [ ] V9.7 真机鲁棒性与长期运行评估

真机部署必须遵守厂商控制权限、力矩与关节限制；先验证急停、通信超时保护、看门狗及安全支撑，再逐级开展低风险实验。未经验证的仿真策略不得直接下发真机。

## 8. V10 — 跨平台四足机器人适配

### 候选平台 / Candidate Platforms

以下为长期候选清单，不表示已获得设备、模型或低层控制权限，也不表示已经完成适配。

| 平台 | 计划 | 当前状态 |
|---|---|---|
| Unitree Go2 | 首个标准仿真平台；传统控制与 RL | 仿真开发中 |
| D1 EDU | 第二平台；模型、SDK 与策略迁移 | 待适配 |
| Unitree A1 / Go1 | 同系列跨本体迁移 | 待调研 |
| Unitree B1 / B2 | 不同尺寸与动力学平台 | 待调研 |
| DEEP Robotics Lite3 / X30 | 跨厂商适配 | 待调研 |
| ANYmal | 研究级平台与控制接口 | 待调研 |
| Boston Dynamics Spot | 在授权接口范围内验证高层控制 | 待调研 |
| 其他开放四足平台 | 按模型与接口可用性逐步扩展 | 待调研 |

### 统一接口设计

```text
Motion command / Policy
        |
Controller / Planner
        |
Canonical robot state and action
        |
Robot-specific adapter
        |
MuJoCo / Isaac Lab / Hardware SDK
```

每个平台需要独立配置：URDF/MJCF、关节名称与顺序、符号和零位、质量与惯量、腿长、关节及力矩限制、默认姿态、传感器坐标、控制频率、动作缩放、SDK 和安全策略。

适配流程：模型检查 → 关节映射 → 单关节测试 → 站立 → 步态 → 重新训练或策略迁移 → 跨仿真验证 → 授权真机验证。

跨平台策略可以通过参数化观测、形态条件策略、域随机化或微调实现；不假设同一个 Go2 策略能直接部署到不同结构的机器人。

## 9. 统一实验与验收规范

| 指标 | 含义 |
|---|---|
| Success rate | 按预先定义的任务完成条件计算 |
| Tracking RMSE | 关节、机身或速度跟踪误差 |
| Fall rate | 跌倒比例 |
| Foot slip | 支撑足滑移 |
| CoT | 运输成本，明确机械或电能口径 |
| Torque saturation | 力矩饱和比例 |
| Recovery time | 扰动后恢复时间 |
| Latency | 推理、求解与端到端控制延迟 |
| Throughput | 并行训练环境步数/秒 |

每个阶段保留 baseline、对照实验、消融实验、参数配置、随机种子、原始数据和失败案例。阈值按任务与平台预先设定，不虚构实验结果。

## 10. GitHub 工程规范

学习脚本保持独立可运行，后期再抽取公共模块。命名采用 `v06_04_04_01_go2_srbm_validation.py` 等格式，章节编号与 ROADMAP 对应。历史版本映射单独保存，避免破坏已有实验追溯。

```text
Quadruped-Locomotion-Lab/
├── README.md
├── ROADMAP.md
├── requirements.txt
├── .gitignore
├── 01_Single_Joint_PD/
├── 02_Trajectory_Tracking/
├── 03_External_Disturbance/
├── 04_Domain_Randomization/
├── 05_Multi_Joint_Control/
├── 06_MuJoCo_Simulation/
│   ├── 01_Simulation_Basics/
│   ├── 02_Fixed_Base_Control/
│   ├── 03_Standing_Control/
│   ├── 04_Gait_Control/
│   ├── 05_QP_WBC/                 # planned
│   └── 06_MPC/                    # planned
├── 07_Reinforcement_Learning/     # planned
├── 08_Perceptive_Locomotion/      # planned
├── 09_Sim2Real/                   # planned
├── 10_Cross_Platform/             # planned
├── docs/
└── assets/
```

现有脚本依赖相对模型路径，移动目录前需验证路径。第三方模型应保留许可证和来源，优先使用上游依赖；公开仓库不得包含密钥、未授权课题组代码或未公开科研数据。

## 11. 当前进度与下一步

当前：Go2 / MuJoCo / V6.4.4.1 SRBM 验证（原 V6.4.3.1）。

下一步：完成 SRBM 验收，进入期望质心加速度与合力、合力矩计算，然后逐步实现 QP-WBC、MPC 与 PPO。D1 EDU 作为下一候选本体验证平台。

本路线是持续更新的学习计划，新增阶段和平台以实际实现与实验验证为准。

## 新工程章节映射（2026-12-25）

旧 V6 编号仅作为学习阶段索引；新文件以平台内章节编号为准。

| 原学习阶段 | 新目录（相对于 `03_Robot_Platforms/Unitree_Go2/`） |
|---|---|
| V6.1 Go2 模型 | `01_Model_Analysis/` |
| V6.2 固定基座 | `02_Fixed_Base_Control/` |
| V6.3 站立控制 | `03_Standing_Control/` |
| V6.4 步态控制 | `04_Gait_Control/` |
| V6.4.3.1 SRBM | `05_Centroidal_Dynamics/01_srbm_validation.py` |
| 后续 QP-WBC | `06_QP_WBC/`（计划） |
| 后续 MPC | `07_MPC/`（计划） |
| 后续 RL | `08_Reinforcement_Learning/`（计划） |
| 后续感知控制 | `09_Perceptive_Locomotion/`（计划） |
| 后续部署 | `10_Sim2Real/`（计划） |

近期任务：验证 SRBM 预测与仿真测量的一致性；实现 `02_desired_wrench.py`，再开展 `03_contact_force_distribution.py`、`04_friction_constraints.py`、`05_dynamic_trot.py`。后四项均未实现。先完成模型与符号约定验证，再进入闭环控制。

工程验收：35 个脚本语法检查和两种模型初始化已通过；控制程序运行验证、性能基准、许可证审查和首次 GitHub 发布仍待完成。

<!-- V3 STATUS -->

## 最新工程状态 / Latest validation

- 20261225_172756: 130 checks: 130 PASS, 0 WARN, 0 FAIL, 0 SKIP; 35 scripts covered.
- Public repository; MIT license for authorized project-owned material.
- Current learning stage: SRBM; runtime performance remains separately evaluated.

<!-- END V3 STATUS -->
