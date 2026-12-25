<!-- QLL-VISUALS-START -->
<p align="center"><img src="assets/branding/banner.svg" alt="Quadruped Locomotion Lab" width="100%"></p>
<p align="center"><a href="README.md">English</a> · <a href="README_CN.md">简体中文</a> · <a href="ROADMAP.md">Roadmap</a> · <a href="CHANGELOG.md">Changelog</a></p>
<p align="center"><img alt="Python" src="https://img.shields.io/badge/Python-3.x-3776AB"> <img alt="MuJoCo" src="https://img.shields.io/badge/Simulation-MuJoCo-167C9B"> <img alt="Platform" src="https://img.shields.io/badge/Platform-Go2-146B8C"> <a href="LICENSE"><img alt="MIT license" src="https://img.shields.io/badge/License-MIT-137b69"></a></p>

## 项目概览

当前平台：Unitree Go2；当前阶段：SRBM 质心动力学验证。以下路线图区分已有程序和未来规划，不代表全部实验已经验证。

### 技术路线

![Research roadmap](assets/diagrams/roadmap.svg)

### 目标控制架构

![Target architecture](assets/diagrams/system_architecture.svg)

### 当前控制流程

![Current control pipeline](assets/diagrams/control_pipeline.svg)

### 平台规划

![Platform plan](assets/diagrams/platform_overview.svg)

<!-- QLL-VISUALS-END -->

# Quadruped Locomotion Lab

**从关节级控制到跨平台四足机器人运动控制。**

[English](README.md) · [完整学习路线](ROADMAP.md) · [版本记录](CHANGELOG.md)

## 项目定位

本项目以 Python 为主要学习语言，以 Unitree Go2 为首个仿真平台，系统学习机器人建模、运动学、动力学、传统控制、优化控制、强化学习及真机部署。长期目标是复用控制算法、训练流程、评估工具与平台适配接口，而不是让不同机器人直接使用相同的关节参数。

## 当前进度

| 模块 | 程序数量 | 状态 |
|---|---:|---|
| 基础控制 | 5 | 已有实现 |
| MuJoCo 仿真基础 | 1 | 已有实现 |
| Go2 模型分析 | 2 | 已有实现 |
| 固定基座控制 | 5 | 已有实现 |
| 站立与机身控制 | 9 | 已有实现 |
| 足端轨迹与步态控制 | 12 | 已有实现 |
| SRBM 与质心动力学 | 1 | 正在验证 |

共 35 个学习程序。已有实现不代表全部控制实验通过验收。

## 技术路线

关节 PD → 轨迹跟踪 → 扰动与域随机化 → MuJoCo 建模 → 固定基座控制 → 站立与步态控制 → SRBM → QP-WBC → MPC → PPO/AMP → 感知式运动控制 → Sim2Real → 跨平台适配。

## 工程结构

基础控制放在 `01_Fundamentals/`，通用仿真基础放在 `02_Simulation_Basics/`，各机器人独立放在 `03_Robot_Platforms/`。Go2 当前包括模型分析、固定基座控制、站立控制、步态控制、质心动力学五个章节。第三方模型保存在 `third_party/mujoco_menagerie/`。

## 快速开始

已验证的检测环境：Windows、Python 3.11.18、MuJoCo 4.2.0，NumPy、SciPy、Matplotlib 可被发现。

在 PyCharm 打开工程根目录，选择已有 Python 环境，或安装依赖：

```bash
python -m pip install -r requirements.txt
python validate_project.py
```

基础示例：

```bash
python 01_Fundamentals/v01_single_joint_pd.py
python 03_Robot_Platforms/Unitree_Go2/01_Model_Analysis/02_model_inspection.py
```

可视化程序需要正常的桌面图形环境。保留模型 XML 与网格资源的相对目录结构。

## 工程验证

2026-12-25 的检测结果为 130 项检查、128 项通过、2 项警告、0 项失败。35 个 Python 程序均通过语法检查，单关节与 Go2 模型均成功加载并初始化。Go2 的 nq=19、nv=18、nu=12。两个警告分别涉及许可证与检测报告忽略规则；后者随后已更新，尚未提供重新检测的报告。

检测未执行各控制程序，不能据此宣称全部步态稳定或控制性能达标。后续需要实际运行关键程序，并在统一初始条件、扰动和随机种子下报告跟踪误差、姿态误差、接触状态、运动速度、跌倒率、力矩饱和及能耗等指标。

## 下一阶段

当前学习章节为 `05_Centroidal_Dynamics/01_srbm_validation.py`。计划在完成验证后实现期望机身合力与力矩、接触力分配、摩擦约束和动态 Trot，逐步进入 QP-WBC 与 MPC。

其他机器人平台尚未实现；实际支持取决于模型、SDK、控制权限与安全条件。当前不宣称完成真机部署。

## 许可证

项目许可证尚未确定。公开前应确认个人及合作代码的发布权限，并保留第三方模型的原始许可证和声明。历史实验数据保留在原始工程，不默认上传。
