![Quadruped Locomotion Lab](assets/branding/banner.svg)

# 四足机器人运动控制实验室

[English](README.md) | [简体中文](README_CN.md) | [Roadmap](ROADMAP.md) | [Changelog](CHANGELOG.md) | [MIT License](LICENSE)

![License](https://img.shields.io/badge/License-MIT-blue) ![Python](https://img.shields.io/badge/Python-3.11-blue) ![MuJoCo](https://img.shields.io/badge/MuJoCo-4.2.0-teal)

## 项目概览

从经典控制到优化控制、强化学习及跨平台部署。当前平台为 Unitree Go2，当前学习阶段为 SRBM 质心动力学。

**35** 个学习脚本（文件统计）

## 技术路线

![Roadmap](assets/diagrams/roadmap.svg)

![Architecture](assets/diagrams/system_architecture.svg)

![Control pipeline](assets/diagrams/control_pipeline.svg)

![Platform plan](assets/diagrams/platform_overview.svg)

## 工程目录

- [01_Fundamentals](01_Fundamentals/) — 5 scripts
- [02_Simulation_Basics](02_Simulation_Basics/) — 1 scripts
- [01_Model_Analysis](03_Robot_Platforms/Unitree_Go2/01_Model_Analysis/) — 2 scripts
- [02_Fixed_Base_Control](03_Robot_Platforms/Unitree_Go2/02_Fixed_Base_Control/) — 5 scripts
- [03_Standing_Control](03_Robot_Platforms/Unitree_Go2/03_Standing_Control/) — 9 scripts
- [04_Gait_Control](03_Robot_Platforms/Unitree_Go2/04_Gait_Control/) — 12 scripts
- [05_Centroidal_Dynamics](03_Robot_Platforms/Unitree_Go2/05_Centroidal_Dynamics/) — 1 scripts

## 快速开始

```bash
python -m pip install -r requirements.txt
python tools/maintenance/validate_project.py
python 01_Fundamentals/v01_single_joint_pd.py
```

## 工程验证

**20261225_172756** — 130 项检查：130 项通过、0 项警告、0 项失败、0 项跳过

该报告覆盖 35 个学习脚本。已知复检环境为 Python 3.11.18、MuJoCo 4.2.0；Go2 模型维度 nq=19, nv=18, nu=12。检查不代表控制性能或实机部署验收。

## 下一阶段

期望机身合力与力矩、接触力分配、摩擦约束、动态 Trot；随后进入 QP-WBC、MPC、强化学习和跨平台适配。其他平台及实机部署尚未验证。

## 许可证

[MIT License](LICENSE) 适用于有权授权的项目原创内容。第三方模型保留原始许可，详见[第三方声明](THIRD_PARTY_NOTICES.md)。
