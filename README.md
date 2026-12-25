![Quadruped Locomotion Lab](assets/branding/banner.svg)

# Quadruped Locomotion Lab

[English](README.md) | [简体中文](README_CN.md) | [Roadmap](ROADMAP.md) | [Changelog](CHANGELOG.md) | [MIT License](LICENSE)

![License](https://img.shields.io/badge/License-MIT-blue) ![Python](https://img.shields.io/badge/Python-3.11-blue) ![MuJoCo](https://img.shields.io/badge/MuJoCo-4.2.0-teal)

## Overview

A learning and research framework from classical control to optimization, reinforcement learning and cross-platform deployment. Current platform: Unitree Go2; current learning stage: SRBM centroidal dynamics.

**35** learning scripts (file count)

## Roadmap

![Roadmap](assets/diagrams/roadmap.svg)

![Architecture](assets/diagrams/system_architecture.svg)

![Control pipeline](assets/diagrams/control_pipeline.svg)

![Platform plan](assets/diagrams/platform_overview.svg)

## Learning modules

- [01_Fundamentals](01_Fundamentals/) — 5 scripts
- [02_Simulation_Basics](02_Simulation_Basics/) — 1 scripts
- [01_Model_Analysis](03_Robot_Platforms/Unitree_Go2/01_Model_Analysis/) — 2 scripts
- [02_Fixed_Base_Control](03_Robot_Platforms/Unitree_Go2/02_Fixed_Base_Control/) — 5 scripts
- [03_Standing_Control](03_Robot_Platforms/Unitree_Go2/03_Standing_Control/) — 9 scripts
- [04_Gait_Control](03_Robot_Platforms/Unitree_Go2/04_Gait_Control/) — 12 scripts
- [05_Centroidal_Dynamics](03_Robot_Platforms/Unitree_Go2/05_Centroidal_Dynamics/) — 1 scripts

## Quick start

```bash
python -m pip install -r requirements.txt
python tools/maintenance/validate_project.py
python 01_Fundamentals/v01_single_joint_pd.py
```

## Engineering validation

**20261225_172756** — 130 checks: 130 PASS, 0 WARN, 0 FAIL, 0 SKIP

The report covers 35 learning scripts. Known retest environment: Python 3.11.18, MuJoCo 4.2.0; Go2 dimensions nq=19, nv=18, nu=12. These checks do not certify controller performance or hardware deployment.

## Next steps

Desired body wrench, contact force distribution, friction constraints and dynamic trot; then QP-WBC, MPC, reinforcement learning and platform adapters. Other platforms and hardware deployment remain unverified.

## License

Project-owned material authorized for release is under the [MIT License](LICENSE). Third-party models retain their original licenses; see [third-party notices](THIRD_PARTY_NOTICES.md).
