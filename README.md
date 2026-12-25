<!-- QLL-VISUALS-START -->
<p align="center"><img src="assets/branding/banner.svg" alt="Quadruped Locomotion Lab" width="100%"></p>
<p align="center"><a href="README.md">English</a> · <a href="README_CN.md">简体中文</a> · <a href="ROADMAP.md">Roadmap</a> · <a href="CHANGELOG.md">Changelog</a></p>
<p align="center"><img alt="Python" src="https://img.shields.io/badge/Python-3.x-3776AB"> <img alt="MuJoCo" src="https://img.shields.io/badge/Simulation-MuJoCo-167C9B"> <img alt="Platform" src="https://img.shields.io/badge/Platform-Go2-146B8C"> <a href="LICENSE"><img alt="MIT license" src="https://img.shields.io/badge/License-MIT-137b69"></a></p>

## Project overview

Current platform: Unitree Go2. Current stage: SRBM validation. Implemented labels indicate available scripts, not validated performance.

### Research roadmap

![Research roadmap](assets/diagrams/roadmap.svg)

### Target architecture

![Target architecture](assets/diagrams/system_architecture.svg)

### Current control pipeline

![Current control pipeline](assets/diagrams/control_pipeline.svg)

### Platform plan

![Platform plan](assets/diagrams/platform_overview.svg)

<!-- QLL-VISUALS-END -->

# Quadruped Locomotion Lab

**From joint-level control to cross-platform quadruped locomotion.**

[中文介绍](README_CN.md) · [Learning roadmap](ROADMAP.md) · [Changelog](CHANGELOG.md)

A Python-first learning and research project for quadruped robot motion control. Unitree Go2 is the initial simulation platform. The long-term objective is to reuse algorithms, evaluation protocols and deployment interfaces across robot platforms, rather than assume identical hardware or controller parameters.

## Current status

Initial development milestone: **v0.1.0 (proposed)**. 35 learning scripts are organized into foundations, simulation basics and Go2-specific chapters. The current topic is single rigid body model (SRBM) validation and centroidal dynamics.

| Module | Scripts | Status |
|---|---:|---|
| Control foundations | 5 | Implemented |
| MuJoCo basics | 1 | Implemented |
| Go2 model analysis | 2 | Implemented |
| Fixed-base control | 5 | Implemented |
| Standing control | 9 | Implemented |
| Gait control | 12 | Implemented |
| Centroidal dynamics | 1 | Validation in progress |

Implemented means source code exists, not that every experiment has passed.

## Technical roadmap

```mermaid
flowchart TD
 A[Joint PD and trajectory tracking] --> B[Robot modeling and dynamics]
 B --> C[Standing and gait control]
 C --> D[SRBM and centroidal dynamics]
 D --> E[QP-WBC]
 E --> F[MPC]
 F --> G[Reinforcement learning and AMP]
 G --> H[Perceptive locomotion]
 H --> I[Sim-to-real and robot adapters]
```

## Repository layout

```text
Quadruped-Locomotion-Lab/
├── 01_Fundamentals/
├── 02_Simulation_Basics/MuJoCo/
├── 03_Robot_Platforms/Unitree_Go2/
│   ├── 01_Model_Analysis/
│   ├── 02_Fixed_Base_Control/
│   ├── 03_Standing_Control/
│   ├── 04_Gait_Control/
│   └── 05_Centroidal_Dynamics/
├── third_party/mujoco_menagerie/
├── validate_project.py
├── prepare_github.py
├── requirements.txt
├── README.md
├── README_CN.md
├── ROADMAP.md
└── CHANGELOG.md
```

## Getting started

Tested validation environment: Windows, Python 3.11.18, MuJoCo 4.2.0. NumPy, SciPy and Matplotlib were discoverable in the environment.

Create or select a Python 3.11 environment, then install the repository dependencies:

```bash
python -m pip install -r requirements.txt
python validate_project.py
```

Run the examples from the repository root, or open the project in PyCharm and run individual scripts:

```bash
python 01_Fundamentals/v01_single_joint_pd.py
python 03_Robot_Platforms/Unitree_Go2/01_Model_Analysis/02_model_inspection.py
```

For visualization, use a desktop environment with working graphics support. Close the viewer to end interactive examples when appropriate. Keep the third-party model assets and their directory structure intact.

## Validation and reproducibility

On 2026-12-25, the project validator reported 128 passes, 2 warnings and 0 failures across 130 checks. All 35 scripts compiled. The single-joint and Go2 XML models loaded and initialized; Go2 dimensions were nq=19, nv=18, nu=12. The two warnings concerned the project license and ignored validation reports; the ignore configuration was subsequently updated, but a fresh validation report has not been supplied.

These checks do not establish controller performance or successful execution of every script. Key runtime tests and repeatable gait benchmarks remain necessary. Historical experiment outputs are retained separately from the migrated repository.

Future benchmarks will report tracking RMSE, body attitude and height errors, contact consistency, distance and velocity, fall rate, torque saturation, and energy metrics under matched conditions and multiple seeds where applicable.

## Platform support

Go2 is the only platform currently represented by implemented learning scripts. Other quadrupeds are future targets, subject to model availability, SDK access, actuator interfaces, permissions and safety requirements. No physical robot deployment is claimed.

## License and third-party assets

A project license has not yet been selected. Do not assume permission to redistribute this project. Preserve upstream MuJoCo Menagerie notices and asset-specific licenses. Review ownership and publication permission before making the repository public.
