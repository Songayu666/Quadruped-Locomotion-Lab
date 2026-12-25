# -*- coding: utf-8 -*-
"""
V6.4.2.3.2
Go2 Adaptive Unloading and Parameter Grid Search
四足原地交替踏步、自适应卸载控制与参数网格搜索

Simulation only.
Windows / PyCharm / MuJoCo
"""

import os

for key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS"
):
    os.environ[key] = "1"

import csv
import json
import time
import random
import multiprocessing as mp

from pathlib import Path
from datetime import datetime
from itertools import product
from contextlib import nullcontext
from concurrent.futures import (
    ProcessPoolExecutor,
    wait,
    FIRST_COMPLETED
)

import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mujoco


# ============================================================
# 1. PyCharm configuration
# ============================================================

HERE = Path(__file__).resolve().parent

MODEL_PATH = (
    Path(__file__).resolve().parents[3] / "third_party" / "mujoco_menagerie"
    / "unitree_go2"
    / "scene.xml"
)

OUTPUT_DIR = HERE / "results_v6_4_2_3_2"

# smoke: 单周期快速测试
# search: 完整参数搜索
# replay: 最优参数三维可视化

MODE = "search"

REPLAY_JSON = ""

REPLAY_VIEWER = True

AUTO_EXPORT = True

BUDGET_HOURS = 10.0

WORKERS = min(8, os.cpu_count() or 1)

COARSE_CYCLES = 3

REFINE_CYCLES = 10

FINAL_CYCLES = 20

REFINE_TOP = 48

FINAL_TOP = 12

SEED = 2026

VIEWER_SPEED = 1.0


# ============================================================
# 2. Gait configuration
# ============================================================

STEP_LENGTH_MM = 0.0

TARGET_VX = 0.0
TARGET_VY = 0.0
TARGET_YAW = 0.0

LIFT_M = 0.040

SHIFT_S = 1.5

SWING_S = 1.2

VERIFY_HOLD_S = 0.20

VERIFY_TIMEOUT_S = 2.0

LANDING_HOLD_S = 0.25

LANDING_TIMEOUT_S = 2.0

UNLOAD_HOLD_S = 0.05

CONTACT_N = 1.0

MIN_VERIFY_MARGIN = 0.008

MIN_UNLOAD_MARGIN = 0.012

SUPPORT_LOSS_TIMEOUT = 0.05

MIN_ACTUAL_LIFT = 0.010

MIN_AIRBORNE_TIME = 0.10

LEGS = ("FL", "FR", "RL", "RR")

# FL -> RR -> FR -> RL

ORDER = (0, 3, 1, 2)

JOINT_NAMES = [
    f"{leg}_{joint}_joint"
    for leg in LEGS
    for joint in ("hip", "thigh", "calf")
]

ACTIVE_PHASES = (
    "shift",
    "verify",
    "unload",
    "swing",
    "landing"
)


# ============================================================
# 3. Original controller configuration
# ============================================================

DT = 0.001

BODY_DT = 0.01

BODY_INTERVAL = round(BODY_DT / DT)

KP = 200.0

KD = 5.0

TORQUE_RATE_LIMIT = 300.0

FILTER_HZ = 40.0

ALPHA = -np.expm1(
    -2.0 * np.pi * FILTER_HZ * DT
)

CROUCH_HEIGHT = 0.18

STAND_HEIGHT = 0.27

SWING_Z_KP = 1000.0

SWING_XY_KD = 35.0

STANCE_XY_KD = 12.0

SWING_FORCE_MAX = 20.0

STANCE_FORCE_MAX = 8.0

SWING_TAU_MAX = 5.0

STANCE_TAU_MAX = 2.0

FOOT_KI = 0.35

FOOT_COMP_MAX = 0.008

BODY_KP = np.array([
    0.60, 0.80, 0.80, 0.35, 0.35
])

BODY_KI = np.array([
    1.00, 1.20, 1.20, 0.50, 0.50
])

INTEGRAL_LIMIT = np.array([
    0.03, 0.15, 0.15, 0.025, 0.025
])

CORRECTION_LIMIT = np.array([
    0.05, 0.20, 0.20, 0.025, 0.025
])


# ============================================================
# 4. Parameter search space
# ============================================================

GRID = {

    "force_fraction": (
        0.20,
        0.25,
        0.30
    ),

    "zmax": (
        0.012,
        0.018,
        0.025
    ),

    "ramp": (
        0.4,
        0.6,
        0.8
    ),

    "unload_timeout": (
        1.5,
        2.0,
        2.5
    ),

    "clearance": (
        0.045,
        0.055,
        0.065
    ),

    "swing_kp": (
        1000.0,
        1600.0,
        2500.0
    ),

    "stance_kp": (
        0.0,
        450.0,
        900.0
    )

}


DEFAULT = {

    "force_fraction": 0.20,

    "zmax": 0.018,

    "ramp": 0.40,

    "unload_timeout": 2.0,

    "clearance": 0.055,

    "swing_kp": 1600.0,

    "stance_kp": 450.0

}


# ============================================================
# 5. Mathematical utilities
# ============================================================

def smooth(u):

    u = np.clip(u, 0.0, 1.0)

    return u ** 3 * (
        10.0 - 15.0 * u + 6.0 * u ** 2
    )


def wrap_angle(angle):

    return (
        angle + np.pi
    ) % (2.0 * np.pi) - np.pi


def limit_norm(vector, limit):

    norm = np.linalg.norm(vector)

    if norm <= limit:

        return vector

    return vector * (
        limit / max(norm, 1e-12)
    )


def quat_to_euler(q):

    w, x, y, z = q

    roll = np.arctan2(
        2 * (w * x + y * z),
        1 - 2 * (x * x + y * y)
    )

    pitch = np.arcsin(
        np.clip(
            2 * (w * y - z * x),
            -1.0,
            1.0
        )
    )

    yaw = np.arctan2(
        2 * (w * z + x * y),
        1 - 2 * (y * y + z * z)
    )

    return np.array([
        roll,
        pitch,
        yaw
    ])


def euler_to_quat(roll, pitch, yaw):

    cr, cp, cy = np.cos(
        np.array([roll, pitch, yaw]) / 2
    )

    sr, sp, sy = np.sin(
        np.array([roll, pitch, yaw]) / 2
    )

    return np.array([

        cr * cp * cy + sr * sp * sy,

        sr * cp * cy - cr * sp * sy,

        cr * sp * cy + sr * cp * sy,

        cr * cp * sy - sr * sp * cy

    ])


def mean(values):

    if len(values) == 0:

        return float("nan")

    return float(np.mean(values))


# ============================================================
# 6. Support polygon and stability margin
# ============================================================

def convex_hull(points):

    points = sorted(
        set(map(tuple, points))
    )

    if len(points) < 3:

        return np.asarray(points)

    def cross(a, b, c):

        return (
            (b[0] - a[0]) * (c[1] - a[1])
            - (b[1] - a[1]) * (c[0] - a[0])
        )

    lower = []

    for p in points:

        while (
            len(lower) >= 2
            and cross(
                lower[-2],
                lower[-1],
                p
            ) <= 0
        ):

            lower.pop()

        lower.append(p)

    upper = []

    for p in reversed(points):

        while (
            len(upper) >= 2
            and cross(
                upper[-2],
                upper[-1],
                p
            ) <= 0
        ):

            upper.pop()

        upper.append(p)

    return np.asarray(
        lower[:-1] + upper[:-1]
    )


def halfplanes(points):

    points = np.asarray(points)

    if len(points) < 3:

        raise ValueError(
            "Degenerate support polygon"
        )

    center = points.mean(axis=0)

    theta = np.arctan2(
        points[:, 1] - center[1],
        points[:, 0] - center[0]
    )

    p = points[np.argsort(theta)]

    edges = np.roll(
        p, -1, axis=0
    ) - p

    lengths = np.linalg.norm(
        edges, axis=1
    )

    if np.min(lengths) < 1e-9:

        raise ValueError(
            "Degenerate polygon edge"
        )

    normals = np.column_stack(
        (-edges[:, 1], edges[:, 0])
    ) / lengths[:, None]

    offsets = np.sum(
        normals * p,
        axis=1
    )

    if np.min(
        normals @ center - offsets
    ) <= 1e-9:

        raise ValueError(
            "Degenerate support polygon"
        )

    return p, normals, offsets


def support_margin(point, points):

    hull = convex_hull(points)

    if len(hull) < 3:

        return float("nan")

    try:

        _, normals, offsets = halfplanes(hull)

        return float(
            np.min(
                normals @ point - offsets
            )
        )

    except ValueError:

        return float("nan")


def project_safe_com(
    point,
    triangle,
    clearance
):

    p, normals, offsets = halfplanes(
        triangle
    )

    lengths = np.linalg.norm(

        np.roll(p, -1, axis=0)
        - np.roll(p, 1, axis=0),

        axis=1
    )

    incenter = np.average(

        p,

        axis=0,

        weights=lengths

    )

    max_clearance = np.min(

        normals @ incenter - offsets

    )

    clearance = min(

        clearance,

        0.95 * max_clearance

    )

    offsets = offsets + clearance

    candidates = [

        point,

        incenter

    ]

    for i in range(3):

        projected = point + (

            offsets[i]
            - normals[i] @ point

        ) * normals[i]

        candidates.append(projected)

    for i in range(3):

        for j in range(i + 1, 3):

            matrix = normals[[i, j]]

            if abs(
                np.linalg.det(matrix)
            ) > 1e-10:

                candidates.append(

                    np.linalg.solve(

                        matrix,

                        offsets[[i, j]]

                    )

                )

    valid = [

        p for p in candidates

        if np.all(

            normals @ p

            >= offsets - 1e-9

        )

    ]

    return min(

        valid,

        key=lambda p: np.linalg.norm(
            p - point
        )

    ).copy()


# ============================================================
# 7. Swing-foot trajectory
# ============================================================

def swing_trajectory(start, end, u):

    u = float(
        np.clip(u, 0.0, 1.0)
    )

    p = start + (

        end - start

    ) * smooth(u)

    apex = end[2] + LIFT_M

    if u <= 0.5:

        p[2] = start[2] + (

            apex - start[2]

        ) * smooth(2.0 * u)

    else:

        p[2] = apex + (

            end[2] - apex

        ) * smooth(2.0 * u - 1.0)

    return p


# ============================================================
# 8. Adaptive unloading controller
# ============================================================

class AdaptiveUnloader:

    def __init__(
        self,
        config,
        robot_weight
    ):

        self.config = config

        self.threshold = (

            config["force_fraction"]

            * robot_weight / 4.0

        )

        self.reset()

    def reset(self):

        self.height = 0.0

        self.peak_height = 0.0

        self.hold_time = 0.0

    def update(
        self,
        elapsed,
        foot_force,
        support_valid
    ):

        ramp = self.config["ramp"]

        max_height = self.config["zmax"]

        base_height = min(

            0.012,

            max_height

        ) * smooth(

            elapsed / ramp

        )

        self.height = max(

            self.height,

            base_height

        )

        if elapsed >= ramp and support_valid:

            force_error = max(

                0.0,

                foot_force - self.threshold

            )

            if force_error > 0:

                velocity = min(

                    0.020,

                    0.002 + 0.002 * force_error

                )

                self.height += velocity * DT

        self.height = min(

            self.height,

            max_height

        )

        self.peak_height = max(

            self.peak_height,

            self.height

        )

        if (

            support_valid

            and foot_force <= self.threshold

        ):

            self.hold_time += DT

        else:

            self.hold_time = 0.0

        ready = (

            elapsed >= ramp

            and self.hold_time >= UNLOAD_HOLD_S

        )

        timeout = (

            elapsed > self.config[
                "unload_timeout"
            ]

        )

        return self.height, ready, timeout


# ============================================================
# 9. CSV and plotting utilities
# ============================================================

def write_csv(
    path,
    rows,
    empty_fields=("step",)
):

    fields = list(

        dict.fromkeys(

            key

            for row in rows

            for key in row

        )

    )

    if not fields:

        fields = list(empty_fields)

    tmp = path.with_suffix(".csv.tmp")

    with tmp.open(

        "w",

        newline="",

        encoding="utf-8-sig"

    ) as file:

        writer = csv.DictWriter(

            file,

            fieldnames=fields

        )

        writer.writeheader()

        writer.writerows(rows)

    tmp.replace(path)


def save_figure(fig, folder, name):

    fig.tight_layout()

    for extension in ("png", "pdf"):

        fig.savefig(

            folder / f"{name}.{extension}",

            dpi=160,

            bbox_inches="tight"

        )

    plt.close(fig)


# ============================================================
# 10. Go2 model interface
# ============================================================

class Go2:

    def __init__(self):

        self.model = mujoco.MjModel.from_xml_path(

            str(MODEL_PATH)

        )

        self.data = mujoco.MjData(self.model)

        self.ik_data = mujoco.MjData(self.model)

        m = self.model

        d = self.data

        m.opt.timestep = DT

        m.opt.gravity[:] = [0, 0, -9.81]

        def find_id(kind, name):

            index = mujoco.mj_name2id(

                m, kind, name

            )

            if index < 0:

                raise RuntimeError(

                    f"Missing model object: {name}"

                )

            return index

        self.joint_ids = np.array([

            find_id(

                mujoco.mjtObj.mjOBJ_JOINT,

                name

            )

            for name in JOINT_NAMES

        ])

        self.qi = m.jnt_qposadr[
            self.joint_ids
        ]

        self.vi = m.jnt_dofadr[
            self.joint_ids
        ]

        actuator_ids = []

        for joint in self.joint_ids:

            ids = np.flatnonzero(

                (

                    m.actuator_trntype

                    == mujoco.mjtTrn.mjTRN_JOINT

                )

                & (

                    m.actuator_trnid[:, 0]

                    == joint

                )

            )

            if len(ids) != 1:

                raise RuntimeError(

                    "Expected one torque motor per joint"

                )

            actuator_ids.append(ids[0])

        self.ai = np.array(actuator_ids)

        a = self.ai

        if not (

            np.allclose(
                m.actuator_gear[a, 0], 1
            )

            and np.allclose(
                m.actuator_gainprm[a, 0], 1
            )

            and np.all(

                m.actuator_gaintype[a]

                == mujoco.mjtGain.mjGAIN_FIXED

            )

            and np.all(

                m.actuator_biastype[a]

                == mujoco.mjtBias.mjBIAS_NONE

            )

            and np.all(

                m.actuator_dyntype[a]

                == mujoco.mjtDyn.mjDYN_NONE

            )

        ):

            raise RuntimeError(

                "Model must use direct torque actuators"

            )

        free_joints = np.flatnonzero(

            m.jnt_type

            == mujoco.mjtJoint.mjJNT_FREE

        )

        if len(free_joints) != 1:

            raise RuntimeError(

                "Expected one floating base"

            )

        self.base_qpos = int(

            m.jnt_qposadr[free_joints[0]]

        )

        self.body_id = int(

            m.jnt_bodyid[free_joints[0]]

        )

        self.foot_ids = np.array([

            find_id(

                mujoco.mjtObj.mjOBJ_GEOM,

                leg

            )

            for leg in LEGS

        ])

        self.foot_bodies = m.geom_bodyid[
            self.foot_ids
        ]

        self.floor_id = find_id(

            mujoco.mjtObj.mjOBJ_GEOM,

            "floor"

        )

        self.foot_lookup = {

            int(g): i

            for i, g in enumerate(
                self.foot_ids
            )

        }

        j = self.joint_ids

        self.qmin = np.where(

            m.jnt_limited[j],

            m.jnt_range[j, 0],

            -np.inf

        )

        self.qmax = np.where(

            m.jnt_limited[j],

            m.jnt_range[j, 1],

            np.inf

        )

        self.tau_min = np.maximum(

            np.where(

                m.actuator_ctrllimited[a],

                m.actuator_ctrlrange[a, 0],

                -np.inf

            ),

            np.where(

                m.actuator_forcelimited[a],

                m.actuator_forcerange[a, 0],

                -np.inf

            )

        )

        self.tau_max = np.minimum(

            np.where(

                m.actuator_ctrllimited[a],

                m.actuator_ctrlrange[a, 1],

                np.inf

            ),

            np.where(

                m.actuator_forcelimited[a],

                m.actuator_forcerange[a, 1],

                np.inf

            )

        )

        key = mujoco.mj_name2id(

            m,

            mujoco.mjtObj.mjOBJ_KEY,

            "home"

        )

        if key >= 0:

            mujoco.mj_resetDataKeyframe(
                m, d, key
            )

        else:

            mujoco.mj_resetData(m, d)

            b = self.base_qpos

            d.qpos[b:b + 7] = [

                0, 0, STAND_HEIGHT,

                1, 0, 0, 0

            ]

            d.qpos[self.qi] = np.tile(

                [0, 0.9, -1.8],

                4

            )

        d.qvel[:] = 0

        d.ctrl[:] = 0

        mujoco.mj_forward(m, d)

        self.home = d.qpos.copy()

        self.initial_xy = self.base()[:2]

        self.initial_yaw = self.angles()[2]

        self.anchors = self.feet()

        self.weight = (

            m.body_subtreemass[
                self.body_id
            ]

            * 9.81

        )

    def base(self):

        b = self.base_qpos

        return self.data.qpos[
            b:b + 3
        ].copy()

    def angles(self):

        b = self.base_qpos

        return quat_to_euler(

            self.data.qpos[b + 3:b + 7]

        )

    def feet(self):

        return self.data.geom_xpos[
            self.foot_ids
        ].copy()

    def com(self):

        return self.data.subtree_com[
            self.body_id, :2
        ].copy()


    # ========================================================
    # Damped least squares inverse kinematics
    # ========================================================

    def solve_ik(

        self,

        height,

        roll,

        pitch,

        yaw,

        xy,

        targets,

        q_seed

    ):

        m = self.model

        d = self.ik_data

        b = self.base_qpos

        d.qpos[:] = self.home

        d.qvel[:] = 0

        d.qpos[b:b + 3] = [

            xy[0],

            xy[1],

            height

        ]

        d.qpos[b + 3:b + 7] = (

            euler_to_quat(

                roll,

                pitch,

                yaw

            )

        )

        q = np.clip(

            q_seed.copy(),

            self.qmin,

            self.qmax

        )

        jp = np.zeros((3, m.nv))

        jr = np.zeros((3, m.nv))

        damping = 0.015

        for iteration in range(51):

            d.qpos[self.qi] = q

            mujoco.mj_kinematics(m, d)

            mujoco.mj_comPos(m, d)

            actual = d.geom_xpos[
                self.foot_ids
            ]

            error = targets - actual

            residual = float(

                np.max(

                    np.linalg.norm(

                        error,

                        axis=1

                    )

                )

            )

            if residual <= 0.0001:

                return (

                    q,

                    True,

                    residual,

                    iteration

                )

            if iteration == 50:

                break

            jacobian = np.zeros(
                (12, 12)
            )

            for i in range(4):

                mujoco.mj_jac(

                    m,

                    d,

                    jp,

                    jr,

                    actual[i],

                    int(self.foot_bodies[i])

                )

                jacobian[

                    3 * i:3 * i + 3

                ] = jp[:, self.vi]

            matrix = (

                jacobian @ jacobian.T

                + damping ** 2

                * np.eye(12)

            )

            dq = jacobian.T @ np.linalg.solve(

                matrix,

                error.ravel()

            )

            dq = np.clip(

                dq,

                -0.15,

                0.15

            )

            q = np.clip(

                q + dq,

                self.qmin,

                self.qmax

            )

        return q, False, residual, 50


    # ========================================================
    # Crouching initialization
    # ========================================================

    def crouch(self):

        q, ok, residual, _ = self.solve_ik(

            CROUCH_HEIGHT,

            0,

            0,

            self.initial_yaw,

            self.initial_xy,

            self.anchors,

            self.home[self.qi]

        )

        if not ok:

            raise RuntimeError(

                f"Crouch IK failed: "

                f"{1000 * residual:.3f} mm"

            )

        mujoco.mj_resetData(

            self.model,

            self.data

        )

        self.data.qpos[:] = self.home

        self.data.qpos[

            self.base_qpos + 2

        ] = CROUCH_HEIGHT

        self.data.qpos[self.qi] = q

        mujoco.mj_forward(

            self.model,

            self.data

        )

        return q


    # ========================================================
    # Real contact force measurement
    # ========================================================

    def contacts(self):

        grf = np.zeros((4, 3))

        wrench = np.zeros(6)

        nonfoot_contact = False

        for i in range(self.data.ncon):

            contact = self.data.contact[i]

            if contact.efc_address < 0:

                continue

            a = int(contact.geom1)

            b = int(contact.geom2)

            if (

                a == self.floor_id

                and b in self.foot_lookup

            ):

                leg = self.foot_lookup[b]

                sign = 1

            elif (

                b == self.floor_id

                and a in self.foot_lookup

            ):

                leg = self.foot_lookup[a]

                sign = -1

            else:

                if (

                    a == self.floor_id

                    or b == self.floor_id

                ):

                    nonfoot_contact = True

                continue

            mujoco.mj_contactForce(

                self.model,

                self.data,

                i,

                wrench

            )

            rotation = np.asarray(

                contact.frame

            ).reshape(3, 3)

            grf[leg] += (

                sign

                * rotation.T

                @ wrench[:3]

            )

        return grf, nonfoot_contact


# ============================================================
# 11. Complete stepping experiment
# ============================================================

def run_experiment(

    config,

    cycles_requested,

    deadline=float("inf"),

    folder=None,

    use_viewer=False

):

    detailed = folder is not None

    if detailed:

        folder.mkdir(

            parents=True,

            exist_ok=True

        )

    robot = Go2()

    m = robot.model

    d = robot.data

    unloader = AdaptiveUnloader(

        config,

        robot.weight

    )

    q_previous = robot.crouch()

    q_start = q_previous.copy()

    q_end = q_previous.copy()

    q_filtered = d.qpos[robot.qi].copy()

    v_filtered = d.qvel[robot.vi].copy()

    anchors = robot.anchors.copy()

    xy = robot.initial_xy.copy()

    xy_start = xy.copy()

    xy_goal = xy.copy()

    yaw0 = robot.initial_yaw

    origin = None

    com0 = None

    fixed_feet = None

    bias = np.zeros(2)

    compensation = np.zeros((4, 2))

    clearance = np.full(

        4,

        config["clearance"]

    )

    planned_com = np.zeros(2)

    integral = np.zeros(5)

    previous_tau = np.zeros(12)

    jp = np.zeros((3, m.nv))

    jr = np.zeros((3, m.nv))

    old_feet = robot.feet()

    foot_velocity = np.zeros((4, 3))

    previous_contact = np.zeros(

        4,

        dtype=bool

    )

    stance_origin = old_feet.copy()

    slip_path = np.zeros(4)

    slip_peak = np.zeros(4)

    history = []

    steps = []

    cycles = []

    attempts = []

    phase = "initialize"

    entered = 0.0

    step_index = 0

    reason = ""

    gate = 0.0

    airborne = 0.0

    lift = 0.0

    lost = 0.0

    impact = 0.0

    error_sq = 0.0

    error_n = 0

    min_margin = np.inf

    overall_margin = np.inf

    planned_margin = float("nan")

    start = None

    swing_start = None

    landing = None

    unload_force = float("nan")

    unload_time = 0.0

    prelift_force = float("nan")

    ik_failures = 0

    consecutive_ik_failures = 0

    low_support = 0

    other_touch = 0

    contact_counts = np.zeros(

        5,

        dtype=int

    )

    peak_rate = 0.0

    peak_angle = 0.0

    height_sum = 0.0

    height_n = 0

    max_stance_drift = 0.0

    cycle_sum = np.zeros(2)

    cycle_n = 0

    attempt_open = False

    last_margin = float("nan")

    last_grf = np.zeros((4, 3))

    last_contact = np.zeros(

        4,

        dtype=bool

    )

    walk_end = None

    t = 0.0

    total_steps = 4 * cycles_requested


    # --------------------------------------------------------
    # FSM state transition
    # --------------------------------------------------------

    def enter(name, now):

        nonlocal phase, entered, gate

        phase = name

        entered = now

        gate = 0.0

        if detailed:

            print(

                f"{now:8.3f}s "

                f"{name:12s} "

                f"step={step_index + 1}",

                flush=True

            )


    # --------------------------------------------------------
    # Prepare next step
    # --------------------------------------------------------

    def prepare(now, body, com, feet):

        nonlocal xy_start, xy_goal

        nonlocal planned_com, planned_margin

        nonlocal airborne, lift, lost, impact

        nonlocal error_sq, error_n, min_margin

        nonlocal unload_force, unload_time

        nonlocal start, landing, prelift_force

        nonlocal attempt_open

        leg = ORDER[step_index % 4]

        support = np.arange(4) != leg

        triangle = feet[support, :2]

        triangle_center = triangle.mean(

            axis=0

        )

        stance_drift = np.mean(

            (feet - fixed_feet)[support, :2],

            axis=0

        )

        desired_com = (

            0.8 * triangle_center

            + 0.2 * com0

            + bias

            - limit_norm(

                0.4 * stance_drift,

                0.015

            )

        )

        planned_com = project_safe_com(

            desired_com,

            triangle,

            clearance[leg]

        )

        planned_margin = 1000 * support_margin(

            planned_com,

            triangle

        )

        xy_start = xy.copy()

        xy_goal = (

            body[:2] +

            planned_com - com

        )

        airborne = 0.0

        lift = 0.0

        lost = 0.0

        impact = 0.0

        error_sq = 0.0

        error_n = 0

        min_margin = np.inf

        unload_force = float("nan")

        prelift_force = float("nan")

        unload_time = 0.0

        start = None

        landing = None

        attempt_open = True

        unloader.reset()

        enter("shift", now)


    # --------------------------------------------------------
    # Attempt logging
    # --------------------------------------------------------

    def attempt_row(status, leg):

        return dict(

            step=step_index + 1,

            cycle=step_index // 4 + 1,

            leg=LEGS[leg],

            status=status,

            phase=phase,

            time=t,

            reason=reason,

            planned_margin_mm=planned_margin,

            min_margin_mm=(

                1000 * min_margin

                if np.isfinite(min_margin)

                else float("nan")

            ),

            current_margin_mm=1000 * last_margin,

            contacts=int(last_contact.sum()),

            support_contacts=int(

                last_contact[

                    np.arange(4) != leg

                ].sum()

            ),

            lift_mm=1000 * lift,

            airborne_s=airborne,

            swing_leg_grf_N=float(

                last_grf[leg, 2]

            ),

            unload_force_N=unload_force,

            unload_threshold_N=unloader.threshold,

            unload_time_s=unload_time,

            unload_z_mm=1000 * unloader.peak_height

        )


    # --------------------------------------------------------
    # MuJoCo viewer
    # --------------------------------------------------------

    if use_viewer:

        from mujoco import viewer

        context = viewer.launch_passive(m, d)

    else:

        context = nullcontext(None)

    try:

        with context as vis:

            if vis is not None:

                with vis.lock():

                    vis.cam.type = (

                        mujoco.mjtCamera.mjCAMERA_TRACKING

                    )

                    vis.cam.trackbodyid = (

                        robot.body_id

                    )

                    vis.cam.distance = 1.6

                    vis.cam.azimuth = 135

                    vis.cam.elevation = -20

                vis.sync()

            wall_start = time.perf_counter()

            max_ticks = int(

                (

                    16

                    + total_steps * (

                        SHIFT_S

                        + SWING_S

                        + config["unload_timeout"]

                        + 5.0

                    )

                ) / DT

            )

            for k in range(max_ticks):

                t = k * DT

                if (

                    k % 100 == 0

                    and time.time() >= deadline

                ):

                    reason = "Budget expired"

                    break

                if (

                    vis is not None

                    and not vis.is_running()

                ):

                    reason = "Viewer closed by user"

                    break

                body = robot.base()

                angles = robot.angles()

                feet = robot.feet()

                com = robot.com()

                grf, other = robot.contacts()

                contact = grf[:, 2] > CONTACT_N

                leg = ORDER[step_index % 4]

                support = np.arange(4) != leg

                sm = support_margin(

                    com,

                    feet[support, :2]

                )

                last_margin = sm

                last_grf = grf.copy()

                last_contact = contact.copy()

                elapsed = t - entered

                h = CROUCH_HEIGHT + (

                    STAND_HEIGHT - CROUCH_HEIGHT

                ) * smooth(

                    (t - 3.0) / 4.0

                )

                target = anchors.copy()

                delta_foot = feet - old_feet

                foot_velocity += 0.17 * (

                    delta_foot / DT

                    - foot_velocity

                )

                if (

                    not np.all(np.isfinite(d.qpos))

                    or not np.all(np.isfinite(d.qvel))

                    or body[2] < 0.10

                    or max(abs(angles[:2]))

                    > np.deg2rad(45)

                ):

                    reason = "Fall or invalid state"

                    break


                # ============================================
                # Online experiment statistics
                # ============================================

                if phase in ACTIVE_PHASES:

                    contact_counts[

                        int(contact.sum())

                    ] += 1

                    low_support += int(

                        contact.sum() < 3

                    )

                    other_touch += int(other)

                    height_sum += (

                        1000 * (body[2] - h)

                    ) ** 2

                    height_n += 1

                    peak_angle = max(

                        peak_angle,

                        float(

                            np.degrees(

                                max(abs(angles[:2]))

                            )

                        )

                    )

                    cycle_sum += com

                    cycle_n += 1

                    max_stance_drift = max(

                        max_stance_drift,

                        float(

                            1000 * np.max(

                                np.linalg.norm(

                                    (

                                        feet - fixed_feet

                                    )[support, :2],

                                    axis=1

                                )

                            )

                        )

                    )

                    stance_mask = contact.copy()

                    if phase in (

                        "unload",

                        "swing",

                        "landing"

                    ):

                        stance_mask[leg] = False

                    new_contact = (

                        contact & ~previous_contact

                    )

                    stance_origin[new_contact] = (

                        feet[new_contact]

                    )

                    continuous = (

                        stance_mask & previous_contact

                    )

                    slip_path[continuous] += (

                        np.linalg.norm(

                            delta_foot[continuous, :2],

                            axis=1

                        )

                    )

                    displacement = np.linalg.norm(

                        feet[:, :2]

                        - stance_origin[:, :2],

                        axis=1

                    )

                    slip_peak[stance_mask] = np.maximum(

                        slip_peak[stance_mask],

                        displacement[stance_mask]

                    )

                old_feet = feet.copy()

                previous_contact = contact.copy()


                # ============================================
                # State 1: Initialize and stand up
                # ============================================

                if phase == "initialize" and t >= 9:

                    if not np.all(contact):

                        reason = "Initial contact failed"

                        break

                    origin = body.copy()

                    com0 = com.copy()

                    fixed_feet = feet.copy()

                    anchors = fixed_feet.copy()

                    stance_origin = fixed_feet.copy()

                    yaw0 = angles[2]

                    prepare(

                        t, body, com, feet

                    )


                # ============================================
                # State 2: Shift body center of mass
                # ============================================

                elif phase == "shift":

                    xy = xy_start + (

                        xy_goal - xy_start

                    ) * smooth(

                        elapsed / SHIFT_S

                    )

                    if elapsed >= SHIFT_S:

                        enter("verify", t)


                # ============================================
                # State 3: Verify support stability
                # ============================================

                elif phase == "verify":

                    valid = (

                        np.all(contact)

                        and sm >= MIN_VERIFY_MARGIN

                    )

                    gate = (

                        gate + DT

                        if valid

                        else 0.0

                    )

                    if gate >= VERIFY_HOLD_S:

                        start = feet[leg].copy()

                        landing = fixed_feet[leg].copy()

                        landing[:2] -= (

                            compensation[leg]

                        )

                        prelift_force = float(

                            grf[leg, 2]

                        )

                        target[leg] = start

                        unloader.reset()

                        enter("unload", t)

                    elif elapsed > VERIFY_TIMEOUT_S:

                        reason = "Pre-lift support gate failed"

                        break


                # ============================================
                # State 4: Adaptive active unloading
                # ============================================

                elif phase == "unload":

                    valid = (

                        np.all(contact[support])

                        and sm >= MIN_UNLOAD_MARGIN

                    )

                    height, ready, timeout = (

                        unloader.update(

                            elapsed,

                            grf[leg, 2],

                            valid

                        )

                    )

                    target[leg] = start.copy()

                    target[leg, 2] += height

                    airborne += (

                        DT if not contact[leg]

                        else 0.0

                    )

                    lift = max(

                        lift,

                        float(

                            feet[leg, 2] - start[2]

                        )

                    )

                    lost = (

                        lost + DT

                        if (

                            not np.all(contact[support])

                            or not sm >= 0

                        )

                        else 0.0

                    )

                    if lost > SUPPORT_LOSS_TIMEOUT:

                        reason = "Unloading support lost"

                        unload_time = elapsed

                        unload_force = float(

                            grf[leg, 2]

                        )

                        break

                    if ready:

                        unload_force = float(

                            grf[leg, 2]

                        )

                        unload_time = elapsed

                        swing_start = target[leg].copy()

                        enter("swing", t)

                    elif timeout:

                        unload_force = float(

                            grf[leg, 2]

                        )

                        unload_time = elapsed

                        reason = "Adaptive unloading timeout"

                        break


                # ============================================
                # State 5: Swing
                # ============================================

                elif phase == "swing":

                    target[leg] = swing_trajectory(

                        swing_start,

                        landing,

                        elapsed / SWING_S

                    )

                    airborne += (

                        DT if not contact[leg]

                        else 0.0

                    )

                    lift = max(

                        lift,

                        float(

                            feet[leg, 2] - start[2]

                        )

                    )

                    error_sq += float(

                        np.sum(

                            (

                                feet[leg]

                                - target[leg]

                            ) ** 2

                        )

                    )

                    error_n += 1

                    if np.isfinite(sm):

                        min_margin = min(

                            min_margin,

                            sm

                        )

                    else:

                        min_margin = -np.inf

                    overall_margin = min(

                        overall_margin,

                        min_margin

                    )

                    lost = (

                        lost + DT

                        if (

                            not np.all(contact[support])

                            or not sm >= 0

                        )

                        else 0.0

                    )

                    if lost > SUPPORT_LOSS_TIMEOUT:

                        reason = "Swing support lost"

                        break

                    if elapsed >= SWING_S:

                        enter("landing", t)


                # ============================================
                # State 6: Landing
                # ============================================

                elif phase == "landing":

                    target[leg] = landing

                    impact = max(

                        impact,

                        float(grf[leg, 2])

                    )

                    gate = (

                        gate + DT

                        if np.all(contact)

                        else 0.0

                    )

                    if gate >= LANDING_HOLD_S:

                        if (

                            airborne < MIN_AIRBORNE_TIME

                            or lift < MIN_ACTUAL_LIFT

                        ):

                            reason = "Insufficient actual lift"

                            break

                        drift = (

                            feet[leg, :2]

                            - fixed_feet[leg, :2]

                        )

                        landing_error = (

                            feet[leg, :2]

                            - landing[:2]

                        )

                        steps.append(dict(

                            step=step_index + 1,

                            cycle=step_index // 4 + 1,

                            leg=LEGS[leg],

                            lift_mm=1000 * lift,

                            airborne_s=airborne,

                            rmse_mm=1000 * np.sqrt(

                                error_sq / max(1, error_n)

                            ),

                            min_margin_mm=1000 * min_margin,

                            planned_margin_mm=planned_margin,

                            foot_drift_mm=1000 * np.linalg.norm(

                                drift

                            ),

                            landing_error_mm=1000 * np.linalg.norm(

                                landing_error

                            ),

                            foot_dx_mm=1000 * (

                                feet[leg, 0] - start[0]

                            ),

                            foot_dy_mm=1000 * (

                                feet[leg, 1] - start[1]

                            ),

                            prelift_grf_N=prelift_force,

                            unload_force_N=unload_force,

                            unload_threshold_N=unloader.threshold,

                            unload_time_s=unload_time,

                            unload_z_mm=1000 * unloader.peak_height,

                            landing_peak_N=impact

                        ))

                        attempts.append(

                            attempt_row(

                                "completed",

                                leg

                            )

                        )

                        attempt_open = False

                        compensation[leg] = np.clip(

                            compensation[leg]

                            + FOOT_KI * drift,

                            -FOOT_COMP_MAX,

                            FOOT_COMP_MAX

                        )

                        anchors[leg] = landing

                        target = anchors.copy()

                        stance_origin[leg] = feet[leg]

                        # Adaptive CoM margin adjustment

                        if (

                            min_margin < 0.035

                            or lift < 0.025

                            or unload_time > 0.7

                        ):

                            clearance[leg] += 0.005

                        elif (

                            min_margin > 0.045

                            and lift >= 0.027

                        ):

                            clearance[leg] -= 0.002

                        clearance[leg] = np.clip(

                            clearance[leg],

                            config["clearance"],

                            0.075

                        )

                        step_index += 1


                        # ------------------------------------
                        # Cycle-level drift feedback
                        # ------------------------------------

                        if step_index % 4 == 0:

                            avg_com = (

                                cycle_sum

                                / max(cycle_n, 1)

                            )

                            bias = np.clip(

                                -0.8 * (avg_com - com0),

                                -0.035,

                                0.035

                            )

                            cycle_row = dict(

                                cycle=step_index // 4,

                                time=t,

                                dx_mm=1000 * (

                                    body[0] - origin[0]

                                ),

                                dy_mm=1000 * (

                                    body[1] - origin[1]

                                ),

                                cycle_mean_com_drift_mm=(

                                    1000

                                    * np.linalg.norm(

                                        avg_com - com0

                                    )

                                ),

                                max_foot_drift_mm=(

                                    1000 * np.max(

                                        np.linalg.norm(

                                            feet[:, :2]

                                            - fixed_feet[:, :2],

                                            axis=1

                                        )

                                    )

                                ),

                                yaw_drift_deg=np.degrees(

                                    wrap_angle(

                                        angles[2] - yaw0

                                    )

                                ),

                                bias_x_mm=1000 * bias[0],

                                bias_y_mm=1000 * bias[1]

                            )

                            for i, name in enumerate(LEGS):

                                cycle_row[

                                    f"slip_path_{name}_mm"

                                ] = 1000 * slip_path[i]

                            cycles.append(cycle_row)

                            cycle_sum = np.zeros(2)

                            cycle_n = 0

                            if detailed:

                                write_csv(

                                    folder / "steps.csv",

                                    steps

                                )

                                write_csv(

                                    folder / "cycles.csv",

                                    cycles

                                )

                                write_csv(

                                    folder / "attempts.csv",

                                    attempts

                                )


                        # ------------------------------------
                        # Cycle completion
                        # ------------------------------------

                        if step_index >= total_steps:

                            walk_end = t

                            xy_start = xy.copy()

                            xy_goal = (

                                body[:2]

                                + feet[:, :2].mean(axis=0)

                                - com

                            )

                            original_com_target = (

                                com

                                + origin[:2]

                                - body[:2]

                            )

                            if support_margin(

                                original_com_target,

                                feet[:, :2]

                            ) >= 0.02:

                                xy_goal = origin[:2].copy()

                            enter("final", t)

                        else:

                            prepare(

                                t,

                                body,

                                com,

                                feet

                            )

                    elif elapsed > LANDING_TIMEOUT_S:

                        reason = "Landing timeout"

                        break


                # ============================================
                # State 7: Final stabilization
                # ============================================

                elif phase == "final":

                    xy = xy_start + (

                        xy_goal - xy_start

                    ) * smooth(

                        elapsed / 3.0

                    )

                    if elapsed >= 5.0:

                        if not np.all(contact):

                            reason = "Final contact failed"

                        break


                # ============================================
                # Body PI controller: 100 Hz
                # ============================================

                residual = float("nan")

                iterations = -1

                if k % BODY_INTERVAL == 0:

                    com_correction = np.zeros(2)

                    if phase in (

                        "verify",

                        "unload",

                        "swing",

                        "landing"

                    ):

                        com_correction = limit_norm(

                            0.45 * (planned_com - com),

                            0.012

                        )

                    yaw_target = yaw0 + np.clip(

                        0.65 * wrap_angle(

                            yaw0 - angles[2]

                        ),

                        -0.08,

                        0.08

                    )

                    xy_reference = (

                        xy + com_correction

                    )

                    error = np.r_[

                        h - body[2],

                        -angles[:2],

                        xy_reference - body[:2]

                    ]

                    integral = np.clip(

                        integral + error * BODY_DT,

                        -INTEGRAL_LIMIT,

                        INTEGRAL_LIMIT

                    )

                    correction = np.clip(

                        BODY_KP * error

                        + BODY_KI * integral,

                        -CORRECTION_LIMIT,

                        CORRECTION_LIMIT

                    )

                    q_new, ok, residual, iterations = (

                        robot.solve_ik(

                            np.clip(

                                h + correction[0],

                                0.14,

                                0.34

                            ),

                            correction[1],

                            correction[2],

                            yaw_target,

                            xy_reference + correction[3:],

                            target,

                            q_previous

                        )

                    )

                    if not ok:

                        ik_failures += 1

                        consecutive_ik_failures += 1

                        q_new = q_previous.copy()

                    else:

                        consecutive_ik_failures = 0

                    if consecutive_ik_failures >= 20:

                        reason = "Repeated IK failure"

                        break

                    q_start = q_previous.copy()

                    q_end = q_new.copy()

                    q_previous = q_new.copy()


                # ============================================
                # Joint PD: 1000 Hz
                # ============================================

                alpha_interp = (

                    k % BODY_INTERVAL

                ) / BODY_INTERVAL

                q_desired = q_start + (

                    q_end - q_start

                ) * alpha_interp

                dq_desired = (

                    q_end - q_start

                ) / BODY_DT

                q_filtered += ALPHA * (

                    d.qpos[robot.qi]

                    - q_filtered

                )

                v_filtered += ALPHA * (

                    d.qvel[robot.vi]

                    - v_filtered

                )

                raw_tau = (

                    KP * (q_desired - q_filtered)

                    + KD * (dq_desired - v_filtered)

                )


                # ============================================
                # Swing Cartesian force feedback
                # ============================================

                if phase == "swing":

                    u = float(np.clip(

                        (t - entered) / SWING_S,

                        0.0,

                        1.0

                    ))

                    blend = (

                        smooth(u / 0.15)

                        * smooth((1 - u) / 0.15)

                    )

                    sl = slice(

                        3 * leg,

                        3 * leg + 3

                    )

                    raw_tau[sl] += (

                        blend * d.qfrc_bias[

                            robot.vi[sl]

                        ]

                    )

                    mujoco.mj_jac(

                        m,

                        d,

                        jp,

                        jr,

                        feet[leg],

                        int(robot.foot_bodies[leg])

                    )

                    force = np.clip(

                        SWING_Z_KP * (

                            target[leg] - feet[leg]

                        ),

                        -15.0,

                        15.0

                    )

                    du = DT / SWING_S

                    u_before = max(0.0, u - du)

                    u_after = min(1.0, u + du)

                    p_before = swing_trajectory(

                        swing_start,

                        landing,

                        u_before

                    )

                    p_after = swing_trajectory(

                        swing_start,

                        landing,

                        u_after

                    )

                    vel_reference = (

                        p_after[:2]

                        - p_before[:2]

                    ) / max(

                        DT,

                        (u_after - u_before) * SWING_S

                    )

                    force[:2] = limit_norm(

                        config["swing_kp"] * (

                            target[leg, :2]

                            - feet[leg, :2]

                        )

                        + SWING_XY_KD * (

                            vel_reference

                            - foot_velocity[leg, :2]

                        ),

                        SWING_FORCE_MAX

                    )

                    swing_tau = (

                        jp[:, robot.vi[sl]].T

                        @ force

                    )

                    raw_tau[sl] += blend * np.clip(

                        swing_tau,

                        -SWING_TAU_MAX,

                        SWING_TAU_MAX

                    )


                # ============================================
                # Stance-foot drift compensation
                # ============================================

                if (

                    phase in ACTIVE_PHASES

                    and config["stance_kp"] > 0

                ):

                    for i in range(4):

                        if not contact[i]:

                            continue

                        if (

                            i == leg

                            and phase in (

                                "unload",

                                "swing",

                                "landing"

                            )

                        ):

                            continue

                        sl = slice(3 * i, 3 * i + 3)

                        mujoco.mj_jac(

                            m,

                            d,

                            jp,

                            jr,

                            feet[i],

                            int(robot.foot_bodies[i])

                        )

                        force_xy = (

                            config["stance_kp"] * (

                                target[i, :2]

                                - feet[i, :2]

                            )

                            - STANCE_XY_KD

                            * foot_velocity[i, :2]

                        )

                        force_cap = min(

                            STANCE_FORCE_MAX,

                            0.25 * max(

                                0.0,

                                grf[i, 2]

                            )

                        )

                        force_xy = limit_norm(

                            force_xy,

                            force_cap

                        )

                        stance_tau = (

                            jp[:2, robot.vi[sl]].T

                            @ force_xy

                        )

                        raw_tau[sl] += np.clip(

                            stance_tau,

                            -STANCE_TAU_MAX,

                            STANCE_TAU_MAX

                        )


                # ============================================
                # Torque saturation and rate limit
                # ============================================

                limited_tau = np.clip(

                    raw_tau,

                    robot.tau_min,

                    robot.tau_max

                )

                tau = previous_tau + np.clip(

                    limited_tau - previous_tau,

                    -TORQUE_RATE_LIMIT * DT,

                    TORQUE_RATE_LIMIT * DT

                )

                rate = np.max(

                    abs(tau - previous_tau)

                ) / DT

                peak_rate = max(

                    peak_rate,

                    float(rate)

                )

                previous_tau = tau.copy()

                d.ctrl[:] = 0

                d.ctrl[robot.ai] = tau


                # ============================================
                # Detailed data logging: 100 Hz
                # ============================================

                if detailed and k % BODY_INTERVAL == 0:

                    displacement = (

                        body[:2] - origin[:2]

                        if origin is not None

                        else np.full(2, np.nan)

                    )

                    row = dict(

                        time=t,

                        phase=phase,

                        step=min(

                            step_index + 1,

                            total_steps

                        ),

                        height=body[2],

                        height_ref=h,

                        base_x=body[0],

                        base_y=body[1],

                        dx_mm=1000 * displacement[0],

                        dy_mm=1000 * displacement[1],

                        roll_deg=np.degrees(angles[0]),

                        pitch_deg=np.degrees(angles[1]),

                        yaw_deg=np.degrees(

                            wrap_angle(

                                angles[2] - yaw0

                            )

                        ),

                        com_x=com[0],

                        com_y=com[1],

                        contacts=int(contact.sum()),

                        support_margin_mm=1000 * support_margin(

                            com,

                            feet[contact, :2]

                        ),

                        triangle_margin_mm=1000 * sm,

                        peak_rate=rate,

                        ik_residual_mm=1000 * residual,

                        ik_iterations=iterations,

                        nonfoot_contact=int(other),

                        swing_leg=LEGS[leg],

                        swing_leg_grf_N=grf[leg, 2],

                        unload_threshold_N=unloader.threshold,

                        unload_z_mm=1000 * unloader.height

                    )

                    for i, name in enumerate(LEGS):

                        row.update({

                            f"z_{name}": feet[i, 2],

                            f"zref_{name}": target[i, 2],

                            f"x_{name}": feet[i, 0],

                            f"y_{name}": feet[i, 1],

                            f"xref_{name}": target[i, 0],

                            f"yref_{name}": target[i, 1],

                            f"contact_{name}": int(contact[i]),

                            f"grf_{name}": grf[i, 2],

                            f"grfx_{name}": grf[i, 0],

                            f"grfy_{name}": grf[i, 1],

                            f"slip_{name}_mm": 1000 * slip_path[i],

                            f"slip_peak_{name}_mm": 1000 * slip_peak[i]

                        })

                    for j, name in enumerate(JOINT_NAMES):

                        row.update({

                            f"q_{name}": d.qpos[robot.qi[j]],

                            f"qd_{name}": q_desired[j],

                            f"dq_{name}": d.qvel[robot.vi[j]],

                            f"vd_{name}": dq_desired[j],

                            f"tau_{name}": tau[j]

                        })

                    for i, name in enumerate((

                        "height",

                        "roll",

                        "pitch",

                        "x",

                        "y"

                    )):

                        row[f"integral_{name}"] = integral[i]

                    history.append(row)


                # ============================================
                # Advance MuJoCo physics
                # ============================================

                mujoco.mj_step(m, d)

                mujoco.mj_forward(m, d)

                if vis is not None and k % 20 == 0:

                    vis.sync()

                    delay = (

                        wall_start

                        + (k + 1) * DT / VIEWER_SPEED

                        - time.perf_counter()

                    )

                    if delay > 0:

                        time.sleep(delay)

            else:

                reason = "Experiment timeout"

    except KeyboardInterrupt:

        reason = "Interrupted by user"


    # ========================================================
    # 12. Performance evaluation
    # ========================================================

    if attempt_open and reason:

        status = (

            "interrupted"

            if reason in (

                "Budget expired",

                "Interrupted by user",

                "Viewer closed by user"

            )

            else "failed"

        )

        attempts.append(

            attempt_row(

                status,

                ORDER[step_index % 4]

            )

        )

    completed = (

        not reason

        and step_index == total_steps

    )

    delta = (

        1000 * (

            robot.base()[:2]

            - origin[:2]

        )

        if origin is not None

        else np.full(2, np.nan)

    )

    height_rmse = (

        np.sqrt(height_sum / height_n)

        if height_n

        else float("nan")

    )

    final_yaw = np.degrees(

        wrap_angle(

            robot.angles()[2] - yaw0

        )

    )

    final_foot_drift = (

        1000 * np.max(

            np.linalg.norm(

                robot.feet()[:, :2]

                - fixed_feet[:, :2],

                axis=1

            )

        )

        if fixed_feet is not None

        else float("nan")

    )

    max_landing_drift = max(

        (

            row["foot_drift_mm"]

            for row in steps

        ),

        default=float("nan")

    )

    min_swing_margin = (

        1000 * overall_margin

        if overall_margin != np.inf

        else float("nan")

    )

    def avg(key):

        return mean([

            row[key]

            for row in steps

        ])

    qualified = bool(

        completed

        and ik_failures == 0

        and low_support == 0

        and other_touch == 0

        and np.linalg.norm(delta) <= 5

        and abs(final_yaw) <= 2

        and final_foot_drift <= 5

        and max_landing_drift <= 5

        and min_swing_margin >= 30

        and height_rmse <= 3

        and peak_angle <= 2

    )

    summary = dict(

        **config,

        success=bool(completed),

        qualified=qualified,

        reason=reason,

        failed_phase=phase if reason else "",

        budget_expired=reason == "Budget expired",

        steps_completed=step_index,

        cycles_completed=step_index // 4,

        requested_cycles=cycles_requested,

        final_dx_mm=float(delta[0]),

        final_dy_mm=float(delta[1]),

        final_drift_mm=float(

            np.linalg.norm(delta)

        ),

        final_yaw_deg=float(final_yaw),

        final_foot_drift_mm=float(

            final_foot_drift

        ),

        max_landing_foot_drift_mm=float(

            max_landing_drift

        ),

        max_stance_foot_drift_mm=float(

            max_stance_drift

        ),

        mean_cycle_com_drift_mm=mean([

            row["cycle_mean_com_drift_mm"]

            for row in cycles

        ]),

        height_rmse_mm=float(height_rmse),

        peak_roll_pitch_deg=float(peak_angle),

        mean_lift_mm=avg("lift_mm"),

        mean_foot_rmse_mm=avg("rmse_mm"),

        mean_landing_error_mm=avg(

            "landing_error_mm"

        ),

        mean_unload_time_s=avg(

            "unload_time_s"

        ),

        mean_unload_z_mm=avg(

            "unload_z_mm"

        ),

        min_swing_margin_mm=float(

            min_swing_margin

        ),

        ik_failures=ik_failures,

        peak_rate_Nm_s=peak_rate,

        support_below3_s=low_support * DT,

        nonfoot_contact_s=other_touch * DT,

        four_contact_pct=float(

            100 * contact_counts[4]

            / max(1, contact_counts.sum())

        ),

        three_contact_pct=float(

            100 * contact_counts[3]

            / max(1, contact_counts.sum())

        ),

        sim_time_s=t,

        walk_duration_s=(

            walk_end - 9.0

            if walk_end is not None

            else float("nan")

        )

    )

    for i, name in enumerate(LEGS):

        summary[f"slip_path_{name}_mm"] = (

            float(1000 * slip_path[i])

        )

        summary[f"slip_peak_{name}_mm"] = (

            float(1000 * slip_peak[i])

        )

    if detailed:

        print("Simulation ended. Saving results...")

        write_csv(

            folder / "summary.csv",

            [summary]

        )

        write_csv(

            folder / "steps.csv",

            steps

        )

        write_csv(

            folder / "cycles.csv",

            cycles,

            ("cycle",)

        )

        write_csv(

            folder / "attempts.csv",

            attempts

        )

        write_csv(

            folder / "history.csv",

            history,

            ("time",)

        )

        generate_figures(

            folder,

            history,

            cycles

        )

        print(summary, flush=True)

    return summary


# ============================================================
# 13. Generate scientific figures
# ============================================================

def generate_figures(

    folder,

    history,

    cycles

):

    if not history:

        return

    t = np.asarray([

        row["time"]

        for row in history

    ])

    plots = [

        (

            "01_Height",

            ["height", "height_ref"],

            "Height (m)"

        ),

        (

            "02_Foot_Z",

            [f"z_{leg}" for leg in LEGS],

            "Foot height (m)"

        ),

        (

            "03_Contact",

            [f"contact_{leg}" for leg in LEGS],

            "Contact"

        ),

        (

            "04_Support_Margin",

            [

                "support_margin_mm",

                "triangle_margin_mm"

            ],

            "Margin (mm)"

        ),

        (

            "05_GRF",

            [f"grf_{leg}" for leg in LEGS],

            "Force (N)"

        ),

        (

            "06_Body_Angles",

            [

                "roll_deg",

                "pitch_deg",

                "yaw_deg"

            ],

            "Angle (deg)"

        ),

        (

            "07_Torque_Rate",

            ["peak_rate"],

            "Torque rate (Nm/s)"

        ),

        (

            "08_Body_Drift",

            ["dx_mm", "dy_mm"],

            "Drift (mm)"

        ),

        (

            "10_IK_Residual",

            ["ik_residual_mm"],

            "IK residual (mm)"

        ),

        (

            "13_Stance_Slip_Path",

            [

                f"slip_{leg}_mm"

                for leg in LEGS

            ],

            "Stance travel proxy (mm)"

        ),

        (

            "14_Stance_Slip_Peak",

            [

                f"slip_peak_{leg}_mm"

                for leg in LEGS

            ],

            "Stance displacement (mm)"

        ),

        (

            "15_Unloading_Force",

            [

                "swing_leg_grf_N",

                "unload_threshold_N"

            ],

            "Force (N)"

        ),

        (

            "16_Horizontal_GRF",

            [

                f"grfx_{leg}" for leg in LEGS

            ] + [

                f"grfy_{leg}" for leg in LEGS

            ],

            "Horizontal force (N)"

        ),

        (

            "20_Adaptive_Unload_Height",

            ["unload_z_mm"],

            "Unload height (mm)"

        ),

        (

            "21_Body_PI_Integral",

            [

                f"integral_{name}"

                for name in (

                    "height", "roll",

                    "pitch", "x", "y"

                )

            ],

            "Integral"

        )

    ]

    for name, keys, ylabel in plots:

        fig, ax = plt.subplots(

            figsize=(11, 4)

        )

        for key in keys:

            ax.plot(

                t,

                [row[key] for row in history],

                label=key

            )

        ax.set_xlabel("Time (s)")

        ax.set_ylabel(ylabel)

        ax.grid(alpha=0.25)

        ax.legend(

            loc="upper right",

            ncol=2

        )

        save_figure(

            fig,

            folder,

            name

        )


    # --------------------------------------------------------
    # CoM trajectory
    # --------------------------------------------------------

    fig, ax = plt.subplots(

        figsize=(7, 6)

    )

    ax.plot(

        [row["com_x"] for row in history],

        [row["com_y"] for row in history]

    )

    ax.set_xlabel("World X (m)")

    ax.set_ylabel("World Y (m)")

    ax.set_aspect("equal")

    ax.grid(alpha=0.25)

    save_figure(

        fig,

        folder,

        "09_CoM_XY"

    )


    # --------------------------------------------------------
    # Drift versus cycle
    # --------------------------------------------------------

    if cycles:

        fig, ax = plt.subplots(

            figsize=(10, 4)

        )

        for key in (

            "cycle_mean_com_drift_mm",

            "max_foot_drift_mm",

            "dx_mm",

            "dy_mm"

        ):

            ax.plot(

                [row["cycle"] for row in cycles],

                [row[key] for row in cycles],

                "o-",

                label=key

            )

        ax.set_xlabel("Cycle")

        ax.set_ylabel("Drift (mm)")

        ax.grid(alpha=0.25)

        ax.legend(loc="upper right")

        save_figure(

            fig,

            folder,

            "11_Cycle_Drift"

        )


    # --------------------------------------------------------
    # Four independent foot trajectories
    # --------------------------------------------------------

    fig, axes = plt.subplots(

        2, 2,

        figsize=(10, 8)

    )

    for ax, leg in zip(

        axes.ravel(),

        LEGS

    ):

        ax.plot(

            [row[f"x_{leg}"] for row in history],

            [row[f"y_{leg}"] for row in history],

            label="Actual"

        )

        ax.plot(

            [row[f"xref_{leg}"] for row in history],

            [row[f"yref_{leg}"] for row in history],

            "--",

            label="Reference"

        )

        ax.set_title(leg)

        ax.set_xlabel("World X (m)")

        ax.set_ylabel("World Y (m)")

        ax.set_aspect("equal")

        ax.grid(alpha=0.25)

        ax.legend(loc="upper right")

    save_figure(

        fig,

        folder,

        "12_Foot_XY"

    )


    # --------------------------------------------------------
    # Twelve joint tracking figures
    # --------------------------------------------------------

    for filename, actual, reference, ylabel in (

        (

            "17_Joint_Position",

            "q_",

            "qd_",

            "rad"

        ),

        (

            "18_Joint_Velocity",

            "dq_",

            "vd_",

            "rad/s"

        ),

        (

            "19_Joint_Torque",

            "tau_",

            None,

            "Nm"

        )

    ):

        fig, axes = plt.subplots(

            4, 3,

            figsize=(14, 10),

            sharex=True

        )

        for ax, joint in zip(

            axes.ravel(),

            JOINT_NAMES

        ):

            ax.plot(

                t,

                [

                    row[actual + joint]

                    for row in history

                ],

                label="Actual"

            )

            if reference is not None:

                ax.plot(

                    t,

                    [

                        row[reference + joint]

                        for row in history

                    ],

                    "--",

                    label="Reference"

                )

            ax.set_title(joint)

            ax.set_ylabel(ylabel)

            ax.grid(alpha=0.2)

        axes.ravel()[0].legend(

            loc="upper right"

        )

        save_figure(

            fig,

            folder,

            filename

        )


# ============================================================
# 14. Generate all parameter combinations
# ============================================================

def generate_candidates():

    keys = list(GRID.keys())

    values = list(GRID.values())

    candidates = [

        dict(zip(keys, combination))

        for combination in product(*values)

    ]

    rng = random.Random(SEED)

    rng.shuffle(candidates)

    candidates.remove(DEFAULT)

    candidates.insert(

        0,

        DEFAULT.copy()

    )

    return candidates


# ============================================================
# 15. Parameter ranking
# ============================================================

def ranking_key(row):

    def finite(key):

        value = row.get(

            key,

            float("nan")

        )

        return (

            float(value)

            if np.isfinite(value)

            else 1e6

        )

    safety_penalty = (

        finite("ik_failures")

        + 1000 * finite("support_below3_s")

        + 1000 * finite("nonfoot_contact_s")

    )

    margin = row.get(

        "min_swing_margin_mm",

        float("nan")

    )

    margin_penalty = (

        2 * max(0, 30 - margin)

        if np.isfinite(margin)

        else 1e6

    )

    drift_cost = (

        finite("final_drift_mm")

        + finite("final_foot_drift_mm")

        + finite("max_landing_foot_drift_mm")

        + finite("mean_cycle_com_drift_mm")

        + finite("mean_landing_error_mm")

        + 2 * abs(finite("final_yaw_deg"))

        + margin_penalty

    )

    return (

        not row.get("qualified", False),

        not row.get("success", False),

        -row.get("steps_completed", 0),

        safety_penalty,

        drift_cost

    )


def extract_config(row):

    return {

        key: row[key]

        for key in GRID

    }


# ============================================================
# 16. Multiprocessing worker
# ============================================================

def worker(

    config,

    cycles,

    deadline

):

    started = time.perf_counter()

    try:

        row = run_experiment(

            config,

            cycles,

            deadline=deadline,

            folder=None,

            use_viewer=False

        )

    except Exception as exc:

        row = dict(

            **config,

            success=False,

            qualified=False,

            requested_cycles=cycles,

            steps_completed=0,

            cycles_completed=0,

            reason=repr(exc),

            worker_error=True

        )

    row["runtime_s"] = (

        time.perf_counter() - started

    )

    return row


# ============================================================
# 17. Single grid search stage
# ============================================================

def search_stage(

    pool,

    root,

    name,

    configs,

    cycles,

    deadline

):

    configs = list(configs)

    total = len(configs)

    iterator = iter(configs)

    pending = {}

    rows = []

    started = time.time()

    print(

        f"\n========== {name.upper()} ==========",

        flush=True

    )

    print(

        f"Candidates: {total}, "

        f"Cycles: {cycles}",

        flush=True

    )

    def submit_next():

        if time.time() >= deadline:

            return

        config = next(iterator, None)

        if config is None:

            return

        future = pool.submit(

            worker,

            config,

            cycles,

            deadline

        )

        pending[future] = config

    for _ in range(WORKERS):

        submit_next()

    log_path = root / f"{name}.jsonl"

    with log_path.open(

        "w",

        encoding="utf-8"

    ) as log:

        while pending:

            done, _ = wait(

                pending,

                return_when=FIRST_COMPLETED

            )

            for future in done:

                pending.pop(future)

                row = future.result()

                rows.append(row)

                log.write(

                    json.dumps(

                        row,

                        default=float

                    ) + "\n"

                )

                log.flush()

                elapsed = max(

                    time.time() - started,

                    1e-6

                )

                speed = (

                    len(rows) * 3600 / elapsed

                )

                left = max(

                    0.0,

                    (deadline - time.time()) / 60

                )

                print(

                    f"{name}: "

                    f"{len(rows)}/{total} | "

                    f"steps={row.get('steps_completed', 0)} | "

                    f"success={row.get('success', False)} | "

                    f"{speed:.0f}/h | "

                    f"budget={left:.1f} min | "

                    f"{row.get('reason', '')}",

                    flush=True

                )

                submit_next()

    write_csv(

        root / f"{name}.csv",

        rows

    )

    usable = [

        row

        for row in rows

        if (

            not row.get("budget_expired", False)

            and not row.get("worker_error", False)

            and row.get("reason")

            != "Interrupted by user"

        )

    ]

    ranked = sorted(

        usable,

        key=ranking_key

    )

    write_csv(

        root / f"{name}_ranked.csv",

        ranked

    )

    return ranked


# ============================================================
# 18. Save selected parameters
# ============================================================

def save_best(path, row):

    result = {

        "config": extract_config(row),

        "summary": row

    }

    with path.open(

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(

            result,

            file,

            indent=4,

            default=float

        )


# ============================================================
# 19. Mathematical self-tests
# ============================================================

def self_test():

    assert np.isclose(smooth(0), 0)

    assert np.isclose(smooth(1), 1)

    assert np.isclose(smooth(0.5), 0.5)

    q = euler_to_quat(

        0.1,

        -0.2,

        0.3

    )

    assert np.allclose(

        quat_to_euler(q),

        [0.1, -0.2, 0.3]

    )

    triangle = np.array([

        [0.0, 0.0],

        [0.4, 0.0],

        [0.0, 0.3]

    ])

    p = project_safe_com(

        np.array([-0.1, -0.1]),

        triangle,

        0.03

    )

    assert support_margin(

        p,

        triangle

    ) >= 0.03 - 1e-9

    start = np.array([

        0.01,

        0.02,

        0.032

    ])

    end = np.array([

        0.01,

        0.02,

        0.02

    ])

    assert np.allclose(

        swing_trajectory(start, end, 0),

        start

    )

    assert np.allclose(

        swing_trajectory(start, end, 1),

        end

    )

    assert np.isclose(

        swing_trajectory(

            start, end, 0.5

        )[2],

        end[2] + LIFT_M

    )

    candidates = generate_candidates()

    assert len(candidates) == 2187

    assert len({

        tuple(config.values())

        for config in candidates

    }) == 2187

    test_unloader = AdaptiveUnloader(

        DEFAULT,

        150.0

    )

    for k in range(4000):

        height, _, _ = test_unloader.update(

            k * DT,

            foot_force=20.0,

            support_valid=True

        )

        assert height <= DEFAULT["zmax"] + 1e-12

    test_unloader.reset()

    ready = False

    for k in range(1000):

        _, ready, _ = test_unloader.update(

            k * DT,

            foot_force=0.0,

            support_valid=False

        )

    assert not ready

    print(

        "Mathematical self-tests passed.",

        flush=True

    )


# ============================================================
# 20. Main program
# ============================================================

def main():

    self_test()

    if not MODEL_PATH.is_file():

        raise FileNotFoundError(

            f"Go2 model not found:\n{MODEL_PATH}\n"

            "Please set MODEL_PATH correctly."

        )

    root = OUTPUT_DIR / datetime.now().strftime(

        "%Y%m%d_%H%M%S_%f"

    )

    root.mkdir(

        parents=True,

        exist_ok=True

    )

    print("\n====================================")

    print("V6.4.2.3.2 Adaptive Unloading")

    print("====================================")

    print("MuJoCo version:", mujoco.__version__)

    print("Model:", MODEL_PATH)

    print("Mode:", MODE)

    print("Workers:", WORKERS)

    print("Results:", root)

    print("Target forward speed:", TARGET_VX)

    print("Target lateral speed:", TARGET_VY)


    # --------------------------------------------------------
    # Mode 1: Single-cycle smoke test
    # --------------------------------------------------------

    if MODE == "smoke":

        run_experiment(

            DEFAULT,

            cycles_requested=1,

            folder=root / "smoke",

            use_viewer=REPLAY_VIEWER

        )

        return


    # --------------------------------------------------------
    # Mode 2: Replay selected parameters
    # --------------------------------------------------------

    if MODE == "replay":

        if not REPLAY_JSON:

            raise ValueError(

                "Set REPLAY_JSON to best.json"

            )

        with open(

            REPLAY_JSON,

            encoding="utf-8"

        ) as file:

            result = json.load(file)

        config = result["config"]

        cycles_requested = result[

            "summary"

        ]["requested_cycles"]

        run_experiment(

            config,

            cycles_requested,

            folder=root / "replay",

            use_viewer=REPLAY_VIEWER

        )

        return


    # --------------------------------------------------------
    # Mode 3: Complete parameter search
    # --------------------------------------------------------

    if MODE != "search":

        raise ValueError(

            "MODE must be smoke, search or replay"

        )

    if BUDGET_HOURS <= 0:

        raise ValueError(

            "BUDGET_HOURS must be positive"

        )

    candidates = generate_candidates()

    start = time.time()

    budget = BUDGET_HOURS * 3600

    coarse_deadline = start + 0.70 * budget

    refine_deadline = start + 0.85 * budget

    final_deadline = start + 0.95 * budget

    total_deadline = start + budget

    with ProcessPoolExecutor(

        max_workers=WORKERS

    ) as pool:


        # ====================================================
        # Stage 1: Coarse search
        # ====================================================

        coarse = search_stage(

            pool,

            root,

            "coarse",

            candidates,

            COARSE_CYCLES,

            coarse_deadline

        )

        if not coarse:

            print("No usable coarse search results.")

            return

        save_best(

            root / "best_coarse.json",

            coarse[0]

        )

        refine_configs = [

            extract_config(row)

            for row in coarse[:REFINE_TOP]

        ]


        # ====================================================
        # Stage 2: Ten-cycle refinement
        # ====================================================

        refine = search_stage(

            pool,

            root,

            "refine",

            refine_configs,

            REFINE_CYCLES,

            refine_deadline

        )

        if not refine:

            print("No usable refinement results.")

            return

        save_best(

            root / "best_refine.json",

            refine[0]

        )

        final_configs = [

            extract_config(row)

            for row in refine[:FINAL_TOP]

        ]


        # ====================================================
        # Stage 3: Twenty-cycle validation
        # ====================================================

        final = search_stage(

            pool,

            root,

            "final",

            final_configs,

            FINAL_CYCLES,

            final_deadline

        )

    if final:

        save_best(

            root / "best_final_attempt.json",

            final[0]

        )

    completed = [

        row

        for row in final

        if (

            row.get("success", False)

            and row["steps_completed"]

            == 4 * FINAL_CYCLES

        )

    ]

    if not completed:

        print(

            "\nNo completed 20-cycle experiment."

        )

        print(

            "No validated best.json has been created."

        )

        print("Results:", root)

        return

    best = completed[0]

    save_best(

        root / "best.json",

        best

    )

    print("\n========== BEST CONFIG ==========")

    print(

        json.dumps(

            extract_config(best),

            indent=4

        )

    )

    print(

        "Completed cycles:",

        best["cycles_completed"]

    )

    print(

        "Qualified:",

        best["qualified"]

    )

    print(

        "Final body drift (mm):",

        best["final_drift_mm"]

    )

    print(

        "Final foot drift (mm):",

        best["final_foot_drift_mm"]

    )

    print(

        "Minimum swing margin (mm):",

        best["min_swing_margin_mm"]

    )

    print(

        "IK failures:",

        best["ik_failures"]

    )


    # ========================================================
    # Detailed replay and scientific figures
    # ========================================================

    if AUTO_EXPORT and time.time() < total_deadline:

        print(

            "\nGenerating detailed final experiment..."

        )

        run_experiment(

            extract_config(best),

            FINAL_CYCLES,

            deadline=total_deadline,

            folder=root / "best_replay",

            use_viewer=False

        )

    elapsed_hours = (

        time.time() - start

    ) / 3600

    print("\n====================================")

    print("Grid search finished.")

    print("Elapsed hours:", elapsed_hours)

    print("Results:", root)

    print("====================================")


# ============================================================
# 21. Windows multiprocessing entry point
# ============================================================

if __name__ == "__main__":

    mp.freeze_support()

    main()