"""
V6.4.2.3.1
Standalone Go2 Stepping Stability Optimization

Group A: Previous C controller
Group B: A + active unloading
Group C: B + swing XY feedback + stance slip suppression
Group D: C + adaptive CoM transfer + yaw feedback

Simulation only.
Run directly in PyCharm.
"""

import os

for key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS"
):
    os.environ[key] = "1"

from pathlib import Path
from datetime import datetime
from contextlib import nullcontext

import time
import csv

import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

try:
    import mujoco
except ImportError:
    mujoco = None


# ============================================================
# 1. PyCharm settings
# ============================================================

HERE = Path(__file__).resolve().parent

MODEL_PATH = (
    Path(__file__).resolve().parents[3] / "third_party" / "mujoco_menagerie"
    / "unitree_go2"
    / "scene.xml"
)

OUTPUT_DIR = (
    HERE / "results_v6_4_2_3_1_stepping"
)

RUN_GROUPS = ("A", "B", "C", "D")

VIEWER_GROUPS = ("D",)

WALK_CYCLES = 20

VIEWER_SPEED = 1.0

SHIFT_S = 1.5
SWING_S = 1.2

STEP_LENGTH_MM = 0.0

TARGET_VX = 0.0
TARGET_VY = 0.0
TARGET_YAW = 0.0

LIFT_M = 0.040


# ============================================================
# 2. Basic controller settings
# ============================================================

DT = 0.001
BODY_DT = 0.01

N = round(BODY_DT / DT)

KP = 200.0
KD = 5.0

RATE_LIMIT = 300.0

ALPHA = -np.expm1(
    -2 * np.pi * 40 * DT
)

CROUCH = 0.18
STAND = 0.27

SWING_GAIN = 1000.0

LEGS = ("FL", "FR", "RL", "RR")

ORDER = (0, 3, 1, 2)

JOINTS = [
    f"{leg}_{joint}_joint"
    for leg in LEGS
    for joint in ("hip", "thigh", "calf")
]

J_NAMES = JOINTS


# ============================================================
# 3. Experimental groups
# ============================================================

GROUPS = {
    "A": "Previous C controller",
    "B": "A + active unloading",
    "C": "B + swing XY and stance feedback",
    "D": "C + adaptive CoM and yaw feedback"
}

ACTIVE = (
    "shift",
    "verify",
    "unload",
    "swing",
    "landing"
)


# ============================================================
# 4. Active unloading
# ============================================================

CONTACT_N = 1.0

UNLOAD_S = 0.40

UNLOAD_MAX_S = 1.5

UNLOAD_Z = 0.012

UNLOAD_HOLD_S = 0.05

UNLOAD_FORCE_FRACTION = 0.20


# ============================================================
# 5. Swing horizontal feedback
# ============================================================

SWING_XY_KP = 1600.0

SWING_XY_KD = 35.0

SWING_TAU_MAX = 5.0


# ============================================================
# 6. Stance foot slip suppression
# ============================================================

STANCE_XY_KP = 450.0

STANCE_XY_KD = 12.0

STANCE_FORCE_MAX = 8.0

STANCE_TAU_MAX = 2.0


# ============================================================
# 7. Landing compensation
# ============================================================

FOOT_KI = 0.35

FOOT_COMP_MAX = 0.008


# ============================================================
# 8. Body PI controller
# ============================================================

BODY_KP = np.array([
    0.6,
    0.8,
    0.8,
    0.35,
    0.35
])

BODY_KI = np.array([
    1.0,
    1.2,
    1.2,
    0.5,
    0.5
])

ILIM = np.array([
    0.03,
    0.15,
    0.15,
    0.025,
    0.025
])

CLIM = np.array([
    0.05,
    0.20,
    0.20,
    0.025,
    0.025
])


# ============================================================
# 9. Mathematical utilities
# ============================================================

def smooth(u):

    u = np.clip(u, 0.0, 1.0)

    return u ** 3 * (
        10 - 15 * u + 6 * u * u
    )


def wrap(a):

    return (
        a + np.pi
    ) % (2 * np.pi) - np.pi


def euler(q):

    w, x, y, z = q

    return np.array([

        np.arctan2(
            2 * (w * x + y * z),
            1 - 2 * (x * x + y * y)
        ),

        np.arcsin(
            np.clip(
                2 * (w * y - z * x),
                -1,
                1
            )
        ),

        np.arctan2(
            2 * (w * z + x * y),
            1 - 2 * (y * y + z * z)
        )
    ])


def quat(r, p, y):

    cr, cp, cy = np.cos(
        np.array([r, p, y]) / 2
    )

    sr, sp, sy = np.sin(
        np.array([r, p, y]) / 2
    )

    return np.array([

        cr * cp * cy + sr * sp * sy,

        sr * cp * cy - cr * sp * sy,

        cr * sp * cy + sr * cp * sy,

        cr * cp * sy - sr * sp * cy
    ])


def limit_norm(v, limit):

    return v * min(

        1.0,

        limit / max(
            np.linalg.norm(v),
            1e-12
        )
    )


# ============================================================
# 10. Support polygon
# ============================================================

def halfplanes(points):

    p = np.asarray(points)

    if len(p) < 3:

        raise ValueError(
            "Degenerate support polygon"
        )

    c = p.mean(axis=0)

    p = p[

        np.argsort(

            np.arctan2(

                p[:, 1] - c[1],

                p[:, 0] - c[0]
            )
        )
    ]

    e = np.roll(
        p,
        -1,
        axis=0
    ) - p

    lengths = np.linalg.norm(
        e,
        axis=1
    )

    if len(p) < 3 or min(lengths) < 1e-9:

        raise ValueError(
            "Degenerate support polygon"
        )

    n = np.column_stack(

        (-e[:, 1], e[:, 0])

    ) / lengths[:, None]

    if np.min(

        np.sum(
            n * (c - p),
            axis=1
        )

    ) <= 1e-9:

        raise ValueError(
            "Degenerate support polygon"
        )

    return (
        p,
        n,
        np.sum(n * p, axis=1)
    )


def margin(point, points):

    pts = sorted(
        set(map(tuple, points))
    )

    if len(pts) < 3:

        return float("nan")

    def cross(a, b, c):

        return (

            (b[0] - a[0])
            * (c[1] - a[1])

            -

            (b[1] - a[1])
            * (c[0] - a[0])
        )

    lo = []
    hi = []

    for p in pts:

        while (
            len(lo) >= 2
            and cross(lo[-2], lo[-1], p) <= 0
        ):

            lo.pop()

        lo.append(p)

    for p in reversed(pts):

        while (
            len(hi) >= 2
            and cross(hi[-2], hi[-1], p) <= 0
        ):

            hi.pop()

        hi.append(p)

    points = np.asarray(

        lo[:-1] + hi[:-1]
    )

    try:

        _, n, b = halfplanes(points)

        return float(
            np.min(n @ point - b)
        )

    except ValueError:

        return float("nan")


def safe_com(point, triangle, clearance):

    p, n, b = halfplanes(triangle)

    lengths = np.linalg.norm(

        np.roll(p, -1, axis=0)

        -

        np.roll(p, 1, axis=0),

        axis=1
    )

    center = np.average(

        p,

        axis=0,

        weights=lengths
    )

    clearance = min(

        clearance,

        0.95 * float(
            np.min(n @ center - b)
        )
    )

    b = b + clearance

    candidates = [
        point,
        center
    ]

    candidates += [

        point

        +

        (b[i] - n[i] @ point) * n[i]

        for i in range(3)
    ]

    for i in range(3):

        for j in range(i + 1, 3):

            mat = n[[i, j]]

            if abs(
                np.linalg.det(mat)
            ) > 1e-10:

                candidates.append(

                    np.linalg.solve(
                        mat,
                        b[[i, j]]
                    )
                )

    valid = [

        x

        for x in candidates

        if np.all(
            n @ x >= b - 1e-9
        )
    ]

    return min(

        valid,

        key=lambda x: np.linalg.norm(
            x - point
        )

    ).copy()


# ============================================================
# 11. Swing trajectory
# ============================================================

def swing_target(start, end, u):

    u = np.clip(u, 0.0, 1.0)

    p = (

        start

        +

        (end - start) * smooth(u)
    )

    p[2] += (

        LIFT_M

        * 64

        * u ** 3

        * (1 - u) ** 3
    )

    return p


def swing_path(start, end, u, enhanced):

    if not enhanced:

        return swing_target(
            start,
            end,
            u
        )

    u = float(
        np.clip(u, 0, 1)
    )

    p = start + (
        end - start
    ) * smooth(u)

    apex = end[2] + LIFT_M

    if u <= 0.5:

        p[2] = (

            start[2]

            +

            (apex - start[2])
            * smooth(2 * u)
        )

    else:

        p[2] = (

            apex

            +

            (end[2] - apex)
            * smooth(2 * u - 1)
        )

    return p


# ============================================================
# 12. Statistics and CSV utilities
# ============================================================

def mean(values):

    return (

        float(np.mean(values))

        if len(values)

        else float("nan")
    )


def rms(values):

    return (

        float(
            np.sqrt(
                np.mean(
                    np.square(values)
                )
            )
        )

        if len(values)

        else float("nan")
    )


def write_csv(
    path,
    rows,
    empty_fields=("step",)
):

    fields = list(

        dict.fromkeys(

            k

            for r in rows

            for k in r
        )

    ) or list(empty_fields)

    temp = path.with_suffix(
        ".csv.tmp"
    )

    with temp.open(

        "w",

        newline="",

        encoding="utf-8-sig"

    ) as f:

        writer = csv.DictWriter(

            f,

            fieldnames=fields
        )

        writer.writeheader()

        writer.writerows(rows)

    temp.replace(path)


def save_fig(fig, folder, name):

    fig.tight_layout()

    for ext in ("png", "pdf"):

        fig.savefig(

            folder / f"{name}.{ext}",

            dpi=160,

            bbox_inches="tight"
        )

    plt.close(fig)


# ============================================================
# 13. Go2 robot model
# ============================================================

class Go2:

    def __init__(self):

        self.m = m = (
            mujoco.MjModel.from_xml_path(
                str(MODEL_PATH)
            )
        )

        m.opt.timestep = DT

        m.opt.gravity[:] = [
            0,
            0,
            -9.81
        ]

        self.d = mujoco.MjData(m)

        self.ik = mujoco.MjData(m)

        d = self.d

        def obj(kind, name):

            i = mujoco.mj_name2id(

                m,

                kind,

                name
            )

            if i < 0:

                raise RuntimeError(

                    f"Model object missing: {name}"
                )

            return i

        joints = np.array([

            obj(
                mujoco.mjtObj.mjOBJ_JOINT,
                n
            )

            for n in JOINTS
        ])

        self.qi = m.jnt_qposadr[joints]

        self.vi = m.jnt_dofadr[joints]

        acts = []

        for j in joints:

            a = np.flatnonzero(

                (
                    m.actuator_trntype

                    == mujoco.mjtTrn.mjTRN_JOINT
                )

                &

                (
                    m.actuator_trnid[:, 0] == j
                )
            )

            if len(a) != 1:

                raise RuntimeError(

                    "Expected one torque motor per joint"
                )

            acts.append(a[0])

        self.ai = a = np.array(acts)

        if not (

            np.allclose(
                m.actuator_gear[a, 0],
                1
            )

            and np.allclose(
                m.actuator_gainprm[a, 0],
                1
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

                "Model must use direct torque motors"
            )

        free = np.flatnonzero(

            m.jnt_type

            == mujoco.mjtJoint.mjJNT_FREE
        )

        if len(free) != 1:

            raise RuntimeError(
                "Expected one floating base"
            )

        self.b = int(
            m.jnt_qposadr[free[0]]
        )

        self.body = int(
            m.jnt_bodyid[free[0]]
        )

        self.fi = np.array([

            obj(
                mujoco.mjtObj.mjOBJ_GEOM,
                n
            )

            for n in LEGS
        ])

        self.fb = m.geom_bodyid[self.fi]

        self.floor = obj(

            mujoco.mjtObj.mjOBJ_GEOM,

            "floor"
        )

        self.lookup = {

            int(g): i

            for i, g in enumerate(self.fi)
        }

        self.ql = np.where(

            m.jnt_limited[joints],

            m.jnt_range[joints, 0],

            -np.inf
        )

        self.qu = np.where(

            m.jnt_limited[joints],

            m.jnt_range[joints, 1],

            np.inf
        )

        self.tl = np.maximum(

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

        self.tu = np.minimum(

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
                m,
                d,
                key
            )

        else:

            mujoco.mj_resetData(m, d)

            d.qpos[
                self.b:self.b + 7
            ] = [

                0,

                0,

                STAND,

                1,

                0,

                0,

                0
            ]

            d.qpos[self.qi] = np.tile(

                [0, 0.9, -1.8],

                4
            )

        d.qvel[:] = 0

        d.ctrl[:] = 0

        mujoco.mj_forward(m, d)

        self.home = d.qpos.copy()

        self.xy = self.base()[:2]

        self.yaw = self.angles()[2]

        self.anchors = self.feet()

        self.weight = (

            m.body_subtreemass[self.body]

            * 9.81
        )


    def base(self):

        return self.d.qpos[

            self.b:self.b + 3

        ].copy()


    def angles(self):

        return euler(

            self.d.qpos[

                self.b + 3:self.b + 7
            ]
        )


    def feet(self):

        return self.d.geom_xpos[
            self.fi
        ].copy()


    # --------------------------------------------------------
    # Numerical damped least-squares inverse kinematics
    # --------------------------------------------------------

    def solve_ik(
        self,
        h,
        roll,
        pitch,
        yaw,
        xy,
        target,
        q
    ):

        m = self.m

        d = self.ik

        d.qpos[:] = self.home

        d.qvel[:] = 0

        d.qpos[
            self.b:self.b + 3
        ] = [
            *xy,
            h
        ]

        d.qpos[

            self.b + 3:self.b + 7

        ] = quat(
            roll,
            pitch,
            yaw
        )

        q = np.clip(
            q.copy(),
            self.ql,
            self.qu
        )

        jp = np.zeros((3, m.nv))

        jr = np.zeros((3, m.nv))

        for it in range(51):

            d.qpos[self.qi] = q

            mujoco.mj_kinematics(m, d)

            mujoco.mj_comPos(m, d)

            feet = d.geom_xpos[self.fi]

            err = target - feet

            residual = float(

                np.max(

                    np.linalg.norm(

                        err,

                        axis=1
                    )
                )
            )

            if residual <= 0.0001:

                return (
                    q,
                    True,
                    residual,
                    it
                )

            if it == 50:

                break

            J = np.zeros((12, 12))

            for i in range(4):

                mujoco.mj_jac(

                    m,

                    d,

                    jp,

                    jr,

                    feet[i],

                    int(self.fb[i])
                )

                J[

                    3 * i:3 * i + 3

                ] = jp[:, self.vi]

            dq = (

                J.T

                @

                np.linalg.solve(

                    J @ J.T

                    +

                    0.015 ** 2 * np.eye(12),

                    err.ravel()
                )
            )

            q = np.clip(

                q + np.clip(
                    dq,
                    -0.15,
                    0.15
                ),

                self.ql,

                self.qu
            )

        return (
            q,
            False,
            residual,
            50
        )


    # --------------------------------------------------------
    # Initial crouching pose
    # --------------------------------------------------------

    def crouch(self):

        q, ok, error, _ = self.solve_ik(

            CROUCH,

            0,

            0,

            self.yaw,

            self.xy,

            self.anchors,

            self.home[self.qi]
        )

        if not ok:

            raise RuntimeError(

                f"Crouch IK failed: "

                f"{1000 * error:.3f} mm"
            )

        mujoco.mj_resetData(

            self.m,

            self.d
        )

        self.d.qpos[:] = self.home

        self.d.qpos[
            self.b + 2
        ] = CROUCH

        self.d.qpos[self.qi] = q

        mujoco.mj_forward(

            self.m,

            self.d
        )

        return q


    # --------------------------------------------------------
    # Contact forces and non-foot collision
    # --------------------------------------------------------

    def contacts(self):

        grf = np.zeros((4, 3))

        wrench = np.zeros(6)

        other = False

        for i in range(self.d.ncon):

            c = self.d.contact[i]

            if c.efc_address < 0:

                continue

            a = int(c.geom1)

            b = int(c.geom2)

            if (
                a == self.floor

                and b in self.lookup
            ):

                j = self.lookup[b]

                sign = 1

            elif (
                b == self.floor

                and a in self.lookup
            ):

                j = self.lookup[a]

                sign = -1

            else:

                other |= (

                    a == self.floor

                    or b == self.floor
                )

                continue

            mujoco.mj_contactForce(

                self.m,

                self.d,

                i,

                wrench
            )

            grf[j] += (

                sign

                * np.asarray(
                    c.frame
                ).reshape(3, 3).T

                @ wrench[:3]
            )

        return grf, other


# ============================================================
# 14. Mathematical self-test
# ============================================================

def self_test():

    a = np.array([
        0.0,
        0.0,
        0.02
    ])

    assert np.allclose(
        swing_target(a, a, 0),
        a
    )

    assert np.allclose(
        swing_target(a, a, 1),
        a
    )

    assert np.isclose(

        swing_target(a, a, 0.5)[2],

        a[2] + LIFT_M
    )

    tri = np.array([
        [0.0, 0.0],
        [0.4, 0.0],
        [0.0, 0.3]
    ])

    p = safe_com(

        np.array([-0.1, -0.1]),

        tri,

        0.03
    )

    assert margin(
        p,
        tri
    ) >= 0.03 - 1e-9

    assert np.allclose(

        euler(
            quat(0.1, -0.2, 0.3)
        ),

        [0.1, -0.2, 0.3]
    )

    assert np.isclose(

        margin(

            [0.1, 0.1],

            [

                [0, 0],

                [0.2, 0],

                [0.2, 0.2],

                [0, 0.2],

                [0.1, 0.1]
            ]
        ),

        0.1
    )

    assert np.isnan(

        margin(

            [0, 0],

            [

                [0, 0],

                [1, 1],

                [2, 2]
            ]
        )
    )

    a = np.array([0.01, 0.02, 0.032])

    b = np.array([0.01, 0.02, 0.020])

    assert np.allclose(
        swing_path(a, b, 0, True),
        a
    )

    assert np.allclose(
        swing_path(a, b, 1, True),
        b
    )

    assert np.isclose(
        swing_path(a, b, 0.5, True)[2],
        b[2] + LIFT_M
    )

    assert np.isclose(

        np.linalg.norm(

            limit_norm(

                np.array([3.0, 4.0]),

                2
            )
        ),

        2
    )

    print(
        "Math self-tests passed."
    )


# ============================================================
# 15. Main experiment
# ============================================================

def run(group, folder):

    folder.mkdir(parents=True)

    unloading = group != "A"

    foot_feedback = group in ("C", "D")

    adaptive = group == "D"

    r = Go2()

    m, d = r.m, r.d

    qprev = qstart = qend = r.crouch()

    qf = d.qpos[r.qi].copy()

    vf = d.qvel[r.vi].copy()

    anchors = r.anchors.copy()

    xy = xy_start = xy_goal = r.xy.copy()

    yaw0 = r.yaw

    origin = com0 = fixed = None

    bias = np.zeros(2)

    compensation = np.zeros((4, 2))

    clearance = np.full(4, 0.055)

    planned_com = np.zeros(2)

    integral = np.zeros(5)

    prev_tau = np.zeros(12)

    jp = np.zeros((3, m.nv))

    jr = np.zeros((3, m.nv))

    old_feet = r.feet()

    foot_vel = np.zeros((4, 3))

    prev_contact = np.zeros(
        4,
        dtype=bool
    )

    stance_origin = old_feet.copy()

    slip_path = np.zeros(4)

    slip_peak = np.zeros(4)

    rows, steps, cycles, attempts = [], [], [], []

    phase = "initialize"

    entered = 0.0

    index = 0

    reason = ""

    gate = air = lift = lost = impact = 0.0

    pre_grf = 0.0

    err_sq = err_n = 0

    min_margin = np.inf

    all_swing_margin = np.inf

    start = swing_start = landing = None

    unload_start = None

    planned_margin = float("nan")

    unload_force = float("nan")

    unload_time = 0.0

    failures = consecutive = 0

    low_support = other_touch = 0

    counts = np.zeros(
        5,
        dtype=int
    )

    peak_rate = 0.0

    cycle_sum = np.zeros(2)

    cycle_n = 0

    t = 0.0

    walk_end = None

    last_sm = float("nan")

    last_contact = np.zeros(
        4,
        dtype=bool
    )

    last_grf = np.zeros((4, 3))

    attempt_open = False

    unload_threshold = (

        UNLOAD_FORCE_FRACTION

        * r.weight

        / 4
    )


    # --------------------------------------------------------
    # State transition
    # --------------------------------------------------------

    def enter(name, t):

        nonlocal phase
        nonlocal entered
        nonlocal gate

        phase = name

        entered = t

        gate = 0.0

        print(

            f"{t:7.3f}s "

            f"{name:11s} "

            f"step={index + 1}",

            flush=True
        )


    # --------------------------------------------------------
    # Prepare next step
    # --------------------------------------------------------

    def prepare(t, body, com, feet):

        nonlocal xy_start
        nonlocal xy_goal
        nonlocal planned_com
        nonlocal planned_margin

        nonlocal air
        nonlocal lift
        nonlocal lost
        nonlocal min_margin
        nonlocal err_sq
        nonlocal err_n
        nonlocal impact

        nonlocal unload_force
        nonlocal unload_time
        nonlocal start
        nonlocal landing
        nonlocal pre_grf
        nonlocal attempt_open

        leg = ORDER[index % 4]

        triangle = feet[
            np.arange(4) != leg,
            :2
        ]

        xy_start = xy.copy()

        if adaptive:

            stance_drift = np.mean(

                (feet - fixed)[

                    np.arange(4) != leg,

                    :2
                ],

                axis=0
            )

            desired = (

                com0

                + bias

                -

                limit_norm(

                    0.4 * stance_drift,

                    0.015
                )
            )

            planned_com = safe_com(

                desired,

                triangle,

                clearance[leg]
            )

        else:

            planned_com = safe_com(

                triangle.mean(axis=0) + bias,

                triangle,

                0.030
            )

        planned_margin = (

            1000

            * margin(
                planned_com,
                triangle
            )
        )

        xy_goal = (

            body[:2]

            + planned_com

            - com
        )

        air = lift = lost = 0.0

        err_sq = err_n = 0

        impact = 0.0

        min_margin = np.inf

        unload_force = float("nan")

        pre_grf = float("nan")

        unload_time = 0.0

        start = landing = None

        attempt_open = True

        enter("shift", t)


    # --------------------------------------------------------
    # Failed attempt recording
    # --------------------------------------------------------

    def attempt_row(status, leg_id):

        return dict(

            step=index + 1,

            cycle=index // 4 + 1,

            leg=LEGS[leg_id],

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

            current_margin_mm=1000 * last_sm,

            contacts=int(
                last_contact.sum()
            ),

            support_contacts=int(

                last_contact[
                    np.arange(4) != leg_id
                ].sum()
            ),

            lift_mm=1000 * lift,

            airborne_s=air,

            swing_leg_grf_N=float(
                last_grf[leg_id, 2]
            ),

            unload_force_N=unload_force,

            unload_time_s=unload_time
        )


    # --------------------------------------------------------
    # MuJoCo real-time viewer
    # --------------------------------------------------------

    if group in VIEWER_GROUPS:

        from mujoco import viewer

        context = viewer.launch_passive(
            m,
            d
        )

    else:

        context = nullcontext(None)


    # ========================================================
    # 16. Main simulation loop
    # ========================================================

    try:

        with context as vis:

            if vis is not None:

                with vis.lock():

                    vis.cam.type = (

                        mujoco.mjtCamera
                        .mjCAMERA_TRACKING
                    )

                    vis.cam.trackbodyid = r.body

                    vis.cam.distance = 1.6

                    vis.cam.azimuth = 135

                    vis.cam.elevation = -20

                vis.sync()

            wall = time.perf_counter()

            max_ticks = int(

                (

                    16

                    +

                    4 * WALK_CYCLES

                    * (
                        SHIFT_S
                        + SWING_S
                        + 6
                    )
                )

                / DT
            )

            for k in range(max_ticks):

                t = k * DT

                if (
                    vis is not None

                    and not vis.is_running()
                ):

                    reason = "Viewer closed by user"

                    break


                # --------------------------------------------
                # Robot state acquisition
                # --------------------------------------------

                body = r.base()

                angles = r.angles()

                feet = r.feet()

                com = d.subtree_com[
                    r.body,
                    :2
                ].copy()

                grf, other = r.contacts()

                contact = (
                    grf[:, 2] > CONTACT_N
                )

                leg = ORDER[index % 4]

                support = (
                    np.arange(4) != leg
                )

                sm = margin(

                    com,

                    feet[support, :2]
                )

                last_sm = sm

                last_contact = contact.copy()

                last_grf = grf.copy()

                elapsed = t - entered

                h = (

                    CROUCH

                    +

                    (STAND - CROUCH)
                    * smooth((t - 3) / 4)
                )

                target = anchors.copy()

                delta_foot = (
                    feet - old_feet
                )

                foot_vel += (

                    0.17

                    * (

                        delta_foot / DT

                        - foot_vel
                    )
                )


                # --------------------------------------------
                # Fall detection
                # --------------------------------------------

                if (

                    not np.all(
                        np.isfinite(d.qpos)
                    )

                    or not np.all(
                        np.isfinite(d.qvel)
                    )

                    or body[2] < 0.10

                    or max(
                        abs(angles[:2])
                    ) > np.deg2rad(45)
                ):

                    reason = "Fall or invalid state"

                    break


                # ============================================
                # 17. Stance slip measurement
                # ============================================

                if phase in ACTIVE:

                    counts[
                        int(contact.sum())
                    ] += 1

                    low_support += int(
                        contact.sum() < 3
                    )

                    other_touch += int(other)

                    cycle_sum += com

                    cycle_n += 1

                    stance_mask = contact.copy()

                    if phase in (
                        "unload",
                        "swing"
                    ):

                        stance_mask[leg] = False

                    new_contact = (
                        contact & ~prev_contact
                    )

                    stance_origin[
                        new_contact

                    ] = feet[new_contact]

                    continuous = (

                        stance_mask

                        & prev_contact
                    )

                    slip_path[
                        continuous

                    ] += np.linalg.norm(

                        delta_foot[
                            continuous,
                            :2
                        ],

                        axis=1
                    )

                    disp = np.linalg.norm(

                        feet[:, :2]

                        -

                        stance_origin[:, :2],

                        axis=1
                    )

                    slip_peak[
                        stance_mask

                    ] = np.maximum(

                        slip_peak[stance_mask],

                        disp[stance_mask]
                    )

                old_feet = feet.copy()

                prev_contact = contact.copy()


                # ============================================
                # FSM State 1: Initialize
                # ============================================

                if (
                    phase == "initialize"

                    and t >= 9
                ):

                    if not np.all(contact):

                        reason = "Initial contact failed"

                        break

                    origin = body.copy()

                    com0 = com.copy()

                    fixed = feet.copy()

                    anchors = fixed.copy()

                    stance_origin = fixed.copy()

                    yaw0 = (
                        angles[2]
                        + TARGET_YAW
                    )

                    prepare(
                        t,
                        body,
                        com,
                        feet
                    )


                # ============================================
                # FSM State 2: CoM shift
                # ============================================

                elif phase == "shift":

                    xy = (

                        xy_start

                        +

                        (xy_goal - xy_start)

                        * smooth(
                            elapsed / SHIFT_S
                        )
                    )

                    if elapsed >= SHIFT_S:

                        enter("verify", t)


                # ============================================
                # FSM State 3: Verify
                # ============================================

                elif phase == "verify":

                    if (

                        np.all(contact)

                        and sm >= 0.008
                    ):

                        gate += DT

                    else:

                        gate = 0.0

                    if gate >= 0.2:

                        start = feet[leg].copy()

                        landing = fixed[leg].copy()

                        landing[:2] -= (

                            compensation[leg]
                        )

                        pre_grf = float(
                            grf[leg, 2]
                        )

                        target[leg] = start

                        if unloading:

                            unload_start = start.copy()

                            enter("unload", t)

                        else:

                            swing_start = start.copy()

                            enter("swing", t)

                    elif elapsed > 2:

                        reason = (

                            "Pre-lift support gate failed"
                        )

                        break


                # ============================================
                # FSM State 4: Active unloading
                # ============================================

                elif phase == "unload":

                    target[leg] = unload_start.copy()

                    target[leg, 2] += (

                        UNLOAD_Z

                        * smooth(
                            elapsed / UNLOAD_S
                        )
                    )

                    air += (

                        DT

                        if not contact[leg]

                        else 0.0
                    )

                    lift = max(

                        lift,

                        float(
                            feet[leg, 2]
                            - start[2]
                        )
                    )

                    valid = (

                        np.all(contact[support])

                        and sm >= 0.012
                    )

                    if (

                        valid

                        and grf[leg, 2]
                        <= unload_threshold
                    ):

                        gate += DT

                    else:

                        gate = 0.0

                    if (

                        elapsed >= UNLOAD_S

                        and gate >= UNLOAD_HOLD_S
                    ):

                        unload_force = float(
                            grf[leg, 2]
                        )

                        unload_time = elapsed

                        swing_start = (
                            target[leg].copy()
                        )

                        enter("swing", t)

                    elif elapsed > UNLOAD_MAX_S:

                        unload_force = float(
                            grf[leg, 2]
                        )

                        unload_time = elapsed

                        reason = (
                            "Active unloading timeout"
                        )

                        break

                    lost = (

                        lost + DT

                        if not valid

                        else 0.0
                    )

                    if lost > 0.05:

                        reason = (
                            "Unloading support lost"
                        )

                        break


                # ============================================
                # FSM State 5: Swing
                # ============================================

                elif phase == "swing":

                    target[leg] = swing_path(

                        swing_start,

                        landing,

                        elapsed / SWING_S,

                        unloading
                    )

                    air += (

                        DT

                        if not contact[leg]

                        else 0.0
                    )

                    lift = max(

                        lift,

                        float(

                            feet[leg, 2]
                            - start[2]
                        )
                    )

                    err_sq += float(

                        np.sum(

                            (

                                feet[leg]

                                - target[leg]

                            ) ** 2
                        )
                    )

                    err_n += 1

                    min_margin = (

                        min(min_margin, sm)

                        if np.isfinite(sm)

                        else -np.inf
                    )

                    all_swing_margin = min(

                        all_swing_margin,

                        min_margin
                    )

                    if (

                        not np.all(contact[support])

                        or not sm >= 0
                    ):

                        lost += DT

                    else:

                        lost = 0.0

                    if lost > 0.05:

                        reason = "Swing support lost"

                        break

                    if elapsed >= SWING_S:

                        enter("landing", t)


                # ============================================
                # FSM State 6: Landing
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

                    if gate >= 0.25:

                        if air < 0.1 or lift < 0.01:

                            reason = (

                                "Insufficient actual lift"
                            )

                            break

                        drift = (

                            feet[leg, :2]

                            - fixed[leg, :2]
                        )

                        error = (

                            feet[leg, :2]

                            - landing[:2]
                        )

                        steps.append(

                            dict(

                                step=index + 1,

                                cycle=index // 4 + 1,

                                leg=LEGS[leg],

                                lift_mm=1000 * lift,

                                airborne_s=air,

                                rmse_mm=(

                                    1000

                                    * np.sqrt(

                                        err_sq

                                        / max(1, err_n)
                                    )
                                ),

                                min_margin_mm=(

                                    1000 * min_margin
                                ),

                                planned_margin_mm=(
                                    planned_margin
                                ),

                                foot_drift_mm=(

                                    1000

                                    * np.linalg.norm(drift)
                                ),

                                landing_error_mm=(

                                    1000

                                    * np.linalg.norm(error)
                                ),

                                foot_dx_mm=(

                                    1000

                                    * (
                                        feet[leg, 0]
                                        - start[0]
                                    )
                                ),

                                foot_dy_mm=(

                                    1000

                                    * (
                                        feet[leg, 1]
                                        - start[1]
                                    )
                                ),

                                prelift_grf_N=pre_grf,

                                unload_force_N=unload_force,

                                unload_time_s=unload_time,

                                landing_peak_N=impact
                            )
                        )

                        attempts.append(

                            attempt_row(
                                "completed",
                                leg
                            )
                        )

                        attempt_open = False


                        # ------------------------------------
                        # Landing compensation
                        # ------------------------------------

                        compensation[leg] = np.clip(

                            compensation[leg]

                            + FOOT_KI * drift,

                            -FOOT_COMP_MAX,

                            FOOT_COMP_MAX
                        )

                        anchors[leg] = landing

                        target = anchors.copy()

                        stance_origin[leg] = (
                            feet[leg]
                        )


                        # ------------------------------------
                        # Adaptive CoM clearance
                        # ------------------------------------

                        if adaptive:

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

                                0.045,

                                0.075
                            )

                        index += 1


                        # ------------------------------------
                        # Cycle-level drift feedback
                        # ------------------------------------

                        if index % 4 == 0:

                            avg_com = (

                                cycle_sum

                                / max(cycle_n, 1)
                            )

                            limit = (

                                0.035

                                if adaptive

                                else 0.020
                            )

                            gain = (

                                0.8

                                if adaptive

                                else 0.6
                            )

                            bias = np.clip(

                                -gain * (
                                    avg_com - com0
                                ),

                                -limit,

                                limit
                            )

                            cycles.append(

                                dict(

                                    cycle=index // 4,

                                    time=t,

                                    dx_mm=(

                                        1000

                                        * (
                                            body[0]
                                            - origin[0]
                                        )
                                    ),

                                    dy_mm=(

                                        1000

                                        * (
                                            body[1]
                                            - origin[1]
                                        )
                                    ),

                                    cycle_mean_com_drift_mm=(

                                        1000

                                        * np.linalg.norm(

                                            avg_com - com0
                                        )
                                    ),

                                    max_foot_drift_mm=(

                                        1000

                                        * np.max(

                                            np.linalg.norm(

                                                feet[:, :2]

                                                -

                                                fixed[:, :2],

                                                axis=1
                                            )
                                        )
                                    ),

                                    yaw_drift_deg=(

                                        np.degrees(

                                            wrap(

                                                angles[2]

                                                - yaw0
                                            )
                                        )
                                    ),

                                    bias_x_mm=(
                                        1000 * bias[0]
                                    ),

                                    bias_y_mm=(
                                        1000 * bias[1]
                                    ),

                                    **{

                                        f"slip_path_{n}_mm":

                                            1000 * slip_path[i]

                                        for i, n

                                        in enumerate(LEGS)
                                    }
                                )
                            )

                            cycle_sum = np.zeros(2)

                            cycle_n = 0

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

                        if index == 4 * WALK_CYCLES:

                            walk_end = t

                            xy_start = xy.copy()

                            xy_goal = (

                                body[:2]

                                + feet[:, :2].mean(axis=0)

                                - com
                            )

                            if margin(

                                com
                                + origin[:2]
                                - body[:2],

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

                    elif elapsed > 2:

                        reason = "Landing timeout"

                        break


                # ============================================
                # FSM State 7: Final standing
                # ============================================

                elif phase == "final":

                    xy = (

                        xy_start

                        +

                        (xy_goal - xy_start)

                        * smooth(elapsed / 3)
                    )

                    if elapsed >= 5:

                        if not np.all(contact):

                            reason = "Final contact failed"

                        break


                # ============================================
                # 18. Body PI + numerical IK: 100 Hz
                # ============================================

                residual = float("nan")

                iterations = -1

                if k % N == 0:

                    com_corr = np.zeros(2)

                    yaw_target = yaw0

                    if adaptive:

                        if phase in (

                            "verify",

                            "unload",

                            "swing",

                            "landing"
                        ):

                            com_corr = limit_norm(

                                0.45

                                * (
                                    planned_com - com
                                ),

                                0.012
                            )

                        yaw_target += np.clip(

                            0.65

                            * wrap(
                                yaw0 - angles[2]
                            ),

                            -0.08,

                            0.08
                        )

                    xy_ref = xy + com_corr

                    error = np.r_[

                        h - body[2],

                        -angles[:2],

                        xy_ref - body[:2]
                    ]

                    integral = np.clip(

                        integral

                        + error * BODY_DT,

                        -ILIM,

                        ILIM
                    )

                    corr = np.clip(

                        BODY_KP * error

                        + BODY_KI * integral,

                        -CLIM,

                        CLIM
                    )

                    qnew, ok, residual, iterations = (

                        r.solve_ik(

                            np.clip(

                                h + corr[0],

                                0.14,

                                0.34
                            ),

                            corr[1],

                            corr[2],

                            yaw_target,

                            xy_ref + corr[3:],

                            target,

                            qprev
                        )
                    )

                    if not ok:

                        failures += 1

                        consecutive += 1

                        qnew = qprev.copy()

                    else:

                        consecutive = 0

                    if consecutive >= 20:

                        reason = "Repeated IK failure"

                        break

                    qstart = qprev.copy()

                    qend = qnew.copy()

                    qprev = qnew.copy()


                # ============================================
                # 19. Joint PD: 1000 Hz
                # ============================================

                qd = (

                    qstart

                    +

                    (k % N) / N

                    * (qend - qstart)
                )

                vd = (

                    qend - qstart

                ) / BODY_DT

                qf += (

                    ALPHA

                    * (
                        d.qpos[r.qi]
                        - qf
                    )
                )

                vf += (

                    ALPHA

                    * (
                        d.qvel[r.vi]
                        - vf
                    )
                )

                raw = (

                    KP * (qd - qf)

                    +

                    KD * (vd - vf)
                )


                # ============================================
                # 20. Swing compensation
                # ============================================

                if phase == "swing":

                    u = np.clip(

                        (t - entered) / SWING_S,

                        0,

                        1
                    )

                    blend = (

                        smooth(u / 0.15)

                        *

                        smooth((1 - u) / 0.15)
                    )

                    sl = slice(

                        3 * leg,

                        3 * leg + 3
                    )

                    raw[sl] += (

                        blend

                        * d.qfrc_bias[
                            r.vi[sl]
                        ]
                    )

                    mujoco.mj_jac(

                        m,

                        d,

                        jp,

                        jr,

                        feet[leg],

                        int(r.fb[leg])
                    )

                    force = np.clip(

                        SWING_GAIN

                        * (
                            target[leg]
                            - feet[leg]
                        ),

                        -15,

                        15
                    )


                    # ----------------------------------------
                    # Enhanced horizontal control
                    # ----------------------------------------

                    if foot_feedback:

                        before = swing_path(

                            swing_start,

                            landing,

                            max(
                                0,

                                u - DT / SWING_S
                            ),

                            True
                        )

                        after = swing_path(

                            swing_start,

                            landing,

                            min(
                                1,

                                u + DT / SWING_S
                            ),

                            True
                        )

                        duration = max(

                            DT,

                            (

                                min(
                                    1,
                                    u + DT / SWING_S
                                )

                                -

                                max(
                                    0,
                                    u - DT / SWING_S
                                )

                            )

                            * SWING_S
                        )

                        vel_ref = (

                            after[:2]

                            - before[:2]

                        ) / duration

                        force[:2] = limit_norm(

                            SWING_XY_KP

                            * (

                                target[leg, :2]

                                - feet[leg, :2]
                            )

                            +

                            SWING_XY_KD

                            * (

                                vel_ref

                                - foot_vel[leg, :2]
                            ),

                            20.0
                        )

                    cap = (

                        SWING_TAU_MAX

                        if foot_feedback

                        else 3.0
                    )

                    raw[sl] += (

                        blend

                        * np.clip(

                            jp[:, r.vi[sl]].T

                            @ force,

                            -cap,

                            cap
                        )
                    )


                # ============================================
                # 21. Support foot slip suppression
                # ============================================

                if (

                    foot_feedback

                    and phase in ACTIVE
                ):

                    for i in range(4):

                        if (

                            not contact[i]

                            or (

                                i == leg

                                and phase in (

                                    "unload",

                                    "swing",

                                    "landing"
                                )
                            )
                        ):

                            continue

                        sl = slice(

                            3 * i,

                            3 * i + 3
                        )

                        mujoco.mj_jac(

                            m,

                            d,

                            jp,

                            jr,

                            feet[i],

                            int(r.fb[i])
                        )

                        fxy = (

                            STANCE_XY_KP

                            * (

                                target[i, :2]

                                - feet[i, :2]
                            )

                            -

                            STANCE_XY_KD

                            * foot_vel[i, :2]
                        )

                        cap = min(

                            STANCE_FORCE_MAX,

                            0.25

                            * max(
                                0.0,
                                grf[i, 2]
                            )
                        )

                        fxy = limit_norm(

                            fxy,

                            cap
                        )

                        raw[sl] += np.clip(

                            jp[:2, r.vi[sl]].T

                            @ fxy,

                            -STANCE_TAU_MAX,

                            STANCE_TAU_MAX
                        )


                # ============================================
                # 22. Torque saturation and slew rate
                # ============================================

                tau = (

                    prev_tau

                    +

                    np.clip(

                        np.clip(

                            raw,

                            r.tl,

                            r.tu
                        )

                        - prev_tau,

                        -RATE_LIMIT * DT,

                        RATE_LIMIT * DT
                    )
                )

                rate = (

                    np.max(
                        abs(tau - prev_tau)
                    )

                    / DT
                )

                prev_tau = tau.copy()

                peak_rate = max(
                    peak_rate,
                    rate
                )

                d.ctrl[:] = 0

                d.ctrl[r.ai] = tau


                # ============================================
                # 23. History recording: 100 Hz
                # ============================================

                if k % N == 0:

                    if origin is not None:

                        rel = (

                            body[:2]

                            - origin[:2]
                        )

                    else:

                        rel = np.full(
                            2,
                            np.nan
                        )

                    row = dict(

                        time=t,

                        phase=phase,

                        step=min(

                            index + 1,

                            4 * WALK_CYCLES
                        ),

                        height=body[2],

                        height_ref=h,

                        base_x=body[0],

                        base_y=body[1],

                        dx_mm=1000 * rel[0],

                        dy_mm=1000 * rel[1],

                        roll_deg=np.degrees(
                            angles[0]
                        ),

                        pitch_deg=np.degrees(
                            angles[1]
                        ),

                        yaw_deg=np.degrees(

                            wrap(
                                angles[2] - yaw0
                            )
                        ),

                        com_x=com[0],

                        com_y=com[1],

                        contacts=int(
                            contact.sum()
                        ),

                        support_margin_mm=(

                            1000

                            * margin(

                                com,

                                feet[
                                    contact,
                                    :2
                                ]
                            )
                        ),

                        triangle_margin_mm=1000 * sm,

                        peak_rate=rate,

                        ik_residual_mm=1000 * residual,

                        ik_iterations=iterations,

                        nonfoot_contact=int(other),

                        swing_leg=LEGS[leg],

                        swing_leg_grf_N=grf[leg, 2],

                        unload_threshold_N=(
                            unload_threshold
                        )
                    )


                    # ----------------------------------------
                    # All foot trajectories and forces
                    # ----------------------------------------

                    for i, n in enumerate(LEGS):

                        row.update({

                            f"z_{n}":
                                feet[i, 2],

                            f"zref_{n}":
                                target[i, 2],

                            f"contact_{n}":
                                int(contact[i]),

                            f"grf_{n}":
                                grf[i, 2],

                            f"grfx_{n}":
                                grf[i, 0],

                            f"grfy_{n}":
                                grf[i, 1],

                            f"x_{n}":
                                feet[i, 0],

                            f"y_{n}":
                                feet[i, 1],

                            f"xref_{n}":
                                target[i, 0],

                            f"yref_{n}":
                                target[i, 1],

                            f"slip_{n}_mm":
                                1000 * slip_path[i],

                            f"slip_peak_{n}_mm":
                                1000 * slip_peak[i]
                        })


                    # ----------------------------------------
                    # All 12 joint states
                    # ----------------------------------------

                    for j, n in enumerate(J_NAMES):

                        row.update({

                            f"q_{n}":
                                d.qpos[r.qi[j]],

                            f"qd_{n}":
                                qd[j],

                            f"dq_{n}":
                                d.qvel[r.vi[j]],

                            f"vd_{n}":
                                vd[j],

                            f"tau_{n}":
                                tau[j]
                        })

                    rows.append(row)


                # ============================================
                # 24. Physics simulation
                # ============================================

                mujoco.mj_step(m, d)

                mujoco.mj_forward(m, d)

                if (

                    vis is not None

                    and k % 20 == 0
                ):

                    vis.sync()

                    delay = (

                        wall

                        +

                        (k + 1)
                        * DT
                        / VIEWER_SPEED

                        -

                        time.perf_counter()
                    )

                    if delay > 0:

                        time.sleep(delay)

            else:

                reason = "Experiment timeout"

    except KeyboardInterrupt:

        reason = "Interrupted by user"


    # ========================================================
    # 25. Failed attempt summary
    # ========================================================

    if attempt_open and reason:

        attempts.append(

            attempt_row(

                "failed",

                ORDER[index % 4]
            )
        )


    # ========================================================
    # 26. Comprehensive experimental evaluation
    # ========================================================

    completed = (

        not reason

        and index == 4 * WALK_CYCLES
    )

    if origin is not None:

        delta = (

            1000

            * (
                r.base()[:2]
                - origin[:2]
            )
        )

    else:

        delta = np.full(
            2,
            np.nan
        )

    active = [

        x

        for x in rows

        if x["phase"] in ACTIVE
    ]

    def avg(key):

        return mean([

            x[key]

            for x in steps
        ])

    height_rmse = rms([

        1000

        * (

            x["height"]

            - x["height_ref"]
        )

        for x in active
    ])

    peak_angle = max(

        (

            max(

                abs(x["roll_deg"]),

                abs(x["pitch_deg"])
            )

            for x in active
        ),

        default=float("nan")
    )

    yaw = np.degrees(

        wrap(

            r.angles()[2]

            - yaw0
        )
    )

    if fixed is not None:

        foot_drift = (

            1000

            * np.max(

                np.linalg.norm(

                    r.feet()[:, :2]

                    -

                    fixed[:, :2],

                    axis=1
                )
            )
        )

    else:

        foot_drift = float("nan")

    landing_drift = max(

        (

            x["foot_drift_mm"]

            for x in steps
        ),

        default=float("nan")
    )

    min_sm = (

        1000 * all_swing_margin

        if all_swing_margin != np.inf

        else float("nan")
    )

    qualified = bool(

        completed

        and failures == 0

        and low_support == 0

        and other_touch == 0

        and np.linalg.norm(delta) <= 5

        and abs(yaw) <= 2

        and foot_drift <= 5

        and landing_drift <= 5

        and min_sm >= 30

        and height_rmse <= 3

        and peak_angle <= 2
    )

    summary = dict(

        group=group,

        description=GROUPS[group],

        success=completed,

        qualified=qualified,

        reason=reason,

        failed_phase=(
            phase if reason else ""
        ),

        steps_completed=index,

        cycles_completed=index // 4,

        requested_cycles=WALK_CYCLES,

        final_dx_mm=delta[0],

        final_dy_mm=delta[1],

        final_drift_mm=np.linalg.norm(
            delta
        ),

        final_yaw_deg=yaw,

        final_foot_drift_mm=foot_drift,

        max_landing_foot_drift_mm=(
            landing_drift
        ),

        height_rmse_mm=height_rmse,

        peak_roll_pitch_deg=peak_angle,

        mean_lift_mm=avg(
            "lift_mm"
        ),

        mean_foot_rmse_mm=avg(
            "rmse_mm"
        ),

        mean_landing_error_mm=avg(

            "landing_error_mm"
        ),

        min_swing_margin_mm=min_sm,

        ik_failures=failures,

        peak_rate_Nm_s=peak_rate,

        support_below3_s=(
            low_support * DT
        ),

        nonfoot_contact_s=(
            other_touch * DT
        ),

        four_contact_pct=(

            100

            * counts[4]

            / max(
                1,
                counts.sum()
            )
        ),

        three_contact_pct=(

            100

            * counts[3]

            / max(
                1,
                counts.sum()
            )
        ),

        sim_time_s=t,

        walk_duration_s=(

            walk_end - 9

            if walk_end is not None

            else float("nan")
        ),

        **{

            f"slip_path_{n}_mm":

                1000 * slip_path[i]

            for i, n

            in enumerate(LEGS)
        },

        **{

            f"slip_peak_{n}_mm":

                1000 * slip_peak[i]

            for i, n

            in enumerate(LEGS)
        }
    )


    # ========================================================
    # 27. CSV saving
    # ========================================================

    for n, data in (

        ("summary", [summary]),

        ("steps", steps),

        ("cycles", cycles),

        ("attempts", attempts),

        ("history", rows)
    ):

        print(

            f"Saving {n}.csv",

            flush=True
        )

        write_csv(

            folder / f"{n}.csv",

            data,

            ("time",)

            if n == "history"

            else ("cycle",)

            if n == "cycles"

            else ("step",)
        )

    print(
        summary,
        flush=True
    )

    plot_results(

        folder,

        rows,

        cycles
    )

    extra_plots(

        folder,

        rows
    )

    return summary


# ============================================================
# 28. Original figures: 01-12
# ============================================================

def plot_results(folder, rows, cycles):

    if rows:

        plots = [

            (

                "01_Height",

                ["height", "height_ref"],

                "m"
            ),

            (

                "02_Foot_Z",

                [f"z_{n}" for n in LEGS],

                "m"
            ),

            (

                "03_Contact",

                [f"contact_{n}" for n in LEGS],

                "contact"
            ),

            (

                "04_Support_Margin",

                [

                    "support_margin_mm",

                    "triangle_margin_mm"
                ],

                "mm"
            ),

            (

                "05_GRF",

                [f"grf_{n}" for n in LEGS],

                "N"
            ),

            (

                "06_Body_Angles",

                [

                    "roll_deg",

                    "pitch_deg",

                    "yaw_deg"
                ],

                "deg"
            ),

            (

                "07_Torque_Rate",

                ["peak_rate"],

                "Nm/s"
            ),

            (

                "08_Body_Drift",

                ["dx_mm", "dy_mm"],

                "mm"
            ),

            (

                "10_IK_Residual",

                ["ik_residual_mm"],

                "mm"
            )
        ]

        t = [
            x["time"]
            for x in rows
        ]

        for name, keys, unit in plots:

            fig, ax = plt.subplots(

                figsize=(11, 4)
            )

            for key in keys:

                ax.plot(

                    t,

                    [
                        x[key]

                        for x in rows
                    ],

                    label=key
                )

            ax.set(

                xlabel="Time (s)",

                ylabel=unit
            )

            ax.legend(
                loc="upper right"
            )

            ax.grid(
                alpha=0.25
            )

            save_fig(
                fig,
                folder,
                name
            )


        # ----------------------------------------------------
        # 09. CoM XY trajectory
        # ----------------------------------------------------

        fig, ax = plt.subplots()

        ax.plot(

            [
                x["com_x"]
                for x in rows
            ],

            [
                x["com_y"]
                for x in rows
            ]
        )

        ax.set(

            xlabel="World X (m)",

            ylabel="World Y (m)",

            aspect="equal"
        )

        ax.grid(
            alpha=0.25
        )

        save_fig(

            fig,

            folder,

            "09_CoM_XY"
        )


        # ----------------------------------------------------
        # 12. Four-foot actual and reference XY
        # ----------------------------------------------------

        fig, axes = plt.subplots(

            2,

            2,

            figsize=(10, 8)
        )

        for ax, n in zip(
            axes.ravel(),
            LEGS
        ):

            ax.plot(

                [
                    x[f"x_{n}"]
                    for x in rows
                ],

                [
                    x[f"y_{n}"]
                    for x in rows
                ],

                label="Actual"
            )

            ax.plot(

                [
                    x[f"xref_{n}"]
                    for x in rows
                ],

                [
                    x[f"yref_{n}"]
                    for x in rows
                ],

                "--",

                label="Target"
            )

            ax.set(

                title=n,

                xlabel="World X (m)",

                ylabel="World Y (m)",

                aspect="equal"
            )

            ax.legend(
                loc="upper right"
            )

            ax.grid(
                alpha=0.25
            )

        save_fig(

            fig,

            folder,

            "12_Foot_XY"
        )


    # --------------------------------------------------------
    # 11. Cycle-level drift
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

                [
                    x["cycle"]
                    for x in cycles
                ],

                [
                    x[key]
                    for x in cycles
                ],

                "o-",

                label=key
            )

        ax.set(

            xlabel="Cycle",

            ylabel="mm"
        )

        ax.legend(
            loc="upper right"
        )

        ax.grid(
            alpha=0.25
        )

        save_fig(

            fig,

            folder,

            "11_Cycle_Drift"
        )


# ============================================================
# 29. Additional figures: 13-19
# ============================================================

def extra_plots(folder, rows):

    if not rows:

        return

    t = [
        x["time"]
        for x in rows
    ]

    for name, keys, ylabel in (

        (

            "13_Stance_Slip_Path",

            [
                f"slip_{n}_mm"
                for n in LEGS
            ],

            "mm"
        ),

        (

            "14_Stance_Slip_Peak",

            [
                f"slip_peak_{n}_mm"
                for n in LEGS
            ],

            "mm"
        ),

        (

            "15_Unloading_Force",

            [

                "swing_leg_grf_N",

                "unload_threshold_N"
            ],

            "N"
        ),

        (

            "16_Horizontal_GRF",

            [
                f"grfx_{n}"
                for n in LEGS
            ]

            +

            [
                f"grfy_{n}"
                for n in LEGS
            ],

            "N"
        )
    ):

        fig, ax = plt.subplots(
            figsize=(11, 4)
        )

        for key in keys:

            ax.plot(

                t,

                [
                    x[key]

                    for x in rows
                ],

                label=key
            )

        ax.set(

            xlabel="Time (s)",

            ylabel=ylabel
        )

        ax.grid(
            alpha=0.25
        )

        ax.legend(

            loc="upper right",

            ncol=2
        )

        save_fig(

            fig,

            folder,

            name
        )


    # --------------------------------------------------------
    # 17. All joint position tracking
    # 18. All joint velocity tracking
    # 19. All joint torque commands
    # --------------------------------------------------------

    for title, actual, reference, ylabel in (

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

            4,

            3,

            figsize=(13, 9),

            sharex=True
        )

        for ax, n in zip(

            axes.ravel(),

            J_NAMES
        ):

            ax.plot(

                t,

                [
                    x[actual + n]
                    for x in rows
                ],

                label=(

                    "actual"

                    if reference

                    else "command"
                )
            )

            if reference:

                ax.plot(

                    t,

                    [
                        x[reference + n]
                        for x in rows
                    ],

                    "--",

                    label="reference"
                )

            ax.set(

                title=n,

                ylabel=ylabel
            )

            ax.grid(
                alpha=0.2
            )

        axes.ravel()[0].legend(

            loc="upper right"
        )

        save_fig(

            fig,

            folder,

            title
        )


# ============================================================
# 30. Main entry
# ============================================================

def main():

    self_test()

    if mujoco is None:

        raise ImportError(

            "Install mujoco in the PyCharm interpreter"
        )

    if not MODEL_PATH.is_file():

        raise FileNotFoundError(

            f"Set MODEL_PATH to your Go2 scene.xml: "

            f"{MODEL_PATH}"
        )

    if (

        type(WALK_CYCLES) is not int

        or WALK_CYCLES < 1

        or not RUN_GROUPS

        or not set(RUN_GROUPS) <= set(GROUPS)

        or VIEWER_SPEED <= 0

        or any(

            v != 0

            for v in (

                STEP_LENGTH_MM,

                TARGET_VX,

                TARGET_VY,

                TARGET_YAW
            )
        )
    ):

        raise ValueError(
            "Invalid settings"
        )

    root = (

        OUTPUT_DIR

        /

        datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )
    )

    root.mkdir(parents=True)

    summaries = []

    for group in RUN_GROUPS:

        print(

            f"\n===== Group {group}: "

            f"{GROUPS[group]} =====",

            flush=True
        )

        summaries.append(

            run(

                group,

                root / group
            )
        )

        write_csv(

            root / "comparison.csv",

            summaries
        )

        if (

            summaries[-1]["reason"]

            == "Interrupted by user"
        ):

            break

    print(

        "Results:",

        root,

        flush=True
    )


if __name__ == "__main__":

    main()