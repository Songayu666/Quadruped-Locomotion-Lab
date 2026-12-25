"""
V6.4.2.3 Go2 In-place Stepping and Drift Suppression

Based on go2_v6_4_2_2_grid_search.py

Group A: Baseline
Group B: CoM drift feedback
Group C: World-frame foot anchors and landing compensation
Group D: Adaptive CoM transfer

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

import csv
import time

from pathlib import Path
from datetime import datetime
from contextlib import nullcontext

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

OUTPUT_DIR = HERE / "results_v6_4_2_3_in_place"

RUN_GROUPS = ("A", "B", "C", "D")

VIEWER_GROUPS = ("A", "B", "C", "D")

VIEWER_SPEED = 1.0

WALK_CYCLES = 20

STEP_LENGTH_MM = 0.0

TARGET_VX = 0.0
TARGET_VY = 0.0
TARGET_YAW = 0.0

SHIFT_S = 1.5
SWING_S = 1.2

LIFT_M = 0.040

SWING_GAIN = 1000.0

DRIFT_KP = 0.6
DRIFT_MAX = 0.020

FOOT_KI = 0.35
FOOT_COMP_MAX = 0.008

PLAN_MARGIN = 0.030

SELF_TEST_ONLY = False


# ============================================================
# 2. Shared controller settings
# ============================================================

DT = 0.001
BODY_DT = 0.01

BODY_INTERVAL = round(BODY_DT / DT)

KP = 200.0
KD = 5.0

RATE_LIMIT = 300.0

ALPHA = -np.expm1(
    -2 * np.pi * 40 * DT
)

CROUCH = 0.18
STAND = 0.27

LEGS = (
    "FL",
    "FR",
    "RL",
    "RR"
)

ORDER = (0, 3, 1, 2)

JOINTS = [
    f"{leg}_{joint}_joint"
    for leg in LEGS
    for joint in ("hip", "thigh", "calf")
]

ACTIVE = (
    "shift",
    "verify",
    "swing",
    "landing"
)

GROUPS = {
    "A": "Baseline",
    "B": "A + CoM drift feedback",
    "C": "B + world foot anchors",
    "D": "C + adaptive CoM transfer"
}


# ============================================================
# 3. Mathematical utilities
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


# ============================================================
# 4. Support polygon and stability margin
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
            (b[0] - a[0]) * (c[1] - a[1])
            -
            (b[1] - a[1]) * (c[0] - a[0])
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
# 5. In-place swing trajectory
# ============================================================

def swing_target(start, end, u):

    u = np.clip(
        u,
        0.0,
        1.0
    )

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


# ============================================================
# 6. Statistical and output utilities
# ============================================================

def mean(values):

    if len(values):

        return float(
            np.mean(values)
        )

    return float("nan")


def rms(values):

    if len(values):

        return float(
            np.sqrt(
                np.mean(
                    np.square(values)
                )
            )
        )

    return float("nan")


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
# 7. Go2 MuJoCo robot model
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

            mujoco.mj_resetData(
                m,
                d
            )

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
    # Numerical damped least-squares IK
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
                @ np.linalg.solve(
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
    # Contact detection and GRF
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
# 8. Main in-place stepping experiment
# ============================================================

def run(group, folder):

    folder.mkdir(parents=True)

    r = Go2()

    m = r.m

    d = r.d

    qprev = qstart = qend = r.crouch()

    qf = d.qpos[r.qi].copy()

    vf = d.qvel[r.vi].copy()

    anchors = r.anchors.copy()

    xy = xystart = xygoal = r.xy.copy()

    yaw_ref = r.yaw

    origin = com0 = fixed = None

    bias = np.zeros(2)

    compensation = np.zeros((4, 2))

    clearance = np.full(4, 0.045)

    integral = np.zeros(5)

    prev_tau = np.zeros(12)

    jp = np.zeros((3, m.nv))

    jr = np.zeros((3, m.nv))

    rows = []

    steps = []

    cycles = []

    phase = "initialize"

    entered = 0.0

    index = 0

    reason = ""

    air = 0.0

    lift = 0.0

    lost = 0.0

    verified = 0.0

    impact = 0.0

    pre_grf = 0.0

    min_margin = np.inf

    err_sq = 0

    err_n = 0

    start = None

    landing = None

    planned_margin = float("nan")

    failures = 0

    consecutive = 0

    low_support = 0

    other_touch = 0

    peak_rate = 0.0

    counts = np.zeros(
        5,
        dtype=int
    )

    cycle_sum = np.zeros(2)

    cycle_n = 0

    walk_end = None

    last = 0.0

    # --------------------------------------------------------
    # State transition
    # --------------------------------------------------------

    def enter(name, t):

        nonlocal phase
        nonlocal entered
        nonlocal verified

        phase = name

        entered = t

        verified = 0.0

        print(
            f"{t:7.3f}s "
            f"{name:10} "
            f"step={index + 1}",
            flush=True
        )

    # --------------------------------------------------------
    # Prepare next swing leg
    # --------------------------------------------------------

    def prepare(t, base, com, feet):

        nonlocal xystart
        nonlocal xygoal

        nonlocal air
        nonlocal lift
        nonlocal lost

        nonlocal min_margin
        nonlocal err_sq
        nonlocal err_n

        nonlocal planned_margin

        leg = ORDER[index % 4]

        triangle = feet[
            np.arange(4) != leg,
            :2
        ]

        xystart = xy.copy()

        # Group A: Baseline

        if group == "A":

            goal = triangle.mean(
                axis=0
            )

        # Group B/C:
        # CoM drift feedback + safety projection

        elif group in ("B", "C"):

            goal = safe_com(
                triangle.mean(axis=0)
                + bias,
                triangle,
                PLAN_MARGIN
            )

        # Group D:
        # Adaptive CoM shift

        else:

            goal = safe_com(
                com0 + bias,
                triangle,
                clearance[leg]
            )

        planned_margin = (
            1000 * margin(
                goal,
                triangle
            )
        )

        xygoal = (
            base[:2]
            + goal
            - com
        )

        air = 0.0

        lift = 0.0

        lost = 0.0

        err_sq = 0

        err_n = 0

        min_margin = np.inf

        enter("shift", t)

    # --------------------------------------------------------
    # MuJoCo viewer
    # --------------------------------------------------------

    if group in VIEWER_GROUPS:

        from mujoco import viewer

        context = viewer.launch_passive(
            m,
            d
        )

    else:

        context = nullcontext(None)

    # --------------------------------------------------------
    # Main simulation
    # --------------------------------------------------------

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
                    15
                    +
                    4 * WALK_CYCLES
                    * (
                        SHIFT_S
                        + SWING_S
                        + 4.1
                    )
                )
                / DT
            )

            for k in range(max_ticks):

                t = last = k * DT

                if (
                    vis is not None
                    and not vis.is_running()
                ):

                    reason = "Viewer closed by user"

                    break

                base = r.base()

                angles = r.angles()

                feet = r.feet()

                com = d.subtree_com[
                    r.body,
                    :2
                ].copy()

                grf, other = r.contacts()

                contact = grf[:, 2] > 1.0

                leg = ORDER[index % 4]

                support = (
                    np.arange(4) != leg
                )

                sm = margin(
                    com,
                    feet[support, :2]
                )

                elapsed = t - entered

                h = (
                    CROUCH
                    +
                    (STAND - CROUCH)
                    * smooth((t - 3) / 4)
                )

                target = anchors.copy()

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
                    or base[2] < 0.10
                    or max(
                        abs(angles[:2])
                    ) > np.deg2rad(45)
                ):

                    reason = "Fall or invalid state"

                    break

                # --------------------------------------------
                # Online statistics
                # --------------------------------------------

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

                # --------------------------------------------
                # State 1: Initialization
                # --------------------------------------------

                if (
                    phase == "initialize"
                    and t >= 9
                ):

                    if not np.all(contact):

                        reason = "Initial contact failed"

                        break

                    origin = base.copy()

                    com0 = com.copy()

                    fixed = feet.copy()

                    anchors = fixed.copy()

                    yaw_ref = (
                        angles[2]
                        + TARGET_YAW
                    )

                    prepare(
                        t,
                        base,
                        com,
                        feet
                    )

                # --------------------------------------------
                # State 2: CoM shift
                # --------------------------------------------

                elif phase == "shift":

                    xy = (
                        xystart
                        +
                        (xygoal - xystart)
                        * smooth(elapsed / SHIFT_S)
                    )

                    if elapsed >= SHIFT_S:

                        enter("verify", t)

                # --------------------------------------------
                # State 3: Support verification
                # --------------------------------------------

                elif phase == "verify":

                    if (
                        np.all(contact)
                        and sm >= 0.008
                    ):

                        verified += DT

                    else:

                        verified = 0.0

                    if verified >= 0.2:

                        start = feet[leg].copy()

                        # Zero forward displacement

                        landing = start.copy()

                        # Group C/D:
                        # Fixed world-frame landing point

                        if group in ("C", "D"):

                            landing = fixed[leg].copy()

                            landing[:2] -= (
                                compensation[leg]
                            )

                        pre_grf = float(
                            grf[leg, 2]
                        )

                        impact = 0.0

                        target[leg] = start

                        enter("swing", t)

                    elif elapsed > 2:

                        reason = (
                            "Pre-lift support gate failed"
                        )

                        break

                # --------------------------------------------
                # State 4: Swing
                # --------------------------------------------

                elif phase == "swing":

                    target[leg] = swing_target(
                        start,
                        landing,
                        elapsed / SWING_S
                    )

                    air += (
                        DT
                        if not contact[leg]
                        else 0.0
                    )

                    lift = max(
                        lift,
                        float(
                            feet[leg, 2] - start[2]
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

                    if (
                        not np.all(contact[support])
                        or not sm >= 0
                    ):

                        lost += DT

                    else:

                        lost = 0.0

                    if elapsed >= SWING_S:

                        enter("landing", t)

                    if lost > 0.05:

                        reason = "Swing support lost"

                        break

                # --------------------------------------------
                # State 5: Landing
                # --------------------------------------------

                elif phase == "landing":

                    target[leg] = landing

                    impact = max(
                        impact,
                        float(grf[leg, 2])
                    )

                    if np.all(contact):

                        verified += DT

                    else:

                        verified = 0.0

                    if verified >= 0.25:

                        # Confirm real foot lift,
                        # not only a desired trajectory.

                        if air < 0.1 or lift < 0.01:

                            reason = (
                                "Insufficient actual lift"
                            )

                            break

                        drift = (
                            feet[leg, :2]
                            - fixed[leg, :2]
                        )

                        landing_error = (
                            feet[leg, :2]
                            - landing[:2]
                        )

                        steps.append(
                            dict(

                                step=index + 1,

                                cycle=index // 4 + 1,

                                leg=LEGS[leg],

                                lift_mm=lift * 1000,

                                airborne_s=air,

                                rmse_mm=(
                                    1000
                                    * np.sqrt(
                                        err_sq
                                        / max(1, err_n)
                                    )
                                ),

                                min_margin_mm=(
                                    min_margin * 1000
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
                                    * np.linalg.norm(
                                        landing_error
                                    )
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

                                landing_peak_N=impact
                            )
                        )

                        # ------------------------------------
                        # Foot drift compensation
                        # ------------------------------------

                        if group in ("C", "D"):

                            compensation[leg] = np.clip(
                                compensation[leg]
                                + FOOT_KI * drift,
                                -FOOT_COMP_MAX,
                                FOOT_COMP_MAX
                            )

                            anchors[leg] = landing

                        else:

                            anchors[leg] = feet[leg]

                        target = anchors.copy()

                        # ------------------------------------
                        # Adaptive stability margin
                        # ------------------------------------

                        if group == "D":

                            clearance[leg] = np.clip(
                                clearance[leg]
                                +
                                (
                                    0.005
                                    if min_margin < 0.035
                                    else -0.002
                                ),
                                0.035,
                                0.060
                            )

                        index += 1

                        # ------------------------------------
                        # Cycle-level drift feedback
                        # ------------------------------------

                        if index % 4 == 0:

                            avg_com = (
                                cycle_sum
                                / max(1, cycle_n)
                            )

                            if group != "A":

                                bias = np.clip(
                                    -DRIFT_KP
                                    * (avg_com - com0),
                                    -DRIFT_MAX,
                                    DRIFT_MAX
                                )

                            cycles.append(
                                dict(

                                    cycle=index // 4,

                                    time=t,

                                    dx_mm=(
                                        1000
                                        * (
                                            base[0]
                                            - origin[0]
                                        )
                                    ),

                                    dy_mm=(
                                        1000
                                        * (
                                            base[1]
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
                                                - fixed[:, :2],
                                                axis=1
                                            )
                                        )
                                    ),

                                    yaw_drift_deg=(
                                        np.degrees(
                                            wrap(
                                                angles[2]
                                                - yaw_ref
                                            )
                                        )
                                    ),

                                    bias_x_mm=(
                                        1000 * bias[0]
                                    ),

                                    bias_y_mm=(
                                        1000 * bias[1]
                                    )
                                )
                            )

                            cycle_sum = np.zeros(2)

                            cycle_n = 0

                            # Save progress every cycle.

                            write_csv(
                                folder / "steps.csv",
                                steps
                            )

                            write_csv(
                                folder / "cycles.csv",
                                cycles
                            )

                        # ------------------------------------
                        # All cycles completed
                        # ------------------------------------

                        if index == 4 * WALK_CYCLES:

                            walk_end = t

                            xystart = xy.copy()

                            xygoal = (
                                base[:2]
                                + feet[:, :2].mean(axis=0)
                                - com
                            )

                            if group != "A":

                                desired_com = (
                                    com
                                    + origin[:2]
                                    - base[:2]
                                )

                                if margin(
                                    desired_com,
                                    feet[:, :2]
                                ) >= 0.02:

                                    xygoal = origin[
                                        :2
                                    ].copy()

                            enter("final", t)

                        else:

                            prepare(
                                t,
                                base,
                                com,
                                feet
                            )

                    elif elapsed > 2:

                        reason = "Landing timeout"

                        break

                # --------------------------------------------
                # State 6: Final standing
                # --------------------------------------------

                elif phase == "final":

                    xy = (
                        xystart
                        +
                        (xygoal - xystart)
                        * smooth(elapsed / 3)
                    )

                    if elapsed >= 5:

                        if not np.all(contact):

                            reason = "Final contact failed"

                        break

                # ============================================
                # 9. Body PI controller, 100 Hz
                # ============================================

                residual = float("nan")

                iterations = -1

                if k % BODY_INTERVAL == 0:

                    err = np.r_[
                        h - base[2],
                        -angles[:2],
                        xy - base[:2]
                    ]

                    ilim = np.array([
                        0.03,
                        0.15,
                        0.15,
                        0.025,
                        0.025
                    ])

                    clim = np.array([
                        0.05,
                        0.20,
                        0.20,
                        0.025,
                        0.025
                    ])

                    integral = np.clip(
                        integral + err * BODY_DT,
                        -ilim,
                        ilim
                    )

                    body_kp = np.array([
                        0.6,
                        0.8,
                        0.8,
                        0.35,
                        0.35
                    ])

                    body_ki = np.array([
                        1.0,
                        1.2,
                        1.2,
                        0.5,
                        0.5
                    ])

                    corr = np.clip(
                        body_kp * err
                        +
                        body_ki * integral,
                        -clim,
                        clim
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

                            yaw_ref,

                            xy + corr[3:],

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
                # 10. Joint PD controller, 1000 Hz
                # ============================================

                qd = (
                    qstart
                    +
                    (k % BODY_INTERVAL)
                    / BODY_INTERVAL
                    * (qend - qstart)
                )

                vd = (
                    qend - qstart
                ) / BODY_DT

                # Low-pass filtering

                qf += ALPHA * (
                    d.qpos[r.qi] - qf
                )

                vf += ALPHA * (
                    d.qvel[r.vi] - vf
                )

                raw = (
                    KP * (qd - qf)
                    +
                    KD * (vd - vf)
                )

                # --------------------------------------------
                # Swing gravity/bias compensation
                # --------------------------------------------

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
                        * d.qfrc_bias[r.vi[sl]]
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

                    raw[sl] += (
                        blend
                        * np.clip(
                            jp[:, r.vi[sl]].T @ force,
                            -3,
                            3
                        )
                    )

                # --------------------------------------------
                # Torque saturation and slew-rate limit
                # --------------------------------------------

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
                # 11. History recording, 100 Hz
                # ============================================

                if k % BODY_INTERVAL == 0:

                    if origin is not None:

                        rel = (
                            base[:2]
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

                        base_x=base[0],

                        base_y=base[1],

                        dx_mm=1000 * rel[0],

                        dy_mm=1000 * rel[1],

                        height=base[2],

                        height_ref=h,

                        roll_deg=np.degrees(
                            angles[0]
                        ),

                        pitch_deg=np.degrees(
                            angles[1]
                        ),

                        yaw_deg=np.degrees(
                            wrap(
                                angles[2] - yaw_ref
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
                                feet[contact, :2]
                            )
                        ),

                        triangle_margin_mm=(
                            1000 * sm
                        ),

                        peak_rate=rate,

                        ik_residual_mm=(
                            1000 * residual
                        ),

                        ik_iterations=iterations,

                        nonfoot_contact=int(other)
                    )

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

                            f"x_{n}":
                                feet[i, 0],

                            f"y_{n}":
                                feet[i, 1],

                            f"xref_{n}":
                                target[i, 0],

                            f"yref_{n}":
                                target[i, 1]
                        })

                    rows.append(row)

                # --------------------------------------------
                # MuJoCo physics step
                # --------------------------------------------

                mujoco.mj_step(m, d)

                mujoco.mj_forward(m, d)

                # --------------------------------------------
                # Real-time visualization
                # --------------------------------------------

                if (
                    vis is not None
                    and k % 20 == 0
                ):

                    vis.sync()

                    delay = (
                        wall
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
    # 12. Summary evaluation
    # ========================================================

    final = r.base()

    if origin is not None:

        delta = (
            1000
            * (
                final[:2]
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

    completed = (
        not reason
        and index == 4 * WALK_CYCLES
    )

    min_sm = min(

        (
            x["min_margin_mm"]
            for x in steps
        ),

        default=float("nan")
    )

    max_fd = max(

        (
            x["foot_drift_mm"]
            for x in steps
        ),

        default=float("nan")
    )

    height_error = rms([

        1000
        * (
            x["height"]
            - x["height_ref"]
        )

        for x in active
    ])

    angle_peak = max(

        (
            max(
                abs(x["roll_deg"]),
                abs(x["pitch_deg"])
            )

            for x in active
        ),

        default=float("nan")
    )

    final_yaw = float(
        np.degrees(
            wrap(
                r.angles()[2]
                - yaw_ref
            )
        )
    )

    if fixed is not None:

        final_foot = (
            1000
            * np.max(
                np.linalg.norm(
                    r.feet()[:, :2]
                    - fixed[:, :2],
                    axis=1
                )
            )
        )

    else:

        final_foot = float("nan")

    cycle_drift = max(

        (
            x["cycle_mean_com_drift_mm"]
            for x in cycles
        ),

        default=float("nan")
    )

    # Strict experimental acceptance criteria.
    # "success" and "qualified" are different.

    qualified = bool(

        completed

        and failures == 0

        and low_support == 0

        and other_touch == 0

        and np.linalg.norm(delta) <= 5

        and abs(final_yaw) <= 2

        and max_fd <= 5

        and final_foot <= 5

        and min_sm >= 30

        and height_error <= 3

        and angle_peak <= 2
    )

    summary = dict(

        group=group,

        description=GROUPS[group],

        success=completed,

        qualified=qualified,

        reason=reason,

        steps_completed=index,

        cycles_completed=index // 4,

        requested_cycles=WALK_CYCLES,

        step_length_mm=STEP_LENGTH_MM,

        target_vx=TARGET_VX,

        target_vy=TARGET_VY,

        target_yaw_rad=TARGET_YAW,

        shift_s=SHIFT_S,

        swing_s=SWING_S,

        lift_ref_mm=LIFT_M * 1000,

        walk_duration_s=(
            walk_end - 9
            if walk_end is not None
            else float("nan")
        ),

        final_dx_mm=delta[0],

        final_dy_mm=delta[1],

        final_drift_mm=np.linalg.norm(
            delta
        ),

        final_yaw_deg=final_yaw,

        max_cycle_mean_com_drift_mm=(
            cycle_drift
        ),

        final_foot_drift_mm=final_foot,

        max_landing_foot_drift_mm=max_fd,

        height_rmse_mm=height_error,

        peak_roll_pitch_deg=angle_peak,

        mean_lift_mm=avg("lift_mm"),

        mean_foot_rmse_mm=avg("rmse_mm"),

        mean_landing_error_mm=avg(
            "landing_error_mm"
        ),

        min_swing_margin_mm=min_sm,

        ik_failures=failures,

        peak_rate_Nm_s=peak_rate,

        four_contact_pct=(
            100
            * counts[4]
            / max(1, counts.sum())
        ),

        three_contact_pct=(
            100
            * counts[3]
            / max(1, counts.sum())
        ),

        support_below3_s=(
            low_support * DT
        ),

        nonfoot_contact_s=(
            other_touch * DT
        ),

        sim_time_s=last
    )

    # ========================================================
    # 13. Automatic CSV saving
    # ========================================================

    for n, data in (

        ("summary", [summary]),

        ("steps", steps),

        ("cycles", cycles),

        ("history", rows)
    ):

        print(
            f"Saving {n}.csv",
            flush=True
        )

        write_csv(

            folder / f"{n}.csv",

            data,

            ("cycle",)
            if n == "cycles"

            else ("time",)
            if n == "history"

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

    return summary


# ============================================================
# 14. Figure generation: PNG and PDF
# ============================================================

def plot_results(folder, rows, cycles):

    if rows:

        plots = [

            (
                "01_Height",
                [
                    "height",
                    "height_ref"
                ],
                "m"
            ),

            (
                "02_Foot_Z",
                [
                    f"z_{n}"
                    for n in LEGS
                ],
                "m"
            ),

            (
                "03_Contact",
                [
                    f"contact_{n}"
                    for n in LEGS
                ],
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
                [
                    f"grf_{n}"
                    for n in LEGS
                ],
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
                [
                    "peak_rate"
                ],
                "Nm/s"
            ),

            (
                "08_Body_Drift",
                [
                    "dx_mm",
                    "dy_mm"
                ],
                "mm"
            ),

            (
                "10_IK_Residual",
                [
                    "ik_residual_mm"
                ],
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
        # 09. CoM world-frame trajectory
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
        # 12. Actual and desired foot XY trajectories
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

            ax.grid(
                alpha=0.25
            )

            ax.legend(
                loc="upper right"
            )

        save_fig(
            fig,
            folder,
            "12_Foot_XY"
        )

    # --------------------------------------------------------
    # 11. Cycle-level cumulative drift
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
# 15. Mathematical self-test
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

        np.array([
            -0.1,
            -0.1
        ]),

        tri,

        0.03
    )

    assert margin(
        p,
        tri
    ) >= 0.03 - 1e-9

    assert np.allclose(

        euler(
            quat(
                0.1,
                -0.2,
                0.3
            )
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

    print(
        "Math self-tests passed "
        "(not a physics simulation)."
    )


# ============================================================
# 16. Main entry
# ============================================================

def main():

    self_test()

    if SELF_TEST_ONLY:

        return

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

        any(
            v != 0

            for v in (

                STEP_LENGTH_MM,

                TARGET_VX,

                TARGET_VY,

                TARGET_YAW
            )
        )

        or type(WALK_CYCLES) is not int

        or WALK_CYCLES < 1

        or not RUN_GROUPS

        or not set(RUN_GROUPS) <= set(GROUPS)

        or len(set(RUN_GROUPS)) != len(RUN_GROUPS)

        or VIEWER_SPEED <= 0

    ):

        raise ValueError(
            "Invalid in-place experiment settings"
        )

    root = (

        OUTPUT_DIR

        / datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )
    )

    root.mkdir(
        parents=True
    )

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