# -*- coding: utf-8 -*-
"""
V6.4.2.5 - Go2 Contact-gated Diagonal Trot
四足机器人对角步态生成与控制
Windows PyCharm / MuJoCo
Simulation only
"""

from pathlib import Path
from datetime import datetime
from contextlib import nullcontext
import csv
import time
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import mujoco
except ImportError:
    mujoco = None


# ==========================================================
# 1. PyCharm configuration
# ==========================================================

HERE = Path(__file__).resolve().parent

MODEL_PATH = (
    Path(__file__).resolve().parents[3] / "third_party" / "mujoco_menagerie"
    / "unitree_go2"
    / "scene.xml"
)

OUTPUT_DIR = HERE / "results_v6_4_2_5_trot"

# stride_mm, shift_s, swing_s, unloading_ramp_s

GROUPS = {
    "A": (0., .6, .65, .35),
    "B": (20., .6, .65, .35),
    "C": (40., .6, .65, .35),
    "D": (40., .3, .40, .25)
}

# RUN_GROUPS = ("A", "B", "C", "D")
# VIEWER_GROUPS = ("A",)
#
VIEWER_SPEED = 1.
# CYCLES = 3
RUN_GROUPS = ("B", "C", "D")
VIEWER_GROUPS = ()
CYCLES = 3


DT = .001
BODY_DT = .01
N = round(BODY_DT / DT)

KP = 200.
KD = 5.
RATE = 300.

ALPHA = -np.expm1(-2*np.pi*40*DT)

CROUCH = .18
STAND = .27
LIFT = .040

BODY_KP = np.array([.6, .8, .8, .35, .35])
BODY_KI = np.array([1., 1.2, 1.2, .5, .5])

ILIM = np.array([.03, .15, .15, .025, .025])
CLIM = np.array([.05, .20, .20, .025, .025])

LEGS = ("FL", "FR", "RL", "RR")

JOINTS = [
    f"{leg}_{joint}_joint"
    for leg in LEGS
    for joint in ("hip", "thigh", "calf")
]

PAIRS = (
    np.array([0, 3]),
    np.array([1, 2])
)

ACTIVE = (
    "shift", "verify", "unload", "swing", "landing"
)

CONTACT_N = 1.
UNLOAD_FRAC = .25
UNLOAD_Z_MAX = .025
UNLOAD_TIMEOUT = 2.5
SUPPORT_LOSS_MAX = .060


# ==========================================================
# 2. Optional experiment switches
# ==========================================================

NOISE_STD_Q = 0.
NOISE_STD_DQ = 0.

PUSH_N = 0.
PUSH_DURATION = .15

ENABLE_SWING_FEEDBACK = True
ENABLE_STANCE_FEEDBACK = True
ENABLE_LINE_FEEDBACK = True

SEED = 2026


# ==========================================================
# 3. Mathematical utilities
# ==========================================================

def smooth(u):
    u = np.clip(u, 0., 1.)
    return u**3 * (10 - 15*u + 6*u*u)


def wrap(a):
    return (a + np.pi) % (2*np.pi) - np.pi


def euler(q):
    w, x, y, z = q

    return np.array([
        np.arctan2(
            2*(w*x+y*z),
            1-2*(x*x+y*y)
        ),
        np.arcsin(
            np.clip(2*(w*y-z*x), -1, 1)
        ),
        np.arctan2(
            2*(w*z+x*y),
            1-2*(y*y+z*z)
        )
    ])


def quat(r, p, y):
    cr, cp, cy = np.cos(np.array([r, p, y])/2)
    sr, sp, sy = np.sin(np.array([r, p, y])/2)

    return np.array([
        cr*cp*cy+sr*sp*sy,
        sr*cp*cy-cr*sp*sy,
        cr*sp*cy+sr*cp*sy,
        cr*cp*sy-sr*sp*cy
    ])


def limit(v, cap):
    return v * min(
        1.,
        cap / max(np.linalg.norm(v), 1e-12)
    )


def segment_projection(p, a, b, edge=.05):
    v = b-a

    u = np.clip(
        (p-a) @ v / max(v @ v, 1e-12),
        edge,
        1-edge
    )

    return a+u*v


def line_metrics(p, a, b):
    v = b-a
    length = np.linalg.norm(v)

    if length < 1e-8:
        return np.nan, np.nan

    u = (p-a) @ v / length**2

    perpendicular = (
        v[0]*(p-a)[1]
        - v[1]*(p-a)[0]
    ) / length

    return float(perpendicular), float(u)


def swing(start, end, u):
    u = float(np.clip(u, 0., 1.))

    p = start+(end-start)*smooth(u)

    apex = max(start[2], end[2]+LIFT)

    if u <= .5:
        p[2] = start[2]+(
            apex-start[2]
        )*smooth(2*u)
    else:
        p[2] = apex+(
            end[2]-apex
        )*smooth(2*u-1)

    return p


def foothold(initial, pair, index, length, direction):
    p = initial[pair].copy()

    p[:, :2] += (
        index//2+1
    )*length*direction

    return p


def mean(x):
    return float(np.mean(x)) if len(x) else np.nan


# ==========================================================
# 4. File and figure utilities
# ==========================================================

def write_csv(path, rows):
    keys = list(
        dict.fromkeys(
            k for row in rows for k in row
        )
    ) or ["time"]

    tmp = path.with_suffix(".csv.tmp")

    with tmp.open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=keys
        )

        writer.writeheader()
        writer.writerows(rows)

    tmp.replace(path)


def save_fig(fig, folder, name):
    fig.tight_layout()

    for ext in ("png", "pdf"):
        fig.savefig(
            folder/f"{name}.{ext}",
            dpi=160
        )

    plt.close(fig)


# ==========================================================
# 5. Go2 model interface
# ==========================================================

class Go2:

    def __init__(self):

        self.m = m = mujoco.MjModel.from_xml_path(
            str(MODEL_PATH)
        )

        m.opt.timestep = DT
        m.opt.gravity[:] = [0, 0, -9.81]

        self.d = mujoco.MjData(m)
        self.ik = mujoco.MjData(m)

        d = self.d

        def obj(kind, name):

            i = mujoco.mj_name2id(
                m, kind, name
            )

            if i < 0:
                raise RuntimeError(
                    f"Missing model object: {name}"
                )

            return i

        joints = np.array([
            obj(
                mujoco.mjtObj.mjOBJ_JOINT,
                name
            )
            for name in JOINTS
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
                & (m.actuator_trnid[:, 0] == j)
            )

            if len(a) != 1:
                raise RuntimeError(
                    "Expected one torque motor per joint"
                )

            acts.append(a[0])

        self.ai = a = np.array(acts)

        if not (
            np.allclose(m.actuator_gear[a, 0], 1)
            and np.allclose(m.actuator_gainprm[a, 0], 1)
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
                "Direct torque actuators required"
            )

        free = np.flatnonzero(
            m.jnt_type == mujoco.mjtJoint.mjJNT_FREE
        )

        if len(free) != 1:
            raise RuntimeError(
                "Expected one floating base"
            )

        self.b = int(m.jnt_qposadr[free[0]])
        self.body = int(m.jnt_bodyid[free[0]])

        self.fi = np.array([
            obj(mujoco.mjtObj.mjOBJ_GEOM, n)
            for n in LEGS
        ])

        self.fb = m.geom_bodyid[self.fi]

        self.floor = obj(
            mujoco.mjtObj.mjOBJ_GEOM,
            "floor"
        )

        self.lookup = {
            int(g): i for i, g in enumerate(self.fi)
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
            m, mujoco.mjtObj.mjOBJ_KEY, "home"
        )

        if key >= 0:
            mujoco.mj_resetDataKeyframe(m, d, key)
        else:
            mujoco.mj_resetData(m, d)

            d.qpos[self.b:self.b+7] = [
                0, 0, STAND, 1, 0, 0, 0
            ]

            d.qpos[self.qi] = np.tile(
                [0, .9, -1.8], 4
            )

        d.qvel[:] = 0
        d.ctrl[:] = 0

        mujoco.mj_forward(m, d)

        self.home = d.qpos.copy()
        self.xy = self.base()[:2]
        self.yaw = self.angles()[2]
        self.anchors = self.feet()

        self.weight = (
            m.body_subtreemass[self.body]*9.81
        )

    def base(self):
        return self.d.qpos[
            self.b:self.b+3
        ].copy()

    def angles(self):
        return euler(
            self.d.qpos[self.b+3:self.b+7]
        )

    def feet(self):
        return self.d.geom_xpos[self.fi].copy()


    # ======================================================
    # DLS inverse kinematics
    # ======================================================

    def solve_ik(
        self, h, roll, pitch, yaw, xy, target, q
    ):

        m, d = self.m, self.ik

        d.qpos[:] = self.home
        d.qvel[:] = 0

        d.qpos[self.b:self.b+3] = [*xy, h]

        d.qpos[self.b+3:self.b+7] = quat(
            roll, pitch, yaw
        )

        q = np.clip(
            q.copy(), self.ql, self.qu
        )

        jp = np.zeros((3, m.nv))
        jr = np.zeros((3, m.nv))

        for it in range(51):

            d.qpos[self.qi] = q

            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)

            feet = d.geom_xpos[self.fi]

            err = target-feet

            residual = float(
                np.max(
                    np.linalg.norm(err, axis=1)
                )
            )

            if residual <= .0001:
                return q, True, residual, it

            if it == 50:
                break

            J = np.zeros((12, 12))

            for i in range(4):

                mujoco.mj_jac(
                    m, d, jp, jr,
                    feet[i],
                    int(self.fb[i])
                )

                J[3*i:3*i+3] = jp[:, self.vi]

            dq = J.T @ np.linalg.solve(
                J @ J.T + .015**2*np.eye(12),
                err.ravel()
            )

            q = np.clip(
                q+np.clip(dq, -.15, .15),
                self.ql,
                self.qu
            )

        return q, False, residual, 50


    # ======================================================
    # Crouching initialization
    # ======================================================

    def crouch(self):

        q, ok, error, _ = self.solve_ik(
            CROUCH, 0, 0, self.yaw, self.xy,
            self.anchors,
            self.home[self.qi]
        )

        if not ok:
            raise RuntimeError(
                f"Crouch IK failed: {1000*error:.3f} mm"
            )

        mujoco.mj_resetData(self.m, self.d)

        self.d.qpos[:] = self.home
        self.d.qpos[self.b+2] = CROUCH
        self.d.qpos[self.qi] = q

        mujoco.mj_forward(self.m, self.d)

        return q


    # ======================================================
    # Contact forces and friction
    # ======================================================

    def contacts(self):

        grf = np.zeros((4, 3))
        wrench = np.zeros(6)

        other = False

        friction = np.full(4, np.nan)

        for i in range(self.d.ncon):

            c = self.d.contact[i]

            if c.efc_address < 0:
                continue

            a, b = int(c.geom1), int(c.geom2)

            if a == self.floor and b in self.lookup:
                j, sign = self.lookup[b], 1

            elif b == self.floor and a in self.lookup:
                j, sign = self.lookup[a], -1

            else:
                other |= a == self.floor or b == self.floor
                continue

            mujoco.mj_contactForce(
                self.m, self.d, i, wrench
            )

            grf[j] += (
                sign
                * np.asarray(c.frame).reshape(3, 3).T
                @ wrench[:3]
            )

            if (
                wrench[0] > CONTACT_N
                and c.friction[0] > 0
                and c.friction[1] > 0
            ):

                ratio = np.linalg.norm(
                    wrench[1:3]
                    / (wrench[0]*c.friction[:2])
                )

                friction[j] = np.nanmax([
                    friction[j], ratio
                ])

        return grf, other, friction


# ==========================================================
# 6. Trot experiment and controller
# ==========================================================

def run(group, folder):

    folder.mkdir(parents=True, exist_ok=True)

    stride, shift_s, swing_s, ramp = GROUPS[group]
    length = stride/1000

    r = Go2()
    m, d = r.m, r.d

    rng = np.random.default_rng(SEED)

    qprev = r.crouch()

    qstart = qprev.copy()
    qend = qprev.copy()

    qf = d.qpos[r.qi].copy()
    vf = d.qvel[r.vi].copy()

    anchors = r.anchors.copy()

    xy = r.xy.copy()
    yaw0 = r.yaw

    forward = np.array([
        np.cos(yaw0), np.sin(yaw0)
    ])

    lateral = np.array([
        -forward[1], forward[0]
    ])

    origin = com0 = fixed = None

    planned = np.zeros(2)

    xystart = xy.copy()
    xygoal = xy.copy()

    com_start = com_goal = np.zeros(2)

    comp = np.zeros((4, 2))

    integral = np.zeros(5)
    prev_tau = np.zeros(12)

    jp = np.zeros((3, m.nv))
    jr = np.zeros((3, m.nv))

    old_feet = r.feet()
    old_com = d.subtree_com[r.body, :2].copy()

    foot_vel = np.zeros((4, 3))
    com_vel = np.zeros(2)

    prev_contact = np.zeros(4, dtype=bool)

    slip = np.zeros(4)

    phase, entered, index = "initialize", 0., 0

    total = 2*CYCLES

    rows = []
    attempts = []
    steps = []
    cycles = []

    reason = ""

    gate = lost = both_air = 0.

    air = np.zeros(2)
    lift = np.zeros(2)
    unload_z = np.zeros(2)

    start = swing_start = landing = nominal = None

    threshold = UNLOAD_FRAC*r.weight/4

    t = 0.

    failures = consecutive = low_support = other_touch = 0

    counts = np.zeros(5, dtype=int)

    peak_rate = energy = positive_work = 0.

    error_sum = np.zeros(2)
    error_n = 0

    sync_mismatch = 0.
    line_peak = 0.
    line_abs = np.nan

    contact = np.zeros(4, dtype=bool)
    grf = np.zeros((4, 3))

    attempt_open = False

    unload_time = 0.
    unload_force = np.full(2, np.nan)

    walk_end = None


    # ======================================================
    # FSM transition
    # ======================================================

    def enter(name):

        nonlocal phase, entered, gate

        phase, entered, gate = name, t, 0.

        print(
            f"{t:7.3f}s {name:11s} pair={index+1}",
            flush=True
        )


    # ======================================================
    # Diagonal foothold planning
    # ======================================================

    def prepare(body, com, feet):

        nonlocal xystart, xygoal
        nonlocal com_start, com_goal, planned
        nonlocal nominal, landing, start
        nonlocal air, lift, unload_z, both_air, lost
        nonlocal error_sum, error_n
        nonlocal sync_mismatch, line_peak
        nonlocal attempt_open, unload_time, unload_force

        pair = PAIRS[index % 2]

        support = PAIRS[1-index % 2]

        a, b = feet[support, :2]

        center = (
            com0
            + ((index+.5)/2)*length*forward
        )

        planned = segment_projection(
            center, a, b, .15
        )

        com_start = planned.copy()

        com_goal = segment_projection(
            com0+((index+1)/2)*length*forward,
            a, b, .15
        )

        xystart = xy.copy()

        xygoal = body[:2]+planned-com

        nominal = foothold(
            fixed, pair, index, length, forward
        )

        landing = nominal.copy()
        landing[:, :2] -= comp[pair]

        start = None

        air = np.zeros(2)
        lift = np.zeros(2)
        unload_z = np.zeros(2)

        both_air = lost = sync_mismatch = line_peak = 0.

        error_sum = np.zeros(2)
        error_n = 0

        unload_time = 0.
        unload_force = np.full(2, np.nan)

        attempt_open = True

        enter("shift")


    def attempt(status):

        pair = PAIRS[index % 2]

        return dict(
            half_cycle=index+1,
            cycle=index//2+1,
            pair="+".join(LEGS[i] for i in pair),
            phase=phase,
            status=status,
            time=t,
            reason=reason,
            both_air_s=both_air,
            min_lift_mm=1000*min(lift),
            support_line_error_mm=1000*line_peak,
            force_1_N=grf[pair[0], 2],
            force_2_N=grf[pair[1], 2],
            unload_time_s=unload_time,
            unload_force_1_N=unload_force[0],
            unload_force_2_N=unload_force[1],
            support_contacts=int(
                contact[PAIRS[1-index % 2]].sum()
            )
        )


    # ======================================================
    # MuJoCo viewer
    # ======================================================

    if group in VIEWER_GROUPS:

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

                    vis.cam.trackbodyid = r.body
                    vis.cam.distance = 1.6
                    vis.cam.azimuth = 135
                    vis.cam.elevation = -20

                vis.sync()

            wall = time.perf_counter()

            max_ticks = int(
                (16+total*(shift_s+swing_s+6))/DT
            )

            for k in range(max_ticks):

                t = k*DT

                if vis is not None and not vis.is_running():

                    reason = "Viewer closed by user"
                    break

                body = r.base()
                angles = r.angles()
                feet = r.feet()

                com = d.subtree_com[r.body, :2].copy()

                grf, other, friction = r.contacts()

                contact = grf[:, 2] > CONTACT_N

                pair = PAIRS[index % 2]
                support = PAIRS[1-index % 2]

                a, b = feet[support, :2]

                e, u = line_metrics(com, a, b)

                line_abs = abs(e)

                elapsed = t-entered

                h = CROUCH+(STAND-CROUCH)*smooth(
                    (t-3)/4
                )

                target = anchors.copy()

                delta = feet-old_feet

                foot_vel += .17*(
                    delta/DT-foot_vel
                )

                com_vel += .12*(
                    (com-old_com)/DT-com_vel
                )


                # ==========================================
                # Capture Point diagnostic
                # ==========================================

                cp = com + com_vel/np.sqrt(
                    9.81/max(body[2], .10)
                )

                cp_e, cp_u = line_metrics(cp, a, b)

                if (
                    not np.all(np.isfinite(d.qpos))
                    or not np.all(np.isfinite(d.qvel))
                    or body[2] < .12
                    or max(abs(angles[:2])) > np.deg2rad(35)
                ):

                    reason = "Fall or invalid state"
                    break


                # ==========================================
                # Actual contact and energy measurements
                # ==========================================

                if phase in ACTIVE:

                    counts[int(contact.sum())] += 1

                    low_support += int(contact.sum() < 2)

                    other_touch += int(other)

                    mask = contact & prev_contact

                    if phase in ("unload", "swing", "landing"):
                        mask[pair] = False

                    slip[mask] += np.linalg.norm(
                        delta[mask, :2],
                        axis=1
                    )

                    power = (
                        d.qfrc_actuator[r.vi]
                        * d.qvel[r.vi]
                    )

                    energy += float(
                        np.sum(abs(power))
                    )*DT

                    positive_work += float(
                        np.sum(np.maximum(power, 0))
                    )*DT

                old_feet = feet.copy()
                old_com = com.copy()
                prev_contact = contact.copy()


                # ==========================================
                # State 1: Initialize
                # ==========================================

                if phase == "initialize" and t >= 9:

                    if not np.all(contact):

                        reason = "Initial contact failed"
                        break

                    origin = body.copy()
                    com0 = com.copy()
                    fixed = feet.copy()

                    anchors = fixed.copy()

                    yaw0 = angles[2]

                    forward = np.array([
                        np.cos(yaw0), np.sin(yaw0)
                    ])

                    lateral = np.array([
                        -forward[1], forward[0]
                    ])

                    target = anchors.copy()

                    prepare(body, com, feet)


                # ==========================================
                # State 2: CoM shift
                # ==========================================

                elif phase == "shift":

                    xy = xystart+(xygoal-xystart)*smooth(
                        elapsed/shift_s
                    )

                    if elapsed >= shift_s:
                        enter("verify")


                # ==========================================
                # State 3: Verify diagonal support
                # ==========================================

                elif phase == "verify":

                    valid = (
                        np.all(contact)
                        and line_abs <= .025
                        and .10 <= u <= .90
                    )

                    gate = gate+DT if valid else 0.

                    if gate >= .10:

                        start = feet[pair].copy()
                        target[pair] = start

                        enter("unload")

                    elif elapsed > 1.5:

                        reason = "Diagonal alignment timeout"
                        break


                # ==========================================
                # State 4: Adaptive pair unloading
                # ==========================================

                elif phase == "unload":

                    valid = np.all(contact[support])

                    unload_z = np.maximum(
                        unload_z,
                        .010*smooth(elapsed/ramp)
                    )

                    excess = np.maximum(
                        grf[pair, 2]-threshold,
                        0.
                    )

                    if valid and elapsed >= ramp:

                        unload_z = np.minimum(
                            UNLOAD_Z_MAX,
                            unload_z + np.where(
                                excess > 0,
                                np.minimum(
                                    .035,
                                    .003+.003*excess
                                ),
                                0.
                            )*DT
                        )

                    target[pair] = start
                    target[pair, 2] += unload_z

                    gate = (
                        gate+DT
                        if valid and np.all(
                            grf[pair, 2] <= threshold
                        )
                        else 0.
                    )

                    lost = (
                        0. if valid else lost+DT
                    )

                    if lost > SUPPORT_LOSS_MAX:

                        reason = "Diagonal support lost in unload"
                        break

                    unload_time = elapsed
                    unload_force = grf[pair, 2].copy()

                    if elapsed >= ramp and gate >= .035:

                        swing_start = target[pair].copy()
                        enter("swing")

                    elif elapsed > UNLOAD_TIMEOUT:

                        reason = "Pair unloading timeout"
                        break


                # ==========================================
                # State 5: Diagonal swing
                # ==========================================

                elif phase == "swing":

                    u_s = float(
                        np.clip(elapsed/swing_s, 0, 1)
                    )

                    target[pair] = np.array([
                        swing(
                            swing_start[j],
                            landing[j],
                            u_s
                        )
                        for j in range(2)
                    ])

                    planned = (
                        com_start
                        + (com_goal-com_start)*smooth(u_s)
                    )

                    xy = xygoal+(planned-com_start)

                    air += DT*(~contact[pair])

                    both_air += DT*int(
                        not np.any(contact[pair])
                    )

                    sync_mismatch += DT*int(
                        contact[pair[0]]
                        != contact[pair[1]]
                    )

                    lift = np.maximum(
                        lift,
                        feet[pair, 2]-start[:, 2]
                    )

                    error_sum += np.sum(
                        (feet[pair]-target[pair])**2,
                        axis=1
                    )

                    error_n += 1

                    line_peak = (
                        max(line_peak, line_abs)
                        if np.isfinite(line_abs)
                        else np.inf
                    )

                    lost = (
                        0.
                        if np.all(contact[support])
                        else lost+DT
                    )

                    if lost > SUPPORT_LOSS_MAX:

                        reason = "Diagonal support lost in swing"
                        break

                    if elapsed >= swing_s:

                        enter("landing")


                # ==========================================
                # State 6: Pair landing
                # ==========================================

                elif phase == "landing":

                    target[pair] = landing

                    gate = (
                        gate+DT
                        if np.all(contact)
                        else 0.
                    )

                    if gate >= .15:

                        if (
                            both_air < .050
                            or min(lift) < .010
                            or min(air) < .080
                        ):

                            reason = "Insufficient simultaneous diagonal lift"
                            break

                        actual = feet[pair, :2]

                        err = actual-nominal[:, :2]

                        for j, leg in enumerate(pair):

                            steps.append(dict(
                                half_cycle=index+1,
                                cycle=index//2+1,
                                leg=LEGS[leg],
                                actual_lift_mm=1000*lift[j],
                                airborne_s=air[j],

                                actual_foot_forward_mm=1000*(
                                    (actual[j]-start[j, :2])
                                    @ forward
                                ),

                                rmse_mm=1000*np.sqrt(
                                    error_sum[j]/max(1, error_n)
                                ),

                                nominal_error_mm=1000*np.linalg.norm(
                                    err[j]
                                ),

                                landing_error_mm=1000*np.linalg.norm(
                                    actual[j]-landing[j, :2]
                                ),

                                unload_z_mm=1000*unload_z[j],
                                unload_time_s=unload_time,
                                unload_force_N=unload_force[j],

                                both_air_s=both_air,

                                sync_mismatch_s=sync_mismatch,

                                line_peak_mm=1000*line_peak
                            ))

                            comp[leg] = limit(
                                comp[leg]+.35*err[j],
                                .008
                            )

                        attempts.append(
                            attempt("completed")
                        )

                        attempt_open = False

                        anchors[pair] = landing

                        target = anchors.copy()

                        index += 1


                        # One full Trot cycle

                        if index % 2 == 0:

                            rel = body[:2]-origin[:2]

                            cycles.append(dict(
                                cycle=index//2,
                                time=t,

                                expected_forward_mm=(
                                    1000*(index//2)*length
                                ),

                                actual_forward_mm=(
                                    1000*(rel @ forward)
                                ),

                                lateral_mm=(
                                    1000*(rel @ lateral)
                                ),

                                yaw_deg=np.degrees(
                                    wrap(angles[2]-yaw0)
                                )
                            ))

                            for name, data in (
                                ("steps", steps),
                                ("cycles", cycles),
                                ("attempts", attempts)
                            ):

                                write_csv(
                                    folder/f"{name}.csv",
                                    data
                                )


                        # All requested cycles finished

                        if index == total:

                            walk_end = t

                            xystart = xy.copy()

                            xygoal = (
                                body[:2]
                                + feet[:, :2].mean(axis=0)
                                - com
                            )

                            enter("final")

                        else:

                            prepare(body, com, feet)

                    elif elapsed > 1.:

                        reason = "Pair landing timeout"
                        break


                # ==========================================
                # State 7: Final stabilization
                # ==========================================

                elif phase == "final":

                    xy = xystart+(xygoal-xystart)*smooth(
                        elapsed/2
                    )

                    gate = (
                        gate+DT
                        if elapsed >= 2 and np.all(contact)
                        else 0.
                    )

                    if elapsed >= 3:

                        if gate < .25:
                            reason = "Final contact failed"

                        break


                # ==========================================
                # Body PI control and DLS IK, 100 Hz
                # ==========================================

                residual = np.nan
                iterations = -1

                if k % N == 0:

                    correction = np.zeros(2)

                    if (
                        ENABLE_LINE_FEEDBACK

                        and phase in (
                            "verify",
                            "unload",
                            "swing",
                            "landing"
                        )
                    ):

                        correction = limit(
                            .45*(planned-com)
                            - .04*com_vel,
                            .018
                        )

                    xyref = xy+correction

                    yaw_ref = yaw0+np.clip(
                        .65*wrap(yaw0-angles[2]),
                        -.08,
                        .08
                    )

                    err = np.r_[
                        h-body[2],
                        -angles[:2],
                        xyref-body[:2]
                    ]

                    integral = np.clip(
                        integral+err*BODY_DT,
                        -ILIM,
                        ILIM
                    )

                    corr = np.clip(
                        BODY_KP*err+BODY_KI*integral,
                        -CLIM,
                        CLIM
                    )

                    qnew, ok, residual, iterations = (
                        r.solve_ik(
                            np.clip(h+corr[0], .14, .34),
                            corr[1],
                            corr[2],
                            yaw_ref,
                            xyref+corr[3:],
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


                # ==========================================
                # Joint PD control, 1000 Hz
                # ==========================================

                qd = qstart+(
                    (k % N)/N
                )*(qend-qstart)

                vd = (qend-qstart)/BODY_DT

                qobs = (
                    d.qpos[r.qi]
                    + rng.normal(0, NOISE_STD_Q, 12)
                    if NOISE_STD_Q
                    else d.qpos[r.qi]
                )

                vobs = (
                    d.qvel[r.vi]
                    + rng.normal(0, NOISE_STD_DQ, 12)
                    if NOISE_STD_DQ
                    else d.qvel[r.vi]
                )

                qf += ALPHA*(qobs-qf)

                vf += ALPHA*(vobs-vf)

                raw = KP*(qd-qf)+KD*(vd-vf)


                # ==========================================
                # Swing-foot Cartesian feedback
                # ==========================================

                if ENABLE_SWING_FEEDBACK and phase == "swing":

                    u_s = np.clip(
                        (t-entered)/swing_s,
                        0,
                        1
                    )

                    blend = (
                        smooth(u_s/.15)
                        * smooth((1-u_s)/.15)
                    )

                    for j, leg in enumerate(pair):

                        sl = slice(3*leg, 3*leg+3)

                        mujoco.mj_jac(
                            m, d, jp, jr,
                            feet[leg],
                            int(r.fb[leg])
                        )

                        force = np.clip(
                            1000*(target[leg]-feet[leg]),
                            -15,
                            15
                        )

                        lo = max(0, u_s-DT/swing_s)
                        hi = min(1, u_s+DT/swing_s)

                        vel = (
                            swing(
                                swing_start[j],
                                landing[j],
                                hi
                            )

                            - swing(
                                swing_start[j],
                                landing[j],
                                lo
                            )
                        ) / max(DT, (hi-lo)*swing_s)

                        force[:2] = limit(
                            1600*(
                                target[leg, :2]
                                - feet[leg, :2]
                            )

                            + 35*(
                                vel[:2]-foot_vel[leg, :2]
                            ),

                            20.
                        )

                        raw[sl] += blend*(
                            d.qfrc_bias[r.vi[sl]]

                            + np.clip(
                                jp[:, r.vi[sl]].T @ force,
                                -5.,
                                5.
                            )
                        )


                # ==========================================
                # Stance-foot feedback
                # ==========================================

                if ENABLE_STANCE_FEEDBACK and phase in ACTIVE:

                    for leg in range(4):

                        if not contact[leg]:

                            continue

                        if (
                            leg in pair
                            and phase in (
                                "unload", "swing", "landing"
                            )
                        ):

                            continue

                        sl = slice(3*leg, 3*leg+3)

                        mujoco.mj_jac(
                            m, d, jp, jr,
                            feet[leg],
                            int(r.fb[leg])
                        )

                        f = limit(
                            450*(
                                target[leg, :2]
                                - feet[leg, :2]
                            )
                            - 12*foot_vel[leg, :2],

                            min(
                                8.,
                                .25*max(grf[leg, 2], 0.)
                            )
                        )

                        raw[sl] += np.clip(
                            jp[:2, r.vi[sl]].T @ f,
                            -2.,
                            2.
                        )


                # ==========================================
                # Torque saturation and rate limiting
                # ==========================================

                tau = prev_tau+np.clip(
                    np.clip(raw, r.tl, r.tu)-prev_tau,
                    -RATE*DT,
                    RATE*DT
                )

                rate = float(
                    np.max(abs(tau-prev_tau))/DT
                )

                peak_rate = max(peak_rate, rate)

                prev_tau = tau.copy()

                d.ctrl[:] = 0

                d.ctrl[r.ai] = tau


                # ==========================================
                # Optional external disturbance
                # ==========================================

                d.xfrc_applied[:] = 0

                if (
                    PUSH_N
                    and 10.5 <= t < 10.5+PUSH_DURATION
                ):

                    d.xfrc_applied[r.body, :2] = (
                        PUSH_N*lateral
                    )


                # ==========================================
                # Detailed logging at 100 Hz
                # ==========================================

                if k % N == 0:

                    rel = (
                        body[:2]-origin[:2]
                        if origin is not None
                        else np.full(2, np.nan)
                    )

                    row = dict(
                        time=t,
                        phase=phase,
                        half_cycle=min(index+1, total),
                        height=body[2],
                        height_ref=h,
                        forward_mm=1000*(rel @ forward),
                        lateral_mm=1000*(rel @ lateral),
                        roll_deg=np.degrees(angles[0]),
                        pitch_deg=np.degrees(angles[1]),
                        yaw_deg=np.degrees(
                            wrap(angles[2]-yaw0)
                        ),

                        com_x=com[0],
                        com_y=com[1],

                        contacts=int(contact.sum()),

                        support_line_mm=1000*e,
                        capture_line_mm=1000*cp_e,
                        line_u=u,
                        capture_u=cp_u,

                        rate=rate,

                        ik_residual_mm=1000*residual,
                        ik_iterations=iterations,

                        energy_J=energy,
                        positive_work_J=positive_work,

                        nonfoot_contact=int(other),

                        both_air_s=both_air,

                        unload_threshold_N=threshold
                    )

                    for i, n in enumerate(LEGS):

                        row.update({

                            f"z_{n}": feet[i, 2],
                            f"zref_{n}": target[i, 2],

                            f"x_{n}": feet[i, 0],
                            f"y_{n}": feet[i, 1],

                            f"xref_{n}": target[i, 0],
                            f"yref_{n}": target[i, 1],

                            f"contact_{n}": int(contact[i]),

                            f"grf_{n}": grf[i, 2],
                            f"grfx_{n}": grf[i, 0],
                            f"grfy_{n}": grf[i, 1],

                            f"friction_{n}": friction[i],

                            f"slip_{n}_mm": 1000*slip[i]
                        })

                    for j, n in enumerate(JOINTS):

                        row.update({

                            f"q_{n}": d.qpos[r.qi[j]],
                            f"qd_{n}": qd[j],

                            f"dq_{n}": d.qvel[r.vi[j]],
                            f"vd_{n}": vd[j],

                            f"tau_{n}": tau[j],

                            f"actual_tau_{n}": (
                                d.qfrc_actuator[r.vi[j]]
                            )
                        })

                    for j, n in enumerate((
                        "h", "roll", "pitch", "x", "y"
                    )):

                        row[f"pi_{n}"] = integral[j]

                    rows.append(row)


                # ==========================================
                # Simulation step
                # ==========================================

                mujoco.mj_step(m, d)

                mujoco.mj_forward(m, d)

                if vis is not None and k % 20 == 0:

                    vis.sync()

                    delay = (
                        wall
                        + (k+1)*DT/VIEWER_SPEED
                        - time.perf_counter()
                    )

                    if delay > 0:

                        time.sleep(delay)

            else:

                reason = "Experiment timeout"

    except KeyboardInterrupt:

        reason = "Interrupted by user"


    # ======================================================
    # 7. Performance evaluation
    # ======================================================

    if attempt_open and reason:

        status = (
            "interrupted"
            if reason in (
                "Interrupted by user",
                "Viewer closed by user"
            )
            else "failed"
        )

        attempts.append(attempt(status))

    success = not reason and index == total

    rel = (
        r.base()[:2]-origin[:2]
        if origin is not None
        else np.full(2, np.nan)
    )

    distance = float(rel @ forward)

    walk_s = (
        walk_end-9
        if walk_end is not None
        else np.nan
    )

    walk_rows = [
        x for x in rows
        if x["phase"] in ACTIVE
    ]

    def q_rmse(p, q):

        return np.sqrt(
            mean([
                (x[p]-x[q])**2
                for x in walk_rows
            ])
        )

    walk_distance = (
        cycles[-1]["actual_forward_mm"]/1000
        if success and cycles
        else np.nan
    )

    summary = dict(

        group=group,

        stride_mm=stride,

        shift_s=shift_s,

        swing_s=swing_s,

        success=bool(success),

        reason=reason,

        failed_phase=phase if reason else "",

        noise_std_q=NOISE_STD_Q,

        noise_std_dq=NOISE_STD_DQ,

        push_N=PUSH_N,

        swing_feedback=ENABLE_SWING_FEEDBACK,

        stance_feedback=ENABLE_STANCE_FEEDBACK,

        line_feedback=ENABLE_LINE_FEEDBACK,

        pairs_completed=index,

        steps_completed=2*index,

        cycles_completed=index//2,

        requested_cycles=CYCLES,

        expected_forward_mm=CYCLES*stride,

        final_forward_mm=1000*distance,

        final_lateral_mm=1000*(rel @ lateral),

        final_yaw_deg=np.degrees(
            wrap(r.angles()[2]-yaw0)
        ),

        average_speed_mm_s=(
            1000*distance/(t-9)
            if success and t > 9
            else np.nan
        ),

        gait_duration_s=walk_s,

        sim_time_s=t,

        ik_failures=failures,

        peak_rate_Nm_s=peak_rate,

        less_than_two_contacts_s=low_support*DT,

        nonfoot_contact_s=other_touch*DT,

        two_contact_pct=(
            100*counts[2]/max(1, counts.sum())
        ),

        three_contact_pct=(
            100*counts[3]/max(1, counts.sum())
        ),

        four_contact_pct=(
            100*counts[4]/max(1, counts.sum())
        ),

        mean_lift_mm=mean([
            x["actual_lift_mm"] for x in steps
        ]),

        mean_landing_error_mm=mean([
            x["landing_error_mm"] for x in steps
        ]),

        mean_foot_rmse_mm=mean([
            x["rmse_mm"] for x in steps
        ]),

        mean_pair_air_s=mean([
            x["both_air_s"]
            for x in attempts
            if x["status"] == "completed"
        ]),

        peak_pair_line_mm=max(
            [x["line_peak_mm"] for x in steps],
            default=np.nan
        ),

        absolute_joint_work_J=energy,

        positive_joint_work_J=positive_work,

        mechanical_COT=(
            energy/(r.weight*walk_distance)
            if stride > 0 and walk_distance > .005
            else np.nan
        ),

        height_rmse_mm=1000*q_rmse(
            "height", "height_ref"
        ),

        peak_roll_pitch_deg=max(
            [
                max(
                    abs(x["roll_deg"]),
                    abs(x["pitch_deg"])
                )
                for x in walk_rows
            ],
            default=np.nan
        )
    )


    # ======================================================
    # 8. Independent joint performance
    # ======================================================

    joint = []

    for n in JOINTS:

        joint.append(dict(

            joint=n,

            position_rmse_rad=q_rmse(
                "q_"+n,
                "qd_"+n
            ),

            velocity_rmse_rad_s=q_rmse(
                "dq_"+n,
                "vd_"+n
            ),

            peak_command_Nm=max(
                [
                    abs(x["tau_"+n])
                    for x in walk_rows
                ],
                default=np.nan
            )
        ))


    # ======================================================
    # 9. Export CSV
    # ======================================================

    for name, data in (

        ("summary", [summary]),

        ("steps", steps),

        ("cycles", cycles),

        ("attempts", attempts),

        ("history", rows),

        ("joint_metrics", joint)

    ):

        write_csv(
            folder/f"{name}.csv",
            data
        )

    print(summary, flush=True)

    plots(folder, rows, cycles)

    return summary


# ==========================================================
# 10. Generate scientific figures
# ==========================================================

def plots(folder, rows, cycles):

    if not rows:
        return

    t = [x["time"] for x in rows]

    series = [

        (
            "01_Height",
            ["height", "height_ref"],
            "m"
        ),

        (
            "02_Foot_Z",
            [f"z_{n}" for n in LEGS]
            + [f"zref_{n}" for n in LEGS],
            "m"
        ),

        (
            "03_Contact",
            [f"contact_{n}" for n in LEGS],
            "contact"
        ),

        (
            "04_Diagonal_Line",
            ["support_line_mm", "capture_line_mm"],
            "mm"
        ),

        (
            "05_GRF",
            [f"grf_{n}" for n in LEGS],
            "N"
        ),

        (
            "06_Body_Angles",
            ["roll_deg", "pitch_deg", "yaw_deg"],
            "deg"
        ),

        (
            "07_Torque_Rate",
            ["rate"],
            "Nm/s"
        ),

        (
            "08_Forward",
            ["forward_mm", "lateral_mm"],
            "mm"
        ),

        (
            "10_IK_Residual",
            ["ik_residual_mm"],
            "mm"
        ),

        (
            "13_Stance_Travel",
            [f"slip_{n}_mm" for n in LEGS],
            "mm"
        ),

        (
            "14_Friction",
            [f"friction_{n}" for n in LEGS],
            "ratio"
        ),

        (
            "15_Horizontal_GRF",
            [f"grfx_{n}" for n in LEGS]
            + [f"grfy_{n}" for n in LEGS],
            "N"
        ),

        (
            "16_Energy",
            ["energy_J", "positive_work_J"],
            "J"
        ),

        (
            "20_Body_PI",
            [
                f"pi_{n}"
                for n in ("h", "roll", "pitch", "x", "y")
            ],
            "integral"
        )
    ]

    for name, keys, unit in series:

        fig, ax = plt.subplots(figsize=(10, 4))

        for key in keys:

            ax.plot(
                t,
                [x[key] for x in rows],
                label=key
            )

        ax.set(
            xlabel="Time (s)",
            ylabel=unit
        )

        ax.grid(alpha=.25)

        ax.legend(
            loc="upper right",
            ncol=2
        )

        save_fig(fig, folder, name)


    # CoM trajectory

    fig, ax = plt.subplots()

    ax.plot(
        [x["com_x"] for x in rows],
        [x["com_y"] for x in rows]
    )

    ax.set(
        xlabel="World X (m)",
        ylabel="World Y (m)",
        aspect="equal"
    )

    save_fig(
        fig, folder, "09_CoM_XY"
    )


    # Cycle progression

    if cycles:

        fig, ax = plt.subplots()

        for key in (
            "expected_forward_mm",
            "actual_forward_mm",
            "lateral_mm"
        ):

            ax.plot(
                [x["cycle"] for x in cycles],
                [x[key] for x in cycles],
                "o-",
                label=key
            )

        ax.set(
            xlabel="Cycle",
            ylabel="mm"
        )

        ax.legend(loc="upper left")

        save_fig(
            fig, folder, "11_Cycle_Progress"
        )


    # Four-foot XY trajectories

    fig, axes = plt.subplots(
        2, 2,
        figsize=(9, 7)
    )

    for ax, n in zip(
        axes.ravel(), LEGS
    ):

        ax.plot(
            [x[f"x_{n}"] for x in rows],
            [x[f"y_{n}"] for x in rows],
            label="Actual"
        )

        ax.plot(
            [x[f"xref_{n}"] for x in rows],
            [x[f"yref_{n}"] for x in rows],
            "--",
            label="Reference"
        )

        ax.set(
            title=n,
            xlabel="X (m)",
            ylabel="Y (m)",
            aspect="equal"
        )

        ax.legend(loc="upper right")

    save_fig(
        fig, folder, "12_Foot_XY"
    )


    # Twelve independent joint curves

    for name, a, b, unit in (

        (
            "17_Joint_Position",
            "q_", "qd_", "rad"
        ),

        (
            "18_Joint_Velocity",
            "dq_", "vd_", "rad/s"
        ),

        (
            "19_Joint_Torque",
            "actual_tau_", "tau_", "Nm"
        )
    ):

        fig, axes = plt.subplots(
            4, 3,
            figsize=(12, 9),
            sharex=True
        )

        for ax, n in zip(
            axes.ravel(), JOINTS
        ):

            ax.plot(
                t,
                [x[a+n] for x in rows],
                label="Actual"
            )

            ax.plot(
                t,
                [x[b+n] for x in rows],
                "--",
                label="Reference / Command"
            )

            ax.set(
                title=n,
                ylabel=unit
            )

            ax.grid(alpha=.2)

        axes.ravel()[0].legend(
            loc="upper right"
        )

        save_fig(
            fig, folder, name
        )


# ==========================================================
# 11. Mathematical tests
# ==========================================================

def self_test():

    a = np.array([0., 0.])
    b = np.array([1., 0.])

    assert np.allclose(
        segment_projection(
            np.array([.4, .2]), a, b
        ),
        [.4, 0]
    )

    assert np.allclose(
        line_metrics(
            np.array([.4, .2]), a, b
        ),
        [.2, .4]
    )

    s = np.array([0., 0., .03])
    e = np.array([.04, 0., .02])

    assert np.allclose(swing(s, e, 0), s)
    assert np.allclose(swing(s, e, 1), e)

    assert np.isclose(
        swing(s, e, .5)[2],
        .06
    )

    assert np.allclose(
        euler(quat(.1, -.2, .3)),
        [.1, -.2, .3]
    )

    for i in range(6):

        p = foothold(
            np.zeros((4, 3)),
            PAIRS[i % 2],
            i,
            .04,
            np.array([1., 0.])
        )

        assert np.allclose(
            p[:, 0],
            .04*(i//2+1)
        )

    assert set(PAIRS[0]).isdisjoint(
        PAIRS[1]
    )

    print(
        "Math, pair grouping, trajectory tests passed."
    )


# ==========================================================
# 12. Main entry point
# ==========================================================

def main():

    self_test()

    if mujoco is None:

        raise ImportError(
            "Install mujoco in robot_rl"
        )

    if not MODEL_PATH.is_file():

        raise FileNotFoundError(
            f"Set MODEL_PATH: {MODEL_PATH}"
        )

    if (
        CYCLES < 1
        or VIEWER_SPEED <= 0
        or not set(RUN_GROUPS) <= set(GROUPS)
    ):

        raise ValueError(
            "Invalid settings"
        )

    root = OUTPUT_DIR/datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    root.mkdir(parents=True)

    summaries = []

    for group in RUN_GROUPS:

        print(
            f"\n===== Group {group}: {GROUPS[group]} =====",
            flush=True
        )

        summaries.append(
            run(
                group,
                root/group
            )
        )

        write_csv(
            root/"comparison.csv",
            summaries
        )

        if summaries[-1]["reason"] == "Interrupted by user":

            break

    print(
        "All results:",
        root,
        flush=True
    )


if __name__ == "__main__":

    main()