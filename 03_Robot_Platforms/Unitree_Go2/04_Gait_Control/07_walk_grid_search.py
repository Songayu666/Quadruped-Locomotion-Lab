
"""
V6.4.2 - Go2 Crawl Walk

Five cumulative experiments based on V6.4.1.
A: baseline; B: calibration; C: bias compensation; D: Cartesian feedback; E: reduced CoM shift.

Dependencies:
    mujoco
    numpy
    matplotlib
"""

import os
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"
from pathlib import Path
from dataclasses import dataclass
import csv
import time

try:
    import mujoco
except ImportError:
    mujoco = None  # Allows --self-test without MuJoCo.
import numpy as np
import matplotlib

# Disable interactive rendering for faster batch experiments
matplotlib.use("Agg")

import matplotlib.pyplot as plt


# ============================================================
# 1. Paths
# ============================================================

CURRENT_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    Path(__file__).resolve().parents[3] / "third_party" / "mujoco_menagerie"
    / "unitree_go2"
    / "scene.xml"
)

OUTPUT_DIR = CURRENT_DIR / "results_v6_4_2_1_walk"


# ============================================================
# 2. Global configuration
# ============================================================

DT = 0.001
TOTAL_TIME = 30.0

JOINT_CONTROL_HZ = 1000
BODY_CONTROL_HZ = 100

BODY_DT = 1.0 / BODY_CONTROL_HZ
BODY_INTERVAL = int(round(BODY_DT / DT))
NUM_STEPS = int(round(TOTAL_TIME / DT))

JOINT_KP = 200.0
JOINT_KD = 5.0

BODY_KP = np.array([0.6, 0.8, 0.8])
BODY_KI = np.array([1.0, 1.2, 1.2])

BODY_INTEGRAL_LIMIT = np.array([
    0.03,
    0.15,
    0.15
])

BODY_CORRECTION_LIMIT = np.array([
    0.05,
    np.deg2rad(15.0),
    np.deg2rad(15.0)
])

CROUCH_HEIGHT = 0.18
STAND_HEIGHT = 0.27

IK_DAMPING = 0.015
IK_TOLERANCE = 0.0001
IK_MAX_ITERATIONS = 50
IK_MAX_STEP = 0.15

CONTACT_THRESHOLD = 1.0

FALL_HEIGHT = 0.10
FALL_ANGLE = np.deg2rad(45.0)

GRAVITY = 9.81

SAVE_PNG = True
SAVE_PDF = True

LEGS = ["FL", "FR", "RL", "RR"]

JOINT_NAMES = [
    f"{leg}_{joint}_joint"
    for leg in LEGS
    for joint in ["hip", "thigh", "calf"]
]

PHASE_NAMES = [
    "Initial_Crouch",
    "Stand_Up_1",
    "Stand_1",
    "Crouch_Down",
    "Crouch_Hold",
    "Stand_Up_2",
    "Final_Stand"
]

GROUP_COLORS = {"E0":"#64748b", "E1":"#2563eb", "E2":"#0891b2",
                "E3":"#ea580c", "E4":"#16a34a"}
Q_CUTOFF = 40.0  # Hz
DQ_CUTOFF = 40.0  # Hz
RATE_LIMIT = 300.0  # Nm/s per joint; simulation experiment only
Q_NOISE = 0.002  # rad
DQ_NOISE = 0.02  # rad/s

@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    description: str
    filter_q: bool
    filter_dq: bool
    limit_rate: bool
    interpolation: bool = True
    velocity_target: bool = True

EXPERIMENTS = [
    ExperimentConfig("E0", "Original C", False, False, False),
    ExperimentConfig("E1", "Position LPF", True, False, False),
    ExperimentConfig("E2", "Position + velocity LPF", True, True, False),
    ExperimentConfig("E3", "Torque rate limiter", False, False, True),
    ExperimentConfig("E4", "LPF + rate limiter", True, True, True),
]

def lpf_alpha(cutoff_hz, dt=DT):
    if not 0 < cutoff_hz < 0.5/dt:
        raise ValueError("Cutoff must lie between 0 and Nyquist frequency")
    return -np.expm1(-2*np.pi*cutoff_hz*dt)

def lpf_step(measured, previous, alpha):
    # Initialize with the first observed sample, never ground truth.
    if previous is None:
        return measured.copy()
    return previous + alpha * (measured - previous)

def apply_rate_limit(target, previous, rate, dt=DT):
    return previous + np.clip(target - previous, -rate*dt, rate*dt)


# ============================================================
# 4. Utility functions
# ============================================================

def rms(x):

    x = np.asarray(x, dtype=float)

    if x.size == 0:
        return np.nan

    return float(np.sqrt(np.mean(x ** 2)))


def max_abs(x):

    x = np.asarray(x)

    if x.size == 0:
        return np.nan

    return float(np.max(np.abs(x)))


def write_csv(path, rows):

    if not rows:
        return

    temp = path.with_suffix(path.suffix + '.tmp')
    with open(
        temp,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(dict.fromkeys(k for row in rows for k in row))
        )

        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def save_figure(fig, directory, name):

    directory.mkdir(parents=True, exist_ok=True)

    fig.tight_layout()

    if SAVE_PNG:
        fig.savefig(
            directory / f"{name}.png",
            dpi=180,
            bbox_inches="tight"
        )

    if SAVE_PDF:
        fig.savefig(
            directory / f"{name}.pdf",
            bbox_inches="tight"
        )

    plt.close(fig)


def object_id(model, object_type, name):

    idx = mujoco.mj_name2id(
        model,
        object_type,
        name
    )

    if idx < 0:
        raise RuntimeError(
            f"MuJoCo object not found: {name}"
        )

    return idx


def quat_to_euler(quat):

    w, x, y, z = quat

    roll = np.arctan2(
        2.0 * (w * x + y * z),
        1.0 - 2.0 * (x * x + y * y)
    )

    sin_pitch = 2.0 * (w * y - z * x)

    pitch = np.arcsin(
        np.clip(sin_pitch, -1.0, 1.0)
    )

    yaw = np.arctan2(
        2.0 * (w * z + x * y),
        1.0 - 2.0 * (y * y + z * z)
    )

    return np.array([roll, pitch, yaw])


def euler_to_quat(roll, pitch, yaw):

    cr = np.cos(roll / 2.0)
    sr = np.sin(roll / 2.0)

    cp = np.cos(pitch / 2.0)
    sp = np.sin(pitch / 2.0)

    cy = np.cos(yaw / 2.0)
    sy = np.sin(yaw / 2.0)

    quat = np.array([
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy
    ])

    return quat / np.linalg.norm(quat)


# ============================================================
# 5. Quintic trajectory
# ============================================================

def quintic(t, duration, start, end):

    s = np.clip(t / duration, 0.0, 1.0)

    position = (
        10.0 * s ** 3
        - 15.0 * s ** 4
        + 6.0 * s ** 5
    )

    velocity = (
        30.0 * s ** 2
        - 60.0 * s ** 3
        + 30.0 * s ** 4
    ) / duration

    acceleration = (
        60.0 * s
        - 180.0 * s ** 2
        + 120.0 * s ** 3
    ) / duration ** 2

    delta = end - start

    return (
        start + delta * position,
        delta * velocity,
        delta * acceleration
    )


# ============================================================
# 6. FSM trajectory
# ============================================================

def get_reference(step):

    # Integer step boundaries avoid floating-point
    # state transition errors.

    if step < 3000:

        return 0, CROUCH_HEIGHT, 0.0, 0.0

    elif step < 7000:

        h, dh, ddh = quintic(
            (step - 3000) * DT,
            4.0,
            CROUCH_HEIGHT,
            STAND_HEIGHT
        )

        return 1, h, dh, ddh

    elif step < 12000:

        return 2, STAND_HEIGHT, 0.0, 0.0

    elif step < 16000:

        h, dh, ddh = quintic(
            (step - 12000) * DT,
            4.0,
            STAND_HEIGHT,
            CROUCH_HEIGHT
        )

        return 3, h, dh, ddh

    elif step < 19000:

        return 4, CROUCH_HEIGHT, 0.0, 0.0

    elif step < 23000:

        h, dh, ddh = quintic(
            (step - 19000) * DT,
            4.0,
            CROUCH_HEIGHT,
            STAND_HEIGHT
        )

        return 5, h, dh, ddh

    else:

        return 6, STAND_HEIGHT, 0.0, 0.0


# ============================================================
# 7. Robot model and mapping
# ============================================================

class Go2Robot:

    def __init__(self):

        self.model = mujoco.MjModel.from_xml_path(
            str(MODEL_PATH)
        )

        self.model.opt.timestep = DT

        self.model.opt.gravity[:] = [
            0.0, 0.0, -GRAVITY
        ]

        self.data = mujoco.MjData(self.model)

        # Separate kinematic workspace for IK.
        self.ik_data = mujoco.MjData(self.model)

        self.joint_ids = np.array([
            object_id(
                self.model,
                mujoco.mjtObj.mjOBJ_JOINT,
                name
            )
            for name in JOINT_NAMES
        ])

        self.qpos_ids = self.model.jnt_qposadr[
            self.joint_ids
        ].copy()

        self.dof_ids = self.model.jnt_dofadr[
            self.joint_ids
        ].copy()

        self.actuator_ids = []

        for joint_id in self.joint_ids:

            matches = np.where(
                (
                    self.model.actuator_trntype
                    == mujoco.mjtTrn.mjTRN_JOINT
                )
                &
                (
                    self.model.actuator_trnid[:, 0]
                    == joint_id
                )
            )[0]

            if len(matches) != 1:
                raise RuntimeError(
                    "Expected one actuator per joint."
                )

            self.actuator_ids.append(matches[0])

        self.actuator_ids = np.asarray(
            self.actuator_ids,
            dtype=int
        )

        # Validate direct torque motor assumptions.
        for actuator_id in self.actuator_ids:

            if not np.isclose(
                self.model.actuator_gear[actuator_id, 0],
                1.0
            ):
                raise RuntimeError(
                    "Non-unit actuator gear detected."
                )

            if not np.isclose(
                self.model.actuator_gainprm[
                    actuator_id, 0
                ],
                1.0
            ):
                raise RuntimeError(
                    "Non-unit actuator gain detected."
                )

            if (
                self.model.actuator_biastype[actuator_id]
                != mujoco.mjtBias.mjBIAS_NONE
            ):
                raise RuntimeError(
                    "Actuator bias detected."
                )

            if (
                self.model.actuator_dyntype[actuator_id]
                != mujoco.mjtDyn.mjDYN_NONE
            ):
                raise RuntimeError(
                    "Actuator dynamics detected."
                )

        free_joints = np.where(
            self.model.jnt_type
            == mujoco.mjtJoint.mjJNT_FREE
        )[0]

        if len(free_joints) != 1:
            raise RuntimeError(
                "Expected exactly one free joint."
            )

        self.free_joint_id = int(free_joints[0])

        self.base_qpos_id = int(
            self.model.jnt_qposadr[
                self.free_joint_id
            ]
        )

        self.base_body_id = int(
            self.model.jnt_bodyid[
                self.free_joint_id
            ]
        )

        self.foot_geom_ids = np.array([
            object_id(
                self.model,
                mujoco.mjtObj.mjOBJ_GEOM,
                leg
            )
            for leg in LEGS
        ])

        self.foot_body_ids = self.model.geom_bodyid[
            self.foot_geom_ids
        ].copy()

        self.floor_id = object_id(
            self.model,
            mujoco.mjtObj.mjOBJ_GEOM,
            "floor"
        )

        self.foot_lookup = {
            int(geom_id): i
            for i, geom_id in enumerate(
                self.foot_geom_ids
            )
        }

        self.mass = float(
            self.model.body_subtreemass[
                self.base_body_id
            ]
        )

        self.weight = self.mass * GRAVITY

        self.q_lower = np.full(12, -np.inf)
        self.q_upper = np.full(12, np.inf)

        self.torque_lower = np.full(12, -np.inf)
        self.torque_upper = np.full(12, np.inf)

        for i, joint_id in enumerate(self.joint_ids):

            if self.model.jnt_limited[joint_id]:

                self.q_lower[i] = (
                    self.model.jnt_range[joint_id, 0]
                )

                self.q_upper[i] = (
                    self.model.jnt_range[joint_id, 1]
                )

        for i, actuator_id in enumerate(
            self.actuator_ids
        ):

            if self.model.actuator_ctrllimited[
                actuator_id
            ]:

                self.torque_lower[i] = (
                    self.model.actuator_ctrlrange[
                        actuator_id, 0
                    ]
                )

                self.torque_upper[i] = (
                    self.model.actuator_ctrlrange[
                        actuator_id, 1
                    ]
                )

            if self.model.actuator_forcelimited[
                actuator_id
            ]:

                self.torque_lower[i] = max(
                    self.torque_lower[i],
                    self.model.actuator_forcerange[
                        actuator_id, 0
                    ]
                )

                self.torque_upper[i] = min(
                    self.torque_upper[i],
                    self.model.actuator_forcerange[
                        actuator_id, 1
                    ]
                )

        self.initialize_home()

        self.home_qpos = self.data.qpos.copy()

        self.home_joint_positions = (
            self.data.qpos[self.qpos_ids].copy()
        )

        self.foot_anchors = (
            self.data.geom_xpos[
                self.foot_geom_ids
            ].copy()
        )

        self.home_xy = self.get_base_position()[:2]

        self.home_yaw = self.get_body_angles()[2]

        self.nominal_q_reference = None

    def initialize_home(self):

        key_id = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_KEY,
            "home"
        )

        if key_id >= 0:

            mujoco.mj_resetDataKeyframe(
                self.model,
                self.data,
                key_id
            )

        else:

            mujoco.mj_resetData(
                self.model,
                self.data
            )

            b = self.base_qpos_id

            self.data.qpos[b:b + 3] = [
                0.0, 0.0, STAND_HEIGHT
            ]

            self.data.qpos[b + 3:b + 7] = [
                1.0, 0.0, 0.0, 0.0
            ]

            self.data.qpos[self.qpos_ids] = np.tile(
                [0.0, 0.9, -1.8],
                4
            )

        self.data.qvel[:] = 0.0
        self.data.ctrl[:] = 0.0

        self.data.qfrc_applied[:] = 0.0
        self.data.xfrc_applied[:] = 0.0

        mujoco.mj_forward(
            self.model,
            self.data
        )

    def get_base_position(self):

        b = self.base_qpos_id

        return self.data.qpos[b:b + 3].copy()

    def get_body_angles(self):

        b = self.base_qpos_id

        return quat_to_euler(
            self.data.qpos[b + 3:b + 7]
        )

    def get_joint_positions(self):

        return self.data.qpos[
            self.qpos_ids
        ].copy()

    def get_joint_velocities(self):

        return self.data.qvel[
            self.dof_ids
        ].copy()

    def get_foot_positions(self):

        return self.data.geom_xpos[
            self.foot_geom_ids
        ].copy()

    def solve_ik(
        self,
        height,
        roll,
        pitch,
        q_initial,
        xy=None,
        feet_target=None
    ):

        d = self.ik_data
        m = self.model
        b = self.base_qpos_id

        d.qpos[:] = self.home_qpos
        d.qvel[:] = 0.0

        xy = self.home_xy if xy is None else xy
        feet_target = self.foot_anchors if feet_target is None else feet_target
        d.qpos[b:b + 3] = [xy[0], xy[1], height]

        d.qpos[b + 3:b + 7] = euler_to_quat(
            roll,
            pitch,
            self.home_yaw
        )

        q = np.clip(
            q_initial.copy(),
            self.q_lower,
            self.q_upper
        )

        jacp = np.zeros((3, m.nv))
        jacr = np.zeros((3, m.nv))

        residual = np.inf

        for iteration in range(
            IK_MAX_ITERATIONS + 1
        ):

            d.qpos[self.qpos_ids] = q

            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)

            feet = d.geom_xpos[
                self.foot_geom_ids
            ].copy()

            error = feet_target - feet

            residual = float(
                np.max(
                    np.linalg.norm(
                        error,
                        axis=1
                    )
                )
            )

            if residual <= IK_TOLERANCE:

                return (
                    q.copy(),
                    True,
                    residual,
                    iteration
                )

            if iteration == IK_MAX_ITERATIONS:
                break

            jacobian = np.zeros((12, 12))

            for leg_id in range(4):

                jacp[:] = 0.0
                jacr[:] = 0.0

                mujoco.mj_jac(
                    m,
                    d,
                    jacp,
                    jacr,
                    feet[leg_id],
                    int(
                        self.foot_body_ids[leg_id]
                    )
                )

                jacobian[
                    leg_id * 3:leg_id * 3 + 3,
                    :
                ] = jacp[:, self.dof_ids]

            error_vector = error.reshape(12)

            matrix = (
                jacobian @ jacobian.T
                + IK_DAMPING ** 2 * np.eye(12)
            )

            delta_q = (
                jacobian.T
                @ np.linalg.solve(
                    matrix,
                    error_vector
                )
            )

            delta_q = np.clip(
                delta_q,
                -IK_MAX_STEP,
                IK_MAX_STEP
            )

            q = np.clip(
                q + delta_q,
                self.q_lower,
                self.q_upper
            )

        return (
            q.copy(),
            False,
            residual,
            IK_MAX_ITERATIONS
        )

    def initialize_crouch(self):

        q_crouch, success, error, iterations = (
            self.solve_ik(
                CROUCH_HEIGHT,
                0.0,
                0.0,
                self.home_joint_positions
            )
        )

        if not success:

            raise RuntimeError(
                f"Initial crouch IK failed: "
                f"{error * 1000:.4f} mm"
            )

        mujoco.mj_resetData(
            self.model,
            self.data
        )

        self.data.qpos[:] = self.home_qpos

        b = self.base_qpos_id

        self.data.qpos[b + 2] = CROUCH_HEIGHT

        self.data.qpos[self.qpos_ids] = q_crouch

        self.data.qvel[:] = 0.0
        self.data.ctrl[:] = 0.0

        self.data.qfrc_applied[:] = 0.0
        self.data.xfrc_applied[:] = 0.0

        mujoco.mj_forward(
            self.model,
            self.data
        )

        return q_crouch, error, iterations

    def get_contact_forces(self):

        forces = np.zeros((4, 3))

        wrench = np.zeros(6)

        for contact_id in range(self.data.ncon):

            contact = self.data.contact[
                contact_id
            ]

            if contact.efc_address < 0:
                continue

            geom1 = int(contact.geom1)
            geom2 = int(contact.geom2)

            if (
                geom1 == self.floor_id
                and geom2 in self.foot_lookup
            ):

                leg_id = self.foot_lookup[geom2]
                sign = 1.0

            elif (
                geom2 == self.floor_id
                and geom1 in self.foot_lookup
            ):

                leg_id = self.foot_lookup[geom1]
                sign = -1.0

            else:
                continue

            wrench[:] = 0.0

            mujoco.mj_contactForce(
                self.model,
                self.data,
                contact_id,
                wrench
            )

            frame = np.asarray(
                contact.frame
            ).reshape(3, 3)

            force_world = (
                sign * frame.T @ wrench[:3]
            )

            forces[leg_id] += force_world

        return forces



# V6.4.1: quasi-static single-step experiment.
# All foot targets are world-frame foot geom centers, not ground contact points.
def smooth(u):
    u = np.clip(u, 0., 1.)
    return u**3 * (10 - 15*u + 6*u*u)


def margin(point, triangle):
    """Signed minimum distance to triangle edges (positive inside)."""
    c = triangle.mean(axis=0)
    a = triangle[np.argsort(np.arctan2(triangle[:,1]-c[1], triangle[:,0]-c[0]))]
    e = np.roll(a, -1, axis=0)-a
    v = point-a
    return float(np.min((e[:,0]*v[:,1]-e[:,1]*v[:,0])/np.linalg.norm(e,axis=1)))


def polygon_margin(point, points):
    # Monotonic-chain convex hull; undefined for fewer than 3 support points.
    pts=sorted(set(map(tuple,points)))
    if len(pts)<3: return float('nan')
    def cross(a,b,c):
        return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
    lo=[]; hi=[]
    for p in pts:
        while len(lo)>=2 and cross(lo[-2],lo[-1],p)<=0: lo.pop()
        lo.append(p)
    for p in reversed(pts):
        while len(hi)>=2 and cross(hi[-2],hi[-1],p)<=0: hi.pop()
        hi.append(p)
    hull=np.array(lo[:-1]+hi[:-1])
    return margin(point,hull) if len(hull)>=3 else float('nan')


def nearest_safe_com(point, triangle, clearance):
    """Exact 2D projection onto the inward-offset triangle."""
    center = triangle.mean(axis=0)
    a = triangle[np.argsort(np.arctan2(triangle[:,1]-center[1], triangle[:,0]-center[0]))]
    e = np.roll(a,-1,axis=0)-a
    n = np.column_stack((-e[:,1],e[:,0])) / np.linalg.norm(e,axis=1)[:,None]
    b = np.sum(n*a,axis=1)+clearance
    candidates = [point] + [point+(b[i]-n[i]@point)*n[i] for i in range(3)]
    for i in range(3):
        for j in range(i+1,3):
            mat=n[[i,j]]
            if abs(np.linalg.det(mat))>1e-10:
                candidates.append(np.linalg.solve(mat,b[[i,j]]))
    valid=[x for x in candidates if np.all(n@x>=b-1e-9)]
    if not valid:
        raise ValueError('Requested CoM clearance is infeasible')
    return min(valid,key=lambda x: np.linalg.norm(x-point)).copy()


GROUPS = {'A':(False,3.,2.), 'B':(True,3.,2.),
          'C':(False,1.5,1.2), 'D':(True,1.5,1.2)}


def main():
    import argparse
    from datetime import datetime
    parser=argparse.ArgumentParser(description='V6.4.2.1 Walk optimization')
    parser.add_argument('--model',type=Path,default=MODEL_PATH)
    parser.add_argument('--cycles',type=int,default=3)
    parser.add_argument('--length',type=float,default=.03)
    parser.add_argument('--height',type=float,default=.04)
    parser.add_argument('--gain',type=float,default=1000.)
    parser.add_argument('--group',choices=['A','B','C','D','all'],default='all')
    parser.add_argument('--clearance',type=float,default=.035)
    parser.add_argument('--headless',action='store_true')
    parser.add_argument('--speed',type=float,default=1.)
    args=parser.parse_args()
    if not (args.cycles>=1 and 0<args.length<=.05 and .01<=args.height<=.06 and 0<=args.gain<=1000 and 0<args.speed<float('inf') and .008<=args.clearance<=.05):
        parser.error('Invalid experiment parameters')
    root=OUTPUT_DIR / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    root.mkdir(parents=True)
    summaries=[]
    for group in (GROUPS if args.group=='all' else [args.group]):
        print(f'\n===== Group {group} =====',flush=True)
        summaries.append(run(args,group,root/group))
        write_csv(root/'comparison.csv',summaries)
    print('All results:',root,flush=True)


def run(args,group,out):
    global MODEL_PATH
    optimize,shift_time,swing_time=args.optimize,args.shift,args.swing
    detailed=args.detailed
    if detailed: out.mkdir(parents=True,exist_ok=True)
    MODEL_PATH=args.model
    if mujoco is None: raise RuntimeError("Install mujoco first")
    robot=Go2Robot(); m,d=robot.model,robot.data
    q0,_,_=robot.initialize_crouch()
    anchors=robot.foot_anchors.copy(); xy0=robot.home_xy.copy()
    forward=np.array([np.cos(robot.home_yaw),np.sin(robot.home_yaw)])
    order=[0,3,1,2]; index=0; phase='initialize'; entered=0.
    xy=xy0.copy(); xy_start=xy.copy(); xy_goal=xy.copy()
    target=anchors.copy(); start=landing=None
    q_prev=q0.copy(); q_start=q0.copy(); q_end=q0.copy()
    qf=vf=None; aq=lpf_alpha(40); av=lpf_alpha(40)
    prev_tau=np.zeros(12); integral=np.zeros(5)
    jacp=np.zeros((3,m.nv)); jacr=np.zeros_like(jacp)
    rows=[]; steps=[]; reason=''; failures=0; consecutive=0
    air=0.; lift=0.; errors=[]; min_margin=np.inf; lost=0.; verified=0.
    initial_base=None; final_base=None; walk_start=None; walk_end=None
    pre_grf=0.; impact=0.; rate_sq=0.; rate_n=0; rate_sat=0; peak_rate=0.
    lat_min=np.inf; lat_max=-np.inf; counts=np.zeros(5,dtype=int)
    lateral=np.array([-forward[1],forward[0]])
    def enter(name,t):
        nonlocal phase,entered,verified
        phase=name; entered=t; verified=0.
        if detailed: print(f'{t:7.3f}s {name} step={index+1}')
    def prepare(t,base,com,feet):
        nonlocal xy_start,xy_goal,air,lift,errors,min_margin,lost
        leg=order[index%4]; support=np.arange(4)!=leg
        xy_start=xy.copy()
        # Aim CoM at the centroid of the next support triangle.
        triangle=feet[support,:2]
        goal=nearest_safe_com(com,triangle,args.clearance) if optimize else triangle.mean(axis=0)
        xy_goal=base[:2]+goal-com
        air=lift=lost=0.; errors=[]; min_margin=np.inf
        enter('shift',t)
    max_steps=int((12+args.cycles*4*10+8)/DT)
    import time
    from contextlib import nullcontext
    if args.headless:
        context = nullcontext(None)
    else:
        from mujoco import viewer
        context = viewer.launch_passive(m, d)
    with context as vis:
        if vis is not None:
            with vis.lock():
                vis.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
                vis.cam.trackbodyid = robot.base_body_id
                vis.cam.distance = 1.6
                vis.cam.azimuth = 135
                vis.cam.elevation = -20
            vis.sync()
        wall_start = time.perf_counter()
        t=0.
        for k in range(max_steps):
            if vis is not None and not vis.is_running():
                reason="Viewer closed by user"; break
            if k%100==0 and time.time()>=args.deadline:
                reason="Time budget"; break
            t=k*DT; elapsed=t-entered
            base=robot.get_base_position(); angles=robot.get_body_angles()
            feet=robot.get_foot_positions(); com=d.subtree_com[robot.base_body_id,:2].copy()
            grf=robot.get_contact_forces(); contact=grf[:,2]>CONTACT_THRESHOLD
            leg=order[index%4]; support=np.arange(4)!=leg
            sm=margin(com,feet[support,:2]); dm=polygon_margin(com,feet[contact,:2]) if detailed else float("nan")
            h=CROUCH_HEIGHT+(STAND_HEIGHT-CROUCH_HEIGHT)*smooth((t-3)/4)
            target=anchors.copy()
            if not np.all(np.isfinite(d.qpos)) or base[2]<FALL_HEIGHT or np.max(np.abs(angles[:2]))>FALL_ANGLE:
                reason='Fall or invalid state'; break
            if phase=='initialize':
                if t>=9:
                    if not np.all(contact): reason='Initial contact failed'; break
                    initial_base=base.copy(); walk_start=t; anchors=feet.copy(); prepare(t,base,com,feet)
            elif phase=='shift':
                xy=xy_start+(xy_goal-xy_start)*smooth(elapsed/shift_time)
                if elapsed>=shift_time: enter('verify',t)
            elif phase=='verify':
                verified=verified+DT if np.all(contact) and sm>=.008 else 0.
                if verified>=.2:
                    pre_grf=float(grf[leg,2]); impact=0.
                    start=feet[leg].copy(); landing=start.copy(); landing[:2]+=args.length*forward
                    enter('swing',t)
                elif elapsed>2: reason='Pre-lift support gate failed'; break
            elif phase=='swing':
                u=np.clip(elapsed/swing_time,0,1)
                target[leg]=start+(landing-start)*smooth(u)
                target[leg,2]+=args.height*64*u**3*(1-u)**3
                air+=DT if not contact[leg] else 0.
                lift=max(lift,float(feet[leg,2]-start[2])); errors.append(np.linalg.norm(feet[leg]-target[leg])*1000)
                min_margin=min(min_margin,sm*1000)
                lost=lost+DT if not np.all(contact[support]) or sm<0 else 0.
                if lost>.05: reason='Swing support lost'; break
                if elapsed>=swing_time: enter('landing',t)
            elif phase=='landing':
                target[leg]=landing
                impact=max(impact,float(grf[leg,2]))
                verified=verified+DT if np.all(contact) else 0.
                if verified>=.25:
                    if air<.1 or lift<.01: reason='Insufficient actual lift'; break
                    displacement=float((feet[leg,:2]-start[:2])@forward)
                    if displacement<.5*args.length: reason='Insufficient forward foot displacement'; break
                    steps.append(dict(step=index+1,cycle=index//4+1,leg=LEGS[leg],airborne_s=air,lift_mm=lift*1000,rmse_mm=float(np.sqrt(np.mean(np.square(errors)))),min_margin_mm=min_margin,foot_forward_mm=displacement*1000,prelift_grf_N=pre_grf,landing_peak_N=impact))
                    anchors[leg]=feet[leg].copy(); target=anchors.copy(); index+=1
                    if index>=args.cycles*4:
                        walk_end=t; xy_start=xy.copy(); xy_goal=base[:2]+feet[:,:2].mean(axis=0)-com; enter('final',t)
                    else: prepare(t,base,com,feet)
                elif elapsed>2: reason='Landing timeout'; break
            elif phase=='final':
                xy=xy_start+(xy_goal-xy_start)*smooth(elapsed/3.)
                if elapsed>=5:
                    final_base=base.copy()
                    if not np.all(contact): reason='Final contact failed'
                    break
            if k%BODY_INTERVAL==0:
                err=np.r_[h-base[2],-angles[:2],xy-base[:2]]
                integral=np.clip(integral+err*BODY_DT,[-.03,-.15,-.15,-.025,-.025],[.03,.15,.15,.025,.025])
                corr=np.clip(np.r_[BODY_KP,.35,.35]*err+np.r_[BODY_KI,.5,.5]*integral,[-.05,-.20,-.20,-.025,-.025],[.05,.20,.20,.025,.025])
                q_new,ok,res,_=robot.solve_ik(np.clip(h+corr[0],.14,.34),corr[1],corr[2],q_prev,xy=xy+corr[3:],feet_target=target)
                if not ok: failures+=1; consecutive+=1; q_new=q_prev.copy()
                else: consecutive=0
                if consecutive>=20: reason='Repeated IK failure'; break
                q_start=q_prev.copy(); q_end=q_new.copy(); q_prev=q_new.copy()
            qd=q_start+(k%BODY_INTERVAL)/BODY_INTERVAL*(q_end-q_start); vd=(q_end-q_start)/BODY_DT
            qf=lpf_step(robot.get_joint_positions(),qf,aq); vf=lpf_step(robot.get_joint_velocities(),vf,av)
            raw=JOINT_KP*(qd-qf)+JOINT_KD*(vd-vf)
            if phase=='swing':
                u=np.clip((t-entered)/swing_time,0,1); blend=smooth(u/.15)*smooth((1-u)/.15)
                sl=slice(3*leg,3*leg+3)
                raw[sl]+=blend*d.qfrc_bias[robot.dof_ids[sl]]
                mujoco.mj_jac(m,d,jacp,jacr,feet[leg],int(robot.foot_body_ids[leg]))
                force=np.clip(args.gain*(target[leg]-feet[leg]),-15.,15.)
                raw[sl]+=blend*np.clip(jacp[:,robot.dof_ids[sl]].T@force,-3.,3.)
            tau=apply_rate_limit(np.clip(raw,robot.torque_lower,robot.torque_upper),prev_tau,300.)
            rate=float(np.max(np.abs(tau-prev_tau))/DT); prev_tau=tau.copy()
            d.ctrl[:]=0; d.ctrl[robot.actuator_ids]=tau
            peak_rate=max(peak_rate,rate)
            if phase in ("shift","verify","swing","landing"):
                lv=float(com@lateral); lat_min=min(lat_min,lv); lat_max=max(lat_max,lv)
                counts[int(contact.sum())]+=1; rate_sq+=rate**2; rate_n+=1; rate_sat+=rate>=299.999
            if detailed: rows.append(dict(time=t,phase=phase,step=index+1,base_x=base[0],base_y=base[1],height=base[2],height_ref=h,roll_deg=np.degrees(angles[0]),pitch_deg=np.degrees(angles[1]),com_x=com[0],com_y=com[1],dynamic_margin_mm=dm*1000,contacts=int(contact.sum()),peak_rate=rate,**{f'grf_{n}':grf[i,2] for i,n in enumerate(LEGS)},**{f'contact_{n}':int(contact[i]) for i,n in enumerate(LEGS)},**{f'z_{n}':feet[i,2] for i,n in enumerate(LEGS)},**{f'zref_{n}':target[i,2] for i,n in enumerate(LEGS)}))
            mujoco.mj_step(m,d); mujoco.mj_forward(m,d)
            if vis is not None and k%20==0:
                vis.sync()
                delay=wall_start+(k+1)*DT/args.speed-time.perf_counter()
                if delay>0: time.sleep(delay)
        else: reason='Experiment timeout'
        if vis is not None and vis.is_running():
            vis.sync()
            print("Simulation ended; saving automatically.",flush=True)
    final_base=robot.get_base_position() if final_base is None else final_base
    travel=float((final_base[:2]-initial_base[:2])@forward) if initial_base is not None else float('nan')
    success=not reason and index==args.cycles*4 and travel>0
    summary=dict(success=success,reason=reason,steps_completed=index,cycles_completed=index//4,requested_cycles=args.cycles,forward_mm=travel*1000,ik_failures=failures,peak_rate_Nm_s=peak_rate)
    duration=(walk_end if walk_end is not None else t)-walk_start if walk_start is not None else float('nan')
    walking=[r for r in rows if r['phase'] in ('shift','verify','swing','landing')]
    def avg(key): return float(np.mean([r[key] for r in steps])) if steps else float('nan')
    lateral=np.array([-forward[1],forward[0]])
    lat=[np.array([r['com_x'],r['com_y']])@lateral for r in walking]
    summary.update(group=group,shift_s=shift_time,swing_s=swing_time,walk_duration_s=duration,
        mean_step_s=duration/index if index and walk_end is not None else float('nan'),
        forward_speed_mm_s=travel*1000/(t-walk_start) if walk_start is not None and t>walk_start else float('nan'),
        com_lateral_pp_mm=float((lat_max-lat_min)*1000) if rate_n else float("nan"),
        mean_foot_rmse_mm=avg('rmse_mm'),mean_lift_mm=avg('lift_mm'),mean_foot_forward_mm=avg('foot_forward_mm'),
        min_swing_margin_mm=min((r['min_margin_mm'] for r in steps),default=float('nan')),
        four_contact_pct=100*counts[4]/rate_n if rate_n else float('nan'),
        three_contact_pct=100*counts[3]/rate_n if rate_n else float('nan'),
        rate_rms=float(np.sqrt(rate_sq/rate_n)) if rate_n else float('nan'),
        rate_sat_pct=100*rate_sat/rate_n if rate_n else float('nan'),
        mean_prelift_grf_N=avg('prelift_grf_N'),mean_landing_peak_N=avg('landing_peak_N'),
        unload_pct=100*(1-avg('prelift_grf_N')/(robot.weight/4)),
        min_lift_mm=min((r['lift_mm'] for r in steps),default=float('nan')))
    for legname in LEGS:
        for key in ('rmse_mm','lift_mm','foot_forward_mm','prelift_grf_N'):
            vals=[r[key] for r in steps if r['leg']==legname]
            summary[legname+'_'+key]=float(np.mean(vals)) if vals else float('nan')
    if not detailed: return summary
    for name,data in [('summary',[summary]),('steps',steps),('history',rows)]:
        print('Saving '+name+'.csv',flush=True)
        write_csv(out/(name+'.csv'),data)
    print(summary,flush=True)
    print('Generating figures...',flush=True)
    if rows:
        for name,keys,unit in [('01_Height',['height','height_ref'],'m'),('02_Foot_Z',[f'z_{n}' for n in LEGS],'m'),('03_Contact',[f'contact_{n}' for n in LEGS],'contact'),('04_Support_Margin',['dynamic_margin_mm'],'mm'),('05_GRF',[f'grf_{n}' for n in LEGS],'N'),('06_Body_Angles',['roll_deg','pitch_deg'],'deg'),('07_Torque_Rate',['peak_rate'],'Nm/s'),('08_Forward',['base_x','base_y'],'m')]:
            fig,ax=plt.subplots(figsize=(11,4));
            for key in keys: ax.plot([r['time'] for r in rows],[r[key] for r in rows],label=key)
            ax.set(xlabel='Time (s)',ylabel=unit); ax.legend(loc="upper right"); ax.grid(alpha=.2); save_figure(fig,out,name)
        fig,ax=plt.subplots(); ax.plot([r['com_x'] for r in rows],[r['com_y'] for r in rows]); ax.set(xlabel='World X (m)',ylabel='World Y (m)'); ax.set_aspect('equal'); save_figure(fig,out,'09_CoM_XY')
    print('Results:',out,flush=True)
    return summary



# ================= PyCharm settings =================
MAX_RUNTIME_HOURS = 10.0
AUTO_WORKERS = True
WORKERS = 8
WORKER_OPTIONS = (4, 6, 8)
RESUME = True
MODE = "search"  # search / viewer / baseline
SEED = 42
REFINE_TOP_K = 100
FINAL_TOP_K = 20
ROOT = CURRENT_DIR / "results_v6_4_2_2_grid"

import itertools, random, json, math, multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from types import SimpleNamespace

def candidates():
    vals=list(itertools.product([0,20,25,30,35,40,45,50,55], [.5,.75,1,1.25,1.5,2], [.6,.8,1,1.2,1.5], [40,45,50,55], [500,750,1000], [25,30,35,40]))
    random.Random(SEED).shuffle(vals)
    base=(0,1.5,1.2,40,1000,30)
    vals.remove(base); vals.insert(0,base)
    return vals

def job(task):
    cfg,cycles,deadline,detailed,viewer=task
    c,sh,sw,h,g,l=cfg
    args=SimpleNamespace(model=MODEL_PATH,optimize=c!=0,clearance=c/1000,shift=sh,swing=sw,height=h/1000,gain=g,length=l/1000,cycles=cycles,deadline=deadline,detailed=detailed,headless=not viewer,speed=1.)
    start=time.monotonic()
    try:
        result=run(args,'grid',ROOT/'details'/('c'+str(cycles)+'_'+'_'.join(map(str,cfg))))
    except Exception as e:
        result=dict(success=False,reason=type(e).__name__+': '+str(e),steps_completed=0)
    result.update(cfg=list(cfg),cycles=cycles,wall_s=time.monotonic()-start,clearance_mm=c,shift_s=sh,swing_s=sw,height_mm=h,gain=g,length_mm=l)
    return result

def score(r):
    if not r.get('success') or r.get('ik_failures',1)!=0: return -1e9
    m=r['min_swing_margin_mm']; lift=r['mean_lift_mm']; err=r['mean_foot_rmse_mm']; f=r['mean_foot_forward_mm']; lat=r['com_lateral_pp_mm']; speed=r['forward_speed_mm_s']
    if not all(math.isfinite(x) for x in (m,lift,err,f,lat,speed)): return -1e9
    # Hard minimum geometric margin, then weighted normalized performance.
    if m<20: return -1e8+m
    return (2*speed/1.65354 + lift/28.2294 + f/23.0944 + min(m/55.9734,1.2) - err/11.312 - lat/106.12 - .25*r['rate_sat_pct']/100)

def load(stage):
    p=ROOT/(stage+'.jsonl'); results={}
    if RESUME and p.exists():
        for line in p.read_text(encoding='utf8').splitlines():
            try:
                r=json.loads(line); results[tuple(r['cfg'])]=r
            except (ValueError,KeyError): pass
    return results

def save(stage,r):
    with (ROOT/(stage+'.jsonl')).open('a',encoding='utf8') as f:
        f.write(json.dumps(r,default=float)+'\n'); f.flush(); os.fsync(f.fileno())

def stage_run(stage,configs,cycles,workers,deadline):
    results=load(stage); pending=iter([c for c in configs if c not in results]); active={}; start=time.monotonic(); new=0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        def submit():
            if time.time()>=deadline: return
            c=next(pending,None)
            if c is not None: active[pool.submit(job,(c,cycles,deadline,False,False))]=c
        for _ in range(workers): submit()
        while active:
            done,_=wait(active,timeout=5,return_when=FIRST_COMPLETED)
            for f in done:
                c=active.pop(f); r=f.result()
                if r.get('reason')!='Time budget':
                    r['score']=score(r); save(stage,r); results[c]=r; new+=1
                submit()
            if done:
                elapsed=max(time.monotonic()-start,.001); rate=new/elapsed
                print(f'{stage}: {len(results)}/{len(configs)} | new={new} | {rate*3600:.0f}/h | remaining budget={max(0,deadline-time.time())/60:.1f} min',flush=True)
    ranked=sorted(results.values(),key=score,reverse=True)
    write_csv(ROOT/(stage+'.csv'),ranked)
    return ranked

def search_main():
    ROOT.mkdir(parents=True,exist_ok=True)
    if not MODEL_PATH.exists(): raise FileNotFoundError(MODEL_PATH)
    if not RESUME and any(ROOT.glob('*.jsonl')): raise RuntimeError('Use a new ROOT for a fresh run')
    base=(0,1.5,1.2,40,1000,30)
    if MODE=='baseline': print(job((base,3,time.time()+3600,True,False))); return
    if MODE=='viewer':
        best=json.loads((ROOT/'best.json').read_text(encoding='utf8'))
        print(job((tuple(best['cfg']),10,time.time()+3600,True,True))); return
    start=time.time(); end=start+MAX_RUNTIME_HOURS*3600; workers=WORKERS
    if AUTO_WORKERS:
        tests=[]
        for n in WORKER_OPTIONS:
            t0=time.monotonic(); limit=min(end,start+900)
            if time.time()>=limit: break
            with ProcessPoolExecutor(max_workers=n) as pool:
                rr=list(pool.map(job,[(base,1,limit,False,False)]*n))
            valid=sum(r.get('success',False) for r in rr); throughput=valid/max(time.monotonic()-t0,.001)
            tests.append((throughput,n)); print('Benchmark',n,throughput*3600,'successful runs/hour',flush=True)
        if tests and max(tests)[0]>0: workers=max(tests)[1]
    print('Workers:',workers,flush=True)
    coarse=stage_run('coarse',candidates(),1,workers,start+7*3600*MAX_RUNTIME_HOURS/10)
    eligible=[tuple(r['cfg']) for r in coarse if score(r)>-1e8][:REFINE_TOP_K]
    refined=stage_run('refine',eligible,3,workers,start+8.5*3600*MAX_RUNTIME_HOURS/10)
    eligible=[tuple(r['cfg']) for r in refined if score(r)>-1e8][:FINAL_TOP_K]
    final=stage_run('final',eligible,10,workers,start+9.5*3600*MAX_RUNTIME_HOURS/10)
    best=next((r for r in final if score(r)>-1e8),None)
    if best is None:
        print('No qualified 10-cycle result; inspect coarse/refine CSV.',flush=True); return
    (ROOT/'best.json').write_text(json.dumps(best,indent=2,default=float),encoding='utf8')
    if time.time()<end:
        print(job((tuple(best['cfg']),10,end,True,False)),flush=True)
    print('Results:',ROOT,flush=True)

if __name__=='__main__':
    mp.freeze_support()
    search_main()
