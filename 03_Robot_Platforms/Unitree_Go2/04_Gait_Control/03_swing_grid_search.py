
"""
V6.4.1.1 - Go2 Swing Optimization

Five cumulative experiments based on V6.4.1.
A: baseline; B: calibration; C: bias compensation; D: Cartesian feedback; E: reduced CoM shift.

Dependencies:
    mujoco
    numpy
    matplotlib
"""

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

OUTPUT_DIR = CURRENT_DIR / "results_v6_4_1_2_grid_search"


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

    with open(
        path,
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


def run_group(args, group, scale, gain, plots=False):
    global MODEL_PATH
    calibrate = True
    feedforward = True
    feedback = True
    optimize = False
    print("\n========== Group", group, "==========")
    # Model path is resolved by main.
    
    robot=Go2Robot(); m=robot.model; d=robot.data
    q0,_,_=robot.initialize_crouch()
    leg=LEGS.index(args.leg); support=np.arange(4)!=leg
    anchors=robot.foot_anchors.copy(); triangle=anchors[support,:2]
    mujoco.mj_forward(m,d)
    com0=d.subtree_com[robot.base_body_id,:2].copy()
    shift=triangle.mean(axis=0)-com0
    # Limit initial shift to 8 cm; no artificial forces or fixed base.
    shift*=min(1., .08/max(np.linalg.norm(shift),1e-9))
    xy0=robot.home_xy.copy(); xy_goal=xy0+shift
    shift *= scale
    xy_goal=xy0+shift
    bias=np.zeros(3)
    calibrated=False
    measured_start_z=None
    jacp=np.zeros((3,m.nv)); jacr=np.zeros_like(jacp)
    forward=np.array([np.cos(robot.home_yaw),np.sin(robot.home_yaw)])
    landing=anchors.copy(); landing[leg,:2]+=args.length*forward
    rng=np.random.default_rng(42); aq=lpf_alpha(40); av=lpf_alpha(40)
    qf=vf=None; prev_tau=np.zeros(12); q_prev=q0.copy(); q_start=q0.copy(); q_end=q0.copy(); integral=np.zeros(5)
    rows=[]; swing_start=None; touchdown=None; aborted=False; reason=''; failures=0; consecutive=0
    # 0-3 crouch, 3-7 stand, 7-9 settle, 9-12 shift, 12-14 verify,
    # 14-16 swing, 16-18 landing hold, 18-21 recenter, 21-24 stand.
    for k in range(24000):
        t=k*DT; base=robot.get_base_position(); angles=robot.get_body_angles(); com=d.subtree_com[robot.base_body_id,:2].copy()
        feet=robot.get_foot_positions(); grf=robot.get_contact_forces(); contact=grf[:,2]>CONTACT_THRESHOLD
        actual_margin=margin(com,feet[support,:2]); target=anchors.copy(); xy=xy0.copy()
        h=CROUCH_HEIGHT+(STAND_HEIGHT-CROUCH_HEIGHT)*smooth((t-3)/4)
        if t<3: phase='crouch'
        elif t<7: phase='stand_up'
        elif t<9: phase='settle'
        elif t<12: phase='shift'; xy=xy0+shift*smooth((t-9)/3)
        elif t<14: phase='verify'; xy=xy_goal.copy()
        elif t<16:
            phase='swing'; xy=xy_goal.copy()
            if swing_start is None:
                if actual_margin < .008 or not np.all(contact[support]):
                    reason='Pre-lift support gate failed'; aborted=True; break
                swing_start=t
            u=np.clip((t-14)/2,0,1); target[leg,:2]+=args.length*forward*smooth(u)
            target[leg,2]+=args.height*64*u**3*(1-u)**3
        elif t<18: phase='landing'; xy=xy_goal.copy(); target=landing.copy()
        else:
            phase='recenter' if t<21 else 'final_stand'; target=landing.copy()
            if touchdown is None:
                if not np.all(contact): reason='Landing contact gate failed'; aborted=True; break
                touchdown=t
            xy=xy_goal+(xy0-xy_goal)*smooth((t-18)/3)
        # Calibrate the swing start from measured foot position, without
        # moving the support anchors or changing the planned step length.
        if measured_start_z is None and phase=="swing": measured_start_z=float(feet[leg,2])
        if calibrate and not calibrated and t>=14:
            bias=feet[leg]-anchors[leg]
            calibrated=True
        if calibrate and calibrated:
            target[leg]+=bias
        dynamic_margin=polygon_margin(com,feet[contact,:2])
        if k%BODY_INTERVAL==0:
            err=np.r_[h-base[2],-angles[:2],xy-base[:2]]
            integral=np.clip(integral+err*BODY_DT,[-.03,-.15,-.15,-.025,-.025],[.03,.15,.15,.025,.025])
            corr=np.clip(np.r_[BODY_KP,.35,.35]*err+np.r_[BODY_KI,.5,.5]*integral,[-.05,-.20,-.20,-.025,-.025],[.05,.20,.20,.025,.025])
            q_new,ok,res,_=robot.solve_ik(np.clip(h+corr[0],.14,.34),corr[1],corr[2],q_prev,xy=xy+corr[3:],feet_target=target)
            if not ok: failures+=1; consecutive+=1; q_new=q_prev.copy()
            else: consecutive=0
            if consecutive>=20: reason='Repeated IK failure'; aborted=True; break
            q_start=q_prev.copy(); q_end=q_new.copy(); q_prev=q_new.copy()
        qd=q_start+(k%BODY_INTERVAL)/BODY_INTERVAL*(q_end-q_start); vd=(q_end-q_start)/BODY_DT
        q=robot.get_joint_positions(); v=robot.get_joint_velocities()
        if args.noise: q=q+rng.normal(0,.002,12); v=v+rng.normal(0,.02,12)
        qf=lpf_step(q,qf,aq); vf=lpf_step(v,vf,av)
        raw=JOINT_KP*(qd-qf)+JOINT_KD*(vd-vf)
        if phase=='swing' and feedforward:
            # Bias force (gravity + velocity-dependent terms), not full inverse dynamics.
            sl=slice(3*leg,3*leg+3)
            u=np.clip((t-14)/2,0,1)
            blend=smooth(u/.15)*smooth((1-u)/.15)
            raw[sl]+=blend*d.qfrc_bias[robot.dof_ids[sl]]
            if feedback:
                mujoco.mj_jac(m,d,jacp,jacr,feet[leg],int(robot.foot_body_ids[leg]))
                J=jacp[:,robot.dof_ids[sl]]
                # Bounded Cartesian proportional feedback, in world coordinates.
                force=np.clip(gain*(target[leg]-feet[leg]),-15.,15.)
                raw[sl]+=blend*np.clip(J.T@force,-3.,3.)
        tau=apply_rate_limit(np.clip(raw,robot.torque_lower,robot.torque_upper),prev_tau,300.)
        rate=np.max(np.abs(tau-prev_tau))/DT; prev_tau=tau.copy(); d.ctrl[:]=0; d.ctrl[robot.actuator_ids]=tau
        rows.append(dict(time=t,phase=phase,height=base[2],height_ref=h,roll_deg=np.degrees(angles[0]),pitch_deg=np.degrees(angles[1]),com_x=com[0],com_y=com[1],margin_mm=actual_margin*1000,dynamic_margin_mm=dynamic_margin*1000,contacts=int(contact.sum()),support_contacts=int(contact[support].sum()),swing_contact=int(contact[leg]),foot_x=feet[leg,0],foot_y=feet[leg,1],foot_z=feet[leg,2],ref_x=target[leg,0],ref_y=target[leg,1],ref_z=target[leg,2],foot_error_mm=np.linalg.norm(feet[leg]-target[leg])*1000,peak_rate=rate,**{f'grf_{name}':grf[i,2] for i,name in enumerate(LEGS)},**{f'tau_{name}':tau[i] for i,name in enumerate(JOINT_NAMES)}))
        if args.verbose and k%1000==0: print(f'{t:5.1f}s {phase:12s} contacts={contact.sum()} margin={actual_margin*1000:6.1f}mm foot_z={feet[leg,2]:.3f}m')
        if base[2]<FALL_HEIGHT or np.max(np.abs(angles[:2]))>FALL_ANGLE or not np.all(np.isfinite(d.qpos)):
            reason='Fall or invalid state'; aborted=True; break
        mujoco.mj_step(m,d); mujoco.mj_forward(m,d)
    out=OUTPUT_DIR/group/f'{args.leg}_{"noise" if args.noise else "clean"}'; out.mkdir(parents=True,exist_ok=True)
    write_csv(out/'history.csv',rows)
    swing=[r for r in rows if r['phase']=='swing']; middle=[r for r in swing if 14.4<=r['time']<=15.6]
    lifted=bool(middle) and any(not r['swing_contact'] and r['foot_z']-anchors[leg,2]-bias[2]>.01 for r in middle)
    success=not aborted and lifted and touchdown is not None and all(r['support_contacts']==3 for r in middle)
    summary=dict(group=group,actual_lift_m=max((r["foot_z"]-measured_start_z for r in swing),default=float("nan")),airborne_duration_s=sum(not r["swing_contact"] for r in swing)*DT,shift_distance_mm=float(np.linalg.norm(shift)*1000),completed=not aborted,success=success,reason=reason,ik_failures=failures,lifted=lifted,landing_verified=touchdown is not None,shift_x_m=shift[0],shift_y_m=shift[1],swing_clearance_m=max((r['foot_z']-anchors[leg,2]-bias[2] for r in swing),default=float('nan')),swing_min_margin_mm=min((r['margin_mm'] for r in swing),default=float('nan')),swing_rmse_mm=np.sqrt(np.mean([r['foot_error_mm']**2 for r in swing])) if swing else float('nan'))
    pre=[r for r in rows if 13.5<=r['time']<14.0]
    summary.update(scale=scale, foot_kp=gain,
        prelift_grf_N=float(np.mean([r['grf_'+args.leg] for r in pre])) if pre else float('nan'),
        prelift_grf_peak_N=max((r['grf_'+args.leg] for r in pre),default=float('nan')),
        swing_support_min=min((r['support_contacts'] for r in swing),default=0),
        peak_rate_Nm_s=max((r['peak_rate'] for r in rows),default=float('nan')))
    summary['feasible']=bool(success and failures==0 and summary['swing_support_min']==3 and summary['swing_min_margin_mm']>=8 and summary['peak_rate_Nm_s']<=300.000001)
    summary['all_targets']=bool(summary['feasible'] and summary['swing_rmse_mm']<=5 and summary['actual_lift_m']>=.036 and summary['airborne_duration_s']>=1.4 and summary['shift_distance_mm']<=40)
    summary['score']=float(summary['swing_rmse_mm']/5 + max(0,.036-summary['actual_lift_m'])/.036 + max(0,1.4-summary['airborne_duration_s'])/1.4 + summary['shift_distance_mm']/40) if summary['feasible'] else float('inf')
    write_csv(out/'summary.csv',[summary]); print(summary)
    if rows and plots:
        t=np.array([r['time'] for r in rows])
        for name,keys,unit in [('01_Height',['height','height_ref'],'m'),('02_Foot_Z',['foot_z','ref_z'],'m'),('03_Contact',['contacts','support_contacts','swing_contact'],'count'),('04_Support_Margin',['margin_mm','dynamic_margin_mm'],'mm'),('05_GRF',[f'grf_{x}' for x in LEGS],'N'),('06_Body_Angles',['roll_deg','pitch_deg'],'deg'),('07_Torque_Rate',['peak_rate'],'Nm/s'),('08_Foot_Error',['foot_error_mm'],'mm')]:
            fig,ax=plt.subplots(figsize=(10,4))
            for key in keys: ax.plot(t,[r[key] for r in rows],label=key)
            ax.axvspan(14,16,alpha=.12); ax.set(xlabel='Time (s)',ylabel=unit); ax.legend(); ax.grid(alpha=.2); fig.tight_layout(); save_figure(fig,out,name); plt.close(fig)
        fig,ax=plt.subplots(figsize=(6,5)); ax.plot([r['com_x'] for r in rows],[r['com_y'] for r in rows],label='CoM'); poly=np.vstack([triangle,triangle[0]]); ax.plot(poly[:,0],poly[:,1],'o--',label='Initial support triangle'); ax.set_aspect('equal'); ax.legend(); ax.set(xlabel='World X (m)',ylabel='World Y (m)'); fig.tight_layout(); save_figure(fig,out,'09_CoM_XY'); plt.close(fig)
    print('Results:',out)
    return summary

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


def main():
    import argparse
    global MODEL_PATH
    parser=argparse.ArgumentParser()
    parser.add_argument('--model',type=Path)
    parser.add_argument('--leg',choices=LEGS,default='FL')
    parser.add_argument('--height',type=float,default=.04)
    parser.add_argument('--length',type=float,default=.03)
    parser.add_argument('--noise',action='store_true')
    parser.add_argument('--scales',nargs='+',type=float,default=[.32,.4,.5,.6,.7,.8,.9,1.])
    parser.add_argument('--gains',nargs='+',type=float,default=[200,400,600,800,1000])
    parser.add_argument('--verbose',action='store_true')
    args=parser.parse_args()
    if not all(0<x<=1 for x in args.scales) or not all(0<x<=2000 for x in args.gains): parser.error('Invalid scale or gain')
    if not (0<args.height<=.08 and 0<=args.length<=.08): parser.error('Invalid height or length')
    if args.model: MODEL_PATH=args.model.resolve()
    else: MODEL_PATH=next((p/'mujoco_menagerie/unitree_go2/scene.xml' for p in CURRENT_DIR.parents if (p/'mujoco_menagerie/unitree_go2/scene.xml').is_file()),MODEL_PATH)
    if not MODEL_PATH.is_file(): parser.error(f'Model not found: {MODEL_PATH}; use --model PATH')
    if mujoco is None: parser.error('Install mujoco first')
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    summaries=[]
    for scale in args.scales:
        for gain in args.gains:
            group=f'S{scale:g}_K{gain:g}'
            summaries.append(run_group(args,group,scale,gain))
            write_csv(OUTPUT_DIR/'comparison.csv',summaries)
    feasible=[r for r in summaries if r['feasible']]
    ranked=sorted(feasible,key=lambda r:(not r['all_targets'],r['score']))
    if ranked:
        write_csv(OUTPUT_DIR/'ranking.csv',ranked)
        best=ranked[0]
        write_csv(OUTPUT_DIR/'best_summary.csv',[best])
        run_group(args,'BEST_'+best['group'],best['scale'],best['foot_kp'],plots=True)
    else:
        print('No feasible configuration; inspect comparison.csv')
        for name in ['ranking.csv','best_summary.csv']:
            (OUTPUT_DIR/name).unlink(missing_ok=True)
    for key,unit in [('swing_rmse_mm','mm'),('actual_lift_m','m'),('swing_min_margin_mm','mm'),('prelift_grf_N','N'),('airborne_duration_s','s')]:
        fig,ax=plt.subplots(figsize=(8,5))
        for gain in args.gains:
            subset=sorted([r for r in summaries if r['foot_kp']==gain],key=lambda r:r['scale'])
            ax.plot([r['scale'] for r in subset],[r[key] for r in subset],'o-',label=f'Kp={gain:g}')
        ax.set(xlabel='CoM shift ratio',ylabel=unit,title=key); ax.legend(); ax.grid(alpha=.2)
        save_figure(fig,OUTPUT_DIR,'search_'+key)
    fig,ax=plt.subplots(figsize=(8,5))
    for r in summaries:
        ax.scatter(r['shift_distance_mm'],r['swing_rmse_mm'],c='tab:blue' if r['feasible'] else 'tab:red',marker='o' if r['feasible'] else 'x')
    ax.axvline(40,ls='--'); ax.axhline(5,ls='--'); ax.set(xlabel='Planned shift (mm)',ylabel='Swing RMSE (mm)'); ax.grid(alpha=.2)
    save_figure(fig,OUTPUT_DIR,'tradeoff')
    print('Search finished:',OUTPUT_DIR)

if __name__=='__main__': main()
