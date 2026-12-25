
"""
V6.3.9 - Go2 Anti-noise Control and Torque Rate Limiting

All groups retain the V6.3.8 C controller (interpolation + velocity target).
Compare causal measurement filtering and actuator command slew limiting.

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

OUTPUT_DIR = CURRENT_DIR / "results_v6_3_9_anti_noise"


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
        q_initial
    ):

        d = self.ik_data
        m = self.model
        b = self.base_qpos_id

        d.qpos[:] = self.home_qpos
        d.qvel[:] = 0.0

        d.qpos[b:b + 3] = [
            self.home_xy[0],
            self.home_xy[1],
            height
        ]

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

            error = self.foot_anchors - feet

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


# ============================================================
# 8. Common nominal reference trajectory
# ============================================================

def generate_nominal_reference(robot):

    """
    Generate a common open-loop IK trajectory.

    All four groups are evaluated against this same
    nominal velocity reference.

    It is not affected by the ablation switches or
    group-specific body PI feedback.
    """

    print("\nGenerating common reference trajectory...")

    q_previous, _, _ = robot.initialize_crouch()

    num_updates = NUM_STEPS // BODY_INTERVAL

    q_knots = np.zeros((num_updates + 1, 12))

    q_knots[0] = q_previous

    for k in range(1, num_updates + 1):

        step = k * BODY_INTERVAL

        _, height, _, _ = get_reference(step)

        q, success, error, _ = robot.solve_ik(
            height,
            0.0,
            0.0,
            q_previous
        )

        if not success:

            raise RuntimeError(
                f"Nominal IK failed at "
                f"t={step * DT:.3f}s, "
                f"error={error * 1000:.3f}mm"
            )

        q_knots[k] = q
        q_previous = q.copy()

    # Common velocity reference derived from
    # the nominal joint position trajectory.

    dq_knots = np.gradient(
        q_knots,
        BODY_DT,
        axis=0,
        edge_order=2
    )

    knot_time = (
        np.arange(num_updates + 1) * BODY_DT
    )

    sample_time = np.arange(NUM_STEPS) * DT

    q_nominal = np.zeros((NUM_STEPS, 12))
    dq_nominal = np.zeros((NUM_STEPS, 12))

    for j in range(12):

        q_nominal[:, j] = np.interp(
            sample_time,
            knot_time,
            q_knots[:, j]
        )

        dq_nominal[:, j] = np.interp(
            sample_time,
            knot_time,
            dq_knots[:, j]
        )

    print("Common reference generated.")

    return q_nominal, dq_nominal


# ============================================================
# 9. History allocation
# ============================================================

def create_history():

    return {
        "time": np.zeros(NUM_STEPS),
        "phase": np.zeros(NUM_STEPS, dtype=int),

        "height_ref": np.zeros(NUM_STEPS),
        "height": np.zeros(NUM_STEPS),

        "height_velocity_ref": np.zeros(NUM_STEPS),
        "height_acceleration_ref": np.zeros(NUM_STEPS),

        "body_position": np.zeros((NUM_STEPS, 3)),
        "body_angles": np.zeros((NUM_STEPS, 3)),

        "q": np.zeros((NUM_STEPS, 12)),
        "dq": np.zeros((NUM_STEPS, 12)),

        "q_desired": np.zeros((NUM_STEPS, 12)),
        "dq_desired": np.zeros((NUM_STEPS, 12)),

        "q_nominal": np.zeros((NUM_STEPS, 12)),
        "dq_nominal": np.zeros((NUM_STEPS, 12)),

        "q_ik": np.zeros((NUM_STEPS, 12)),

        "torque": np.zeros((NUM_STEPS, 12)),
        "torque_raw": np.zeros((NUM_STEPS, 12)),

        "torque_p": np.zeros((NUM_STEPS, 12)),
        "torque_d": np.zeros((NUM_STEPS, 12)),
        "velocity_feedforward": np.zeros(
            (NUM_STEPS, 12)
        ),

        "saturation": np.zeros(
            (NUM_STEPS, 12),
            dtype=bool
        ),

        "grf": np.zeros((NUM_STEPS, 4, 3)),
        "contact": np.zeros(
            (NUM_STEPS, 4),
            dtype=bool
        ),

        "foot_error": np.zeros((NUM_STEPS, 4)),
        "foot_xy_error": np.zeros((NUM_STEPS, 4)),

        "body_integral": np.zeros((NUM_STEPS, 3)),

        "ik_error": np.zeros(NUM_STEPS),
        "ik_iterations": np.zeros(NUM_STEPS),

        "ik_success": np.ones(
            NUM_STEPS,
            dtype=bool
        ),

        "ik_update": np.zeros(
            NUM_STEPS,
            dtype=bool
        )
    }


# ============================================================
# 10. Run one ablation experiment
# ============================================================

def run_experiment(
    config,
    q_nominal,
    dq_nominal,
    scenario="S0",
    seed=42
):

    print("\n" + "=" * 70)

    print(
        f"Experiment {config.name}: "
        f"{config.description}"
    )

    print("=" * 70)

    print(
        f"Interpolation: "
        f"{config.interpolation}"
    )

    print(
        f"Velocity target: "
        f"{config.velocity_target}"
    )

    # Every group receives a completely new model/data.
    robot = Go2Robot()

    model = robot.model
    data = robot.data

    rng = np.random.default_rng(seed)
    alpha_q = lpf_alpha(Q_CUTOFF)
    alpha_dq = lpf_alpha(DQ_CUTOFF)
    q_filtered = dq_filtered = None

    q_initial, initial_ik_error, initial_iterations = (
        robot.initialize_crouch()
    )

    print(
        f"Initial IK error: "
        f"{initial_ik_error * 1000:.6f} mm"
    )

    print(
        f"Initial IK iterations: "
        f"{initial_iterations}"
    )

    previous_torque = data.ctrl[robot.actuator_ids].copy()
    if np.any(previous_torque < robot.torque_lower) or np.any(previous_torque > robot.torque_upper):
        raise RuntimeError("Initial actuator commands outside torque limits.")
    history = create_history()
    for key in ("q_measured", "dq_measured", "q_feedback", "dq_feedback",
                "torque_clipped", "torque_rate_limited"):
        history[key] = np.zeros((NUM_STEPS, 12), dtype=bool if key == "torque_rate_limited" else float)

    body_integral = np.zeros(3)

    q_ik_previous = q_initial.copy()

    q_segment_start = q_initial.copy()
    q_segment_end = q_initial.copy()

    dq_segment = np.zeros(12)

    q_desired = q_initial.copy()
    dq_desired = np.zeros(12)

    ik_error = initial_ik_error
    ik_iterations = initial_iterations
    ik_success = True

    ik_update_count = 0
    ik_failure_count = 0

    fallen = False
    fault_reason = ""

    previous_phase = -1
    valid_steps = 0

    wall_start = time.perf_counter()

    for step in range(NUM_STEPS):

        t = step * DT

        phase, height_ref, dh_ref, ddh_ref = (
            get_reference(step)
        )

        if phase != previous_phase:

            print(
                f"FSM: {PHASE_NAMES[phase]} "
                f"at t={t:.3f}s"
            )

            previous_phase = phase

        base_position = robot.get_base_position()
        body_angles = robot.get_body_angles()

        q = robot.get_joint_positions()
        dq = robot.get_joint_velocities()

        body_update = (
            step % BODY_INTERVAL == 0
        )

        # ----------------------------------------------------
        # 10.1 Outer body PI controller, 100 Hz
        # ----------------------------------------------------

        if body_update:

            body_error = np.array([
                height_ref - base_position[2],
                -body_angles[0],
                -body_angles[1]
            ])

            body_integral += (
                body_error * BODY_DT
            )

            body_integral = np.clip(
                body_integral,
                -BODY_INTEGRAL_LIMIT,
                BODY_INTEGRAL_LIMIT
            )

            correction = (
                BODY_KP * body_error
                + BODY_KI * body_integral
            )

            correction = np.clip(
                correction,
                -BODY_CORRECTION_LIMIT,
                BODY_CORRECTION_LIMIT
            )

            virtual_height = np.clip(
                height_ref + correction[0],
                0.14,
                0.34
            )

            virtual_roll = correction[1]
            virtual_pitch = correction[2]

            q_new, ik_success, ik_error, ik_iterations = (
                robot.solve_ik(
                    virtual_height,
                    virtual_roll,
                    virtual_pitch,
                    q_ik_previous
                )
            )

            ik_update_count += 1

            if not ik_success:

                ik_failure_count += 1

                # Hold previous feasible target.
                q_new = q_ik_previous.copy()

            # IMPORTANT:
            # These variables update for ALL groups,
            # regardless of the interpolation switch.

            q_segment_start = (
                q_ik_previous.copy()
            )

            q_segment_end = q_new.copy()

            dq_segment = (
                q_segment_end - q_segment_start
            ) / BODY_DT

            q_ik_previous = q_new.copy()

        # ----------------------------------------------------
        # 10.2 Independent position interpolation module
        # ----------------------------------------------------

        if config.interpolation:

            local_step = step % BODY_INTERVAL

            alpha = local_step / BODY_INTERVAL

            q_desired = (
                q_segment_start
                + alpha
                * (
                    q_segment_end
                    - q_segment_start
                )
            )

        else:

            q_desired = q_segment_end.copy()

        # ----------------------------------------------------
        # 10.3 Independent velocity target module
        # ----------------------------------------------------

        # IMPORTANT:
        # Velocity target is NOT nested inside
        # the interpolation condition.

        if config.velocity_target:

            dq_desired = dq_segment.copy()

        else:

            dq_desired = np.zeros(12)

        # ----------------------------------------------------
        # 10.4 Joint PD controller, 1000 Hz
        # ----------------------------------------------------

        q_measured, dq_measured = q, dq
        if scenario == "S4":
            q_measured = q + rng.normal(0, Q_NOISE, 12)
            dq_measured = dq + rng.normal(0, DQ_NOISE, 12)
        q_filtered = lpf_step(q_measured, q_filtered, alpha_q) if config.filter_q else q_measured
        dq_filtered = lpf_step(dq_measured, dq_filtered, alpha_dq) if config.filter_dq else dq_measured
        position_error = q_desired - q_filtered
        velocity_error = dq_desired - dq_filtered

        torque_p = JOINT_KP * position_error

        torque_d = JOINT_KD * velocity_error

        velocity_feedforward = (
            JOINT_KD * dq_desired
        )

        torque_raw = torque_p + torque_d

        torque_clipped = np.clip(torque_raw, robot.torque_lower, robot.torque_upper)
        saturation = np.abs(torque_raw - torque_clipped) > 1e-10
        if config.limit_rate:
            torque = apply_rate_limit(torque_clipped, previous_torque, RATE_LIMIT)
        else:
            torque = torque_clipped.copy()
        rate_limited = np.abs(torque - torque_clipped) > 1e-10
        previous_torque = torque.copy()

        data.ctrl[:] = 0.0

        data.ctrl[
            robot.actuator_ids
        ] = torque

        # Synchronize kinematics, dynamics and contacts
        # with the current state and current control.

        data.xfrc_applied[:] = 0.0
        mujoco.mj_forward(model, data)

        # ----------------------------------------------------
        # 10.5 Contact information
        # ----------------------------------------------------

        grf = robot.get_contact_forces()

        contact = (
            grf[:, 2] > CONTACT_THRESHOLD
        )

        foot_positions = (
            robot.get_foot_positions()
        )

        foot_delta = (
            foot_positions
            - robot.foot_anchors
        )

        foot_error = np.linalg.norm(
            foot_delta,
            axis=1
        )

        foot_xy_error = np.linalg.norm(
            foot_delta[:, :2],
            axis=1
        )

        # ----------------------------------------------------
        # 10.6 Save synchronized history
        # ----------------------------------------------------

        history["time"][step] = t
        history["phase"][step] = phase

        history["height_ref"][step] = height_ref
        history["height"][step] = base_position[2]

        history["height_velocity_ref"][step] = dh_ref

        history[
            "height_acceleration_ref"
        ][step] = ddh_ref

        history[
            "body_position"
        ][step] = base_position

        history[
            "body_angles"
        ][step] = body_angles

        history["q"][step] = q
        history["dq"][step] = dq
        history["q_measured"][step] = q_measured
        history["dq_measured"][step] = dq_measured
        history["q_feedback"][step] = q_filtered
        history["dq_feedback"][step] = dq_filtered
        history["torque_clipped"][step] = torque_clipped
        history["torque_rate_limited"][step] = rate_limited

        history[
            "q_desired"
        ][step] = q_desired

        history[
            "dq_desired"
        ][step] = dq_desired

        history[
            "q_nominal"
        ][step] = q_nominal[step]

        history[
            "dq_nominal"
        ][step] = dq_nominal[step]

        history[
            "q_ik"
        ][step] = q_ik_previous

        history["torque"][step] = torque

        history[
            "torque_raw"
        ][step] = torque_raw

        history[
            "torque_p"
        ][step] = torque_p

        history[
            "torque_d"
        ][step] = torque_d

        history[
            "velocity_feedforward"
        ][step] = velocity_feedforward

        history[
            "saturation"
        ][step] = saturation

        history["grf"][step] = grf

        history["contact"][step] = contact

        history[
            "foot_error"
        ][step] = foot_error

        history[
            "foot_xy_error"
        ][step] = foot_xy_error

        history[
            "body_integral"
        ][step] = body_integral

        history[
            "ik_error"
        ][step] = ik_error

        history[
            "ik_iterations"
        ][step] = ik_iterations

        history[
            "ik_success"
        ][step] = ik_success

        history[
            "ik_update"
        ][step] = body_update

        valid_steps = step + 1

        # ----------------------------------------------------
        # 10.7 Runtime diagnostics
        # ----------------------------------------------------

        if step % 1000 == 0:

            print(
                f"t={t:5.1f}s | "
                f"H={base_position[2]:.4f}m | "
                f"Ref={height_ref:.4f}m | "
                f"Pitch={np.rad2deg(body_angles[1]):7.3f}deg | "
                f"Contacts={np.sum(contact)}/4 | "
                f"Max dq_d={max_abs(dq_desired):.4f}"
            )

        if not (
            np.all(np.isfinite(data.qpos))
            and np.all(np.isfinite(data.qvel))
            and np.all(np.isfinite(torque))
        ):

            fault_reason = "Non-finite state"

            break

        if (
            base_position[2] < FALL_HEIGHT
            or abs(body_angles[0]) > FALL_ANGLE
            or abs(body_angles[1]) > FALL_ANGLE
        ):

            fallen = True
            fault_reason = "Fall detected"

            break

        # ----------------------------------------------------
        # 10.8 Advance simulation
        # ----------------------------------------------------

        mujoco.mj_step(model, data)

    wall_time = (
        time.perf_counter() - wall_start
    )

    history = {
        key: value[:valid_steps].copy()
        for key, value in history.items()
    }

    # Final state after the last integration step.
    final_position = robot.get_base_position()
    final_angles = robot.get_body_angles()

    if (
        final_position[2] < FALL_HEIGHT
        or abs(final_angles[0]) > FALL_ANGLE
        or abs(final_angles[1]) > FALL_ANGLE
    ):

        fallen = True
        fault_reason = "Fall detected at final state"

    if not (
        np.all(np.isfinite(data.qpos))
        and np.all(np.isfinite(data.qvel))
    ):

        fault_reason = "Non-finite final state"

    completed = (
        valid_steps == NUM_STEPS
        and not fallen
        and fault_reason == ""
        and data.time >= TOTAL_TIME - 1e-8
    )

    metadata = {
        "Group": config.name,
        "Scenario": scenario,
        "Seed": seed,
        "Position_LPF": config.filter_q,
        "Velocity_LPF": config.filter_dq,
        "Rate_Limiter": config.limit_rate,
        "Q_Cutoff_Hz": Q_CUTOFF,
        "DQ_Cutoff_Hz": DQ_CUTOFF,
        "Rate_Limit_Nm_s": RATE_LIMIT,
        "Description": config.description,
        "Interpolation": config.interpolation,
        "Velocity_Target": config.velocity_target,
        "Completed": completed,
        "Fallen": fallen,
        "Fault_Reason": fault_reason,
        "Simulation_Time_s": float(data.time),
        "Wall_Time_s": wall_time,
        "IK_Update_Count": ik_update_count,
        "IK_Failure_Count": ik_failure_count,
        "Robot_Weight_N": robot.weight,
        "Final_Height_m": float(final_position[2]),
        "Final_Roll_deg": float(
            np.rad2deg(final_angles[0])
        ),
        "Final_Pitch_deg": float(
            np.rad2deg(final_angles[1])
        )
    }

    print(
        f"\nExperiment {config.name} finished."
    )

    print(f"Completed: {completed}")
    print(f"Fallen: {fallen}")
    print(f"Wall time: {wall_time:.3f}s")

    return history, metadata


# ============================================================
# 11. Performance metrics
# ============================================================

def calculate_metrics(
    history,
    mask,
    robot_weight
):

    height_error = (
        history["height"]
        - history["height_ref"]
    )

    q_error = (
        history["q"]
        - history["q_desired"]
    )

    dq_error = (
        history["dq"]
        - history["dq_desired"]
    )

    q_common_error = (
        history["q"]
        - history["q_nominal"]
    )

    dq_common_error = (
        history["dq"]
        - history["dq_nominal"]
    )

    torque = history["torque"]

    # Calculate torque rate on the complete timeline
    # before selecting a phase or time window.

    torque_rate = (
        np.diff(torque, axis=0) / DT
    )

    rate_mask = mask[1:] & mask[:-1]

    selected_rate = torque_rate[rate_mask]

    total_fz = np.sum(
        history["grf"][:, :, 2],
        axis=1
    )

    support_error = (
        total_fz - robot_weight
    )

    xy = history["body_position"][:, :2]

    drift = np.linalg.norm(
        xy - xy[0],
        axis=1
    )

    contacts = history["contact"]

    four_foot_contact = np.all(
        contacts,
        axis=1
    )

    update_mask = (
        mask & history["ik_update"]
    )

    selected_torque = torque[mask]

    # Position command increment at 1000 Hz.
    command_step = np.diff(
        history["q_desired"],
        axis=0
    )

    metrics = {

        "Height_RMSE_mm":
            rms(height_error[mask]) * 1000,

        "Max_Height_Error_mm":
            max_abs(height_error[mask]) * 1000,

        "Roll_RMSE_deg":
            rms(
                np.rad2deg(
                    history["body_angles"][mask, 0]
                )
            ),

        "Pitch_RMSE_deg":
            rms(
                np.rad2deg(
                    history["body_angles"][mask, 1]
                )
            ),

        "Joint_RMSE_rad":
            rms(q_error[mask]),

        "Joint_RMSE_deg":
            np.rad2deg(rms(q_error[mask])),

        "Joint_Velocity_RMSE_rad_s":
            rms(dq_error[mask]),

        # Fair common-reference metrics.
        "Common_Joint_RMSE_rad":
            rms(q_common_error[mask]),

        "Common_Velocity_RMSE_rad_s":
            rms(dq_common_error[mask]),

        "Torque_RMS_Nm":
            rms(selected_torque),

        "Peak_Torque_Nm":
            max_abs(selected_torque),

        "Torque_Rate_RMS_Nm_s":
            rms(selected_rate),

        "Peak_Torque_Rate_Nm_s":
            max_abs(selected_rate),

        "Torque_Rate_P99_Nm_s":
            float(
                np.percentile(
                    np.abs(selected_rate),
                    99
                )
            ) if selected_rate.size else np.nan,

        "Torque_Saturation_Rate_pct":
            float(
                np.mean(
                    history["saturation"][mask]
                ) * 100
            ),

        "Max_Drift_mm":
            max_abs(drift[mask]) * 1000,

        "Four_Foot_Contact_Rate_pct":
            float(
                np.mean(
                    four_foot_contact[mask]
                ) * 100
            ),

        "Mean_Total_Fz_N":
            float(np.mean(total_fz[mask])),

        "Support_Force_RMSE_N":
            rms(support_error[mask]),

        "Peak_Foot_Force_N":
            max_abs(
                history["grf"][mask, :, 2]
            ),

        "Mean_IK_Error_mm":
            float(
                np.mean(
                    history["ik_error"][update_mask]
                ) * 1000
            ) if np.any(update_mask) else np.nan,

        "Max_IK_Error_mm":
            max_abs(
                history["ik_error"][update_mask]
            ) * 1000,

        "Max_Desired_Velocity_rad_s":
            max_abs(
                history["dq_desired"][mask]
            ),

        "Desired_Velocity_RMS_rad_s":
            rms(
                history["dq_desired"][mask]
            ),

        "Velocity_Feedforward_RMS_Nm":
            rms(
                history[
                    "velocity_feedforward"
                ][mask]
            ),

        "Max_Velocity_Feedforward_Nm":
            max_abs(
                history[
                    "velocity_feedforward"
                ][mask]
            ),

        "Position_Command_Step_RMS_rad":
            rms(command_step[rate_mask]),

        "Max_Position_Command_Step_rad":
            max_abs(command_step[rate_mask]),

        "Max_Foot_Anchor_Error_mm":
            max_abs(
                history["foot_error"][mask]
            ) * 1000,

        "Max_Foot_XY_Error_mm":
            max_abs(
                history["foot_xy_error"][mask]
            ) * 1000
    }

    metrics.update({
        "Position_Measurement_RMSE_rad": rms((history["q_measured"] - history["q"])[mask]),
        "Position_Feedback_RMSE_rad": rms((history["q_feedback"] - history["q"])[mask]),
        "Velocity_Measurement_RMSE_rad_s": rms((history["dq_measured"] - history["dq"])[mask]),
        "Velocity_Feedback_RMSE_rad_s": rms((history["dq_feedback"] - history["dq"])[mask]),
        "Raw_Torque_Rate_RMS_Nm_s": rms(np.diff(history["torque_raw"], axis=0)[rate_mask] / DT),
        "Rate_Limiter_Active_pct": float(np.mean(history["torque_rate_limited"][mask])*100),
        "Rate_Limiter_Correction_RMS_Nm": rms((history["torque"] - history["torque_clipped"])[mask]),
    })
    return metrics


def summarize_experiment(
    history,
    metadata
):

    t = history["time"]

    all_mask = np.ones(
        len(t),
        dtype=bool
    )

    startup_mask = t < 1.0

    post_startup_mask = t >= 1.0

    motion_mask = np.isin(
        history["phase"],
        [1, 3, 5]
    )

    summary = metadata.copy()

    summary.update(
        calculate_metrics(
            history,
            all_mask,
            metadata["Robot_Weight_N"]
        )
    )

    summary["IK_Success_Rate_pct"] = (
        100.0
        * (
            metadata["IK_Update_Count"]
            - metadata["IK_Failure_Count"]
        )
        / max(metadata["IK_Update_Count"], 1)
    )

    summary["Final_Height_Error_mm"] = (
        abs(
            summary["Final_Height_m"]
            - STAND_HEIGHT
        ) * 1000
    )

    # Separate startup from subsequent behavior.
    for prefix, mask in [
        ("Startup", startup_mask),
        ("Post_Startup", post_startup_mask),
        ("Motion", motion_mask)
    ]:

        if not np.any(mask):
            continue

        metrics = calculate_metrics(
            history,
            mask,
            metadata["Robot_Weight_N"]
        )

        for key, value in metrics.items():

            summary[f"{prefix}_{key}"] = value

    phase_rows = []

    for phase_id, phase_name in enumerate(
        PHASE_NAMES
    ):

        mask = (
            history["phase"] == phase_id
        )

        if not np.any(mask):
            continue

        row = {
            "Group": metadata["Group"],
            "Phase": phase_name
        }

        row.update(
            calculate_metrics(
                history,
                mask,
                metadata["Robot_Weight_N"]
            )
        )

        phase_rows.append(row)

    return summary, phase_rows



# ============================================================
# 12. Comparative analysis and program entry
# ============================================================
def plot_results(histories, summaries, directory):
    # Full-resolution data used for all calculations.
    # Only display traces are downsampled, except for closeups.
    specs = [
        ("01_Height_Error", "Height error (mm)", lambda h: 1000*(h["height"]-h["height_ref"])),
        ("02_Body_Angles", "Max absolute roll/pitch (deg)", lambda h: np.max(np.abs(np.rad2deg(h["body_angles"][:,:2])), axis=1)),
        ("03_Torque_Rate", "Max joint command rate (Nm/s)", lambda h: np.max(np.abs(np.diff(h["torque"], axis=0, prepend=h["torque"][:1])/DT), axis=1)),
        ("04_Horizontal_Drift", "Horizontal drift (mm)", lambda h: 1000*np.linalg.norm(h["body_position"][:,:2]-h["body_position"][0,:2],axis=1)),
    ]
    for name, ylabel, transform in specs:
        fig, ax = plt.subplots(figsize=(11,4))
        for group,h in histories.items():
            if not len(h["time"]):
                continue
            y = transform(h)
            # Preserve brief rate peaks by using full rate data.
            stride = 1 if name == "03_Torque_Rate" else 10
            ax.plot(h["time"][::stride], y[::stride], color=GROUP_COLORS[group], label=group, lw=0.75)
        ax.set(xlabel="Time (s)", ylabel=ylabel, title=name[3:].replace("_"," "))
        ax.grid(alpha=.25); ax.legend(loc="upper right")
        save_figure(fig,directory,name)

    # Same joint and same time window for each controller.
    joint = JOINT_NAMES.index("FL_thigh_joint")
    fig, axes = plt.subplots(len(histories), 2, figsize=(12, 2.6*len(histories)), squeeze=False)
    for row,(group,h) in enumerate(histories.items()):
        t=h["time"]; m=(t>=8)&(t<8.2)
        ax=axes[row,0]; ax.plot(t[m],h["q_measured"][m,joint],color="#94a3b8",label="Measured",lw=.8)
        ax.plot(t[m],h["q"][m,joint],color="#111827",label="True",lw=1)
        ax.plot(t[m],h["q_feedback"][m,joint],color=GROUP_COLORS[group],label="Feedback",lw=1)
        ax.set(ylabel=f"{group} (rad)", xlabel="Time (s)"); ax.legend(loc="upper right",fontsize=7); ax.grid(alpha=.2)
        ax=axes[row,1]; ax.plot(t[m],h["torque_raw"][m,joint],color="#94a3b8",label="Raw PD",lw=.8)
        ax.plot(t[m],h["torque"][m,joint],color=GROUP_COLORS[group],label="Command",lw=1)
        ax.set(ylabel=f"{group} (Nm)", xlabel="Time (s)"); ax.legend(loc="upper right",fontsize=7); ax.grid(alpha=.2)
    axes[0,0].set_title("FL thigh position: stationary window")
    axes[0,1].set_title("FL thigh torque: stationary window")
    save_figure(fig,directory,"05_Filter_and_Torque_Closeup")

    keys=[("Height_RMSE_mm","Height RMSE (mm)"),("Post_Startup_Torque_Rate_RMS_Nm_s","Post-startup rate RMS (Nm/s)"),
          ("Peak_Torque_Rate_Nm_s","Peak torque rate (Nm/s)"),("Position_Feedback_RMSE_rad","Position feedback RMSE (rad)"),
          ("Velocity_Feedback_RMSE_rad_s","Velocity feedback RMSE (rad/s)"),("Rate_Limiter_Active_pct","Limiter active (%)")]
    fig,axes=plt.subplots(2,3,figsize=(13,7))
    groups=[r["Group"] for r in summaries]
    for ax,(key,label) in zip(axes.flat,keys):
        values=[r.get(key,np.nan) for r in summaries]
        ax.bar(groups,values,color=[GROUP_COLORS[g] for g in groups])
        ax.set_ylabel(label); ax.grid(axis="y",alpha=.2)
        for i,r in enumerate(summaries):
            if not r["Completed"]:
                ax.text(i,.95,"FAIL",transform=ax.get_xaxis_transform(),ha="center",color="red")
    save_figure(fig,directory,"06_Key_Metrics")

def self_test():
    alpha=lpf_alpha(40)
    assert 0<alpha<1
    z=np.zeros(12); x=np.ones(12)
    assert np.array_equal(lpf_step(x,None,alpha),x)
    assert np.allclose(lpf_step(x,z,alpha),alpha)
    rng=np.random.default_rng(42)
    noisy=rng.normal(0,1,(10000,12)); last=None; values=[]
    for sample in noisy:
        last=lpf_step(sample,last,alpha); values.append(last)
    assert rms(np.array(values)[100:]) < rms(noisy[100:])
    previous=z.copy()
    for target in [x*10,-x*10,x*10]:
        result=apply_rate_limit(target,previous,300)
        assert np.max(np.abs(result-previous))<=0.3+1e-12
        previous=result
    print("Self-test PASSED: LPF initialization, noise attenuation, and signed rate bounds.")

def main():
    import argparse, json
    from datetime import datetime
    global MODEL_PATH, OUTPUT_DIR, Q_CUTOFF, DQ_CUTOFF, RATE_LIMIT
    parser=argparse.ArgumentParser(description="V6.3.9 Go2 anti-noise study")
    parser.add_argument("--model",type=Path,default=MODEL_PATH)
    parser.add_argument("--scenarios",nargs="+",choices=["S0","S4"],default=["S0","S4"])
    parser.add_argument("--groups",nargs="+",choices=[c.name for c in EXPERIMENTS],default=[c.name for c in EXPERIMENTS])
    parser.add_argument("--seeds",nargs="+",type=int,default=[42])
    parser.add_argument("--q-cutoff",type=float,default=Q_CUTOFF)
    parser.add_argument("--dq-cutoff",type=float,default=DQ_CUTOFF)
    parser.add_argument("--rate-limit",type=float,default=RATE_LIMIT)
    parser.add_argument("--self-test",action="store_true")
    args=parser.parse_args()
    self_test()
    if args.self_test: return
    if mujoco is None: parser.error("Install mujoco in the robot_rl environment.")
    if not args.model.is_file(): parser.error(f"Model not found: {args.model}; use --model PATH")
    if min(args.seeds)<0 or not np.isfinite(args.rate_limit) or args.rate_limit<=0:
        parser.error("Seeds must be nonnegative and rate limit positive and finite.")
    try:
        lpf_alpha(args.q_cutoff); lpf_alpha(args.dq_cutoff)
    except ValueError as e: parser.error(str(e))
    MODEL_PATH=args.model.resolve()
    Q_CUTOFF=args.q_cutoff; DQ_CUTOFF=args.dq_cutoff; RATE_LIMIT=args.rate_limit
    OUTPUT_DIR=OUTPUT_DIR / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    OUTPUT_DIR.mkdir(parents=True)
    groups=[c for c in EXPERIMENTS if c.name in args.groups]
    (OUTPUT_DIR/"experiment_config.json").write_text(json.dumps({
        "model":str(MODEL_PATH),"mujoco":mujoco.__version__,"dt":DT,"duration_s":TOTAL_TIME,
        "kp":JOINT_KP,"kd":JOINT_KD,"q_cutoff_hz":Q_CUTOFF,"dq_cutoff_hz":DQ_CUTOFF,
        "rate_limit_Nm_s":RATE_LIMIT,"q_noise_std_rad":Q_NOISE,"dq_noise_std_rad_s":DQ_NOISE,
        "scenarios":args.scenarios,"seeds":args.seeds,"groups":args.groups},indent=2),encoding="utf-8")
    q_nominal,dq_nominal=generate_nominal_reference(Go2Robot())
    np.savez_compressed(OUTPUT_DIR/"common_reference.npz",time=np.arange(NUM_STEPS)*DT,q_nominal=q_nominal,dq_nominal=dq_nominal)
    rows=[]; phase_rows_all=[]
    for scenario in dict.fromkeys(args.scenarios):
        seeds=[args.seeds[0]] if scenario=="S0" else list(dict.fromkeys(args.seeds))
        for seed in seeds:
            directory=OUTPUT_DIR/scenario/f"seed_{seed}"
            directory.mkdir(parents=True,exist_ok=True)
            histories={}; summaries=[]
            for config in groups:
                print(f"Scenario={scenario}, seed={seed}, group={config.name}")
                h,meta=run_experiment(config,q_nominal,dq_nominal,scenario,seed)
                folder=directory/config.name; folder.mkdir(exist_ok=True)
                np.savez_compressed(folder/"history.npz",**h)
                row,phases=summarize_experiment(h,meta)
                # Validate rate bound on all command transitions including t=0.
                rate=max_abs(np.diff(h["torque"],axis=0,prepend=np.zeros((1,12)))/DT)
                row["Peak_Rate_Including_Initial_Nm_s"]=rate
                row["Rate_Bound_Passed"]=bool(rate<=RATE_LIMIT+1e-7) if config.limit_rate else "N/A"
                for phase in phases: phase.update(Scenario=scenario,Seed=seed)
                write_csv(folder/"summary.csv",[row]); write_csv(folder/"phase_summary.csv",phases)
                rows.append(row); phase_rows_all.extend(phases)
                write_csv(OUTPUT_DIR/"anti_noise_summary.csv",rows)
                write_csv(OUTPUT_DIR/"anti_noise_phase_summary.csv",phase_rows_all)
                histories[config.name]=h; summaries.append(row)
                print(f"Height RMSE={row['Height_RMSE_mm']:.5f} mm | Torque rate RMS={row['Torque_Rate_RMS_Nm_s']:.3f} Nm/s | Completed={row['Completed']}")
            plot_results(histories,summaries,directory)
    comparisons=[]
    for row in rows:
        baseline=next((b for b in rows if b["Scenario"]==row["Scenario"] and b["Seed"]==row["Seed"] and b["Group"]=="E0"),None)
        if baseline is None: continue
        valid=row["Completed"] and baseline["Completed"]
        comparison=dict(Scenario=row["Scenario"],Seed=row["Seed"],Group=row["Group"],Valid_Completed_Pair=valid)
        for metric in ["Height_RMSE_mm","Torque_Rate_RMS_Nm_s","Post_Startup_Torque_Rate_RMS_Nm_s"]:
            b=baseline.get(metric,np.nan); v=row.get(metric,np.nan)
            comparison[metric+"_Reduction_pct"]=100*(b-v)/b if valid and np.isfinite(b) and b>0 else np.nan
        comparisons.append(comparison)
    write_csv(OUTPUT_DIR/"baseline_comparison.csv",comparisons)
    print(f"Completed {sum(bool(r['Completed']) for r in rows)}/{len(rows)} experiments")
    print("Results:",OUTPUT_DIR)

if __name__=="__main__":
    main()
