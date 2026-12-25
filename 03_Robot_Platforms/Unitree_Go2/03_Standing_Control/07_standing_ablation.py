
"""
V6.3.7 - Go2 FSM Stand-up Control Ablation Study

A: No interpolation + No velocity target
B: No interpolation + Velocity target
C: Interpolation + Velocity target
D: Interpolation + No velocity target

Dependencies:
    mujoco
    numpy
    matplotlib
"""

from pathlib import Path
from dataclasses import dataclass
import csv
import time

import mujoco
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

OUTPUT_DIR = CURRENT_DIR / "results_v6_3_7_ablation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

if not MODEL_PATH.is_file():
    raise FileNotFoundError(
        f"Model file not found:\n{MODEL_PATH}"
    )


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

GROUP_COLORS = {
    "A": "#64748b",
    "B": "#2563eb",
    "C": "#16a34a",
    "D": "#ea580c"
}


# ============================================================
# 3. Ablation configurations
# ============================================================

@dataclass(frozen=True)
class ExperimentConfig:

    name: str
    description: str
    interpolation: bool
    velocity_target: bool


EXPERIMENTS = [
    ExperimentConfig(
        "A", "Baseline", False, False
    ),
    ExperimentConfig(
        "B", "Velocity Only", False, True
    ),
    ExperimentConfig(
        "C", "Full Method", True, True
    ),
    ExperimentConfig(
        "D", "Interpolation Only", True, False
    )
]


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
            fieldnames=list(rows[0].keys())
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
    dq_nominal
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

    history = create_history()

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

        position_error = q_desired - q

        velocity_error = dq_desired - dq

        torque_p = JOINT_KP * position_error

        torque_d = JOINT_KD * velocity_error

        velocity_feedforward = (
            JOINT_KD * dq_desired
        )

        torque_raw = torque_p + torque_d

        torque = np.clip(
            torque_raw,
            robot.torque_lower,
            robot.torque_upper
        )

        saturation = (
            np.abs(torque_raw - torque) > 1e-10
        )

        data.ctrl[:] = 0.0

        data.ctrl[
            robot.actuator_ids
        ] = torque

        # Synchronize kinematics, dynamics and contacts
        # with the current state and current control.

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
# 12. Ablation validity checks
# ============================================================

def validate_experiment(
    config,
    history,
    summary
):

    print("\nAblation validity check:")

    velocity_max = max_abs(
        history["dq_desired"]
    )

    feedforward_max = max_abs(
        history["velocity_feedforward"]
    )

    velocity_expected = config.velocity_target

    velocity_observed = (
        velocity_max > 1e-8
    )

    velocity_check = (
        velocity_expected == velocity_observed
    )

    expected_feedforward = (
        JOINT_KD * history["dq_desired"]
    )

    feedforward_check = np.allclose(
        expected_feedforward,
        history["velocity_feedforward"],
        atol=1e-12,
        rtol=0.0
    )

    torque_check = np.allclose(
        history["torque_raw"],
        (
            JOINT_KP
            * (
                history["q_desired"]
                - history["q"]
            )
            + JOINT_KD
            * (
                history["dq_desired"]
                - history["dq"]
            )
        ),
        atol=1e-10,
        rtol=0.0
    )

    # Check whether position commands change
    # inside the 10 ms body control interval.

    steps = np.arange(
        len(history["time"])
    )

    inside_interval = (
        steps[1:] % BODY_INTERVAL != 0
    )

    q_changes = np.diff(
        history["q_desired"],
        axis=0
    )

    inner_changes = q_changes[
        inside_interval
    ]

    inner_change_max = (
        max_abs(inner_changes)
        if inner_changes.size
        else 0.0
    )

    interpolation_observed = (
        inner_change_max > 1e-10
    )

    interpolation_check = (
        config.interpolation
        == interpolation_observed
    )

    passed = bool(
        velocity_check
        and feedforward_check
        and torque_check
        and interpolation_check
    )

    print(
        f"Max desired velocity: "
        f"{velocity_max:.8f} rad/s"
    )

    print(
        f"Max velocity contribution: "
        f"{feedforward_max:.8f} Nm"
    )

    print(
        f"Velocity switch check: "
        f"{velocity_check}"
    )

    print(
        f"Interpolation switch check: "
        f"{interpolation_check}"
    )

    print(
        f"Feedforward identity check: "
        f"{feedforward_check}"
    )

    print(
        f"PD torque identity check: "
        f"{torque_check}"
    )

    print(f"Validity passed: {passed}")

    summary["Velocity_Switch_Check"] = (
        bool(velocity_check)
    )

    summary["Interpolation_Switch_Check"] = (
        bool(interpolation_check)
    )

    summary["Feedforward_Identity_Check"] = (
        bool(feedforward_check)
    )

    summary["PD_Torque_Identity_Check"] = (
        bool(torque_check)
    )

    summary["Ablation_Validity_Passed"] = passed

    return passed


# ============================================================
# 13. Individual experiment figures
# ============================================================

def plot_individual(
    config,
    history,
    directory
):

    t = history["time"]

    color = GROUP_COLORS[config.name]

    title = (
        f"{config.name}: "
        f"{config.description}"
    )

    # 01 - Body height tracking

    fig, ax = plt.subplots(figsize=(12, 5))

    ax.plot(
        t,
        history["height_ref"] * 1000,
        "k--",
        label="Reference"
    )

    ax.plot(
        t,
        history["height"] * 1000,
        color=color,
        label="Actual"
    )

    ax.set(
        xlabel="Time (s)",
        ylabel="Height (mm)",
        title=f"{title} - Height Tracking"
    )

    ax.grid(alpha=0.3)
    ax.legend()

    save_figure(
        fig, directory, "01_Height_Tracking"
    )

    # 02 - Height error

    fig, ax = plt.subplots(figsize=(12, 5))

    ax.plot(
        t,
        (
            history["height"]
            - history["height_ref"]
        ) * 1000,
        color=color
    )

    ax.axhline(0, color="black", linestyle="--")

    ax.set(
        xlabel="Time (s)",
        ylabel="Height error (mm)",
        title=f"{title} - Height Error"
    )

    ax.grid(alpha=0.3)

    save_figure(
        fig, directory, "02_Height_Error"
    )

    # 03 - Body orientation

    fig, ax = plt.subplots(figsize=(12, 5))

    for i, name in enumerate(
        ["Roll", "Pitch", "Yaw"]
    ):

        ax.plot(
            t,
            np.rad2deg(
                history["body_angles"][:, i]
            ),
            label=name
        )

    ax.set(
        xlabel="Time (s)",
        ylabel="Angle (deg)",
        title=f"{title} - Body Orientation"
    )

    ax.grid(alpha=0.3)
    ax.legend()

    save_figure(
        fig, directory, "03_Body_Orientation"
    )

    # 04 - Joint position tracking

    fig, axes = plt.subplots(
        4, 3,
        figsize=(15, 11),
        sharex=True
    )

    for j, ax in enumerate(axes.flat):

        ax.plot(
            t,
            history["q_desired"][:, j],
            "k--",
            linewidth=0.8,
            label="Desired"
        )

        ax.plot(
            t,
            history["q"][:, j],
            color=color,
            linewidth=0.9,
            label="Actual"
        )

        ax.set_title(JOINT_NAMES[j])
        ax.set_ylabel("rad")
        ax.grid(alpha=0.25)

    axes[0, 0].legend()

    for ax in axes[-1]:
        ax.set_xlabel("Time (s)")

    fig.suptitle(
        f"{title} - Joint Position Tracking"
    )

    save_figure(
        fig, directory, "04_Joint_Positions"
    )

    # 05 - Joint velocity tracking

    fig, axes = plt.subplots(
        4, 3,
        figsize=(15, 11),
        sharex=True
    )

    for j, ax in enumerate(axes.flat):

        ax.plot(
            t,
            history["dq_nominal"][:, j],
            "k--",
            linewidth=0.8,
            label="Common reference"
        )

        ax.plot(
            t,
            history["dq_desired"][:, j],
            color="orange",
            linewidth=0.8,
            label="Controller target"
        )

        ax.plot(
            t,
            history["dq"][:, j],
            color=color,
            linewidth=0.8,
            label="Actual"
        )

        ax.set_title(JOINT_NAMES[j])
        ax.set_ylabel("rad/s")
        ax.grid(alpha=0.25)

    axes[0, 0].legend(fontsize=7)

    for ax in axes[-1]:
        ax.set_xlabel("Time (s)")

    fig.suptitle(
        f"{title} - Joint Velocity Tracking"
    )

    save_figure(
        fig, directory, "05_Joint_Velocities"
    )

    # 06 - Joint torques

    fig, axes = plt.subplots(
        4, 3,
        figsize=(15, 11),
        sharex=True
    )

    for j, ax in enumerate(axes.flat):

        ax.plot(
            t,
            history["torque"][:, j],
            color=color,
            linewidth=0.9
        )

        ax.set_title(JOINT_NAMES[j])
        ax.set_ylabel("Nm")
        ax.grid(alpha=0.25)

    for ax in axes[-1]:
        ax.set_xlabel("Time (s)")

    fig.suptitle(
        f"{title} - Joint Torques"
    )

    save_figure(
        fig, directory, "06_Joint_Torques"
    )

    # 07 - Torque rate

    rate = np.diff(
        history["torque"],
        axis=0
    ) / DT

    fig, ax = plt.subplots(figsize=(12, 5))

    ax.plot(
        t[1:],
        np.max(np.abs(rate), axis=1),
        color=color,
        linewidth=0.8
    )

    ax.set(
        xlabel="Time (s)",
        ylabel="Max absolute torque rate (Nm/s)",
        title=f"{title} - Torque Rate"
    )

    ax.grid(alpha=0.3)

    save_figure(
        fig, directory, "07_Torque_Rate"
    )

    # 08 - Ground reaction force

    fig, ax = plt.subplots(figsize=(12, 5))

    for i, leg in enumerate(LEGS):

        ax.plot(
            t,
            history["grf"][:, i, 2],
            label=leg
        )

    ax.set(
        xlabel="Time (s)",
        ylabel="Vertical force (N)",
        title=f"{title} - Ground Reaction Forces"
    )

    ax.grid(alpha=0.3)
    ax.legend()

    save_figure(
        fig, directory, "08_Vertical_GRF"
    )

    # 09 - IK convergence

    fig, ax = plt.subplots(figsize=(12, 5))

    ax.plot(
        t,
        history["ik_error"] * 1000,
        color=color
    )

    ax.axhline(
        IK_TOLERANCE * 1000,
        color="red",
        linestyle="--",
        label="IK tolerance"
    )

    ax.set(
        xlabel="Time (s)",
        ylabel="IK residual (mm)",
        title=f"{title} - IK Convergence"
    )

    ax.grid(alpha=0.3)
    ax.legend()

    save_figure(
        fig, directory, "09_IK_Convergence"
    )

    # 10 - Velocity target contribution

    fig, ax = plt.subplots(figsize=(12, 5))

    ax.plot(
        t,
        np.max(
            np.abs(
                history["velocity_feedforward"]
            ),
            axis=1
        ),
        color=color
    )

    ax.set(
        xlabel="Time (s)",
        ylabel="Max |Kd * dq_desired| (Nm)",
        title=f"{title} - Velocity Target Contribution"
    )

    ax.grid(alpha=0.3)

    save_figure(
        fig,
        directory,
        "10_Velocity_Target_Contribution"
    )


# ============================================================
# 14. Factorial effect analysis
# ============================================================

def calculate_factorial_effects(summaries):

    groups = {
        row["Group"]: row
        for row in summaries
    }

    if set(groups) != {"A", "B", "C", "D"}:
        return []

    if not all(
        row["Completed"]
        and row["Ablation_Validity_Passed"]
        for row in summaries
    ):

        print(
            "Factorial analysis skipped: "
            "incomplete or invalid experiment."
        )

        return []

    metric_names = [
        "Height_RMSE_mm",
        "Max_Height_Error_mm",
        "Pitch_RMSE_deg",
        "Common_Joint_RMSE_rad",
        "Common_Velocity_RMSE_rad_s",
        "Torque_RMS_Nm",
        "Peak_Torque_Nm",
        "Torque_Rate_RMS_Nm_s",
        "Peak_Torque_Rate_Nm_s",
        "Torque_Rate_P99_Nm_s",
        "Post_Startup_Torque_Rate_RMS_Nm_s",
        "Motion_Height_RMSE_mm",
        "Motion_Torque_Rate_RMS_Nm_s",
        "Support_Force_RMSE_N",
        "Peak_Foot_Force_N",
        "Max_Drift_mm"
    ]

    rows = []

    for metric in metric_names:

        a = float(groups["A"][metric])
        b = float(groups["B"][metric])
        c = float(groups["C"][metric])
        d = float(groups["D"][metric])

        # Negative effect = lower metric value.
        velocity_without_interpolation = b - a

        velocity_with_interpolation = c - d

        interpolation_without_velocity = d - a

        interpolation_with_velocity = c - b

        velocity_main_effect = (
            (b + c) - (a + d)
        ) / 2.0

        interpolation_main_effect = (
            (c + d) - (a + b)
        ) / 2.0

        # Difference-in-differences.
        interaction = c - d - b + a

        improvement = (
            (a - c) / abs(a) * 100.0
            if abs(a) > 1e-12
            else np.nan
        )

        rows.append({

            "Metric": metric,

            "A_Baseline": a,
            "B_Velocity_Only": b,
            "C_Full_Method": c,
            "D_Interpolation_Only": d,

            "Velocity_Effect_Without_Interpolation":
                velocity_without_interpolation,

            "Velocity_Effect_With_Interpolation":
                velocity_with_interpolation,

            "Interpolation_Effect_Without_Velocity":
                interpolation_without_velocity,

            "Interpolation_Effect_With_Velocity":
                interpolation_with_velocity,

            "Velocity_Main_Effect":
                velocity_main_effect,

            "Interpolation_Main_Effect":
                interpolation_main_effect,

            "Interaction_Difference_In_Differences":
                interaction,

            "C_vs_A_Reduction_pct":
                improvement
        })

    return rows


# ============================================================
# 15. Combined comparison figures
# ============================================================

def plot_comparison(
    histories,
    summaries,
    phase_rows,
    factorial_rows
):

    directory = OUTPUT_DIR / "Comparison"

    directory.mkdir(
        parents=True,
        exist_ok=True
    )

    groups = [
        row["Group"]
        for row in summaries
    ]

    colors = [
        GROUP_COLORS[group]
        for group in groups
    ]

    # 01 - Height tracking comparison

    fig, ax = plt.subplots(figsize=(13, 5))

    first = histories[groups[0]]

    ax.plot(
        first["time"],
        first["height_ref"] * 1000,
        "k--",
        linewidth=1.5,
        label="Reference"
    )

    for group in groups:

        h = histories[group]

        ax.plot(
            h["time"],
            h["height"] * 1000,
            color=GROUP_COLORS[group],
            label=group,
            linewidth=1.1
        )

    ax.set(
        xlabel="Time (s)",
        ylabel="Height (mm)",
        title="Body Height Tracking Comparison"
    )

    ax.legend()
    ax.grid(alpha=0.3)

    save_figure(
        fig, directory, "01_Height_Comparison"
    )

    # 02 - Height error comparison

    fig, ax = plt.subplots(figsize=(13, 5))

    for group in groups:

        h = histories[group]

        ax.plot(
            h["time"],
            (
                h["height"]
                - h["height_ref"]
            ) * 1000,
            color=GROUP_COLORS[group],
            label=group,
            linewidth=0.9
        )

    ax.axhline(0, color="black", linestyle="--")

    ax.set(
        xlabel="Time (s)",
        ylabel="Height error (mm)",
        title="Body Height Error Comparison"
    )

    ax.legend()
    ax.grid(alpha=0.3)

    save_figure(
        fig, directory, "02_Height_Error_Comparison"
    )

    # 03 - Pitch comparison

    fig, ax = plt.subplots(figsize=(13, 5))

    for group in groups:

        h = histories[group]

        ax.plot(
            h["time"],
            np.rad2deg(
                h["body_angles"][:, 1]
            ),
            color=GROUP_COLORS[group],
            label=group
        )

    ax.set(
        xlabel="Time (s)",
        ylabel="Pitch (deg)",
        title="Pitch Stability Comparison"
    )

    ax.legend()
    ax.grid(alpha=0.3)

    save_figure(
        fig, directory, "03_Pitch_Comparison"
    )

    # 04 - Position command detail
    # FL calf joint during first stand-up.

    joint_index = 2

    fig, ax = plt.subplots(figsize=(12, 5))

    for group in groups:

        h = histories[group]

        mask = (
            (h["time"] >= 4.90)
            & (h["time"] <= 5.00)
        )

        ax.plot(
            h["time"][mask],
            h["q_desired"][mask, joint_index],
            color=GROUP_COLORS[group],
            label=group,
            marker=".",
            markersize=2
        )

    ax.set(
        xlabel="Time (s)",
        ylabel="Desired joint position (rad)",
        title="FL Calf Position Command Detail"
    )

    ax.legend()
    ax.grid(alpha=0.3)

    save_figure(
        fig, directory, "04_Position_Command_Detail"
    )

    # 05 - Velocity target detail

    fig, ax = plt.subplots(figsize=(12, 5))

    for group in groups:

        h = histories[group]

        mask = (
            (h["time"] >= 4.90)
            & (h["time"] <= 5.00)
        )

        ax.plot(
            h["time"][mask],
            h["dq_desired"][mask, joint_index],
            color=GROUP_COLORS[group],
            label=group
        )

    ax.set(
        xlabel="Time (s)",
        ylabel="Desired velocity (rad/s)",
        title="FL Calf Velocity Target Detail"
    )

    ax.legend()
    ax.grid(alpha=0.3)

    save_figure(
        fig, directory, "05_Velocity_Target_Detail"
    )

    # 06 - Torque rate comparison

    fig, axes = plt.subplots(
        4, 1,
        figsize=(13, 10),
        sharex=True
    )

    for ax, group in zip(axes, groups):

        h = histories[group]

        rate = np.diff(
            h["torque"],
            axis=0
        ) / DT

        ax.plot(
            h["time"][1:],
            np.max(np.abs(rate), axis=1),
            color=GROUP_COLORS[group],
            linewidth=0.7
        )

        ax.set_ylabel(f"{group}\nNm/s")
        ax.grid(alpha=0.3)

    axes[-1].set_xlabel("Time (s)")

    # Shared scale for fair comparison.
    upper = max(
        ax.get_ylim()[1]
        for ax in axes
    )

    for ax in axes:
        ax.set_ylim(0, upper)

    fig.suptitle(
        "Maximum Absolute Joint Torque Rate"
    )

    save_figure(
        fig, directory, "06_Torque_Rate_Comparison"
    )

    # 07 - Key metrics dashboard

    metric_specs = [
        ("Height_RMSE_mm", "Height RMSE", "mm"),
        (
            "Common_Velocity_RMSE_rad_s",
            "Common Velocity RMSE",
            "rad/s"
        ),
        (
            "Torque_Rate_RMS_Nm_s",
            "Torque Rate RMS",
            "Nm/s"
        ),
        (
            "Peak_Torque_Nm",
            "Peak Torque",
            "Nm"
        ),
        (
            "Support_Force_RMSE_N",
            "Support Force RMSE",
            "N"
        ),
        (
            "Max_Drift_mm",
            "Maximum Drift",
            "mm"
        )
    ]

    fig, axes = plt.subplots(
        2, 3,
        figsize=(15, 9)
    )

    for ax, spec in zip(
        axes.flat,
        metric_specs
    ):

        key, title, unit = spec

        values = [
            row[key]
            for row in summaries
        ]

        bars = ax.bar(
            groups,
            values,
            color=colors
        )

        ax.bar_label(
            bars,
            fmt="%.4f",
            padding=3,
            fontsize=9
        )

        ax.set_title(title)
        ax.set_ylabel(unit)

        ax.grid(
            axis="y",
            alpha=0.25
        )

        ax.margins(y=0.18)

    fig.suptitle(
        "Ablation Study - Key Metrics"
    )

    save_figure(
        fig, directory, "07_Key_Metrics"
    )

    # 08 - Phase height RMSE

    fig, ax = plt.subplots(figsize=(15, 6))

    x = np.arange(len(PHASE_NAMES))
    width = 0.19

    for i, group in enumerate(groups):

        lookup = {
            row["Phase"]: row["Height_RMSE_mm"]
            for row in phase_rows
            if row["Group"] == group
        }

        values = [
            lookup.get(phase, np.nan)
            for phase in PHASE_NAMES
        ]

        ax.bar(
            x + (i - 1.5) * width,
            values,
            width=width,
            label=group,
            color=GROUP_COLORS[group]
        )

    ax.set_xticks(x)

    ax.set_xticklabels(
        PHASE_NAMES,
        rotation=20
    )

    ax.set_ylabel("Height RMSE (mm)")

    ax.set_title(
        "Phase-wise Height Tracking Performance"
    )

    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    save_figure(
        fig, directory, "08_Phase_Performance"
    )

    # 09 - Velocity module validity

    fig, axes = plt.subplots(
        1, 2,
        figsize=(12, 5)
    )

    for ax, key, title, unit in [
        (
            axes[0],
            "Max_Desired_Velocity_rad_s",
            "Maximum Desired Velocity",
            "rad/s"
        ),
        (
            axes[1],
            "Velocity_Feedforward_RMS_Nm",
            "Velocity Target Torque Contribution",
            "Nm"
        )
    ]:

        values = [
            row[key]
            for row in summaries
        ]

        bars = ax.bar(
            groups,
            values,
            color=colors
        )

        ax.bar_label(
            bars,
            fmt="%.5f",
            padding=3
        )

        ax.set_title(title)
        ax.set_ylabel(unit)
        ax.margins(y=0.2)

        ax.grid(axis="y", alpha=0.3)

    save_figure(
        fig, directory, "09_Velocity_Module_Validity"
    )

    # 10 - Startup vs post-startup torque rate

    fig, ax = plt.subplots(figsize=(11, 5))

    x = np.arange(len(groups))

    ax.bar(
        x - 0.18,
        [
            row.get(
                "Startup_Torque_Rate_RMS_Nm_s",
                np.nan
            )
            for row in summaries
        ],
        width=0.36,
        label="Startup: 0-1 s"
    )

    ax.bar(
        x + 0.18,
        [
            row.get(
                "Post_Startup_Torque_Rate_RMS_Nm_s",
                np.nan
            )
            for row in summaries
        ],
        width=0.36,
        label="Post-startup: 1-30 s"
    )

    ax.set_xticks(x)
    ax.set_xticklabels(groups)

    ax.set_ylabel("Torque Rate RMS (Nm/s)")
    ax.set_title("Startup and Post-startup Comparison")

    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    save_figure(
        fig, directory, "10_Startup_Comparison"
    )

    # 11 - Common velocity reference tracking

    fig, ax = plt.subplots(figsize=(13, 5))

    for group in groups:

        h = histories[group]

        error = (
            h["dq"]
            - h["dq_nominal"]
        )

        instant_rms = np.sqrt(
            np.mean(error ** 2, axis=1)
        )

        ax.plot(
            h["time"],
            instant_rms,
            color=GROUP_COLORS[group],
            label=group,
            linewidth=0.8
        )

    ax.set(
        xlabel="Time (s)",
        ylabel="Velocity error RMS (rad/s)",
        title="Common Reference Velocity Error"
    )

    ax.legend()
    ax.grid(alpha=0.3)

    save_figure(
        fig, directory, "11_Common_Velocity_Error"
    )

    # 12 - Factorial interaction plots

    if factorial_rows:

        metric_lookup = {
            row["Metric"]: row
            for row in factorial_rows
        }

        fig, axes = plt.subplots(
            1, 3,
            figsize=(15, 5)
        )

        selected_metrics = [
            (
                "Height_RMSE_mm",
                "Height RMSE (mm)"
            ),
            (
                "Torque_Rate_RMS_Nm_s",
                "Torque Rate RMS (Nm/s)"
            ),
            (
                "Common_Velocity_RMSE_rad_s",
                "Common Velocity RMSE (rad/s)"
            )
        ]

        for ax, (metric, label) in zip(
            axes,
            selected_metrics
        ):

            row = metric_lookup[metric]

            ax.plot(
                [0, 1],
                [
                    row["A_Baseline"],
                    row["B_Velocity_Only"]
                ],
                "o-",
                label="Interpolation OFF"
            )

            ax.plot(
                [0, 1],
                [
                    row["D_Interpolation_Only"],
                    row["C_Full_Method"]
                ],
                "s-",
                label="Interpolation ON"
            )

            ax.set_xticks([0, 1])

            ax.set_xticklabels([
                "Velocity OFF",
                "Velocity ON"
            ])

            ax.set_ylabel(label)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)

        fig.suptitle(
            "2 x 2 Factorial Interaction"
        )

        save_figure(
            fig,
            directory,
            "12_Factorial_Interaction"
        )


# ============================================================
# 16. Pairwise trajectory difference checks
# ============================================================

def pairwise_checks(histories):

    pairs = [
        ("A", "B"),
        ("A", "D"),
        ("B", "C"),
        ("D", "C"),
        ("A", "C")
    ]

    rows = []

    for first, second in pairs:

        h1 = histories[first]
        h2 = histories[second]

        n = min(
            len(h1["time"]),
            len(h2["time"])
        )

        row = {
            "Comparison": f"{first}_vs_{second}",

            "Compared_Steps": n,

            "Max_Desired_Position_Difference_rad":
                max_abs(
                    h1["q_desired"][:n]
                    - h2["q_desired"][:n]
                ),

            "Max_Desired_Velocity_Difference_rad_s":
                max_abs(
                    h1["dq_desired"][:n]
                    - h2["dq_desired"][:n]
                ),

            "Max_Actual_Position_Difference_rad":
                max_abs(
                    h1["q"][:n]
                    - h2["q"][:n]
                ),

            "Max_Torque_Difference_Nm":
                max_abs(
                    h1["torque"][:n]
                    - h2["torque"][:n]
                ),

            "Max_Height_Difference_mm":
                max_abs(
                    h1["height"][:n]
                    - h2["height"][:n]
                ) * 1000
        }

        rows.append(row)

    return rows


# ============================================================
# 17. Print comparison table
# ============================================================

def print_comparison(summaries):

    print("\n" + "=" * 90)

    print("FINAL ABLATION COMPARISON")

    print("=" * 90)

    print(
        f"{'Metric':<42}"
        + "".join(
            f"{row['Group']:>12}"
            for row in summaries
        )
    )

    print("-" * 90)

    keys = [
        "Completed",
        "Fallen",
        "Ablation_Validity_Passed",
        "Height_RMSE_mm",
        "Max_Height_Error_mm",
        "Pitch_RMSE_deg",
        "Joint_RMSE_rad",
        "Common_Joint_RMSE_rad",
        "Common_Velocity_RMSE_rad_s",
        "Torque_RMS_Nm",
        "Peak_Torque_Nm",
        "Torque_Rate_RMS_Nm_s",
        "Peak_Torque_Rate_Nm_s",
        "Torque_Rate_P99_Nm_s",
        "Post_Startup_Torque_Rate_RMS_Nm_s",
        "Motion_Height_RMSE_mm",
        "Motion_Torque_Rate_RMS_Nm_s",
        "Max_Drift_mm",
        "Support_Force_RMSE_N",
        "Peak_Foot_Force_N",
        "Four_Foot_Contact_Rate_pct",
        "IK_Success_Rate_pct",
        "Max_Desired_Velocity_rad_s",
        "Velocity_Feedforward_RMS_Nm",
        "Wall_Time_s"
    ]

    for key in keys:

        line = f"{key:<42}"

        for row in summaries:

            value = row.get(key, np.nan)

            if isinstance(value, (bool, np.bool_)):

                line += f"{str(value):>12}"

            else:

                line += f"{float(value):>12.5f}"

        print(line)

    print("=" * 90)


# ============================================================
# 18. Main program
# ============================================================

def main():

    total_wall_start = time.perf_counter()

    print("=" * 70)

    print(
        "V6.3.7 - Go2 FSM Stand-up "
        "Ablation Study"
    )

    print("=" * 70)

    print(f"MuJoCo version: {mujoco.__version__}")
    print(f"Model path: {MODEL_PATH}")
    print(f"Output directory: {OUTPUT_DIR}")

    print(f"Simulation timestep: {DT}")
    print(f"Simulation duration: {TOTAL_TIME}s")

    print(
        f"Joint control frequency: "
        f"{JOINT_CONTROL_HZ} Hz"
    )

    print(
        f"Body control frequency: "
        f"{BODY_CONTROL_HZ} Hz"
    )

    print(
        f"Steps per experiment: "
        f"{NUM_STEPS}"
    )

    print(
        f"Total simulation steps: "
        f"{NUM_STEPS * len(EXPERIMENTS)}"
    )

    reference_robot = Go2Robot()

    print("\nRobot information:")

    print(f"nq = {reference_robot.model.nq}")
    print(f"nv = {reference_robot.model.nv}")
    print(f"nu = {reference_robot.model.nu}")

    print(
        f"Robot mass: "
        f"{reference_robot.mass:.6f} kg"
    )

    print(
        f"Robot weight: "
        f"{reference_robot.weight:.6f} N"
    )

    print("\nFoot mapping:")

    for i, leg in enumerate(LEGS):

        print(
            f"{leg}: "
            f"geom={reference_robot.foot_geom_ids[i]}, "
            f"body={reference_robot.foot_body_ids[i]}"
        )

    print("\nExperiment configurations:")

    for config in EXPERIMENTS:

        print(
            f"{config.name}: "
            f"{config.description:<20} "
            f"Interpolation={config.interpolation}, "
            f"Velocity={config.velocity_target}"
        )

    q_nominal, dq_nominal = (
        generate_nominal_reference(
            reference_robot
        )
    )

    np.savez_compressed(
        OUTPUT_DIR / "common_reference.npz",
        time=np.arange(NUM_STEPS) * DT,
        q_nominal=q_nominal,
        dq_nominal=dq_nominal
    )

    histories = {}
    summaries = []
    all_phase_rows = []

    # --------------------------------------------------------
    # Automatically run all four experiments.
    # --------------------------------------------------------

    for config in EXPERIMENTS:

        directory = (
            OUTPUT_DIR
            / f"Group_{config.name}"
        )

        directory.mkdir(
            parents=True,
            exist_ok=True
        )

        history, metadata = run_experiment(
            config,
            q_nominal,
            dq_nominal
        )

        summary, phase_rows = (
            summarize_experiment(
                history,
                metadata
            )
        )

        validate_experiment(
            config,
            history,
            summary
        )

        histories[config.name] = history

        summaries.append(summary)

        all_phase_rows.extend(phase_rows)

        np.savez_compressed(
            directory / "history.npz",
            **history
        )

        write_csv(
            directory / "summary.csv",
            [summary]
        )

        write_csv(
            directory / "phase_summary.csv",
            phase_rows
        )

        print(
            f"Generating figures for "
            f"group {config.name}..."
        )

        plot_individual(
            config,
            history,
            directory
        )

        print(
            f"Group {config.name} "
            f"results saved to:\n{directory}"
        )

    # --------------------------------------------------------
    # Combined analysis
    # --------------------------------------------------------

    write_csv(
        OUTPUT_DIR / "ablation_summary.csv",
        summaries
    )

    write_csv(
        OUTPUT_DIR / "ablation_phase_summary.csv",
        all_phase_rows
    )

    factorial_rows = (
        calculate_factorial_effects(
            summaries
        )
    )

    write_csv(
        OUTPUT_DIR / "factorial_effects.csv",
        factorial_rows
    )

    pairwise_rows = pairwise_checks(
        histories
    )

    write_csv(
        OUTPUT_DIR / "pairwise_checks.csv",
        pairwise_rows
    )

    print("\nGenerating comparison figures...")

    plot_comparison(
        histories,
        summaries,
        all_phase_rows,
        factorial_rows
    )

    print_comparison(summaries)

    print("\nPairwise trajectory checks:")

    for row in pairwise_rows:

        print(
            f"{row['Comparison']}: "
            f"Max torque difference = "
            f"{row['Max_Torque_Difference_Nm']:.8f} Nm"
        )

    ab_check = next(
        row
        for row in pairwise_rows
        if row["Comparison"] == "A_vs_B"
    )

    if (
        ab_check["Max_Torque_Difference_Nm"]
        < 1e-8
    ):

        print(
            "\nWARNING: A and B still produce "
            "identical torque commands."
        )

        print(
            "Inspect the velocity target "
            "and PD controller implementation."
        )

    else:

        print(
            "\nPASS: A and B produce "
            "different torque commands."
        )

    print("\nFactorial effect analysis:")

    for row in factorial_rows:

        if row["Metric"] in [
            "Height_RMSE_mm",
            "Torque_Rate_RMS_Nm_s",
            "Common_Velocity_RMSE_rad_s"
        ]:

            print(
                f"{row['Metric']}: "
                f"Velocity effect="
                f"{row['Velocity_Main_Effect']:.6f}, "
                f"Interpolation effect="
                f"{row['Interpolation_Main_Effect']:.6f}, "
                f"Interaction="
                f"{row['Interaction_Difference_In_Differences']:.6f}"
            )

    all_passed = all(
        row["Completed"]
        and not row["Fallen"]
        and row["Ablation_Validity_Passed"]
        for row in summaries
    )

    total_wall_time = (
        time.perf_counter()
        - total_wall_start
    )

    print("\n" + "=" * 70)

    print("V6.3.7 Ablation Study Finished")

    print("=" * 70)

    print(f"All experiments passed: {all_passed}")

    print(
        f"Total wall time: "
        f"{total_wall_time:.2f}s"
    )

    print(f"Output directory: {OUTPUT_DIR}")

    print(
        "Summary: ablation_summary.csv"
    )

    print(
        "Phase summary: "
        "ablation_phase_summary.csv"
    )

    print(
        "Factorial effects: "
        "factorial_effects.csv"
    )

    print(
        "Pairwise checks: "
        "pairwise_checks.csv"
    )

    print("=" * 70)


if __name__ == "__main__":

    main()
