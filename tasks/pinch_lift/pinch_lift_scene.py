from __future__ import annotations

import numpy as np

import nanosim as ns

# Frame convention: W is right-handed with +z up. Public quaternions are
# [w, x, y, z] and map body/link coordinates into W.
# Physics settings used by this scene.
PHYSICS_DT = 0.002
GRAVITY = np.asarray((0.0, 0.0, -9.81), dtype=np.float32)
RIGID_BODY_MOMENTUM_DAMPING_RATE = 0.1

PGS_CONTACT_BAUMGARTE = 0.4
PGS_CONTACT_PENETRATION_SLOP = 0.001
PGS_RESTITUTION_VELOCITY_THRESHOLD = 2.0
PGS_MAXIMUM_DEPENETRATION_VELOCITY = 3.0
PGS_JOINT_LIMIT_ERP = 0.8
TGS_RESTITUTION_VELOCITY_THRESHOLD = 2.0
TGS_MAXIMUM_DEPENETRATION_VELOCITY = 3.0

CONTACT_MATCH_DISTANCE = 0.0005
CONTACT_BREAKING_THRESHOLD = 0.0005
CONTACT_MIN_NORMAL_DOT = 0.95
FRICTION_PATCH_MIN_NORMAL_DOT = 0.999
CONTACT_WARM_START_FACTOR = 0.0
FRICTION_ANCHOR_BIAS_FACTOR = 1.0
MAX_POINTS_PER_CONTACT_MANIFOLD = 4

SHAPE_CONTACT_OFFSET = 0.00025
SHAPE_REST_OFFSET = 0.0
STATIC_FRICTION = 0.6
DYNAMIC_FRICTION = 0.45
RESTITUTION = 0.3
MAX_CONTACT_IMPULSE = 5.0
MATERIAL_COMBINE_MODE = ns.MaterialCombineMode.AVERAGE
ARTICULATION_CFM_SCALE = 0.025

# Hand geometry and mass. Units: m and kg.
INDEX_PROXIMAL_LENGTH = 0.045
INDEX_MIDDLE_LENGTH = 0.025
INDEX_DISTAL_LENGTH = 0.025
THUMB_METACARPAL_LENGTH = 0.045
THUMB_PROXIMAL_LENGTH = 0.04
THUMB_DISTAL_LENGTH = 0.03
HAND_INDEX_BASE_X = -0.02
HAND_THUMB_BASE_X = 0.02
HAND_INDEX_LENGTH = (
    np.float32(INDEX_PROXIMAL_LENGTH)
    + np.float32(INDEX_MIDDLE_LENGTH)
    + np.float32(INDEX_DISTAL_LENGTH)
)
HAND_THUMB_LENGTH = (
    np.float32(THUMB_METACARPAL_LENGTH)
    + np.float32(THUMB_PROXIMAL_LENGTH)
    + np.float32(THUMB_DISTAL_LENGTH)
)
HAND_INDEX_BASE_Z_OFFSET = np.float32(HAND_INDEX_LENGTH - HAND_THUMB_LENGTH)
HAND_THUMB_BASE_Z_OFFSET = 0.0
HAND_BASE_Z_OFFSET = 0.002
HAND_BASE_HEIGHT = np.float32(HAND_THUMB_LENGTH + np.float32(HAND_BASE_Z_OFFSET))

INDEX_PROXIMAL_MASS = 0.18
INDEX_MIDDLE_MASS = 0.15
INDEX_DISTAL_MASS = 0.12
THUMB_METACARPAL_MASS = 0.22
THUMB_PROXIMAL_MASS = 0.19
THUMB_DISTAL_MASS = 0.19

INDEX_PROXIMAL_HALF_WIDTH = 0.0045
INDEX_MIDDLE_HALF_WIDTH = 0.004
INDEX_DISTAL_HALF_WIDTH = 0.0035
THUMB_METACARPAL_HALF_WIDTH = 0.0055
THUMB_PROXIMAL_HALF_WIDTH = 0.005
THUMB_DISTAL_HALF_WIDTH = 0.0045

# Hand actuation. Units: rad, N*m, and kg*m^2.
HAND_DRIVE_KP = 30.0
HAND_DRIVE_KD = 2.5
HAND_MAX_DRIVE_FORCE = 2.0
HAND_STATIC_FRICTION_EFFORT = 0.01
HAND_DYNAMIC_FRICTION_EFFORT = 0.008
HAND_VISCOUS_FRICTION_COEFFICIENT = 0.001
HAND_JOINT_ARMATURE = 1.0e-5

DEGREES_TO_RADIANS = 0.01745329251994329577


def radians(degrees: float) -> np.float32:
    return np.float32(np.float32(degrees) * np.float32(DEGREES_TO_RADIANS))


INDEX_MCP_ABDUCTION_LOWER = radians(-10.0)
INDEX_MCP_ABDUCTION_UPPER = radians(10.0)
INDEX_MCP_FLEXION_LOWER = radians(-10.0)
INDEX_MCP_FLEXION_UPPER = radians(12.0)
INDEX_PIP_FLEXION_LOWER = radians(0.0)
INDEX_PIP_FLEXION_UPPER = radians(14.0)
INDEX_DIP_FLEXION_LOWER = radians(0.0)
INDEX_DIP_FLEXION_UPPER = radians(15.0)
THUMB_CMC_OPPOSITION_LOWER = radians(-9.0)
THUMB_CMC_OPPOSITION_UPPER = radians(9.0)
THUMB_CMC_FLEXION_LOWER = radians(-18.0)
THUMB_CMC_FLEXION_UPPER = radians(10.0)
THUMB_MCP_FLEXION_LOWER = radians(-10.0)
THUMB_MCP_FLEXION_UPPER = radians(3.0)
THUMB_IP_FLEXION_LOWER = radians(-20.0)
THUMB_IP_FLEXION_UPPER = radians(25.0)

HAND_PHYSICAL_LINK_NAMES = (
    "index_proximal",
    "index_middle",
    "index_distal",
    "thumb_metacarpal",
    "thumb_proximal",
    "thumb_distal",
)
HAND_PHYSICAL_LINK_IDS = (1, 2, 3, 5, 6, 7)
HAND_LINK_NAME_TO_ID = dict(zip(HAND_PHYSICAL_LINK_NAMES, HAND_PHYSICAL_LINK_IDS))
HAND_LINK_HALF_EXTENTS = np.asarray(
    (
        (INDEX_PROXIMAL_HALF_WIDTH, INDEX_PROXIMAL_HALF_WIDTH, 0.5 * INDEX_PROXIMAL_LENGTH),
        (INDEX_MIDDLE_HALF_WIDTH, INDEX_MIDDLE_HALF_WIDTH, 0.5 * INDEX_MIDDLE_LENGTH),
        (INDEX_DISTAL_HALF_WIDTH, INDEX_DISTAL_HALF_WIDTH, 0.5 * INDEX_DISTAL_LENGTH),
        (
            THUMB_METACARPAL_HALF_WIDTH,
            THUMB_METACARPAL_HALF_WIDTH,
            0.5 * THUMB_METACARPAL_LENGTH,
        ),
        (THUMB_PROXIMAL_HALF_WIDTH, THUMB_PROXIMAL_HALF_WIDTH, 0.5 * THUMB_PROXIMAL_LENGTH),
        (THUMB_DISTAL_HALF_WIDTH, THUMB_DISTAL_HALF_WIDTH, 0.5 * THUMB_DISTAL_LENGTH),
    ),
    dtype=np.float32,
)

# Cube geometry and mass. Units: m and kg.
CUBE_MASS = 0.05
CUBE_SIDE_LENGTH = 0.025
CUBE_HALF_EXTENT = 0.5 * CUBE_SIDE_LENGTH
CUBE_HALF_EXTENTS = np.full(3, CUBE_HALF_EXTENT, dtype=np.float32)
CUBE_DEFAULT_POSITION = np.asarray((0.0, 0.0, CUBE_HALF_EXTENT), dtype=np.float32)
IDENTITY_ORIENTATION = np.asarray((1.0, 0.0, 0.0, 0.0), dtype=np.float32)

GROUND_NORMAL = np.asarray((0.0, 0.0, 1.0), dtype=np.float32)
GROUND_OFFSET = 0.0

FINGERTIP_CONTACT_SENSOR_COUNT = 2
CONTACT_SENSOR_POINT_CAPACITY = 2


def vector(x: float, y: float, z: float) -> np.ndarray:
    return np.asarray((x, y, z), dtype=np.float32)


def configure_body_properties(properties):
    properties.contact_offset = SHAPE_CONTACT_OFFSET
    properties.rest_offset = SHAPE_REST_OFFSET
    properties.material.static_friction = STATIC_FRICTION
    properties.material.dynamic_friction = DYNAMIC_FRICTION
    properties.material.restitution = RESTITUTION
    properties.material.friction_combine_mode = MATERIAL_COMBINE_MODE
    properties.material.restitution_combine_mode = MATERIAL_COMBINE_MODE
    properties.max_contact_impulse = MAX_CONTACT_IMPULSE
    return properties


def make_hand_link(mass: float, length: float, radius: float):
    half_length = max(
        np.float32(0.5) * np.float32(length) - np.float32(radius),
        np.float32(0.0),
    )
    properties = ns.make_capsule_body_properties(mass, half_length, radius)
    return configure_body_properties(properties)


def make_hand_joint(
    axis: np.ndarray,
    parent_com_to_joint: np.ndarray,
    joint_to_child_com: np.ndarray,
    lower: float,
    upper: float,
    max_joint_velocity: float,
):
    joint = ns.make_revolute_joint(axis, parent_com_to_joint, joint_to_child_com)
    joint.limit_lower = lower
    joint.limit_upper = upper
    joint.kp = HAND_DRIVE_KP
    joint.kd = HAND_DRIVE_KD
    joint.drive_max_force = HAND_MAX_DRIVE_FORCE
    joint.max_joint_velocity = max_joint_velocity
    joint.static_friction_effort = HAND_STATIC_FRICTION_EFFORT
    joint.dynamic_friction_effort = HAND_DYNAMIC_FRICTION_EFFORT
    joint.viscous_friction_coefficient = HAND_VISCOUS_FRICTION_COEFFICIENT
    joint.armature = HAND_JOINT_ARMATURE
    joint.limits_enabled = True
    joint.motor_enabled = True
    return joint


def make_right_hand(dof_names: tuple[str, ...], max_joint_velocity: float):
    hand = ns.Articulation()
    hand.cfm_scale = ARTICULATION_CFM_SCALE
    # Joint axes are child-local. At the identity pose, links extend along -z;
    # positive joint positions follow the right-hand rule about these axes.
    hinge_axis = vector(0.0, -1.0, 0.0)
    root_axis_x = vector(1.0, 0.0, 0.0)
    zero = vector(0.0, 0.0, 0.0)

    index_proximal_half_down = vector(0.0, 0.0, -0.5 * INDEX_PROXIMAL_LENGTH)
    index_middle_half_down = vector(0.0, 0.0, -0.5 * INDEX_MIDDLE_LENGTH)
    index_distal_half_down = vector(0.0, 0.0, -0.5 * INDEX_DISTAL_LENGTH)
    index_root_x = hand.add_virtual_link(
        -1,
        make_hand_joint(
            root_axis_x,
            vector(HAND_INDEX_BASE_X, 0.0, HAND_INDEX_BASE_Z_OFFSET),
            zero,
            INDEX_MCP_ABDUCTION_LOWER,
            INDEX_MCP_ABDUCTION_UPPER,
            max_joint_velocity,
        ),
    )
    index_root = hand.add_link(
        index_root_x,
        make_hand_link(INDEX_PROXIMAL_MASS, INDEX_PROXIMAL_LENGTH, INDEX_PROXIMAL_HALF_WIDTH),
        make_hand_joint(
            hinge_axis,
            zero,
            index_proximal_half_down,
            INDEX_MCP_FLEXION_LOWER,
            INDEX_MCP_FLEXION_UPPER,
            max_joint_velocity,
        ),
    )
    index_middle = hand.add_link(
        index_root,
        make_hand_link(INDEX_MIDDLE_MASS, INDEX_MIDDLE_LENGTH, INDEX_MIDDLE_HALF_WIDTH),
        make_hand_joint(
            hinge_axis,
            index_proximal_half_down,
            index_middle_half_down,
            INDEX_PIP_FLEXION_LOWER,
            INDEX_PIP_FLEXION_UPPER,
            max_joint_velocity,
        ),
    )
    index_distal = hand.add_link(
        index_middle,
        make_hand_link(INDEX_DISTAL_MASS, INDEX_DISTAL_LENGTH, INDEX_DISTAL_HALF_WIDTH),
        make_hand_joint(
            hinge_axis,
            index_middle_half_down,
            index_distal_half_down,
            INDEX_DIP_FLEXION_LOWER,
            INDEX_DIP_FLEXION_UPPER,
            max_joint_velocity,
        ),
    )

    thumb_metacarpal_half_down = vector(0.0, 0.0, -0.5 * THUMB_METACARPAL_LENGTH)
    thumb_proximal_half_down = vector(0.0, 0.0, -0.5 * THUMB_PROXIMAL_LENGTH)
    thumb_distal_half_down = vector(0.0, 0.0, -0.5 * THUMB_DISTAL_LENGTH)
    thumb_root_x = hand.add_virtual_link(
        -1,
        make_hand_joint(
            root_axis_x,
            vector(HAND_THUMB_BASE_X, 0.0, HAND_THUMB_BASE_Z_OFFSET),
            zero,
            THUMB_CMC_OPPOSITION_LOWER,
            THUMB_CMC_OPPOSITION_UPPER,
            max_joint_velocity,
        ),
    )
    thumb_root = hand.add_link(
        thumb_root_x,
        make_hand_link(THUMB_METACARPAL_MASS, THUMB_METACARPAL_LENGTH, THUMB_METACARPAL_HALF_WIDTH),
        make_hand_joint(
            hinge_axis,
            zero,
            thumb_metacarpal_half_down,
            THUMB_CMC_FLEXION_LOWER,
            THUMB_CMC_FLEXION_UPPER,
            max_joint_velocity,
        ),
    )
    thumb_proximal = hand.add_link(
        thumb_root,
        make_hand_link(THUMB_PROXIMAL_MASS, THUMB_PROXIMAL_LENGTH, THUMB_PROXIMAL_HALF_WIDTH),
        make_hand_joint(
            hinge_axis,
            thumb_metacarpal_half_down,
            thumb_proximal_half_down,
            THUMB_MCP_FLEXION_LOWER,
            THUMB_MCP_FLEXION_UPPER,
            max_joint_velocity,
        ),
    )
    thumb_distal = hand.add_link(
        thumb_proximal,
        make_hand_link(THUMB_DISTAL_MASS, THUMB_DISTAL_LENGTH, THUMB_DISTAL_HALF_WIDTH),
        make_hand_joint(
            hinge_axis,
            thumb_proximal_half_down,
            thumb_distal_half_down,
            THUMB_IP_FLEXION_LOWER,
            THUMB_IP_FLEXION_UPPER,
            max_joint_velocity,
        ),
    )

    for index_link in (index_root, index_middle, index_distal):
        for thumb_link in (thumb_root, thumb_proximal, thumb_distal):
            hand.add_self_collision_pair(index_link, thumb_link)

    default_joint_positions = np.zeros(len(dof_names), dtype=np.float32)
    default_joint_velocities = np.zeros(len(dof_names), dtype=np.float32)
    hand.set_base_pose(vector(0.0, 0.0, HAND_BASE_HEIGHT), IDENTITY_ORIENTATION)
    hand.set_joint_state(default_joint_positions, default_joint_velocities)
    hand.set_joint_position_targets(default_joint_positions)
    return hand


def make_cube():
    properties = configure_body_properties(
        ns.make_box_body_properties(CUBE_MASS, CUBE_HALF_EXTENTS)
    )
    cube = ns.RigidBody(properties)
    cube.set_state(
        CUBE_DEFAULT_POSITION,
        IDENTITY_ORIENTATION,
        np.zeros(3, dtype=np.float32),
        np.zeros(3, dtype=np.float32),
    )
    return cube


class PinchLiftScene:
    def __init__(
        self,
        contact_sensor_link_names: list[str],
        solver_type,
        pgs_position_iterations: int,
        pgs_velocity_iterations: int,
        tgs_position_iterations: int,
        tgs_velocity_iterations: int,
    ) -> None:
        self.dof_names = (
            "index_mcp_abduction",
            "index_mcp_flexion",
            "index_pip_flexion",
            "index_dip_flexion",
            "thumb_cmc_opposition",
            "thumb_cmc_flexion",
            "thumb_mcp_flexion",
            "thumb_ip_flexion",
        )
        self.max_joint_velocity = 12.0
        self.contact_force_history_length = 3
        if len(contact_sensor_link_names) != FINGERTIP_CONTACT_SENSOR_COUNT:
            raise ValueError("contact_sensor_link_names must contain two names")
        settings = ns.SimulationSettings()
        settings.physics_dt = PHYSICS_DT
        settings.gravity = GRAVITY
        settings.rigid_body_momentum_damping_rate = RIGID_BODY_MOMENTUM_DAMPING_RATE
        settings.solver_type = solver_type
        settings.pgs.position_iterations = pgs_position_iterations
        settings.pgs.velocity_iterations = pgs_velocity_iterations
        settings.tgs.position_iterations = tgs_position_iterations
        settings.tgs.velocity_iterations = tgs_velocity_iterations
        settings.pgs.contact_baumgarte = PGS_CONTACT_BAUMGARTE
        settings.pgs.contact_penetration_slop = PGS_CONTACT_PENETRATION_SLOP
        settings.pgs.restitution_velocity_threshold = PGS_RESTITUTION_VELOCITY_THRESHOLD
        settings.pgs.maximum_depenetration_velocity = PGS_MAXIMUM_DEPENETRATION_VELOCITY
        settings.pgs.joint_limit_erp = PGS_JOINT_LIMIT_ERP
        settings.tgs.restitution_velocity_threshold = TGS_RESTITUTION_VELOCITY_THRESHOLD
        settings.tgs.maximum_depenetration_velocity = TGS_MAXIMUM_DEPENETRATION_VELOCITY
        settings.contact_manifold.match_distance = CONTACT_MATCH_DISTANCE
        settings.contact_manifold.breaking_threshold = CONTACT_BREAKING_THRESHOLD
        settings.contact_manifold.min_normal_dot = CONTACT_MIN_NORMAL_DOT
        settings.contact_manifold.min_friction_patch_normal_dot = FRICTION_PATCH_MIN_NORMAL_DOT
        settings.contact_manifold.warm_start_factor = CONTACT_WARM_START_FACTOR
        settings.contact_manifold.friction_anchor_bias_factor = FRICTION_ANCHOR_BIAS_FACTOR
        settings.contact_manifold.max_points_per_manifold = MAX_POINTS_PER_CONTACT_MANIFOLD
        settings.ground_normal = GROUND_NORMAL
        settings.ground_offset = GROUND_OFFSET
        settings.ground_material.static_friction = STATIC_FRICTION
        settings.ground_material.dynamic_friction = DYNAMIC_FRICTION
        settings.ground_material.restitution = RESTITUTION
        settings.ground_material.friction_combine_mode = MATERIAL_COMBINE_MODE
        settings.ground_material.restitution_combine_mode = MATERIAL_COMBINE_MODE
        self.simulation = ns.Simulation(
            make_right_hand(self.dof_names, self.max_joint_velocity), make_cube(), settings
        )
        self.hand = self.simulation.articulation
        self.cube = self.simulation.rigid_body

        self.contact_sensor_link_ids = []
        for link_name in contact_sensor_link_names:
            if link_name not in HAND_LINK_NAME_TO_ID:
                raise ValueError(f"unknown physical hand link name: {link_name}")
            self.contact_sensor_link_ids.append(HAND_LINK_NAME_TO_ID[link_name])

    def contact_sensor_values(self) -> tuple[np.ndarray, np.ndarray]:
        sensor_count = len(self.contact_sensor_link_ids)
        # Both returned arrays are resolved in W; positions have units of meters.
        normal_forces_w = np.zeros((sensor_count, 3), dtype=np.float32)
        contact_positions_w = np.full(
            (sensor_count, CONTACT_SENSOR_POINT_CAPACITY, 3), np.nan, dtype=np.float32
        )
        for sensor_index, link_id in enumerate(self.contact_sensor_link_ids):
            forces_w, positions_w = self.simulation.articulation_rigid_body_contacts(link_id)
            forces_w = np.asarray(forces_w, dtype=np.float32)
            positions_w = np.asarray(positions_w, dtype=np.float32)
            for force_w in forces_w:
                normal_forces_w[sensor_index] += force_w
            position_count = min(positions_w.shape[0], CONTACT_SENSOR_POINT_CAPACITY)
            contact_positions_w[sensor_index, :position_count] = positions_w[:position_count]
        return normal_forces_w, contact_positions_w
