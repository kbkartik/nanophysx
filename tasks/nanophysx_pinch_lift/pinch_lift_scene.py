from __future__ import annotations

from pathlib import Path

import numpy as np

import nanosim as ns
from nanosim.mjcf import NanophysxBuildOptions, build_nanophysx_scene, load_mjcf

SCENE_PATH = Path(__file__).resolve().parents[1] / "pinch_lift_models" / "pinch_lift.xml"

# Backend-specific physics settings. Mechanical values live in the shared MJCF scene.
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

DYNAMIC_FRICTION = 0.45
RESTITUTION = 0.3
MAX_CONTACT_IMPULSE = 5.0
MATERIAL_COMBINE_MODE = ns.MaterialCombineMode.AVERAGE
ARTICULATION_CFM_SCALE = 0.025

HAND_STATIC_FRICTION_EFFORT = 0.01
HAND_DYNAMIC_FRICTION_EFFORT = 0.008
HAND_VISCOUS_FRICTION_COEFFICIENT = 0.001
MAX_JOINT_VELOCITY = 12.0

FINGERTIP_CONTACT_SENSOR_COUNT = 2
CONTACT_SENSOR_POINT_CAPACITY = 2


class PinchLiftScene:
    def __init__(
        self,
        contact_sensor_link_names: list[str],
        solver_type,
        pgs_position_iterations: int,
        pgs_velocity_iterations: int,
        tgs_position_iterations: int,
        tgs_velocity_iterations: int,
        contact_response_mode,
    ) -> None:
        self.description = load_mjcf(SCENE_PATH)
        self.dof_names = self.description.hand_joint_names
        self.max_joint_velocity = MAX_JOINT_VELOCITY
        self.contact_force_history_length = 3
        if len(contact_sensor_link_names) != FINGERTIP_CONTACT_SENSOR_COUNT:
            raise ValueError("contact_sensor_link_names must contain two names")

        settings = ns.SimulationSettings()
        settings.rigid_body_momentum_damping_rate = RIGID_BODY_MOMENTUM_DAMPING_RATE
        settings.solver_type = solver_type
        settings.contact_response_mode = contact_response_mode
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

        options = NanophysxBuildOptions(
            articulation_cfm_scale=ARTICULATION_CFM_SCALE,
            dynamic_friction=DYNAMIC_FRICTION,
            restitution=RESTITUTION,
            friction_combine_mode=MATERIAL_COMBINE_MODE,
            restitution_combine_mode=MATERIAL_COMBINE_MODE,
            maximum_contact_impulse=MAX_CONTACT_IMPULSE,
            joint_static_friction=HAND_STATIC_FRICTION_EFFORT,
            joint_dynamic_friction=HAND_DYNAMIC_FRICTION_EFFORT,
            joint_viscous_friction=HAND_VISCOUS_FRICTION_COEFFICIENT,
            maximum_joint_velocity=MAX_JOINT_VELOCITY,
        )
        built = build_nanophysx_scene(self.description, ns, settings, options)
        self.simulation = built.simulation
        self.hand = self.simulation.articulation
        self.cube = self.simulation.rigid_body
        self.link_ids = built.link_ids
        self.physical_link_ids = built.physical_link_ids
        self.hand_physical_link_ids = tuple(built.physical_link_ids.values())
        self.hand_link_half_extents = np.asarray(
            [
                (body.geom.size[0], body.geom.size[0], 0.5 * body.geom.capsule_length)
                for body in self.description.physical_hand_bodies
            ],
            dtype=np.float32,
        )
        self.cube_half_extents = np.asarray(self.description.cube.geom.size, dtype=np.float32)

        self.contact_sensor_link_ids = []
        for link_name in contact_sensor_link_names:
            if link_name not in self.physical_link_ids:
                raise ValueError(f"unknown physical hand link name: {link_name}")
            self.contact_sensor_link_ids.append(self.physical_link_ids[link_name])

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
