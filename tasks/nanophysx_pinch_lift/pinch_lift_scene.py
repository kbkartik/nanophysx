from pathlib import Path

import numpy as np

import nanosim as ns
from nanosim.mjcf import load_mjcf
from nanosim.model import parse_simulation

SCENE_PATH = Path(__file__).resolve().parents[1] / "pinch_lift_models" / "pinch_lift.xml"

FINGERTIP_CONTACT_SENSOR_COUNT = 2
CONTACT_SENSOR_POINT_CAPACITY = 2


class PinchLiftScene:
    def __init__(self, config):
        contact_sensor_link_names = config["contact_sensor_link_names"]
        description = load_mjcf(SCENE_PATH)
        if len(contact_sensor_link_names) != FINGERTIP_CONTACT_SENSOR_COUNT:
            raise ValueError("contact_sensor_link_names must contain two names")

        inputs, physical_link_ids, self.dof_names = parse_simulation(description, config)
        self.sim = ns.Simulation(inputs)
        self.initial_state = inputs["initial_state"]
        self.hand_physical_link_ids = tuple(physical_link_ids.values())
        model = self.sim.model
        # Render the same shapes and ground that the engine actually uses.
        bodies = model.bodies
        visible_bodies = [bodies[i] for i in self.hand_physical_link_ids] + [bodies[-1]]
        shapes = [
            ("box", body.half_extents)
            if body.core_type == ns.CollisionShapeType.BOX
            else ("capsule", (body.radius, body.radius, body.half_length + body.radius))
            for body in visible_bodies
        ]
        self.body_shape_types, half_extents = zip(*shapes)
        self.body_half_extents = np.asarray(half_extents, dtype=np.float32)
        self.ground_normal = model.ground_normal.copy()
        self.ground_offset = model.ground_offset

        self.contact_sensor_link_ids = []
        for link_name in contact_sensor_link_names:
            if link_name not in physical_link_ids:
                raise ValueError(f"unknown physical hand link name: {link_name}")
            self.contact_sensor_link_ids.append(physical_link_ids[link_name])

    def reset(self):
        self.sim.reset(self.initial_state)

    def read_contact_sensors(self, normal_forces_w, contact_positions_w):
        # Fill world forces and positions in the supplied sensor buffers.
        normal_forces_w.fill(0.0)
        contact_positions_w.fill(np.nan)
        for sensor_index, link_id in enumerate(self.contact_sensor_link_ids):
            forces_w, positions_w = self.sim.articulation_rigid_body_contacts(link_id)
            for force_w in forces_w:
                normal_forces_w[sensor_index] += force_w
            position_count = min(positions_w.shape[0], CONTACT_SENSOR_POINT_CAPACITY)
            contact_positions_w[sensor_index, :position_count] = positions_w[:position_count]
