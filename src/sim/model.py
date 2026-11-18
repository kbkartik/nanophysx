"""Parse nanophysx inputs from task configuration and scene connections."""

import numpy as np

CONTACT_RESPONSE_MODES = ("k_matrix", "impulse_response_basis")


def array_values(values, *names):
    """Convert binding vectors without modifying the caller's configuration."""
    return values | {name: np.asarray(values[name], dtype=np.float32) for name in names}


def initial_state_values(joint_names, config):
    """Save an independent starting state in the model's full joint order."""
    values = config["initial_state"]
    joint_fields = {"position", "velocity", "target_position", "target_velocity"}
    if set(values["joint_defaults"]) != joint_fields:
        raise ValueError("initial joint defaults need position, velocity and both targets")
    joints = dict.fromkeys(joint_names, values["joint_defaults"])
    for name, overrides in values["joints"].items():
        if name not in joints:
            raise ValueError(f"unknown initial-state joint: {name}")
        if not set(overrides) <= joint_fields:
            raise ValueError(f"unknown initial-state field for joint: {name}")
        joints[name] = values["joint_defaults"] | overrides
    state = {
        "joint_positions": [joint["position"] for joint in joints.values()],
        "joint_velocities": [joint["velocity"] for joint in joints.values()],
        "joint_position_targets": [joint["target_position"] for joint in joints.values()],
        "joint_velocity_targets": [joint["target_velocity"] for joint in joints.values()],
        "rigid_position": values["rigid_body"]["position"],
        "rigid_orientation": values["rigid_body"]["orientation"],
        "rigid_linear_velocity": values["rigid_body"]["linear_velocity"],
        "rigid_angular_velocity": values["rigid_body"]["angular_velocity"],
    }
    return {name: np.array(value, dtype=np.float32, copy=True) for name, value in state.items()}


def parse_simulation(scene, config):
    """XML provides connections and joint ranges; YAML supplies properties and overrides."""
    values = config["model"]
    materials = values["materials"]
    physical_names = {body.name for body in scene.bodies if body.geom is not None}
    if set(values["bodies"]) != physical_names:
        raise ValueError("model.bodies must name every physical scene body exactly once")
    if set(values["joints"]) != set(scene.hand_joint_names):
        raise ValueError("model.joints must name every hand joint exactly once")
    sensor_bodies = set(values["fixed_joint_sensor_bodies"])
    if not sensor_bodies <= physical_names - {scene.cube.name}:
        raise ValueError("fixed_joint_sensor_bodies must name physical hand bodies")

    def physical_body(name):
        body = values["body_defaults"] | values["bodies"][name]
        if body["type"] == "box":
            body = array_values(body, "half_extents")
        return body | {"is_virtual": False, "material": materials[body["material"]]}

    bodies, joints, dof_names = [], [], []
    original_joint_ids = []
    link_ids, physical_link_ids = {}, {}
    for body in scene.bodies:
        if body.joint.type != "hinge":
            continue
        joint = dict(zip(("limit_lower", "limit_upper"), body.joint.range))
        joint |= values["joint_defaults"] | values["joints"][body.joint.name]
        joint = array_values(
            joint,
            "axis",
            "parent_com_to_joint",
            "joint_to_child_com",
            "rest_rotation_parent_to_child",
        )
        joint["parent_body"] = -1 if body.parent is None else link_ids[body.parent]
        original_joint_ids.append(len(joints))
        joints.append(joint)
        if not joint["dof_locked"]:
            dof_names.append(body.joint.name)
        if body.name in sensor_bodies:
            # Keep the revolute joint on a massless mount and attach the loaded capsule rigidly.
            fixed_joint = joint | {
                "parent_body": len(bodies),
                "parent_com_to_joint": np.zeros(3, dtype=np.float32),
                "rest_rotation_parent_to_child": np.array([1, 0, 0, 0], dtype=np.float32),
                "dof_locked": True,
                "armature": 0.0,
            }
            joint["joint_to_child_com"] = np.zeros(3, dtype=np.float32)
            bodies.append({"is_virtual": True})
            joints.append(fixed_joint)
        link_id = len(bodies)
        link_ids[body.name] = link_id
        if body.geom is None:
            bodies.append({"is_virtual": True})
        else:
            bodies.append(physical_body(body.name))
            physical_link_ids[body.name] = link_id
    bodies.append(physical_body(scene.cube.name))
    initial_state = initial_state_values(scene.hand_joint_names, config)
    for name in (
        "joint_positions",
        "joint_velocities",
        "joint_position_targets",
        "joint_velocity_targets",
    ):
        full = np.zeros(len(joints), dtype=np.float32)
        full[original_joint_ids] = initial_state[name]
        initial_state[name] = full

    pairs = []
    body_by_geom = scene.body_by_geom
    for geom_a, geom_b in scene.collision_pairs:
        body_a, body_b = body_by_geom.get(geom_a), body_by_geom.get(geom_b)
        if (
            body_a is not None
            and body_b is not None
            and body_a.name in link_ids
            and body_b.name in link_ids
        ):
            pairs.append((link_ids[body_a.name], link_ids[body_b.name]))
    world = {
        name: values[name]
        for name in (
            "gravity",
            "rigid_body_momentum_damping_rate",
            "base_position",
            "base_orientation",
            "ground_normal",
            "ground_offset",
            "ground_torsional_patch_radius",
            "ground_min_torsional_patch_radius",
        )
    }
    world = array_values(world, "gravity", "base_position", "base_orientation", "ground_normal")
    world["ground_material"] = materials[values["ground_material"]]
    inputs = {
        "model": world | {"bodies": bodies, "joints": joints, "self_collision_pairs": pairs},
        "solver_settings": config["solver_settings"]
        | {
            "solver": config["solver"],
            "contact_response_mode": config["contact_response_mode"],
        },
        "collision": config["collision"],
        "initial_state": initial_state,
    }
    return inputs, physical_link_ids, tuple(dof_names)
