"""Translate the fixed pinch-and-lift MJCF scene into nanophysx.

This is deliberately not a general MJCF loader. It supports the elements used by the hand, cube,
and ground files in tasks/pinch_lift_models.

Frames are right-handed with z up and use meters, kilograms, seconds, and radians. Quaternions are
stored as (w, x, y, z) and rotate child-frame components into the parent frame. A body position is
the child origin in its parent frame. A joint position is the anchor from the child origin in the
child frame, and a joint axis is also child-local. Body, center-of-mass, inertia, and centered-geom
frames coincide. Capsules use local z and store radius plus cylinder half-length; boxes store half
extents. MJCF permits the two root joints on one massive body; this translator expands the first
joint into the virtual link required by nanoSim's one-joint-per-body backend API.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np

Vector3 = tuple[float, float, float]
Quaternion = tuple[float, float, float, float]
Range = tuple[float, float]


@dataclass(frozen=True)
class GeomDescription:
    name: str
    type: str
    size: tuple[float, ...]
    mass: float

    @property
    def capsule_length(self) -> float:
        if self.type != "capsule":
            raise ValueError(f"geom {self.name} is not a capsule")
        return 2.0 * (self.size[0] + self.size[1])


@dataclass(frozen=True)
class JointDescription:
    name: str
    type: str
    position: Vector3
    axis: Vector3
    range: Range | None
    armature: float


@dataclass(frozen=True)
class BodyDescription:
    name: str
    parent: str | None
    root_frame: str | None
    position: Vector3
    orientation: Quaternion
    joint: JointDescription
    geom: GeomDescription | None


@dataclass(frozen=True)
class ActuatorDescription:
    name: str
    joint: str
    gain: float
    bias: Vector3
    control_range: Range
    force_range: Range


@dataclass(frozen=True)
class ContactDescription:
    friction: float
    margin: float
    gap: float


@dataclass(frozen=True)
class SceneDescription:
    path: Path
    timestep: float
    gravity: Vector3
    hand_base_position: Vector3
    bodies: tuple[BodyDescription, ...]
    ground: GeomDescription
    contact: ContactDescription
    actuators: tuple[ActuatorDescription, ...]
    collision_pairs: tuple[tuple[str, str], ...]

    @property
    def body_by_name(self) -> dict[str, BodyDescription]:
        return {body.name: body for body in self.bodies}

    @property
    def geom_by_name(self) -> dict[str, GeomDescription]:
        geoms = {self.ground.name: self.ground}
        geoms.update({body.geom.name: body.geom for body in self.bodies if body.geom is not None})
        return geoms

    @property
    def body_by_geom(self) -> dict[str, BodyDescription]:
        return {body.geom.name: body for body in self.bodies if body.geom is not None}

    @property
    def actuator_by_joint(self) -> dict[str, ActuatorDescription]:
        return {actuator.joint: actuator for actuator in self.actuators}

    @property
    def hand_joint_names(self) -> tuple[str, ...]:
        return tuple(body.joint.name for body in self.bodies if body.joint.type == "hinge")

    @property
    def physical_hand_bodies(self) -> tuple[BodyDescription, ...]:
        return tuple(
            body for body in self.bodies if body.geom is not None and body.geom.type == "capsule"
        )

    @property
    def cube(self) -> BodyDescription:
        return self.body_by_name["cube"]


@dataclass(frozen=True)
class NanophysxBuildOptions:
    articulation_cfm_scale: float
    dynamic_friction: float
    restitution: float
    friction_combine_mode: Any
    restitution_combine_mode: Any
    maximum_contact_impulse: float
    joint_static_friction: float
    joint_dynamic_friction: float
    joint_viscous_friction: float
    maximum_joint_velocity: float


@dataclass
class NanophysxBuildResult:
    simulation: Any
    link_ids: dict[str, int]
    physical_link_ids: dict[str, int]


def _check_attributes(element: ET.Element, allowed: set[str]) -> None:
    unsupported = sorted(set(element.attrib) - allowed)
    if unsupported:
        names = ", ".join(unsupported)
        raise ValueError(f"unsupported <{element.tag}> attribute: {names}")


def _required(element: ET.Element, name: str) -> str:
    value = element.get(name)
    if value is None:
        raise ValueError(f"<{element.tag}> requires {name}")
    return value


def _numbers(value: str, count: int, label: str) -> tuple[float, ...]:
    parts = value.split()
    if len(parts) != count:
        raise ValueError(f"{label} must contain {count} numbers")
    numbers = tuple(float(part) for part in parts)
    if not all(math.isfinite(number) for number in numbers):
        raise ValueError(f"{label} must contain finite numbers")
    return numbers


def _positive(value: str, label: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise ValueError(f"{label} must be positive and finite")
    return number


def _nonnegative(value: str, label: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number < 0.0:
        raise ValueError(f"{label} must be nonnegative and finite")
    return number


def _true(element: ET.Element, name: str) -> None:
    if element.get(name) != "true":
        raise ValueError(f"<{element.tag}> {name} must be true")


def _read_root(path: Path) -> ET.Element:
    try:
        root = ET.parse(path).getroot()
    except (ET.ParseError, OSError) as error:
        raise ValueError(f"could not read MJCF file {path}: {error}") from error
    if root.tag != "mujoco":
        raise ValueError(f"MJCF file {path} must have a <mujoco> root")
    _check_attributes(root, {"model"})
    return root


def _sections(path: Path) -> list[ET.Element]:
    root = _read_root(path)
    sections: list[ET.Element] = []
    included_paths: set[Path] = set()
    for element in root:
        if element.tag != "include":
            sections.append(element)
            continue
        _check_attributes(element, {"file"})
        included_path = (path.parent / _required(element, "file")).resolve()
        if included_path in included_paths:
            raise ValueError(f"MJCF file is included more than once: {included_path}")
        included_paths.add(included_path)
        included_root = _read_root(included_path)
        if any(child.tag == "include" for child in included_root):
            raise ValueError("nested MJCF includes are outside the pinch-and-lift scope")
        sections.extend(list(included_root))
    return sections


def _parse_joint(element: ET.Element) -> JointDescription:
    if element.tag == "freejoint":
        _check_attributes(element, {"name"})
        return JointDescription(
            _required(element, "name"), "free", (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), None, 0.0
        )

    _check_attributes(element, {"name", "type", "pos", "axis", "limited", "range", "armature"})
    if element.get("type") != "hinge":
        raise ValueError("only hinge hand joints are supported")
    _true(element, "limited")
    position = _numbers(element.get("pos", "0 0 0"), 3, "joint pos")
    axis = _numbers(_required(element, "axis"), 3, "joint axis")
    axis_norm = math.sqrt(sum(component * component for component in axis))
    if axis_norm == 0.0:
        raise ValueError("joint axis must be nonzero")
    axis = tuple(component / axis_norm for component in axis)
    joint_range = _numbers(_required(element, "range"), 2, "joint range")
    if joint_range[0] > joint_range[1]:
        raise ValueError("joint range lower bound must not exceed its upper bound")
    armature = _nonnegative(element.get("armature", "0"), "joint armature")
    return JointDescription(
        _required(element, "name"),
        "hinge",
        position,
        axis,
        joint_range,
        armature,
    )


def _parse_geom(element: ET.Element) -> GeomDescription:
    _check_attributes(
        element,
        {
            "name",
            "type",
            "size",
            "mass",
            "contype",
            "conaffinity",
        },
    )
    geom_type = _required(element, "type")
    size_counts = {"plane": 3, "box": 3, "capsule": 2}
    if geom_type not in size_counts:
        raise ValueError(f"unsupported geom type: {geom_type}")
    size = _numbers(_required(element, "size"), size_counts[geom_type], "geom size")
    if any(number <= 0.0 for number in size):
        raise ValueError("geom size must be positive")
    mass = 0.0 if geom_type == "plane" else _positive(_required(element, "mass"), "geom mass")
    if element.get("contype", "0") != "0" or element.get("conaffinity", "0") != "0":
        raise ValueError("pinch-and-lift geoms must use explicit collision pairs")
    return GeomDescription(_required(element, "name"), geom_type, size, mass)


def _parse_body(
    element: ET.Element,
    parent: str | None,
    root_frame: str | None,
    bodies: list[BodyDescription],
) -> None:
    _check_attributes(element, {"name", "pos", "quat"})
    name = _required(element, "name")
    position = _numbers(element.get("pos", "0 0 0"), 3, "body pos")
    orientation = _numbers(element.get("quat", "1 0 0 0"), 4, "body quat")
    quaternion_norm = math.sqrt(sum(component * component for component in orientation))
    if quaternion_norm == 0.0:
        raise ValueError("body quaternion must be nonzero")
    orientation = tuple(component / quaternion_norm for component in orientation)
    if not np.allclose(orientation, (1.0, 0.0, 0.0, 0.0), atol=1e-15):
        raise ValueError("nonidentity body rotations are outside the current pinch-and-lift scope")

    joint_elements = [child for child in element if child.tag in {"joint", "freejoint"}]
    geom_elements = [child for child in element if child.tag == "geom"]
    unsupported = [
        child.tag for child in element if child.tag not in {"joint", "freejoint", "geom", "body"}
    ]
    if unsupported:
        raise ValueError(f"unsupported <body> child: {unsupported[0]}")
    if len(joint_elements) not in {1, 2} or len(geom_elements) > 1:
        raise ValueError("each pinch-and-lift body needs one or two joints and at most one geom")
    joints = tuple(_parse_joint(joint_element) for joint_element in joint_elements)
    geom = _parse_geom(geom_elements[0]) if geom_elements else None
    if joints[0].type == "free" and (len(joints) != 1 or geom is None or geom.type != "box"):
        raise ValueError("the free cube body must have one box geom")
    if joints[0].type == "hinge" and geom is not None and geom.type != "capsule":
        raise ValueError("physical hand bodies must use capsule geoms")
    if len(joints) == 2:
        virtual_names = {
            "index_mcp_abduction": "index_abduction_frame",
            "thumb_cmc_opposition": "thumb_opposition_frame",
        }
        first_joint, second_joint = joints
        if (
            parent is not None
            or root_frame != "hand_base"
            or geom is None
            or first_joint.type != "hinge"
            or second_joint.type != "hinge"
            or first_joint.position != second_joint.position
            or first_joint.name not in virtual_names
        ):
            raise ValueError("only the two current root joint pairs may share one MJCF body")
        virtual_position = tuple(
            position[index] + first_joint.position[index] for index in range(3)
        )
        virtual_joint = JointDescription(
            first_joint.name,
            first_joint.type,
            (0.0, 0.0, 0.0),
            first_joint.axis,
            first_joint.range,
            first_joint.armature,
        )
        virtual_name = virtual_names[first_joint.name]
        bodies.append(
            BodyDescription(
                virtual_name,
                None,
                root_frame,
                virtual_position,
                orientation,
                virtual_joint,
                None,
            )
        )
        body_position = tuple(-component for component in first_joint.position)
        bodies.append(
            BodyDescription(
                name,
                virtual_name,
                root_frame,
                body_position,
                orientation,
                second_joint,
                geom,
            )
        )
    else:
        bodies.append(
            BodyDescription(name, parent, root_frame, position, orientation, joints[0], geom)
        )
    for child in element:
        if child.tag == "body":
            _parse_body(child, name, root_frame, bodies)


def _parse_actuator(element: ET.Element) -> ActuatorDescription:
    _check_attributes(
        element,
        {
            "name",
            "joint",
            "gaintype",
            "biastype",
            "gainprm",
            "biasprm",
            "ctrllimited",
            "ctrlrange",
            "forcelimited",
            "forcerange",
        },
    )
    if element.tag != "general" or element.get("gaintype") != "fixed":
        raise ValueError("pinch-and-lift actuators must be fixed-gain general actuators")
    if element.get("biastype") != "affine":
        raise ValueError("pinch-and-lift actuator bias must be affine")
    _true(element, "ctrllimited")
    _true(element, "forcelimited")
    gain = _numbers(_required(element, "gainprm"), 1, "actuator gainprm")[0]
    bias = _numbers(_required(element, "biasprm"), 3, "actuator biasprm")
    control_range = _numbers(_required(element, "ctrlrange"), 2, "actuator ctrlrange")
    force_range = _numbers(_required(element, "forcerange"), 2, "actuator forcerange")
    return ActuatorDescription(
        _required(element, "name"),
        _required(element, "joint"),
        gain,
        bias,
        control_range,
        force_range,
    )


def _validate_scene(scene: SceneDescription) -> None:
    expected_joints = (
        "index_mcp_abduction",
        "index_mcp_flexion",
        "index_pip_flexion",
        "index_dip_flexion",
        "thumb_cmc_opposition",
        "thumb_cmc_flexion",
        "thumb_mcp_flexion",
        "thumb_ip_flexion",
    )
    names = [body.name for body in scene.bodies]
    joint_names = [body.joint.name for body in scene.bodies]
    geom_names = list(scene.geom_by_name)
    actuator_names = [actuator.name for actuator in scene.actuators]
    for label, values in (
        ("body", names),
        ("joint", joint_names),
        ("geom", geom_names),
        ("actuator", actuator_names),
    ):
        if len(values) != len(set(values)):
            raise ValueError(f"{label} names must be unique")
    if scene.hand_joint_names != expected_joints:
        raise ValueError("hand joints must use the current eight-joint order")
    if len(scene.bodies) != 9 or len(scene.physical_hand_bodies) != 6:
        raise ValueError("the scene must contain eight hand bodies and one cube")
    if any(body.root_frame != "hand_base" for body in scene.bodies if body.joint.type == "hinge"):
        raise ValueError("all hand bodies must be inside the hand_base frame")
    free_bodies = [body for body in scene.bodies if body.joint.type == "free"]
    if len(free_bodies) != 1 or free_bodies[0].name != "cube" or free_bodies[0].parent is not None:
        raise ValueError("the scene must contain one world-root free body named cube")
    if (
        len(scene.actuators) != 8
        or tuple(actuator.joint for actuator in scene.actuators) != expected_joints
    ):
        raise ValueError("the scene must contain one ordered actuator per hand joint")
    joint_by_name = {body.joint.name: body.joint for body in scene.bodies}
    for actuator in scene.actuators:
        joint = joint_by_name[actuator.joint]
        if actuator.control_range != joint.range:
            raise ValueError(f"actuator {actuator.name} control range must match its joint")
        if actuator.bias != (0.0, -actuator.gain, -2.5):
            raise ValueError(f"actuator {actuator.name} must use the current PD bias")
        if actuator.force_range != (-2.0, 2.0):
            raise ValueError(f"actuator {actuator.name} must use the current force range")
    if len(scene.collision_pairs) != 22:
        raise ValueError("the pinch-and-lift scene must contain 22 collision pairs")
    known_geoms = set(scene.geom_by_name)
    seen_pairs: set[tuple[str, str]] = set()
    for geom_a, geom_b in scene.collision_pairs:
        if geom_a not in known_geoms or geom_b not in known_geoms or geom_a == geom_b:
            raise ValueError("collision pairs must name two different known geoms")
        canonical = tuple(sorted((geom_a, geom_b)))
        if canonical in seen_pairs:
            raise ValueError("collision pairs cannot contain reversed or repeated duplicates")
        seen_pairs.add(canonical)


@cache
def _load_mjcf(resolved_path: str) -> SceneDescription:
    path = Path(resolved_path)
    bodies: list[BodyDescription] = []
    actuators: list[ActuatorDescription] = []
    collision_pairs: list[tuple[str, str]] = []
    ground: GeomDescription | None = None
    contact_parameters: ContactDescription | None = None
    timestep: float | None = None
    gravity: Vector3 | None = None
    hand_base_position: Vector3 | None = None

    for section in _sections(path):
        if section.tag == "compiler":
            _check_attributes(section, {"angle"})
            if section.get("angle") != "radian":
                raise ValueError("the pinch-and-lift MJCF compiler angle must be radian")
        elif section.tag == "option":
            _check_attributes(section, {"timestep", "gravity"})
            if timestep is not None:
                raise ValueError("the composed MJCF scene must contain one <option>")
            timestep = _positive(_required(section, "timestep"), "option timestep")
            gravity = _numbers(_required(section, "gravity"), 3, "option gravity")
        elif section.tag == "default":
            _check_attributes(section, set())
            if contact_parameters is not None or len(section) != 1 or section[0].tag != "pair":
                raise ValueError("the scene supports one unnamed contact pair default")
            pair_default = section[0]
            _check_attributes(pair_default, {"friction", "margin", "gap"})
            friction = _numbers(_required(pair_default, "friction"), 5, "default pair friction")
            if friction[0] != friction[1] or friction[2:] != (0.0, 0.0, 0.0):
                raise ValueError("only isotropic sliding friction is supported")
            margin = _nonnegative(_required(pair_default, "margin"), "default pair margin")
            gap = _nonnegative(_required(pair_default, "gap"), "default pair gap")
            if gap != 0.0:
                raise ValueError("only zero contact gap is supported")
            contact_parameters = ContactDescription(friction[0], margin, gap)
        elif section.tag == "worldbody":
            _check_attributes(section, set())
            for child in section:
                if child.tag == "body":
                    _parse_body(child, None, None, bodies)
                elif child.tag == "frame":
                    _check_attributes(child, {"name", "pos", "quat"})
                    if _required(child, "name") != "hand_base" or hand_base_position is not None:
                        raise ValueError("worldbody must contain one frame named hand_base")
                    frame_orientation = _numbers(child.get("quat", "1 0 0 0"), 4, "hand base quat")
                    if frame_orientation != (1.0, 0.0, 0.0, 0.0):
                        raise ValueError("the hand_base frame must have identity orientation")
                    hand_base_position = _numbers(child.get("pos", "0 0 0"), 3, "hand base pos")
                    if not all(grandchild.tag == "body" for grandchild in child):
                        raise ValueError("hand_base may contain only hand bodies")
                    for grandchild in child:
                        _parse_body(grandchild, None, "hand_base", bodies)
                elif child.tag == "geom":
                    parsed_ground = _parse_geom(child)
                    if parsed_ground.type != "plane" or ground is not None:
                        raise ValueError("worldbody must contain exactly one plane geom")
                    ground = parsed_ground
                else:
                    raise ValueError(f"unsupported <worldbody> child: {child.tag}")
        elif section.tag == "actuator":
            _check_attributes(section, set())
            actuators.extend(_parse_actuator(child) for child in section)
        elif section.tag == "contact":
            _check_attributes(section, set())
            for child in section:
                if child.tag != "pair":
                    raise ValueError(f"unsupported <contact> child: {child.tag}")
                _check_attributes(child, {"name", "geom1", "geom2"})
                collision_pairs.append((_required(child, "geom1"), _required(child, "geom2")))
        else:
            raise ValueError(f"unsupported MJCF section: {section.tag}")

    if (
        timestep is None
        or gravity is None
        or hand_base_position is None
        or ground is None
        or contact_parameters is None
    ):
        raise ValueError(
            "the scene needs options, a hand base, a ground plane, and contact defaults"
        )
    scene = SceneDescription(
        path,
        timestep,
        gravity,
        hand_base_position,
        tuple(bodies),
        ground,
        contact_parameters,
        tuple(actuators),
        tuple(collision_pairs),
    )
    _validate_scene(scene)
    return scene


def load_mjcf(path: str | Path) -> SceneDescription:
    return _load_mjcf(str(Path(path).resolve()))


def _array(values: tuple[float, ...], dtype: type[np.floating]) -> np.ndarray:
    return np.asarray(values, dtype=dtype)


def _nanophysx_body_properties(
    geom: GeomDescription, contact: ContactDescription, ns: Any, options: Any
):
    if geom.type == "box":
        properties = ns.make_box_body_properties(geom.mass, _array(geom.size, np.float32))
    else:
        properties = ns.make_capsule_body_properties(geom.mass, geom.size[1], geom.size[0])
    # For the fixed zero-gap scene, MJCF margin maps to contact offset and -gap maps to rest offset.
    properties.contact_offset = contact.margin
    properties.rest_offset = -contact.gap
    properties.material.static_friction = contact.friction
    properties.material.dynamic_friction = options.dynamic_friction
    properties.material.restitution = options.restitution
    properties.material.friction_combine_mode = options.friction_combine_mode
    properties.material.restitution_combine_mode = options.restitution_combine_mode
    properties.max_contact_impulse = options.maximum_contact_impulse
    return properties


def build_nanophysx_scene(
    scene: SceneDescription,
    ns: Any,
    settings: Any,
    options: NanophysxBuildOptions,
) -> NanophysxBuildResult:
    settings.physics_dt = scene.timestep
    settings.gravity = _array(scene.gravity, np.float32)
    settings.ground_normal = np.asarray((0.0, 0.0, 1.0), dtype=np.float32)
    settings.ground_offset = 0.0
    settings.ground_material.static_friction = scene.contact.friction
    settings.ground_material.dynamic_friction = options.dynamic_friction
    settings.ground_material.restitution = options.restitution
    settings.ground_material.friction_combine_mode = options.friction_combine_mode
    settings.ground_material.restitution_combine_mode = options.restitution_combine_mode

    articulation = ns.Articulation()
    articulation.cfm_scale = options.articulation_cfm_scale
    link_ids: dict[str, int] = {}
    actuator_by_joint = scene.actuator_by_joint
    for body in scene.bodies:
        if body.joint.type != "hinge":
            continue
        parent_link = -1 if body.parent is None else link_ids[body.parent]
        p_pc = _array(body.position, np.float32)
        p_cj = _array(body.joint.position, np.float32)
        parent_to_joint = p_pc + p_cj
        joint = ns.make_revolute_joint(_array(body.joint.axis, np.float32), parent_to_joint, -p_cj)
        actuator = actuator_by_joint[body.joint.name]
        joint.limit_lower, joint.limit_upper = body.joint.range
        joint.kp = actuator.gain
        joint.kd = -actuator.bias[2]
        joint.drive_max_force = actuator.force_range[1]
        joint.max_joint_velocity = options.maximum_joint_velocity
        joint.static_friction_effort = options.joint_static_friction
        joint.dynamic_friction_effort = options.joint_dynamic_friction
        joint.viscous_friction_coefficient = options.joint_viscous_friction
        joint.armature = body.joint.armature
        joint.limits_enabled = True
        joint.motor_enabled = True
        if body.geom is None:
            link_id = articulation.add_virtual_link(parent_link, joint)
        else:
            properties = _nanophysx_body_properties(body.geom, scene.contact, ns, options)
            link_id = articulation.add_link(parent_link, properties, joint)
        link_ids[body.name] = link_id

    body_by_geom = scene.body_by_geom
    self_collision_count = 0
    for geom_a, geom_b in scene.collision_pairs:
        body_a = body_by_geom.get(geom_a)
        body_b = body_by_geom.get(geom_b)
        if body_a is None or body_b is None or "cube" in {body_a.name, body_b.name}:
            continue
        articulation.add_self_collision_pair(link_ids[body_a.name], link_ids[body_b.name])
        self_collision_count += 1
    if self_collision_count != 9:
        raise ValueError("nanophysx scene needs nine hand self-collision pairs")

    zero = np.zeros(len(scene.hand_joint_names), dtype=np.float32)
    articulation.set_base_pose(
        _array(scene.hand_base_position, np.float32),
        np.asarray((1.0, 0.0, 0.0, 0.0), dtype=np.float32),
    )
    articulation.set_joint_state(zero, zero)
    articulation.set_joint_position_targets(zero)

    cube = scene.cube
    cube_properties = _nanophysx_body_properties(cube.geom, scene.contact, ns, options)
    rigid_body = ns.RigidBody(cube_properties)
    rigid_body.set_state(
        _array(cube.position, np.float32),
        _array(cube.orientation, np.float32),
        np.zeros(3, dtype=np.float32),
        np.zeros(3, dtype=np.float32),
    )
    simulation = ns.Simulation(articulation, rigid_body, settings)
    physical_link_ids = {body.name: link_ids[body.name] for body in scene.physical_hand_bodies}
    return NanophysxBuildResult(simulation, link_ids, physical_link_ids)
