"""Validate the fixed pinch-and-lift MJCF scene for nanophysx.

This is deliberately not a general MJCF loader. In tasks/pinch_lift_models, pinch_lift.xml
defines the ground plane and includes hand.xml and cube.xml.

The loader retains the scene topology, joint ranges, and collision pairs. The task's YAML
configuration supplies physical properties and initial poses.

Frames are right-handed with z up and use meters, kilograms, seconds, and radians. Quaternions are
written as (w, x, y, z) and rotate child-frame components into the parent frame. A body position is
the child origin in its parent frame. A joint position is the anchor from the child origin in the
child frame, and a joint axis is also child-local. Body, center-of-mass, inertia, and centered-geom
frames coincide. Capsules use local z and specify radius plus cylinder half-length. Boxes specify half
extents. MJCF permits the two root joints on one massive body. This loader expands the first
joint into the virtual link required by sim's one-joint-per-body backend API.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class GeomDescription:
    name: str
    type: str


@dataclass(frozen=True)
class JointDescription:
    name: str
    type: str
    range: tuple[float, float] | None


@dataclass(frozen=True)
class BodyDescription:
    name: str
    parent: str | None
    joint: JointDescription
    geom: GeomDescription | None


@dataclass(frozen=True)
class SceneDescription:
    bodies: tuple[BodyDescription, ...]
    ground: GeomDescription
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


def _parse_joint(element):
    if element.tag == "freejoint":
        _check_attributes(element, {"name"})
        return JointDescription(_required(element, "name"), "free", None), None

    _check_attributes(element, {"name", "type", "pos", "axis", "limited", "range", "armature"})
    if element.get("type") != "hinge":
        raise ValueError("only hinge hand joints are supported")
    _true(element, "limited")
    position = _numbers(element.get("pos", "0 0 0"), 3, "joint pos")
    axis = _numbers(_required(element, "axis"), 3, "joint axis")
    axis_norm = math.sqrt(sum(component * component for component in axis))
    if axis_norm == 0.0:
        raise ValueError("joint axis must be nonzero")
    joint_range = _numbers(_required(element, "range"), 2, "joint range")
    if joint_range[0] > joint_range[1]:
        raise ValueError("joint range lower bound must not exceed its upper bound")
    _nonnegative(element.get("armature", "0"), "joint armature")
    return JointDescription(_required(element, "name"), "hinge", joint_range), position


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
    if geom_type != "plane":
        _positive(_required(element, "mass"), "geom mass")
    if element.get("contype", "0") != "0" or element.get("conaffinity", "0") != "0":
        raise ValueError("pinch-and-lift geoms must use explicit collision pairs")
    return GeomDescription(_required(element, "name"), geom_type)


def _parse_body(element, parent, root_frame, bodies):
    _check_attributes(element, {"name", "pos", "quat"})
    name = _required(element, "name")
    _numbers(element.get("pos", "0 0 0"), 3, "body pos")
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
    joint, position = _parse_joint(joint_elements[0])
    geom = _parse_geom(geom_elements[0]) if geom_elements else None
    if joint.type == "free" and (len(joint_elements) != 1 or geom is None or geom.type != "box"):
        raise ValueError("the free cube body must have one box geom")
    if joint.type == "hinge" and root_frame != "hand_base":
        raise ValueError("all hand bodies must be inside the hand_base frame")
    if joint.type == "hinge" and geom is not None and geom.type != "capsule":
        raise ValueError("physical hand bodies must use capsule geoms")
    if len(joint_elements) == 2:
        virtual_names = {
            "index_mcp_abduction": "index_abduction_frame",
            "thumb_cmc_opposition": "thumb_opposition_frame",
        }
        second_joint, second_position = _parse_joint(joint_elements[1])
        if (
            parent is not None
            or geom is None
            or second_joint.type != "hinge"
            or position != second_position
            or joint.name not in virtual_names
        ):
            raise ValueError("only the two current root joint pairs may share one MJCF body")
        parent = virtual_names[joint.name]
        bodies.append(BodyDescription(parent, None, joint, None))
        joint = second_joint
    bodies.append(BodyDescription(name, parent, joint, geom))
    for child in element:
        if child.tag == "body":
            _parse_body(child, name, root_frame, bodies)


def _parse_actuator(element):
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
    name = _required(element, "name")
    if bias != (0.0, -gain, -2.5):
        raise ValueError(f"actuator {name} must use the current PD bias")
    if force_range != (-2.0, 2.0):
        raise ValueError(f"actuator {name} must use the current force range")
    return name, _required(element, "joint"), control_range


def _validate_scene(scene, actuators):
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
    geom_names = [scene.ground.name] + [
        body.geom.name for body in scene.bodies if body.geom is not None
    ]
    actuator_names = [name for name, _, _ in actuators]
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
    free_bodies = [body for body in scene.bodies if body.joint.type == "free"]
    if len(free_bodies) != 1 or free_bodies[0].name != "cube" or free_bodies[0].parent is not None:
        raise ValueError("the scene must contain one world-root free body named cube")
    if tuple(joint for _, joint, _ in actuators) != expected_joints:
        raise ValueError("the scene must contain one ordered actuator per hand joint")
    joint_ranges = {body.joint.name: body.joint.range for body in scene.bodies}
    for name, joint, control_range in actuators:
        if control_range != joint_ranges[joint]:
            raise ValueError(f"actuator {name} control range must match its joint")
    if len(scene.collision_pairs) != 22:
        raise ValueError("the pinch-and-lift scene must contain 22 collision pairs")
    known_geoms = set(geom_names)
    seen_pairs: set[tuple[str, str]] = set()
    for geom_a, geom_b in scene.collision_pairs:
        if geom_a not in known_geoms or geom_b not in known_geoms or geom_a == geom_b:
            raise ValueError("collision pairs must name two different known geoms")
        canonical = tuple(sorted((geom_a, geom_b)))
        if canonical in seen_pairs:
            raise ValueError("collision pairs cannot contain reversed or repeated duplicates")
        seen_pairs.add(canonical)


@cache
def _load_mjcf(path):
    bodies, actuators, collision_pairs = [], [], []
    ground = None
    has_options = has_contact_defaults = has_hand_base = False

    for section in _sections(path):
        if section.tag == "compiler":
            _check_attributes(section, {"angle"})
            if section.get("angle") != "radian":
                raise ValueError("the pinch-and-lift MJCF compiler angle must be radian")
        elif section.tag == "option":
            _check_attributes(section, {"timestep", "gravity"})
            if has_options:
                raise ValueError("the composed MJCF scene must contain one <option>")
            _positive(_required(section, "timestep"), "option timestep")
            _numbers(_required(section, "gravity"), 3, "option gravity")
            has_options = True
        elif section.tag == "default":
            _check_attributes(section, set())
            if has_contact_defaults or len(section) != 1 or section[0].tag != "pair":
                raise ValueError("the scene supports one unnamed contact pair default")
            pair_default = section[0]
            _check_attributes(pair_default, {"friction", "margin", "gap"})
            friction = _numbers(_required(pair_default, "friction"), 5, "default pair friction")
            if friction[0] != friction[1] or friction[2:] != (0.0, 0.0, 0.0):
                raise ValueError("only isotropic sliding friction is supported")
            _nonnegative(_required(pair_default, "margin"), "default pair margin")
            gap = _nonnegative(_required(pair_default, "gap"), "default pair gap")
            if gap != 0.0:
                raise ValueError("only zero contact gap is supported")
            has_contact_defaults = True
        elif section.tag == "worldbody":
            _check_attributes(section, set())
            for child in section:
                if child.tag == "body":
                    _parse_body(child, None, None, bodies)
                elif child.tag == "frame":
                    _check_attributes(child, {"name", "pos", "quat"})
                    if _required(child, "name") != "hand_base" or has_hand_base:
                        raise ValueError("worldbody must contain one frame named hand_base")
                    frame_orientation = _numbers(child.get("quat", "1 0 0 0"), 4, "hand base quat")
                    if frame_orientation != (1.0, 0.0, 0.0, 0.0):
                        raise ValueError("the hand_base frame must have identity orientation")
                    _numbers(child.get("pos", "0 0 0"), 3, "hand base pos")
                    has_hand_base = True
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

    if not (has_options and has_hand_base and has_contact_defaults) or ground is None:
        raise ValueError(
            "the scene needs options, a hand base, a ground plane, and contact defaults"
        )
    scene = SceneDescription(tuple(bodies), ground, tuple(collision_pairs))
    _validate_scene(scene, actuators)
    return scene


def load_mjcf(path: str | Path) -> SceneDescription:
    return _load_mjcf(Path(path).resolve())
