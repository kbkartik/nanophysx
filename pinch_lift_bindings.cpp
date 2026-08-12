#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <array>
#include <string>
#include <vector>

#include "pinch_lift_core.h"

namespace py = pybind11;

py::array_t<float> arrayFromEigenVector(const Eigen::VectorXf& values) {
	py::array_t<float> array(values.size());
	std::copy(values.data(), values.data() + values.size(), array.mutable_data());
	return array;
}

template <std::size_t Size>
py::array_t<float> arrayFromStdArray(const std::array<float, Size>& values) {
	py::array_t<float> array(Size);
	std::copy(values.begin(), values.end(), array.mutable_data());
	return array;
}

py::array_t<float> arrayFromVec3(const Vec3& value) {
	py::array_t<float> array(3);
	std::copy(value.data(), value.data() + 3, array.mutable_data());
	return array;
}

py::array_t<float> arrayFromQuat(const Quat& value) {
	py::array_t<float> array(4);
	float* data = array.mutable_data();
	data[0] = value.w();
	data[1] = value.x();
	data[2] = value.y();
	data[3] = value.z();
	return array;
}

template <typename Value>
py::array_t<float> activeDofPropertyArray(
	const NanoPinchLiftCore& core, Value ActiveDofProperties::* member) {
	const std::vector<ActiveDofProperties> properties = activeDofProperties(core.hand);
	py::array_t<float> array(properties.size());
	float* data = array.mutable_data();
	for (int i = 0; i < static_cast<int>(properties.size()); ++i) {
		data[i] = properties[i].*member;
	}
	return array;
}

template <typename Value>
py::array_t<bool> activeDofFlagArray(
	const NanoPinchLiftCore& core, Value ActiveDofProperties::* member) {
	const std::vector<ActiveDofProperties> properties = activeDofProperties(core.hand);
	py::array_t<bool> array(properties.size());
	bool* data = array.mutable_data();
	for (int i = 0; i < static_cast<int>(properties.size()); ++i) {
		data[i] = properties[i].*member;
	}
	return array;
}

py::list dofNames() {
	py::list names;
	for (const char* name : HAND_DOF_NAMES) {
		names.append(name);
	}
	return names;
}

Vec3 linkPointWorld(const Articulation& hand, int linkId, const Vec3& pointLocal) {
	const Link& link = hand.links[linkId];
	return link.poseWorld.p + rotate(link.poseWorld.q, pointLocal);
}

py::dict readPhysicalState(const NanoPinchLiftCore& core) {
	const ActiveJointState joints = activeJointState(core.hand);
	py::dict state;
	state["joint_positions"] = arrayFromEigenVector(joints.positions);
	state["joint_velocities"] = arrayFromEigenVector(joints.velocities);
	state["cube_position"] = arrayFromVec3(core.cube.position);
	state["cube_orientation"] = arrayFromQuat(core.cube.orientation);
	state["cube_linear_velocity"] = arrayFromVec3(core.cube.linearVelocity);
	state["cube_angular_velocity"] = arrayFromVec3(core.cube.angularVelocity);
	state["index_tip_position"] = arrayFromVec3(
		linkPointWorld(core.hand, HAND_INDEX_DISTAL_LINK, HAND_INDEX_TIP_LOCAL_POINT));
	state["thumb_tip_position"] = arrayFromVec3(
		linkPointWorld(core.hand, HAND_THUMB_DISTAL_LINK, HAND_THUMB_TIP_LOCAL_POINT));
	return state;
}

py::dict readVisualizationState(const NanoPinchLiftCore& core) {
	const ActiveJointState joints = activeJointState(core.hand);
	py::array_t<float> linkPositions({HandPhysicalLinkCount, 3});
	py::array_t<float> linkOrientations({HandPhysicalLinkCount, 4});
	py::array_t<float> linkHalfExtents({HandPhysicalLinkCount, 3});
	float* positions = linkPositions.mutable_data();
	float* orientations = linkOrientations.mutable_data();
	float* halfExtents = linkHalfExtents.mutable_data();
	int physicalLink = 0;
	for (const Link& link : core.hand.links) {
		if (link.isVirtual) {
			continue;
		}
		const ConvexShape& shape = link.properties.collisionShape;
		positions[3 * physicalLink] = link.poseWorld.p.x();
		positions[3 * physicalLink + 1] = link.poseWorld.p.y();
		positions[3 * physicalLink + 2] = link.poseWorld.p.z();
		orientations[4 * physicalLink] = link.poseWorld.q.w();
		orientations[4 * physicalLink + 1] = link.poseWorld.q.x();
		orientations[4 * physicalLink + 2] = link.poseWorld.q.y();
		orientations[4 * physicalLink + 3] = link.poseWorld.q.z();
		halfExtents[3 * physicalLink] = shape.margin;
		halfExtents[3 * physicalLink + 1] = shape.margin;
		halfExtents[3 * physicalLink + 2] = shape.halfLength + shape.margin;
		++physicalLink;
	}

	py::dict state;
	state["joint_positions"] = arrayFromEigenVector(joints.positions);
	state["link_positions"] = linkPositions;
	state["link_orientations"] = linkOrientations;
	state["link_half_extents"] = linkHalfExtents;
	state["cube_position"] = arrayFromVec3(core.cube.position);
	state["cube_orientation"] = arrayFromQuat(core.cube.orientation);
	state["cube_half_extents"] = arrayFromVec3(core.cube.properties.collisionShape.halfExtents);
	return state;
}

const char* materialCombineModeName(MaterialCombineMode mode) {
	switch (mode) {
		case MaterialCombineMode::Average:
			return "average";
		case MaterialCombineMode::Minimum:
			return "minimum";
		case MaterialCombineMode::Multiply:
			return "multiply";
		case MaterialCombineMode::Maximum:
			return "maximum";
	}
	return "unknown";
}

py::dict contactMaterialSettings(const ContactMaterial& material) {
	py::dict result;
	result["static_friction"] = material.staticFriction;
	result["dynamic_friction"] = material.dynamicFriction;
	result["restitution"] = material.restitution;
	result["friction_combine_mode"] = materialCombineModeName(material.frictionCombineMode);
	result["restitution_combine_mode"] = materialCombineModeName(material.restitutionCombineMode);
	return result;
}

py::dict shapeContactProperties(const ConvexShape& shape) {
	py::dict result;
	result["material"] = contactMaterialSettings(shape.material);
	result["contact_offset"] = shape.contactOffset;
	result["rest_offset"] = shape.restOffset;
	return result;
}

py::dict readModelAndSettings(const NanoPinchLiftCore& core) {
	py::dict model;
	model["dof_count"] = activeDofCount(core.hand);
	model["dof_names"] = dofNames();
	model["position_lower"] = activeDofPropertyArray(core, &ActiveDofProperties::positionLower);
	model["position_upper"] = activeDofPropertyArray(core, &ActiveDofProperties::positionUpper);
	model["maximum_velocity"] = activeDofPropertyArray(core, &ActiveDofProperties::maximumVelocity);
	model["drive_stiffness"] = activeDofPropertyArray(core, &ActiveDofProperties::driveStiffness);
	model["drive_damping"] = activeDofPropertyArray(core, &ActiveDofProperties::driveDamping);
	model["maximum_drive_effort"] =
		activeDofPropertyArray(core, &ActiveDofProperties::maximumDriveEffort);
	model["position_limit_enabled"] =
		activeDofFlagArray(core, &ActiveDofProperties::positionLimitEnabled);
	model["motor_enabled"] = activeDofFlagArray(core, &ActiveDofProperties::motorEnabled);
	model["default_joint_positions"] = arrayFromStdArray(HAND_DEFAULT_JOINT_POSITIONS);
	model["base_position"] = arrayFromVec3(core.hand.basePoseWorld.p);
	model["base_orientation"] = arrayFromQuat(core.hand.basePoseWorld.q);
	model["cube_mass"] = core.cube.properties.mass;
	model["cube_half_extents"] = arrayFromVec3(core.cube.properties.collisionShape.halfExtents);
	model["cube_nominal_position"] = arrayFromVec3(
		Vec3(CUBE_NOMINAL_POSITION_X, CUBE_NOMINAL_POSITION_Y, CUBE_NOMINAL_POSITION_Z));

	py::list handLinkContactProperties;
	for (int linkId = 0; linkId < core.hand.linkCount(); ++linkId) {
		const Link& link = core.hand.links[linkId];
		if (link.isVirtual) {
			continue;
		}
		py::dict properties;
		properties["link_id"] = linkId;
		properties["shape"] = shapeContactProperties(link.properties.collisionShape);
		properties["maximum_contact_impulse"] = link.properties.maxContactImpulse;
		handLinkContactProperties.append(properties);
	}
	model["hand_link_contact_properties"] = handLinkContactProperties;

	py::dict cubeContactProperties;
	cubeContactProperties["shape"] = shapeContactProperties(core.cube.properties.collisionShape);
	cubeContactProperties["maximum_contact_impulse"] = core.cube.properties.maxContactImpulse;
	model["cube_contact_properties"] = cubeContactProperties;

	const SimulationSettings& settings = core.settings;
	py::dict solver;
	solver["position_iterations"] = settings.pgs.positionIterations;
	solver["velocity_iterations"] = settings.pgs.velocityIterations;
	solver["contact_baumgarte"] = settings.pgs.contactBaumgarte;
	solver["contact_penetration_slop"] = settings.pgs.contactPenetrationSlop;
	solver["restitution_velocity_threshold"] = settings.pgs.restitutionVelocityThreshold;
	solver["maximum_depenetration_velocity"] = settings.pgs.maximumDepenetrationVelocity;
	solver["joint_limit_erp"] = settings.pgs.jointLimitErp;

	py::dict manifold;
	manifold["match_distance"] = settings.contactManifold.matchDistance;
	manifold["breaking_threshold"] = settings.contactManifold.breakingThreshold;
	manifold["minimum_normal_dot"] = settings.contactManifold.minNormalDot;
	manifold["minimum_friction_patch_normal_dot"] =
		settings.contactManifold.minFrictionPatchNormalDot;
	manifold["warm_start_factor"] = settings.contactManifold.warmStartFactor;
	manifold["friction_anchor_bias_factor"] = settings.contactManifold.frictionAnchorBiasFactor;
	manifold["maximum_points_per_manifold"] = settings.contactManifold.maxPointsPerManifold;

	py::dict simulation;
	simulation["physics_dt"] = settings.physicsDt;
	simulation["environment_decimation"] = settings.environmentDecimation;
	simulation["environment_dt"] = settings.environmentDt();
	simulation["gravity"] = arrayFromVec3(settings.gravity);
	simulation["rigid_body_momentum_damping_rate"] = settings.rigidBodyMomentumDampingRate;
	simulation["solver"] = solver;
	simulation["contact_manifold"] = manifold;
	simulation["ground_contact_material"] = contactMaterialSettings(settings.groundMaterial);

	py::dict result;
	result["model"] = model;
	result["simulation"] = simulation;
	return result;
}

py::dict readStepResult(const NanoPinchLiftCore& core) {
	const PinchLiftStepResult& result = core.readStepResult();
	py::dict values;
	values["index_normal_impulse"] = result.indexNormalImpulse;
	values["index_contact_point_cube_local"] = arrayFromVec3(result.indexContactPointCubeLocal);
	values["thumb_normal_impulse"] = result.thumbNormalImpulse;
	values["thumb_contact_point_cube_local"] = arrayFromVec3(result.thumbContactPointCubeLocal);
	values["simultaneous_contact"] = result.simultaneousContact;
	values["drive_impulses"] = arrayFromEigenVector(result.driveImpulses);
	values["mean_squared_normalized_drive_effort"] =
		arrayFromEigenVector(result.meanSquaredNormalizedDriveEffort);
	values["physics_substeps"] = result.physicsSubsteps;
	values["failure_reason"] = static_cast<int>(result.failureReason);
	return values;
}

Eigen::VectorXf checkedFloatVector(
	const py::array& array, int expectedSize, const char* argumentName) {
	if (!py::isinstance<py::array_t<float>>(array)) {
		throw py::value_error(std::string(argumentName) + " must have dtype float32");
	}
	if ((array.flags() & py::array::c_style) == 0) {
		throw py::value_error(std::string(argumentName) + " must be contiguous");
	}
	if (array.ndim() != 1 || array.shape(0) != expectedSize) {
		throw py::value_error(
			std::string(argumentName) + " must have shape (" + std::to_string(expectedSize) + ",)");
	}

	const float* data = static_cast<const float*>(array.data());
	const Eigen::Map<const Eigen::VectorXf> values(data, expectedSize);
	if (!values.allFinite()) {
		throw py::value_error(std::string(argumentName) + " must contain only finite values");
	}
	return values;
}

void controlStepFromPython(
	NanoPinchLiftCore& core, const py::array& targetPositions, const py::array& targetVelocities) {
	const int dofCount = activeDofCount(core.hand);
	const Eigen::VectorXf positions =
		checkedFloatVector(targetPositions, dofCount, "target_positions");
	const Eigen::VectorXf velocities =
		checkedFloatVector(targetVelocities, dofCount, "target_velocities");
	py::gil_scoped_release release;
	core.controlStep(positions, velocities);
}

PYBIND11_MODULE(_nano_pinch_lift, module) {
	module.doc() = "NanoSim pinch and lift physics binding";
	module.attr("__version__") = NANOSIM_PINCH_LIFT_VERSION;
	module.attr("pybind11_version") =
		PYBIND11_TOSTRING(PYBIND11_VERSION_MAJOR) "." PYBIND11_TOSTRING(
			PYBIND11_VERSION_MINOR) "." PYBIND11_TOSTRING(PYBIND11_VERSION_PATCH);

	py::class_<NanoPinchLiftCore>(module, "NanoPinchLiftCore")
		.def(py::init<>())
		.def("reset", &NanoPinchLiftCore::reset)
		.def("control_step",
			&controlStepFromPython,
			py::arg("target_positions"),
			py::arg("target_velocities"))
		.def("read_physical_state", &readPhysicalState)
		.def("read_visualization_state", &readVisualizationState)
		.def("read_step_result", &readStepResult)
		.def_property_readonly("model_and_settings", &readModelAndSettings);
}
