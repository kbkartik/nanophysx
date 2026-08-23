#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <string>

#include "pinch_lift_core.h"

namespace py = pybind11;

py::array_t<float> arrayFromEigenVector(const Eigen::VectorXf& values) {
	py::array_t<float> array(values.size());
	std::copy(values.data(), values.data() + values.size(), array.mutable_data());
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

py::array_t<float> fingertipNormalForces(const NanoPinchLiftCore& core) {
	py::array_t<float> values({FINGERTIP_CONTACT_SENSOR_COUNT, 3});
	float* data = values.mutable_data();
	for (int sensorIndex = 0; sensorIndex < FINGERTIP_CONTACT_SENSOR_COUNT; ++sensorIndex) {
		const Vec3& force = core.contactSensors[sensorIndex].normalForceWorld;
		std::copy(force.data(), force.data() + 3, data + 3 * sensorIndex);
	}
	return values;
}

py::array_t<float> fingertipContactPositions(const NanoPinchLiftCore& core) {
	py::array_t<float> values({FINGERTIP_CONTACT_SENSOR_COUNT, CONTACT_SENSOR_POINT_CAPACITY, 3});
	float* data = values.mutable_data();
	for (int sensorIndex = 0; sensorIndex < FINGERTIP_CONTACT_SENSOR_COUNT; ++sensorIndex) {
		for (int pointIndex = 0; pointIndex < CONTACT_SENSOR_POINT_CAPACITY; ++pointIndex) {
			const Vec3& position =
				core.contactSensors[sensorIndex].contactPositionsWorld[pointIndex];
			const int offset = 3 * (sensorIndex * CONTACT_SENSOR_POINT_CAPACITY + pointIndex);
			std::copy(position.data(), position.data() + 3, data + offset);
		}
	}
	return values;
}

py::list dofNames() {
	py::list names;
	for (const char* name : HAND_DOF_NAMES) {
		names.append(name);
	}
	return names;
}

py::list handPhysicalLinkIds() {
	py::list linkIds;
	for (int linkId : HAND_INDEX_PHYSICAL_LINKS) {
		linkIds.append(linkId);
	}
	for (int linkId : HAND_THUMB_PHYSICAL_LINKS) {
		linkIds.append(linkId);
	}
	return linkIds;
}

py::array_t<float> handLinkHalfExtents() {
	const std::array<Vec3, HandPhysicalLinkCount> halfExtents = {
		Vec3(INDEX_PROXIMAL_HALF_WIDTH, INDEX_PROXIMAL_HALF_WIDTH, 0.5f * INDEX_PROXIMAL_LENGTH),
		Vec3(INDEX_MIDDLE_HALF_WIDTH, INDEX_MIDDLE_HALF_WIDTH, 0.5f * INDEX_MIDDLE_LENGTH),
		Vec3(INDEX_DISTAL_HALF_WIDTH, INDEX_DISTAL_HALF_WIDTH, 0.5f * INDEX_DISTAL_LENGTH),
		Vec3(THUMB_METACARPAL_HALF_WIDTH,
			THUMB_METACARPAL_HALF_WIDTH,
			0.5f * THUMB_METACARPAL_LENGTH),
		Vec3(THUMB_PROXIMAL_HALF_WIDTH, THUMB_PROXIMAL_HALF_WIDTH, 0.5f * THUMB_PROXIMAL_LENGTH),
		Vec3(THUMB_DISTAL_HALF_WIDTH, THUMB_DISTAL_HALF_WIDTH, 0.5f * THUMB_DISTAL_LENGTH)};
	py::array_t<float> values({HandPhysicalLinkCount, 3});
	float* data = values.mutable_data();
	for (int link = 0; link < HandPhysicalLinkCount; ++link) {
		std::copy(halfExtents[link].data(), halfExtents[link].data() + 3, data + 3 * link);
	}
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

void setJointPositionTargetsFromPython(Articulation& hand, const py::array& targetPositions) {
	const int dofCount = activeDofCount(hand);
	const Eigen::VectorXf positions =
		checkedFloatVector(targetPositions, dofCount, "target_positions");
	setJointPositionTargets(hand, positions);
}

void setJointStateFromPython(
	Articulation& hand, const py::array& positionsArray, const py::array& velocitiesArray) {
	const int dofCount = activeDofCount(hand);
	const Eigen::VectorXf positions = checkedFloatVector(positionsArray, dofCount, "positions");
	const Eigen::VectorXf velocities = checkedFloatVector(velocitiesArray, dofCount, "velocities");
	setActiveJointState(hand, positions, velocities);
}

void checkLinkId(const Articulation& hand, int linkId) {
	if (linkId < 0 || linkId >= hand.linkCount()) {
		throw py::value_error("link_id is out of range");
	}
}

py::tuple linkPoseFromPython(const Articulation& hand, int linkId) {
	checkLinkId(hand, linkId);
	const Transform3 pose = linkPose(hand, linkId);
	return py::make_tuple(arrayFromVec3(pose.p), arrayFromQuat(pose.q));
}

Quat checkedQuaternion(const py::array& array, const char* argumentName) {
	const Eigen::VectorXf values = checkedFloatVector(array, 4, argumentName);
	const Quat quaternion(values(0), values(1), values(2), values(3));
	if (quaternion.squaredNorm() == 0.0f) {
		throw py::value_error(std::string(argumentName) + " must have nonzero length");
	}
	return quaternion;
}

void setRigidBodyStateFromPython(RigidBody& body,
	const py::array& positionArray,
	const py::array& orientationArray,
	const py::array& linearVelocityArray,
	const py::array& angularVelocityArray) {
	const Eigen::VectorXf position = checkedFloatVector(positionArray, 3, "position");
	const Quat orientation = checkedQuaternion(orientationArray, "orientation");
	const Eigen::VectorXf linearVelocity =
		checkedFloatVector(linearVelocityArray, 3, "linear_velocity");
	const Eigen::VectorXf angularVelocity =
		checkedFloatVector(angularVelocityArray, 3, "angular_velocity");
	Transform3 pose = identityTransform3();
	pose.p = position;
	pose.q = orientation;
	setRigidBodyState(body, pose, linearVelocity, angularVelocity);
}

StepStatus stepFromPython(NanoPinchLiftCore& core, int substeps) {
	if (substeps < 1) {
		throw py::value_error("substeps must be positive");
	}
	py::gil_scoped_release release;
	for (int substep = 0; substep < substeps; ++substep) {
		const StepStatus status = core.step();
		if (status != StepStatus::Ok) {
			return status;
		}
	}
	return StepStatus::Ok;
}

PYBIND11_MODULE(_nano_pinch_lift, module) {
	module.doc() = "NanoSim pinch and lift physics binding";
	module.attr("hand_dof_names") = dofNames();
	module.attr("hand_physical_link_ids") = handPhysicalLinkIds();
	module.attr("hand_link_half_extents") = handLinkHalfExtents();
	module.attr("cube_half_extents") = arrayFromVec3(Vec3::Constant(CUBE_HALF_EXTENT));

	py::class_<Articulation>(module, "Articulation")
		.def_property_readonly("joint_positions",
			[](const Articulation& hand) {
				return arrayFromEigenVector(activeJointState(hand).positions);
			})
		.def_property_readonly("joint_velocities",
			[](const Articulation& hand) {
				return arrayFromEigenVector(activeJointState(hand).velocities);
			})
		.def_property_readonly("position_lower",
			[](const Articulation& hand) {
				return arrayFromEigenVector(activeJointPositionLimits(hand).lower);
			})
		.def_property_readonly("position_upper",
			[](const Articulation& hand) {
				return arrayFromEigenVector(activeJointPositionLimits(hand).upper);
			})
		.def("link_pose", &linkPoseFromPython, py::arg("link_id"))
		.def("set_joint_position_targets",
			&setJointPositionTargetsFromPython,
			py::arg("target_positions"))
		.def("set_joint_state",
			&setJointStateFromPython,
			py::arg("positions"),
			py::arg("velocities"));

	py::class_<RigidBody>(module, "RigidObject")
		.def_property_readonly("position",
			[](const RigidBody& cube) { return arrayFromVec3(rigidBodyState(cube).pose.p); })
		.def_property_readonly("orientation",
			[](const RigidBody& cube) { return arrayFromQuat(rigidBodyState(cube).pose.q); })
		.def_property_readonly("linear_velocity",
			[](const RigidBody& cube) {
				return arrayFromVec3(rigidBodyState(cube).linearVelocity);
			})
		.def_property_readonly("angular_velocity",
			[](const RigidBody& cube) {
				return arrayFromVec3(rigidBodyState(cube).angularVelocity);
			})
		.def("set_state",
			&setRigidBodyStateFromPython,
			py::arg("position"),
			py::arg("orientation"),
			py::arg("linear_velocity"),
			py::arg("angular_velocity"));

	py::enum_<StepStatus>(module, "StepStatus")
		.value("OK", StepStatus::Ok)
		.value("NON_FINITE_STATE", StepStatus::NonFiniteState);
	py::enum_<SolverType>(module, "SolverType")
		.value("PGS", SolverType::PGS)
		.value("TGS", SolverType::TGS);

	py::class_<NanoPinchLiftCore>(module, "NanoPinchLiftCore")
		.def(py::init<std::array<std::string, FINGERTIP_CONTACT_SENSOR_COUNT>,
				 SolverType,
				 int,
				 int,
				 int,
				 int>(),
			py::arg("contact_sensor_link_names"),
			py::arg("solver_type") = SolverType::PGS,
			py::arg("pgs_position_iterations") = SOLVER_POSITION_ITERATIONS,
			py::arg("pgs_velocity_iterations") = SOLVER_VELOCITY_ITERATIONS,
			py::arg("tgs_position_iterations") = TGS_POSITION_ITERATIONS,
			py::arg("tgs_velocity_iterations") = TGS_VELOCITY_ITERATIONS)
		.def("clear_transient_state", &NanoPinchLiftCore::clearTransientState)
		.def("step", &stepFromPython, py::arg("substeps") = 1)
		.def_property_readonly("normal_force_w_raw", &fingertipNormalForces)
		.def_property_readonly("contact_positions_w", &fingertipContactPositions)
		.def_property_readonly(
			"hand",
			[](NanoPinchLiftCore& core) -> Articulation& { return core.hand; },
			py::return_value_policy::reference_internal)
		.def_property_readonly(
			"cube",
			[](NanoPinchLiftCore& core) -> RigidBody& { return core.cube; },
			py::return_value_policy::reference_internal)
		.def_property_readonly(
			"physics_dt", [](const NanoPinchLiftCore& core) { return core.settings.physicsDt; });
}
