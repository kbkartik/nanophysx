#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <string>
#include <vector>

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

py::array_t<float> activeDofPropertyArray(
	const Articulation& hand, float ActiveDofProperties::* member) {
	const std::vector<ActiveDofProperties> properties = activeDofProperties(hand);
	py::array_t<float> array(properties.size());
	float* data = array.mutable_data();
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

py::array_t<float> physicalLinkPositions(const Articulation& hand) {
	py::array_t<float> values({HandPhysicalLinkCount, 3});
	float* data = values.mutable_data();
	int physicalLink = 0;
	for (const Link& link : hand.links) {
		if (link.isVirtual) {
			continue;
		}
		std::copy(link.poseWorld.p.data(), link.poseWorld.p.data() + 3, data + 3 * physicalLink);
		++physicalLink;
	}
	return values;
}

py::array_t<float> physicalLinkOrientations(const Articulation& hand) {
	py::array_t<float> values({HandPhysicalLinkCount, 4});
	float* data = values.mutable_data();
	int physicalLink = 0;
	for (const Link& link : hand.links) {
		if (link.isVirtual) {
			continue;
		}
		data[4 * physicalLink] = link.poseWorld.q.w();
		data[4 * physicalLink + 1] = link.poseWorld.q.x();
		data[4 * physicalLink + 2] = link.poseWorld.q.y();
		data[4 * physicalLink + 3] = link.poseWorld.q.z();
		++physicalLink;
	}
	return values;
}

py::array_t<float> physicalLinkHalfExtents(const Articulation& hand) {
	py::array_t<float> values({HandPhysicalLinkCount, 3});
	float* data = values.mutable_data();
	int physicalLink = 0;
	for (const Link& link : hand.links) {
		if (link.isVirtual) {
			continue;
		}
		const ConvexShape& shape = link.properties.collisionShape;
		data[3 * physicalLink] = shape.margin;
		data[3 * physicalLink + 1] = shape.margin;
		data[3 * physicalLink + 2] = shape.halfLength + shape.margin;
		++physicalLink;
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

	py::class_<Articulation>(module, "Hand")
		.def_property_readonly("dof_names", [](const Articulation&) { return dofNames(); })
		.def_property_readonly("joint_positions",
			[](const Articulation& hand) {
				return arrayFromEigenVector(activeJointState(hand).positions);
			})
		.def_property_readonly("joint_velocities",
			[](const Articulation& hand) {
				return arrayFromEigenVector(activeJointState(hand).velocities);
			})
		.def_property_readonly("link_positions", &physicalLinkPositions)
		.def_property_readonly("link_orientations", &physicalLinkOrientations)
		.def_property_readonly("link_half_extents", &physicalLinkHalfExtents)
		.def_property_readonly("position_lower",
			[](const Articulation& hand) {
				return activeDofPropertyArray(hand, &ActiveDofProperties::positionLower);
			})
		.def_property_readonly("position_upper",
			[](const Articulation& hand) {
				return activeDofPropertyArray(hand, &ActiveDofProperties::positionUpper);
			})
		.def_property_readonly("maximum_velocity",
			[](const Articulation& hand) {
				return activeDofPropertyArray(hand, &ActiveDofProperties::maximumVelocity);
			})
		.def_property_readonly("base_position",
			[](const Articulation& hand) { return arrayFromVec3(hand.basePoseWorld.p); })
		.def_property_readonly("base_orientation",
			[](const Articulation& hand) { return arrayFromQuat(hand.basePoseWorld.q); })
		.def_property_readonly("index_tip_position",
			[](const Articulation& hand) {
				return arrayFromVec3(
					linkPointWorld(hand, HAND_INDEX_DISTAL_LINK, HAND_INDEX_TIP_LOCAL_POINT));
			})
		.def_property_readonly("thumb_tip_position", [](const Articulation& hand) {
			return arrayFromVec3(
				linkPointWorld(hand, HAND_THUMB_DISTAL_LINK, HAND_THUMB_TIP_LOCAL_POINT));
		});

	py::class_<RigidBody>(module, "Cube")
		.def_property_readonly(
			"position", [](const RigidBody& cube) { return arrayFromVec3(cube.position); })
		.def_property_readonly(
			"orientation", [](const RigidBody& cube) { return arrayFromQuat(cube.orientation); })
		.def_property_readonly("linear_velocity",
			[](const RigidBody& cube) { return arrayFromVec3(cube.linearVelocity); })
		.def_property_readonly("angular_velocity",
			[](const RigidBody& cube) { return arrayFromVec3(cube.angularVelocity); })
		.def_property_readonly("half_extents", [](const RigidBody& cube) {
			return arrayFromVec3(cube.properties.collisionShape.halfExtents);
		});

	py::class_<PinchLiftStepResult>(module, "StepResult")
		.def_readonly("index_normal_impulse", &PinchLiftStepResult::indexNormalImpulse)
		.def_property_readonly("index_contact_point_cube_local",
			[](const PinchLiftStepResult& result) {
				return arrayFromVec3(result.indexContactPointCubeLocal);
			})
		.def_readonly("thumb_normal_impulse", &PinchLiftStepResult::thumbNormalImpulse)
		.def_property_readonly("thumb_contact_point_cube_local",
			[](const PinchLiftStepResult& result) {
				return arrayFromVec3(result.thumbContactPointCubeLocal);
			})
		.def_readonly("simultaneous_contact", &PinchLiftStepResult::simultaneousContact)
		.def_property_readonly("mean_squared_normalized_drive_effort",
			[](const PinchLiftStepResult& result) {
				return arrayFromEigenVector(result.meanSquaredNormalizedDriveEffort);
			})
		.def_property_readonly("failed", [](const PinchLiftStepResult& result) {
			return result.failureReason != PinchLiftFailureReason::None;
		});

	py::class_<NanoPinchLiftCore>(module, "NanoPinchLiftCore")
		.def(py::init<>())
		.def("reset", &NanoPinchLiftCore::reset)
		.def("control_step",
			&controlStepFromPython,
			py::arg("target_positions"),
			py::arg("target_velocities"))
		.def_property_readonly(
			"hand",
			[](NanoPinchLiftCore& core) -> Articulation& { return core.hand; },
			py::return_value_policy::reference_internal)
		.def_property_readonly(
			"cube",
			[](NanoPinchLiftCore& core) -> RigidBody& { return core.cube; },
			py::return_value_policy::reference_internal)
		.def_property_readonly(
			"result",
			[](NanoPinchLiftCore& core) -> PinchLiftStepResult& { return core.stepResult; },
			py::return_value_policy::reference_internal)
		.def_property_readonly(
			"dt", [](const NanoPinchLiftCore& core) { return core.settings.environmentDt(); });
}
