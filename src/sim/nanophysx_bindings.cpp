#include <pybind11/eigen.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <array>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "sensor.h"

namespace py = pybind11;
using namespace nanophysx;

py::array_t<float> activeJointArray(const Simulation& sim, const Eigen::VectorXf& values) {
	py::array_t<float> array(activeDofCount(sim));
	activeJointValues(sim, values, Eigen::Map<Eigen::VectorXf>(array.mutable_data(), array.size()));
	return array;
}

py::array_t<float> arrayFromQuat(const Quat& value) {
	// Public quaternion arrays are [w, x, y, z]. Pose quaternions are q_WF:
	// they rotate vectors from the body/link/base frame F into world W.
	py::array_t<float> array(4);
	float* data = array.mutable_data();
	data[0] = value.w();
	data[1] = value.x();
	data[2] = value.y();
	data[3] = value.z();
	return array;
}

Eigen::Map<const Eigen::VectorXf> checkedFloatVector(
	const py::array& array, int expectedSize, const char* argumentName) {
	if (!py::isinstance<py::array_t<float>>(array)) {
		throw py::value_error(std::string(argumentName) + " must have dtype float32");
	}
	if ((array.flags() & py::array::c_style) == 0) {
		throw py::value_error(std::string(argumentName) + " must be contiguous");
	}
	if (array.ndim() != 1 || array.shape(0) != expectedSize) {
		throw py::value_error(std::string(argumentName) + " must have shape (" + std::to_string(expectedSize) + ",)");
	}

	const float* data = static_cast<const float*>(array.data());
	const Eigen::Map<const Eigen::VectorXf> values(data, expectedSize);
	if (!values.allFinite()) {
		throw py::value_error(std::string(argumentName) + " must contain only finite values");
	}
	return values;
}

Eigen::VectorXf checkedJointVector(const py::dict& values, const char* name, int count) {
	return checkedFloatVector(values[name].cast<py::array>(), count, name);
}

Vec3 checkedVec3(const py::dict& values, const char* name) {
	return checkedFloatVector(values[name].cast<py::array>(), 3, name);
}

Quat checkedQuaternion(const py::dict& values, const char* name) {
	// Read the public [w, x, y, z] order; Eigen's constructor has the same argument order.
	const auto array = values[name].cast<py::array>();
	const auto q = checkedFloatVector(array, 4, name);
	return Quat(q(0), q(1), q(2), q(3));
}

void checkLinkId(const Model& model, int linkId) {
	if (linkId < 0 || linkId >= jointCount(model)) {
		throw py::value_error("link_id is out of range");
	}
}

void setJointPositionTargetsFromPython(Simulation& sim, const py::array& targetPositions) {
	const int dofCount = activeDofCount(sim);
	const auto positions = checkedFloatVector(targetPositions, dofCount, "target_positions");
	setJointPositionTargets(sim, positions);
}

py::tuple linkPoseFromPython(const Simulation& sim, int linkId) {
	checkLinkId(sim.model, linkId);
	// Return (p_WL, q_WL): link origin in world and link components -> world components.
	const Transform3& pose = sim.derived_data.linkPoseWorld[linkId];
	return py::make_tuple(Vec3(pose.p), arrayFromQuat(pose.q));
}

py::array_t<float> jointPositionLimitsFromPython(const Simulation& sim, bool lower) {
	py::array_t<float> values(activeDofCount(sim));
	jointPositionLimits(sim, lower, Eigen::Map<Eigen::VectorXf>(values.mutable_data(), values.size()));
	return values;
}

InitialState makeInitialStateFromPython(const Model& model, const py::dict& values) {
	const int count = jointCount(model);
	InitialState state;
	// Full joint order includes locked joints and virtual links.
	state.q = checkedJointVector(values, "joint_positions", count);
	state.qd = checkedJointVector(values, "joint_velocities", count);
	state.targetQ = checkedJointVector(values, "joint_position_targets", count);
	state.targetQd = checkedJointVector(values, "joint_velocity_targets", count);
	state.rigidPoseWorld.p = checkedVec3(values, "rigid_position");
	state.rigidPoseWorld.q = checkedQuaternion(values, "rigid_orientation");
	state.rigidLinearVelocityWorld = checkedVec3(values, "rigid_linear_velocity");
	state.rigidAngularVelocityWorld = checkedVec3(values, "rigid_angular_velocity");
	return state;
}

void resetSimulationFromPython(Simulation& sim, const py::dict& initialState) {
	// Validate the complete state before changing the live simulation.
	if (sim.reset(makeInitialStateFromPython(sim.model, initialState)) != StepStatus::Ok) {
		throw py::value_error("starting velocities must produce finite momenta");
	}
}

py::tuple articulationRigidBodyContactsFromPython(const Simulation& sim, int linkId) {
	Eigen::MatrixXf forces, positions;
	articulationRigidBodyContacts(sim, linkId, forces, positions);
	return py::make_tuple(std::move(forces), std::move(positions));
}

SolverSettings makeSolverSettingsFromPython(const py::dict& values) {
	SolverSettings result;
	result.physicsDt = values["physics_dt"].cast<float>();
	result.cfmScale = values["cfm_scale"].cast<float>();
	result.pgsPositionIterations = values["pgs_position_iterations"].cast<int>();
	result.pgsVelocityIterations = values["pgs_velocity_iterations"].cast<int>();
	result.pgsContactBaumgarte = values["pgs_contact_baumgarte"].cast<float>();
	result.pgsContactPenetrationSlop = values["pgs_contact_penetration_slop"].cast<float>();
	result.pgsRestitutionVelocityThreshold = values["pgs_restitution_velocity_threshold"].cast<float>();
	result.pgsMaximumDepenetrationVelocity = values["pgs_maximum_depenetration_velocity"].cast<float>();
	result.pgsJointLimitErp = values["pgs_joint_limit_erp"].cast<float>();
	result.tgsPositionIterations = values["tgs_position_iterations"].cast<int>();
	result.tgsVelocityIterations = values["tgs_velocity_iterations"].cast<int>();
	result.tgsRestitutionVelocityThreshold = values["tgs_restitution_velocity_threshold"].cast<float>();
	result.tgsMaximumDepenetrationVelocity = values["tgs_maximum_depenetration_velocity"].cast<float>();
	result.tgsBiasCoefficientScale = values["tgs_bias_coefficient_scale"].cast<float>();
	result.tgsMaximumContactScale = values["tgs_maximum_contact_scale"].cast<float>();
	result.warmStartFactor = values["warm_start_factor"].cast<float>();
	result.frictionAnchorBiasFactor = values["friction_anchor_bias_factor"].cast<float>();
	result.tangentFallbackAxisThreshold = values["tangent_fallback_axis_threshold"].cast<float>();
	result.minTangentSquaredNorm = values["min_tangent_squared_norm"].cast<float>();
	result.minEffectiveInverseMass = values["min_effective_inverse_mass"].cast<float>();
	result.minJointConstraintResponse = values["min_joint_constraint_response"].cast<float>();
	result.minJointInertia = values["min_joint_inertia"].cast<float>();
	result.minNormalizedVectorSquaredNorm = values["min_normalized_vector_squared_norm"].cast<float>();
	result.minMatrixDeterminant = values["min_matrix_determinant"].cast<float>();
	result.solverType = values["solver"].cast<std::string>() == "pgs" ? SolverType::PGS : SolverType::TGS;
	const std::string mode = values["contact_response_mode"].cast<std::string>();
	if (mode == "k_matrix") {
		result.contactResponseMode = ContactResponseMode::KMatrix;
	} else if (mode == "impulse_response_basis") {
		result.contactResponseMode = ContactResponseMode::ImpulseResponseBasis;
	} else {
		throw py::value_error("contact_response_mode must be k_matrix or impulse_response_basis");
	}
	return result;
}

Collision makeCollisionFromPython(const py::dict& values) {
	Collision result;
	result.matchDistance = values["match_distance"].cast<float>();
	result.breakingThreshold = values["breaking_threshold"].cast<float>();
	result.minNormalDot = values["min_normal_dot"].cast<float>();
	result.minFrictionPatchNormalDot = values["min_friction_patch_normal_dot"].cast<float>();
	result.maxPointsPerManifold = values["max_points_per_manifold"].cast<int>();
	result.frictionPatchPositionEpsilon = values["friction_patch_position_epsilon"].cast<float>();
	result.frictionAnchorReuseScale = values["friction_anchor_reuse_scale"].cast<float>();
	result.frictionAnchorDuplicateDistanceSquared = values["friction_anchor_duplicate_distance_squared"].cast<float>();
	result.convexDistanceTolerance = values["convex_distance_tolerance"].cast<float>();
	result.convexFaceTolerance = values["convex_face_tolerance"].cast<float>();
	result.gjkMaxIterations = values["gjk_max_iterations"].cast<int>();
	result.epaMaxIterations = values["epa_max_iterations"].cast<int>();
	result.featurePerpendicularThreshold = values["feature_perpendicular_threshold"].cast<float>();
	result.featureAlignedThreshold = values["feature_aligned_threshold"].cast<float>();
	result.basisReferenceAxisThreshold = values["basis_reference_axis_threshold"].cast<float>();
	result.segmentParallelThreshold = values["segment_parallel_threshold"].cast<float>();
	result.capsuleParallelThreshold = values["capsule_parallel_threshold"].cast<float>();
	return result;
}

MaterialCombineMode materialCombineModeFromPython(const py::dict& values, const char* name) {
	const std::string mode = values[name].cast<std::string>();
	if (mode == "average")
		return MaterialCombineMode::Average;
	if (mode == "minimum")
		return MaterialCombineMode::Minimum;
	if (mode == "multiply")
		return MaterialCombineMode::Multiply;
	if (mode == "maximum")
		return MaterialCombineMode::Maximum;
	throw py::value_error(std::string(name) + " must be average, minimum, multiply or maximum");
}

// Read required inputs. No physical defaults are chosen here.
void readMaterial(const py::dict& values,
	float& staticFriction,
	float& dynamicFriction,
	float& restitution,
	MaterialCombineMode& frictionMode,
	MaterialCombineMode& restitutionMode) {
	staticFriction = values["static_friction"].cast<float>();
	dynamicFriction = values["dynamic_friction"].cast<float>();
	restitution = values["restitution"].cast<float>();
	frictionMode = materialCombineModeFromPython(values, "friction_combine_mode");
	restitutionMode = materialCombineModeFromPython(values, "restitution_combine_mode");
}

Body makeBodyFromPython(const py::dict& values) {
	Body body;
	body.isVirtual = values["is_virtual"].cast<bool>();
	if (body.isVirtual)
		return body;
	body.mass = values["mass"].cast<float>();
	const std::string shape = values["type"].cast<std::string>();
	if (shape == "box") {
		body.coreType = CollisionShapeType::Box;
		body.halfExtents = checkedVec3(values, "half_extents");
	} else if (shape == "capsule") {
		body.coreType = CollisionShapeType::Segment;
		body.halfLength = values["half_length"].cast<float>();
		body.margin = values["radius"].cast<float>();
	} else {
		throw py::value_error("body type must be box or capsule");
	}
	body.contactOffset = values["contact_offset"].cast<float>();
	body.restOffset = values["rest_offset"].cast<float>();
	body.torsionalPatchRadius = values["torsional_patch_radius"].cast<float>();
	body.minTorsionalPatchRadius = values["min_torsional_patch_radius"].cast<float>();
	body.maxContactImpulse = values["max_contact_impulse"].cast<float>();
	readMaterial(values["material"].cast<py::dict>(),
		body.staticFriction,
		body.dynamicFriction,
		body.restitution,
		body.frictionCombineMode,
		body.restitutionCombineMode);
	return body;
}

Joint makeJointFromPython(const py::dict& values) {
	Joint joint;
	joint.axis = checkedVec3(values, "axis");
	joint.parentComToJoint = checkedVec3(values, "parent_com_to_joint");
	joint.jointToChildCom = checkedVec3(values, "joint_to_child_com");
	joint.restRotationParentToChild = checkedQuaternion(values, "rest_rotation_parent_to_child");
	joint.parentBody = values["parent_body"].cast<int>();
	joint.dofLocked = values["dof_locked"].cast<bool>();
	joint.kp = values["kp"].cast<float>();
	joint.kd = values["kd"].cast<float>();
	joint.driveMaxForce = values["drive_max_force"].cast<float>();
	joint.maxJointVelocity = values["max_joint_velocity"].cast<float>();
	joint.staticFrictionEffort = values["static_friction_effort"].cast<float>();
	joint.dynamicFrictionEffort = values["dynamic_friction_effort"].cast<float>();
	joint.viscousFrictionCoefficient = values["viscous_friction_coefficient"].cast<float>();
	joint.armature = values["armature"].cast<float>();
	joint.limitLower = values["limit_lower"].cast<float>();
	joint.limitUpper = values["limit_upper"].cast<float>();
	return joint;
}

Model makeModelFromPython(const py::dict& values) {
	Model model;
	for (const py::handle body : values["bodies"].cast<py::list>()) {
		model.bodies.push_back(makeBodyFromPython(body.cast<py::dict>()));
	}
	for (const py::handle joint : values["joints"].cast<py::list>()) {
		model.joints.push_back(makeJointFromPython(joint.cast<py::dict>()));
	}
	model.selfCollisionLinkPairs = values["self_collision_pairs"].cast<std::vector<std::array<int, 2>>>();
	if (model.bodies.size() != model.joints.size() + 1 || model.bodies.back().isVirtual) {
		throw py::value_error("model needs one body per joint, followed by one physical free body");
	}
	for (size_t i = 0; i < model.joints.size(); ++i) {
		if (model.joints[i].parentBody < -1 || model.joints[i].parentBody >= static_cast<int>(i)) {
			throw py::value_error("each joint parent must be -1 or an earlier body");
		}
	}
	for (const auto& pair : model.selfCollisionLinkPairs) {
		checkLinkId(model, pair[0]);
		checkLinkId(model, pair[1]);
	}
	model.gravity = checkedVec3(values, "gravity");
	model.rigidBodyMomentumDampingRate = values["rigid_body_momentum_damping_rate"].cast<float>();
	model.basePoseWorld.p = checkedVec3(values, "base_position");
	model.basePoseWorld.q = checkedQuaternion(values, "base_orientation");
	// Keep the two plane coefficients together: n.dot(point) = offset.
	model.groundNormal = checkedVec3(values, "ground_normal");
	model.groundOffset = values["ground_offset"].cast<float>();
	model.groundTorsionalPatchRadius = values["ground_torsional_patch_radius"].cast<float>();
	model.groundMinTorsionalPatchRadius = values["ground_min_torsional_patch_radius"].cast<float>();
	readMaterial(values["ground_material"].cast<py::dict>(),
		model.groundStaticFriction,
		model.groundDynamicFriction,
		model.groundRestitution,
		model.groundFrictionCombineMode,
		model.groundRestitutionCombineMode);
	return model;
}

std::unique_ptr<Simulation> makeSimulationFromPython(const py::dict& values) {
	const SolverSettings settings = makeSolverSettingsFromPython(values["solver_settings"].cast<py::dict>());
	auto sim = std::make_unique<Simulation>(makeModelFromPython(values["model"].cast<py::dict>()),
		settings,
		makeCollisionFromPython(values["collision"].cast<py::dict>()));
	resetSimulationFromPython(*sim, values["initial_state"].cast<py::dict>());
	return sim;
}

PYBIND11_MODULE(_sim, module) {
	module.doc() = "sim fixed-scope physics engine";

	py::enum_<StepStatus>(module, "StepStatus")
		.value("OK", StepStatus::Ok)
		.value("NON_FINITE_STATE", StepStatus::NonFiniteState);

	py::enum_<CollisionShapeType>(module, "CollisionShapeType")
		.value("SEGMENT", CollisionShapeType::Segment)
		.value("BOX", CollisionShapeType::Box);
	py::class_<Body>(module, "Body")
		.def_readonly("core_type", &Body::coreType)
		.def_readonly("half_extents", &Body::halfExtents)
		.def_readonly("half_length", &Body::halfLength)
		.def_readonly("radius", &Body::margin);
	py::class_<Model>(module, "Model")
		// Body inspection returns a snapshot.
		.def_readonly("bodies", &Model::bodies, py::return_value_policy::copy)
		.def_readonly("ground_normal", &Model::groundNormal)
		.def_readonly("ground_offset", &Model::groundOffset);

	py::class_<Simulation>(module, "Simulation")
		.def(py::init(&makeSimulationFromPython), py::arg("values"))
		.def_property_readonly(
			"model",
			[](const Simulation& sim) -> const Model& { return sim.model; },
			py::return_value_policy::reference_internal)
		.def("reset", &resetSimulationFromPython, py::arg("initial_state"))
		.def("step", &Simulation::step, py::call_guard<py::gil_scoped_release>())
		.def(
			"step_with_contact_sensors",
			[](Simulation& sim,
				int decimation,
				const std::vector<int>& linkIds,
				py::array_t<float, py::array::c_style> normalForceSamples,
				py::array_t<float, py::array::c_style> jointWrenchSamples,
				int sampleIndex,
				py::array_t<float, py::array::c_style> contactPositions) {
				auto samples = normalForceSamples.mutable_unchecked<3>();
				auto wrenches = jointWrenchSamples.mutable_unchecked<3>();
				auto points = contactPositions.mutable_unchecked<3>();
				const int historyLength = samples.shape(0);
				const int sensorCount = linkIds.size();
				if (historyLength < 1 || samples.shape(1) != sensorCount || samples.shape(2) != 3) {
					throw py::value_error("normal_force_samples must have shape (history_length, sensor_count, 3)");
				}
				if (sampleIndex < 0 || sampleIndex >= historyLength) {
					throw py::value_error("sample_index is out of range");
				}
				if (wrenches.shape(0) != historyLength || wrenches.shape(1) != sensorCount || wrenches.shape(2) != 6) {
					throw py::value_error("joint_wrench_samples must have shape (history_length, sensor_count, 6)");
				}
				if (points.shape(0) != sensorCount || points.shape(2) != 3) {
					throw py::value_error("contact_positions must have shape (sensor_count, point_capacity, 3)");
				}
				float* sampleData = normalForceSamples.mutable_data();
				float* wrenchData = jointWrenchSamples.mutable_data();
				float* pointData = contactPositions.mutable_data();
				py::gil_scoped_release release;
				return stepWithContactSensors(sim,
					decimation,
					linkIds,
					sampleData,
					wrenchData,
					historyLength,
					sampleIndex,
					pointData,
					points.shape(1));
			},
			py::arg("decimation"),
			py::arg("link_ids"),
			py::arg("normal_force_samples").noconvert(),
			py::arg("joint_wrench_samples").noconvert(),
			py::arg("sample_index"),
			py::arg("contact_positions").noconvert())
		.def("articulation_rigid_body_contacts", &articulationRigidBodyContactsFromPython, py::arg("link_id"))
		.def_property_readonly("physics_dt", [](const Simulation& sim) { return sim.settings.physicsDt; })
		.def_property_readonly(
			"joint_positions", [](const Simulation& sim) { return activeJointArray(sim, sim.data.q); })
		.def_property_readonly(
			"joint_velocities", [](const Simulation& sim) { return activeJointArray(sim, sim.data.qd); })
		.def_property_readonly(
			"joint_position_lower", [](const Simulation& sim) { return jointPositionLimitsFromPython(sim, true); })
		.def_property_readonly(
			"joint_position_upper", [](const Simulation& sim) { return jointPositionLimitsFromPython(sim, false); })
		.def("link_pose", &linkPoseFromPython, py::arg("link_id"))
		.def(
			"link_incoming_joint_force",
			[](const Simulation& sim, int linkId) {
				checkLinkId(sim.model, linkId);
				return linkIncomingJointForce(sim, linkId);
			},
			py::arg("link_id"))
		.def("set_joint_position_targets", &setJointPositionTargetsFromPython, py::arg("target_positions"))
		.def_property_readonly("rigid_body_position", [](const Simulation& sim) { return sim.data.rigidPoseWorld.p; })
		.def_property_readonly(
			"rigid_body_orientation", [](const Simulation& sim) { return arrayFromQuat(sim.data.rigidPoseWorld.q); })
		.def_property_readonly("rigid_body_linear_velocity",
			[](const Simulation& sim) { return sim.derived_data.rigidLinearVelocityWorld; })
		.def_property_readonly("rigid_body_angular_velocity",
			[](const Simulation& sim) { return sim.derived_data.rigidAngularVelocityWorld; });
}
