#include <pybind11/eigen.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "solver.h"

namespace py = pybind11;
using namespace nanophysx;

py::array_t<float> activeJointArray(const Simulation& sim, const Eigen::VectorXf& values) {
	py::array_t<float> array(activeDofCount(sim));
	activeJointValues(sim, values, Eigen::Map<Eigen::VectorXf>(array.mutable_data(), array.size()));
	return array;
}

py::array_t<float> arrayFromVec3(const Vec3& value) {
	py::array_t<float> array(3);
	std::copy(value.data(), value.data() + 3, array.mutable_data());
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

Vec3 checkedVec3(const py::array& array, const char* argumentName) {
	const auto values = checkedFloatVector(array, 3, argumentName);
	return Vec3(values(0), values(1), values(2));
}

float checkedPositiveFloat(const py::dict& values, const char* argumentName) {
	const float value = values[argumentName].cast<float>();
	if (!std::isfinite(value) || value <= 0.0f) {
		throw py::value_error(std::string(argumentName) + " must be positive and finite");
	}
	return value;
}

float checkedFiniteFloat(const py::dict& values, const char* argumentName) {
	const float value = values[argumentName].cast<float>();
	if (!std::isfinite(value)) {
		throw py::value_error(std::string(argumentName) + " must be finite");
	}
	return value;
}

float checkedNonnegativeFloat(float value, const char* argumentName) {
	if (!std::isfinite(value) || value < 0.0f) {
		throw py::value_error(std::string(argumentName) + " must be nonnegative and finite");
	}
	return value;
}

float checkedNonnegativeFloat(const py::dict& values, const char* name) {
	return checkedNonnegativeFloat(values[name].cast<float>(), name);
}

Quat checkedQuaternion(const py::array& array, const char* argumentName) {
	// Read the public [w, x, y, z] order; Eigen's constructor has the same argument order.
	const auto values = checkedFloatVector(array, 4, argumentName);
	const Quat quaternion(values(0), values(1), values(2), values(3));
	const float lengthSquared = quaternion.squaredNorm();
	if (!std::isfinite(lengthSquared) || lengthSquared == 0.0f) {
		throw py::value_error(std::string(argumentName) + " must have finite nonzero length");
	}
	return quaternion;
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
	const Transform3& pose = linkPose(sim, linkId);
	return py::make_tuple(arrayFromVec3(pose.p), arrayFromQuat(pose.q));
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
	state.q = checkedFloatVector(values["joint_positions"].cast<py::array>(), count, "joint_positions");
	state.qd = checkedFloatVector(values["joint_velocities"].cast<py::array>(), count, "joint_velocities");
	state.targetQ =
		checkedFloatVector(values["joint_position_targets"].cast<py::array>(), count, "joint_position_targets");
	state.targetQd =
		checkedFloatVector(values["joint_velocity_targets"].cast<py::array>(), count, "joint_velocity_targets");
	for (int i = 0; i < count; ++i) {
		if (model.joints[i].dofLocked && state.qd(i) != 0.0f) {
			throw py::value_error("locked joints must have zero starting velocity");
		}
	}
	state.rigidPoseWorld.p = checkedVec3(values["rigid_position"].cast<py::array>(), "rigid_position");
	state.rigidPoseWorld.q = checkedQuaternion(values["rigid_orientation"].cast<py::array>(), "rigid_orientation");
	state.rigidLinearVelocityWorld =
		checkedVec3(values["rigid_linear_velocity"].cast<py::array>(), "rigid_linear_velocity");
	state.rigidAngularVelocityWorld =
		checkedVec3(values["rigid_angular_velocity"].cast<py::array>(), "rigid_angular_velocity");
	return state;
}

void resetSimulationFromPython(Simulation& sim, const py::dict& initialState) {
	// Validate the complete state before changing the live simulation.
	if (sim.reset(makeInitialStateFromPython(sim.model, initialState)) != StepStatus::Ok) {
		throw py::value_error("starting velocities must produce finite momenta");
	}
}

StepStatus stepFromPython(Simulation& sim) {
	py::gil_scoped_release release;
	return sim.step();
}

py::tuple articulationRigidBodyContactsFromPython(const Simulation& sim, int linkId) {
	checkLinkId(sim.model, linkId);
	Eigen::MatrixXf forces, positions;
	articulationRigidBodyContacts(sim, linkId, forces, positions);
	return py::make_tuple(std::move(forces), std::move(positions));
}

int checkedPositiveInt(const py::dict& values, const char* name) {
	const int value = values[name].cast<int>();
	if (value < 1) {
		throw py::value_error(std::string(name) + " must be positive");
	}
	return value;
}

float checkedUnitFloat(const py::dict& values, const char* name) {
	const float value = checkedNonnegativeFloat(values[name].cast<float>(), name);
	if (value > 1.0f) {
		throw py::value_error(std::string(name) + " must be between zero and one");
	}
	return value;
}

SolverSettings makeSolverSettingsFromPython(const py::dict& values) {
	SolverSettings result;
	result.physicsDt = values["physics_dt"].cast<float>();
	result.cfmScale = checkedNonnegativeFloat(values, "cfm_scale");
	result.pgsPositionIterations = values["pgs_position_iterations"].cast<int>();
	result.pgsVelocityIterations = values["pgs_velocity_iterations"].cast<int>();
	result.pgsContactBaumgarte = checkedUnitFloat(values, "pgs_contact_baumgarte");
	result.pgsContactPenetrationSlop = checkedNonnegativeFloat(values, "pgs_contact_penetration_slop");
	result.pgsRestitutionVelocityThreshold = checkedNonnegativeFloat(values, "pgs_restitution_velocity_threshold");
	result.pgsMaximumDepenetrationVelocity = checkedNonnegativeFloat(values, "pgs_maximum_depenetration_velocity");
	result.pgsJointLimitErp = checkedUnitFloat(values, "pgs_joint_limit_erp");
	result.tgsPositionIterations = values["tgs_position_iterations"].cast<int>();
	result.tgsVelocityIterations = values["tgs_velocity_iterations"].cast<int>();
	result.tgsRestitutionVelocityThreshold = checkedNonnegativeFloat(values, "tgs_restitution_velocity_threshold");
	result.tgsMaximumDepenetrationVelocity = checkedNonnegativeFloat(values, "tgs_maximum_depenetration_velocity");
	result.tgsBiasCoefficientScale = checkedNonnegativeFloat(values, "tgs_bias_coefficient_scale");
	result.tgsMaximumContactScale = checkedUnitFloat(values, "tgs_maximum_contact_scale");
	result.warmStartFactor = checkedUnitFloat(values, "warm_start_factor");
	result.frictionAnchorBiasFactor = checkedNonnegativeFloat(values, "friction_anchor_bias_factor");
	result.tangentFallbackAxisThreshold = checkedUnitFloat(values, "tangent_fallback_axis_threshold");
	result.minTangentSquaredNorm = checkedPositiveFloat(values, "min_tangent_squared_norm");
	result.minEffectiveInverseMass = checkedPositiveFloat(values, "min_effective_inverse_mass");
	result.minJointConstraintResponse = checkedPositiveFloat(values, "min_joint_constraint_response");
	result.minJointInertia = checkedPositiveFloat(values, "min_joint_inertia");
	result.minNormalizedVectorSquaredNorm = checkedPositiveFloat(values, "min_normalized_vector_squared_norm");
	result.minMatrixDeterminant = checkedPositiveFloat(values, "min_matrix_determinant");
	const std::string solver = values["solver"].cast<std::string>();
	if (solver == "pgs") {
		result.solverType = SolverType::PGS;
	} else if (solver == "tgs") {
		result.solverType = SolverType::TGS;
	} else {
		throw py::value_error("solver must be pgs or tgs");
	}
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
	result.matchDistance = checkedPositiveFloat(values, "match_distance");
	result.breakingThreshold = checkedPositiveFloat(values, "breaking_threshold");
	result.minNormalDot = checkedUnitFloat(values, "min_normal_dot");
	result.minFrictionPatchNormalDot = checkedUnitFloat(values, "min_friction_patch_normal_dot");
	result.maxPointsPerManifold = checkedPositiveInt(values, "max_points_per_manifold");
	result.frictionPatchPositionEpsilon = checkedNonnegativeFloat(values, "friction_patch_position_epsilon");
	result.frictionAnchorReuseScale = checkedNonnegativeFloat(values, "friction_anchor_reuse_scale");
	result.frictionAnchorDuplicateDistanceSquared =
		checkedNonnegativeFloat(values, "friction_anchor_duplicate_distance_squared");
	result.convexDistanceTolerance = checkedPositiveFloat(values, "convex_distance_tolerance");
	result.convexFaceTolerance = checkedPositiveFloat(values, "convex_face_tolerance");
	result.gjkMaxIterations = checkedPositiveInt(values, "gjk_max_iterations");
	result.epaMaxIterations = checkedPositiveInt(values, "epa_max_iterations");
	result.featurePerpendicularThreshold = checkedUnitFloat(values, "feature_perpendicular_threshold");
	result.featureAlignedThreshold = checkedUnitFloat(values, "feature_aligned_threshold");
	result.basisReferenceAxisThreshold = checkedUnitFloat(values, "basis_reference_axis_threshold");
	result.segmentParallelThreshold = checkedUnitFloat(values, "segment_parallel_threshold");
	result.capsuleParallelThreshold = checkedUnitFloat(values, "capsule_parallel_threshold");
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
	staticFriction = checkedNonnegativeFloat(values, "static_friction");
	dynamicFriction = checkedNonnegativeFloat(values, "dynamic_friction");
	restitution = checkedUnitFloat(values, "restitution");
	if (dynamicFriction > staticFriction) {
		throw py::value_error("dynamic_friction must not exceed static_friction");
	}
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
		body.halfExtents = checkedVec3(values["half_extents"].cast<py::array>(), "half_extents");
		if ((body.halfExtents.array() <= 0.0f).any()) {
			throw py::value_error("half_extents must be positive");
		}
	} else if (shape == "capsule") {
		body.coreType = CollisionShapeType::Segment;
		body.halfLength = checkedNonnegativeFloat(values, "half_length");
		body.margin = checkedPositiveFloat(values, "radius");
	} else {
		throw py::value_error("body type must be box or capsule");
	}
	body.contactOffset = checkedNonnegativeFloat(values, "contact_offset");
	body.restOffset = checkedFiniteFloat(values, "rest_offset");
	if (body.restOffset > body.contactOffset) {
		throw py::value_error("rest_offset must not exceed contact_offset");
	}
	body.maxContactImpulse = checkedNonnegativeFloat(values, "max_contact_impulse");
	readMaterial(values["material"].cast<py::dict>(),
		body.staticFriction,
		body.dynamicFriction,
		body.restitution,
		body.frictionCombineMode,
		body.restitutionCombineMode);
	return body;
}

Joint makeJointFromPython(const py::dict& values, const SolverSettings& settings) {
	const Vec3 axis = checkedVec3(values["axis"].cast<py::array>(), "axis");
	const float lengthSquared = axis.squaredNorm();
	if (!std::isfinite(lengthSquared) || lengthSquared <= settings.minNormalizedVectorSquaredNorm) {
		throw py::value_error("axis is below min_normalized_vector_squared_norm or too large");
	}
	Joint joint;
	joint.axis = axis;
	joint.parentComToJoint = checkedVec3(values["parent_com_to_joint"].cast<py::array>(), "parent_com_to_joint");
	joint.jointToChildCom = checkedVec3(values["joint_to_child_com"].cast<py::array>(), "joint_to_child_com");
	joint.restRotationParentToChild =
		checkedQuaternion(values["rest_rotation_parent_to_child"].cast<py::array>(), "rest_rotation_parent_to_child");
	joint.parentBody = values["parent_body"].cast<int>();
	joint.dofLocked = values["dof_locked"].cast<bool>();
	joint.kp = checkedNonnegativeFloat(values, "kp");
	joint.kd = checkedNonnegativeFloat(values, "kd");
	joint.driveMaxForce = checkedNonnegativeFloat(values, "drive_max_force");
	joint.maxJointVelocity = checkedNonnegativeFloat(values, "max_joint_velocity");
	joint.staticFrictionEffort = checkedNonnegativeFloat(values, "static_friction_effort");
	joint.dynamicFrictionEffort = checkedNonnegativeFloat(values, "dynamic_friction_effort");
	joint.viscousFrictionCoefficient = checkedNonnegativeFloat(values, "viscous_friction_coefficient");
	joint.armature = checkedNonnegativeFloat(values, "armature");
	joint.limitLower = checkedFiniteFloat(values, "limit_lower");
	joint.limitUpper = checkedFiniteFloat(values, "limit_upper");
	if (joint.limitLower > joint.limitUpper) {
		throw py::value_error("limit_lower must not exceed limit_upper");
	}
	if (joint.dynamicFrictionEffort > joint.staticFrictionEffort) {
		throw py::value_error("dynamic_friction_effort must not exceed static_friction_effort");
	}
	return joint;
}

Model makeModelFromPython(const py::dict& values, const SolverSettings& settings) {
	Model model;
	for (const py::handle body : values["bodies"].cast<py::list>()) {
		model.bodies.push_back(makeBodyFromPython(body.cast<py::dict>()));
	}
	for (const py::handle joint : values["joints"].cast<py::list>()) {
		model.joints.push_back(makeJointFromPython(joint.cast<py::dict>(), settings));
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
		if (pair[0] == pair[1] || model.bodies[pair[0]].isVirtual || model.bodies[pair[1]].isVirtual) {
			throw py::value_error("self-collision pairs must name two different physical links");
		}
	}
	model.gravity = checkedVec3(values["gravity"].cast<py::array>(), "gravity");
	model.rigidBodyMomentumDampingRate = checkedNonnegativeFloat(values, "rigid_body_momentum_damping_rate");
	model.basePoseWorld.p = checkedVec3(values["base_position"].cast<py::array>(), "base_position");
	model.basePoseWorld.q = checkedQuaternion(values["base_orientation"].cast<py::array>(), "base_orientation");
	// Keep the two plane coefficients together: n.dot(point) = offset.
	model.groundNormal = checkedVec3(values["ground_normal"].cast<py::array>(), "ground_normal");
	const float lengthSquared = model.groundNormal.squaredNorm();
	if (!std::isfinite(lengthSquared) || lengthSquared == 0.0f) {
		throw py::value_error("ground_normal must have finite nonzero length");
	}
	model.groundOffset = checkedFiniteFloat(values, "ground_offset");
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
	auto sim = std::make_unique<Simulation>(makeModelFromPython(values["model"].cast<py::dict>(), settings),
		settings,
		makeCollisionFromPython(values["collision"].cast<py::dict>()));
	for (const Body& body : sim->model.bodies) {
		if (!body.isVirtual && (!body.inertiaBody.allFinite() || (body.inertiaBody.diagonal().array() <= 0.0f).any())) {
			throw py::value_error("body mass and dimensions must produce positive finite inertia");
		}
	}
	if (!std::isfinite(sim->derived_data.rigidInverseMass) || !sim->derived_data.rigidInverseInertiaBody.allFinite()) {
		throw py::value_error("body properties must produce finite inverse mass and inertia");
	}
	resetSimulationFromPython(*sim, values["initial_state"].cast<py::dict>());
	return sim;
}

PYBIND11_MODULE(_nanosim, module) {
	module.doc() = "NanoSim fixed-scope physics engine";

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
		.def("step", &stepFromPython)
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
		.def("set_joint_position_targets", &setJointPositionTargetsFromPython, py::arg("target_positions"))
		.def_property_readonly(
			"rigid_body_position", [](const Simulation& sim) { return arrayFromVec3(sim.data.rigidPoseWorld.p); })
		.def_property_readonly(
			"rigid_body_orientation", [](const Simulation& sim) { return arrayFromQuat(sim.data.rigidPoseWorld.q); })
		.def_property_readonly("rigid_body_linear_velocity",
			[](const Simulation& sim) { return arrayFromVec3(sim.derived_data.rigidLinearVelocityWorld); })
		.def_property_readonly("rigid_body_angular_velocity",
			[](const Simulation& sim) { return arrayFromVec3(sim.derived_data.rigidAngularVelocityWorld); });
}
