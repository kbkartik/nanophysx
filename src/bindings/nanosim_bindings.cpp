#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <cmath>
#include <string>

#include "simulation.h"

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

Vec3 checkedVec3(const py::array& array, const char* argumentName) {
	const Eigen::VectorXf values = checkedFloatVector(array, 3, argumentName);
	return Vec3(values(0), values(1), values(2));
}

float checkedPositiveFloat(float value, const char* argumentName) {
	if (!std::isfinite(value) || value <= 0.0f) {
		throw py::value_error(std::string(argumentName) + " must be positive and finite");
	}
	return value;
}

float checkedFiniteFloat(float value, const char* argumentName) {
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

Quat checkedQuaternion(const py::array& array, const char* argumentName) {
	// Read the public [w, x, y, z] order; Eigen's constructor has the same argument order.
	const Eigen::VectorXf values = checkedFloatVector(array, 4, argumentName);
	const Quat quaternion(values(0), values(1), values(2), values(3));
	if (quaternion.squaredNorm() == 0.0f) {
		throw py::value_error(std::string(argumentName) + " must have nonzero length");
	}
	return quaternion.normalized();
}

void checkParentLink(const Articulation& articulation, int parentLink) {
	if (parentLink < -1 || parentLink >= articulation.linkCount()) {
		throw py::value_error("parent_link is out of range");
	}
}

void checkLinkId(const Articulation& articulation, int linkId) {
	if (linkId < 0 || linkId >= articulation.linkCount()) {
		throw py::value_error("link_id is out of range");
	}
}

BodyProperties makeBoxBodyPropertiesFromPython(float mass, const py::array& halfExtentsArray) {
	const Vec3 halfExtents = checkedVec3(halfExtentsArray, "half_extents");
	if ((halfExtents.array() <= 0.0f).any()) {
		throw py::value_error("half_extents must be positive");
	}
	return makeBoxBodyProperties(checkedPositiveFloat(mass, "mass"), halfExtents);
}

BodyProperties makeCapsuleBodyPropertiesFromPython(float mass, float halfLength, float radius) {
	if (!std::isfinite(halfLength) || halfLength < 0.0f) {
		throw py::value_error("half_length must be nonnegative and finite");
	}
	return makeCapsuleBodyProperties(
		checkedPositiveFloat(mass, "mass"), halfLength, checkedPositiveFloat(radius, "radius"));
}

Joint makeRevoluteJointFromPython(const py::array& axisArray,
	const py::array& parentComToJointArray,
	const py::array& jointToChildComArray) {
	// axis and joint_to_child_com are child-local; parent_com_to_joint is parent-local.
	const Vec3 axis = checkedVec3(axisArray, "axis");
	if (axis.squaredNorm() == 0.0f) {
		throw py::value_error("axis must have nonzero length");
	}
	return makeRevoluteJoint(axis,
		checkedVec3(parentComToJointArray, "parent_com_to_joint"),
		checkedVec3(jointToChildComArray, "joint_to_child_com"));
}

int addPhysicalLinkFromPython(Articulation& articulation,
	int parentLink,
	const BodyProperties& properties,
	const Joint& joint) {
	checkParentLink(articulation, parentLink);
	if (!(properties.mass > 0.0f)) {
		throw py::value_error("a physical link must have positive mass");
	}
	Link link;
	link.properties = properties;
	return articulation.addLink(link, joint, parentLink);
}

int addVirtualLinkFromPython(Articulation& articulation, int parentLink, const Joint& joint) {
	checkParentLink(articulation, parentLink);
	Link link;
	link.isVirtual = true;
	return articulation.addLink(link, joint, parentLink);
}

void addSelfCollisionPairFromPython(Articulation& articulation, int linkA, int linkB) {
	checkLinkId(articulation, linkA);
	checkLinkId(articulation, linkB);
	articulation.selfCollisionLinkPairs.push_back({linkA, linkB});
}

void setBasePoseFromPython(
	Articulation& articulation, const py::array& positionArray, const py::array& orientationArray) {
	// position is p_WBase and orientation is q_WBase (base -> world).
	articulation.basePoseWorld.p = checkedVec3(positionArray, "position");
	articulation.basePoseWorld.q = checkedQuaternion(orientationArray, "orientation");
	articulation.updateKinematics();
}

void setGravityFromPython(SimulationSettings& settings, const py::array& gravityArray) {
	settings.gravity = checkedVec3(gravityArray, "gravity");
}

void setGroundNormalFromPython(SimulationSettings& settings, const py::array& normalArray) {
	const Vec3 normal = checkedVec3(normalArray, "ground_normal");
	if (normal.squaredNorm() == 0.0f) {
		throw py::value_error("ground_normal must have nonzero length");
	}
	settings.groundNormal = normal.normalized();
}

void setContactOffsetFromPython(BodyProperties& properties, float offset) {
	offset = checkedNonnegativeFloat(offset, "contact_offset");
	if (offset < properties.collisionShape.restOffset) {
		throw py::value_error("contact_offset must be greater than or equal to rest_offset");
	}
	properties.collisionShape.contactOffset = offset;
}

void setRestOffsetFromPython(BodyProperties& properties, float offset) {
	offset = checkedFiniteFloat(offset, "rest_offset");
	if (offset > properties.collisionShape.contactOffset) {
		throw py::value_error("rest_offset must be less than or equal to contact_offset");
	}
	properties.collisionShape.restOffset = offset;
}

void setJointPositionTargetsFromPython(
	Articulation& articulation, const py::array& targetPositions) {
	const int dofCount = activeDofCount(articulation);
	const Eigen::VectorXf positions =
		checkedFloatVector(targetPositions, dofCount, "target_positions");
	setJointPositionTargets(articulation, positions);
}

void setJointStateFromPython(
	Articulation& articulation, const py::array& positionsArray, const py::array& velocitiesArray) {
	const int dofCount = activeDofCount(articulation);
	const Eigen::VectorXf positions = checkedFloatVector(positionsArray, dofCount, "positions");
	const Eigen::VectorXf velocities = checkedFloatVector(velocitiesArray, dofCount, "velocities");
	setActiveJointState(articulation, positions, velocities);
}

py::tuple linkPoseFromPython(const Articulation& articulation, int linkId) {
	checkLinkId(articulation, linkId);
	// Return (p_WL, q_WL): link origin in world and link components -> world components.
	const Transform3 pose = linkPose(articulation, linkId);
	return py::make_tuple(arrayFromVec3(pose.p), arrayFromQuat(pose.q));
}

RigidBody makeRigidBody(const BodyProperties& properties) {
	if (!(properties.mass > 0.0f)) {
		throw py::value_error("a rigid body must have positive mass");
	}
	RigidBody body;
	body.properties = properties;
	body.updateDerivedQuantities();
	return body;
}

void setRigidBodyStateFromPython(RigidBody& body,
	const py::array& positionArray,
	const py::array& orientationArray,
	const py::array& linearVelocityArray,
	const py::array& angularVelocityArray) {
	// Pose is T_WB; both velocity arrays are resolved in world W.
	Transform3 pose = identityTransform3();
	pose.p = checkedVec3(positionArray, "position");
	pose.q = checkedQuaternion(orientationArray, "orientation");
	setRigidBodyState(body,
		pose,
		checkedVec3(linearVelocityArray, "linear_velocity"),
		checkedVec3(angularVelocityArray, "angular_velocity"));
}

StepStatus stepFromPython(Simulation& simulation) {
	py::gil_scoped_release release;
	return simulation.step();
}

py::tuple articulationRigidBodyContactsFromPython(Simulation& simulation, int linkId) {
	// Return world-resolved normal forces acting on the requested articulation
	// link and the corresponding articulation-link witness positions in world.
	checkLinkId(simulation.articulation, linkId);
	const ContactBody articulationBody =
		makeArticulationLinkContactBody(&simulation.articulation, linkId);
	const ContactBody rigidBody = makeRigidContactBody(&simulation.rigidBody);

	int contactCount = 0;
	for (const ContactPoint& contact : simulation.scratch.contacts) {
		if (contact.normalLambda <= 0.0f) {
			continue;
		}
		const bool articulationIsBodyA = sameContactBody(articulationBody, contact.bodyA)
			&& sameContactBody(rigidBody, contact.bodyB);
		const bool articulationIsBodyB = sameContactBody(articulationBody, contact.bodyB)
			&& sameContactBody(rigidBody, contact.bodyA);
		contactCount += articulationIsBodyA || articulationIsBodyB ? 1 : 0;
	}

	py::array_t<float> forces({contactCount, 3});
	py::array_t<float> positions({contactCount, 3});
	float* forceData = forces.mutable_data();
	float* positionData = positions.mutable_data();
	int contactIndex = 0;
	for (const ContactPoint& contact : simulation.scratch.contacts) {
		if (contact.normalLambda <= 0.0f) {
			continue;
		}
		const bool articulationIsBodyA = sameContactBody(articulationBody, contact.bodyA)
			&& sameContactBody(rigidBody, contact.bodyB);
		const bool articulationIsBodyB = sameContactBody(articulationBody, contact.bodyB)
			&& sameContactBody(rigidBody, contact.bodyA);
		if (!articulationIsBodyA && !articulationIsBodyB) {
			continue;
		}

		const Vec3 force = (articulationIsBodyA ? contact.normalWorld : -contact.normalWorld)
			* (contact.normalLambda / simulation.settings.physicsDt);
		const Vec3& position = articulationIsBodyA ? contact.pointAWorld : contact.pointBWorld;
		std::copy(force.data(), force.data() + 3, forceData + 3 * contactIndex);
		std::copy(position.data(), position.data() + 3, positionData + 3 * contactIndex);
		++contactIndex;
	}
	return py::make_tuple(forces, positions);
}

PYBIND11_MODULE(_nanosim, module) {
	module.doc() = "NanoSim fixed-scope physics engine";

	py::enum_<StepStatus>(module, "StepStatus")
		.value("OK", StepStatus::Ok)
		.value("NON_FINITE_STATE", StepStatus::NonFiniteState);
	py::enum_<SolverType>(module, "SolverType")
		.value("PGS", SolverType::PGS)
		.value("TGS", SolverType::TGS);
	py::enum_<ContactResponseMode>(module, "ContactResponseMode")
		.value("K_MATRIX", ContactResponseMode::KMatrix)
		.value("IMPULSE_RESPONSE_BASIS", ContactResponseMode::ImpulseResponseBasis);
	py::enum_<MaterialCombineMode>(module, "MaterialCombineMode")
		.value("AVERAGE", MaterialCombineMode::Average)
		.value("MINIMUM", MaterialCombineMode::Minimum)
		.value("MULTIPLY", MaterialCombineMode::Multiply)
		.value("MAXIMUM", MaterialCombineMode::Maximum);

	py::class_<ContactMaterial>(module, "ContactMaterial")
		.def_readwrite("static_friction", &ContactMaterial::staticFriction)
		.def_readwrite("dynamic_friction", &ContactMaterial::dynamicFriction)
		.def_readwrite("restitution", &ContactMaterial::restitution)
		.def_readwrite("friction_combine_mode", &ContactMaterial::frictionCombineMode)
		.def_readwrite("restitution_combine_mode", &ContactMaterial::restitutionCombineMode);

	py::class_<PGSSolverSettings>(module, "PGSSolverSettings")
		.def_readwrite("position_iterations", &PGSSolverSettings::positionIterations)
		.def_readwrite("velocity_iterations", &PGSSolverSettings::velocityIterations)
		.def_readwrite("contact_baumgarte", &PGSSolverSettings::contactBaumgarte)
		.def_readwrite("contact_penetration_slop", &PGSSolverSettings::contactPenetrationSlop)
		.def_readwrite(
			"restitution_velocity_threshold", &PGSSolverSettings::restitutionVelocityThreshold)
		.def_readwrite(
			"maximum_depenetration_velocity", &PGSSolverSettings::maximumDepenetrationVelocity)
		.def_readwrite("joint_limit_erp", &PGSSolverSettings::jointLimitErp);

	py::class_<TGSSolverSettings>(module, "TGSSolverSettings")
		.def_readwrite("position_iterations", &TGSSolverSettings::positionIterations)
		.def_readwrite("velocity_iterations", &TGSSolverSettings::velocityIterations)
		.def_readwrite(
			"restitution_velocity_threshold", &TGSSolverSettings::restitutionVelocityThreshold)
		.def_readwrite(
			"maximum_depenetration_velocity", &TGSSolverSettings::maximumDepenetrationVelocity);

	py::class_<ContactManifoldSettings>(module, "ContactManifoldSettings")
		.def_readwrite("match_distance", &ContactManifoldSettings::matchDistance)
		.def_readwrite("breaking_threshold", &ContactManifoldSettings::breakingThreshold)
		.def_readwrite("min_normal_dot", &ContactManifoldSettings::minNormalDot)
		.def_readwrite(
			"min_friction_patch_normal_dot", &ContactManifoldSettings::minFrictionPatchNormalDot)
		.def_readwrite("warm_start_factor", &ContactManifoldSettings::warmStartFactor)
		.def_readwrite(
			"friction_anchor_bias_factor", &ContactManifoldSettings::frictionAnchorBiasFactor)
		.def_readwrite("max_points_per_manifold", &ContactManifoldSettings::maxPointsPerManifold);

	py::class_<SimulationSettings>(module, "SimulationSettings")
		.def(py::init<>())
		.def_readwrite("physics_dt", &SimulationSettings::physicsDt)
		.def_property(
			"gravity",
			[](const SimulationSettings& settings) { return arrayFromVec3(settings.gravity); },
			&setGravityFromPython)
		.def_readwrite(
			"rigid_body_momentum_damping_rate", &SimulationSettings::rigidBodyMomentumDampingRate)
		.def_readwrite("solver_type", &SimulationSettings::solverType)
		.def_readwrite("contact_response_mode", &SimulationSettings::contactResponseMode)
		.def_property_readonly(
			"pgs",
			[](SimulationSettings& settings) -> PGSSolverSettings& { return settings.pgs; },
			py::return_value_policy::reference_internal)
		.def_property_readonly(
			"tgs",
			[](SimulationSettings& settings) -> TGSSolverSettings& { return settings.tgs; },
			py::return_value_policy::reference_internal)
		.def_property_readonly(
			"contact_manifold",
			[](SimulationSettings& settings) -> ContactManifoldSettings& {
				return settings.contactManifold;
			},
			py::return_value_policy::reference_internal)
		.def_property(
			"ground_normal",
			[](const SimulationSettings& settings) { return arrayFromVec3(settings.groundNormal); },
			&setGroundNormalFromPython)
		.def_readwrite("ground_offset", &SimulationSettings::groundOffset)
		.def_property_readonly(
			"ground_material",
			[](SimulationSettings& settings) -> ContactMaterial& {
				return settings.groundMaterial;
			},
			py::return_value_policy::reference_internal);

	py::class_<BodyProperties>(module, "BodyProperties")
		.def_property(
			"contact_offset",
			[](const BodyProperties& properties) {
				return properties.collisionShape.contactOffset;
			},
			&setContactOffsetFromPython)
		.def_property(
			"rest_offset",
			[](const BodyProperties& properties) { return properties.collisionShape.restOffset; },
			&setRestOffsetFromPython)
		.def_property_readonly(
			"material",
			[](BodyProperties& properties) -> ContactMaterial& {
				return properties.collisionShape.material;
			},
			py::return_value_policy::reference_internal)
		.def_readwrite("max_contact_impulse", &BodyProperties::maxContactImpulse);
	module.def("make_box_body_properties",
		&makeBoxBodyPropertiesFromPython,
		py::arg("mass"),
		py::arg("half_extents"));
	module.def("make_capsule_body_properties",
		&makeCapsuleBodyPropertiesFromPython,
		py::arg("mass"),
		py::arg("half_length"),
		py::arg("radius"));

	py::class_<Joint>(module, "Joint")
		.def_property(
			"limit_lower",
			[](const Joint& joint) { return joint.limitLower[0]; },
			[](Joint& joint, float value) { joint.setLimitLower(0, value); })
		.def_property(
			"limit_upper",
			[](const Joint& joint) { return joint.limitUpper[0]; },
			[](Joint& joint, float value) { joint.setLimitUpper(0, value); })
		.def_property(
			"kp",
			[](const Joint& joint) { return joint.kp[0]; },
			[](Joint& joint, float value) { joint.kp[0] = value; })
		.def_property(
			"kd",
			[](const Joint& joint) { return joint.kd[0]; },
			[](Joint& joint, float value) { joint.kd[0] = value; })
		.def_property(
			"drive_max_force",
			[](const Joint& joint) { return joint.driveMaxForce[0]; },
			[](Joint& joint, float value) { joint.driveMaxForce[0] = value; })
		.def_property(
			"max_joint_velocity",
			[](const Joint& joint) { return joint.maxJointVelocity[0]; },
			[](Joint& joint, float value) { joint.maxJointVelocity[0] = value; })
		.def_property(
			"static_friction_effort",
			[](const Joint& joint) { return joint.staticFrictionEffort[0]; },
			[](Joint& joint, float value) { joint.staticFrictionEffort[0] = value; })
		.def_property(
			"dynamic_friction_effort",
			[](const Joint& joint) { return joint.dynamicFrictionEffort[0]; },
			[](Joint& joint, float value) { joint.dynamicFrictionEffort[0] = value; })
		.def_property(
			"viscous_friction_coefficient",
			[](const Joint& joint) { return joint.viscousFrictionCoefficient[0]; },
			[](Joint& joint, float value) { joint.viscousFrictionCoefficient[0] = value; })
		.def_property(
			"armature",
			[](const Joint& joint) { return joint.armature[0]; },
			[](Joint& joint, float value) { joint.armature[0] = value; })
		.def_property(
			"limits_enabled",
			[](const Joint& joint) { return joint.limitsEnabled[0]; },
			[](Joint& joint, bool value) { joint.limitsEnabled[0] = value; })
		.def_property(
			"motor_enabled",
			[](const Joint& joint) { return joint.motorEnabled[0]; },
			[](Joint& joint, bool value) { joint.motorEnabled[0] = value; });
	module.def("make_revolute_joint",
		&makeRevoluteJointFromPython,
		py::arg("axis"),
		py::arg("parent_com_to_joint"),
		py::arg("joint_to_child_com"));

	py::class_<Articulation>(module, "Articulation")
		.def(py::init<>())
		.def_property(
			"cfm_scale",
			[](const Articulation& articulation) { return articulation.cfmScale; },
			[](Articulation& articulation, float value) {
				articulation.cfmScale = checkedNonnegativeFloat(value, "cfm_scale");
			})
		.def("add_link",
			&addPhysicalLinkFromPython,
			py::arg("parent_link"),
			py::arg("properties"),
			py::arg("joint"))
		.def(
			"add_virtual_link", &addVirtualLinkFromPython, py::arg("parent_link"), py::arg("joint"))
		.def("add_self_collision_pair",
			&addSelfCollisionPairFromPython,
			py::arg("link_a"),
			py::arg("link_b"))
		.def("set_base_pose", &setBasePoseFromPython, py::arg("position"), py::arg("orientation"))
		.def_property_readonly("joint_positions",
			[](const Articulation& articulation) {
				return arrayFromEigenVector(activeJointState(articulation).positions);
			})
		.def_property_readonly("joint_velocities",
			[](const Articulation& articulation) {
				return arrayFromEigenVector(activeJointState(articulation).velocities);
			})
		.def_property_readonly("position_lower",
			[](const Articulation& articulation) {
				return arrayFromEigenVector(activeJointPositionLimits(articulation).lower);
			})
		.def_property_readonly("position_upper",
			[](const Articulation& articulation) {
				return arrayFromEigenVector(activeJointPositionLimits(articulation).upper);
			})
		.def("link_pose", &linkPoseFromPython, py::arg("link_id"))
		.def("set_joint_position_targets",
			&setJointPositionTargetsFromPython,
			py::arg("target_positions"))
		.def("set_joint_state",
			&setJointStateFromPython,
			py::arg("positions"),
			py::arg("velocities"));

	py::class_<RigidBody>(module, "RigidBody")
		.def(py::init(&makeRigidBody), py::arg("properties"))
		.def_property_readonly("position",
			[](const RigidBody& body) { return arrayFromVec3(rigidBodyState(body).pose.p); })
		.def_property_readonly("orientation",
			[](const RigidBody& body) { return arrayFromQuat(rigidBodyState(body).pose.q); })
		.def_property_readonly("linear_velocity",
			[](const RigidBody& body) {
				return arrayFromVec3(rigidBodyState(body).linearVelocity);
			})
		.def_property_readonly("angular_velocity",
			[](const RigidBody& body) {
				return arrayFromVec3(rigidBodyState(body).angularVelocity);
			})
		.def("set_state",
			&setRigidBodyStateFromPython,
			py::arg("position"),
			py::arg("orientation"),
			py::arg("linear_velocity"),
			py::arg("angular_velocity"));

	py::class_<Simulation>(module, "Simulation")
		.def(py::init<Articulation, RigidBody, const SimulationSettings&>(),
			py::arg("articulation"),
			py::arg("rigid_body"),
			py::arg("settings") = SimulationSettings{})
		.def("clear_transient_state", &Simulation::clearTransientState)
		.def("step", &stepFromPython)
		.def("articulation_rigid_body_contacts",
			&articulationRigidBodyContactsFromPython,
			py::arg("link_id"))
		.def_property_readonly(
			"articulation",
			[](Simulation& simulation) -> Articulation& { return simulation.articulation; },
			py::return_value_policy::reference_internal)
		.def_property_readonly(
			"rigid_body",
			[](Simulation& simulation) -> RigidBody& { return simulation.rigidBody; },
			py::return_value_policy::reference_internal)
		.def_property_readonly("physics_dt",
			[](const Simulation& simulation) { return simulation.settings.physicsDt; });
}
