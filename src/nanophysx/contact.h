#pragma once

#include <algorithm>
#include <cmath>
#include <limits>

#include "dynamics.h"
#include "types.h"

namespace nanophysx {

// Contact materials, body access and current-step normal and friction preparation.
// Read persistent history without changing it. Solver schedules apply impulses.

// World normal forces and witness positions on the requested link against the free body.
inline void articulationRigidBodyContacts(const Simulation& sim,
	int linkId,
	Eigen::MatrixXf& forces,
	Eigen::MatrixXf& positions,
	bool collectPositions = true) {
	const int rigidBody = jointCount(sim.model);
	int count = 0;
	for (const Contact& contact : sim.data.contacts) {
		if (contact.normalImpulse <= 0.0f) {
			continue;
		}
		if ((contact.bodyA == linkId && contact.bodyB == rigidBody)
			|| (contact.bodyB == linkId && contact.bodyA == rigidBody)) {
			++count;
		}
	}
	forces.resize(count, 3);
	if (collectPositions) {
		positions.resize(count, 3);
	}
	int index = 0;
	for (const Contact& contact : sim.data.contacts) {
		if (contact.normalImpulse <= 0.0f) {
			continue;
		}
		const bool linkIsBodyA = contact.bodyA == linkId && contact.bodyB == rigidBody;
		const bool linkIsBodyB = contact.bodyB == linkId && contact.bodyA == rigidBody;
		if (!linkIsBodyA && !linkIsBodyB) {
			continue;
		}
		const Vec3 force = (linkIsBodyA ? contact.normalWorld : -contact.normalWorld)
			* (contact.normalImpulse / sim.settings.physicsDt);
		forces.row(index) = force.transpose();
		if (collectPositions) {
			positions.row(index) = (linkIsBodyA ? contact.pointAWorld : contact.pointBWorld).transpose();
		}
		++index;
	}
}

// Combine surface materials.

inline MaterialCombineMode combineMaterialMode(MaterialCombineMode a, MaterialCombineMode b) {
	return static_cast<int>(a) >= static_cast<int>(b) ? a : b;
}

inline float combineMaterialValue(float a, float b, MaterialCombineMode mode) {
	switch (mode) {
		case MaterialCombineMode::Average:
			return 0.5f * (a + b);
		case MaterialCombineMode::Minimum:
			return std::min(a, b);
		case MaterialCombineMode::Multiply:
			return a * b;
		case MaterialCombineMode::Maximum:
			return std::max(a, b);
	}
	return 0.0f;
}

// Combine surface inputs directly into the contact for this ordered body pair.
inline void setContactMaterial(Contact& contact, const Model& model, int bodyA, int bodyB) {
	const Body& a = model.bodies[bodyA];
	const float staticB = bodyB < 0 ? model.groundStaticFriction : model.bodies[bodyB].staticFriction;
	const float dynamicB = bodyB < 0 ? model.groundDynamicFriction : model.bodies[bodyB].dynamicFriction;
	const float restitutionB = bodyB < 0 ? model.groundRestitution : model.bodies[bodyB].restitution;
	const MaterialCombineMode frictionMode = combineMaterialMode(
		a.frictionCombineMode, bodyB < 0 ? model.groundFrictionCombineMode : model.bodies[bodyB].frictionCombineMode);
	const MaterialCombineMode restitutionMode = combineMaterialMode(a.restitutionCombineMode,
		bodyB < 0 ? model.groundRestitutionCombineMode : model.bodies[bodyB].restitutionCombineMode);
	contact.muDynamic = std::max(combineMaterialValue(a.dynamicFriction, dynamicB, frictionMode), 0.0f);
	contact.muStatic = std::max(combineMaterialValue(a.staticFriction, staticB, frictionMode), contact.muDynamic);
	contact.restitution = combineMaterialValue(a.restitution, restitutionB, restitutionMode);
}

// Ground uses -1; all other bodies use their index in Model.
inline float bodyMaxContactImpulse(const Simulation& sim, int body) {
	return body < 0 ? std::numeric_limits<float>::infinity() : sim.model.bodies[body].maxContactImpulse;
}
inline float defaultMaxContactImpulse(const Simulation& sim, int bodyA, int bodyB) {
	return std::min(bodyMaxContactImpulse(sim, bodyA), bodyMaxContactImpulse(sim, bodyB));
}
inline Vec3 bodyLocalPoint(const Simulation& sim, int body, const Vec3& pointWorld) {
	if (body < 0)
		return pointWorld;
	const Transform3& pose = bodyPose(sim, body);
	const Mat3 rotation = quatToMat3(pose.q.conjugate());
	return rotation * (pointWorld - pose.p);
}
inline Vec3 bodyWorldPoint(const Simulation& sim, int body, const Vec3& pointLocal) {
	if (body < 0)
		return pointLocal;
	return transformPoint(bodyPose(sim, body), pointLocal);
}
inline Vec3 bodyLocalVector(const Simulation& sim, int body, const Vec3& vectorWorld) {
	if (body < 0)
		return vectorWorld;
	return quatToMat3(bodyPose(sim, body).q.conjugate()) * vectorWorld;
}
inline Vec3 bodyWorldVector(const Simulation& sim, int body, const Vec3& vectorLocal) {
	if (body < 0)
		return vectorLocal;
	return quatToMat3(bodyPose(sim, body).q) * vectorLocal;
}
inline Vec3 frictionImpulseWorld(const ContactConstraint& group, int anchor) {
	return group.frictionTangent0World[anchor] * group.frictionImpulse0[anchor]
		+ group.frictionTangent1World[anchor] * group.frictionImpulse1[anchor];
}

inline void buildWorldTangents(const SolverSettings& settings,
	const Vec3& normalWorld,
	const Vec3& tangentHintWorld,
	Vec3& tangent0World,
	Vec3& tangent1World) {
	const Vec3 n = normalizedOrZero(normalWorld, settings.minNormalizedVectorSquaredNorm);
	if (n.squaredNorm() == 0.0f) {
		tangent0World = Vec3(1.0f, 0.0f, 0.0f);
		tangent1World = Vec3(0.0f, 1.0f, 0.0f);
		return;
	}

	// Prefer a tangent aligned with current slip velocity when possible. This
	// makes cached tangent impulses project more predictably frame to frame.
	Vec3 x = tangentHintWorld - n * dot(n, tangentHintWorld);
	if (x.squaredNorm() <= settings.minTangentSquaredNorm) {
		const Vec3 fallback =
			(std::abs(n.z()) < settings.tangentFallbackAxisThreshold) ? Vec3(0.0f, 0.0f, 1.0f) : Vec3(1.0f, 0.0f, 0.0f);
		x = cross(fallback, n);
	}

	tangent0World = normalizedOrZero(x, settings.minNormalizedVectorSquaredNorm);
	tangent1World = cross(n, tangent0World);
}

inline float clampFrictionImpulse(float proposed, float staticLimit, float dynamicLimit) {
	// Inside the static cone, friction can exactly cancel tangent motion. Once
	// outside it, clamp to the smaller dynamic sliding limit.
	if (std::abs(proposed) <= staticLimit) {
		return proposed;
	}
	return std::clamp(proposed, -dynamicLimit, dynamicLimit);
}

// Both response directions use the same regularization for the body pair.
inline float contactConstraintCfm(const Simulation& sim, const ContactManifold& manifold) {
	const int freeBody = jointCount(sim.model);
	const auto& cfm = sim.scratch.dynamics.linkCfm;
	const float a = manifold.bodyA >= 0 && manifold.bodyA < freeBody ? cfm[manifold.bodyA] : 0.0f;
	const float b = manifold.bodyB >= 0 && manifold.bodyB < freeBody ? cfm[manifold.bodyB] : 0.0f;
	return std::max(a, b);
}

// Build patch membership once. Cached patches keep manifold order, including empty ones.
inline void buildContactConstraints(Simulation& sim) {
	const auto& manifolds = sim.data.manifolds;
	const auto& contacts = sim.collision.contacts;
	Constraints& constraints = sim.scratch.constraints;
	auto& groups = constraints.contacts;
	auto& externalContacts = constraints.externalContactIndices;
	auto& groundContacts = constraints.groundContactIndicesByBody;
	const int freeBody = jointCount(sim.model);
	externalContacts.clear();
	groundContacts.resize(freeBody + 1);
	for (auto& indices : groundContacts) {
		indices.clear();
	}
	std::size_t freeBodyGroundIndex = 0;
	int count = 0;
	for (const ContactManifold& manifold : manifolds) {
		count += static_cast<int>(manifold.frictionPatches.size());
	}
	groups.resize(count);
	int groupIndex = 0;
	int contactIndex = 0;
	// Manifold preparation sorted contacts into this same patch order.
	for (int m = 0; m < static_cast<int>(manifolds.size()); ++m) {
		const ContactManifold& manifold = manifolds[m];
		const float cfm = contactConstraintCfm(sim, manifold);
		for (int p = 0; p < static_cast<int>(manifold.frictionPatches.size()); ++p) {
			const int index = groupIndex++;
			ContactConstraint& group = groups[index];
			group.manifoldIndex = m;
			group.patchIndex = p;
			group.cfm = cfm;
			group.contactIndices.clear();
			while (contactIndex < static_cast<int>(contacts.size()) && contacts[contactIndex].manifoldIndex == m
				&& contacts[contactIndex].patchIndex == p) {
				group.contactIndices.push_back(contactIndex++);
			}
			if (group.contactIndices.empty()) {
				continue;
			}
			if (manifold.bodyA < 0 || manifold.bodyB < 0) {
				groundContacts[std::max(manifold.bodyA, manifold.bodyB)].push_back(index);
			} else {
				externalContacts.push_back(index);
				if (manifold.bodyA == freeBody || manifold.bodyB == freeBody) {
					freeBodyGroundIndex = externalContacts.size();
				}
			}
		}
	}
	// The free body meets the ground in the external pass after its dynamic contacts.
	const auto& freeBodyGroundContacts = groundContacts[freeBody];
	externalContacts.insert(
		externalContacts.begin() + freeBodyGroundIndex, freeBodyGroundContacts.begin(), freeBodyGroundContacts.end());
}

inline const CachedFrictionPatch& contactConstraintPatch(const Simulation& sim, const ContactConstraint& group) {
	return sim.data.manifolds[group.manifoldIndex].frictionPatches[group.patchIndex];
}

inline std::array<int, 2> contactConstraintBodies(const Simulation& sim, const ContactConstraint& group) {
	const ContactManifold& manifold = sim.data.manifolds[group.manifoldIndex];
	return {manifold.bodyA, manifold.bodyB};
}

// Each patch shares its supporting normal impulse between its anchors.
inline float frictionAnchorNormalLimit(const ContactConstraint& group, const CachedFrictionPatch& patch) {
	float support = 0.0f;
	for (float impulse : group.normalImpulse)
		support += impulse;
	return patch.anchorCount == 2 ? 0.5f * support : support;
}

// K is temporary preparation work. Keep the existing self-contact response approximation.
inline Mat3 contactResponseMatrix(Simulation& sim,
	int bodyA,
	int bodyB,
	const Vec3& pointA,
	const Vec3& pointB,
	std::array<Eigen::MatrixXf, 2>& jointResponse) {
	// Save articulation point J matrices while combining the two K contributions.
	const Mat3 responseA = computeBodyEffectiveMass(sim, bodyA, pointA, jointResponse[0]);
	return responseA + computeBodyEffectiveMass(sim, bodyB, pointB, jointResponse[1]);
}

inline float contactImpulseResponseAlong(
	const Simulation& sim, int bodyA, int bodyB, const Vec3& pointA, const Vec3& pointB, const Vec3& direction) {
	return bodyImpulseResponseAlong(sim, bodyA, pointA, direction)
		+ bodyImpulseResponseAlong(sim, bodyB, pointB, direction);
}

inline void prepareNormalConstraints(Simulation& sim) {
	const SolverSettings& settings = sim.settings;
	const SolverData& state = sim.scratch.solver;
	const float dt = settings.physicsDt;
	for (ContactConstraint& group : sim.scratch.constraints.contacts) {
		const int count = static_cast<int>(group.contactIndices.size());
		group.normalResponse.resize(count);
		group.normalJointResponse.resize(count);
		group.normalImpulse.resize(count);
		group.normalTargetVelocity.resize(count);
		if (settings.solverType == SolverType::TGS) {
			group.normalLocalA.resize(count);
			group.normalLocalB.resize(count);
			group.normalInitialGeometricError.resize(count);
			group.normalInitialError.resize(count);
			group.normalBiasScale.resize(count);
		} else {
			group.normalBias.resize(count);
			group.restitutionTargetVelocity.resize(count);
		}
		for (int i = 0; i < count; ++i) {
			Contact& contact = sim.collision.contacts[group.contactIndices[i]];
			const Vec3 velocity = relativeContactVelocityWorld(
				sim, contact.bodyA, contact.bodyB, contact.pointAWorld, contact.pointBWorld);
			contact.normalWorld = normalizedOrZero(contact.normalWorld, sim.settings.minNormalizedVectorSquaredNorm);
			if (settings.contactResponseMode == ContactResponseMode::KMatrix) {
				// Save point J and use K for the normal response.
				const Mat3 matrix = contactResponseMatrix(sim,
					contact.bodyA,
					contact.bodyB,
					contact.pointAWorld,
					contact.pointBWorld,
					group.normalJointResponse[i]);
				group.normalResponse[i] = effectiveInvMassAlong(matrix, contact.normalWorld);
			} else {
				// Use Bk for the normal response without forming K.
				group.normalResponse[i] = contactImpulseResponseAlong(
					sim, contact.bodyA, contact.bodyB, contact.pointAWorld, contact.pointBWorld, contact.normalWorld);
			}
			group.normalImpulse[i] =
				group.normalResponse[i] > settings.minEffectiveInverseMass ? contact.normalImpulse : 0.0f;
			const float normalVelocity = dot(velocity, contact.normalWorld);
			const float separationError = contact.separation - contact.restDistance;
			if (settings.solverType == SolverType::TGS) {
				group.normalLocalA[i] = bodyLocalPoint(sim, contact.bodyA, contact.pointAWorld);
				group.normalLocalB[i] = bodyLocalPoint(sim, contact.bodyB, contact.pointBWorld);
				group.normalInitialGeometricError[i] =
					dot(contact.pointAWorld - contact.pointBWorld, contact.normalWorld) - contact.restDistance;
				const bool reachesRestDistance =
					separationError <= 0.0f || separationError + dt * normalVelocity < 0.0f;
				const bool bounce = contact.restitution > 0.0f && reachesRestDistance
					&& normalVelocity < -settings.tgsRestitutionVelocityThreshold;
				const float target = bounce ? -contact.restitution * normalVelocity : 0.0f;
				const float bounceTime = bounce ? dt + separationError / normalVelocity : 0.0f;
				group.normalInitialError[i] = separationError + target * bounceTime;
				group.normalBiasScale[i] =
					separationError > 0.0f ? 1.0f / state.substepDt : state.tgsContactScale / state.substepDt;
				group.normalTargetVelocity[i] = target;
			} else {
				float bias;
				if (contact.separation < contact.restDistance) {
					const float penetration = contact.restDistance - contact.separation;
					const float penetrationBias = settings.pgsContactBaumgarte
						* std::max(penetration - settings.pgsContactPenetrationSlop, 0.0f) / dt;
					bias = std::min(penetrationBias, settings.pgsMaximumDepenetrationVelocity);
				} else {
					bias = -separationError / dt;
				}
				const bool reachesRestDistance =
					contact.separation <= contact.restDistance || separationError + dt * normalVelocity < 0.0f;
				const bool bounce = contact.restitution > 0.0f && reachesRestDistance
					&& normalVelocity < -settings.pgsRestitutionVelocityThreshold;
				group.normalBias[i] = bias;
				group.restitutionTargetVelocity[i] = bounce ? -contact.restitution * normalVelocity : 0.0f;
				group.normalTargetVelocity[i] = bounce ? group.restitutionTargetVelocity[i] : bias;
			}
		}
	}
}

// Use the deepest geometric penetration and the larger radius of each pair.
inline void prepareTorsionalFriction(Simulation& sim, ContactConstraint& group) {
	group.torsionalFrictionScale = 0.0f;
	group.torsionalImpulse = 0.0f;
	if (contactConstraintPatch(sim, group).anchorCount != 1 || group.contactIndices.empty())
		return;
	const auto bodies = contactConstraintBodies(sim, group);
	float radius = 0.0f, minRadius = 0.0f, penetration = 0.0f;
	for (int body : bodies) {
		radius = std::max(
			radius, body < 0 ? sim.model.groundTorsionalPatchRadius : sim.model.bodies[body].torsionalPatchRadius);
		minRadius = std::max(minRadius,
			body < 0 ? sim.model.groundMinTorsionalPatchRadius : sim.model.bodies[body].minTorsionalPatchRadius);
	}
	if (radius == 0.0f && minRadius == 0.0f)
		return;
	for (int index : group.contactIndices)
		penetration = std::max(penetration, -sim.collision.contacts[index].separation);
	group.torsionalFrictionScale = std::max(minRadius, std::sqrt(penetration * radius));
	if (group.torsionalFrictionScale == 0.0f)
		return;
	group.torsionalAxisWorld =
		normalizedOrZero(bodyWorldVector(sim, bodies[0], contactConstraintPatch(sim, group).normalLocalA),
			sim.settings.minNormalizedVectorSquaredNorm);
	group.torsionalResponse = 0.0f;
	group.torsionalJointResponse.setZero(jointCount(sim.model));
	for (int side = 0; side < 2; ++side) {
		const int body = bodies[side];
		if (body < 0)
			continue;
		const Vec3 torque = group.torsionalAxisWorld * (side == 0 ? 1.0f : -1.0f);
		if (body == jointCount(sim.model)) {
			group.torsionalResponse += dot(torque, sim.derived_data.rigidInverseInertiaWorld * torque);
		} else {
			const Vec3 torqueLocal = bodyLocalVector(sim, body, torque);
			const SpatialVec impulse = makeSpatialForce(Vec3::Zero(), torqueLocal);
			SpatialVec response;
			if (sim.settings.contactResponseMode == ContactResponseMode::ImpulseResponseBasis) {
				response = cachedImpulseResponseLocal(sim, body, impulse);
				group.torsionalJointResponse += sim.scratch.dynamics.impulseJointResponseBasis[body] * impulse;
			} else {
				articulationImpulseResponseLocal(sim, body, impulse);
				response = sim.scratch.dynamics.impulseLinkDeltaVelocities[body];
				group.torsionalJointResponse += sim.scratch.dynamics.impulseJointDeltaVelocity;
			}
			group.torsionalResponse += dot(torqueLocal, spatialMotionAngular(response));
		}
	}
}

// Normal warm starting has finished before this prepares any friction anchor.
inline void prepareFrictionConstraints(Simulation& sim) {
	const auto& settings = sim.settings;
	for (ContactConstraint& group : sim.scratch.constraints.contacts) {
		prepareTorsionalFriction(sim, group);
		const CachedFrictionPatch& patch = contactConstraintPatch(sim, group);
		if (patch.anchorCount == 0) {
			continue;
		}
		const auto bodies = contactConstraintBodies(sim, group);
		const float support = frictionAnchorNormalLimit(group, patch);
		const float staticLimit = patch.muStatic * support;
		const float dynamicLimit = patch.muDynamic * support;
		const Vec3 normal = normalizedOrZero(
			bodyWorldVector(sim, bodies[0], patch.normalLocalA), sim.settings.minNormalizedVectorSquaredNorm);
		// Keep the repeated normalizations because their rounding affects friction.
		const Vec3 preparedNormal = normalizedOrZero(normal, sim.settings.minNormalizedVectorSquaredNorm);
		for (int a = 0; a < patch.anchorCount; ++a) {
			const Vec3 pointA = bodyWorldPoint(sim, bodies[0], patch.anchorLocalA[a]);
			const Vec3 pointB = bodyWorldPoint(sim, bodies[1], patch.anchorLocalB[a]);
			group.frictionPointAWorld[a] = pointA;
			group.frictionPointBWorld[a] = pointB;
			const Vec3 velocity = relativeContactVelocityWorld(sim, bodies[0], bodies[1], pointA, pointB);
			buildWorldTangents(
				sim.settings, preparedNormal, velocity, group.frictionTangent0World[a], group.frictionTangent1World[a]);
			if (settings.contactResponseMode == ContactResponseMode::KMatrix) {
				// Save the anchor's point J and use its K for both tangent responses.
				const Mat3 matrix =
					contactResponseMatrix(sim, bodies[0], bodies[1], pointA, pointB, group.frictionJointResponse[a]);
				group.frictionResponse0[a] = effectiveInvMassAlong(matrix, group.frictionTangent0World[a]);
				group.frictionResponse1[a] = effectiveInvMassAlong(matrix, group.frictionTangent1World[a]);
			} else {
				// Query Bk for each tangent response without forming K.
				group.frictionResponse0[a] = contactImpulseResponseAlong(
					sim, bodies[0], bodies[1], pointA, pointB, group.frictionTangent0World[a]);
				group.frictionResponse1[a] = contactImpulseResponseAlong(
					sim, bodies[0], bodies[1], pointA, pointB, group.frictionTangent1World[a]);
			}
			group.frictionBroken[a] = false;
			if (settings.solverType == SolverType::TGS) {
				group.frictionLocalA[a] = bodyLocalPoint(sim, bodies[0], pointA);
				group.frictionLocalB[a] = bodyLocalPoint(sim, bodies[1], pointB);
			} else {
				Vec3 error = pointA - pointB;
				error -= normal * dot(error, normal);
				const float invDt = settings.frictionAnchorBiasFactor / settings.physicsDt;
				group.frictionBias0[a] = dot(error, group.frictionTangent0World[a]) * invDt;
				group.frictionBias1[a] = dot(error, group.frictionTangent1World[a]) * invDt;
			}
			const Vec3 impulse = patch.anchorImpulseWorld[a] * settings.warmStartFactor;
			group.frictionImpulse0[a] = group.frictionResponse0[a] > settings.minEffectiveInverseMass
				? clampFrictionImpulse(dot(impulse, group.frictionTangent0World[a]), staticLimit, dynamicLimit)
				: 0.0f;
			group.frictionImpulse1[a] = group.frictionResponse1[a] > settings.minEffectiveInverseMass
				? clampFrictionImpulse(dot(impulse, group.frictionTangent1World[a]), staticLimit, dynamicLimit)
				: 0.0f;
		}
	}
}

}  // namespace nanophysx
