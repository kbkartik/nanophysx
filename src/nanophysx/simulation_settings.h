#pragma once

#include <Eigen/Core>

#include "contact_material.h"

// Values consumed together by one PGS solve.
struct PGSSolverSettings {
	int positionIterations = 50;
	int velocityIterations = 1;
	float contactBaumgarte = 0.4f;
	float contactPenetrationSlop = 0.001f;
	float restitutionVelocityThreshold = 2.0f;
	float maximumDepenetrationVelocity = 3.0f;
	float jointLimitErp = 0.8f;
};

// Values consumed together by one temporal Gauss-Seidel solve.
struct TGSSolverSettings {
	int positionIterations = 4;
	int velocityIterations = 1;
	float restitutionVelocityThreshold = 2.0f;
	float maximumDepenetrationVelocity = 3.0f;
};

enum class SolverType {
	PGS = 0,
	TGS = 1,
};

enum class ContactResponseMode {
	KMatrix,
	ImpulseResponseBasis,
};

// Values controlling contact persistence between physics steps.
struct ContactManifoldSettings {
	float matchDistance = 0.0005f;
	float breakingThreshold = 0.0005f;
	float minNormalDot = 0.95f;
	float minFrictionPatchNormalDot = 0.999f;
	float warmStartFactor = 0.0f;
	float frictionAnchorBiasFactor = 1.0f;
	int maxPointsPerManifold = 4;
};

// Complete runtime physics and solver configuration for one simulation.
// Model construction, controls, and application behavior are owned elsewhere.
struct SimulationSettings {
	float physicsDt = 0.002f;
	Eigen::Vector3f gravity = Eigen::Vector3f(0.0f, 0.0f, -9.81f);	// Resolved in world.
	float rigidBodyMomentumDampingRate = 0.1f;
	SolverType solverType = SolverType::PGS;
	ContactResponseMode contactResponseMode = ContactResponseMode::KMatrix;
	PGSSolverSettings pgs;
	TGSSolverSettings tgs;
	ContactManifoldSettings contactManifold;
	// World plane coefficients satisfy dot(position_W, groundNormal_W) = groundOffset.
	// Collision normalizes both coefficients together.
	Eigen::Vector3f groundNormal = Eigen::Vector3f(0.0f, 0.0f, 1.0f);
	float groundOffset = 0.0f;
	ContactMaterial groundMaterial;
};
