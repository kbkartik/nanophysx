#pragma once

#include <stdexcept>

#include "cube_model.h"
#include "hand_model.h"
#include "solver.h"

// Owns the writable state for one pinch and lift simulation.
struct NanoPinchLiftCore {
	SimulationSettings settings;
	Articulation hand = makeRightHand();
	RigidBody cube = makeCubeModel();
	ContactManifoldCache manifolds;
	SimulationScratch scratch;

	NanoPinchLiftCore(SolverType solverType = SolverType::PGS,
		int pgsPositionIterations = SOLVER_POSITION_ITERATIONS,
		int pgsVelocityIterations = SOLVER_VELOCITY_ITERATIONS,
		int tgsPositionIterations = TGS_POSITION_ITERATIONS,
		int tgsVelocityIterations = TGS_VELOCITY_ITERATIONS) {
		if (pgsPositionIterations < 1 || pgsVelocityIterations < 1 || tgsPositionIterations < 1
			|| tgsVelocityIterations < 1) {
			throw std::invalid_argument("solver iteration counts must be positive");
		}
		settings.solverType = solverType;
		settings.pgs.positionIterations = pgsPositionIterations;
		settings.pgs.velocityIterations = pgsVelocityIterations;
		settings.tgs.positionIterations = tgsPositionIterations;
		settings.tgs.velocityIterations = tgsVelocityIterations;
		manifolds.settings = settings.contactManifold;
	}

	void clearTransientState() {
		::clearTransientState(manifolds, hand, cube);
	}

	StepStatus step() {
		return stepSimulation(manifolds, hand, cube, settings, scratch);
	}
};
