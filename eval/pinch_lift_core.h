#pragma once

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

	NanoPinchLiftCore() {
		manifolds.settings = settings.contactManifold;
	}

	void clearTransientState() {
		::clearTransientState(manifolds, hand, cube);
	}

	StepStatus step() {
		return stepPGS(manifolds, hand, cube, settings, scratch);
	}
};
