#pragma once

#include "solver.h"

// Runtime state for one articulation, one rigid body, and the fixed ground plane.
struct Simulation {
	SimulationSettings settings;
	Articulation articulation;
	RigidBody rigidBody;
	ContactManifoldCache manifolds;
	SimulationScratch scratch;

	Simulation(Articulation articulationValue,
		RigidBody rigidBodyValue,
		const SimulationSettings& settingsValue = {})
		: settings(settingsValue), articulation(articulationValue), rigidBody(rigidBodyValue) {
		// Establish the derived-pose invariant even when a C++ caller changed public
		// articulation state directly before transferring it into the simulation.
		articulation.updateKinematics();
		manifolds.settings = settings.contactManifold;
	}
	Simulation(const Simulation&) = delete;
	Simulation& operator=(const Simulation&) = delete;
	Simulation(Simulation&&) = delete;
	Simulation& operator=(Simulation&&) = delete;

	void clearTransientState() {
		::clearTransientState(manifolds, articulation, rigidBody);
		scratch = SimulationScratch{};
	}

	StepStatus step() {
		return stepSimulation(manifolds, articulation, rigidBody, settings, scratch);
	}
};
