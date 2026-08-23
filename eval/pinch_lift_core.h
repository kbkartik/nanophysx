#pragma once

#include <array>
#include <stdexcept>
#include <string>

#include "contact_sensor.h"
#include "cube_model.h"
#include "hand_model.h"
#include "solver.h"

static constexpr int FINGERTIP_CONTACT_SENSOR_COUNT = 2;

// Owns the writable state for one pinch and lift simulation.
struct NanoPinchLiftCore {
	SimulationSettings settings;
	Articulation hand = makeRightHand();
	RigidBody cube = makeCubeModel();
	ContactManifoldCache manifolds;
	SimulationScratch scratch;
	std::array<ContactSensor, FINGERTIP_CONTACT_SENSOR_COUNT> contactSensors;
	std::array<int, FINGERTIP_CONTACT_SENSOR_COUNT> contactSensorLinkIds;

	NanoPinchLiftCore(
		std::array<std::string, FINGERTIP_CONTACT_SENSOR_COUNT> contactSensorLinkNames,
		SolverType solverType = SolverType::PGS,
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
		for (int sensorIndex = 0; sensorIndex < FINGERTIP_CONTACT_SENSOR_COUNT; ++sensorIndex) {
			contactSensorLinkIds[sensorIndex] =
				handPhysicalLinkId(contactSensorLinkNames[sensorIndex]);
		}
	}

	void clearTransientState() {
		::clearTransientState(manifolds, hand, cube);
		for (ContactSensor& sensor : contactSensors) {
			sensor.clear();
		}
	}

	StepStatus step() {
		const StepStatus status = stepSimulation(manifolds, hand, cube, settings, scratch);
		if (status != StepStatus::Ok) {
			for (ContactSensor& sensor : contactSensors) {
				sensor.clear();
			}
			return status;
		}

		const ContactBody cubeBody = makeRigidContactBody(&cube);
		for (int sensorIndex = 0; sensorIndex < FINGERTIP_CONTACT_SENSOR_COUNT; ++sensorIndex) {
			const ContactBody fingertipBody =
				makeArticulationLinkContactBody(&hand, contactSensorLinkIds[sensorIndex]);
			contactSensors[sensorIndex].update(
				scratch.contacts, fingertipBody, cubeBody, settings.physicsDt);
		}
		return status;
	}
};
