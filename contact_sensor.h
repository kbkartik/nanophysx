#pragma once

#include <array>
#include <limits>
#include <vector>

#include "contact_manifold.h"

static constexpr int CONTACT_SENSOR_POINT_CAPACITY = 2;

// Reports solved normal force and force-bearing contact positions for one filtered body pair.
struct ContactSensor {
	Vec3 normalForceWorld = Vec3::Zero();
	std::array<Vec3, CONTACT_SENSOR_POINT_CAPACITY> contactPositionsWorld;

	ContactSensor() {
		clear();
	}

	void clear() {
		normalForceWorld.setZero();
		const float nan = std::numeric_limits<float>::quiet_NaN();
		for (Vec3& position : contactPositionsWorld) {
			position.setConstant(nan);
		}
	}

	void update(const std::vector<ContactPoint>& contacts,
		const ContactBody& sensorBody,
		const ContactBody& filterBody,
		float dt) {
		clear();
		int positionCount = 0;
		for (const ContactPoint& contact : contacts) {
			if (contact.normalLambda <= 0.0f) {
				continue;
			}

			const bool sensorIsBodyA = sameContactBody(sensorBody, contact.bodyA)
				&& sameContactBody(filterBody, contact.bodyB);
			const bool sensorIsBodyB = sameContactBody(sensorBody, contact.bodyB)
				&& sameContactBody(filterBody, contact.bodyA);
			if (!sensorIsBodyA && !sensorIsBodyB) {
				continue;
			}

			const Vec3 forceDirection = sensorIsBodyA ? contact.normalWorld : -contact.normalWorld;
			normalForceWorld += forceDirection * (contact.normalLambda / dt);
			if (positionCount < CONTACT_SENSOR_POINT_CAPACITY) {
				contactPositionsWorld[positionCount] =
					sensorIsBodyA ? contact.pointAWorld : contact.pointBWorld;
				++positionCount;
			}
		}
	}
};
