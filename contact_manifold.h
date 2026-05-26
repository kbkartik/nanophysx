#pragma once

#include <algorithm>
#include <cmath>
#include <vector>

#include "contact_resolution.h"

// Persistent contact points keep contact anchors in local body frames so the
// next frame can warm-start PGS even after the bodies move slightly.
struct CachedContactPoint {
	Vec3 localPointA = Vec3::Zero();
	Vec3 localPointB = Vec3::Zero();
	Vec3 normalWorld = Vec3(0.0f, 0.0f, 1.0f);
	Vec3 pointWorld = Vec3::Zero();

	float penetration = 0.0f;
	float normalLambda = 0.0f;
	Vec3 tangentImpulseWorld = Vec3::Zero();
	int lifeTime = 0;
	bool matchedThisFrame = false;
};

struct CachedFrictionAnchor {
	Vec3 localPointA = Vec3::Zero();
	Vec3 localPointB = Vec3::Zero();
	Vec3 pointWorld = Vec3::Zero();
	Vec3 tangentImpulseWorld = Vec3::Zero();
};

struct CachedFrictionPatch {
	Vec3 normalWorld = Vec3(0.0f, 0.0f, 1.0f);
	float muStatic = STATIC_FRICTION;
	float muDynamic = DYNAMIC_FRICTION;
	CachedFrictionAnchor anchors[2];
	int anchorCount = 0;
	int contactCount = 0;
	int lifeTime = 0;
	bool matchedThisFrame = false;
};

struct ContactManifold {
	ContactBody bodyA;
	ContactBody bodyB;
	std::vector<CachedContactPoint> points;
	std::vector<CachedFrictionPatch> frictionPatches;
	int lastSeenFrame = -1;
};

struct FrictionAnchorRef {
	ContactPoint contact;
	int manifoldIndex = -1;
	int patchIndex = -1;
	int anchorIndex = -1;
};

inline bool sameContactBody(const ContactBody& a, const ContactBody& b) {
	if (a.type != b.type) {
		return false;
	}

	switch (a.type) {
		case ContactBodyType::Static:
			return true;

		case ContactBodyType::RigidBody:
			return a.rigid == b.rigid;

		case ContactBodyType::ArticulationLink:
			return a.articulation == b.articulation && a.linkId == b.linkId;
	}

	return false;
}

inline bool sameContactPair(const ContactManifold& manifold,
							const ContactPoint& contact) {
	return sameContactBody(manifold.bodyA, contact.bodyA) &&
		   sameContactBody(manifold.bodyB, contact.bodyB);
}

inline Vec3 bodyLocalPoint(const ContactBody& body, const Vec3& pointWorld) {
	switch (body.type) {
		case ContactBodyType::Static:
			return pointWorld;

		case ContactBodyType::RigidBody: {
			const Mat3 worldToBodyR = quatToMat3(body.rigid->orientation.conjugate());
			return worldToBodyR * (pointWorld - body.rigid->position);
		}

		case ContactBodyType::ArticulationLink: {
			const Transform3& linkPose = body.articulation->linkPoseWorld[body.linkId];
			const Mat3 worldToLinkR = quatToMat3(linkPose.q.conjugate());
			return worldToLinkR * (pointWorld - linkPose.p);
		}
	}

	return pointWorld;
}

inline Vec3 bodyWorldPoint(const ContactBody& body, const Vec3& pointLocal) {
	switch (body.type) {
		case ContactBodyType::Static:
			return pointLocal;

		case ContactBodyType::RigidBody:
			return body.rigid->position + rotate(body.rigid->orientation, pointLocal);

		case ContactBodyType::ArticulationLink: {
			const Transform3& linkPose = body.articulation->linkPoseWorld[body.linkId];
			return transformPoint(linkPose, pointLocal);
		}
	}

	return pointLocal;
}

inline CachedContactPoint
makeCachedContactPoint(const ContactPoint& contact) {
	CachedContactPoint cached;
	const Vec3 bodyAPointWorld = contact.pointWorld;
	const Vec3 bodyBPointWorld =
		contact.pointWorld + contact.normalWorld * contact.penetration;

	cached.localPointA = bodyLocalPoint(contact.bodyA, bodyAPointWorld);
	cached.localPointB = bodyLocalPoint(contact.bodyB, bodyBPointWorld);
	cached.normalWorld = normalizedOrZero(contact.normalWorld);
	cached.pointWorld = contact.pointWorld;
	cached.penetration = contact.penetration;
	cached.normalLambda = contact.normalLambda;
	cached.tangentImpulseWorld = contact.tangent0World * contact.frictionLambda0 +
								 contact.tangent1World * contact.frictionLambda1;
	cached.lifeTime = 0;
	cached.matchedThisFrame = true;
	return cached;
}

inline bool sameFrictionCoefficients(float aStatic, float aDynamic,
									 float bStatic, float bDynamic) {
	constexpr float frictionEps = 1.0e-5f;
	return std::abs(aStatic - bStatic) <= frictionEps &&
		   std::abs(aDynamic - bDynamic) <= frictionEps;
}

inline CachedFrictionAnchor
makeCachedFrictionAnchor(const ContactPoint& contact) {
	CachedFrictionAnchor anchor;
	const Vec3 bodyAPointWorld = contact.pointWorld;
	const Vec3 bodyBPointWorld =
		contact.pointWorld + contact.normalWorld * contact.penetration;

	anchor.localPointA = bodyLocalPoint(contact.bodyA, bodyAPointWorld);
	anchor.localPointB = bodyLocalPoint(contact.bodyB, bodyBPointWorld);
	anchor.pointWorld = contact.pointWorld;
	anchor.tangentImpulseWorld = contact.tangent0World * contact.frictionLambda0 +
								 contact.tangent1World * contact.frictionLambda1;
	return anchor;
}

inline bool refreshCachedFrictionAnchor(const ContactManifold& manifold,
										const CachedFrictionPatch& patch,
										CachedFrictionAnchor& anchor,
										float breakingThreshold) {
	const Vec3 pointAWorld = bodyWorldPoint(manifold.bodyA, anchor.localPointA);
	const Vec3 pointBWorld = bodyWorldPoint(manifold.bodyB, anchor.localPointB);
	const Vec3 normalWorld = normalizedOrZero(patch.normalWorld);
	if (normalWorld.squaredNorm() == 0.0f) {
		return false;
	}

	const float separation = dot(pointAWorld - pointBWorld, normalWorld);
	if (separation > breakingThreshold) {
		return false;
	}

	const Vec3 projectedPointA = pointAWorld - normalWorld * separation;
	const Vec3 tangentialDrift = pointBWorld - projectedPointA;
	if (tangentialDrift.squaredNorm() > breakingThreshold * breakingThreshold) {
		return false;
	}

	anchor.pointWorld = pointAWorld;
	return true;
}

inline bool refreshCachedContactPoint(const ContactManifold& manifold,
									  CachedContactPoint& point,
									  float breakingThreshold) {
	// Reproject cached local anchors into world space and reject points that
	// separated or drifted too far tangentially.
	const Vec3 pointAWorld = bodyWorldPoint(manifold.bodyA, point.localPointA);
	const Vec3 pointBWorld = bodyWorldPoint(manifold.bodyB, point.localPointB);
	const Vec3 normalWorld = normalizedOrZero(point.normalWorld);
	if (normalWorld.squaredNorm() == 0.0f) {
		return false;
	}

	const float separation = dot(pointAWorld - pointBWorld, normalWorld);
	if (separation > breakingThreshold) {
		return false;
	}

	const Vec3 projectedPointA = pointAWorld - normalWorld * separation;
	const Vec3 tangentialDrift = pointBWorld - projectedPointA;
	if (tangentialDrift.squaredNorm() > breakingThreshold * breakingThreshold) {
		return false;
	}

	point.pointWorld = pointAWorld;
	point.penetration = std::max(-separation, 0.0f);
	return true;
}

inline ContactPoint makeContactPointFromCached(
	const ContactManifold& manifold, const CachedContactPoint& point,
	int manifoldIndex, int pointIndex, float warmStartFactor) {
	ContactPoint contact;
	contact.bodyA = manifold.bodyA;
	contact.bodyB = manifold.bodyB;
	contact.pointWorld = point.pointWorld;
	contact.normalWorld = point.normalWorld;
	contact.penetration = point.penetration;
	contact.normalLambda = point.normalLambda * warmStartFactor;
	contact.cacheManifoldIndex = manifoldIndex;
	contact.cachePointIndex = pointIndex;
	return contact;
}

struct ContactManifoldCache {
	std::vector<ContactManifold> manifolds;

	float matchDistance = 0.05f;
	float breakingThreshold = 0.03f;
	float minNormalDot = 0.95f;
	float minFrictionPatchNormalDot = 0.999f;
	float warmStartFactor = 0.85f;
	int maxPointsPerManifold = 4;
	int frameIndex = 0;

	int findManifold(const ContactPoint& contact) const {
		for (int i = 0; i < static_cast<int>(manifolds.size()); ++i) {
			if (sameContactPair(manifolds[i], contact)) {
				return i;
			}
		}
		return -1;
	}

	int createManifold(const ContactPoint& contact) {
		ContactManifold manifold;
		manifold.bodyA = contact.bodyA;
		manifold.bodyB = contact.bodyB;
		manifold.lastSeenFrame = frameIndex;
		manifolds.push_back(manifold);
		return static_cast<int>(manifolds.size()) - 1;
	}

	int findMatchingPoint(const ContactManifold& manifold,
						  const ContactPoint& contact) const {
		// Match in both bodies' local spaces, which is more stable than comparing
		// raw world points while bodies are moving.
		const Vec3 localPointA = bodyLocalPoint(contact.bodyA, contact.pointWorld);
		const Vec3 localPointB = bodyLocalPoint(
			contact.bodyB,
			contact.pointWorld + contact.normalWorld * contact.penetration);
		const Vec3 normalWorld = normalizedOrZero(contact.normalWorld);

		const float matchDistance2 = matchDistance * matchDistance;
		float bestDistance2 = matchDistance2;
		int bestIndex = -1;

		for (int i = 0; i < static_cast<int>(manifold.points.size()); ++i) {
			const CachedContactPoint& point = manifold.points[i];
			if (point.matchedThisFrame) {
				continue;
			}

			if (dot(normalWorld, point.normalWorld) < minNormalDot) {
				continue;
			}

			const float distanceA2 = (point.localPointA - localPointA).squaredNorm();
			const float distanceB2 = (point.localPointB - localPointB).squaredNorm();
			const float distance2 = std::min(distanceA2, distanceB2);

			if (distance2 < bestDistance2) {
				bestDistance2 = distance2;
				bestIndex = i;
			}
		}

		return bestIndex;
	}

	int choosePointSlotForInsert(const ContactManifold& manifold,
								 float newPenetration) const {
		if (static_cast<int>(manifold.points.size()) < maxPointsPerManifold) {
			return static_cast<int>(manifold.points.size());
		}

		float shallowestPenetration = newPenetration;
		int shallowestUnmatchedIndex = -1;
		for (int i = 0; i < static_cast<int>(manifold.points.size()); ++i) {
			const CachedContactPoint& point = manifold.points[i];
			if (!point.matchedThisFrame &&
				point.penetration <= shallowestPenetration) {
				shallowestPenetration = point.penetration;
				shallowestUnmatchedIndex = i;
			}
		}

		return shallowestUnmatchedIndex;
	}

	void validateFrictionPatchAnchors(ContactManifold& manifold) const {
		for (CachedFrictionPatch& patch : manifold.frictionPatches) {
			patch.matchedThisFrame = false;
			patch.contactCount = 0;

			int writeIndex = 0;
			for (int anchorIndex = 0; anchorIndex < patch.anchorCount;
				 ++anchorIndex) {
				CachedFrictionAnchor anchor = patch.anchors[anchorIndex];
				if (!refreshCachedFrictionAnchor(manifold, patch, anchor,
												 breakingThreshold)) {
					continue;
				}

				patch.anchors[writeIndex] = anchor;
				++writeIndex;
			}

			patch.anchorCount = writeIndex;
		}
	}

	bool compatibleFrictionPatch(const CachedFrictionPatch& patch,
								 const ContactPoint& contact) const {
		const Vec3 normalWorld = normalizedOrZero(contact.normalWorld);
		return dot(normalWorld, patch.normalWorld) >= minFrictionPatchNormalDot &&
			   sameFrictionCoefficients(patch.muStatic, patch.muDynamic,
										contact.muStatic, contact.muDynamic);
	}

	int findFrictionPatch(const ContactManifold& manifold,
						  const ContactPoint& contact) const {
		for (int patchIndex = 0;
			 patchIndex < static_cast<int>(manifold.frictionPatches.size());
			 ++patchIndex) {
			if (compatibleFrictionPatch(manifold.frictionPatches[patchIndex],
										contact)) {
				return patchIndex;
			}
		}

		return -1;
	}

	int createFrictionPatch(ContactManifold& manifold,
							const ContactPoint& contact) {
		CachedFrictionPatch patch;
		patch.normalWorld = normalizedOrZero(contact.normalWorld);
		patch.muStatic = contact.muStatic;
		patch.muDynamic = contact.muDynamic;
		patch.lifeTime = 0;
		patch.matchedThisFrame = true;
		manifold.frictionPatches.push_back(patch);
		return static_cast<int>(manifold.frictionPatches.size()) - 1;
	}

	Vec3 averagePatchNormal(const std::vector<int>& contactIndices,
							const std::vector<ContactPoint>& contacts) const {
		Vec3 normalSum = Vec3::Zero();
		for (int contactIndex : contactIndices) {
			normalSum += normalizedOrZero(contacts[contactIndex].normalWorld);
		}

		const Vec3 average = normalizedOrZero(normalSum);
		if (average.squaredNorm() == 0.0f) {
			return Vec3(0.0f, 0.0f, 1.0f);
		}
		return average;
	}

	int chooseDeepestContact(const std::vector<int>& contactIndices,
							 const std::vector<ContactPoint>& contacts) const {
		int deepestContactIndex = contactIndices.front();
		float deepestPenetration = contacts[deepestContactIndex].penetration;
		for (int contactIndex : contactIndices) {
			if (contacts[contactIndex].penetration > deepestPenetration) {
				deepestPenetration = contacts[contactIndex].penetration;
				deepestContactIndex = contactIndex;
			}
		}
		return deepestContactIndex;
	}

	int chooseFarthestTangentialContact(
		const std::vector<int>& contactIndices,
		const std::vector<ContactPoint>& contacts, int firstContactIndex,
		const Vec3& patchNormal) const {
		int farthestContactIndex = -1;
		float farthestDistance2 = matchDistance * matchDistance;
		const Vec3 firstPoint = contacts[firstContactIndex].pointWorld;

		for (int contactIndex : contactIndices) {
			if (contactIndex == firstContactIndex) {
				continue;
			}

			Vec3 offset = contacts[contactIndex].pointWorld - firstPoint;
			offset -= patchNormal * dot(offset, patchNormal);
			const float distance2 = offset.squaredNorm();
			if (distance2 > farthestDistance2) {
				farthestDistance2 = distance2;
				farthestContactIndex = contactIndex;
			}
		}

		return farthestContactIndex;
	}

	Vec3 preservedAnchorImpulse(const CachedFrictionAnchor oldAnchors[2],
								int oldAnchorCount,
								const CachedFrictionAnchor& newAnchor) const {
		const float matchDistance2 = matchDistance * matchDistance;
		float bestDistance2 = matchDistance2;
		int bestAnchorIndex = -1;

		for (int anchorIndex = 0; anchorIndex < oldAnchorCount; ++anchorIndex) {
			const float distanceA2 =
				(oldAnchors[anchorIndex].localPointA - newAnchor.localPointA)
					.squaredNorm();
			const float distanceB2 =
				(oldAnchors[anchorIndex].localPointB - newAnchor.localPointB)
					.squaredNorm();
			const float distance2 = std::min(distanceA2, distanceB2);
			if (distance2 < bestDistance2) {
				bestDistance2 = distance2;
				bestAnchorIndex = anchorIndex;
			}
		}

		if (bestAnchorIndex < 0) {
			return Vec3::Zero();
		}
		return oldAnchors[bestAnchorIndex].tangentImpulseWorld;
	}

	void
	rebuildFrictionPatchAnchors(CachedFrictionPatch& patch,
								const std::vector<int>& contactIndices,
								std::vector<ContactPoint>& contacts) const {
		CachedFrictionAnchor oldAnchors[2] = {patch.anchors[0], patch.anchors[1]};
		const int oldAnchorCount = patch.anchorCount;

		patch.contactCount = static_cast<int>(contactIndices.size());
		patch.anchorCount = 0;
		if (contactIndices.empty()) {
			return;
		}

		patch.normalWorld = averagePatchNormal(contactIndices, contacts);
		const int firstContactIndex =
			chooseDeepestContact(contactIndices, contacts);
		const int secondContactIndex = chooseFarthestTangentialContact(
			contactIndices, contacts, firstContactIndex, patch.normalWorld);

		const int selectedContacts[2] = {firstContactIndex, secondContactIndex};
		for (int selectedIndex = 0; selectedIndex < 2; ++selectedIndex) {
			const int contactIndex = selectedContacts[selectedIndex];
			if (contactIndex < 0) {
				continue;
			}

			CachedFrictionAnchor anchor =
				makeCachedFrictionAnchor(contacts[contactIndex]);
			anchor.tangentImpulseWorld =
				preservedAnchorImpulse(oldAnchors, oldAnchorCount, anchor);
			patch.anchors[patch.anchorCount] = anchor;
			contacts[contactIndex].cacheFrictionAnchorIndex = patch.anchorCount;
			++patch.anchorCount;
		}

		for (int contactIndex : contactIndices) {
			contacts[contactIndex].cacheFrictionAnchorIndex =
				nearestFrictionAnchorIndex(patch, contacts[contactIndex].pointWorld);
		}
	}

	int nearestFrictionAnchorIndex(const CachedFrictionPatch& patch,
								   const Vec3& pointWorld) const {
		if (patch.anchorCount == 0) {
			return -1;
		}

		int bestAnchorIndex = 0;
		float bestDistance2 =
			(patch.anchors[0].pointWorld - pointWorld).squaredNorm();
		for (int anchorIndex = 1; anchorIndex < patch.anchorCount; ++anchorIndex) {
			const float distance2 =
				(patch.anchors[anchorIndex].pointWorld - pointWorld).squaredNorm();
			if (distance2 < bestDistance2) {
				bestDistance2 = distance2;
				bestAnchorIndex = anchorIndex;
			}
		}

		return bestAnchorIndex;
	}

	void updateFrictionPatches(std::vector<ContactPoint>& contacts) {
		for (ContactManifold& manifold : manifolds) {
			validateFrictionPatchAnchors(manifold);
		}

		for (int manifoldIndex = 0;
			 manifoldIndex < static_cast<int>(manifolds.size()); ++manifoldIndex) {
			ContactManifold& manifold = manifolds[manifoldIndex];
			std::vector<std::vector<int>> patchContactIndices(
				manifold.frictionPatches.size());

			for (int contactIndex = 0;
				 contactIndex < static_cast<int>(contacts.size()); ++contactIndex) {
				ContactPoint& contact = contacts[contactIndex];
				if (contact.cacheManifoldIndex != manifoldIndex) {
					continue;
				}

				int patchIndex = findFrictionPatch(manifold, contact);
				if (patchIndex < 0) {
					patchIndex = createFrictionPatch(manifold, contact);
					patchContactIndices.emplace_back();
				}

				CachedFrictionPatch& patch = manifold.frictionPatches[patchIndex];
				patch.matchedThisFrame = true;
				++patch.contactCount;
				contact.cacheFrictionPatchIndex = patchIndex;
				patchContactIndices[patchIndex].push_back(contactIndex);
			}

			for (int patchIndex = 0;
				 patchIndex < static_cast<int>(manifold.frictionPatches.size());
				 ++patchIndex) {
				CachedFrictionPatch& patch = manifold.frictionPatches[patchIndex];
				if (patch.matchedThisFrame) {
					patch.lifeTime += 1;
				}
				rebuildFrictionPatchAnchors(patch, patchContactIndices[patchIndex],
											contacts);
			}
		}
	}

	void updateContactFromCache(ContactPoint& contact) {
		int manifoldIndex = findManifold(contact);
		if (manifoldIndex < 0) {
			manifoldIndex = createManifold(contact);
		}

		ContactManifold& manifold = manifolds[manifoldIndex];
		manifold.lastSeenFrame = frameIndex;

		const int matchedPointIndex = findMatchingPoint(manifold, contact);
		if (matchedPointIndex >= 0) {
			CachedContactPoint& point = manifold.points[matchedPointIndex];
			const float cachedNormalLambda = point.normalLambda;
			const Vec3 cachedTangentImpulseWorld = point.tangentImpulseWorld;
			const int cachedLifeTime = point.lifeTime;

			point = makeCachedContactPoint(contact);
			point.normalLambda = cachedNormalLambda;
			point.tangentImpulseWorld = cachedTangentImpulseWorld;
			point.lifeTime = cachedLifeTime + 1;

			contact.normalLambda = cachedNormalLambda * warmStartFactor;
			contact.cacheManifoldIndex = manifoldIndex;
			contact.cachePointIndex = matchedPointIndex;
			return;
		}

		const int insertIndex =
			choosePointSlotForInsert(manifold, contact.penetration);
		if (insertIndex < 0) {
			contact.normalLambda = 0.0f;
			contact.cacheManifoldIndex = -1;
			contact.cachePointIndex = -1;
			return;
		}

		CachedContactPoint point = makeCachedContactPoint(contact);
		point.normalLambda = 0.0f;
		point.tangentImpulseWorld = Vec3::Zero();

		if (insertIndex == static_cast<int>(manifold.points.size())) {
			manifold.points.push_back(point);
		} else {
			manifold.points[insertIndex] = point;
		}

		contact.normalLambda = 0.0f;
		contact.cacheManifoldIndex = manifoldIndex;
		contact.cachePointIndex = insertIndex;
	}

	void appendStillValidCachedContacts(std::vector<ContactPoint>& contacts) {
		// Add cached points that collision detection did not emit this frame but
		// that are still close enough to help manifold stability.
		for (int manifoldIndex = 0;
			 manifoldIndex < static_cast<int>(manifolds.size()); ++manifoldIndex) {
			ContactManifold& manifold = manifolds[manifoldIndex];
			for (int pointIndex = 0;
				 pointIndex < static_cast<int>(manifold.points.size());
				 ++pointIndex) {
				CachedContactPoint& point = manifold.points[pointIndex];
				if (point.matchedThisFrame) {
					continue;
				}

				if (!refreshCachedContactPoint(manifold, point, breakingThreshold)) {
					point.normalLambda = 0.0f;
					point.tangentImpulseWorld = Vec3::Zero();
					continue;
				}

				point.matchedThisFrame = true;
				point.lifeTime += 1;
				manifold.lastSeenFrame = frameIndex;
				contacts.push_back(makeContactPointFromCached(
					manifold, point, manifoldIndex, pointIndex, warmStartFactor));
			}
		}
	}

	void updateContacts(std::vector<ContactPoint>& contacts) {
		++frameIndex;

		// Mark all points unmatched first; generated contacts will claim matching
		// points, and the rest get refreshed or pruned.
		for (ContactManifold& manifold : manifolds) {
			for (CachedContactPoint& point : manifold.points) {
				point.matchedThisFrame = false;
			}
		}

		const int generatedCount = static_cast<int>(contacts.size());
		for (int i = 0; i < generatedCount; ++i) {
			updateContactFromCache(contacts[i]);
		}

		appendStillValidCachedContacts(contacts);
		updateFrictionPatches(contacts);
	}

	void applyWarmStart(std::vector<ContactPoint>& contacts) {
		// Apply last frame's impulses before PGS iterations so resting contacts
		// start near their converged solution. Tangent impulses are cached in
		// world space and projected onto the current world tangent axes here.
		for (ContactPoint& contact : contacts) {
			Vec3 impulseWorld = contact.normalWorld * contact.normalLambda;

			if (contact.normalLambda > 0.0f && contact.cacheManifoldIndex >= 0 &&
				contact.cacheManifoldIndex < static_cast<int>(manifolds.size())) {
				const ContactManifold& manifold = manifolds[contact.cacheManifoldIndex];
				if (contact.cachePointIndex >= 0 &&
					contact.cachePointIndex <
						static_cast<int>(manifold.points.size())) {
					Vec3 tangentImpulseWorld =
						manifold.points[contact.cachePointIndex].tangentImpulseWorld;
					if (contact.cacheFrictionPatchIndex >= 0 &&
						contact.cacheFrictionPatchIndex <
							static_cast<int>(manifold.frictionPatches.size())) {
						const CachedFrictionPatch& patch =
							manifold.frictionPatches[contact.cacheFrictionPatchIndex];
						if (contact.cacheFrictionAnchorIndex >= 0 &&
							contact.cacheFrictionAnchorIndex < patch.anchorCount) {
							tangentImpulseWorld =
								patch.anchors[contact.cacheFrictionAnchorIndex]
									.tangentImpulseWorld;
						}
					}

					const Vec3 scaledTangentImpulseWorld =
						tangentImpulseWorld * warmStartFactor;
					const float staticLimit =
						std::max(0.0f, contact.muStatic * contact.normalLambda);
					const float dynamicLimit =
						std::max(0.0f, contact.muDynamic * contact.normalLambda);
					contact.frictionLambda0 = clampPGSFrictionImpulse(
						dot(scaledTangentImpulseWorld, contact.tangent0World),
						staticLimit, dynamicLimit);
					contact.frictionLambda1 = clampPGSFrictionImpulse(
						dot(scaledTangentImpulseWorld, contact.tangent1World),
						staticLimit, dynamicLimit);
					impulseWorld += contact.tangent0World * contact.frictionLambda0 +
									contact.tangent1World * contact.frictionLambda1;
				}
			} else {
				contact.frictionLambda0 = 0.0f;
				contact.frictionLambda1 = 0.0f;
			}

			if (impulseWorld.squaredNorm() > 0.0f) {
				applyContactImpulse(contact, impulseWorld);
			}
		}
	}

	void applyNormalWarmStart(std::vector<ContactPoint>& contacts) {
		for (ContactPoint& contact : contacts) {
			contact.frictionLambda0 = 0.0f;
			contact.frictionLambda1 = 0.0f;
			if (contact.normalLambda > 0.0f) {
				applyNormalContactImpulse(contact, contact.normalLambda);
			}
		}
	}

	float frictionAnchorNormalLambda(const std::vector<ContactPoint>& contacts,
									 int manifoldIndex, int patchIndex,
									 int anchorIndex) const {
		float normalLambda = 0.0f;
		for (const ContactPoint& contact : contacts) {
			if (contact.cacheManifoldIndex == manifoldIndex &&
				contact.cacheFrictionPatchIndex == patchIndex &&
				contact.cacheFrictionAnchorIndex == anchorIndex) {
				normalLambda += contact.normalLambda;
			}
		}
		return normalLambda;
	}

	void refreshFrictionAnchorNormalLimits(
		std::vector<FrictionAnchorRef>& frictionAnchors,
		const std::vector<ContactPoint>& contacts) const {
		for (FrictionAnchorRef& anchorRef : frictionAnchors) {
			anchorRef.contact.normalLambda = frictionAnchorNormalLambda(
				contacts, anchorRef.manifoldIndex, anchorRef.patchIndex,
				anchorRef.anchorIndex);
		}
	}

	std::vector<FrictionAnchorRef>
	makeFrictionAnchorRefs(const std::vector<ContactPoint>& contacts, float dt,
						   float warmStartScale) const {
		std::vector<FrictionAnchorRef> frictionAnchors;

		for (int manifoldIndex = 0;
			 manifoldIndex < static_cast<int>(manifolds.size()); ++manifoldIndex) {
			const ContactManifold& manifold = manifolds[manifoldIndex];
			for (int patchIndex = 0;
				 patchIndex < static_cast<int>(manifold.frictionPatches.size());
				 ++patchIndex) {
				const CachedFrictionPatch& patch = manifold.frictionPatches[patchIndex];
				for (int anchorIndex = 0; anchorIndex < patch.anchorCount;
					 ++anchorIndex) {
					const float normalLambda = frictionAnchorNormalLambda(
						contacts, manifoldIndex, patchIndex, anchorIndex);
					const CachedFrictionAnchor& anchor = patch.anchors[anchorIndex];
					FrictionAnchorRef anchorRef;
					anchorRef.manifoldIndex = manifoldIndex;
					anchorRef.patchIndex = patchIndex;
					anchorRef.anchorIndex = anchorIndex;
					anchorRef.contact.bodyA = manifold.bodyA;
					anchorRef.contact.bodyB = manifold.bodyB;
					anchorRef.contact.pointWorld = anchor.pointWorld;
					anchorRef.contact.normalWorld = patch.normalWorld;
					anchorRef.contact.muStatic = patch.muStatic;
					anchorRef.contact.muDynamic = patch.muDynamic;
					anchorRef.contact.normalLambda = normalLambda;

					prepareContactPoint(anchorRef.contact, dt, 0.0f, 0.0f);
					anchorRef.contact.bias = 0.0f;

					const Vec3 warmStartImpulseWorld =
						anchor.tangentImpulseWorld * warmStartScale;
					const float staticLimit =
						std::max(0.0f, patch.muStatic * normalLambda);
					const float dynamicLimit =
						std::max(0.0f, patch.muDynamic * normalLambda);
					anchorRef.contact.frictionLambda0 = clampPGSFrictionImpulse(
						dot(warmStartImpulseWorld,
							anchorRef.contact.tangent0World),
						staticLimit, dynamicLimit);
					anchorRef.contact.frictionLambda1 = clampPGSFrictionImpulse(
						dot(warmStartImpulseWorld,
							anchorRef.contact.tangent1World),
						staticLimit, dynamicLimit);

					frictionAnchors.push_back(anchorRef);
				}
			}
		}

		return frictionAnchors;
	}

	void applyFrictionAnchorWarmStart(
		std::vector<FrictionAnchorRef>& frictionAnchors) {
		for (FrictionAnchorRef& anchorRef : frictionAnchors) {
			const Vec3 impulseWorld =
				anchorRef.contact.tangent0World *
					anchorRef.contact.frictionLambda0 +
				anchorRef.contact.tangent1World *
					anchorRef.contact.frictionLambda1;
			if (impulseWorld.squaredNorm() > 0.0f) {
				applyContactImpulse(anchorRef.contact, impulseWorld);
			}
		}
	}

	void writeBackSolvedLambdas(const std::vector<ContactPoint>& contacts) {
		for (ContactManifold& manifold : manifolds) {
			for (CachedFrictionPatch& patch : manifold.frictionPatches) {
				for (int anchorIndex = 0; anchorIndex < patch.anchorCount;
					 ++anchorIndex) {
					patch.anchors[anchorIndex].tangentImpulseWorld = Vec3::Zero();
				}
			}
		}

		for (const ContactPoint& contact : contacts) {
			if (contact.cacheManifoldIndex < 0 || contact.cachePointIndex < 0) {
				continue;
			}

			if (contact.cacheManifoldIndex >= static_cast<int>(manifolds.size())) {
				continue;
			}

			ContactManifold& manifold = manifolds[contact.cacheManifoldIndex];
			if (contact.cachePointIndex >= static_cast<int>(manifold.points.size())) {
				continue;
			}

			CachedContactPoint& point = manifold.points[contact.cachePointIndex];
			point.normalLambda = contact.normalLambda;
			point.tangentImpulseWorld =
				contact.tangent0World * contact.frictionLambda0 +
				contact.tangent1World * contact.frictionLambda1;
			point.penetration = contact.penetration;
			point.pointWorld = contact.pointWorld;
			point.normalWorld = contact.normalWorld;

			if (contact.cacheFrictionPatchIndex < 0 ||
				contact.cacheFrictionPatchIndex >=
					static_cast<int>(manifold.frictionPatches.size())) {
				continue;
			}

			CachedFrictionPatch& patch =
				manifold.frictionPatches[contact.cacheFrictionPatchIndex];
			if (contact.cacheFrictionAnchorIndex < 0 ||
				contact.cacheFrictionAnchorIndex >= patch.anchorCount) {
				continue;
			}

			patch.anchors[contact.cacheFrictionAnchorIndex].tangentImpulseWorld +=
				contact.tangent0World * contact.frictionLambda0 +
				contact.tangent1World * contact.frictionLambda1;
		}
	}

	void writeBackSolvedFrictionAnchors(
		const std::vector<FrictionAnchorRef>& frictionAnchors) {
		for (ContactManifold& manifold : manifolds) {
			for (CachedFrictionPatch& patch : manifold.frictionPatches) {
				for (int anchorIndex = 0; anchorIndex < patch.anchorCount;
					 ++anchorIndex) {
					patch.anchors[anchorIndex].tangentImpulseWorld = Vec3::Zero();
				}
			}
		}

		for (const FrictionAnchorRef& anchorRef : frictionAnchors) {
			if (anchorRef.manifoldIndex < 0 ||
				anchorRef.manifoldIndex >= static_cast<int>(manifolds.size())) {
				continue;
			}

			ContactManifold& manifold = manifolds[anchorRef.manifoldIndex];
			if (anchorRef.patchIndex < 0 ||
				anchorRef.patchIndex >=
					static_cast<int>(manifold.frictionPatches.size())) {
				continue;
			}

			CachedFrictionPatch& patch =
				manifold.frictionPatches[anchorRef.patchIndex];
			if (anchorRef.anchorIndex < 0 ||
				anchorRef.anchorIndex >= patch.anchorCount) {
				continue;
			}

			patch.anchors[anchorRef.anchorIndex].tangentImpulseWorld =
				anchorRef.contact.tangent0World *
					anchorRef.contact.frictionLambda0 +
				anchorRef.contact.tangent1World *
					anchorRef.contact.frictionLambda1;
		}
	}

	void pruneStaleManifolds() {
		for (ContactManifold& manifold : manifolds) {
			manifold.frictionPatches.erase(
				std::remove_if(manifold.frictionPatches.begin(),
							   manifold.frictionPatches.end(),
							   [](const CachedFrictionPatch& patch) {
								   return !patch.matchedThisFrame ||
										  patch.contactCount == 0 ||
										  patch.anchorCount == 0;
							   }),
				manifold.frictionPatches.end());

			manifold.points.erase(std::remove_if(manifold.points.begin(),
												 manifold.points.end(),
												 [](const CachedContactPoint& point) {
													 return !point.matchedThisFrame;
												 }),
								  manifold.points.end());
		}

		manifolds.erase(std::remove_if(manifolds.begin(), manifolds.end(),
									   [](const ContactManifold& manifold) {
										   return manifold.points.empty();
									   }),
						manifolds.end());
	}

	void finishFrame(const std::vector<ContactPoint>& contacts) {
		writeBackSolvedLambdas(contacts);
		pruneStaleManifolds();
	}

	void finishFrame(const std::vector<ContactPoint>& contacts,
					 const std::vector<FrictionAnchorRef>& frictionAnchors) {
		writeBackSolvedLambdas(contacts);
		writeBackSolvedFrictionAnchors(frictionAnchors);
		pruneStaleManifolds();
	}
};
