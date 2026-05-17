#pragma once

#include <algorithm>
#include <cmath>
#include <vector>

#include "frictionless_contact.h"

// Persistent contact points keep contact anchors in local body frames so the
// next frame can warm-start PGS even after the bodies move slightly.
struct CachedContactPoint {
	Vec3 localPointA = Vec3::Zero();
	Vec3 localPointB = Vec3::Zero();
	Vec3 normalWorld = Vec3(0.0f, 0.0f, 1.0f);
	Vec3 pointWorld = Vec3::Zero();

	float penetration = 0.0f;
	float lambda = 0.0f;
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
	ContactBodyRef bodyA;
	ContactBodyRef bodyB;
	std::vector<CachedContactPoint> points;
	std::vector<CachedFrictionPatch> frictionPatches;
	int lastSeenFrame = -1;
};

struct FrictionAnchorRef {
	ContactPointRef contact;
	int manifoldIndex = -1;
	int patchIndex = -1;
	int anchorIndex = -1;
};

inline bool sameContactBody(const ContactBodyRef& a, const ContactBodyRef& b) {
	if (a.type != b.type) {
		return false;
	}

	switch (a.type) {
		case ContactBodyType::Static:
			return true;

		case ContactBodyType::RigidBox:
			return a.rigid == b.rigid;

		case ContactBodyType::AbaLink:
			return a.articulation == b.articulation && a.linkId == b.linkId;
	}

	return false;
}

inline bool sameContactPair(const ContactManifold& manifold,
							const ContactPointRef& contact) {
	return sameContactBody(manifold.bodyA, contact.bodyA) &&
		   sameContactBody(manifold.bodyB, contact.bodyB);
}

inline Vec3 bodyLocalPoint(const ContactBodyRef& body, const Vec3& pointWorld) {
	switch (body.type) {
		case ContactBodyType::Static:
			return pointWorld;

		case ContactBodyType::RigidBox: {
			const Mat3 worldToBodyR = quatToMat3(body.rigid->orientation.conjugate());
			return worldToBodyR * (pointWorld - body.rigid->position);
		}

		case ContactBodyType::AbaLink: {
			const Transform3& linkPose = body.articulation->linkPoseWorld[body.linkId];
			const Mat3 worldToLinkR = quatToMat3(linkPose.q.conjugate());
			return worldToLinkR * (pointWorld - linkPose.p);
		}
	}

	return pointWorld;
}

inline Vec3 bodyWorldPoint(const ContactBodyRef& body, const Vec3& pointLocal) {
	switch (body.type) {
		case ContactBodyType::Static:
			return pointLocal;

		case ContactBodyType::RigidBox:
			return body.rigid->position + rotate(body.rigid->orientation, pointLocal);

		case ContactBodyType::AbaLink: {
			const Transform3& linkPose = body.articulation->linkPoseWorld[body.linkId];
			return transformPoint(linkPose, pointLocal);
		}
	}

	return pointLocal;
}

inline CachedContactPoint
makeCachedContactPoint(const ContactPointRef& contact) {
	CachedContactPoint cached;
	const Vec3 bodyAPointWorld = contact.pointWorld;
	const Vec3 bodyBPointWorld =
		contact.pointWorld + contact.normalWorld * contact.penetration;

	cached.localPointA = bodyLocalPoint(contact.bodyA, bodyAPointWorld);
	cached.localPointB = bodyLocalPoint(contact.bodyB, bodyBPointWorld);
	cached.normalWorld = normalizedOrZero(contact.normalWorld);
	cached.pointWorld = contact.pointWorld;
	cached.penetration = contact.penetration;
	cached.lambda = contact.lambda;
	cached.tangentImpulseWorld =
		contact.contactToWorldR *
		Vec3(contact.tangentLambda0, contact.tangentLambda1, 0.0f);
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
makeCachedFrictionAnchor(const ContactPointRef& contact) {
	CachedFrictionAnchor anchor;
	const Vec3 bodyAPointWorld = contact.pointWorld;
	const Vec3 bodyBPointWorld =
		contact.pointWorld + contact.normalWorld * contact.penetration;

	anchor.localPointA = bodyLocalPoint(contact.bodyA, bodyAPointWorld);
	anchor.localPointB = bodyLocalPoint(contact.bodyB, bodyBPointWorld);
	anchor.pointWorld = contact.pointWorld;
	anchor.tangentImpulseWorld =
		contact.contactToWorldR *
		Vec3(contact.tangentLambda0, contact.tangentLambda1, 0.0f);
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

inline ContactPointRef makeContactPointRefFromCached(
	const ContactManifold& manifold, const CachedContactPoint& point,
	int manifoldIndex, int pointIndex, float warmStartFactor) {
	ContactPointRef contact;
	contact.bodyA = manifold.bodyA;
	contact.bodyB = manifold.bodyB;
	contact.pointWorld = point.pointWorld;
	contact.normalWorld = point.normalWorld;
	contact.contactToWorldR = buildContactToWorldR(contact.normalWorld);
	contact.penetration = point.penetration;
	contact.lambda = point.lambda * warmStartFactor;
	contact.cacheManifoldIndex = manifoldIndex;
	contact.cachePointIndex = pointIndex;
	return contact;
}

struct ContactCache {
	std::vector<ContactManifold> manifolds;

	float matchDistance = 0.05f;
	float breakingThreshold = 0.03f;
	float minNormalDot = 0.95f;
	float minFrictionPatchNormalDot = 0.999f;
	float warmStartFactor = 0.85f;
	int maxPointsPerManifold = 4;
	int frameIndex = 0;

	int findManifold(const ContactPointRef& contact) const {
		for (int i = 0; i < static_cast<int>(manifolds.size()); ++i) {
			if (sameContactPair(manifolds[i], contact)) {
				return i;
			}
		}
		return -1;
	}

	int createManifold(const ContactPointRef& contact) {
		ContactManifold manifold;
		manifold.bodyA = contact.bodyA;
		manifold.bodyB = contact.bodyB;
		manifold.lastSeenFrame = frameIndex;
		manifolds.push_back(manifold);
		return static_cast<int>(manifolds.size()) - 1;
	}

	int findMatchingPoint(const ContactManifold& manifold,
						  const ContactPointRef& contact) const {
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
								 const ContactPointRef& contact) const {
		const Vec3 normalWorld = normalizedOrZero(contact.normalWorld);
		return dot(normalWorld, patch.normalWorld) >= minFrictionPatchNormalDot &&
			   sameFrictionCoefficients(patch.muStatic, patch.muDynamic,
										contact.muStatic, contact.muDynamic);
	}

	int findFrictionPatch(const ContactManifold& manifold,
						  const ContactPointRef& contact) const {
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
							const ContactPointRef& contact) {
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
							const std::vector<ContactPointRef>& contacts) const {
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
							 const std::vector<ContactPointRef>& contacts) const {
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
		const std::vector<ContactPointRef>& contacts, int firstContactIndex,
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
								std::vector<ContactPointRef>& contacts) const {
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

	void updateFrictionPatches(std::vector<ContactPointRef>& contacts) {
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
				ContactPointRef& contact = contacts[contactIndex];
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

	void updateContactFromCache(ContactPointRef& contact) {
		int manifoldIndex = findManifold(contact);
		if (manifoldIndex < 0) {
			manifoldIndex = createManifold(contact);
		}

		ContactManifold& manifold = manifolds[manifoldIndex];
		manifold.lastSeenFrame = frameIndex;

		const int matchedPointIndex = findMatchingPoint(manifold, contact);
		if (matchedPointIndex >= 0) {
			CachedContactPoint& point = manifold.points[matchedPointIndex];
			const float cachedLambda = point.lambda;
			const Vec3 cachedTangentImpulseWorld = point.tangentImpulseWorld;
			const int cachedLifeTime = point.lifeTime;

			point = makeCachedContactPoint(contact);
			point.lambda = cachedLambda;
			point.tangentImpulseWorld = cachedTangentImpulseWorld;
			point.lifeTime = cachedLifeTime + 1;

			contact.lambda = cachedLambda * warmStartFactor;
			contact.cacheManifoldIndex = manifoldIndex;
			contact.cachePointIndex = matchedPointIndex;
			return;
		}

		const int insertIndex =
			choosePointSlotForInsert(manifold, contact.penetration);
		if (insertIndex < 0) {
			contact.lambda = 0.0f;
			contact.cacheManifoldIndex = -1;
			contact.cachePointIndex = -1;
			return;
		}

		CachedContactPoint point = makeCachedContactPoint(contact);
		point.lambda = 0.0f;
		point.tangentImpulseWorld = Vec3::Zero();

		if (insertIndex == static_cast<int>(manifold.points.size())) {
			manifold.points.push_back(point);
		} else {
			manifold.points[insertIndex] = point;
		}

		contact.lambda = 0.0f;
		contact.cacheManifoldIndex = manifoldIndex;
		contact.cachePointIndex = insertIndex;
	}

	void appendStillValidCachedContacts(std::vector<ContactPointRef>& contacts) {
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
					point.lambda = 0.0f;
					point.tangentImpulseWorld = Vec3::Zero();
					continue;
				}

				point.matchedThisFrame = true;
				point.lifeTime += 1;
				manifold.lastSeenFrame = frameIndex;
				contacts.push_back(makeContactPointRefFromCached(
					manifold, point, manifoldIndex, pointIndex, warmStartFactor));
			}
		}
	}

	void updateContacts(std::vector<ContactPointRef>& contacts) {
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

	void applyWarmStart(std::vector<ContactPointRef>& contacts) {
		// Apply last frame's impulses before PGS iterations so resting contacts
		// start near their converged solution. Tangent impulses are cached in
		// world space and projected into the current contact frame here.
		for (ContactPointRef& contact : contacts) {
			Vec3 impulseContact(0.0f, 0.0f, contact.lambda);

			if (contact.lambda > 0.0f && contact.cacheManifoldIndex >= 0 &&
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

					const Vec3 tangentImpulseContact =
						contact.contactToWorldR.transpose() * tangentImpulseWorld *
						warmStartFactor;
					const float staticLimit =
						std::max(0.0f, contact.muStatic * contact.lambda);
					const float dynamicLimit =
						std::max(0.0f, contact.muDynamic * contact.lambda);
					contact.tangentLambda0 = clampPGSFrictionImpulse(
						tangentImpulseContact.x(), staticLimit, dynamicLimit);
					contact.tangentLambda1 = clampPGSFrictionImpulse(
						tangentImpulseContact.y(), staticLimit, dynamicLimit);
					impulseContact.x() = contact.tangentLambda0;
					impulseContact.y() = contact.tangentLambda1;
				}
			} else {
				contact.tangentLambda0 = 0.0f;
				contact.tangentLambda1 = 0.0f;
			}

			if (impulseContact.squaredNorm() > 0.0f) {
				applyContactImpulse(contact, impulseContact);
			}
		}
	}

	void applyNormalWarmStart(std::vector<ContactPointRef>& contacts) {
		for (ContactPointRef& contact : contacts) {
			contact.tangentLambda0 = 0.0f;
			contact.tangentLambda1 = 0.0f;
			if (contact.lambda > 0.0f) {
				applyFrictionlessContactImpulse(contact, contact.lambda);
			}
		}
	}

	float frictionAnchorNormalLambda(const std::vector<ContactPointRef>& contacts,
									 int manifoldIndex, int patchIndex,
									 int anchorIndex) const {
		float normalLambda = 0.0f;
		for (const ContactPointRef& contact : contacts) {
			if (contact.cacheManifoldIndex == manifoldIndex &&
				contact.cacheFrictionPatchIndex == patchIndex &&
				contact.cacheFrictionAnchorIndex == anchorIndex) {
				normalLambda += contact.lambda;
			}
		}
		return normalLambda;
	}

	void refreshFrictionAnchorNormalLimits(
		std::vector<FrictionAnchorRef>& frictionAnchors,
		const std::vector<ContactPointRef>& contacts) const {
		for (FrictionAnchorRef& anchorRef : frictionAnchors) {
			anchorRef.contact.lambda = frictionAnchorNormalLambda(
				contacts, anchorRef.manifoldIndex, anchorRef.patchIndex,
				anchorRef.anchorIndex);
		}
	}

	std::vector<FrictionAnchorRef>
	makeFrictionAnchorRefs(const std::vector<ContactPointRef>& contacts, float dt,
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
					anchorRef.contact.lambda = normalLambda;

					prepareContactPointRef(anchorRef.contact, dt, 0.0f, 0.0f);
					anchorRef.contact.bias = 0.0f;

					const Vec3 warmStartImpulseContact =
						anchorRef.contact.contactToWorldR.transpose() *
						anchor.tangentImpulseWorld * warmStartScale;
					const float staticLimit =
						std::max(0.0f, patch.muStatic * normalLambda);
					const float dynamicLimit =
						std::max(0.0f, patch.muDynamic * normalLambda);
					anchorRef.contact.tangentLambda0 = clampPGSFrictionImpulse(
						warmStartImpulseContact.x(), staticLimit, dynamicLimit);
					anchorRef.contact.tangentLambda1 = clampPGSFrictionImpulse(
						warmStartImpulseContact.y(), staticLimit, dynamicLimit);

					frictionAnchors.push_back(anchorRef);
				}
			}
		}

		return frictionAnchors;
	}

	void applyFrictionAnchorWarmStart(
		std::vector<FrictionAnchorRef>& frictionAnchors) {
		for (FrictionAnchorRef& anchorRef : frictionAnchors) {
			const Vec3 impulseContact(anchorRef.contact.tangentLambda0,
									  anchorRef.contact.tangentLambda1, 0.0f);
			if (impulseContact.squaredNorm() > 0.0f) {
				applyContactImpulse(anchorRef.contact, impulseContact);
			}
		}
	}

	void writeBackSolvedLambdas(const std::vector<ContactPointRef>& contacts) {
		for (ContactManifold& manifold : manifolds) {
			for (CachedFrictionPatch& patch : manifold.frictionPatches) {
				for (int anchorIndex = 0; anchorIndex < patch.anchorCount;
					 ++anchorIndex) {
					patch.anchors[anchorIndex].tangentImpulseWorld = Vec3::Zero();
				}
			}
		}

		for (const ContactPointRef& contact : contacts) {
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
			point.lambda = contact.lambda;
			point.tangentImpulseWorld =
				contact.contactToWorldR *
				Vec3(contact.tangentLambda0, contact.tangentLambda1, 0.0f);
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
				contact.contactToWorldR *
				Vec3(contact.tangentLambda0, contact.tangentLambda1, 0.0f);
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
				anchorRef.contact.contactToWorldR *
				Vec3(anchorRef.contact.tangentLambda0,
					 anchorRef.contact.tangentLambda1, 0.0f);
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

	void finishFrame(const std::vector<ContactPointRef>& contacts) {
		writeBackSolvedLambdas(contacts);
		pruneStaleManifolds();
	}

	void finishFrame(const std::vector<ContactPointRef>& contacts,
					 const std::vector<FrictionAnchorRef>& frictionAnchors) {
		writeBackSolvedLambdas(contacts);
		writeBackSolvedFrictionAnchors(frictionAnchors);
		pruneStaleManifolds();
	}
};

inline void solveFrictionlessContactsPGSWithCache(
	ContactCache& cache, std::vector<ContactPointRef>& contacts, float dt,
	int iterations, float baumgarte = 0.2f, float penetrationSlop = 0.005f) {
	// Cache update may append still-valid manifold points, then warm-starts and
	// writes the solved lambdas back for the next frame.
	cache.updateContacts(contacts);
	prepareContactPointRefs(contacts, dt, baumgarte, penetrationSlop);
	cache.applyWarmStart(contacts);

	for (int iter = 0; iter < iterations; ++iter) {
		for (ContactPointRef& contact : contacts) {
			const float deltaLambda = updateFrictionlessLambda(contact);
			applyFrictionlessContactImpulse(contact, deltaLambda);
		}
	}

	cache.finishFrame(contacts);
}

inline void solveContactsPGSWithFrictionAndCache(
	ContactCache& cache, std::vector<ContactPointRef>& contacts, float dt,
	int iterations, float baumgarte = 0.2f, float penetrationSlop = 0.005f) {
	// Same persistent contact path as the frictionless wrapper, but friction is
	// solved at persistent patch anchors instead of at every contact point.
	cache.updateContacts(contacts);
	prepareContactPointRefs(contacts, dt, baumgarte, penetrationSlop);
	cache.applyNormalWarmStart(contacts);

	std::vector<FrictionAnchorRef> frictionAnchors =
		cache.makeFrictionAnchorRefs(contacts, dt, cache.warmStartFactor);
	cache.applyFrictionAnchorWarmStart(frictionAnchors);

	for (int iter = 0; iter < iterations; ++iter) {
		for (ContactPointRef& contact : contacts) {
			const float deltaLambda = updateFrictionlessLambda(contact);
			applyFrictionlessContactImpulse(contact, deltaLambda);
		}

		cache.refreshFrictionAnchorNormalLimits(frictionAnchors, contacts);
		for (FrictionAnchorRef& anchorRef : frictionAnchors) {
			const Vec3 deltaFrictionLambda =
				updateFrictionPGSLambda(anchorRef.contact);
			applyContactImpulse(anchorRef.contact, deltaFrictionLambda);
		}
	}

	cache.finishFrame(contacts, frictionAnchors);
}
