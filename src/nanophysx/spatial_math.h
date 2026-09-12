#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <cmath>

#include "types.h"

namespace nanophysx {

inline float dot(const Vec3& a, const Vec3& b) {
	return a.dot(b);
}
inline Vec3 cross(const Vec3& a, const Vec3& b) {
	return a.cross(b);
}

inline Vec3 normalizedOrZero(const Vec3& v, float minSquaredNorm) {
	const float n2 = v.squaredNorm();
	if (n2 > minSquaredNorm) {
		return v / std::sqrt(n2);
	}
	return Vec3::Zero();
}

// Unit length with a nonnegative scalar component.
inline Quat unitQuaternion(const Quat& q) {
	Quat normalized = q.normalized();
	if (normalized.w() < 0.0f) {
		normalized.coeffs() *= -1.0f;
	}
	return normalized;
}

inline Mat3 quatToMat3(const Quat& q) {
	return unitQuaternion(q).toRotationMatrix();
}
inline Vec3 rotate(const Quat& q, const Vec3& v) {
	return q * v;
}

inline Vec3 transformPoint(const Transform3& t, const Vec3& x) {
	return t.p + rotate(t.q, x);
}

inline Mat3 skew(const Vec3& v) {
	Mat3 s = Mat3::Zero();
	s(0, 1) = -v.z();
	s(0, 2) = v.y();
	s(1, 0) = v.z();
	s(1, 2) = -v.x();
	s(2, 0) = -v.y();
	s(2, 1) = v.x();
	return s;
}

/*
Spatial motion stores [angular velocity; linear velocity], whereas spatial
force stores [linear force; angular torque]. spatialTranspose() swaps the
blocks before a motion-force dot product. Every block of a spatial quantity is
resolved in the same frame, and its linear part is measured at that frame's
origin. Spatial position offsets use m.
*/

inline SpatialVec makeSpatial(const Vec3& a, const Vec3& b) {
	SpatialVec s;
	s << a.x(), a.y(), a.z(), b.x(), b.y(), b.z();
	return s;
}

inline SpatialVec makeSpatialMotion(const Vec3& angular, const Vec3& linear) {
	return makeSpatial(angular, linear);
}

inline SpatialVec makeSpatialForce(const Vec3& linear, const Vec3& angular) {
	return makeSpatial(linear, angular);
}

inline Vec3 spatialMotionAngular(const SpatialVec& s) {
	return Vec3(s(0), s(1), s(2));
}
inline Vec3 spatialMotionLinear(const SpatialVec& s) {
	return Vec3(s(3), s(4), s(5));
}
inline float spatialDotProduct(const RowSpatialVec& a, const SpatialVec& b) {
	return (a * b)(0, 0);
}

inline RowSpatialVec spatialTranspose(const SpatialVec& s) {
	RowSpatialVec out;
	out << s(3), s(4), s(5), s(0), s(1), s(2);
	return out;
}

inline SpatialMat getSpatialTransformationMat(const Mat3& R, const Vec3& p) {
	// X_BA maps motion at A's origin in A into motion at B's origin in B.
	// R is R_BA (A components -> B); p is r_AB^B (A origin -> B origin, in B).
	const Mat3 px = skew(p);
	SpatialMat X = SpatialMat::Zero();
	X.block<3, 3>(0, 0) = R;
	X.block<3, 3>(3, 0) = -px * R;
	X.block<3, 3>(3, 3) = R;
	return X;
}

inline SpatialMat getInverseSpatialTransformationMat(const Mat3& R, const Vec3& p) {
	// Inverse motion transform X_AB. With nanoSim's [force; torque] ordering,
	// this same matrix maps a spatial force at B in B back to A in A.
	const Mat3 Rt = R.transpose();
	const Mat3 px = skew(p);
	SpatialMat Xinv = SpatialMat::Zero();
	Xinv.block<3, 3>(0, 0) = Rt;
	Xinv.block<3, 3>(3, 0) = Rt * px;
	Xinv.block<3, 3>(3, 3) = Rt;
	return Xinv;
}

}  // namespace nanophysx
