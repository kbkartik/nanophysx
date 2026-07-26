#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <cmath>

#include "config.h"

// Eigen-first nano math layer.
// This intentionally does not preserve the old custom API.
using Vec3 = Eigen::Vector3f;
using Mat3 = Eigen::Matrix3f;
using Quat = Eigen::Quaternionf;

inline float dot(const Vec3& a, const Vec3& b) {
	return a.dot(b);
}
inline Vec3 cross(const Vec3& a, const Vec3& b) {
	return a.cross(b);
}

inline Vec3 normalizedOrZero(const Vec3& v) {
	const float n2 = v.squaredNorm();
	if (n2 > MIN_NORMALIZED_VECTOR_SQUARED_NORM) {
		return v / std::sqrt(n2);
	}
	return Vec3::Zero();
}

inline Mat3 inverseOrZero(const Mat3& m) {
	if (std::abs(m.determinant()) < MIN_MATRIX_DETERMINANT) {
		return Mat3::Zero();
	}
	return m.inverse();
}

inline Mat3 quatToMat3(const Quat& q) {
	return q.normalized().toRotationMatrix();
}
inline Vec3 rotate(const Quat& q, const Vec3& v) {
	return q * v;
}

inline Quat quatFromRotationVector(const Vec3& rotationVector) {
	const float angle = rotationVector.norm();
	if (angle < MIN_ROTATION_VECTOR_ANGLE) {
		return Quat::Identity();
	}
	return Quat(Eigen::AngleAxisf(angle, rotationVector / angle)).normalized();
}

inline Vec3 rotationVectorFromQuat(const Quat& q) {
	Quat normalized = q.normalized();
	if (normalized.w() < 0.0f) {
		normalized.coeffs() *= -1.0f;
	}
	const Eigen::AngleAxisf axisAngle(normalized);
	return axisAngle.axis() * axisAngle.angle();
}

struct Transform3 {
	Vec3 p = Vec3::Zero();	// units: m
	Quat q = Quat::Identity();
};

inline Transform3 identityTransform3() {
	return {};
}

inline Vec3 transformPoint(const Transform3& t, const Vec3& x) {
	return t.p + rotate(t.q, x);
}

inline Vec3 transformVector(const Transform3& t, const Vec3& v) {
	return rotate(t.q, v);
}

inline Transform3 compose(const Transform3& a, const Transform3& b) {
	Transform3 out;
	out.q = (a.q * b.q).normalized();
	out.p = transformPoint(a, b.p);
	return out;
}

inline Transform3 inverseOf(const Transform3& t) {
	Transform3 out;
	out.q = t.q.conjugate().normalized();
	out.p = rotate(out.q, -t.p);
	return out;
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

using SpatialVec = Eigen::Matrix<float, 6, 1>;
using SpatialMat = Eigen::Matrix<float, 6, 6>;
using RowSpatialVec = Eigen::Matrix<float, 1, 6>;

/*
Rotation / transform notation used by reduced-coordinate articulation:
- q_ab rotates vectors expressed in frame b into frame a.
- T_ab means "frame b relative to frame a".
- A vector named "...InChild" is resolved in the child frame.

With Eigen's quaternion convention, rotate(q_ab, v_b) returns v_a.

Spatial motion stores angular velocity in rad/s followed by linear velocity in
m/s. Spatial force stores force in N followed by torque in N*m. Spatial
position offsets use m.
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
inline Vec3 spatialForceLinear(const SpatialVec& s) {
	return Vec3(s(0), s(1), s(2));
}
inline Vec3 spatialForceAngular(const SpatialVec& s) {
	return Vec3(s(3), s(4), s(5));
}

inline float spatialDotProduct(const SpatialVec& a, const SpatialVec& b) {
	return a.dot(b);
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
	// R: rotation from frame A to B; r is in frame B.
	const Mat3 px = skew(p);
	SpatialMat X = SpatialMat::Zero();
	X.block<3, 3>(0, 0) = R;
	X.block<3, 3>(3, 0) = -px * R;
	X.block<3, 3>(3, 3) = R;
	return X;
}

inline SpatialMat getSpatialTransformationMat(const Quat& q, const Vec3& p) {
	return getSpatialTransformationMat(quatToMat3(q), p);
}

inline SpatialMat getInverseSpatialTransformationMat(const Mat3& R, const Vec3& p) {
	const Mat3 Rt = R.transpose();
	const Mat3 px = skew(p);
	SpatialMat Xinv = SpatialMat::Zero();
	Xinv.block<3, 3>(0, 0) = Rt;
	Xinv.block<3, 3>(3, 0) = Rt * px;
	Xinv.block<3, 3>(3, 3) = Rt;
	return Xinv;
}

inline SpatialMat getInverseSpatialTransformationMat(const Quat& q, const Vec3& p) {
	return getInverseSpatialTransformationMat(quatToMat3(q), p);
}
