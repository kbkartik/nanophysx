// =============================================================================
// rigidbody.h — NanoPhysics Rigid Body
// =============================================================================
// Follows Baraff's "Rigid Body Simulation I" (sections 2–4) closely.
//
// STATE VECTOR  Y(t) = [x(t), q(t), P(t), L(t)]
//   x(t)  — position of centre of mass in world space    [Vec3]
//   q(t)  — orientation as a unit quaternion             [Quat]
//   P(t)  — linear momentum   P = M·v                   [Vec3]
//   L(t)  — angular momentum  L = I(t)·ω                [Vec3]
//
// AUXILIARY VARIABLES (recomputed from state each step):
//   R(t)  = quaternion_to_matrix(q)         [Mat3]
//   v(t)  = P / M                           [Vec3]
//   I(t)⁻¹ = R · I_body⁻¹ · Rᵀ            [Mat3]   (Baraff eq. 2-40)
//   ω(t)  = I(t)⁻¹ · L                     [Vec3]
//
// INTEGRATION: Symplectic Euler on the primary state variables.
//   dP/dt = F(t)        → P_new = P + F·dt  → v = P_new / M
//   dL/dt = τ(t)        → L_new = L + τ·dt  → ω = I_inv · L_new
//   dx/dt = v(t)        → x_new = x + v·dt
//   dq/dt = ½[0,ω]·q   → q_new = q + ½ dt · [0,ω]*q   (Baraff eq. 4-2)
// =============================================================================
#pragma once
#include "spatial_math.h"

struct RigidBody {
	// ── PRIMARY STATE (Baraff sec. 2.11) ─────────────────────────────────────
	Vec3 position = Vec3::Zero();		  // x(t) — centre of mass, world space
	Quat orientation = Quat::Identity();  // q(t) — unit quaternion attitude
	Vec3 linearMomentum = Vec3::Zero();	  // P(t) = M·v
	Vec3 angularMomentum = Vec3::Zero();  // L(t) = I(t)·ω

	// ── CONSTANT PROPERTIES (set once before sim starts) ─────────────────────
	float mass = 1.0f;
	float inverseMass =
		1.0f;  // 0 → static/infinite-mass body (Baraff trick, sec. 8)

	// Body-space inertia tensor and its inverse — constant throughout sim.
	// (I_body computed analytically from half-extents; see makeCube below.)
	Mat3 I_body = Mat3::Zero();
	Mat3 I_body_inv = Mat3::Zero();

	// Extents of the box shape (needed for collision detection)
	Vec3 halfExtents = Vec3(0.5f, 0.5f, 0.5f);

	// ── DERIVED / AUXILIARY (recomputed each step from state) ─────────────────
	Vec3 linearVelocity = Vec3::Zero();	  // v  = P / M
	Vec3 angularVelocity = Vec3::Zero();  // ω  = I_inv(t) · L
	Mat3 I_inv = Mat3::Zero();			  // I⁻¹(t) = R · I_body_inv · Rᵀ

	// ── ACCUMULATORS (cleared after each step) ────────────────────────────────
	Vec3 forceAccum = Vec3::Zero();
	Vec3 torqueAccum = Vec3::Zero();

	// ─────────────────────────────────────────────────────────────────────────
	// computeAuxiliaries — call once per step, AFTER state has been set.
	//   Matches Baraff's Array_to_State() auxiliary computation.
	// ─────────────────────────────────────────────────────────────────────────
	void computeAuxiliaries() {
		// Normalise quaternion to fight accumulated numerical drift
		orientation = orientation.normalized();

		// Rotation matrix from quaternion (= R(t) in Baraff)
		Mat3 R = quatToMat3(orientation);

		// I⁻¹(t) = R · I_body⁻¹ · Rᵀ        (Baraff eq. 2-40)
		I_inv = R * I_body_inv * R.transpose();

		// v(t) = P(t) / M
		linearVelocity = linearMomentum * inverseMass;

		// ω(t) = I⁻¹(t) · L(t)
		angularVelocity = I_inv * angularMomentum;
	}

	// ─────────────────────────────────────────────────────────────────────────
	// applyForce — add a world-space force at the centre of mass (no torque).
	// ─────────────────────────────────────────────────────────────────────────
	void applyForce(const Vec3& f) { forceAccum += f; }

	// ─────────────────────────────────────────────────────────────────────────
	// applyImpulse — instantly change P and L.
	//   j = impulse vector (world space)
	//   r = world-space lever arm from CoM to contact point (= p - x)
	//
	//   ΔP = j            (Baraff eq. 8-5 stated as ΔP = J)
	//   ΔL = r × j        (Baraff eq. 8-6 impulsive torque)
	// ─────────────────────────────────────────────────────────────────────────
	void applyImpulse(const Vec3& j, const Vec3& r) {
		linearMomentum += j;
		angularMomentum += cross(r, j);
	}

	// ─────────────────────────────────────────────────────────────────────────
	// integrateVelocities — advance momenta by accumulated forces/torques.
	// ─────────────────────────────────────────────────────────────────────────
	void integrateVelocities(float dt) {
		if (inverseMass == 0.0f)
			return;	 // static body — never moves

		// dP/dt = F   →  P_new = P + F·dt
		linearMomentum += forceAccum * dt;
		// dL/dt = τ   →  L_new = L + τ·dt
		angularMomentum += torqueAccum * dt;

		// Mild linear damping — damps energy to avoid infinite drift from
		// floating-point noise. A real engine would expose this as a property.
		linearMomentum *= 0.999f;
		angularMomentum *= 0.999f;

		// Recompute auxiliary variables from updated momentums
		computeAuxiliaries();
	}

	// ─────────────────────────────────────────────────────────────────────────
	// integratePosition — advance pose using the current velocities.
	// ─────────────────────────────────────────────────────────────────────────
	void integratePosition(float dt) {
		if (inverseMass == 0.0f)
			return;	 // static body — never moves

		// dx/dt = v   →  x_new = x + v·dt   (using UPDATED v = P_new/M)
		position += linearVelocity * dt;

		// dq/dt = ½·[0,ω]·q     (Baraff eq. 4-2)
		//   In code: qdot = [0, ω] * q  (quaternion product with pure quat)
		Quat omegaQuat(0.f, angularVelocity.x(), angularVelocity.y(),
					   angularVelocity.z());
		Quat qdot = omegaQuat * orientation;
		orientation.w() += 0.5f * dt * qdot.w();
		orientation.x() += 0.5f * dt * qdot.x();
		orientation.y() += 0.5f * dt * qdot.y();
		orientation.z() += 0.5f * dt * qdot.z();
		orientation = orientation.normalized();
		computeAuxiliaries();
	}

	// ─────────────────────────────────────────────────────────────────────────
	// integrate — advance state by dt using symplectic Euler.
	// ─────────────────────────────────────────────────────────────────────────
	void integrate(float dt) {
		integrateVelocities(dt);
		integratePosition(dt);
	}

	// ─────────────────────────────────────────────────────────────────────────
	// clearAccumulators — reset force/torque for the next step
	// ─────────────────────────────────────────────────────────────────────────
	void clearAccumulators() {
		forceAccum = Vec3::Zero();
		torqueAccum = Vec3::Zero();
	}
};

// ─────────────────────────────────────────────────────────────────────────────
// makeCube — factory that creates a dynamic rigid body shaped as a uniform box.
//
// INERTIA TENSOR (Baraff sec. 5.1, eq. 5-3):
//   For a solid box with FULL side lengths a=2hx, b=2hy, c=2hz and mass M:
//     I_xx = M/12 · (b² + c²)    (b = y-side, c = z-side)
//     I_yy = M/12 · (a² + c²)
//     I_zz = M/12 · (a² + b²)
//   Off-diagonal terms are 0 for a uniform box (symmetric mass distribution).
// ─────────────────────────────────────────────────────────────────────────────
inline RigidBody makeCube(float mass, float halfExtent) {
	RigidBody body;
	body.mass = mass;
	body.inverseMass = 1.0f / mass;
	body.halfExtents = Vec3(halfExtent, halfExtent, halfExtent);
	body.orientation = Quat::Identity();

	// Full side length for a uniform cube: a = b = c = 2·halfExtent
	float side = 2.0f * halfExtent;
	float side2 = side * side;

	// I_xx = I_yy = I_zz = M/12 · (side² + side²) = M·side²/6
	float I = (mass * side2) / 6.0f;

	body.I_body = Mat3::Identity() * I;
	body.I_body_inv = inverseOrZero(body.I_body);  // just 1/I on the diagonal

	// Initialise auxiliary variables for the initial state
	body.computeAuxiliaries();
	return body;
}
