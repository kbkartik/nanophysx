#pragma once

#include <Eigen/Dense>
#include <array>
#include <vector>

// All active type definitions live here.
// Python supplies model, solver, collision and starting state inputs.
// Binding constructors fill inputs; preparation fills derived and solver values.
// Keep defaults for identity transforms, new history and partially filled storage.
namespace nanophysx {

using Vec2 = Eigen::Vector2f;
using Vec3 = Eigen::Vector3f;
using Mat3 = Eigen::Matrix3f;
using Quat = Eigen::Quaternionf;
// Motion stores angular then linear components. Force stores linear then angular.
using SpatialVec = Eigen::Matrix<float, 6, 1>;
using SpatialMat = Eigen::Matrix<float, 6, 6>;
using RowSpatialVec = Eigen::Matrix<float, 1, 6>;

/*
Frame notation used throughout sim:
- T_AB is the pose of frame B relative to frame A.
- q_AB and R_AB rotate components from B into A: v_A = R_AB * v_B.
- p_AB is the vector from A's origin to B's origin, resolved in A.
- Transform3 holding T_AB therefore maps a point as x_A = p_AB + R_AB * x_B.
- "World", "Local", and "InChild" suffixes name the frame in which components
  are resolved; they do not name the direction of a transform.

Rotations use Eigen's right-handed active quaternion convention. Composition
follows matrix order: q_AC = q_AB * q_BC.
*/
struct Transform3 {
	// Maps local points into the parent frame as p + q * point.
	Vec3 p = Vec3::Zero();
	Quat q = Quat::Identity();
};

enum class CollisionShapeType { Segment, Box };
enum class MaterialCombineMode { Average, Minimum, Multiply, Maximum };
enum class SolverType { PGS, TGS };
enum class ContactResponseMode { KMatrix, ImpulseResponseBasis };
enum class StepStatus { Ok, NonFiniteState };

struct Body {
	// Physical properties. Virtual links are massless frames without collision shapes.
	// Pose, momentum and pending forces belong to Data.
	float mass = 0.0f;
	Mat3 inertiaBody = Mat3::Zero();
	bool isVirtual;
	float maxContactImpulse = 0.0f;

	// Shape, centered at the body center of mass. Segment plus margin is a capsule.
	CollisionShapeType coreType = CollisionShapeType::Box;
	Vec3 halfExtents = Vec3::Zero();
	float halfLength = 0.0f;
	float margin = 0.0f;
	float contactOffset = {};
	float restOffset = 0.0f;
	float torsionalPatchRadius = 0.0f;
	float minTorsionalPatchRadius = 0.0f;

	// Surface inputs. Contact holds the combined values for a touching pair.
	float staticFriction = {};
	float dynamicFriction = {};
	float restitution = {};
	MaterialCombineMode frictionCombineMode = MaterialCombineMode::Average;
	MaterialCombineMode restitutionCombineMode = MaterialCombineMode::Average;
};

struct Joint {
	// One revolute joint per link. Its index is the child body index.
	// Parent -1 means the fixed base. The axis is resolved in the child frame.
	int parentBody = -1;
	Vec3 parentComToJoint;
	Vec3 jointToChildCom;
	Quat restRotationParentToChild;
	Vec3 axis;
	bool dofLocked = false;
	float armature = 0.0f;

	// Drive settings. Positions and targets belong to Data.
	float kp = 0.0f;
	float kd = 0.0f;
	float driveMaxForce = 0.0f;

	// Joint friction.
	float staticFrictionEffort = 0.0f;
	float dynamicFrictionEffort = 0.0f;
	float viscousFrictionCoefficient = 0.0f;

	// Position bounds always apply to unlocked joints.
	float limitLower = 0.0f;
	float limitUpper = 0.0f;
	float maxJointVelocity = {};
};

struct Model {
	// N links and joints, then one free body at index N. Parents precede children.
	// Locked joints and virtual links keep their slots in all indexed arrays.
	// When built, N is joints.size() and bodies.size() is N + 1.
	std::vector<Body> bodies;
	std::vector<Joint> joints;
	Transform3 basePoseWorld;
	std::vector<std::array<int, 2>> selfCollisionLinkPairs;
	// Generated during simulation construction and reused across steps and resets.
	std::vector<std::array<int, 2>> candidatePairs;
	Vec3 gravity;
	// Physical damping applied to the single free body.
	float rigidBodyMomentumDampingRate;

	// Ground plane and surface inputs. Ground has no entry in bodies.
	Vec3 groundNormal;
	float groundOffset;
	float groundTorsionalPatchRadius = 0.0f;
	float groundMinTorsionalPatchRadius = 0.0f;
	float groundStaticFriction;
	float groundDynamicFriction;
	float groundRestitution;
	MaterialCombineMode groundFrictionCombineMode;
	MaterialCombineMode groundRestitutionCombineMode;
};

struct SolverSettings {
	// Python supplies every setting before construction or stepping.
	float physicsDt;
	float cfmScale;
	SolverType solverType;
	ContactResponseMode contactResponseMode;

	// PGS and TGS retain their own settings and iteration schedules.
	int pgsPositionIterations;
	int pgsVelocityIterations;
	float pgsContactBaumgarte;
	float pgsContactPenetrationSlop;
	float pgsRestitutionVelocityThreshold;
	float pgsMaximumDepenetrationVelocity;
	float pgsJointLimitErp;
	int tgsPositionIterations;
	int tgsVelocityIterations;
	float tgsRestitutionVelocityThreshold;
	float tgsMaximumDepenetrationVelocity;
	float tgsBiasCoefficientScale;
	float tgsMaximumContactScale;

	// Contact solving. Matching and geometry settings belong to Collision.
	float warmStartFactor;
	float frictionAnchorBiasFactor;
	float tangentFallbackAxisThreshold;

	// Numerical safeguards supplied before construction or stepping.
	float minTangentSquaredNorm;
	float minEffectiveInverseMass;
	float minJointConstraintResponse;
	float minJointInertia;
	// Shared by geometry, dynamics or normalization helpers. Keep one source.
	float minNormalizedVectorSquaredNorm;
	// Relative determinant cutoff after accounting for geometry size.
	float minMatrixDeterminant;
};

struct Contact {
	// Body indices: -1 is ground, 0 to N-1 are links, N is the free body.
	int bodyA = -1;
	int bodyB = -1;
	Vec3 pointAWorld;
	Vec3 pointBWorld;
	Vec3 normalWorld;  // Points from B toward A.
	float separation;
	float restDistance = 0.0f;
	float maxNormalImpulse = {};

	// Combined material values. No separate ContactMaterial struct.
	float muStatic = {};
	float muDynamic = {};
	float restitution = {};

	// Warm-start input or published result. Active solve impulses live in constraints.
	float normalImpulse = 0.0f;
	// Used during matching and solving only. Set to -1 on published contacts.
	int manifoldIndex = -1;
	int pointIndex = -1;
	int patchIndex = -1;
};

struct CachedContactPoint {
	Vec3 localPointA;
	Vec3 localPointB;
	Vec3 normalLocalB;
	float separation;  // Previous separation is needed for cache replacement.
	float restDistance;
	float normalImpulse;
	bool matchedThisFrame;
};

struct CachedFrictionPatch {
	Vec3 normalLocalA;
	Vec3 normalLocalB;
	float muStatic;
	float muDynamic;

	// Up to two anchors. Fill all fields at an index before increasing anchorCount.
	std::array<Vec3, 2> anchorLocalA = {Vec3::Zero(), Vec3::Zero()};
	std::array<Vec3, 2> anchorLocalB = {Vec3::Zero(), Vec3::Zero()};
	std::array<Vec3, 2> anchorPointAWorld = {Vec3::Zero(), Vec3::Zero()};
	std::array<Vec3, 2> anchorImpulseWorld = {Vec3::Zero(), Vec3::Zero()};
	int anchorCount = 0;
	int contactCount = 0;
	bool broken = false;
};

struct ContactManifold {
	// Owns pair identity and persistent contact memory. Constraints refer here.
	int bodyA;
	int bodyB;
	float muStatic;
	float muDynamic;
	float restitution;
	std::vector<CachedContactPoint> points;
	std::vector<CachedFrictionPatch> frictionPatches;
};

struct InitialState {
	Eigen::VectorXf q;
	Eigen::VectorXf qd;
	Eigen::VectorXf targetQ;
	Eigen::VectorXf targetQd;
	Transform3 rigidPoseWorld;
	Vec3 rigidLinearVelocityWorld;
	Vec3 rigidAngularVelocityWorld;
};

struct Data {
	// Current joint state. Joint vectors have N entries, including locked joints.
	Eigen::VectorXf q;
	Eigen::VectorXf qd;

	// Free body state. Pose and both momenta are resolved in world coordinates.
	// Velocities are calculated from these momenta and belong to DerivedData.
	Transform3 rigidPoseWorld;
	Vec3 rigidLinearMomentumWorld;
	Vec3 rigidAngularMomentumWorld;

	// Targets persist until explicitly changed.
	Eigen::VectorXf targetQ;
	Eigen::VectorXf targetQd;

	// Pending forces survive preparation and clear after consumption or reset.
	Eigen::VectorXf tau;
	// Free body force and torque are world vectors. Torque is about its center of mass.
	Vec3 rigidForceWorld = Vec3::Zero();
	Vec3 rigidTorqueWorld = Vec3::Zero();

	// Contact memory persists between steps.
	std::vector<ContactManifold> manifolds;

	// Reported acceleration includes constraint effects. Contacts are result snapshots.
	Eigen::VectorXf qdd;
	std::vector<Contact> contacts;
	// Parent-on-child wrench in world axes, about each link COM, from the last step.
	std::vector<SpatialVec> linkIncomingJointForceWorld;
};

struct DerivedData {
	// Model-dependent values. Rebuild when their properties or topology change.
	bool serialChain;
	std::vector<int> articulationSolveOrder;
	std::vector<SpatialVec> motionSubspace;
	std::vector<Vec3> constraintAxisInChild;
	std::vector<SpatialMat> linkInertia;
	// Free body inverse properties refresh when mass or body inertia changes.
	float rigidInverseMass;
	Mat3 rigidInverseInertiaBody;

	// Pose-dependent values. Joint and link arrays use index i.
	std::vector<Transform3> linkPoseWorld;
	std::vector<Quat> rotationParentToChild;
	std::vector<Vec3> parentComToChildComInChild;
	std::vector<SpatialMat> parentToChildMotion;
	std::vector<SpatialMat> childToParentForce;
	// Pose-dependent mapping from joint speeds to local link velocity.
	std::vector<Eigen::MatrixXf> linkVelocityJacobianLocal;
	// Refresh after orientation or body inverse inertia changes.
	Mat3 rigidInverseInertiaWorld;

	// Cached link velocities. On-demand contact queries use current joint velocities instead.
	std::vector<SpatialVec> linkTwistLocal;
	// Refresh free body velocities after momentum, inverse mass or world inverse inertia changes.
	Vec3 rigidLinearVelocityWorld;
	Vec3 rigidAngularVelocityWorld;
};

struct Dynamics {
	// ABA factors at the starting pose. Keep them fixed through TGS substeps.
	std::vector<SpatialMat> articulatedInertia;
	std::vector<SpatialVec> projectedInertia;
	std::vector<float> inverseJointInertia;
	std::vector<SpatialMat> jointProjection;

	// Forward dynamics. Arrays share the link or joint index.
	std::vector<SpatialVec> biasForce;
	std::vector<SpatialVec> coriolis;
	Eigen::VectorXf jointForce;
	std::vector<SpatialVec> linkAcceleration;
	std::vector<SpatialVec> linkForceImpulse;

	// Reused per impulse request. Serial recovery leaves downstream responses zero.
	std::vector<SpatialVec> impulseArticulated;
	std::vector<SpatialVec> impulseLinkDeltaVelocities;
	Eigen::VectorXf impulseJointDeltaVelocity;
	std::vector<SpatialVec> impulseLinkTwists;
	std::vector<SpatialMat> impulseResponseBasis;  // Bk: 6x6 local spatial response per link.
	// Jk: Nx6 joint response per link, built alongside Bk at the starting pose.
	std::vector<Eigen::MatrixXf> impulseJointResponseBasis;
	std::vector<float> linkCfm;
};

struct Collision {
	// Configuration for contact matching and history. Preserve when clearing work.
	float matchDistance;
	float breakingThreshold;
	float minNormalDot;
	float minFrictionPatchNormalDot;
	int maxPointsPerManifold;
	float frictionPatchPositionEpsilon;
	float frictionAnchorReuseScale;
	float frictionAnchorDuplicateDistanceSquared;

	// Geometry search tolerances and iteration limits.
	float convexDistanceTolerance;
	float convexFaceTolerance;
	int gjkMaxIterations;
	int epaMaxIterations;
	float featurePerpendicularThreshold;
	float featureAlignedThreshold;
	float basisReferenceAxisThreshold;
	float segmentParallelThreshold;
	float capsuleParallelThreshold;

	// Per-pair candidates, final contacts, and contact reduction storage.
	std::vector<Contact> candidates;
	std::vector<Contact> contacts;
	std::vector<Contact> reducedContacts;
	std::vector<bool> grouped;
	std::vector<int> pairContactIndices;
	std::vector<int> selectedContactIndices;
	std::vector<std::vector<int>> patchContactIndices;
	std::vector<std::vector<int>> manifoldContactIndices;

	// GJK simplex. Fill aligned entries before increasing simplexCount.
	// Support points store A minus B, with all points resolved in world coordinates.
	std::array<Vec3, 4> simplexPoint = {Vec3::Zero(), Vec3::Zero(), Vec3::Zero(), Vec3::Zero()};
	std::array<Vec3, 4> simplexPointAWorld = {Vec3::Zero(), Vec3::Zero(), Vec3::Zero(), Vec3::Zero()};
	std::array<Vec3, 4> simplexPointBWorld = {Vec3::Zero(), Vec3::Zero(), Vec3::Zero(), Vec3::Zero()};
	std::array<float, 4> simplexWeight = {};
	int simplexCount = 0;
	Vec3 gjkPointAWorld = Vec3::Zero();
	Vec3 gjkPointBWorld = Vec3::Zero();
	float gjkDistance = 0.0f;

	// EPA seed and vertex arrays each share their own index.
	std::vector<Vec3> epaSeedPoint;
	std::vector<Vec3> epaSeedPointAWorld;
	std::vector<Vec3> epaSeedPointBWorld;
	std::vector<Vec3> epaPoint;
	std::vector<Vec3> epaPointAWorld;
	std::vector<Vec3> epaPointBWorld;
	// These three face arrays share a face index.
	std::vector<std::array<int, 3>> epaFaceVertex;
	std::vector<Vec3> epaFaceNormal;
	std::vector<float> epaFaceDistance;
	std::vector<std::array<int, 2>> epaHorizon;

	// Witness after adding shape margins to the GJK or EPA core result.
	bool witnessValid = false;
	Vec3 witnessPointAWorld = Vec3::Zero();
	Vec3 witnessPointBWorld = Vec3::Zero();
	Vec3 witnessNormalWorld = Vec3(0.0f, 0.0f, 1.0f);
	float witnessSeparation = 0.0f;

	// Features use side 0 for A and 1 for B. Read points only below featureCount.
	std::array<std::array<Vec3, 4>, 2> featurePointWorld;
	std::array<int, 2> featureCount = {};
	// Projected polygons are two-dimensional.
	std::vector<Vec2> projectedA;
	std::vector<Vec2> projectedB;
	std::vector<Vec2> clippingBuffer;
};

struct ContactConstraint {
	// One patch groups its normal rows and up to two friction anchors.
	// Pair identity and friction history come from the indexed manifold patch.
	int manifoldIndex;
	int patchIndex;
	float cfm;

	// Cached patches can retain anchors without normals.
	// Prepare and write back those anchors, but skip their iterative solve until pruning.
	// Normal arrays follow contactIndices.
	// Geometry is in collision.contacts. Keep that contact order stable during solving.
	// Indices are valid through write back, before pruning history and publishing contacts.
	std::vector<int> contactIndices;
	// Physical responses exclude CFM so regularization cannot activate an immovable row.
	std::vector<float> normalResponse;
	// Point J: Nx3 world impulse response per articulation contact side in K mode.
	std::vector<std::array<Eigen::MatrixXf, 2>> normalJointResponse;
	std::vector<float> normalImpulse;
	std::vector<float> normalBias;
	std::vector<float> restitutionTargetVelocity;
	std::vector<float> normalTargetVelocity;

	// TGS normal geometry and error at the starting pose. PGS does not read these.
	std::vector<Vec3> normalLocalA;
	std::vector<Vec3> normalLocalB;
	std::vector<float> normalInitialGeometricError;
	std::vector<float> normalInitialError;
	std::vector<float> normalBiasScale;

	// Anchor arrays share an anchor index. Suffixes 0 and 1 name tangent directions.
	std::array<Vec3, 2> frictionPointAWorld = {Vec3::Zero(), Vec3::Zero()};
	std::array<Vec3, 2> frictionPointBWorld = {Vec3::Zero(), Vec3::Zero()};
	std::array<Vec3, 2> frictionTangent0World = {Vec3(1.0f, 0.0f, 0.0f), Vec3(1.0f, 0.0f, 0.0f)};
	std::array<Vec3, 2> frictionTangent1World = {Vec3(0.0f, 1.0f, 0.0f), Vec3(0.0f, 1.0f, 0.0f)};
	// Physical responses, as for normal rows.
	std::array<float, 2> frictionResponse0;
	std::array<float, 2> frictionResponse1;
	// Point J: Nx3 world impulse response per articulation anchor side in K mode.
	std::array<std::array<Eigen::MatrixXf, 2>, 2> frictionJointResponse;
	std::array<float, 2> frictionBias0;
	std::array<float, 2> frictionBias1;
	std::array<float, 2> frictionImpulse0;
	std::array<float, 2> frictionImpulse1;
	// Preserve TGS preparation snapshots; these are not editable history anchors.
	std::array<Vec3, 2> frictionLocalA = {Vec3::Zero(), Vec3::Zero()};
	std::array<Vec3, 2> frictionLocalB = {Vec3::Zero(), Vec3::Zero()};
	std::array<bool, 2> frictionBroken;

	// Shared twist row for a single anchor. Impulse starts at zero each step.
	Vec3 torsionalAxisWorld;
	float torsionalFrictionScale = 0.0f;
	float torsionalResponse;
	float torsionalImpulse;
	Eigen::VectorXf torsionalJointResponse;
};

struct JointConstraint {
	// One slot per joint. Solvers use only fully prepared rows.
	bool active;
	// Friction and limits share the stabilized response.
	float reciprocalRegularizedResponse;
	Eigen::VectorXf deltaVelocityPerImpulse;

	// Joint drives.
	float driveImpulse;
	float driveMaxImpulse;
	float driveTargetVelocityWithBias;
	float driveVelocityMultiplier;
	float driveImpulseMultiplier;
	float driveBiasCoefficient;		// TGS only.
	float driveTargetPositionBias;	// TGS only.

	// Joint friction.
	float frictionImpulse;
	float staticFrictionImpulse;
	float dynamicFrictionImpulse;
	float viscousFrictionImpulseCoefficient;

	// Position and velocity limits share the prepared response.
	float limitErrorLow;
	float limitErrorHigh;
	float limitImpulseLow;
	float limitImpulseHigh;
};

struct Constraints {
	std::vector<ContactConstraint> contacts;
	std::vector<int> externalContactIndices;
	std::vector<std::vector<int>> groundContactIndicesByBody;
	std::vector<JointConstraint> joints;
};

struct SolverData {
	Eigen::VectorXf velocityBeforeConstraints;
	// PGS integrates positions with these saved velocities.
	Eigen::VectorXf postPositionPhaseJointVelocities;
	Vec3 postPositionPhaseLinearVelocity = Vec3::Zero();
	Vec3 postPositionPhaseAngularVelocity = Vec3::Zero();

	// TGS stores N predicted joint positions and N+1 body poses.
	// Pose N is the predicted free body pose. Its properties and momenta are not copied.
	// Initialize from current poses each step and advance only these predicted poses.
	Eigen::VectorXf temporalQ;
	std::vector<Transform3> temporalBodyPoseWorld;
	Eigen::VectorXf jointPositionDelta;
	float substepDt;
	float elapsedTime;
	float tgsBiasCoefficient;
	float tgsContactScale;
};

struct ScratchData {
	Dynamics dynamics;
	Constraints constraints;
	SolverData solver;
};

struct Simulation {
	Model model;
	SolverSettings settings;
	Data data;
	DerivedData derived_data;
	// Collision owns its persistent configuration and reusable work arrays.
	Collision collision;
	ScratchData scratch;

	Simulation(Model modelValue, const SolverSettings& solverSettings, Collision collisionValue);
	Simulation(const Simulation&) = delete;
	Simulation& operator=(const Simulation&) = delete;
	Simulation(Simulation&&) = delete;
	Simulation& operator=(Simulation&&) = delete;

	// Restore primary state and targets, clear transient work, then refresh derived state.
	StepStatus reset(InitialState initialState);
	StepStatus step();
};

}  // namespace nanophysx
