// =============================================================================
// main_mixed_contact.cpp - ABA arm + rigid box + ground contact demo
// =============================================================================
#include <cmath>
#include <cstdio>
#include <filesystem>

#include "mixed_contact_setup.h"

int main() {
	MixedContactWorld world = makeMixedContactDemoWorld();

	const float dt = 1.0f / 120.0f;
	const int numSteps = 120 * 4;

	std::filesystem::create_directories("logs");
	const char* csvPath = "logs/sim_output_mixed_contact.csv";
	FILE* csv = fopen(csvPath, "w");
	fprintf(csv,
			"t,total,aba_ground,box_ground,aba_box,"
			"max_pen,total_lambda,aba_ground_lambda,box_ground_lambda,"
			"aba_box_lambda,total_friction,max_friction,friction_patches,"
			"friction_anchors,box_px,box_py,box_pz,box_vx,box_vy,box_vz,"
			"box_qw,box_qx,box_qy,box_qz,"
			"q1,qd1,target1,tau1,"
			"q2,qd2,target2,tau2,"
			"q3,qd3,target3,tau3,"
			"l1x,l1y,l1z,l1qw,l1qx,l1qy,l1qz,"
			"l2x,l2y,l2z,l2qw,l2qx,l2qy,l2qz,"
			"l3x,l3y,l3z,l3qw,l3qx,l3qy,l3qz\n");

	printf("NanoPhysics - mixed ABA/box contact demo\n");
	printf("========================================\n");
	printf(
		"%-7s %-8s %-8s %-8s %-8s %-9s %-9s %-9s %-9s %-9s "
		"%-9s %-9s %-9s %-9s %-9s %-9s %-9s %-9s %-9s %-9s %-9s %-9s\n",
		"t(s)", "total", "abaGnd", "boxGnd", "abaBox", "maxPen", "sumLam",
		"abLam", "boxZ", "boxVz", "q1", "qd1", "target1", "tau1", "q2", "qd2",
		"target2", "tau2", "q3", "qd3", "target3", "tau3");

	for (int step = 0; step < numSteps; ++step) {
		const float t = step * dt;

		world.articulation.setJointTarget(0, 0.15f * std::sin(0.7f * t));
		world.articulation.setJointTarget(1, -0.25f + 0.25f * std::sin(1.0f * t));
		world.articulation.setJointTarget(2, -0.55f + 0.15f * std::sin(1.3f * t));

		world.step(dt);

		const RigidBody& box = world.boxes[0];
		const MixedContactStats& stats = world.lastStats;
		const MixedContactDiagnostics& diag = world.lastDiagnostics;
		const auto& j1 = world.articulation.joints[0];
		const auto& j2 = world.articulation.joints[1];
		const auto& j3 = world.articulation.joints[2];
		const Transform3& l1 = world.articulation.linkPoseWorld[0];
		const Transform3& l2 = world.articulation.linkPoseWorld[1];
		const Transform3& l3 = world.articulation.linkPoseWorld[2];
		fprintf(csv,
				"%.6f,%d,%d,%d,%d,"
				"%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%d,%d,"
				"%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,"
				"%.6f,%.6f,%.6f,%.6f,"
				"%.6f,%.6f,%.6f,%.6f,"
				"%.6f,%.6f,%.6f,%.6f,"
				"%.6f,%.6f,%.6f,%.6f,"
				"%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,"
				"%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,"
				"%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n",
				t, stats.totalContacts, stats.abaGroundContacts,
				stats.boxGroundContacts, stats.abaBoxContacts, diag.maxPenetration,
				diag.totalLambda, diag.abaGroundLambda, diag.boxGroundLambda,
				diag.abaBoxLambda, diag.totalFrictionImpulse,
				diag.maxFrictionImpulse, diag.frictionPatchCount,
				diag.frictionAnchorCount, box.position.x(), box.position.y(),
				box.position.z(), box.linearVelocity.x(), box.linearVelocity.y(),
				box.linearVelocity.z(), box.orientation.w(), box.orientation.x(),
				box.orientation.y(), box.orientation.z(), j1.q, j1.qd, j1.targetQ,
				j1.tau, j2.q, j2.qd, j2.targetQ, j2.tau, j3.q, j3.qd, j3.targetQ,
				j3.tau, l1.p.x(), l1.p.y(), l1.p.z(), l1.q.w(), l1.q.x(), l1.q.y(),
				l1.q.z(), l2.p.x(), l2.p.y(), l2.p.z(), l2.q.w(), l2.q.x(),
				l2.q.y(), l2.q.z(), l3.p.x(), l3.p.y(), l3.p.z(), l3.q.w(),
				l3.q.x(), l3.q.y(), l3.q.z());

		if (step % 20 == 0) {
			const MixedContactStats& s = world.lastStats;
			const MixedContactDiagnostics& d = world.lastDiagnostics;
			printf(
				"%-7.2f %-8d %-8d %-8d %-8d %-9.4f %-9.4f %-9.4f %-9.4f %-9.4f "
				"%-9.4f %-9.4f %-9.4f %-9.4f %-9.4f %-9.4f %-9.4f %-9.4f %-9.4f "
				"%-9.4f %-9.4f %-9.4f\n",
				t, s.totalContacts, s.abaGroundContacts, s.boxGroundContacts,
				s.abaBoxContacts, d.maxPenetration, d.totalLambda, d.abaBoxLambda,
				box.position.z(), box.linearVelocity.z(), j1.q, j1.qd, j1.targetQ,
				j1.tau, j2.q, j2.qd, j2.targetQ, j2.tau, j3.q, j3.qd, j3.targetQ,
				j3.tau);
		}
	}

	fclose(csv);
	printf("\nCSV written to %s\n", csvPath);
	return 0;
}
