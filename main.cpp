// =============================================================================
// main.cpp — NanoPhysics entry point
// =============================================================================
// Spawns a 1 kg cube 5 metres above the ground, runs a 5-second simulation at
// 60 Hz, and writes the cube's state to stdout and a CSV file for
// visualisation.
//
// Build:
//   mkdir build && cd build && cmake .. && make
//   ./nanophysics
//
// Visualise:
//   python3 ../visualize.py sim_output.csv
// =============================================================================
#include "world.h"
#include <cstdio>

int main() {
  // ── Create world ─────────────────────────────────────────────────────────
  PhysicsWorld world;

  // ── Spawn a cube ─────────────────────────────────────────────────────────
  // mass = 1 kg, half-extent = 0.5 m  → 1 m³ cube
  RigidBody cube = makeCube(1.0f, 0.5f);
  cube.position = {0.0f, 0.0f, 5.0f}; // 5 m above the ground plane (Z-up)

  // Optional: give the cube a slight initial spin (set via angular momentum).
  // L = I_body · ω₀   (angular velocity ω is a derived variable, not primary)
  Vec3 omega0{0.5f, 0.2f, 0.3f}; // desired initial ω [rad/s]
  cube.angularMomentum = cube.I_body * omega0;

  world.addBody(cube);

  // ── Simulation parameters ─────────────────────────────────────────────────
  const float dt = 1.0f / 60.0f; // 60 Hz time step
  const int numSteps = 60 * 5;   // 5 seconds of simulation

  // ── Open CSV for the Python visualiser ───────────────────────────────────
  FILE *csv = fopen("sim_output.csv", "w");
  fprintf(csv, "t,px,py,pz,qw,qx,qy,qz,vx,vy,vz\n");

  printf("NanoPhysics — cube drop simulation\n");
  printf("====================================\n");
  printf("%-8s  %-8s  %-8s  %-8s\n", "t (s)", "z (m)", "vz (m/s)", "status");
  printf("%-8s  %-8s  %-8s  %-8s\n", "------", "------", "--------", "------");

  // ── Main simulation loop ──────────────────────────────────────────────────
  for (int step = 0; step < numSteps; step++) {
    float t = step * dt;

    // Step the physics world
    world.step(dt);

    // Shorthand for cube state
    const RigidBody &b = world.bodies[0];

    // Write CSV row (every step — visualiser needs all data)
    fprintf(csv, "%.4f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n", t,
            b.position.x(), b.position.y(), b.position.z(), b.orientation.w(),
            b.orientation.x(), b.orientation.y(), b.orientation.z(),
            b.linearVelocity.x(), b.linearVelocity.y(), b.linearVelocity.z());

    // Print console summary every 0.5 s
    if (step % 30 == 0) {
      const char *status =
          (b.position.z() < 0.52f && std::abs(b.linearVelocity.z()) < 0.1f)
              ? "resting"
              : (b.position.z() < 5.0f ? "falling" : "spawn");
      printf("%-8.2f  %-8.4f  %-8.4f  %s\n", t, b.position.z(),
             b.linearVelocity.z(), status);
    }
  }

  fclose(csv);
  printf("\nSimulation complete. Output written to sim_output.csv\n");
  printf("Visualise with:  python3 ../visualize.py sim_output.csv\n");
  return 0;
}
