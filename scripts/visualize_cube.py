"""
visualize_cube.py - NanoPhysics cube visualizer
=========================================
Reads the CSV emitted by ./nanophysics_cube (logs/sim_output.csv) and renders an
animated 3D view of the falling cube using matplotlib.

Usage:
    python3 scripts/visualize_cube.py logs/sim_output.csv

Dependencies:
    pip install matplotlib numpy
"""

import sys
import csv
import math
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

# ─────────────────────────────────────────────────────────────────────────────
# Quaternion → rotation matrix
# ─────────────────────────────────────────────────────────────────────────────
def quat_to_matrix(w, x, y, z):
    """Return a 3×3 numpy rotation matrix from a unit quaternion (w,x,y,z)."""
    return np.array([
        [1-2*(y*y+z*z),   2*(x*y-w*z),   2*(x*z+w*y)],
        [  2*(x*y+w*z), 1-2*(x*x+z*z),   2*(y*z-w*x)],
        [  2*(x*z-w*y),   2*(y*z+w*x), 1-2*(x*x+y*y)]
    ])

# ─────────────────────────────────────────────────────────────────────────────
# Build the 6 faces of a unit cube centred at origin (half-extent = 0.5)
# ─────────────────────────────────────────────────────────────────────────────
def unit_cube_faces():
    """Return list of 6 faces, each as an array of 4 corner vertices (local)."""
    h = 0.5
    corners = np.array([
        [ h,  h,  h], [-h,  h,  h], [-h, -h,  h], [ h, -h,  h],  # front  (+z)
        [ h,  h, -h], [-h,  h, -h], [-h, -h, -h], [ h, -h, -h],  # back   (-z)
    ])
    faces_idx = [
        [0,1,2,3], [4,5,6,7],  # +z / -z faces
        [0,1,5,4], [3,2,6,7],  # +y / -y faces
        [0,3,7,4], [1,2,6,5],  # +x / -x faces
    ]
    return [corners[f] for f in faces_idx]

LOCAL_FACES = unit_cube_faces()

# ─────────────────────────────────────────────────────────────────────────────
# Transform cube faces to world space
# ─────────────────────────────────────────────────────────────────────────────
def cube_world_faces(pos, R):
    """Apply rotation R and translation pos to each local face."""
    world_faces = []
    for face in LOCAL_FACES:
        # face shape: (4, 3)  → rotate → translate
        rotated = face @ R.T  # (4,3) @ (3,3)
        world_faces.append(rotated + pos)
    return world_faces


# ─────────────────────────────────────────────────────────────────────────────
# Ground plane mesh (fixed, transparent grey), Z-up: plane is z = 0
# ─────────────────────────────────────────────────────────────────────────────
def make_ground_patch(size=4.0):
    xs = np.linspace(-size, size, 2)
    ys = np.linspace(-size, size, 2)
    X, Y = np.meshgrid(xs, ys)
    Z = np.zeros_like(X)
    return X, Y, Z


# ─────────────────────────────────────────────────────────────────────────────
# Load CSV
# ─────────────────────────────────────────────────────────────────────────────
def load_csv(path):
    rows = []
    with open(path) as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append({k: float(v) for k, v in r.items()})
    return rows


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    csv_path = sys.argv[1] if len(sys.argv) > 1 else "logs/sim_output.csv"
    data = load_csv(csv_path)
    print(f"Loaded {len(data)} frames from {csv_path}")

    # ── Figure / axes ──────────────────────────────────────────────────────
    fig = plt.figure(figsize=(9, 7), facecolor="#0d1117")
    ax  = fig.add_subplot(111, projection='3d', facecolor="#0d1117")
    ax.set_facecolor("#0d1117")

    # Style grid and panes
    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.fill = False
        pane.set_edgecolor("#30363d")
    ax.grid(True, color="#21262d", linewidth=0.5)
    ax.tick_params(colors="#8b949e", labelsize=7)
    ax.xaxis.label.set_color("#8b949e")
    ax.yaxis.label.set_color("#8b949e")
    ax.zaxis.label.set_color("#8b949e")

    ax.set_xlim(-3, 3)
    ax.set_ylim(-3, 3)
    ax.set_zlim(0, 6.5)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title("NanoPhysics — Cube Drop", color="#e6edf3", fontsize=13, pad=12)

    # Draw ground plane
    gX, gY, gZ = make_ground_patch(3.0)
    ax.plot_surface(gX, gY, gZ, color="#21262d", alpha=0.7, zorder=0)
    ax.plot_wireframe(gX, gY, gZ, color="#30363d", linewidth=0.4, alpha=0.5)

    # ── Cube Poly3DCollection (will be updated each frame) ─────────────────
    cube_poly = Poly3DCollection(
        [np.zeros((4, 3))]*6,   # placeholder geometry
        alpha=0.75,
        facecolor="#388bfd",    # blue cube faces
        edgecolor="#79c0ff",
        linewidth=0.8,
        zorder=5
    )
    ax.add_collection3d(cube_poly)

    # Velocity arrow
    quiver_handle = [None]

    # HUD text
    info_text = ax.text2D(0.02, 0.97, "", transform=ax.transAxes,
                          color="#e6edf3", fontsize=9, va='top',
                          fontfamily='monospace')

    # ── Animation update ────────────────────────────────────────────────────
    # Sub-sample to ~30 fps for smooth playback
    step = max(1, len(data) // 200)
    frames = data[::step]

    def update(frame_idx):
        row = frames[frame_idx]
        pos = np.array([row['px'], row['py'], row['pz']])
        R   = quat_to_matrix(row['qw'], row['qx'], row['qy'], row['qz'])
        vel = np.array([row['vx'], row['vy'], row['vz']])

        # Update cube faces
        world_faces = cube_world_faces(pos, R)
        cube_poly.set_verts(world_faces)

        # Draw velocity vector as an arrow
        if quiver_handle[0] is not None:
            quiver_handle[0].remove()
        speed = np.linalg.norm(vel)
        if speed > 0.05:
            vn = vel / speed * min(speed * 0.15, 1.2)  # scaled arrow
            quiver_handle[0] = ax.quiver(
                pos[0], pos[1], pos[2],
                vn[0], vn[1], vn[2],
                color="#f78166", linewidth=1.5, arrow_length_ratio=0.3
            )
        else:
            quiver_handle[0] = None

        # HUD
        status = "resting" if pos[2] < 0.55 and abs(vel[2]) < 0.1 else "falling"
        info_text.set_text(
            f"t  = {row['t']:.2f} s\n"
            f"z  = {pos[2]:.4f} m\n"
            f"vz = {vel[2]:+.4f} m/s\n"
            f"     {status}"
        )
        return cube_poly, info_text

    ani = animation.FuncAnimation(
        fig, update, frames=len(frames),
        interval=16, blit=False, repeat=True
    )

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
