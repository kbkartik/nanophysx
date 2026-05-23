"""
visualize_maximal_articulation.py - NanoPhysics articulated-link visualizer
======================================================
Reads logs/sim_output_maximal_articulation.csv from main_maximal_articulation.cpp and shows:
  - static base link
  - dynamic child link on revolute-x joint
  - motor target vs current angle
"""

import csv
import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


def quat_to_matrix(w, x, y, z):
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def box_faces(hx, hy, hz):
    corners = np.array([
        [hx, hy, hz], [-hx, hy, hz], [-hx, -hy, hz], [hx, -hy, hz],
        [hx, hy, -hz], [-hx, hy, -hz], [-hx, -hy, -hz], [hx, -hy, -hz],
    ])
    face_idx = [
        [0, 1, 2, 3], [4, 5, 6, 7],  # +z / -z
        [0, 1, 5, 4], [3, 2, 6, 7],  # +y / -y
        [0, 3, 7, 4], [1, 2, 6, 5],  # +x / -x
    ]
    return [corners[f] for f in face_idx]


BASE_FACES = box_faces(0.2, 0.2, 0.2)
CHILD_FACES = box_faces(0.1, 0.1, 0.6)


def world_faces(local_faces, pos, R):
    faces = []
    for face in local_faces:
        faces.append(face @ R.T + pos)
    return faces


def load_csv(path):
    out = []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            out.append({k: float(v) for k, v in r.items()})
    return out


def make_ground(size=3.0):
    xs = np.linspace(-size, size, 2)
    ys = np.linspace(-size, size, 2)
    X, Y = np.meshgrid(xs, ys)
    Z = np.zeros_like(X)
    return X, Y, Z


def main():
    csv_path = sys.argv[1] if len(sys.argv) > 1 else "logs/sim_output_maximal_articulation.csv"
    data = load_csv(csv_path)
    print(f"Loaded {len(data)} frames from {csv_path}")

    fig = plt.figure(figsize=(9, 7), facecolor="#0d1117")
    ax = fig.add_subplot(111, projection="3d", facecolor="#0d1117")

    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.fill = False
        pane.set_edgecolor("#30363d")
    ax.grid(True, color="#21262d", linewidth=0.5)
    ax.tick_params(colors="#8b949e", labelsize=7)
    ax.xaxis.label.set_color("#8b949e")
    ax.yaxis.label.set_color("#8b949e")
    ax.zaxis.label.set_color("#8b949e")

    ax.set_xlim(-2.0, 2.0)
    ax.set_ylim(-2.0, 2.0)
    ax.set_zlim(0.0, 3.0)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title("NanoPhysics — Revolute Joint (X axis)", color="#e6edf3", fontsize=13)
    ax.view_init(elev=20, azim=-65)

    gX, gY, gZ = make_ground(2.0)
    ax.plot_surface(gX, gY, gZ, color="#21262d", alpha=0.7, zorder=0)
    ax.plot_wireframe(gX, gY, gZ, color="#30363d", linewidth=0.4, alpha=0.5)

    base_poly = Poly3DCollection([np.zeros((4, 3))] * 6,
                                 alpha=0.8, facecolor="#8b949e",
                                 edgecolor="#c9d1d9", linewidth=0.7)
    child_poly = Poly3DCollection([np.zeros((4, 3))] * 6,
                                  alpha=0.8, facecolor="#388bfd",
                                  edgecolor="#79c0ff", linewidth=0.8)
    ax.add_collection3d(base_poly)
    ax.add_collection3d(child_poly)

    info_text = ax.text2D(0.02, 0.97, "", transform=ax.transAxes,
                          color="#e6edf3", fontsize=9, va="top",
                          fontfamily="monospace")

    step = max(1, len(data) // 300)
    frames = data[::step]

    def update(i):
        row = frames[i]

        b_pos = np.array([row["bx"], row["by"], row["bz"]])
        c_pos = np.array([row["cx"], row["cy"], row["cz"]])

        b_R = quat_to_matrix(row["bqw"], row["bqx"], row["bqy"], row["bqz"])
        c_R = quat_to_matrix(row["cqw"], row["cqx"], row["cqy"], row["cqz"])

        base_poly.set_verts(world_faces(BASE_FACES, b_pos, b_R))
        child_poly.set_verts(world_faces(CHILD_FACES, c_pos, c_R))

        info_text.set_text(
            f"t      = {row['t']:.2f} s\n"
            f"target = {row['target']:+.3f} rad\n"
            f"angle  = {row['angle']:+.3f} rad\n"
            f"error  = {(row['target'] - row['angle']):+.3f} rad"
        )
        return base_poly, child_poly, info_text

    ani = animation.FuncAnimation(
        fig, update, frames=len(frames),
        interval=16, blit=False, repeat=True
    )
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
