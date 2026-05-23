"""
visualize_mixed_contact.py - NanoPhysics mixed contact visualizer
=================================================================

Reads logs/sim_output_mixed_contact.csv from nanophysics_mixed_contact and renders:
  - one rigid box
  - three articulation link boxes
  - the ground plane
  - contact counts and lambda diagnostics

Usage:
  python3 scripts/visualize_mixed_contact.py logs/sim_output_mixed_contact.csv
"""

import csv
import sys

import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np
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
        [0, 1, 2, 3], [4, 5, 6, 7],
        [0, 1, 5, 4], [3, 2, 6, 7],
        [0, 3, 7, 4], [1, 2, 6, 5],
    ]
    return [corners[f] for f in face_idx]


BOX_FACES = box_faces(0.35, 0.35, 0.35)
LINK1_FACES = box_faces(0.08, 0.08, 0.45)
LINK2_FACES = box_faces(0.07, 0.07, 0.40)
LINK3_FACES = box_faces(0.06, 0.06, 0.32)


def world_faces(local_faces, pos, rot):
    return [face @ rot.T + pos for face in local_faces]


def load_csv(path):
    frames = []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            frames.append({
                "t": float(row["t"]),
                "total": int(row["total"]),
                "aba_ground": int(row["aba_ground"]),
                "box_ground": int(row["box_ground"]),
                "aba_box": int(row["aba_box"]),
                "max_pen": float(row["max_pen"]),
                "total_lambda": float(row["total_lambda"]),
                "aba_ground_lambda": float(row["aba_ground_lambda"]),
                "box_ground_lambda": float(row["box_ground_lambda"]),
                "aba_box_lambda": float(row["aba_box_lambda"]),
                "box_pos": np.array([
                    float(row["box_px"]),
                    float(row["box_py"]),
                    float(row["box_pz"]),
                ]),
                "box_vel": np.array([
                    float(row["box_vx"]),
                    float(row["box_vy"]),
                    float(row["box_vz"]),
                ]),
                "box_rot": quat_to_matrix(
                    float(row["box_qw"]),
                    float(row["box_qx"]),
                    float(row["box_qy"]),
                    float(row["box_qz"]),
                ),
                "l1_pos": np.array([
                    float(row["l1x"]),
                    float(row["l1y"]),
                    float(row["l1z"]),
                ]),
                "l1_rot": quat_to_matrix(
                    float(row["l1qw"]),
                    float(row["l1qx"]),
                    float(row["l1qy"]),
                    float(row["l1qz"]),
                ),
                "l2_pos": np.array([
                    float(row["l2x"]),
                    float(row["l2y"]),
                    float(row["l2z"]),
                ]),
                "l2_rot": quat_to_matrix(
                    float(row["l2qw"]),
                    float(row["l2qx"]),
                    float(row["l2qy"]),
                    float(row["l2qz"]),
                ),
                "l3_pos": np.array([
                    float(row["l3x"]),
                    float(row["l3y"]),
                    float(row["l3z"]),
                ]),
                "l3_rot": quat_to_matrix(
                    float(row["l3qw"]),
                    float(row["l3qx"]),
                    float(row["l3qy"]),
                    float(row["l3qz"]),
                ),
            })
    return frames


def make_ground(size=2.8):
    xs = np.linspace(-size, size, 2)
    ys = np.linspace(-size, size, 2)
    X, Y = np.meshgrid(xs, ys)
    Z = np.zeros_like(X)
    return X, Y, Z


def main():
    csv_path = sys.argv[1] if len(sys.argv) > 1 else "logs/sim_output_mixed_contact.csv"
    data = load_csv(csv_path)
    if not data:
        raise ValueError(f"No frames found in {csv_path}")
    print(f"Loaded {len(data)} mixed-contact frames from {csv_path}")

    fig = plt.figure(figsize=(11, 8), facecolor="#0d1117")
    ax = fig.add_subplot(111, projection="3d", facecolor="#0d1117")

    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.fill = False
        pane.set_edgecolor("#30363d")
    ax.grid(True, color="#21262d", linewidth=0.5)
    ax.tick_params(colors="#8b949e", labelsize=7)
    ax.xaxis.label.set_color("#8b949e")
    ax.yaxis.label.set_color("#8b949e")
    ax.zaxis.label.set_color("#8b949e")

    ax.set_xlim(-2.5, 2.5)
    ax.set_ylim(-2.8, 2.5)
    ax.set_zlim(0.0, 2.8)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title("NanoPhysics - Mixed ABA / Rigid Contact", color="#e6edf3", fontsize=13)
    ax.view_init(elev=20, azim=-65)

    gX, gY, gZ = make_ground()
    ax.plot_surface(gX, gY, gZ, color="#161b22", alpha=0.72, zorder=0)
    ax.plot_wireframe(gX, gY, gZ, color="#30363d", linewidth=0.35, alpha=0.5)

    box_poly = Poly3DCollection([np.zeros((4, 3))] * 6,
                                alpha=0.72, facecolor="#ff7b72",
                                edgecolor="#ffd1cc", linewidth=0.8)
    l1_poly = Poly3DCollection([np.zeros((4, 3))] * 6,
                               alpha=0.82, facecolor="#58a6ff",
                               edgecolor="#a5d6ff", linewidth=0.8)
    l2_poly = Poly3DCollection([np.zeros((4, 3))] * 6,
                               alpha=0.82, facecolor="#3fb950",
                               edgecolor="#7ee787", linewidth=0.8)
    l3_poly = Poly3DCollection([np.zeros((4, 3))] * 6,
                               alpha=0.82, facecolor="#f2cc60",
                               edgecolor="#f9e2a0", linewidth=0.8)
    ax.add_collection3d(box_poly)
    ax.add_collection3d(l1_poly)
    ax.add_collection3d(l2_poly)
    ax.add_collection3d(l3_poly)

    info_text = ax.text2D(
        0.02,
        0.98,
        "",
        transform=ax.transAxes,
        color="#e6edf3",
        fontsize=9,
        va="top",
        fontfamily="monospace",
    )

    step = max(1, len(data) // 420)
    frames = data[::step]

    def update(i):
        row = frames[i]

        box_poly.set_verts(world_faces(BOX_FACES, row["box_pos"], row["box_rot"]))
        l1_poly.set_verts(world_faces(LINK1_FACES, row["l1_pos"], row["l1_rot"]))
        l2_poly.set_verts(world_faces(LINK2_FACES, row["l2_pos"], row["l2_rot"]))
        l3_poly.set_verts(world_faces(LINK3_FACES, row["l3_pos"], row["l3_rot"]))

        info_text.set_text(
            f"t        = {row['t']:.2f} s\n"
            f"contacts = total {row['total']:2d} | aba-box {row['aba_box']:2d} | "
            f"box-ground {row['box_ground']:2d} | aba-ground {row['aba_ground']:2d}\n"
            f"lambda   = total {row['total_lambda']:.3f} | aba-box {row['aba_box_lambda']:.3f}\n"
            f"ground   = box {row['box_ground_lambda']:.3f} | aba {row['aba_ground_lambda']:.3f}\n"
            f"max pen  = {row['max_pen']:.5f}\n"
            f"box z/vz = {row['box_pos'][2]:+.3f} / {row['box_vel'][2]:+.3f}"
        )
        return box_poly, l1_poly, l2_poly, l3_poly, info_text

    ani = animation.FuncAnimation(
        fig,
        update,
        frames=len(frames),
        interval=16,
        blit=False,
        repeat=True,
    )
    fig._ani = ani
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
