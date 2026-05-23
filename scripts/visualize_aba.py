"""
visualize_aba.py — NanoPhysics ABA arm visualizer
=================================================
Reads logs/sim_output_aba.csv from main_aba_arm.cpp and shows:
  - 3 articulated links as oriented boxes
  - joint targets vs current angles

The current ABA CSV writes all three link poses, but the header only names
the first two link-pose blocks. This visualizer parses the row layout by
position so it still renders link 3 correctly.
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


LINK1_FACES = box_faces(0.08, 0.08, 0.45)
LINK2_FACES = box_faces(0.07, 0.07, 0.40)
LINK3_FACES = box_faces(0.06, 0.06, 0.32)


def world_faces(local_faces, pos, rot):
    return [face @ rot.T + pos for face in local_faces]


def load_aba_csv(path):
    frames = []
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        for row in reader:
            values = [float(v) for v in row]
            if len(values) < 37:
                raise ValueError(
                    f"Expected at least 37 numeric columns per ABA row, got {len(values)}"
                )

            frames.append({
                "t": values[0],
                "q1": values[1],
                "qd1": values[2],
                "target1": values[3],
                "q2": values[6],
                "qd2": values[7],
                "target2": values[8],
                "q3": values[11],
                "qd3": values[12],
                "target3": values[13],
                "l1_pos": np.array(values[16:19]),
                "l1_rot": quat_to_matrix(*values[19:23]),
                "l2_pos": np.array(values[23:26]),
                "l2_rot": quat_to_matrix(*values[26:30]),
                "l3_pos": np.array(values[30:33]),
                "l3_rot": quat_to_matrix(*values[33:37]),
            })
    return frames


def make_ground(size=3.0):
    xs = np.linspace(-size, size, 2)
    ys = np.linspace(-size, size, 2)
    X, Y = np.meshgrid(xs, ys)
    Z = np.zeros_like(X)
    return X, Y, Z


def main():
    csv_path = sys.argv[1] if len(sys.argv) > 1 else "logs/sim_output_aba.csv"
    data = load_aba_csv(csv_path)
    print(f"Loaded {len(data)} ABA frames from {csv_path}")

    fig = plt.figure(figsize=(10, 8), facecolor="#0d1117")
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
    ax.set_ylim(-2.5, 2.5)
    ax.set_zlim(-2.0, 2.5)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title("NanoPhysics — ABA 3-Link Arm", color="#e6edf3", fontsize=13)
    ax.view_init(elev=20, azim=-65)

    gX, gY, gZ = make_ground(2.5)
    ax.plot_surface(gX, gY, gZ, color="#21262d", alpha=0.7, zorder=0)
    ax.plot_wireframe(gX, gY, gZ, color="#30363d", linewidth=0.4, alpha=0.5)

    l1_poly = Poly3DCollection([np.zeros((4, 3))] * 6,
                               alpha=0.82, facecolor="#58a6ff",
                               edgecolor="#a5d6ff", linewidth=0.8)
    l2_poly = Poly3DCollection([np.zeros((4, 3))] * 6,
                               alpha=0.82, facecolor="#3fb950",
                               edgecolor="#7ee787", linewidth=0.8)
    l3_poly = Poly3DCollection([np.zeros((4, 3))] * 6,
                               alpha=0.82, facecolor="#f2cc60",
                               edgecolor="#f9e2a0", linewidth=0.8)
    ax.add_collection3d(l1_poly)
    ax.add_collection3d(l2_poly)
    ax.add_collection3d(l3_poly)

    info_text = ax.text2D(
        0.02,
        0.97,
        "",
        transform=ax.transAxes,
        color="#e6edf3",
        fontsize=9,
        va="top",
        fontfamily="monospace",
    )

    step = max(1, len(data) // 300)
    frames = data[::step]

    def update(i):
        row = frames[i]

        l1_poly.set_verts(world_faces(LINK1_FACES, row["l1_pos"], row["l1_rot"]))
        l2_poly.set_verts(world_faces(LINK2_FACES, row["l2_pos"], row["l2_rot"]))
        l3_poly.set_verts(world_faces(LINK3_FACES, row["l3_pos"], row["l3_rot"]))

        info_text.set_text(
            f"t   = {row['t']:.2f} s\n"
            f"q1  = {row['q1']:+.3f}   target1 = {row['target1']:+.3f}\n"
            f"q2  = {row['q2']:+.3f}   target2 = {row['target2']:+.3f}\n"
            f"q3  = {row['q3']:+.3f}   target3 = {row['target3']:+.3f}"
        )
        return l1_poly, l2_poly, l3_poly, info_text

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
