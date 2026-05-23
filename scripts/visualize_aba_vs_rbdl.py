"""
visualize_aba_vs_rbdl.py
========================

Visualize a 3-link Nano ABA vs RBDL side-by-side simulation CSV.

Usage:
  python3 scripts/visualize_aba_vs_rbdl.py [logs/sim_output_rbdl_vs_nano.csv]
  python3 scripts/visualize_aba_vs_rbdl.py --generate [logs/sim_output_rbdl_vs_nano.csv]
"""

import csv
import os
import subprocess
import sys
from pathlib import Path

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


def world_faces(local_faces, pos, rot, x_offset=0.0):
    # Offset ABA and RBDL sideways so both chains stay readable in one scene.
    shifted_pos = pos + np.array([x_offset, 0.0, 0.0])
    return [face @ rot.T + shifted_pos for face in local_faces]


def load_csv(path):
    frames = []
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader, None)
        for row in reader:
            # The CSV layout mirrors test_aba.cpp's side-by-side export mode.
            v = [float(x) for x in row]
            frames.append({
                "t": v[0],
                "nano_q1": v[1],
                "nano_qd1": v[2],
                "nano_tau1": v[3],
                "nano_q2": v[4],
                "nano_qd2": v[5],
                "nano_tau2": v[6],
                "nano_q3": v[7],
                "nano_qd3": v[8],
                "nano_tau3": v[9],
                "rbdl_q1": v[10],
                "rbdl_qd1": v[11],
                "rbdl_tau1": v[12],
                "rbdl_q2": v[13],
                "rbdl_qd2": v[14],
                "rbdl_tau2": v[15],
                "rbdl_q3": v[16],
                "rbdl_qd3": v[17],
                "rbdl_tau3": v[18],
                "nano_l1_pos": np.array(v[19:22]),
                "nano_l1_rot": quat_to_matrix(*v[22:26]),
                "nano_l2_pos": np.array(v[26:29]),
                "nano_l2_rot": quat_to_matrix(*v[29:33]),
                "nano_l3_pos": np.array(v[33:36]),
                "nano_l3_rot": quat_to_matrix(*v[36:40]),
                "rbdl_l1_pos": np.array(v[40:43]),
                "rbdl_l1_rot": quat_to_matrix(*v[43:47]),
                "rbdl_l2_pos": np.array(v[47:50]),
                "rbdl_l2_rot": quat_to_matrix(*v[50:54]),
                "rbdl_l3_pos": np.array(v[54:57]),
                "rbdl_l3_rot": quat_to_matrix(*v[57:61]),
            })
    return frames


def make_ground(size=2.8):
    xs = np.linspace(-size, size, 2)
    ys = np.linspace(-size, size, 2)
    X, Y = np.meshgrid(xs, ys)
    Z = np.zeros_like(X)
    return X, Y, Z


def ensure_csv(csv_path, force_generate=False):
    if csv_path.exists() and not force_generate:
        return

    repo_dir = Path(__file__).resolve().parent.parent
    build_dir = repo_dir / "build"
    binary = build_dir / "nanophysics_test_aba"

    print(f"Generating {csv_path} via nanophysics_test_aba ...")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    # Build and run the test binary in export mode so visualization uses current code.
    subprocess.run(
        ["cmake", "-S", str(repo_dir), "-B", str(build_dir)],
        check=True,
        cwd=repo_dir,
    )
    subprocess.run(
        ["cmake", "--build", str(build_dir), "--target", "nanophysics_test_aba"],
        check=True,
        cwd=repo_dir,
    )
    subprocess.run(
        [str(binary), "--write-side-by-side-csv", str(csv_path)],
        check=True,
        cwd=repo_dir,
    )


def csv_path_in_logs(path):
    if path.is_absolute() or (path.parts and path.parts[0] == "logs"):
        return path
    return Path("logs") / path


def main():
    force_generate = False
    args = sys.argv[1:]
    if args and args[0] == "--generate":
        force_generate = True
        args = args[1:]

    csv_path = csv_path_in_logs(Path(args[0]) if args else Path("sim_output_rbdl_vs_nano.csv"))
    ensure_csv(csv_path, force_generate=force_generate)
    data = load_csv(csv_path)
    if not data:
        raise ValueError(f"No frames found in {csv_path}")
    print(f"Loaded {len(data)} frames from {csv_path}")

    stride = max(1, len(data) // 500)
    # Downsample very long runs so interactive playback stays smooth.
    frames = data[::stride]

    fig = plt.figure(figsize=(14, 8), facecolor="#0d1117")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.55, 1.0], height_ratios=[1.0, 1.0])
    ax3d = fig.add_subplot(gs[:, 0], projection="3d", facecolor="#0d1117")
    ax_err = fig.add_subplot(gs[0, 1], facecolor="#0d1117")
    ax_tau = fig.add_subplot(gs[1, 1], facecolor="#0d1117")

    for ax in (ax_err, ax_tau):
        ax.grid(True, color="#21262d", linewidth=0.6)
        ax.tick_params(colors="#8b949e", labelsize=8)
        for spine in ax.spines.values():
            spine.set_color("#30363d")

    for pane in (ax3d.xaxis.pane, ax3d.yaxis.pane, ax3d.zaxis.pane):
        pane.fill = False
        pane.set_edgecolor("#30363d")
    ax3d.grid(True, color="#21262d", linewidth=0.5)
    ax3d.tick_params(colors="#8b949e", labelsize=7)
    ax3d.xaxis.label.set_color("#8b949e")
    ax3d.yaxis.label.set_color("#8b949e")
    ax3d.zaxis.label.set_color("#8b949e")
    ax3d.set_xlim(-2.7, 2.7)
    ax3d.set_ylim(-2.2, 2.2)
    ax3d.set_zlim(-2.0, 2.2)
    ax3d.set_xlabel("X")
    ax3d.set_ylabel("Y")
    ax3d.set_zlabel("Z")
    ax3d.set_title("ABA vs RBDL 3-Link Side-by-Side", color="#e6edf3", fontsize=13)
    ax3d.view_init(elev=20, azim=-65)

    gX, gY, gZ = make_ground()
    ax3d.plot_surface(gX, gY, gZ, color="#161b22", alpha=0.72, zorder=0)
    ax3d.plot_wireframe(gX, gY, gZ, color="#30363d", linewidth=0.35, alpha=0.5)

    nano_l1 = Poly3DCollection([np.zeros((4, 3))] * 6, alpha=0.82,
                               facecolor="#58a6ff", edgecolor="#a5d6ff", linewidth=0.8)
    nano_l2 = Poly3DCollection([np.zeros((4, 3))] * 6, alpha=0.82,
                               facecolor="#3fb950", edgecolor="#7ee787", linewidth=0.8)
    nano_l3 = Poly3DCollection([np.zeros((4, 3))] * 6, alpha=0.82,
                               facecolor="#f2cc60", edgecolor="#f9e2a0", linewidth=0.8)
    rbdl_l1 = Poly3DCollection([np.zeros((4, 3))] * 6, alpha=0.46,
                               facecolor="#ff7b72", edgecolor="#ffd1cc", linewidth=0.8)
    rbdl_l2 = Poly3DCollection([np.zeros((4, 3))] * 6, alpha=0.46,
                               facecolor="#d29922", edgecolor="#f2cc60", linewidth=0.8)
    rbdl_l3 = Poly3DCollection([np.zeros((4, 3))] * 6, alpha=0.46,
                               facecolor="#a371f7", edgecolor="#d2a8ff", linewidth=0.8)
    ax3d.add_collection3d(nano_l1)
    ax3d.add_collection3d(nano_l2)
    ax3d.add_collection3d(nano_l3)
    ax3d.add_collection3d(rbdl_l1)
    ax3d.add_collection3d(rbdl_l2)
    ax3d.add_collection3d(rbdl_l3)

    info = ax3d.text2D(
        0.02, 0.98, "", transform=ax3d.transAxes, color="#e6edf3",
        fontsize=9, va="top", fontfamily="monospace"
    )
    ax3d.text(-1.0, -1.95, 1.95, "aba", color="#58a6ff", fontsize=11)
    ax3d.text(0.75, -1.95, 1.95, "rbdl", color="#ff7b72", fontsize=11)

    t_all = np.array([row["t"] for row in frames])
    q1_err = np.array([row["nano_q1"] - row["rbdl_q1"] for row in frames])
    q2_err = np.array([row["nano_q2"] - row["rbdl_q2"] for row in frames])
    q3_err = np.array([row["nano_q3"] - row["rbdl_q3"] for row in frames])
    tau1_err = np.array([row["nano_tau1"] - row["rbdl_tau1"] for row in frames])
    tau2_err = np.array([row["nano_tau2"] - row["rbdl_tau2"] for row in frames])
    tau3_err = np.array([row["nano_tau3"] - row["rbdl_tau3"] for row in frames])

    ax_err.set_title("Joint Angle Error", color="#e6edf3", fontsize=11)
    ax_err.set_xlabel("t [s]", color="#8b949e")
    ax_err.set_ylabel("q_aba - q_rbdl [rad]", color="#8b949e")
    ax_err.plot(t_all, q1_err, color="#58a6ff", linewidth=1.4, label="q1 error")
    ax_err.plot(t_all, q2_err, color="#3fb950", linewidth=1.4, label="q2 error")
    ax_err.plot(t_all, q3_err, color="#f2cc60", linewidth=1.4, label="q3 error")
    err_cursor = ax_err.axvline(t_all[0], color="#e6edf3", linestyle="--", linewidth=0.9, alpha=0.8)
    ax_err.legend(facecolor="#161b22", edgecolor="#30363d", labelcolor="#e6edf3", fontsize=8)

    ax_tau.set_title("PD Torque Error", color="#e6edf3", fontsize=11)
    ax_tau.set_xlabel("t [s]", color="#8b949e")
    ax_tau.set_ylabel("tau_aba - tau_rbdl", color="#8b949e")
    ax_tau.plot(t_all, tau1_err, color="#ff7b72", linewidth=1.4, label="tau1 error")
    ax_tau.plot(t_all, tau2_err, color="#d29922", linewidth=1.4, label="tau2 error")
    ax_tau.plot(t_all, tau3_err, color="#a371f7", linewidth=1.4, label="tau3 error")
    tau_cursor = ax_tau.axvline(t_all[0], color="#e6edf3", linestyle="--", linewidth=0.9, alpha=0.8)
    ax_tau.legend(facecolor="#161b22", edgecolor="#30363d", labelcolor="#e6edf3", fontsize=8)

    def update(i):
        row = frames[i]
        # Advance both the 3D scene and the error cursors with the same frame index.
        nano_l1.set_verts(world_faces(LINK1_FACES, row["nano_l1_pos"], row["nano_l1_rot"], -0.85))
        nano_l2.set_verts(world_faces(LINK2_FACES, row["nano_l2_pos"], row["nano_l2_rot"], -0.85))
        nano_l3.set_verts(world_faces(LINK3_FACES, row["nano_l3_pos"], row["nano_l3_rot"], -0.85))
        rbdl_l1.set_verts(world_faces(LINK1_FACES, row["rbdl_l1_pos"], row["rbdl_l1_rot"], 0.85))
        rbdl_l2.set_verts(world_faces(LINK2_FACES, row["rbdl_l2_pos"], row["rbdl_l2_rot"], 0.85))
        rbdl_l3.set_verts(world_faces(LINK3_FACES, row["rbdl_l3_pos"], row["rbdl_l3_rot"], 0.85))
        err_cursor.set_xdata([row["t"], row["t"]])
        tau_cursor.set_xdata([row["t"], row["t"]])

        info.set_text(
            f"t = {row['t']:.2f}s\n"
            f"aba  q = [{row['nano_q1']:+.3f}, {row['nano_q2']:+.3f}, {row['nano_q3']:+.3f}]\n"
            f"rbdl q = [{row['rbdl_q1']:+.3f}, {row['rbdl_q2']:+.3f}, {row['rbdl_q3']:+.3f}]\n"
            f"dq    = [{row['nano_q1'] - row['rbdl_q1']:+.4f}, {row['nano_q2'] - row['rbdl_q2']:+.4f}, {row['nano_q3'] - row['rbdl_q3']:+.4f}]\n"
            f"dtau  = [{row['nano_tau1'] - row['rbdl_tau1']:+.4f}, {row['nano_tau2'] - row['rbdl_tau2']:+.4f}, {row['nano_tau3'] - row['rbdl_tau3']:+.4f}]"
        )
        return (
            nano_l1, nano_l2, nano_l3,
            rbdl_l1, rbdl_l2, rbdl_l3,
            err_cursor, tau_cursor, info,
        )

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
