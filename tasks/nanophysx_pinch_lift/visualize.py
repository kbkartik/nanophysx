from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from pinch_lift_env import NanoPinchLiftEnv
from policy import Agent

from nanosim.model import CONTACT_RESPONSE_MODES

ROOT = Path(__file__).resolve().parents[2]
CM_PER_METER = 100.0
CAPSULE_RADIAL_SEGMENTS = 16
CAPSULE_HEMISPHERE_RINGS = 5
LINK_COLORS = ("#60a5fa", "#3b82f6", "#2563eb", "#fbbf24", "#f59e0b", "#d97706")
CUBE_COLOR = "#a78bfa"


def rotation_matrix(quaternion_w: np.ndarray) -> np.ndarray:
    # The _w suffix says the orientation is expressed in W. More fully, q_WLocal
    # maps object-local components into W; arrays store it as [w, x, y, z].
    w, x, y, z = quaternion_w / np.linalg.norm(quaternion_w)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def box_faces(
    position_w: np.ndarray, quaternion_w: np.ndarray, half_extents: np.ndarray
) -> list[np.ndarray]:
    hx, hy, hz = half_extents
    local_vertices = np.array(
        [
            [-hx, -hy, -hz],
            [hx, -hy, -hz],
            [hx, hy, -hz],
            [-hx, hy, -hz],
            [-hx, -hy, hz],
            [hx, -hy, hz],
            [hx, hy, hz],
            [-hx, hy, hz],
        ]
    )
    vertices_w = local_vertices @ rotation_matrix(quaternion_w).T + position_w
    face_indices = (
        (0, 1, 2, 3),
        (4, 5, 6, 7),
        (0, 1, 5, 4),
        (2, 3, 7, 6),
        (1, 2, 6, 5),
        (3, 0, 4, 7),
    )
    return [vertices_w[list(indices)] for indices in face_indices]


def capsule_faces(
    position_w: np.ndarray, quaternion_w: np.ndarray, half_extents: np.ndarray
) -> list[np.ndarray]:
    radius = half_extents[0]
    segment_half_length = max(half_extents[2] - radius, 0.0)
    ring_specs = [(-segment_half_length - radius, 0.0)]
    for ring in range(1, CAPSULE_HEMISPHERE_RINGS + 1):
        angle = -0.5 * np.pi + 0.5 * np.pi * ring / CAPSULE_HEMISPHERE_RINGS
        ring_specs.append((-segment_half_length + radius * np.sin(angle), radius * np.cos(angle)))
    ring_specs.append((segment_half_length, radius))
    for ring in range(1, CAPSULE_HEMISPHERE_RINGS + 1):
        angle = 0.5 * np.pi * ring / CAPSULE_HEMISPHERE_RINGS
        ring_specs.append((segment_half_length + radius * np.sin(angle), radius * np.cos(angle)))

    angles = np.linspace(0.0, 2.0 * np.pi, CAPSULE_RADIAL_SEGMENTS, endpoint=False)
    rings = [
        np.array(
            [[ring_radius * np.cos(angle), ring_radius * np.sin(angle), z] for angle in angles]
        )
        for z, ring_radius in ring_specs
    ]
    local_faces = []
    for ring_index in range(len(rings) - 1):
        current = rings[ring_index]
        following = rings[ring_index + 1]
        for segment in range(CAPSULE_RADIAL_SEGMENTS):
            next_segment = (segment + 1) % CAPSULE_RADIAL_SEGMENTS
            if ring_specs[ring_index][1] == 0.0:
                face = np.array([current[segment], following[segment], following[next_segment]])
            elif ring_specs[ring_index + 1][1] == 0.0:
                face = np.array([current[segment], following[segment], current[next_segment]])
            else:
                face = np.array(
                    [
                        current[segment],
                        following[segment],
                        following[next_segment],
                        current[next_segment],
                    ]
                )
            local_faces.append(face)

    rotation_w = rotation_matrix(quaternion_w)
    return [face_l @ rotation_w.T + position_w for face_l in local_faces]


def body_values(state: dict[str, Any], body: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    link_count = len(state["link_positions_w"])
    if body < link_count:
        position_w = state["link_positions_w"][body]
        orientation_w = state["link_orientations_w"][body]
    else:
        position_w = state["cube_position_w"]
        orientation_w = state["cube_orientation_w"]
    half_extents = state["body_half_extents"][body]
    return CM_PER_METER * position_w, orientation_w, CM_PER_METER * half_extents


def body_faces(state: dict[str, Any], body: int) -> list[np.ndarray]:
    position_w_cm, orientation_w, half_extents_cm = body_values(state, body)
    if state["body_shape_types"][body] == "capsule":
        return capsule_faces(position_w_cm, orientation_w, half_extents_cm)
    return box_faces(position_w_cm, orientation_w, half_extents_cm)


def visualize(frames: Sequence[dict[str, Any]], title: str, playback_speed: float) -> None:
    first_state = frames[0]["state"]
    link_count = len(first_state["link_positions_w"])
    bodies = range(link_count + 1)
    colors = [*LINK_COLORS[:link_count], CUBE_COLOR]
    centers = np.array(
        [body_values(frame["state"], body)[0] for frame in frames for body in bodies]
    )
    maximum_extent = max(float(np.max(body_values(first_state, body)[2])) for body in bodies)
    lower = centers.min(axis=0) - maximum_extent - 3.0
    upper = centers.max(axis=0) + maximum_extent + 3.0
    # Project a rectangle onto the configured plane, including tilted ground.
    normal = np.asarray(first_state["ground_normal"], dtype=np.float64)
    normal_length = np.linalg.norm(normal)
    normal /= normal_length
    offset_cm = CM_PER_METER * first_state["ground_offset"] / normal_length
    plane_axis = int(np.argmax(np.abs(normal)))
    u, v = [axis for axis in range(3) if axis != plane_axis]
    ground = np.zeros((4, 3))
    ground[:, u] = [lower[u], upper[u], upper[u], lower[u]]
    ground[:, v] = [lower[v], lower[v], upper[v], upper[v]]
    ground[:, plane_axis] = (offset_cm - ground @ normal) / normal[plane_axis]
    lower = np.minimum(lower, ground.min(axis=0))
    upper = np.maximum(upper, ground.max(axis=0))
    initial_cube_position_w_cm = body_values(first_state, link_count)[0]

    figure = plt.figure(figsize=(10, 8))
    axes = figure.add_subplot(111, projection="3d")
    axes.set_title(title)
    axes.set_xlabel("World X (cm)")
    axes.set_ylabel("World Y (cm)")
    axes.set_zlabel("World Z (cm)")
    axes.set_xlim(lower[0], upper[0])
    axes.set_ylim(lower[1], upper[1])
    axes.set_zlim(lower[2], upper[2])
    axes.set_box_aspect(np.maximum(upper - lower, 1.0))
    axes.view_init(elev=18, azim=-90)
    axes.add_collection3d(
        Poly3DCollection(
            [ground],
            facecolor="#d1d5db",
            edgecolor="#6b7280",
            alpha=0.45,
        )
    )

    artists = []
    for body, color in zip(bodies, colors):
        artist = Poly3DCollection(
            body_faces(first_state, body),
            facecolor=color,
            edgecolor="#111827",
            linewidth=0.8,
        )
        axes.add_collection3d(artist)
        artists.append(artist)
    status = axes.text2D(0.02, 0.96, "", transform=axes.transAxes, va="top")

    def update(frame_index: int):
        frame = frames[frame_index]
        state = frame["state"]
        for artist, body in zip(artists, bodies):
            artist.set_verts(body_faces(state, body))

        joint_values = ", ".join(
            f"{np.degrees(float(value)):.1f}" for value in state["joint_positions"]
        )
        cube_displacement_w_cm = body_values(state, link_count)[0] - initial_cube_position_w_cm
        task_status = (
            f"\nreward={frame['reward']:.3f}, return={frame['episode_return']:.3f}"
            f"\nsuccess={frame['is_success']}"
        )
        if frame["failure_reason"] != "none":
            task_status += f"\nfailure={frame['failure_reason']}"
        status.set_text(
            f"time={frame['time']:.2f} s\n"
            f"q (deg)=({joint_values})\n"
            f"cube displacement={np.linalg.norm(cube_displacement_w_cm):.2f} cm\n"
            f"cube lift={cube_displacement_w_cm[2]:.2f} cm\n"
            f"{task_status}"
        )
        return [*artists, status]

    frame_duration = frames[1]["time"] - frames[0]["time"] if len(frames) > 1 else 0.02
    animation = FuncAnimation(
        figure,
        update,
        frames=len(frames),
        interval=max(1, round(1000.0 * frame_duration / playback_speed)),
        repeat=True,
        blit=False,
    )
    figure.nanosim_animation = animation
    plt.show()


def latest_checkpoint() -> Path:
    checkpoints = list((ROOT / "runs").glob("*/checkpoint.pt"))
    if not checkpoints:
        raise FileNotFoundError("no checkpoint.pt was found under runs/")
    return max(checkpoints, key=lambda path: path.stat().st_mtime)


def load_policy(
    checkpoint_path: Path, seed: int | None, contact_response_mode=None
) -> tuple[NanoPinchLiftEnv, Agent, np.ndarray, int]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    environment_config = checkpoint["environment_config"].copy()
    if contact_response_mode is not None:
        environment_config["contact_response_mode"] = contact_response_mode
    environment = NanoPinchLiftEnv(environment_config)
    agent = Agent(environment.observation_space.shape[0], environment.action_space.shape[0])
    agent.load_state_dict(checkpoint["agent"])
    agent.eval()

    reset_seed = checkpoint["seed"] if seed is None else seed
    observation, _ = environment.reset(seed=reset_seed)
    return environment, agent, observation, reset_seed


def frame(time: float, state: dict[str, Any], info: dict) -> dict[str, Any]:
    return {
        "time": time,
        "state": state,
        "reward": float(info["reward"]),
        "episode_return": float(info["episode_return"]),
        "is_success": bool(info["is_success"]),
        "failure_reason": info["failure_reason"],
    }


def capture_state(environment: NanoPinchLiftEnv) -> dict[str, Any]:
    link_poses = [
        environment.sim.link_pose(link_id) for link_id in environment.scene.hand_physical_link_ids
    ]
    return {
        "body_half_extents": environment.scene.body_half_extents,
        "body_shape_types": environment.scene.body_shape_types,
        "ground_normal": environment.scene.ground_normal,
        "ground_offset": environment.scene.ground_offset,
        "joint_positions": environment.sim.joint_positions,
        "link_positions_w": np.asarray([pose[0] for pose in link_poses], dtype=np.float32),
        "link_orientations_w": np.asarray([pose[1] for pose in link_poses], dtype=np.float32),
        "cube_position_w": environment.sim.rigid_body_position,
        "cube_orientation_w": environment.sim.rigid_body_orientation,
    }


def record_episode(
    checkpoint_path: Path, seed: int | None, contact_response_mode=None
) -> tuple[list[dict[str, Any]], dict[str, float | int | bool | str]]:
    environment, agent, observation, reset_seed = load_policy(
        checkpoint_path, seed, contact_response_mode
    )
    initial_info = {
        "reward": 0.0,
        "episode_return": 0.0,
        "is_success": False,
        "failure_reason": "none",
    }
    frames = [frame(0.0, capture_state(environment), initial_info)]
    episode_return = 0.0
    maximum_lift = 0.0

    while True:
        with torch.no_grad():
            command = agent.deterministic_action(torch.from_numpy(observation)).numpy()
        observation, reward, terminated, truncated, info = environment.step(command)
        episode_return += reward
        maximum_lift = max(maximum_lift, info["lift_height"])
        info["reward"] = reward
        info["episode_return"] = episode_return
        frames.append(frame(info["step"] * environment.dt, capture_state(environment), info))
        if terminated or truncated:
            break

    summary = {
        "seed": reset_seed,
        "steps": info["step"],
        "episode_return": episode_return,
        "maximum_lift": maximum_lift,
        "is_success": info["is_success"],
        "failure_reason": info["failure_reason"],
    }
    return frames, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize a trained pinch-and-lift policy.")
    parser.add_argument("--checkpoint", type=Path, help="Defaults to the newest checkpoint.")
    parser.add_argument("--seed", type=int, help="Defaults to the training seed.")
    parser.add_argument(
        "--contact-response-mode",
        choices=CONTACT_RESPONSE_MODES,
        help="Override the contact response mode saved in the checkpoint.",
    )
    parser.add_argument("--speed", type=float, default=2.0, help="Playback multiplier.")
    args = parser.parse_args()
    if args.speed <= 0.0:
        parser.error("--speed must be greater than zero")

    checkpoint_path = (args.checkpoint or latest_checkpoint()).resolve()
    frames, summary = record_episode(checkpoint_path, args.seed, args.contact_response_mode)
    outcome = "success" if summary["is_success"] else summary["failure_reason"]
    print(f"checkpoint={checkpoint_path}")
    print(
        f"outcome={outcome} seed={summary['seed']} steps={summary['steps']} "
        f"return={summary['episode_return']:.3f} "
        f"maximum_lift={1000.0 * summary['maximum_lift']:.3f} mm"
    )
    visualize(frames, f"Trained pinch-and-lift policy: {outcome}", args.speed)


if __name__ == "__main__":
    main()
