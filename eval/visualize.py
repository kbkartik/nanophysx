from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import _nano_pinch_lift as _binding
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from pinch_lift_env import NanoPinchLiftEnv
from policy import Agent

ROOT = Path(__file__).resolve().parent.parent
CM_PER_METER = 100.0
CAPSULE_RADIAL_SEGMENTS = 16
CAPSULE_HEMISPHERE_RINGS = 5
LINK_COLORS = ("#60a5fa", "#3b82f6", "#2563eb", "#fbbf24", "#f59e0b", "#d97706")
CUBE_COLOR = "#a78bfa"
HAND_PHYSICAL_LINK_IDS = tuple(_binding.hand_physical_link_ids)
HAND_LINK_HALF_EXTENTS = np.asarray(_binding.hand_link_half_extents, dtype=np.float32)
CUBE_HALF_EXTENTS = np.asarray(_binding.cube_half_extents, dtype=np.float32)


def _rotation_matrix(quaternion: np.ndarray) -> np.ndarray:
    w, x, y, z = quaternion / np.linalg.norm(quaternion)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _box_faces(
    position: np.ndarray, quaternion: np.ndarray, half_extents: np.ndarray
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
    vertices = local_vertices @ _rotation_matrix(quaternion).T + position
    face_indices = (
        (0, 1, 2, 3),
        (4, 5, 6, 7),
        (0, 1, 5, 4),
        (2, 3, 7, 6),
        (1, 2, 6, 5),
        (3, 0, 4, 7),
    )
    return [vertices[list(indices)] for indices in face_indices]


def _capsule_faces(
    position: np.ndarray, quaternion: np.ndarray, half_extents: np.ndarray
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

    rotation = _rotation_matrix(quaternion)
    return [face @ rotation.T + position for face in local_faces]


def _body_values(state: dict[str, Any], body: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    link_count = len(state["link_positions"])
    if body < link_count:
        position = state["link_positions"][body]
        orientation = state["link_orientations"][body]
        half_extents = HAND_LINK_HALF_EXTENTS[body]
    else:
        position = state["cube_position"]
        orientation = state["cube_orientation"]
        half_extents = CUBE_HALF_EXTENTS
    return CM_PER_METER * position, orientation, CM_PER_METER * half_extents


def _body_faces(state: dict[str, Any], body: int) -> list[np.ndarray]:
    position, orientation, half_extents = _body_values(state, body)
    if body < len(state["link_positions"]):
        return _capsule_faces(position, orientation, half_extents)
    return _box_faces(position, orientation, half_extents)


def visualize(frames: Sequence[dict[str, Any]], title: str, playback_speed: float) -> None:
    first_state = frames[0]["state"]
    link_count = len(first_state["link_positions"])
    bodies = range(link_count + 1)
    colors = [*LINK_COLORS[:link_count], CUBE_COLOR]
    centers = np.array(
        [_body_values(frame["state"], body)[0] for frame in frames for body in bodies]
    )
    maximum_extent = max(
        float(np.max(_body_values(frame["state"], body)[2])) for frame in frames for body in bodies
    )
    lower = centers.min(axis=0) - maximum_extent - 3.0
    upper = centers.max(axis=0) + maximum_extent + 3.0
    lower[2] = min(lower[2], 0.0)
    initial_cube_position = _body_values(first_state, link_count)[0]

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
            [
                [
                    [lower[0], lower[1], 0.0],
                    [upper[0], lower[1], 0.0],
                    [upper[0], upper[1], 0.0],
                    [lower[0], upper[1], 0.0],
                ]
            ],
            facecolor="#d1d5db",
            edgecolor="#6b7280",
            alpha=0.45,
        )
    )

    artists = []
    for body, color in zip(bodies, colors):
        artist = Poly3DCollection(
            _body_faces(first_state, body),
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
        for artist, body, color in zip(artists, bodies, colors):
            artist.set_verts(_body_faces(state, body))
            artist.set_facecolor(color)

        joint_values = ", ".join(
            f"{np.degrees(float(value)):.1f}" for value in state["joint_positions"]
        )
        cube_displacement = _body_values(state, link_count)[0] - initial_cube_position
        task_status = (
            f"\nreward={frame['reward']:.3f}, return={frame['episode_return']:.3f}"
            f"\nsuccess={frame['is_success']}"
        )
        if frame["failure_reason"] != "none":
            task_status += f"\nfailure={frame['failure_reason']}"
        status.set_text(
            f"time={frame['time']:.2f} s\n"
            f"q (deg)=({joint_values})\n"
            f"cube displacement={np.linalg.norm(cube_displacement):.2f} cm\n"
            f"cube lift={cube_displacement[2]:.2f} cm\n"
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
    figure._nanosim_animation = animation
    plt.show()


def latest_checkpoint() -> Path:
    checkpoints = list((ROOT / "runs").glob("*/checkpoint.pt"))
    if not checkpoints:
        raise FileNotFoundError("no checkpoint.pt was found under runs/")
    return max(checkpoints, key=lambda path: path.stat().st_mtime)


def load_policy(
    checkpoint_path: Path, seed: int | None, steps: int | None
) -> tuple[NanoPinchLiftEnv, Agent, np.ndarray, int]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    environment_config = checkpoint["environment_config"].copy()
    if steps is not None:
        environment_config["episode_length_steps"] = steps
    environment = NanoPinchLiftEnv(environment_config, terminate_on_success=False)
    agent = Agent(environment.observation_space.shape[0], environment.action_space.shape[0])
    agent.load_state_dict(checkpoint["agent"])
    agent.eval()

    reset_seed = checkpoint["seed"] if seed is None else seed
    observation, _ = environment.reset(seed=reset_seed)
    return environment, agent, observation, reset_seed


def frame(time: float, state: dict[str, Any], info: dict | None = None) -> dict[str, Any]:
    info = info or {}
    return {
        "time": time,
        "state": state,
        "reward": float(info.get("reward", 0.0)),
        "episode_return": float(info.get("episode_return", 0.0)),
        "is_success": bool(info.get("is_success", False)),
        "failure_reason": info.get("failure_reason", "none"),
    }


def capture_state(environment: NanoPinchLiftEnv) -> dict[str, np.ndarray]:
    link_poses = [environment.hand.link_pose(link_id) for link_id in HAND_PHYSICAL_LINK_IDS]
    return {
        "joint_positions": environment.hand.joint_positions,
        "link_positions": np.asarray([pose[0] for pose in link_poses], dtype=np.float32),
        "link_orientations": np.asarray([pose[1] for pose in link_poses], dtype=np.float32),
        "cube_position": environment.cube.position,
        "cube_orientation": environment.cube.orientation,
    }


def record_episode(
    checkpoint_path: Path, seed: int | None, steps: int | None
) -> tuple[list[dict[str, Any]], dict[str, float | int | bool | str]]:
    environment, agent, observation, reset_seed = load_policy(checkpoint_path, seed, steps)
    frames = [frame(0.0, capture_state(environment))]
    episode_return = 0.0
    maximum_lift = 0.0
    is_success = False

    while True:
        with torch.no_grad():
            command = agent.deterministic_action(torch.from_numpy(observation)).numpy()
        observation, reward, terminated, truncated, info = environment.step(command)
        episode_return += reward
        maximum_lift = max(maximum_lift, info["lift_height"])
        is_success = is_success or info["is_success"]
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
        "is_success": is_success,
        "failure_reason": info["failure_reason"],
    }
    return frames, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize a trained pinch-and-lift policy.")
    parser.add_argument("--checkpoint", type=Path, help="Defaults to the newest checkpoint.")
    parser.add_argument("--seed", type=int, help="Defaults to the training seed.")
    parser.add_argument(
        "--steps", type=int, help="Total visualization steps; defaults to the checkpoint value."
    )
    parser.add_argument("--speed", type=float, default=2.0, help="Playback multiplier.")
    args = parser.parse_args()
    if args.speed <= 0.0:
        parser.error("--speed must be greater than zero")
    if args.steps is not None and args.steps <= 0:
        parser.error("--steps must be greater than zero")

    checkpoint_path = (args.checkpoint or latest_checkpoint()).resolve()
    frames, summary = record_episode(checkpoint_path, args.seed, args.steps)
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
