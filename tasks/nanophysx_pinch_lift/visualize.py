"""Replay a deterministic policy and print its final metrics."""

import argparse
import time
from itertools import chain
from pathlib import Path

import numpy as np
import pyvista as pv
import torch
import yaml
from pinch_lift_env import NanoPinchLiftEnv
from policy import Agent
from vtkmodules.vtkCommonMath import vtkQuaternionf

import nanosim as ns


def load_policy(checkpoint_path):
    config = yaml.safe_load(checkpoint_path.with_name("rl_config.yaml").read_text(encoding="utf-8"))
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    weights = checkpoint["agent"]
    torch.set_default_dtype(torch.float32)
    agent = Agent(weights["actor_mean.0.weight"].shape[1], weights["actor_mean.4.weight"].shape[0])
    agent.load_state_dict(weights)
    agent.eval()
    torch.set_num_threads(config["training"]["torch_num_threads"])
    return agent, config, config["training"]["seed"]


def deterministic_steps(agent, env, observation):
    """Yield deterministic transitions from an already reset env."""
    device = next(agent.parameters()).device
    for _ in range(env.config["termination"]["episode_length_steps"]):
        with torch.inference_mode():
            action = (
                agent.deterministic_action(torch.from_numpy(observation).unsqueeze(0).to(device))[0]
                .cpu()
                .numpy()
            )
        transition = env.step(action)
        observation, _, terminated, truncated, _ = transition
        yield transition
        if terminated or truncated:
            break


def record_checkpoint(checkpoint_path):
    """Capture the reset pose and deterministic policy rollout for a checkpoint."""
    agent, config, seed = load_policy(checkpoint_path)
    env = NanoPinchLiftEnv(config)
    observation, _ = env.reset(seed=seed)
    steps = deterministic_steps(agent, env, observation)
    model = env.sim.model
    bodies = model.bodies
    shapes, half_extents = zip(
        *(
            ("box", body.half_extents)
            if body.core_type == ns.CollisionShapeType.BOX
            else ("capsule", (body.radius, body.radius, body.half_length + body.radius))
            for body in [bodies[i] for i in env.hand_physical_link_ids] + [bodies[-1]]
        )
    )
    geometry = {
        "shapes": shapes,
        "half_extents": np.asarray(half_extents, dtype=np.float32),
        "ground_normal": model.ground_normal,
        "ground_offset": np.float32(model.ground_offset),
    }
    frames = []
    for elapsed in chain(
        (np.float32(0.0),), (transition[-1]["elapsed_seconds"] for transition in steps)
    ):
        poses = [env.sim.link_pose(link) for link in env.hand_physical_link_ids]
        poses.append((env.sim.rigid_body_position, env.sim.rigid_body_orientation))
        frames.append((elapsed, poses))
    info = env.info()
    latest = env.normal_force_sample_index - 1
    info["contacts"] = np.linalg.norm(env.normal_force_samples_w[latest], axis=1) > 0
    return geometry, frames, info


def print_metrics(info, elapsed, title):
    if info["is_success"]:
        outcome = "SUCCESS"
    else:
        reason = info["failure_reason"]
        outcome = f"FAILED: {reason if reason != 'none' else 'time limit'}"
    print(f"{title}: {outcome} | {elapsed:.3f} s")
    print(
        f"  Final: lift={1000 * info['lift_height']:.3f} mm, "
        f"XY={1000 * info['cube_xy_displacement']:.3f} mm, "
        f"orientation={info['orientation_error_deg']:.3f} deg"
    )
    index, thumb = ("yes" if contact else "no" for contact in info["contacts"])
    print(f"  Contact: index={index}, thumb={thumb}")
    print(
        f"  Peaks: lift={1000 * info['max_lift_height']:.3f} mm, "
        f"XY={1000 * info['max_cube_xy_displacement']:.3f} mm, "
        f"orientation={info['max_orientation_error_deg']:.3f} deg"
    )
    print(
        f"  Continuous hold: final={info['hold_duration']:.3f} s, "
        f"best={info['max_hold_duration']:.3f} s | "
        f"XY penalty={'active' if info['horizontal_penalty_active'] else 'inactive'}"
    )


def create_viewer(geometry, frames, settings):
    scale = settings["meters_to_scene_units"]
    plotter = pv.Plotter(window_size=settings["window_size"], lighting="none")
    plotter.set_background(settings["background"])
    plotter.enable_anti_aliasing("ssaa")
    actors = []
    for shape, half, color in zip(
        geometry["shapes"], geometry["half_extents"] * scale, settings["colors"]
    ):
        if shape == "capsule":
            mesh = pv.Capsule(
                direction=(0, 0, 1),
                radius=half[0],
                cylinder_length=2 * (half[2] - half[0]),
                resolution=settings["resolution"],
            )
        else:
            mesh = pv.Cube(
                x_length=2 * half[0], y_length=2 * half[1], z_length=2 * half[2], clean=False
            )
        actors.append(
            plotter.add_mesh(
                mesh,
                color=color,
                pbr=True,
                metallic=settings["metallic"],
                roughness=settings["roughness"],
                smooth_shading=shape == "capsule",
            )
        )

    centers = scale * np.array([position for _, poses in frames for position, _ in poses])
    focus = (centers.min(axis=0) + centers.max(axis=0)) / 2
    span = np.ptp(centers, axis=0).max() + 2 * scale * geometry["half_extents"].max()
    normal = geometry["ground_normal"] / np.linalg.norm(geometry["ground_normal"])
    offset = scale * geometry["ground_offset"] / np.linalg.norm(geometry["ground_normal"])
    ground_center = focus - normal * (np.dot(focus, normal) - offset)
    floor = pv.Plane(
        center=ground_center,
        direction=normal,
        i_size=span * settings["floor_size"],
        j_size=span * settings["floor_size"],
    )
    plotter.add_mesh(
        floor, color=settings["floor_color"], pbr=True, roughness=settings["floor_roughness"]
    )
    for light in settings["lights"]:
        plotter.add_light(
            pv.Light(
                position=focus + span * np.array(light["position"], dtype=np.float32),
                focal_point=focus,
                color=light["color"],
                intensity=light["intensity"],
                light_type="scene light",
            )
        )
    plotter.enable_shadows()
    plotter.camera_position = (
        focus + span * np.array(settings["camera_offset"], dtype=np.float32),
        focus,
        normal,
    )
    plotter.camera.view_angle = settings["view_angle"]

    def show_frame(index):
        for actor, (position, quaternion) in zip(actors, frames[index][1]):
            transform = np.eye(4, dtype=np.float32)
            vtkQuaternionf(quaternion).ToMatrix3x3(transform[:3, :3])
            transform[:3, 3] = scale * position
            actor.user_matrix = transform

    show_frame(0)
    plotter.reset_camera_clipping_range()
    return plotter, show_frame


def show_replay(geometry, frames, info, speed, settings, title):
    print_metrics(info, frames[-1][0], title)
    window, show_frame = create_viewer(geometry, frames, settings)
    times = np.array([elapsed for elapsed, _ in frames], dtype=np.float32)
    try:
        window.show(title=title, interactive_update=True, auto_close=False)
        start = time.perf_counter()
        while True:
            if window.iren is not None:
                window.iren.process_events()
            if window.iren is None or window.iren.interactor.GetDone():
                break
            elapsed = (time.perf_counter() - start) * speed
            elapsed %= times[-1] + settings["repeat_pause_seconds"]
            index = np.searchsorted(times, min(elapsed, times[-1]), side="right") - 1
            show_frame(index)
            window.render()
            time.sleep(settings["frame_interval_ms"] / 1000)
    finally:
        window.close()


def main():
    config = yaml.safe_load(Path(__file__).with_name("rl_config.yaml").read_text(encoding="utf-8"))
    settings = config["visualization"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="Defaults to the newest checkpoint.")
    parser.add_argument(
        "--speed", type=float, default=settings["playback_speed"], help="Playback multiplier."
    )
    args = parser.parse_args()
    checkpoint = args.checkpoint
    if checkpoint is None:
        checkpoints = (Path(__file__).resolve().parents[2] / "runs").glob("*/checkpoint.pt")
        checkpoint = max(checkpoints, key=lambda path: path.stat().st_mtime)
    checkpoint = checkpoint.resolve()
    print(f"checkpoint={checkpoint}")
    show_replay(*record_checkpoint(checkpoint), args.speed, settings, "Pinch, lift, and hold")


if __name__ == "__main__":
    main()
