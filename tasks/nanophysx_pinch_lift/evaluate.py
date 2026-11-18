"""Evaluate a deterministic checkpoint without opening a viewer."""

import argparse
import json
from pathlib import Path

from pinch_lift_env import NanoPinchLiftEnv
from policy import deterministic_steps, load_policy


def evaluate_checkpoint(
    checkpoint_path,
    *,
    maximum_fingertip_penetration=None,
    maximum_hold_fingertip_penetration=None,
):
    agent, config, seed = load_policy(checkpoint_path)
    evaluation = config["evaluation"]
    peak_limit = (
        evaluation["maximum_fingertip_penetration"]
        if maximum_fingertip_penetration is None
        else maximum_fingertip_penetration
    )
    hold_limit = (
        evaluation["maximum_hold_fingertip_penetration"]
        if maximum_hold_fingertip_penetration is None
        else maximum_hold_fingertip_penetration
    )
    environment = NanoPinchLiftEnv(config)
    observation, _ = environment.reset(seed=seed)
    max_hold_penetration = 0.0
    current_hold_penetration = 0.0
    max_hold_orientation = 0.0
    current_hold_orientation = 0.0
    for _, _, _, _, info in deterministic_steps(agent, environment, observation):
        if environment.hold_start_step is None:
            current_hold_penetration = 0.0
            current_hold_orientation = 0.0
        else:
            current_hold_penetration = max(
                current_hold_penetration, float(info["fingertip_penetration"])
            )
            max_hold_penetration = max(max_hold_penetration, current_hold_penetration)
            current_hold_orientation = max(
                current_hold_orientation, float(info["orientation_error_deg"])
            )
            max_hold_orientation = max(max_hold_orientation, current_hold_orientation)

    metrics = {
        name: float(info[name])
        for name in (
            "lift_height",
            "max_lift_height",
            "max_grasped_lift_height",
            "height_loss",
            "cube_xy_displacement",
            "max_cube_xy_displacement",
            "orientation_error_deg",
            "max_orientation_error_deg",
            "hold_duration",
            "max_hold_duration",
            "max_fingertip_penetration",
            "elapsed_seconds",
        )
    }
    metrics["is_success"] = bool(info["is_success"])
    metrics["bilateral_contact"] = bool(info["bilateral_contact"])
    metrics["failure_reason"] = info["failure_reason"]
    metrics["has_fallen"] = bool(info["has_fallen"])
    metrics["fall_rl_step"] = int(info["fall_rl_step"]) if info["has_fallen"] else None
    for name in (
        "fall_elapsed_seconds",
        "fall_orientation_error_deg",
        "fall_distance_from_initial_position",
        "fall_height_from_initial_position",
        "fall_xy_displacement",
    ):
        metrics[name] = float(info[name]) if info["has_fallen"] else None
    metrics["max_hold_fingertip_penetration"] = max_hold_penetration
    metrics["final_hold_fingertip_penetration"] = current_hold_penetration
    metrics["max_hold_orientation_error_deg"] = max_hold_orientation
    metrics["final_hold_orientation_error_deg"] = current_hold_orientation
    metrics["orientation_failure_degrees_limit"] = environment.orientation_failure_degrees
    metrics["maximum_horizontal_displacement_limit"] = float(
        config["termination"]["maximum_horizontal_displacement"]
    )
    metrics["maximum_fingertip_penetration_limit"] = float(peak_limit)
    metrics["maximum_hold_fingertip_penetration_limit"] = float(hold_limit)
    metrics["penetration_valid"] = bool(
        info["max_fingertip_penetration"] <= peak_limit and current_hold_penetration <= hold_limit
    )
    metrics["qualifies"] = metrics["is_success"] and metrics["penetration_valid"]
    metrics["contact_force_magnitudes"] = info["contact_force_magnitudes"].tolist()
    metrics["joint_wrenches_w"] = info["joint_wrenches_w"].tolist()
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument(
        "--peak-penetration-um", type=float, help="Override the episode peak limit."
    )
    parser.add_argument(
        "--hold-penetration-um", type=float, help="Override the final hold peak limit."
    )
    args = parser.parse_args()
    for limit in (args.peak_penetration_um, args.hold_penetration_um):
        if limit is not None and not 0 <= limit < float("inf"):
            parser.error("Penetration limits must be finite and nonnegative.")
    metrics = evaluate_checkpoint(
        args.checkpoint.resolve(),
        maximum_fingertip_penetration=(
            None if args.peak_penetration_um is None else args.peak_penetration_um * 1e-6
        ),
        maximum_hold_fingertip_penetration=(
            None if args.hold_penetration_um is None else args.hold_penetration_um * 1e-6
        ),
    )
    print(json.dumps(metrics, indent=2))
