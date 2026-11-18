"""Train and evaluate PGS and TGS with both contact response modes by default."""

import argparse
import copy
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml
from evaluate import evaluate_checkpoint
from parallel_env import ParallelEnv
from policy import PPO
from torch.utils.tensorboard import SummaryWriter
from tqdm import trange

from sim.model import CONTACT_RESPONSE_MODES

ROOT = Path(__file__).resolve().parents[2]


def save_checkpoint(path, agent):
    checkpoint = {
        "agent": {key: value.detach().cpu() for key, value in agent.state_dict().items()},
    }
    temporary = path.with_suffix(".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def log_metrics(writer, group, metrics, step):
    for name, value in metrics.items():
        writer.add_scalar(f"{group}/{name}", value, step)


def log_finished_episodes(writer: SummaryWriter, info: dict, global_step: int) -> None:
    indices = np.flatnonzero(info["finished"])
    if indices.size == 0:
        return
    log_metrics(
        writer,
        "charts",
        {
            "episodic_return": np.mean(info["episode_return"][indices]),
            "episodic_length": np.mean(info["episode_length"][indices], dtype=np.float32),
            "is_success": np.mean(info["is_success"][indices], dtype=np.float32),
        },
        global_step,
    )


def train(config):
    args, environment = config["training"], config["environment"]
    batch_size = args["num_envs"] * args["rollout_steps"]
    if batch_size % args["minibatch_size"] != 0:
        raise ValueError("rollout batch must be divisible by minibatch_size")
    total_timesteps = args["ppo_updates"] * batch_size
    np.random.seed(args["seed"])
    torch.manual_seed(args["seed"])
    torch.set_default_dtype(torch.float32)
    torch.set_num_threads(args["torch_num_threads"])
    print(
        f"device={args['device']} ppo_updates={args['ppo_updates']} total_timesteps={total_timesteps}"
    )

    run_name = args["run_name"] or (
        f"nanophysx_pinch_lift__{environment['solver']}__"
        f"{environment['contact_response_mode']}__{args['seed']}__{int(time.time())}"
    )
    run_path = ROOT / "runs" / run_name
    run_path.mkdir(parents=True, exist_ok=False)
    args["run_name"] = run_name
    (run_path / "rl_config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )
    writer = SummaryWriter(run_path)
    environments = ParallelEnv(config, args["num_envs"], args["num_workers"])
    ppo = PPO(
        environments.single_observation_space.shape[0],
        environments.single_action_space.shape[0],
        SimpleNamespace(**args),
    )
    ppo.reset(environments.reset(args["seed"]))
    global_step = 0
    start_time = time.perf_counter()
    metrics = (
        ("contact_forces", "contact_force_magnitudes", environments.contact_force_metric_names),
        ("reward_terms", "reward_terms", environments.reward_term_names),
    )
    progress = trange(1, args["ppo_updates"] + 1, desc="Training", unit="update")
    for iteration in progress:
        update_start = time.perf_counter()
        sums = {key: np.zeros(len(names), dtype=np.float32) for _, key, names in metrics}
        for info in ppo.collect_rollout(environments, iteration):
            global_step += args["num_envs"]
            for key in sums:
                sums[key] += np.sum(info[key], axis=0, dtype=np.float32)
            log_finished_episodes(writer, info, global_step)
        rollout_seconds = time.perf_counter() - update_start
        for group, key, names in metrics:
            log_metrics(
                writer,
                group,
                {f"mean_{name}": value for name, value in zip(names, sums[key] / batch_size)},
                global_step,
            )

        losses = ppo.update()
        steps_per_second = int(global_step / (time.perf_counter() - start_time))
        update_seconds = time.perf_counter() - update_start
        log_metrics(writer, "losses", losses, global_step)
        log_metrics(
            writer,
            "charts",
            {
                "learning_rate": ppo.optimizer.param_groups[0]["lr"],
                "steps_per_second": steps_per_second,
                "update_seconds": update_seconds,
                "rollout_seconds": rollout_seconds,
                "optimization_seconds": update_seconds - rollout_seconds,
            },
            global_step,
        )
        progress.set_postfix(steps=f"{global_step}/{total_timesteps}")

    save_checkpoint(run_path / "checkpoint.pt", ppo.agent)
    environments.close()
    writer.close()
    print(f"run={run_path}")
    print(f"checkpoint={run_path / 'checkpoint.pt'}")
    return run_path


def train_sweep(config, name):
    for solver in ("pgs", "tgs"):
        for response in CONTACT_RESPONSE_MODES:
            settings = {"solver": solver, "contact_response_mode": response}
            variant = copy.deepcopy(config)
            variant["environment"].update(settings)
            variant["training"]["run_name"] = f"{name}__{solver}__{response}"
            run_path = train(variant)
            metrics = evaluate_checkpoint(run_path / "checkpoint.pt")
            (run_path / "evaluation.json").write_text(
                json.dumps(metrics, indent=2), encoding="utf-8"
            )
            print(json.dumps(settings | metrics), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("rl_config.yaml"))
    parser.add_argument("--name", help="Run name or sweep prefix.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--single", action="store_true", help="Train only the configured policy.")
    mode.add_argument(
        "--torsion-on-off",
        action="store_true",
        help="Train all four with configured torsion, then repeat with torsion disabled.",
    )
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.name:
        config["training"]["run_name"] = args.name
    if args.single:
        train(config)
        return

    name = config["training"]["run_name"] or f"reward_trial__{int(time.time())}"
    if not args.torsion_on_off:
        train_sweep(config, name)
        return

    train_sweep(config, f"{name}__torsion_on")
    model = config["environment"]["model"]
    model["ground_torsional_patch_radius"] = 0.0
    model["ground_min_torsional_patch_radius"] = 0.0
    for body in [model["body_defaults"], *model["bodies"].values()]:
        body["torsional_patch_radius"] = 0.0
        body["min_torsional_patch_radius"] = 0.0
    train_sweep(config, f"{name}__torsion_off")


if __name__ == "__main__":
    main()
