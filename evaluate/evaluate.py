"""Evaluate the released FastWhirl policy on 15 objects in Newton MJWarp."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "source" / "fastwhirl"))


def summarize(names, counts, per_object_envs):
    """Count targets over all steps, and SR only over episodes that ended."""
    rows = {}
    for name, (goals, drops, empty, ended, three, five) in zip(names, counts, strict=True):
        rows[name] = dict(
            num_envs=per_object_envs,
            successes=goals,
            drops=drops,
            zero_goal_timeouts=empty,
            completed_episodes=ended,
            episodes_3goal=three,
            episodes_5goal=five,
            single_target_success_rate_pct=percent(goals, goals + drops + empty),
            episode_3goal_success_rate_pct=percent(three, ended),
            episode_5goal_success_rate_pct=percent(five, ended),
            successes_per_drop_cs=round(goals / drops, 2) if drops else None,
        )
    goals, drops, empty, ended, _, _ = map(sum, zip(*counts))

    def mean(key):
        values = [row[key] for row in rows.values()]
        return None if None in values else round(sum(values) / len(values), 2)

    summary = dict(
        num_objects=len(names),
        total_successes=goals,
        total_drops=drops,
        zero_goal_timeouts=empty,
        total_completed_episodes=ended,
        pooled_P_pct=percent(goals, goals + drops + empty),
        drop_pct=percent(drops, goals + drops + empty),
        mean_single_target_sr_pct=mean("single_target_success_rate_pct"),
        mean_episode_3goal_sr_pct=mean("episode_3goal_success_rate_pct"),
        mean_episode_5goal_sr_pct=mean("episode_5goal_success_rate_pct"),
        overall_successes_per_drop_cs=round(goals / drops, 2) if drops else None,
    )
    return {"summaries": {"unseen": summary}, "per_object": rows}


def percent(n, d):
    return round(100 * n / d, 2) if d else None


def load_objects():
    data = json.loads((HERE / "manifest.json").read_text())
    names = data["object_ids"]
    objects = [data["objects"][name] for name in names]
    paths = [str((ROOT / obj["usd_rel"]).resolve(strict=True)) for obj in objects]
    if len(set(names)) != 15 or len(set(paths)) != 15 or len(names) != 15:
        raise ValueError("Expected 15 distinct test objects")
    return dict(object_ids=names, usd_paths=paths, init_pos=[obj["init_pos"] for obj in objects])


def configure(cfg, args, objects):
    import isaaclab.sim as sim_utils
    from fastwhirl.envs.adapter import TransitionRecorderCfg
    from fastwhirl.envs.binding import (
        FastWhirlEnvironmentBinding,
        configure_clean_state_observations,
        relocate_env_config,
    )
    from fastwhirl.envs.multi_mesh_solver import NewtonMultiObjectMJWarpManager, set_expected_unique_objects

    path = relocate_env_config(HERE / "config.yaml", ROOT, tag_prefix="eval")
    binding = FastWhirlEnvironmentBinding(path, ROOT / "configs/multi_object/physics_graph.yaml")
    # The training preset uses per-joint maps. This checkpoint uses scalar nominal drives.
    actuator = cfg.scene.robot.actuators["fingers"]
    drives = binding.saved["scene"]["robot"]["actuators"]["fingers"]
    for key in ("stiffness", "damping", "joint_effort_limit", "armature", "friction", "viscous_friction"):
        setattr(actuator, key, drives[key])
    binding.configure(cfg, args)
    configure_clean_state_observations(cfg)
    cfg.recorders = TransitionRecorderCfg()
    cfg.scene.clone_in_fabric = False
    cfg.scene.robot.spawn.activate_contact_sensors = False
    cfg.scene.object.spawn.activate_contact_sensors = False
    cfg.commands.object_pose.debug_vis = False
    cfg.seed = args.seed
    binding.verify(cfg)
    assets = []
    for usd in objects["usd_paths"]:
        item = copy.deepcopy(cfg.scene.object.spawn)
        item.usd_path = usd
        item.spawn_path = None
        assets.append(item)
    cfg.scene.object.spawn = sim_utils.MultiAssetSpawnerCfg(
        assets_cfg=assets,
        random_choice=False,
        activate_contact_sensors=False,
    )
    cfg.sim.physics.solver_cfg.class_type = NewtonMultiObjectMJWarpManager
    cfg.sim.physics.class_type = NewtonMultiObjectMJWarpManager
    set_expected_unique_objects(len(assets))


def evaluate(env, args, objects, payload):
    import torch
    from fastwhirl.assets.revo3_spec import REVO3_JOINT_NAMES
    from fastwhirl.config import FastWhirlConfig, PerceptionNoiseCfg
    from fastwhirl.envs.adapter import EnvAdapter, resolve_env_object_ids, tensor
    from fastwhirl.networks import Actor

    cfg = FastWhirlConfig(**payload["config"])
    noise = PerceptionNoiseCfg(**payload["noise_config"])
    if payload["metadata"]["observation_protocol"] != "revo3_student124_history10_xyzw_base_v1":
        raise ValueError("Expected the pretrained Revo3 actor with 10 frames of 124 observations")
    if tuple(payload["metadata"]["joint_names"]) != tuple(REVO3_JOINT_NAMES):
        raise ValueError("Checkpoint joint order does not match Revo3")
    names = objects["object_ids"]
    ids = resolve_env_object_ids(env, objects["usd_paths"])
    per_object = env.num_envs // len(names)
    if torch.bincount(ids, minlength=len(names)).tolist() != [per_object] * len(names):
        raise RuntimeError("Unequal object allocation")
    objects["obj_ids"] = ids
    positions = torch.tensor(objects["init_pos"], device=env.device, dtype=torch.float32)
    tensor(env.scene["object"].data.default_root_state)[:, :3] = positions[ids]
    clean, _ = env.reset()
    adapter = EnvAdapter(env, noise, cfg.history, objects, action_offset_scale=cfg.action_offset_scale)
    adapter.audit_observation(clean)
    print("Live collision audit:", adapter.convex_audit)
    actor = Actor(cfg).to(env.device).eval()
    actor.load_state_dict(payload["actor"], strict=True)
    totals = torch.zeros(env.num_envs, 6, device=env.device, dtype=torch.long)
    goals = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)
    distance = env.cfg.terminations.object_out_of_reach.params["threshold"]
    with torch.no_grad():
        for step in range(1, args.eval_steps + 1):
            record, *_ = adapter.step(actor(adapter.history))
            # Use the recorder's pre-reset flag: the command clears it on goal resampling.
            reached = adapter.captured_completion.bool()
            done = record["done"]
            dropped = record["terminated"] & (record["next_physical"][:, 42:45].norm(dim=-1) > distance)
            survived = done & ~dropped
            goals.add_(reached)
            totals.add_(
                torch.stack(
                    (
                        reached,
                        dropped,
                        survived & (goals == 0),
                        done,
                        survived & (goals >= 3),
                        survived & (goals >= 5),
                    ),
                    dim=-1,
                )
            )
            goals.masked_fill_(done, 0)
            if step % 100 == 0 or step == args.eval_steps:
                print(
                    f"Step {step}/{args.eval_steps}, {totals[:, 0].sum().item()} goals, {totals[:, 1].sum().item()} drops"
                )
    counts = totals.new_zeros((len(names), 6)).index_add_(0, ids, totals)
    report = summarize(names, counts.tolist(), per_object)
    report["collision_audit"] = adapter.convex_audit
    return report


def main():
    from fastwhirl.envs.adapter import TASK_ID
    from fastwhirl.envs.runtime import SimulationRuntime, add_runtime_args, parse_runtime_args

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num_envs", type=int, default=750)
    parser.add_argument("--eval_steps", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--output_json", type=Path, default=ROOT / "runs/evaluate/results.json")
    add_runtime_args(parser, TASK_ID)
    args = parse_runtime_args(parser)
    objects = load_objects()
    if args.num_envs <= 0 or args.num_envs % len(objects["object_ids"]) or args.eval_steps <= 0:
        parser.error("num_envs must be a positive multiple of 15 and eval_steps must be positive")
    app = SimulationRuntime(args, configure=lambda cfg: configure(cfg, args, objects))
    try:
        import gymnasium as gym
        import torch

        start = time.monotonic()
        torch.manual_seed(args.seed)
        path = HERE / "pretrained/fastwhirl.pt"
        payload = torch.load(path, map_location="cpu", weights_only=True)
        env = gym.make(args.task, cfg=app.cfg).unwrapped
        try:
            report = evaluate(env, args, objects, payload)
        finally:
            env.close()
        report.update(
            seed=args.seed,
            num_envs=args.num_envs,
            eval_steps=args.eval_steps,
            elapsed_seconds=round(time.monotonic() - start, 2),
            checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        )
    finally:
        app.close()
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["summaries"]["unseen"], indent=2))
    print(f"Saved {args.output_json}")


if __name__ == "__main__":
    main()
