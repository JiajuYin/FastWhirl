"""Train FastWhirl (Contact-Aware Differentiable Twin World Models) on BrainCo Revo3 in Newton MJWarp."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import signal
import sys
import time

JOB_START = time.monotonic()
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source" / "fastwhirl"))

from fastwhirl.assets.checkpoint import migrate_object_names
from fastwhirl.assets.objects import load_multi_object_info
from fastwhirl.budget import WallClockBudget, add_wall_budget_args, resumed_elapsed
from fastwhirl.distributed import Distributed
from fastwhirl.envs.adapter import TASK_ID, TransitionRecorderCfg
from fastwhirl.envs.binding import (
    FastWhirlEnvironmentBinding,
    configure_clean_state_observations,
    relocate_env_config,
)
from fastwhirl.envs.runtime import SimulationRuntime, add_runtime_args, parse_runtime_args

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--env_config", type=Path, required=True, help="Saved Newton MJWarp environment YAML")
parser.add_argument(
    "--physics_execution_config",
    type=Path,
    default=None,
    help="Optional execution-only YAML fragment (e.g. configs/multi_object/physics_graph.yaml)",
)
parser.add_argument(
    "--multi_object_manifest",
    type=Path,
    default=None,
    help="Train on the ordered train_ids in a JSON manifest (e.g. assets/objects/manifest.json)",
)
parser.add_argument("--output_dir", type=Path, required=True, help="Directory for checkpoints, configs, and metrics")
parser.add_argument("--num_envs", type=int, default=1500, help="Number of parallel Newton environments")
parser.add_argument("--iterations", type=int, default=16000, help="Total training iterations")
add_wall_budget_args(parser)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--resume", type=Path, default=None, help="Resume full training state from latest.pt")
parser.add_argument(
    "--init_weights",
    type=Path,
    default=None,
    help="Warm-start WM/Actor/Critic weights onto a new object manifest with fresh optimizers",
)
parser.add_argument("--learning_rate", type=float, default=None)
parser.add_argument("--wm_ensemble", type=int, default=None, help="Number of world models (default: 2)")
parser.add_argument("--wm_ming_beta", type=float, default=None, help="Twin-MinG pessimism weight beta (default: 0.50)")
parser.add_argument("--audit_interval", type=int, default=200, help="Iterations between 32-step pre-fit WM audits")
parser.add_argument("--save_interval", type=int, default=1000, help="Iterations between numbered checkpoints")
parser.add_argument("--latest_interval", type=int, default=100, help="Iterations between atomic latest.pt updates")
parser.add_argument("--microbatch", type=int, default=128)
parser.add_argument("--wm_microbatch", type=int, default=2048)
parser.add_argument("--actor_microbatch", type=int, default=2048)
parser.add_argument("--critic_microbatch", type=int, default=32768)
parser.add_argument("--amp", choices=("none", "bf16"), default="bf16")
parser.add_argument("--no_compile", action="store_true", help="Disable torch.compile for debugging")
parser.add_argument("--smoke", action="store_true", help="Small-batch smoke run (not production hyperparameters)")
add_runtime_args(parser, TASK_ID)
if "--distributed" not in parser._option_string_actions:
    parser.add_argument("--distributed", action="store_true")

args = parse_runtime_args(parser)
world_size = int(os.environ.get("WORLD_SIZE", "1"))
rank = int(os.environ.get("RANK", "0"))
if world_size > 1:
    args.distributed = True
    args.device = f"cuda:{int(os.environ['LOCAL_RANK'])}"
elif args.distributed:
    parser.error("--distributed requires torchrun with at least two processes")
if args.iterations is not None and args.iterations < 1:
    parser.error("--iterations must be positive")
if min(args.num_envs, args.microbatch, args.save_interval, args.latest_interval) < 1:
    parser.error("Environment, microbatch, and checkpoint intervals must be positive")
if args.resume and args.init_weights:
    parser.error("--resume and --init_weights are mutually exclusive")


multi_object_info = (
    load_multi_object_info(args.multi_object_manifest, ROOT)
    if args.multi_object_manifest
    else None
)
if multi_object_info is not None and args.task != TASK_ID:
    args.task = TASK_ID

effective_env_config = relocate_env_config(args.env_config, ROOT, tag_prefix="relocated_train")
binding = FastWhirlEnvironmentBinding(effective_env_config, args.physics_execution_config)
verified_binding_report = None


def configure(cfg) -> None:
    global verified_binding_report
    binding.configure(cfg, args)
    configure_clean_state_observations(cfg)
    cfg.recorders = TransitionRecorderCfg()
    cfg.scene.clone_in_fabric = False
    cfg.scene.robot.spawn.activate_contact_sensors = False
    cfg.scene.object.spawn.activate_contact_sensors = False
    cfg.commands.object_pose.debug_vis = False
    cfg.seed = args.seed + rank
    verified_binding_report = binding.verify(cfg)
    if multi_object_info is not None:
        import copy as _copy
        import isaaclab.sim as sim_utils
        from fastwhirl.envs.multi_mesh_solver import (
            NewtonMultiObjectMJWarpManager,
            set_expected_unique_objects,
        )

        base_spawn = cfg.scene.object.spawn
        assets_cfg = []
        for usd_path in multi_object_info["usd_paths"]:
            item = _copy.deepcopy(base_spawn)
            item.usd_path = str(usd_path)
            item.spawn_path = None
            item.activate_contact_sensors = False
            assets_cfg.append(item)
        cfg.scene.object.spawn = sim_utils.MultiAssetSpawnerCfg(
            assets_cfg=assets_cfg,
            random_choice=False,
            activate_contact_sensors=False,
        )
        cfg.sim.physics.solver_cfg.class_type = NewtonMultiObjectMJWarpManager
        cfg.sim.physics.class_type = NewtonMultiObjectMJWarpManager
        set_expected_unique_objects(len(assets_cfg))


app = SimulationRuntime(args, configure=configure)

import gymnasium as gym
import torch
from isaaclab.utils.io import dump_yaml

from fastwhirl.assets.revo3_spec import REVO3_JOINT_NAMES
from fastwhirl.config import FastWhirlConfig, PerceptionNoiseCfg
from fastwhirl.envs.adapter import EnvAdapter, resolve_env_object_ids, tensor as _sim_tensor
from fastwhirl.replay import Replay
from fastwhirl.stream_audit import StreamAudit
from fastwhirl.trainer import CHECKPOINT_VERSION, IMAGINATION_PROTOCOL, FastWhirlTrainer


def main() -> None:
    distributed = Distributed.initialize(app.cfg.sim.device)
    torch.manual_seed(args.seed + rank)
    torch.backends.cuda.matmul.allow_tf32 = True

    if rank == 0:
        args.output_dir.mkdir(parents=True, exist_ok=False)
    distributed.barrier()
    rank_dir = args.output_dir if rank == 0 else args.output_dir / f"rank_{rank}"
    if rank != 0:
        rank_dir.mkdir(exist_ok=False)

    cfg = FastWhirlConfig(
        microbatch=args.microbatch,
        wm_microbatch=args.wm_microbatch,
        actor_microbatch=args.actor_microbatch,
        critic_microbatch=args.critic_microbatch,
        amp=args.amp,
        compile_models=not args.no_compile,
        compile_geometry=not args.no_compile,
    )
    if args.learning_rate is not None:
        cfg.learning_rate = float(args.learning_rate)
    if args.wm_ensemble is not None:
        cfg.wm_ensemble = int(args.wm_ensemble)
    if args.wm_ming_beta is not None:
        cfg.wm_ming_beta = float(args.wm_ming_beta)
    cfg.__post_init__()

    if args.smoke:
        cfg.wm_batch = 32
        cfg.actor_batch = 32
        cfg.wm_microbatch = 32
        cfg.actor_microbatch = 32
        cfg.critic_microbatch = 64
        cfg.wm_updates = 1
        cfg.wm_only_iters = 0
        cfg.warmup_steps = 16
        cfg.buffer_steps = 64
        cfg.critic_epochs = 1
        cfg.critic_minibatches = 2

    payload = torch.load(args.resume, map_location="cpu", weights_only=False) if args.resume else None
    init_payload = torch.load(args.init_weights, map_location="cpu", weights_only=False) if args.init_weights else None

    if payload:
        if payload.get("version") != CHECKPOINT_VERSION:
            raise ValueError(f"Expected FastWhirl checkpoint version {CHECKPOINT_VERSION}")
        if payload.get("metadata", {}).get("task_id") != args.task:
            raise ValueError(f"Resume requires matching task ID {args.task}")
        cfg = FastWhirlConfig(**payload["config"])
        if args.no_compile:
            cfg.compile_models = False
            cfg.compile_geometry = False
    elif init_payload:
        if init_payload.get("version") != CHECKPOINT_VERSION:
            raise ValueError(f"Expected FastWhirl checkpoint version {CHECKPOINT_VERSION} for --init_weights")
        cfg = FastWhirlConfig(**init_payload["config"])
        if args.learning_rate is not None:
            cfg.learning_rate = float(args.learning_rate)
        if args.no_compile:
            cfg.compile_models = False
            cfg.compile_geometry = False
        cfg.__post_init__()

    budget = WallClockBudget(
        args.max_hours,
        start=JOB_START,
        prior_seconds=resumed_elapsed(payload),
        sync_max=lambda value: float(
            distributed.reduce(torch.tensor(value, device=app.cfg.sim.device, dtype=torch.float64), "max")
        ),
        sync_any=distributed.any,
    )
    src_payload = payload or init_payload
    if src_payload:
        migrate_object_names(src_payload, binding)
    noise = PerceptionNoiseCfg(**src_payload["noise_config"]) if src_payload else PerceptionNoiseCfg()
    env = gym.make(args.task, cfg=app.cfg).unwrapped
    if not src_payload:
        cmd_obj = env.command_manager.get_term("object_pose").cfg
        cfg.hold_angle_threshold = float(cmd_obj.orientation_success_threshold)
        cfg.hold_speed_threshold = float(cmd_obj.hold_speed_threshold)
        cfg.hold_duration = float(cmd_obj.hold_duration)
    if abs(env.step_dt - cfg.control_dt) > 1e-9:
        raise ValueError("Environment control period differs from FastWhirlConfig")

    stopping = [False]

    def _stop(signum, frame):
        stopping[0] = True

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)

    try:
        if multi_object_info is not None:
            env_obj_ids = resolve_env_object_ids(env, multi_object_info["usd_paths"])
            multi_object_info["obj_ids"] = env_obj_ids
            init_pos_table = torch.tensor(multi_object_info["init_pos"], device=env.device, dtype=torch.float32)
            _sim_tensor(env.scene["object"].data.default_root_state)[:, :3] = init_pos_table[env_obj_ids]

        clean, _ = env.reset()
        adapter = EnvAdapter(env, noise, cfg.history, multi_object_info=multi_object_info)
        adapter.audit_observation(clean)
        trainer = FastWhirlTrainer(
            cfg,
            noise,
            adapter.context,
            adapter.limits,
            adapter.base_inverse,
            env.device,
            env.max_episode_length,
            distributed=distributed,
            geometry_spec=adapter.geometry_spec,
            obj_ids=adapter.obj_ids,
        )

        metadata = dict(
            task_id=args.task,
            wall_budget=budget.state(),
            environment_contract=binding.contract_sha,
            environment_binding=verified_binding_report or binding.verify(app.cfg),
            multi_object_manifest=multi_object_info["manifest"] if multi_object_info is not None else None,
            multi_object_ids=list(multi_object_info["object_ids"]) if multi_object_info is not None else None,
            joint_names=list(REVO3_JOINT_NAMES),
            context_schema=adapter.context_schema,
            geometry_digest=adapter.geometry.digest,
            geometry_point_count=len(adapter.geometry.point_names),
            geometry_feature_dim=adapter.geometry.feature_dim,
            observation_protocol="revo3_124_history10_xyzw_base_v1",
            imagination_protocol=IMAGINATION_PROTOCOL,
            seed=args.seed + rank,
            num_envs=args.num_envs,
            rank=rank,
            world_size=world_size,
            total_num_envs=args.num_envs * world_size,
            smoke=args.smoke,
            parent_checkpoint=str(args.resume or args.init_weights) if (args.resume or args.init_weights) else None,
            control_hz=1.0 / cfg.control_dt,
            state_dim=173,
            hold_steps=round(cfg.hold_duration / cfg.control_dt),
            source_root=str(ROOT),
            pid=os.getpid(),
        )
        if payload:
            trainer.restore(payload, metadata, restore_rng=world_size == 1)
        elif init_payload:
            trainer.warm_start(init_payload, metadata)

        def save_checkpoint(path: Path) -> None:
            metadata["wall_budget"] = budget.state()
            trainer.save(path, metadata)

        if world_size > 1:
            torch.manual_seed(args.seed + rank)
        metadata["initial_model_digest"] = distributed.assert_models_equal(*trainer.sync_models())

        dump_yaml(str(rank_dir / "env.yaml"), app.cfg)
        (rank_dir / "geometry.json").write_text(json.dumps(adapter.geometry_spec, indent=2))
        (rank_dir / "config.json").write_text(
            json.dumps(dict(metadata=metadata, config=asdict(cfg), noise_config=asdict(noise)), indent=2)
        )

        replay = Replay(
            cfg.buffer_steps,
            env.num_envs,
            env.device,
            cfg.event_capacity,
            cfg.event_fraction,
            cfg.wm_window,
            actor_event_capacity=cfg.actor_event_capacity,
            actor_event_fraction=cfg.actor_event_fraction,
            obj_ids=adapter.obj_ids,
        )
        stream_audit = StreamAudit(
            rank_dir / "stream_audit.jsonl",
            adapter.context,
            adapter.limits,
            cfg,
            adapter.geometry_spec,
            args.audit_interval,
            obj_ids=adapter.obj_ids,
        )

        start = time.monotonic()
        step = 0

        def collect(count: int, honor_budget: bool = False) -> dict:
            nonlocal step
            result: dict = {
                "reward_sum": 0.0,
                "terminated": 0,
                "timeouts": 0,
                "drops": 0,
            }
            per_obj_drops = (
                torch.zeros(len(adapter.object_names), device=env.device, dtype=torch.long)
                if adapter.obj_ids is not None
                else None
            )
            with torch.no_grad():
                for _ in range(count):
                    if honor_budget and budget.poll(trainer.iteration, args.iterations, stopping[0]):
                        break
                    action = trainer.actor.sample(adapter.history, trainer.current_exploration())
                    record, target, observation, clean = adapter.step(action)
                    if step < 4:
                        adapter.audit_observation(clean)
                    stream_audit.observe(trainer.wm, record, trainer.iteration)
                    replay.add(record)
                    trainer.update_real_statistics(record["state"], target, record["next_physical"], observation)
                    trainer.real_steps += 1
                    result["reward_sum"] += float(record["reward"].mean())
                    terminated = record["terminated"]
                    dropped = (record["next_physical"][:, 42:45].norm(dim=-1) > 0.3) & terminated
                    result["terminated"] += int(terminated.sum())
                    result["timeouts"] += int((record["done"] & ~terminated).sum())
                    result["drops"] += int(dropped.sum())
                    if per_obj_drops is not None and dropped.any():
                        per_obj_drops.add_(torch.bincount(adapter.obj_ids[dropped], minlength=len(adapter.object_names)))
                    step += 1

            if per_obj_drops is not None:
                result["per_object_drops"] = dict(zip(adapter.object_names, per_obj_drops.tolist()))
            return result

        collect(cfg.warmup_steps, honor_budget=True)
        pure_compute_seconds = 0.0
        with (rank_dir / "metrics.jsonl").open("a", buffering=1) as log:
            while not budget.poll(trainer.iteration, args.iterations, stopping[0]):
                trainer.step_credit += 1.0 / cfg.utd
                count = int(trainer.step_credit)
                trainer.step_credit -= count
                t_c = time.monotonic()
                real = collect(count)
                collect_sec = time.monotonic() - t_c
                t_u = time.monotonic()
                phase = "wm_warmup" if trainer.iteration < cfg.wm_only_iters else "joint"
                metrics = trainer.update(replay)
                upd_sec = time.monotonic() - t_u
                pure_compute_seconds += collect_sec + upd_sec

                metrics.update(real)
                metrics.update(
                    iteration=trainer.iteration,
                    phase=phase,
                    real_steps=trainer.real_steps,
                    collect_seconds=collect_sec,
                    update_seconds=upd_sec,
                    pure_compute_seconds=pure_compute_seconds,
                    elapsed_seconds=time.monotonic() - start,
                    gpu_peak_gib=torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0,
                    replay_allocated_gib=replay.allocated_bytes / 2**30,
                    optimizer_steps=trainer.optimizer_steps,
                    parity_max_errors=adapter.max_errors,
                    resets=adapter.reset_count,
                )
                global_metrics = distributed.metrics(metrics)
                save_model = trainer.iteration % args.save_interval == 0
                save_latest = trainer.iteration % args.latest_interval == 0
                if save_model or save_latest:
                    global_metrics["model_sync_digest"] = distributed.assert_models_equal(*trainer.sync_models())
                global_metrics["wall_budget"] = budget.state()
                global_metrics["world_size"] = world_size
                global_metrics["total_num_envs"] = env.num_envs * world_size
                total_trans = step * env.num_envs * world_size
                global_metrics["real_transitions_since_restart"] = total_trans
                global_metrics["simulated_experience_hours"] = total_trans * cfg.control_dt / 3600.0
                if rank == 0:
                    metrics = global_metrics
                line = json.dumps(metrics)
                log.write(line + "\n")
                if rank == 0:
                    print(line, flush=True)
                if rank == 0 and save_model:
                    save_checkpoint(args.output_dir / f"model_{trainer.iteration}.pt")
                if rank == 0 and save_latest:
                    save_checkpoint(args.output_dir / "latest.pt")

        final_digest = distributed.assert_models_equal(*trainer.sync_models())
        if rank == 0:
            save_checkpoint(args.output_dir / "latest.pt")
        distributed.barrier()
        (rank_dir / "stop.json").write_text(
            json.dumps(
                dict(
                    **budget.state(),
                    iteration=trainer.iteration,
                    real_steps=trainer.real_steps,
                    latest_checkpoint=str(args.output_dir / "latest.pt"),
                    checkpoint_saved=True,
                ),
                indent=2,
            )
        )
        (rank_dir / "validation.json").write_text(
            json.dumps(
                dict(
                    max_errors=adapter.max_errors,
                    resets=adapter.reset_count,
                    optimizer_steps=trainer.optimizer_steps,
                    replay_size=replay.size,
                    seconds=time.monotonic() - start,
                    model_sync_digest=final_digest,
                    rank=rank,
                    world_size=world_size,
                ),
                indent=2,
            )
        )
    finally:
        env.close()
        app.close()
        distributed.close()


if __name__ == "__main__":
    main()
