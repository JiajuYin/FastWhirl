"""Export the deployable 10x124 observation-history FastWhirl Actor to FP32 TorchScript."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source" / "fastwhirl"))

from fastwhirl.config import FastWhirlConfig
from fastwhirl.networks import Actor
from fastwhirl.trainer import CHECKPOINT_VERSION


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Path to ema_latest.pt or latest.pt")
    parser.add_argument("output", type=Path, help="Output TorchScript path (e.g. actor_deploy.pt)")
    args = parser.parse_args()

    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if payload.get("version") != CHECKPOINT_VERSION:
        raise ValueError(f"Expected FastWhirl checkpoint version {CHECKPOINT_VERSION}")
    cfg = FastWhirlConfig(**payload["config"])
    training_amp = cfg.amp
    cfg.amp = "none"

    actor = Actor(cfg).eval()
    actor_sd = payload["actor_ema"] if "actor_ema" in payload else payload["actor"]
    actor.load_state_dict(actor_sd)

    example = torch.randn(3, cfg.history, 124)
    with torch.no_grad():
        exported = torch.jit.trace(actor, example)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    exported.save(str(args.output))

    loaded = torch.jit.load(str(args.output))
    with torch.no_grad():
        for batch_size in (1, 7):
            x = torch.randn(batch_size, cfg.history, 124)
            torch.testing.assert_close(loaded(x), actor(x))

    args.output.with_suffix(".json").write_text(
        json.dumps(
            dict(
                observation_protocol=payload["metadata"]["observation_protocol"],
                input=f"[batch, {cfg.history}, 124], oldest to newest; Revo3 normalized joints + 4-action history + XYZW base-frame object/goal pose",
                output="21 bounded [-1, 1] offsets: clamp(home + offset_scale * action, joint limits), then EMA; hold home during reset warmup",
                control_hz=1.0 / cfg.control_dt,
                ema_alpha=cfg.ema_alpha,
                action_home=list(cfg.action_home),
                action_offset_scale=cfg.action_offset_scale,
                action_warmup_s=cfg.action_warmup_s,
                joint_names=payload["metadata"]["joint_names"],
                noise_config=payload["noise_config"],
                training_amp=training_amp,
                export_precision="fp32",
            ),
            indent=2,
        )
    )
    print(f"Exported and verified: {args.output}")


if __name__ == "__main__":
    main()
