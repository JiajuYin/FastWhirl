"""Evaluate a frozen twin world model on the next 32 real transitions before fitting them."""

from __future__ import annotations

import json
import torch

from .networks import TwinWorldModel
from .validation import open_loop_errors


class StreamAudit:
    def __init__(self, path, context, limits, cfg, geometry_spec, interval: int = 200, environments: int = 128, obj_ids=None):
        self.path = path
        self.cfg = cfg
        self.interval = int(interval)
        self.n = min(environments, len(context))
        if obj_ids is not None and self.n < len(context):
            self.env_indices = torch.linspace(0, len(context) - 1, self.n, device=context.device).round().long()
        else:
            self.env_indices = None
        if self.env_indices is not None:
            self.context = context[self.env_indices]
            self.limits = limits[self.env_indices]
            self.obj_ids = obj_ids[self.env_indices] if obj_ids is not None else None
        else:
            self.context = context[: self.n]
            self.limits = limits[: self.n]
            self.obj_ids = obj_ids[: self.n] if obj_ids is not None else None
        self.rows: list[dict] = []
        self.last = -1
        if self.interval <= 0:
            return
        device = context.device
        devices = [device.index] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            self.model = TwinWorldModel(context.shape[-1], cfg, geometry_spec).to(device).eval().requires_grad_(False)

    @torch.no_grad()
    def observe(self, model: TwinWorldModel, row: dict, iteration: int) -> None:
        if self.interval <= 0:
            return
        if not self.rows:
            if iteration == self.last or iteration % self.interval:
                return
            self.last = iteration
            self.model.load_state_dict(model.state_dict())
        if self.env_indices is not None:
            self.rows.append(
                {k: row[k][self.env_indices].detach().clone() for k in ("state", "action", "next_physical", "done", "reward")}
            )
        else:
            self.rows.append(
                {k: row[k][: self.n].detach().clone() for k in ("state", "action", "next_physical", "done", "reward")}
            )
        if len(self.rows) == 32:
            errors = open_loop_errors(self.model, self.rows, self.context, self.limits, self.cfg, obj_ids=self.obj_ids)
            actions = torch.stack([r["action"] for r in self.rows])
            result = dict(
                iteration=self.last,
                control_dt=self.cfg.control_dt,
                metrics={k: errors[k] for k in ("1", "8", "16", "32")},
                action_saturated_fraction=float((actions.abs() > 1.0).float().mean()),
                action_near_bound_fraction=float((actions.abs() > 0.98).float().mean()),
                action_tanh_slope_mean=float((1.0 - actions.square()).mean()),
            )
            with self.path.open("a") as f:
                f.write(json.dumps(result) + "\n")
            self.rows.clear()
