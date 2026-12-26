"""CPU ring buffer replay with object-balanced event and policy-start archives."""

from __future__ import annotations

import torch

from .dynamics_math import GOAL_ROT, ROT, quat_conjugate, quat_mul, rotation_log


class Replay:
    def __init__(
        self,
        capacity: int,
        num_envs: int,
        device,
        event_capacity: int = 4096,
        event_fraction: float = 0.25,
        event_window: int = 8,
        actor_event_capacity: int = 8192,
        actor_event_fraction: float = 0.15,
        obj_ids: torch.Tensor | None = None,
        env_id_map: torch.Tensor | None = None,
    ):
        self.capacity, self.num_envs, self.device = capacity, num_envs, device
        self.event_capacity = event_capacity
        self.event_fraction = event_fraction
        self.event_window = event_window
        self.actor_event_capacity = actor_event_capacity
        self.actor_event_fraction = actor_event_fraction
        self.obj_ids_cpu = obj_ids.detach().to("cpu") if obj_ids is not None else None
        self.env_id_map = env_id_map.detach().to("cpu") if env_id_map is not None else None
        self.num_objects = int(self.obj_ids_cpu.max().item()) + 1 if self.obj_ids_cpu is not None else 1
        self.archive: dict[str, torch.Tensor] = {}
        self.archive_size = self.archive_cursor = 0
        self.actor_archive: dict[str, torch.Tensor] = {}
        self.actor_archive_size = self.actor_archive_cursor = 0
        self.data: dict[str, torch.Tensor] = {}
        self.cursor = 0
        self.size = 0

    def _select_balanced(self, ids: torch.Tensor, max_total: int = 16) -> torch.Tensor:
        if self.obj_ids_cpu is None or self.num_objects <= 1:
            return ids[torch.randperm(len(ids))[:max_total]]
        per_obj = max(1, max_total // self.num_objects)
        chosen = []
        o_ids = self.obj_ids_cpu[ids]
        for k in range(self.num_objects):
            k_ids = ids[o_ids == k]
            if len(k_ids):
                chosen.append(k_ids[torch.randperm(len(k_ids))[:per_obj]])
        if not chosen:
            return ids[:0]
        out = torch.cat(chosen)
        return out[torch.randperm(len(out))[:max_total]]

    def add(self, transition: dict[str, torch.Tensor]) -> None:
        if not self.data:
            self.data = {
                k: torch.empty((self.capacity, *v.shape), dtype=v.dtype, device="cpu") for k, v in transition.items()
            }
        if set(transition) != set(self.data):
            raise ValueError("Replay schema changed")
        for k, v in transition.items():
            if v.shape != self.data[k].shape[1:]:
                raise ValueError(f"Replay shape changed: {k}")
            self.data[k][self.cursor].copy_(v.detach().to("cpu"))
        written = self.cursor
        self.cursor = (self.cursor + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
        self._archive_events()
        self._archive_actor_starts(written)

    def sample(self, batch: int, window: int = 1) -> dict[str, torch.Tensor]:
        if self.size < window:
            raise ValueError("Insufficient replay")
        logical = torch.randint(self.size - window + 1, (batch,))
        oldest = self.cursor if self.size == self.capacity else 0
        time_idx = (logical[:, None] + oldest + torch.arange(window)[None]) % self.capacity
        env = torch.randint(self.num_envs, (batch,))
        nb = str(self.device).startswith("cuda")
        if window == 1:
            out = {k: v[time_idx[:, 0], env].to(self.device, non_blocking=nb) for k, v in self.data.items()}
            mapped_env = self.env_id_map[env] if self.env_id_map is not None else env
            out["env_id"] = mapped_env.to(self.device, non_blocking=nb)
            if self.actor_archive_size and self.actor_event_fraction > 0:
                n = min(batch, int(batch * self.actor_event_fraction))
                if n > 0:
                    indices = torch.randint(self.actor_archive_size, (n,))
                    for key, values in self.actor_archive.items():
                        out[key][:n] = values[indices].to(self.device, non_blocking=nb)
            return out
        wm_keys = ["state", "next_physical", "action", "done"]
        if "terminated" in self.data:
            wm_keys.append("terminated")
        out = {k: self.data[k][time_idx, env[:, None]].to(self.device, non_blocking=nb) for k in wm_keys}
        done = out["done"]
        out["mask"] = torch.cat((torch.ones(batch, 1, device=self.device), (~done[:, :-1]).float().cumprod(1)), 1)
        mapped_env = self.env_id_map[env] if self.env_id_map is not None else env
        out["env_id"] = mapped_env.to(self.device, non_blocking=nb)
        if window == self.event_window and self.archive_size:
            n = min(batch, int(batch * self.event_fraction))
            if n > 0:
                indices = torch.randint(self.archive_size, (n,))
                for key, values in self.archive.items():
                    if key in out:
                        out[key][:n] = values[indices].to(self.device, non_blocking=nb)
                out["mask"][:n] = 1.0
        return out

    def _archive_events(self) -> None:
        w = self.event_window
        if not self.event_capacity or self.size < w:
            return
        times = (torch.arange(w) + self.cursor - w) % self.capacity
        state = self.data["state"][times]
        nxt = self.data["next_physical"][times]
        done = self.data["done"][times]
        distance = nxt[-1, :, 42:45].norm(dim=-1)
        speed = nxt[-1, :, 49:52].norm(dim=-1)
        angle = rotation_log(quat_mul(nxt[-1, :, ROT], quat_conjugate(state[-1, :, GOAL_ROT]))).norm(dim=-1)
        previous = state[-1, :, 42:45].norm(dim=-1)
        event = done[-1] | (distance > 0.20) | (speed > 1.0) | (angle < 0.1)
        event |= (previous > 0.15) & (distance < previous - 0.02)
        valid = event & ~done[:-1].any(0)
        ids = valid.nonzero().flatten()
        if not len(ids):
            return
        ids = self._select_balanced(ids, 16)
        arch_keys = ["state", "next_physical", "action", "done"]
        if "terminated" in self.data:
            arch_keys.append("terminated")
        windows = {k: self.data[k][times[:, None], ids[None]].transpose(0, 1).clone() for k in arch_keys}
        windows["env_id"] = self.env_id_map[ids] if self.env_id_map is not None else ids
        if not self.archive:
            self.archive = {k: torch.empty((self.event_capacity, *v.shape[1:]), dtype=v.dtype) for k, v in windows.items()}
        for j in range(len(ids)):
            for k, v in windows.items():
                self.archive[k][self.archive_cursor].copy_(v[j])
            self.archive_cursor = (self.archive_cursor + 1) % self.event_capacity
            self.archive_size = min(self.archive_size + 1, self.event_capacity)

    def _archive_actor_starts(self, step_idx: int) -> None:
        if not self.actor_event_capacity or "history" not in self.data:
            return
        state = self.data["state"][step_idx]
        done = self.data["done"][step_idx]
        distance = state[:, 42:45].norm(dim=-1)
        speed = state[:, 49:52].norm(dim=-1)
        time_rem = state[:, 167]
        risky = (~done) & ((time_rem >= 0.90) | (distance > 0.14) | (speed > 0.60))
        ids = risky.nonzero().flatten()
        if not len(ids):
            return
        ids = self._select_balanced(ids, 16)
        rows = {k: v[step_idx, ids].clone() for k, v in self.data.items()}
        rows["env_id"] = self.env_id_map[ids] if self.env_id_map is not None else ids
        if not self.actor_archive:
            self.actor_archive = {
                k: torch.empty((self.actor_event_capacity, *v.shape[1:]), dtype=v.dtype) for k, v in rows.items()
            }
        for j in range(len(ids)):
            for k, v in rows.items():
                self.actor_archive[k][self.actor_archive_cursor].copy_(v[j])
            self.actor_archive_cursor = (self.actor_archive_cursor + 1) % self.actor_event_capacity
            self.actor_archive_size = min(self.actor_archive_size + 1, self.actor_event_capacity)

    @property
    def allocated_bytes(self) -> int:
        return sum(
            t.numel() * t.element_size()
            for t in (*self.data.values(), *self.archive.values(), *self.actor_archive.values())
        )
