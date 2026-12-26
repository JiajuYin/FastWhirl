"""Synchronous distributed FastWhirl updates with one simulation per torchrun rank.

Gradients are reduced once after each accumulated logical batch and before
clipping/Adam, covering both world-model updates and frozen-WM actor rollouts.
"""

from __future__ import annotations

from datetime import timedelta
import hashlib
import os

import torch
import torch.distributed as dist


class Distributed:
    def __init__(self, device="cpu", enabled: bool = False):
        self.device = torch.device(device)
        self.enabled = enabled
        self.rank = dist.get_rank() if enabled else 0
        self.world_size = dist.get_world_size() if enabled else 1

    @classmethod
    def initialize(cls, device) -> "Distributed":
        enabled = int(os.environ.get("WORLD_SIZE", "1")) > 1
        if enabled:
            torch.cuda.set_device(device)
            dist.init_process_group("nccl", timeout=timedelta(seconds=300), device_id=torch.device(device))
        return cls(device, enabled)

    def barrier(self) -> None:
        if self.enabled:
            dist.barrier()

    def reduce(self, tensor: torch.Tensor, operation: str = "mean") -> torch.Tensor:
        result = tensor.clone()
        if self.enabled:
            dist.all_reduce(result, op=dist.ReduceOp.MAX if operation == "max" else dist.ReduceOp.SUM)
            if operation == "mean":
                result.div_(self.world_size)
        return result

    def any(self, value) -> bool:
        return bool(self.reduce(torch.tensor(int(value), device=self.device), "max").item())

    @torch.no_grad()
    def moments(self, n, mean: torch.Tensor, variance: torch.Tensor):
        if not self.enabled:
            return n, mean, variance
        first = mean.double()
        packed = torch.cat((first.new_tensor([n]), first * n, (variance.double() + first.square()) * n))
        packed = self.reduce(packed, "sum")
        count = packed[0]
        width = mean.numel()
        average = packed[1 : 1 + width] / count
        var = (packed[1 + width :] / count - average.square()).clamp_min(0)
        return count, average.to(mean.dtype), var.to(variance.dtype)

    @torch.no_grad()
    def broadcast_models(self, *models) -> None:
        if self.enabled:
            for model in models:
                for value in model.state_dict().values():
                    dist.broadcast(value, src=0)

    @torch.no_grad()
    def gradients(self, model) -> None:
        if not self.enabled:
            return
        parameters = [p for p in model.parameters() if p.requires_grad]
        if any(p.grad is None for p in parameters):
            raise RuntimeError("Missing gradient in a synchronized optimizer update")
        flat = torch.cat([p.grad.reshape(-1) for p in parameters])
        dist.all_reduce(flat, op=dist.ReduceOp.SUM)
        flat.div_(self.world_size)
        offset = 0
        for p in parameters:
            p.grad.copy_(flat[offset : offset + p.numel()].view_as(p))
            offset += p.numel()

    def batch_denominator(self, local_count: int):
        total = self.reduce(torch.tensor(float(local_count), device=self.device), "sum")
        if total <= 0:
            raise ValueError("Empty global training batch")
        return total / self.world_size

    @torch.no_grad()
    def assert_models_equal(self, *models) -> str:
        digest = hashlib.sha256()
        for model in models:
            for name, value in model.state_dict().items():
                digest.update(name.encode())
                digest.update(value.detach().cpu().contiguous().numpy().tobytes())
        value = digest.hexdigest()
        if self.enabled:
            values = [None] * self.world_size
            dist.all_gather_object(values, value)
            if len(set(values)) != 1:
                raise AssertionError(f"Model parameters or normalization buffers diverged: {values}")
        return value

    def metrics(self, local: dict) -> dict:
        if not self.enabled:
            return dict(local)
        sums = {"terminated", "timeouts", "drops", "resets"}
        maxima = {
            "collect_seconds",
            "update_seconds",
            "pure_compute_seconds",
            "elapsed_seconds",
            "gpu_peak_gib",
        }
        invariant = {"iteration", "real_steps", "replay_allocated_gib", "learning_rate"}
        result = dict(local)
        for key, value in local.items():
            if key == "parity_max_errors":
                names = (
                    "reward",
                    "ema",
                    "action_second_diff",
                    "hand_pose",
                    "clean_observation",
                    "state_reconstruction",
                    "orientation_frame",
                    "terminal_reset_state_separation",
                    "fk_position_m",
                    "fk_linear_velocity_m_s",
                    "fk_angular_velocity_rad_s",
                    "fk_quaternion",
                    "object_collision_scale_m",
                    "sphere_inertia_kg_m2",
                    "convex_vertices_m",
                    "convex_inertia_kg_m2",
                    "hold_counter",
                )
                result[key] = {
                    name: float(
                        self.reduce(
                            torch.tensor(value.get(name, 0), device=self.device, dtype=torch.float64),
                            "max",
                        )
                    )
                    for name in names
                }
            elif key == "per_object_drops" and isinstance(value, dict):
                result[key] = {
                    name: int(
                        self.reduce(
                            torch.tensor(float(count), device=self.device, dtype=torch.float64), "sum"
                        ).item()
                    )
                    for name, count in value.items()
                }
            elif isinstance(value, (float, int)) and key not in invariant:
                op = "sum" if key in sums else ("max" if key in maxima else "mean")
                number = self.reduce(torch.tensor(value, device=self.device, dtype=torch.float64), op).item()
                result[key] = int(number) if isinstance(value, int) else number
        return result

    def close(self) -> None:
        if self.enabled:
            dist.destroy_process_group()
