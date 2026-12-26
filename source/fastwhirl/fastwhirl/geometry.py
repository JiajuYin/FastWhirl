"""Differentiable local contact geometry of the Revo3 hand and object in SI units.

Recomputed deterministically from predicted states at every imagined rollout step
(30 hand landmarks -> 300-D relative positions, velocities, signed surface margins,
and outward surface normals).
"""

from __future__ import annotations

import hashlib
import json
import torch
from torch import nn

from .dynamics_math import OMEGA, POS, Q, QD, ROT, VEL, quat_apply, quat_conjugate, quat_mul


def geometry_digest(spec: dict) -> str:
    return hashlib.sha256(json.dumps(spec, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class HandObjectGeometry(nn.Module):
    def __init__(self, spec: dict):
        super().__init__()
        self.spec = spec
        self.digest = geometry_digest(spec)
        self.body_names = spec["body_names"]
        self.point_names = spec["point_names"]
        self.groups = []
        for i, group in enumerate(spec["levels"]):
            self.groups.append(i)
            for key in ("parent", "joint", "p0", "r0", "p1", "r1", "axis"):
                self.register_buffer(
                    f"{key}_{i}",
                    torch.tensor(group[key], dtype=torch.long if key in ("parent", "joint") else torch.float32),
                )
        self.register_buffer("point_body", torch.tensor(spec["point_body"], dtype=torch.long))
        self.register_buffer("point_local", torch.tensor(spec["point_local"], dtype=torch.float32))
        self.object_shape = spec.get("object_shape", "convex_mesh")
        if self.object_shape == "sphere":
            self.register_buffer("sphere_center", torch.tensor(spec["sphere_center"], dtype=torch.float32))
            self.register_buffer("sphere_radius", torch.tensor(spec["sphere_radius"], dtype=torch.float32))
        elif self.object_shape == "convex_mesh":
            planes = torch.tensor(spec["convex_planes"], dtype=torch.float32)
            self.register_buffer("convex_planes", planes)
            self.register_buffer("_plane_normals_t", planes[:, :3].T.contiguous(), persistent=False)
            self.register_buffer("_plane_offsets", planes[:, 3].contiguous(), persistent=False)
        elif self.object_shape == "multi_convex_mesh":
            planes = torch.tensor(spec["multi_convex_planes"], dtype=torch.float32)
            self.register_buffer("multi_convex_planes", planes)
            self.register_buffer("_multi_plane_normals", planes[:, :, :3].contiguous(), persistent=False)
            self.register_buffer("_multi_plane_normals_t", planes[:, :, :3].transpose(1, 2).contiguous(), persistent=False)
            self.register_buffer("_multi_plane_offsets", planes[:, :, 3].unsqueeze(1).contiguous(), persistent=False)
        else:
            raise ValueError(f"Unsupported object_shape: {self.object_shape!r}")
        self.feature_dim = len(self.point_names) * 10
        object.__setattr__(self, "_compiled_features", None)
        object.__setattr__(self, "_compiled_readout", None)
        object.__setattr__(self, "_compiled_readout_and_features", None)

    def enable_compilation(self) -> None:
        if self.object_shape == "multi_convex_mesh":
            def _f_m(state, obj_ids):
                return self.features(state, obj_ids)

            def _r_m(state, obj_ids):
                return self.readout(state, obj_ids)

            def _rf_m(state, obj_ids):
                return self._readout_and_features(state, obj_ids)

            object.__setattr__(self, "_compiled_features", torch.compile(_f_m, fullgraph=True))
            object.__setattr__(self, "_compiled_readout", torch.compile(_r_m, fullgraph=True))
            object.__setattr__(self, "_compiled_readout_and_features", torch.compile(_rf_m, fullgraph=True))
            return
        object.__setattr__(self, "_compiled_features", torch.compile(self.features, fullgraph=True))
        object.__setattr__(self, "_compiled_readout", torch.compile(self.readout, fullgraph=True))
        object.__setattr__(
            self, "_compiled_readout_and_features", torch.compile(self._readout_and_features, fullgraph=True)
        )

    def body_kinematics(self, state: torch.Tensor):
        n = len(state)
        p = state.new_zeros((n, 1, 3))
        v, w = torch.zeros_like(p), torch.zeros_like(p)
        r = torch.cat((p, state.new_ones((n, 1, 1))), -1)
        for i in self.groups:
            parent, joint = getattr(self, f"parent_{i}"), getattr(self, f"joint_{i}")
            pp, rp, vp, wp = p[:, parent], r[:, parent], v[:, parent], w[:, parent]
            p0, r0, p1, r1, axis = (getattr(self, f"{key}_{i}") for key in ("p0", "r0", "p1", "r1", "axis"))
            rj = quat_mul(rp, r0.expand(n, -1, -1))
            off0 = quat_apply(rp, p0.expand(n, -1, -1))
            pj = pp + off0
            a = state[:, Q][:, joint, None] * 0.5
            rq = torch.cat((axis[None] * torch.sin(a), torch.cos(a)), -1)
            rc = quat_mul(quat_mul(rj, rq), quat_conjugate(r1).expand(n, -1, -1))
            off1 = quat_apply(rc, p1.expand(n, -1, -1))
            wc = wp + quat_apply(rj, axis.expand(n, -1, -1)) * state[:, QD][:, joint, None]
            pc = pj - off1
            vc = vp + torch.cross(wp, off0, dim=-1) - torch.cross(wc, off1, dim=-1)
            p, r, v, w = (torch.cat((old, new), 1) for old, new in ((p, pc), (r, rc), (v, vc), (w, wc)))
        return p, r, v, w

    def points(self, state: torch.Tensor):
        p, r, v, w = self.body_kinematics(state)
        offset = quat_apply(r[:, self.point_body], self.point_local.expand(len(state), -1, -1))
        return p[:, self.point_body] + offset, v[:, self.point_body] + torch.cross(w[:, self.point_body], offset, dim=-1)

    def surface(self, relative: torch.Tensor, obj_ids: torch.Tensor | None = None):
        """Point-to-surface signed margin and outward unit normal in the object frame."""
        if self.object_shape == "multi_convex_mesh":
            if obj_ids is None:
                raise ValueError("multi_convex_mesh geometry requires per-sample obj_ids")
            normals_t = self._multi_plane_normals_t[obj_ids]
            offsets = self._multi_plane_offsets[obj_ids]
            margins = torch.bmm(relative, normals_t) + offsets
            gap, face = margins.max(dim=-1, keepdim=True)
            normals_all = self._multi_plane_normals[obj_ids]
            normal = normals_all.gather(1, face.expand(-1, -1, 3))
            return gap, normal
        if self.object_shape == "convex_mesh":
            margins = relative @ self._plane_normals_t + self._plane_offsets
            gap, face = margins.max(dim=-1, keepdim=True)
            return gap, self.convex_planes[face.squeeze(-1), :3]
        x = relative - self.sphere_center
        length = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
        fallback = torch.zeros_like(x)
        fallback[..., 0] = 1.0
        normal = torch.where(length > 1e-8, x / length.clamp_min(1e-8), fallback)
        return length - self.sphere_radius, normal

    def readout(self, state: torch.Tensor, obj_ids: torch.Tensor | None = None):
        p, v = self.points(state)
        offset = p - state[:, None, POS]
        inverse = quat_conjugate(state[:, ROT])[:, None].expand(-1, len(self.point_names), -1)
        relative = quat_apply(inverse, offset)
        speed = v - state[:, None, VEL] - torch.cross(state[:, None, OMEGA].expand_as(offset), offset, dim=-1)
        relative_speed = quat_apply(inverse, speed)
        gap, normal = self.surface(relative, obj_ids=obj_ids)
        return p, v, relative, relative_speed, gap, normal

    @staticmethod
    def features_from_readout(readout_tuple) -> torch.Tensor:
        _, _, relative, speed, gap, normal = readout_tuple
        return torch.cat((relative / 0.05, speed / 0.5, gap / 0.02, normal), -1).flatten(1)

    @staticmethod
    def loss_from_readouts(predicted, actual) -> torch.Tensor:
        scales = (0.01, 0.1, 0.01, 0.1, 0.01)
        return torch.stack(
            [((a - b) / scale).square().flatten(1).mean(-1) for a, b, scale in zip(predicted[:5], actual[:5], scales)],
            -1,
        )

    def _readout_and_features(self, state: torch.Tensor, obj_ids: torch.Tensor | None = None):
        out = self.readout(state, obj_ids=obj_ids)
        return (*out, self.features_from_readout(out))

    def readout_fast(self, state: torch.Tensor, obj_ids: torch.Tensor | None = None):
        if self._compiled_readout is not None:
            return self._compiled_readout(state, obj_ids) if obj_ids is not None else self._compiled_readout(state)
        return self.readout(state, obj_ids=obj_ids)

    def readout_and_features(self, state: torch.Tensor, obj_ids: torch.Tensor | None = None):
        if self._compiled_readout_and_features is not None:
            res = (
                self._compiled_readout_and_features(state, obj_ids)
                if obj_ids is not None
                else self._compiled_readout_and_features(state)
            )
        else:
            res = self._readout_and_features(state, obj_ids=obj_ids)
        return res[:6], res[6]

    def features(self, state: torch.Tensor, obj_ids: torch.Tensor | None = None) -> torch.Tensor:
        return self.features_from_readout(self.readout(state, obj_ids=obj_ids))

    def forward(self, state: torch.Tensor, obj_ids: torch.Tensor | None = None) -> torch.Tensor:
        if self._compiled_features is not None:
            return self._compiled_features(state, obj_ids) if obj_ids is not None else self._compiled_features(state)
        return self.features(state, obj_ids=obj_ids)
