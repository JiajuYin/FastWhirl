"""Heterogeneous per-world convex-mesh solver for Newton 1.6.1 MJWarp.

Keeps per-world collision topology homogeneous (one convex mesh per object) while
assigning each parallel environment its own distinct object mesh in MuJoCo Warp.
"""

from __future__ import annotations

import hashlib
import os

import mujoco
import numpy as np
import warp as wp
from isaaclab_newton.physics.mjwarp_manager import NewtonMJWarpManager
from newton.solvers import SolverMuJoCo

_EXPECTED_UNIQUE_OBJECTS: int | None = None


def set_expected_unique_objects(count: int | None) -> None:
    global _EXPECTED_UNIQUE_OBJECTS
    _EXPECTED_UNIQUE_OBJECTS = None if count is None else int(count)


class MultiObjectMeshSolver(SolverMuJoCo):
    def _init_pairs(self, model, spec, shape_mapping, template_world):
        super()._init_pairs(model, spec, shape_mapping, template_world)
        self._obj_mesh_names: dict[int, str] = {}
        cache: dict[tuple[int, tuple[float, ...]], str] = {}
        content: dict[str, str] = {}
        scales = model.shape_scale.numpy()
        for i, label in enumerate(model.shape_label):
            if "/object/" not in str(label).lower() or model.shape_source[i] is None:
                continue
            src = model.shape_source[i]
            key = (id(src), tuple(float(x) for x in scales[i]))
            if key not in cache:
                verts = np.asarray(src.vertices, dtype=np.float64) * scales[i]
                faces = np.asarray(src.indices, dtype=np.int32).reshape(-1)
                digest = hashlib.sha256(verts.tobytes() + faces.tobytes()).hexdigest()
                if digest not in content:
                    name = f"fw_obj_mesh_{len(content)}"
                    spec.add_mesh(
                        name=name,
                        uservert=verts.flatten().tolist(),
                        userface=faces.tolist(),
                        maxhullvert=src.maxhullvert if src.maxhullvert is not None else -1,
                    )
                    content[digest] = name
                cache[key] = content[digest]
            self._obj_mesh_names[i] = cache[key]
        print(f"[FastWhirl] Registered {len(content)} unique object convex meshes", flush=True)

    def __init__(self, model, **kwargs):
        super().__init__(model, **kwargs)
        mapping = self.mjc_geom_to_newton_shape.numpy()
        ids = np.broadcast_to(self.mjw_model.geom_dataid.numpy(), mapping.shape).copy()
        aabb = np.broadcast_to(self.mjw_model.geom_aabb.numpy(), mapping.shape + (2, 3)).copy()
        radius = np.broadcast_to(self.mjw_model.geom_rbound.numpy(), mapping.shape).copy()

        by_shape = np.full(model.shape_count, -1, dtype=np.int32)
        for shape_idx, name in self._obj_mesh_names.items():
            by_shape[shape_idx] = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_MESH, name)

        mesh_ids = by_shape[np.maximum(mapping, 0)]
        mask = (mapping >= 0) & (mesh_ids >= 0)
        ids[mask] = mesh_ids[mask]

        for mid in np.unique(mesh_ids[mask]):
            start = int(self.mj_model.mesh_vertadr[mid])
            n = int(self.mj_model.mesh_vertnum[mid])
            verts = self.mj_model.mesh_vert[start : start + n]
            lo, hi = verts.min(axis=0), verts.max(axis=0)
            sel = mask & (mesh_ids == mid)
            aabb[sel, 0] = 0.5 * (lo + hi)
            aabb[sel, 1] = 0.5 * (hi - lo)
            radius[sel] = float(np.linalg.norm(verts, axis=1).max())

        self.mjw_model.geom_dataid = wp.array(ids, dtype=wp.int32, device=model.device)
        self.mjw_model.geom_aabb = wp.array(aabb, dtype=wp.vec3, device=model.device)
        self.mjw_model.geom_rbound = wp.array(radius, dtype=wp.float32, device=model.device)
        self._update_geom_properties()

        signatures = [tuple(int(x) for x in row[row >= 0]) for row in np.where(mask, ids, -1)]
        self.unique_object_signatures = len(set(signatures))
        print(
            f"[FastWhirl] Verified {self.unique_object_signatures} distinct per-world collision signatures",
            flush=True,
        )
        env_exp = os.environ.get("FASTWHIRL_EXPECTED_OBJECTS")
        expected_cnt = (
            _EXPECTED_UNIQUE_OBJECTS
            if _EXPECTED_UNIQUE_OBJECTS is not None
            else (int(env_exp) if env_exp else None)
        )
        if expected_cnt is not None:
            expected = min(model.world_count, expected_cnt)
            if self.unique_object_signatures != expected:
                raise RuntimeError(
                    f"Expected {expected} distinct object collision geometries, got {self.unique_object_signatures}"
                )


class NewtonMultiObjectMJWarpManager(NewtonMJWarpManager):
    @classmethod
    def _create_solver(cls, model, solver_cfg):
        kwargs = cls._filter_solver_kwargs(SolverMuJoCo, solver_cfg)
        kwargs.pop("ls_parallel", None)
        return MultiObjectMeshSolver(model, **kwargs)
