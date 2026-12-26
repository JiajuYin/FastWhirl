"""Read-only audits against live Newton colliders and randomized object inertias."""

from __future__ import annotations

import numpy as np
import torch
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def audit_live_convex(asset, env, spec: dict) -> dict:
    import newton
    from .adapter import collision_shape_mask, tensor

    model = env.sim.physics_manager.get_model()
    mask = collision_shape_mask(asset, model, env.num_envs)
    kinds = tensor(asset._root_view.get_attribute("shape_type", model)).reshape(env.num_envs, -1)[mask]
    scale = tensor(asset._root_view.get_attribute("shape_scale", model)).reshape(env.num_envs, -1, 3)[mask]
    assert int(mask[0].sum()) == 1 and (kinds == int(newton.GeoType.CONVEX_MESH)).all(), kinds
    torch.testing.assert_close(scale, torch.ones_like(scale), atol=1e-7, rtol=0)
    flags = tensor(model.shape_flags).cpu().numpy()
    sources = (
        tensor(asset._root_view.get_attribute("shape_source_ptr", model))
        .reshape(env.num_envs, -1)
        .cpu()
        .numpy()[mask.cpu().numpy()]
    )
    pointers = set(sources.tolist())
    ids = [
        i
        for i, pointer in enumerate(tensor(model.shape_source_ptr).cpu().numpy())
        if int(pointer) in pointers and int(flags[i]) & int(newton.ShapeFlags.COLLIDE_SHAPES)
    ]
    assert len(ids) == env.num_envs, (len(ids), env.num_envs)
    expected = np.asarray(spec["convex_vertices"])
    transform = tensor(model.shape_transform).cpu().numpy()
    seen = set()
    max_error = 0.0
    vertices = []
    for i in ids:
        mesh = model.shape_source[i]
        if id(mesh) in seen:
            continue
        seen.add(id(mesh))
        assert mesh is not None
        points = np.asarray(mesh.vertices)
        t = transform[i]
        points = Rotation.from_quat(t[3:]).apply(points) + t[:3]
        error = max(cKDTree(expected).query(points)[0].max(), cKDTree(points).query(expected)[0].max())
        assert error < 2e-6, ("Imported convex mesh differs from authored geometry", error)
        max_error = max(max_error, float(error))
        vertices.append(len(points))
    mass = tensor(asset.data.body_mass).reshape(env.num_envs, 1)
    inertia = tensor(asset.data.body_inertia).reshape(env.num_envs, 3, 3)
    reference = torch.tensor(spec["object_inertia"], device=env.device, dtype=inertia.dtype)
    expected_inertia = reference[None] * (mass / spec["object_mass"])[:, :, None]
    assert (mass >= spec["object_mass"] * 0.8 - 1e-7).all() and (mass <= spec["object_mass"] * 1.2 + 1e-7).all()
    torch.testing.assert_close(inertia, expected_inertia, atol=2e-9, rtol=2e-4)
    return dict(
        shape="convex_mesh",
        live_mesh_vertex_counts=vertices,
        collider_count=len(ids),
        errors={
            "convex_vertices_m": max_error,
            "convex_inertia_kg_m2": float((inertia - expected_inertia).abs().max()),
        },
    )


def audit_live_sphere(asset, env, spec: dict) -> dict:
    """Verify every environment's live Newton analytic sphere collider, radius, mass, and inertia."""
    import newton
    from .adapter import collision_shape_mask, tensor

    model = env.sim.physics_manager.get_model()
    mask = collision_shape_mask(asset, model, env.num_envs)
    kinds = tensor(asset._root_view.get_attribute("shape_type", model)).reshape(env.num_envs, -1)[mask]
    scale = tensor(asset._root_view.get_attribute("shape_scale", model)).reshape(env.num_envs, -1, 3)[mask]
    assert int(mask[0].sum()) == 1 and (kinds == int(newton.GeoType.SPHERE)).all(), kinds
    expected_r = float(spec["sphere_radius"])
    r_err = float((scale[..., 0] - expected_r).abs().max())
    torch.testing.assert_close(scale[..., 0], torch.full_like(scale[..., 0], expected_r), atol=1e-6, rtol=0)
    inertia_err = 0.0
    if "object_mass" in spec and "object_inertia" in spec:
        mass = tensor(asset.data.body_mass).reshape(env.num_envs, 1)
        inertia = tensor(asset.data.body_inertia).reshape(env.num_envs, 3, 3)
        reference = torch.tensor(spec["object_inertia"], device=env.device, dtype=inertia.dtype)
        expected_inertia = reference[None] * (mass / spec["object_mass"])[:, :, None]
        assert (mass >= spec["object_mass"] * 0.8 - 1e-7).all() and (mass <= spec["object_mass"] * 1.2 + 1e-7).all()
        inertia_err = float((inertia - expected_inertia).abs().max())
        torch.testing.assert_close(inertia, expected_inertia, atol=2e-9, rtol=2e-4)
    return dict(
        shape="sphere",
        sphere_radius=expected_r,
        collider_count=int(env.num_envs),
        errors={"object_collision_scale_m": r_err, "sphere_inertia_kg_m2": inertia_err},
    )


def audit_live_multi_convex(asset, env, spec: dict, obj_ids: torch.Tensor) -> dict:
    """Verify every environment's live Newton collider and inertia match its assigned object."""
    import newton
    from .adapter import collision_shape_mask, tensor

    model = env.sim.physics_manager.get_model()
    mask = collision_shape_mask(asset, model, env.num_envs)
    kinds = tensor(asset._root_view.get_attribute("shape_type", model)).reshape(env.num_envs, -1)[mask]
    scale = tensor(asset._root_view.get_attribute("shape_scale", model)).reshape(env.num_envs, -1, 3)[mask]
    assert int(mask[0].sum()) == 1 and (kinds == int(newton.GeoType.CONVEX_MESH)).all(), kinds
    torch.testing.assert_close(scale, torch.ones_like(scale), atol=1e-7, rtol=0)

    obj_specs = spec["multi_object_specs"]
    n_obj = len(obj_specs)
    obj_ids_np = obj_ids.detach().cpu().numpy()

    mass = tensor(asset.data.body_mass).reshape(env.num_envs, 1)
    inertia = tensor(asset.data.body_inertia).reshape(env.num_envs, 3, 3)
    max_inertia_err = 0.0
    for k, o_spec in enumerate(obj_specs):
        sel = torch.as_tensor(obj_ids_np == k, device=mass.device)
        if not bool(sel.any()):
            continue
        ref_i = torch.tensor(o_spec["object_inertia"], device=mass.device, dtype=inertia.dtype)
        m_k = mass[sel]
        exp_i = ref_i[None] * (m_k / o_spec["object_mass"])[:, :, None]
        assert (m_k >= o_spec["object_mass"] * 0.8 - 1e-7).all() and (
            m_k <= o_spec["object_mass"] * 1.2 + 1e-7
        ).all(), (o_spec["id"], float(m_k.min()), float(m_k.max()))
        err = float((inertia[sel] - exp_i).abs().max())
        max_inertia_err = max(max_inertia_err, err)
        torch.testing.assert_close(inertia[sel], exp_i, atol=2e-9, rtol=2e-4)

    solver = getattr(env.sim.physics_manager, "_solver", None)
    unique_sigs = getattr(solver, "unique_object_signatures", None)
    expected_unique = min(env.num_envs, n_obj)
    if unique_sigs is not None:
        assert unique_sigs == expected_unique, (unique_sigs, expected_unique)

    return dict(
        shape="multi_convex_mesh",
        num_objects=n_obj,
        unique_object_signatures=unique_sigs,
        collider_count=int(env.num_envs),
        errors={"convex_inertia_kg_m2": max_inertia_err},
    )
