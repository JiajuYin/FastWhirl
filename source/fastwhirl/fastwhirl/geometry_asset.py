"""Extract kinematic frames and authored convex-hull / sphere geometry from USD assets."""

from __future__ import annotations

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdPhysics

from fastwhirl.assets.revo3_spec import REVO3_JOINT_NAMES


def _quaternion(q) -> list[float]:
    out = np.array([*q.GetImaginary(), q.GetReal()], dtype=float)
    return (out / np.linalg.norm(out)).tolist()


def _mesh_points(prim) -> np.ndarray:
    if prim.IsA(UsdGeom.Mesh):
        return np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=float)
    if prim.IsA(UsdGeom.Cube):
        half = float(UsdGeom.Cube(prim).GetSizeAttr().Get()) / 2.0
        return np.array([[x, y, z] for x in (-half, half) for y in (-half, half) for z in (-half, half)])
    raise ValueError(f"Unsupported collision geometry: {prim.GetPath()} ({prim.GetTypeName()})")


def _vertices_in(prim, body, cache) -> np.ndarray:
    transform, _ = cache.ComputeRelativeTransform(prim, body)
    return np.array([transform.Transform(Gf.Vec3d(*p)) for p in _mesh_points(prim)])


def _active_colliders(stage):
    return [
        p
        for p in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies())
        if p.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get()
    ]


def build_geometry_spec(robot_path, object_path, robot_scale=None, object_scale=None) -> dict:
    for scale in (robot_scale, object_scale):
        if scale is not None and not np.allclose(scale, (1, 1, 1)):
            raise ValueError("Geometry extraction requires unit scale authored in the USD")
    stage = Usd.Stage.Open(str(robot_path))
    if UsdGeom.GetStageMetersPerUnit(stage) != 1:
        raise ValueError("Expected SI robot asset")
    joints = {p.GetName(): UsdPhysics.RevoluteJoint(p) for p in stage.Traverse() if p.IsA(UsdPhysics.RevoluteJoint)}
    if set(joints) != set(REVO3_JOINT_NAMES):
        raise ValueError("Active USD joints differ from canonical Revo3 joint order")
    parents = {str(j.GetBody0Rel().GetTargets()[0]) for j in joints.values()}
    children = {str(j.GetBody1Rel().GetTargets()[0]) for j in joints.values()}
    roots = parents - children
    if len(roots) != 1:
        raise ValueError("Expected a single fixed hand base")
    paths, levels, remaining = [roots.pop()], [], list(REVO3_JOINT_NAMES)
    while remaining:
        group = {key: [] for key in ("parent", "joint", "p0", "r0", "p1", "r1", "axis")}
        ready = [name for name in remaining if str(joints[name].GetBody0Rel().GetTargets()[0]) in paths]
        if not ready:
            raise ValueError("Non-tree USD joint graph")
        next_paths = []
        for name in ready:
            j = joints[name]
            group["parent"].append(paths.index(str(j.GetBody0Rel().GetTargets()[0])))
            group["joint"].append(list(REVO3_JOINT_NAMES).index(name))
            group["p0"].append(list(j.GetLocalPos0Attr().Get()))
            group["p1"].append(list(j.GetLocalPos1Attr().Get()))
            group["r0"].append(_quaternion(j.GetLocalRot0Attr().Get()))
            group["r1"].append(_quaternion(j.GetLocalRot1Attr().Get()))
            group["axis"].append(np.eye(3)["XYZ".index(j.GetAxisAttr().Get())].tolist())
            next_paths.append(str(j.GetBody1Rel().GetTargets()[0]))
            remaining.remove(name)
        paths.extend(next_paths)
        levels.append(group)

    cache = UsdGeom.XformCache()
    root_scale = np.array(Gf.Transform(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(paths[0]))).GetScale())
    if not np.allclose(root_scale, 1.0, atol=1e-7):
        raise ValueError("Hand root must have unit scale")

    clouds = [[] for _ in paths]
    for prim in _active_colliders(stage):
        body = prim
        while body and str(body.GetPath()) not in paths:
            body = body.GetParent()
        if body:
            clouds[paths.index(str(body.GetPath()))].append(_vertices_in(prim, body, cache))
    body_names = [stage.GetPrimAtPath(p).GetName() for p in paths]
    point_body, point_local, point_names = [], [], []

    def add(index: int, position, suffix: str) -> None:
        point_body.append(index)
        point_local.append(np.asarray(position).tolist())
        point_names.append(body_names[index] + "/" + suffix)

    for i in range(1, len(paths)):
        points = np.concatenate(clouds[i]) if clouds[i] else np.zeros((1, 3))
        add(i, (points.min(0) + points.max(0)) / 2.0, "collision_center" if clouds[i] else "joint_origin")
        if body_names[i].endswith("_DIP_link"):
            axis = np.ptp(points, axis=0).argmax()
            extreme = points[np.argmax(np.abs(points[:, axis])), axis]
            selected = np.abs(points[:, axis] - extreme) <= max(np.ptp(points[:, axis]) * 0.1, 1e-7)
            add(i, points[selected].mean(0), "distal_surface")
    palm = np.concatenate(clouds[0])
    palm = np.unique(palm[palm[:, 0] >= np.quantile(palm[:, 0], 0.65)], axis=0)
    indices = [int(np.argmin(np.linalg.norm(palm - palm.mean(0), axis=1)))]
    for _ in range(3):
        distances = np.linalg.norm(palm[:, None] - palm[indices][None], axis=-1).min(1)
        indices.append(int(distances.argmax()))
    for i, vertex in enumerate(palm[indices]):
        add(0, vertex, f"palm_surface_{i}")

    obj = Usd.Stage.Open(str(object_path))
    colliders = _active_colliders(obj)
    if len(colliders) != 1 or not any(colliders[0].IsA(t) for t in (UsdGeom.Sphere, UsdGeom.Mesh)):
        raise ValueError("Expected exactly one analytic sphere or convex-mesh collider")
    rigid = [p for p in obj.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    if len(rigid) != 1:
        raise ValueError("Expected one rigid object body")
    object_cache = UsdGeom.XformCache()
    body_scale = np.array(Gf.Transform(object_cache.GetLocalToWorldTransform(rigid[0])).GetScale())
    if not np.allclose(body_scale, body_scale[0], atol=1e-7) or body_scale[0] <= 0:
        raise ValueError("Object must have positive uniform rigid-root scaling")
    common = dict(
        version=2,
        body_names=body_names,
        levels=levels,
        point_body=point_body,
        point_local=point_local,
        point_names=point_names,
        object_root_scale=body_scale.tolist(),
    )

    if colliders[0].IsA(UsdGeom.Mesh):
        from scipy.spatial import ConvexHull
        from scipy.spatial.transform import Rotation

        if UsdGeom.GetStageMetersPerUnit(obj) != 1 or UsdGeom.GetStageUpAxis(obj) != "Z":
            raise ValueError("Expected SI Z-up convex asset")
        if UsdPhysics.MeshCollisionAPI(colliders[0]).GetApproximationAttr().Get() != "convexHull":
            raise ValueError("Mesh geometry extraction requires an authored convexHull")
        points = _vertices_in(colliders[0], rigid[0], object_cache) * body_scale[0]
        hull = ConvexHull(points)
        planes = np.unique(np.round(hull.equations, 8), axis=0)
        planes /= np.linalg.norm(planes[:, :3], axis=1, keepdims=True)
        mass_api = UsdPhysics.MassAPI(rigid[0])
        mass = float(mass_api.GetMassAttr().Get())
        diag = np.array(mass_api.GetDiagonalInertiaAttr().Get(), dtype=float)
        rotation = Rotation.from_quat(_quaternion(mass_api.GetPrincipalAxesAttr().Get())).as_matrix()
        inertia = rotation @ np.diag(diag) @ rotation.T
        if mass <= 0 or (diag <= 0).any() or not np.allclose(body_scale, 1):
            raise ValueError("Convex object requires positive mass/inertia and unit root scale")
        return dict(
            common,
            version=3,
            object_shape="convex_mesh",
            convex_vertices=points.tolist(),
            convex_planes=planes.tolist(),
            convex_triangles=hull.simplices.tolist(),
            object_mass=mass,
            object_inertia=inertia.tolist(),
            object_com=list(mass_api.GetCenterOfMassAttr().Get()),
            surface_feature="max_normalized_supporting_plane_signed_margin",
        )

    if UsdGeom.GetStageMetersPerUnit(obj) != 1 or UsdGeom.GetStageUpAxis(obj) != "Z":
        raise ValueError("Expected SI Z-up sphere asset")
    transform, _ = object_cache.ComputeRelativeTransform(colliders[0], rigid[0])
    local_scale = np.array(Gf.Transform(transform).GetScale())
    if not np.allclose(local_scale, local_scale[0], atol=1e-7) or local_scale[0] <= 0:
        raise ValueError("Sphere collider must have uniform scale")
    radius = float(UsdGeom.Sphere(colliders[0]).GetRadiusAttr().Get()) * local_scale[0] * body_scale[0]
    if radius <= 0:
        raise ValueError("Sphere radius must be positive")
    center = np.array(transform.Transform(Gf.Vec3d(0))) * body_scale[0]
    extra_mass = {}
    if rigid[0].HasAPI(UsdPhysics.MassAPI):
        mass_api = UsdPhysics.MassAPI(rigid[0])
        m_val = mass_api.GetMassAttr().Get()
        d_val = mass_api.GetDiagonalInertiaAttr().Get()
        if m_val is not None and float(m_val) > 0 and d_val is not None:
            from scipy.spatial.transform import Rotation

            p_axes = mass_api.GetPrincipalAxesAttr().Get()
            q_arr = np.array([*p_axes.GetImaginary(), p_axes.GetReal()], dtype=float) if p_axes is not None else np.zeros(4)
            rot_m = Rotation.from_quat(q_arr / np.linalg.norm(q_arr)).as_matrix() if np.linalg.norm(q_arr) > 1e-8 else np.eye(3)
            inertia = rot_m @ np.diag(np.array(d_val, dtype=float)) @ rot_m.T
            extra_mass = dict(object_mass=float(m_val), object_inertia=inertia.tolist())
    return dict(common, object_shape="sphere", sphere_center=center.tolist(), sphere_radius=radius, **extra_mass)


def _fibonacci_sphere_points(n: int = 64, radius: float = 0.065) -> np.ndarray:
    idx = np.arange(n, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / n)
    theta = np.pi * (1.0 + 5.0**0.5) * idx
    pts = np.stack((np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)), axis=-1)
    return pts * float(radius)


def convex_bps_shape_code(planes: np.ndarray, vertices: np.ndarray, n_basis: int = 64) -> list[float]:
    """Deterministic 67-D global shape code (64-D Fibonacci-BPS margins + 3-D bounding extents)."""
    basis = _fibonacci_sphere_points(n_basis, radius=0.065)
    margins = (basis @ planes[:, :3].T + planes[:, 3][None, :]).max(axis=-1)
    extents = vertices.max(axis=0) - vertices.min(axis=0)
    code = np.concatenate((margins / 0.05, extents / 0.10), axis=0)
    return [float(x) for x in code]


def build_multi_geometry_spec(robot_path, object_paths, object_ids=None, robot_scale=None) -> dict:
    """Build a unified HandObjectGeometry spec over N heterogeneous convex-mesh objects."""
    object_paths = list(object_paths)
    if not object_paths:
        raise ValueError("build_multi_geometry_spec requires at least one object path")
    if object_ids is None:
        object_ids = [f"obj_{i}" for i in range(len(object_paths))]
    if len(object_ids) != len(object_paths):
        raise ValueError("object_ids length must match object_paths")

    per_obj = []
    common = None
    for oid, obj_path in zip(object_ids, object_paths):
        spec = build_geometry_spec(robot_path, obj_path, robot_scale=robot_scale)
        if spec.get("object_shape") != "convex_mesh":
            raise ValueError(f"Multi-object geometry expects convex_mesh, got {spec.get('object_shape')} for {oid}")
        if common is None:
            common = {
                k: spec[k]
                for k in ("body_names", "levels", "point_body", "point_local", "point_names", "object_root_scale")
            }
        planes = np.asarray(spec["convex_planes"], dtype=np.float64)
        verts = np.asarray(spec["convex_vertices"], dtype=np.float64)
        per_obj.append(
            dict(
                id=str(oid),
                convex_planes=planes,
                convex_vertices=spec["convex_vertices"],
                object_mass=spec["object_mass"],
                object_inertia=spec["object_inertia"],
                object_com=spec["object_com"],
                shape_code=convex_bps_shape_code(planes, verts),
                plane_count=int(len(planes)),
            )
        )

    max_planes = max(item["plane_count"] for item in per_obj)
    padded = np.zeros((len(per_obj), max_planes, 4), dtype=np.float32)
    padded[:, :, 3] = -1e6
    for i, item in enumerate(per_obj):
        m = item["plane_count"]
        padded[i, :m, :] = item["convex_planes"].astype(np.float32)

    return dict(
        common,
        version=4,
        object_shape="multi_convex_mesh",
        multi_object_ids=[item["id"] for item in per_obj],
        multi_convex_planes=padded.tolist(),
        multi_plane_counts=[item["plane_count"] for item in per_obj],
        multi_shape_codes=[item["shape_code"] for item in per_obj],
        multi_object_specs=[
            {
                "id": item["id"],
                "convex_vertices": item["convex_vertices"],
                "object_mass": item["object_mass"],
                "object_inertia": item["object_inertia"],
                "object_com": item["object_com"],
            }
            for item in per_obj
        ],
        surface_feature="per_object_max_normalized_supporting_plane_signed_margin",
    )
