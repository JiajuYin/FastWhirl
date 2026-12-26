"""Generate and audit the BrainCo Revo3 Newton USD from the vendored URDF via Isaac Lab v3.0.0.

Vendored BrainCo URDF and mesh inputs are never modified.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.physics import PhysicsCfg
from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg
from isaaclab.utils.version import standalone_importers_available

from fastwhirl.assets.revo3_actuators import identified_joint_parameters
from fastwhirl.assets.revo3_spec import REVO3_ASSET_DIR, REVO3_JOINT_NAMES, REVO3_MULTIPHYSICS_USD


def convert_revo3_urdf(output_dir: Path | None = None) -> str:
    usd_dir = output_dir.resolve() if output_dir is not None else REVO3_MULTIPHYSICS_USD.parent.parent
    params = identified_joint_parameters()
    converter = UrdfConverter(
        UrdfConverterCfg(
            asset_path=str(REVO3_ASSET_DIR / "urdf/revo3_right.urdf"),
            usd_dir=str(usd_dir),
            fix_base=True,
            merge_fixed_joints=True,
            self_collision=True,
            collision_type="Convex Decomposition",
            run_asset_transformer=True,
            run_multi_physics_conversion=True,
            joint_drive=UrdfConverterCfg.JointDriveCfg(
                gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(
                    stiffness=params["stiffness"], damping=params["damping"]
                )
            ),
        )
    )
    import numpy as np
    from pxr import Usd, UsdPhysics, UsdUtils

    stage = Usd.Stage.Open(converter.usd_path)
    bodies = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    joint_prims = [p for p in stage.Traverse() if p.IsA(UsdPhysics.RevoluteJoint)]
    joints = [p.GetName() for p in joint_prims]
    assert sorted(joints) == sorted(REVO3_JOINT_NAMES), joints
    for prim in joint_prims:
        # USD angular drives use degrees. The converter takes gains per radian.
        drive = UsdPhysics.DriveAPI(prim, "angular")
        actual = [drive.GetStiffnessAttr().Get(), drive.GetDampingAttr().Get()]
        expected = [params[key][prim.GetName()] for key in ("stiffness", "damping")]
        np.testing.assert_allclose(actual, np.deg2rad(expected), rtol=1e-6, err_msg=prim.GetName())
    assert len(bodies) == 22, len(bodies)

    records = []
    for body in bodies:
        mass = UsdPhysics.MassAPI(body)
        m = mass.GetMassAttr().Get()
        inertia = np.array(mass.GetDiagonalInertiaAttr().Get())
        assert m is not None and np.isfinite(m) and m > 0, body.GetPath()
        assert np.isfinite(inertia).all() and (inertia > 0).all(), body.GetPath()
        assert inertia.max() <= inertia.sum() - inertia.max() + 1e-8, body.GetPath()
        records.append({"body": str(body.GetPath()), "mass": m, "diagonal_inertia": inertia.tolist()})

    colliders = [
        p
        for p in Usd.PrimRange(stage.GetDefaultPrim(), Usd.TraverseInstanceProxies())
        if p.HasAPI(UsdPhysics.CollisionAPI)
    ]
    assert colliders, "No colliders in converted asset"
    missing = UsdUtils.ComputeAllDependencies(converter.usd_path)[2]
    assert not missing, missing

    result = {"usd": converter.usd_path, "joint_names": joints, "bodies": records, "colliders": len(colliders)}
    Path(converter.usd_path).with_name("mechanical-audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print("REVO3_MULTIPHYSICS_READY:", converter.usd_path, f"bodies={len(bodies)}, colliders={len(colliders)}")
    return converter.usd_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=None,
        help="Optional output directory for the converted Newton USD",
    )
    add_launcher_args(parser)
    args = parser.parse_args()
    args.require_kit = not standalone_importers_available()
    args.physics = "isaacsim_physx" if args.require_kit else "newton_mjwarp"
    with launch_simulation(PhysicsCfg(), args):
        convert_revo3_urdf(args.output_dir)
