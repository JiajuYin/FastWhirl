"""Translate original release paths in memory before strict checkpoint checks."""

from __future__ import annotations

import copy

from .revo3_spec import REVO3_COMPACT_USD

# Only these original checkpoint labels correspond to renamed training meshes.
_RENAMED = {
    **{f"twirl_{n}": n for n in ("ball", "cylinder", "flowerpot", "octagonal_prism")},
    **{f"ycb_{n}": n for n in ("apple", "baseball", "lemon", "peach", "soup_can")},
}


def migrate_object_names(payload: dict, binding) -> None:
    """Recognize the old hand and sphere locations only if both asset hashes still match."""
    from ..envs.binding import contract_sha256

    meta = payload["metadata"]
    if "multi_object_split" not in meta:
        return
    root = REVO3_COMPACT_USD.parents[4]
    previous = root / "source/fastwhirl/fastwhirl/assets/generated/revo3_compact_visual_palm/revo3_right_compact_v4"
    old_robot = str(previous / REVO3_COMPACT_USD.name)
    assets = binding.assets
    saved = meta["environment_binding"]["assets"]
    if saved["robot"] != dict(assets["robot"], path=old_robot):
        return
    old = copy.deepcopy(binding.saved)
    old["scene"]["robot"]["spawn"]["usd_path"] = old_robot
    if saved["object"] != assets["object"]:
        old_sphere = str(root / "assets/sphere65/RSLSphere65/RSLSphere65.usda")
        sphere = str(root / "assets/objects/sphere65/object_newton.usda")
        goal = old["commands"]["object_pose"]["goal_pose_visualizer_cfg"]["markers"]["goal"]
        if (saved["object"] != dict(assets["object"], path=old_sphere)
                or assets["object"]["path"] != sphere or goal["usd_path"] != sphere):
            return
        goal["usd_path"] = old["scene"]["object"]["spawn"]["usd_path"] = old_sphere
    if meta["environment_contract"] != contract_sha256(old):
        return
    meta["environment_contract"] = binding.contract_sha
    spec = payload.get("geometry_spec", {})
    if spec.get("object_shape") == "multi_convex_mesh":
        spec["multi_object_ids"] = [_RENAMED.get(k, k) for k in spec["multi_object_ids"]]
        for obj in spec["multi_object_specs"]:
            obj["id"] = _RENAMED.get(obj["id"], obj["id"])
