"""Stable 21-DOF joint interface for the vendored BrainCo Revo3 right hand.

The upstream model has 21 independent revolute joints with no coupling between them.
This canonical ordering is shared across actions, observations, world-model state,
and simulator queries so it never depends on USD traversal order.
"""

from pathlib import Path

ASSETS_ROOT = Path(__file__).resolve().parents[4] / "assets"
if not (ASSETS_ROOT / "hand/revo3").is_dir():
    ASSETS_ROOT = Path(__file__).resolve().parent / "data"  # Installed wheel

REVO3_DIR = ASSETS_ROOT / "hand/revo3"
REVO3_ASSET_DIR = REVO3_DIR / "source/revo3_system"
REVO3_MULTIPHYSICS_USD = REVO3_DIR / "generated/revo3_right/revo3_right.usda"
REVO3_COMPACT_USD = REVO3_DIR / "usd/revo3_right_compact_v4.usda"

REVO3_JOINT_NAMES = (
    "right_thumb_CMP_joint",
    "right_thumb_CMR_joint",
    "right_thumb_MCP_joint",
    "right_thumb_PIP_joint",
    "right_thumb_DIP_joint",
    *(
        f"right_{finger}_{joint}_joint"
        for finger in ("index", "middle", "ring", "little")
        for joint in ("MPR", "MCP", "PIP", "DIP")
    ),
)

REVO3_DEFAULT_JOINT_POS = {
    "right_thumb_CMP_joint": 1.0,
    "right_thumb_CMR_joint": 0.5,
    "right_thumb_MCP_joint": 0.25,
    "right_thumb_PIP_joint": 0.25,
    "right_thumb_DIP_joint": 0.2,
    **{
        f"right_{finger}_{joint}_joint": position
        for finger in ("index", "middle", "ring", "little")
        for joint, position in (("MPR", 0.0), ("MCP", 0.25), ("PIP", 0.4), ("DIP", 0.25))
    },
}
