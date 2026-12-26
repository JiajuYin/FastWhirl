"""Load the ordered list of convex meshes for multi-object training."""

from __future__ import annotations

import json
import math
from pathlib import Path


def load_multi_object_info(manifest_path: Path, root: Path) -> dict:
    manifest_path = manifest_path.resolve(strict=True)
    data = json.loads(manifest_path.read_text())
    ids = data["train_ids"]
    if not isinstance(ids, list) or not ids or len(ids) != len(set(ids)):
        raise ValueError(f"Expected a nonempty list of distinct train_ids in {manifest_path}")

    paths = []
    positions = []
    for name in ids:
        if name not in data["objects"]:
            raise ValueError(f"Unknown training object {name!r} in {manifest_path}")
        entry = data["objects"][name]
        if entry.get("shape", "convex_mesh") != "convex_mesh":
            raise ValueError(f"{name} requires a separate training preset. Multi-object training uses convex meshes.")
        usd = (root / entry["usd_rel"]).resolve(strict=True)
        if not usd.is_file() or str(usd) in paths:
            raise ValueError(f"Expected a distinct USD file for {name}: {usd}")
        pos = [float(v) for v in entry["init_pos"]]
        if len(pos) != 3 or not all(math.isfinite(v) for v in pos):
            raise ValueError(f"Expected three finite init_pos coordinates for {name}")
        paths.append(str(usd))
        positions.append(pos)

    return dict(manifest=str(manifest_path), object_ids=ids, usd_paths=paths, init_pos=positions)
