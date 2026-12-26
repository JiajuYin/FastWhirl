"""Saved environment YAML contract loader, path relocation, and physics execution binding."""

from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path

import yaml


class EnvironmentLoader(yaml.SafeLoader):
    """Safe YAML loader supporting only inert tuple/slice values from Isaac Lab serialization."""


EnvironmentLoader.add_constructor(
    "tag:yaml.org,2002:python/tuple", lambda loader, node: tuple(loader.construct_sequence(node))
)
EnvironmentLoader.add_constructor(
    "tag:yaml.org,2002:python/object/apply:builtins.slice",
    lambda loader, node: slice(*loader.construct_sequence(node)),
)


def load_environment(path: str | Path) -> dict:
    return yaml.load(Path(path).read_text(), Loader=EnvironmentLoader)


def relocate_env_config(env_config: Path, root: Path, tag_prefix: str = "relocated") -> Path:
    """Relocate /FASTWHIRL_ROOT or saved repo-absolute asset paths in env_config to current root."""
    cfg_data = load_environment(env_config)
    robot_usd = Path(cfg_data["scene"]["robot"]["spawn"]["usd_path"])
    obj_usd = Path(cfg_data["scene"]["object"]["spawn"]["usd_path"])
    try:
        if robot_usd.is_file() and obj_usd.is_file():
            return env_config
    except OSError:
        pass
    robot_str = str(robot_usd)
    old_root = robot_str.split("/source/")[0] if "/source/" in robot_str else str(obj_usd).split("/assets/")[0]

    def _replace(value):
        if isinstance(value, str):
            return value.replace(old_root, str(root))
        if isinstance(value, dict):
            return {k: _replace(v) for k, v in value.items()}
        if isinstance(value, tuple):
            return tuple(_replace(v) for v in value)
        if isinstance(value, list):
            return [_replace(v) for v in value]
        return value

    relocated = _replace(cfg_data)
    for asset_name in ("robot", "object"):
        p = Path(relocated["scene"][asset_name]["spawn"]["usd_path"])
        if not p.is_file():
            raise FileNotFoundError(f"Relocated {asset_name} USD not found: {p}")
    cache_dir = root / ".cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{env_config.parent.name}_{env_config.stem}"
    dst = cache_dir / f"{tag_prefix}_{tag}.yaml"
    tmp = cache_dir / f"{tag_prefix}_{tag}.{os.getpid()}.tmp"
    tmp.write_text(yaml.dump(relocated, sort_keys=False))
    os.replace(tmp, dst)
    return dst


def configure_clean_state_observations(env_cfg) -> None:
    """Keep simulator source state clean; FastWhirl injects sensor noise explicitly."""
    for group in ("policy", "privileged"):
        getattr(env_cfg.observations, group).enable_corruption = False


def _json_value(value):
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    if isinstance(value, slice):
        return {"slice": [value.start, value.stop, value.step]}
    return value


def _remove_spawn_paths(value) -> None:
    if isinstance(value, dict):
        value.pop("spawn_path", None)
        value.pop("spawn_paths", None)
        for child in value.values():
            _remove_spawn_paths(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            _remove_spawn_paths(child)


def environment_contract(data: dict) -> dict:
    """Extract dynamics/observation contract while keeping operational runtime settings separate."""
    value = copy.deepcopy(data)
    _remove_spawn_paths(value)
    for key in (
        "seed",
        "log_dir",
        "ui_window_class_type",
        "rerender_on_reset",
        "num_rerenders_on_reset",
        "video_recorders",
        "recorders",
        "export_io_descriptors",
        "xr",
    ):
        value.pop(key, None)
    sim = value["sim"]
    for key in ("device", "log_dir", "logging_level", "save_logs_to_file", "visualizer_cfgs", "default_visualizer_cfg"):
        sim.pop(key, None)
    solver = sim["physics"].get("solver_cfg", {})
    for key in ("nconmax", "njmax"):
        solver.pop(key, None)
    scene = value["scene"]
    for key in ("num_envs", "clone_in_fabric"):
        scene.pop(key, None)
    for asset in ("robot", "object"):
        scene[asset]["spawn"].pop("activate_contact_sensors", None)
        for sub in scene[asset]["spawn"].get("assets_cfg", ()) or ():
            if isinstance(sub, dict):
                sub.pop("activate_contact_sensors", None)
    for name in ("policy", "privileged"):
        value["observations"][name]["enable_corruption"] = False
    value["commands"]["object_pose"]["debug_vis"] = False

    def remove_resolved_ids(item) -> None:
        if isinstance(item, dict):
            for names, ids in (
                ("joint_names", "joint_ids"),
                ("body_names", "body_ids"),
                ("fixed_tendon_names", "fixed_tendon_ids"),
            ):
                if item.get(names) is not None:
                    item.pop(ids, None)
            for child in item.values():
                remove_resolved_ids(child)
        elif isinstance(item, (list, tuple)):
            for child in item:
                remove_resolved_ids(child)

    remove_resolved_ids(value)
    return _json_value(value)


def contract_sha256(data: dict) -> str:
    return hashlib.sha256(
        json.dumps(environment_contract(data), sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


class SavedEnvironmentBinding:
    """Bind a live Isaac Lab EnvCfg to a validated saved environment YAML."""

    def __init__(self, path: str | Path, expected_sha256: str | None = None):
        self.path = Path(path).resolve(strict=True)
        self.sha256 = hashlib.sha256(self.path.read_bytes()).hexdigest()
        if expected_sha256 is not None and self.sha256 != expected_sha256:
            raise ValueError("Saved environment YAML SHA-256 changed")
        self.saved = load_environment(self.path)
        self.contract = environment_contract(self.saved)
        self.contract_sha = contract_sha256(self.saved)
        self.assets: dict = {}
        for name in ("robot", "object"):
            spawn = self.saved["scene"][name]["spawn"]
            if "assets_cfg" in spawn and spawn["assets_cfg"]:
                paths = [Path(item["usd_path"]).resolve(strict=True) for item in spawn["assets_cfg"]]
                self.assets[name] = {
                    "paths": [str(p) for p in paths],
                    "sha256s": [hashlib.sha256(p.read_bytes()).hexdigest() for p in paths],
                }
            else:
                asset_path = Path(spawn["usd_path"]).resolve(strict=True)
                self.assets[name] = {
                    "path": str(asset_path),
                    "sha256": hashlib.sha256(asset_path.read_bytes()).hexdigest(),
                }

    def configure(self, cfg, args) -> None:
        expected = self.saved["sim"]["physics"]["class_type"]
        if str(cfg.sim.physics.class_type) != expected:
            raise ValueError("Selected physics backend differs from the saved environment config")
        data = copy.deepcopy(self.saved)
        _remove_spawn_paths(data)
        data.pop("seed", None)
        data.pop("log_dir", None)
        data["sim"].pop("log_dir", None)
        cfg.from_dict(data)
        cfg.scene.num_envs = args.num_envs
        cfg.sim.device = args.device or "cuda:0"
        for override in getattr(args, "preset_overrides", ()):
            key, value = override.split("=", 1)
            if key in ("env.sim.physics.solver_cfg.nconmax", "env.sim.physics.solver_cfg.njmax"):
                name = key.rsplit(".", 1)[1]
                capacity = int(value)
                if capacity < self.saved["sim"]["physics"]["solver_cfg"][name]:
                    raise ValueError("Do not reduce the saved collision capacity")
                setattr(cfg.sim.physics.solver_cfg, name, capacity)
            elif key != "physics":
                raise ValueError(f"Saved environment binding refuses unsaved override: {key}")
        self.verify(cfg)

    def verify(self, cfg) -> dict:
        actual = environment_contract(cfg.to_dict())
        if actual != self.contract:
            changed = [key for key in set(actual) | set(self.contract) if actual.get(key) != self.contract.get(key)]
            raise ValueError(f"Saved environment contract differs in: {sorted(changed)}")
        for name, record in self.assets.items():
            spawn = getattr(cfg.scene, name).spawn
            if "sha256s" in record:
                items = getattr(spawn, "assets_cfg", None) or []
                actual_shas = [hashlib.sha256(Path(it.usd_path).read_bytes()).hexdigest() for it in items]
                if actual_shas != record["sha256s"]:
                    raise ValueError(f"{name} multi-asset SHA-256 changed")
            else:
                path = Path(spawn.usd_path)
                if hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
                    raise ValueError(f"{name} asset SHA-256 changed")
        return {
            "source_environment": str(self.path),
            "source_environment_sha256": self.sha256,
            "contract_sha256": self.contract_sha,
            "assets": self.assets,
            "physics": str(cfg.sim.physics.class_type),
            "step_dt": cfg.sim.dt * cfg.decimation,
            "nconmax": cfg.sim.physics.solver_cfg.nconmax,
            "njmax": cfg.sim.physics.solver_cfg.njmax,
        }


class FastWhirlEnvironmentBinding(SavedEnvironmentBinding):
    """Apply an optional CUDA Graph execution-only fragment while preserving the task contract."""

    def __init__(self, path: str | Path, execution_config: str | Path | None = None):
        super().__init__(path)
        self.execution_path = Path(execution_config).resolve(strict=True) if execution_config else None
        self.fragment = None
        self.execution_sha = None
        if self.execution_path is not None:
            contents = self.execution_path.read_bytes()
            self.fragment = yaml.safe_load(contents)
            if not isinstance(self.fragment, dict) or set(self.fragment) != {"use_cuda_graph"}:
                raise ValueError("Physics execution fragment permits only use_cuda_graph")
            if type(self.fragment["use_cuda_graph"]) is not bool:
                raise TypeError("use_cuda_graph must be a YAML boolean")
            self.execution_sha = hashlib.sha256(contents).hexdigest()

    def configure(self, cfg, args) -> None:
        super().configure(cfg, args)
        if self.fragment is not None:
            cfg.sim.physics.from_dict(copy.deepcopy(self.fragment))
        self.verify(cfg)

    def verify(self, cfg) -> dict:
        actual = cfg.sim.physics.use_cuda_graph
        reference = self.saved["sim"]["physics"]["use_cuda_graph"]
        if type(actual) is not bool:
            raise TypeError("use_cuda_graph must be boolean")
        if self.fragment is None:
            report = super().verify(cfg)
        else:
            checked = copy.deepcopy(cfg)
            checked.sim.physics.use_cuda_graph = reference
            report = super().verify(checked)
        report["execution"] = {
            "use_cuda_graph": actual,
            "reference_use_cuda_graph": reference,
            "configuration": str(self.execution_path) if self.execution_path else None,
            "configuration_sha256": self.execution_sha,
            "permitted_difference": "sim.physics.use_cuda_graph only" if self.fragment else None,
        }
        return report
