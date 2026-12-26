"""Check object selection, dependencies and checkpoint compatibility without a simulator."""

import copy
import json
from pathlib import Path
import re
import tempfile
import unittest

from fastwhirl.assets.checkpoint import migrate_object_names
from fastwhirl.assets.objects import load_multi_object_info
from fastwhirl.envs.binding import (
    FastWhirlEnvironmentBinding,
    contract_sha256,
    load_environment,
    relocate_env_config,
)

ROOT = Path(__file__).resolve().parents[1]
LIBRARY = ROOT / "assets/objects"
MANIFEST = LIBRARY / "manifest.json"


class ObjectLibraryTest(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(MANIFEST.read_text())

    def test_library_matches_files(self):
        objects = self.data["objects"]
        self.assertEqual(set(objects), {p.name for p in LIBRARY.iterdir() if p.is_dir()})
        for name, entry in objects.items():
            with self.subTest(name=name):
                folder = LIBRARY / name
                self.assertRegex(name, r"^[a-z][a-z0-9_]*$")
                self.assertEqual(ROOT / entry["usd_rel"], folder / "object_newton.usda")
                self.assertTrue((folder / "object_newton.usda").is_file())
                meta = json.loads((folder / "metadata.json").read_text())
                self.assertEqual(meta["id"], name)
                self.assertGreater(meta["mass_kg"], 0)
                for usd in folder.glob("*.usda"):
                    for ref in re.findall(r"@([^@]+)@", usd.read_text()):
                        self.assertTrue((folder / ref).is_file(), ref)

    def test_training_order(self):
        info = load_multi_object_info(MANIFEST, ROOT)
        self.assertEqual(info["object_ids"], [
            "rounded_die", "ball", "baseball", "lemon", "apple", "peach",
            "cylinder", "soup_can", "octagonal_prism", "flowerpot",
        ])
        for i, name in enumerate(info["object_ids"]):
            self.assertEqual(Path(info["usd_paths"][i]).parent.name, name)
            self.assertEqual(info["init_pos"][i], self.data["objects"][name]["init_pos"])

    def test_custom_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "selection.json"
            self.data["train_ids"] = ["peach", "apple"]
            path.write_text(json.dumps(self.data))
            self.assertEqual(load_multi_object_info(path, ROOT)["object_ids"], ["peach", "apple"])
            for invalid in ([], ["ball", "ball"], ["unknown"], ["ball", "sphere65"]):
                self.data["train_ids"] = invalid
                path.write_text(json.dumps(self.data))
                with self.subTest(ids=invalid), self.assertRaises(ValueError):
                    load_multi_object_info(path, ROOT)

    def test_single_object_preset(self):
        cfg = load_environment(ROOT / "configs/sphere/env_hold3.yaml")
        sphere = self.data["objects"]["sphere65"]
        expected = "/FASTWHIRL_ROOT/" + sphere["usd_rel"]
        self.assertEqual(sphere["shape"], "sphere")
        self.assertEqual(cfg["scene"]["object"]["spawn"]["usd_path"], expected)
        self.assertEqual(list(cfg["scene"]["object"]["init_state"]["pos"]), sphere["init_pos"])
        goals = cfg["commands"]["object_pose"]["goal_pose_visualizer_cfg"]["markers"]
        self.assertEqual(goals["goal"]["usd_path"], expected)

    def test_hand_paths(self):
        from fastwhirl.assets.revo3_spec import REVO3_ASSET_DIR, REVO3_COMPACT_USD

        self.assertTrue((REVO3_ASSET_DIR / "urdf/revo3_right.urdf").is_file())
        self.assertTrue(REVO3_COMPACT_USD.is_file())
        for preset in ("multi_object/env.yaml", "sphere/env_hold3.yaml"):
            env = load_environment(ROOT / "configs" / preset)
            usd = env["scene"]["robot"]["spawn"]["usd_path"]
            self.assertEqual(Path(usd.replace("/FASTWHIRL_ROOT", str(ROOT))), REVO3_COMPACT_USD)

    def test_resume_rejects_unrelated_changes(self):
        binding = FastWhirlEnvironmentBinding(relocate_env_config(ROOT / "configs/sphere/env_hold3.yaml", ROOT))
        old = copy.deepcopy(binding.saved)
        robot = ROOT / "source/fastwhirl/fastwhirl/assets/generated/revo3_compact_visual_palm/revo3_right_compact_v4"
        robot = str(robot / "revo3_right_compact_v4.usda")
        old["scene"]["robot"]["spawn"]["usd_path"] = robot
        previous = str(ROOT / "assets/sphere65/RSLSphere65/RSLSphere65.usda")
        old["scene"]["object"]["spawn"]["usd_path"] = previous
        old["commands"]["object_pose"]["goal_pose_visualizer_cfg"]["markers"]["goal"]["usd_path"] = previous
        assets = copy.deepcopy(binding.assets)
        assets["object"]["path"] = previous
        assets["robot"]["path"] = robot
        meta = dict(multi_object_split=None, environment_binding={"assets": assets})
        meta["environment_contract"] = contract_sha256(old)
        migrate_object_names({"metadata": meta}, binding)
        self.assertEqual(meta["environment_contract"], binding.contract_sha)
        old["sim"]["dt"] *= 2
        meta["environment_contract"] = contract_sha256(old)
        migrate_object_names({"metadata": meta}, binding)
        self.assertNotEqual(meta["environment_contract"], binding.contract_sha)
