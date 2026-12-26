"""Check the saved training contracts without launching Isaac Sim."""

from pathlib import Path
import unittest

from fastwhirl.assets.revo3_actuators import identified_joint_parameters
from fastwhirl.assets.revo3_spec import REVO3_JOINT_NAMES
from fastwhirl.envs.binding import load_environment

ROOT = Path(__file__).resolve().parents[1]


class Revo3ActuatorsTest(unittest.TestCase):
    def test_reference_gains_by_name(self):
        params = identified_joint_parameters()
        self.assertEqual(len(set(REVO3_JOINT_NAMES)), 21)
        for values in params.values():
            self.assertEqual(tuple(values), REVO3_JOINT_NAMES)
        # The SI export starts at the middle finger, the policy starts at the thumb.
        for joint, kp, kd in (
            ("right_thumb_CMP_joint", 5.378006, 0.5352),
            ("right_index_MCP_joint", 6.754974, 0.477757),
            ("right_middle_MPR_joint", 5.978842, 0.298597),
            ("right_ring_DIP_joint", 4.868246, 0.485466),
            ("right_little_DIP_joint", 5.832194, 0.332133),
        ):
            self.assertEqual((params["stiffness"][joint], params["damping"][joint]), (kp, kd))

    def test_saved_environments_match_the_articulation(self):
        for path in ("configs/multi_object/env.yaml", "configs/sphere/env_hold3.yaml"):
            with self.subTest(path=path):
                env = load_environment(ROOT / path)
                fingers = env["scene"]["robot"]["actuators"]["fingers"]
                self.assertEqual(tuple(fingers["joint_names_expr"]), REVO3_JOINT_NAMES)
                for field, values in identified_joint_parameters().items():
                    self.assertEqual(fingers[field], values, field)
                event = env["events"]["robot_joint_stiffness_and_damping"]
                self.assertEqual(event["mode"], "startup")
                self.assertEqual(event["params"]["operation"], "scale")
                self.assertEqual(event["params"]["stiffness_distribution_params"], (0.6, 1.5))
                self.assertEqual(event["params"]["damping_distribution_params"], (0.75, 1.5))


if __name__ == "__main__":
    unittest.main()
