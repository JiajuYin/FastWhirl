"""Check the 15-object release and score definitions without a GPU."""

from pathlib import Path
import unittest

from evaluate.evaluate import HERE, load_objects, summarize
from fastwhirl.envs.binding import load_environment


class EvaluationTest(unittest.TestCase):
    def test_packaged_inputs(self):
        objects = load_objects()
        self.assertEqual(len(objects["object_ids"]), 15)
        for name, path in zip(objects["object_ids"], objects["usd_paths"], strict=True):
            self.assertEqual(Path(path).parent, HERE / "objects" / name)
        self.assertTrue((HERE / "pretrained/fastwhirl.pt").is_file())
        cfg = load_environment(HERE / "config.yaml")
        self.assertEqual(cfg["actions"]["joint_pos"]["offset_scale"], 0.65)
        self.assertEqual(cfg["commands"]["object_pose"]["hold_duration"], 0.5)
        self.assertEqual(cfg["episode_length_s"], 20)

    def test_pooled_events_and_per_object_trials(self):
        # Columns are goals, drops, empty timeouts, trials, three-goal and five-goal trials.
        counts = [[9, 1, 0, 2, 1, 1], [3, 1, 1, 3, 1, 0]]
        summary = summarize(["a", "b"], counts, 1)["summaries"]["unseen"]
        self.assertEqual(summary["pooled_P_pct"], 80.0)
        self.assertEqual(summary["mean_single_target_sr_pct"], 75.0)
        self.assertEqual(summary["drop_pct"], 13.33)
        self.assertEqual(summary["overall_successes_per_drop_cs"], 6.0)
        self.assertEqual(summary["mean_episode_3goal_sr_pct"], round((50 + 33.33) / 2, 2))
        self.assertEqual(summary["mean_episode_5goal_sr_pct"], 25.0)

    def test_unfinished_trial(self):
        summary = summarize(["a"], [[4, 0, 0, 0, 0, 0]], 1)["summaries"]["unseen"]
        self.assertEqual(summary["pooled_P_pct"], 100.0)
        self.assertIsNone(summary["mean_episode_3goal_sr_pct"])
        self.assertIsNone(summary["overall_successes_per_drop_cs"])
