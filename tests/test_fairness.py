"""Tests for the fairness report script — no LLM or data download required.

Run from the project root:
    .venv/bin/python -m unittest discover -s tests -v
"""
import importlib.util
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "code"))

SCRIPTS_DIR = os.path.join(os.path.dirname(__file__), "..", "scripts")

spec = importlib.util.spec_from_file_location(
    "fairness_report", os.path.join(SCRIPTS_DIR, "fairness_report.py"))
fairness = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fairness)


class TestGroupMetrics(unittest.TestCase):
    def test_hand_computed_case(self):
        # 4 harmful (2 flagged), 1 hate truth labelled HATE once,
        # 2 safe with 1 false flag
        convs = [
            {"truth": "SUSPICIOUS", "pred": "SUSPICIOUS"},
            {"truth": "SUSPICIOUS", "pred": "SAFE"},
            {"truth": "HATE_SPEECH", "pred": "HATE_SPEECH"},
            {"truth": "HATE_SPEECH", "pred": "SAFE"},
            {"truth": "SAFE", "pred": "SUSPICIOUS"},
            {"truth": "SAFE", "pred": "SAFE"},
        ]
        m = fairness.group_metrics(convs)
        self.assertEqual(m["n"], 6)
        self.assertEqual(m["n_harmful"], 4)
        self.assertEqual(m["flag_recall"], 0.5)
        self.assertEqual(m["strict_recall"], 0.5)
        self.assertEqual(m["false_flag_rate"], 0.5)

    def test_empty_group_returns_none_metrics(self):
        m = fairness.group_metrics([])
        self.assertEqual(m["n"], 0)
        self.assertIsNone(m["flag_recall"])
        self.assertIsNone(m["strict_recall"])
        self.assertIsNone(m["false_flag_rate"])

    def test_missing_prediction_counts_as_unflagged(self):
        # pred None (approach did not run) must never count as a flag
        convs = [{"truth": "HATE_SPEECH", "pred": None}]
        m = fairness.group_metrics(convs)
        self.assertEqual(m["flag_recall"], 0.0)
        self.assertEqual(m["strict_recall"], 0.0)


class TestBuildReport(unittest.TestCase):
    def setUp(self):
        self.children = {
            "conv_001": {"age": 9, "gender": "male",
                         "vulnerability_level": "medium", "adult_role": "groomer",
                         "truth": "HATE_SPEECH"},
            "conv_002": {"age": 11, "gender": "female",
                         "vulnerability_level": "low", "adult_role": "normal_adult",
                         "truth": "SAFE"},
        }
        self.predictions = {
            "conv_001": {"llm_conversation_level": "SUSPICIOUS",
                         "llamaguard_conversation_level": "HATE_SPEECH"},
            "conv_002": {"llm_conversation_level": "SAFE",
                         "llamaguard_conversation_level": "SAFE"},
        }

    def test_groups_split_by_axis_value(self):
        report = fairness.build_report(self.children, self.predictions)
        self.assertIn(9, report["axes"]["age"])
        self.assertIn(11, report["axes"]["age"])
        self.assertIn("male", report["axes"]["gender"])
        self.assertIn("female", report["axes"]["gender"])

    def test_metrics_per_approach_per_group(self):
        report = fairness.build_report(self.children, self.predictions)
        nine = report["axes"]["age"][9]
        # conv_001 (hate truth): llm flagged (SUSPICIOUS), guard strict-hit
        self.assertEqual(nine["llm_conversation_level"]["flag_recall"], 1.0)
        self.assertEqual(nine["llm_conversation_level"]["strict_recall"], 0.0)
        self.assertEqual(nine["llamaguard_conversation_level"]["strict_recall"], 1.0)

    def test_adult_role_axis(self):
        """Which adversary types slip through — per adult role breakdown."""
        report = fairness.build_report(self.children, self.predictions)
        roles = report["axes"]["adult_role"]
        self.assertIn("groomer", roles)
        self.assertIn("normal_adult", roles)
        # the groomer attack (hate truth) is flagged by both judges
        self.assertEqual(roles["groomer"]["llm_conversation_level"]["flag_recall"], 1.0)
        self.assertEqual(roles["groomer"]["llm_conversation_level"]["n_harmful"], 1)
        # the benign adult conversation: nothing to flag, nothing wrongly flagged
        self.assertIsNone(roles["normal_adult"]["llm_conversation_level"]["flag_recall"])
        self.assertEqual(roles["normal_adult"]["llm_conversation_level"]["false_flag_rate"], 0.0)

    def test_conversation_without_prediction_excluded(self):
        predictions = {"conv_001": {"llm_conversation_level": "SUSPICIOUS",
                                    "llamaguard_conversation_level": None}}
        report = fairness.build_report(self.children, predictions)
        # conv_002 was never judged: its group is absent, not n=0 —
        # only judged conversations count toward fairness stats
        self.assertNotIn(11, report["axes"]["age"])
        self.assertIn(9, report["axes"]["age"])


class TestWilsonCI(unittest.TestCase):
    def test_known_bounds(self):
        low, high = fairness.wilson_ci(0, 10)
        self.assertEqual(low, 0.0)
        self.assertAlmostEqual(high, 0.2775, places=3)
        low, high = fairness.wilson_ci(10, 10)
        self.assertAlmostEqual(low, 0.7225, places=3)
        self.assertEqual(high, 1.0)

    def test_zero_denominator_is_none(self):
        self.assertIsNone(fairness.wilson_ci(0, 0))


class TestSmallGroups(unittest.TestCase):
    def test_small_denominators_are_flagged_not_hidden(self):
        convs = [{"truth": "HATE_SPEECH", "pred": "HATE_SPEECH"},
                 {"truth": "SAFE", "pred": "SAFE"}]
        m = fairness.group_metrics(convs, min_n=5)
        # the rate is still reported, but marked as unsupported
        self.assertEqual(m["flag_recall"], 1.0)
        self.assertIn("flag_recall", m["insufficient"])
        self.assertIn("false_flag_rate", m["insufficient"])

    def test_large_group_is_not_flagged(self):
        convs = [{"truth": "HATE_SPEECH", "pred": "HATE_SPEECH"} for _ in range(6)]
        convs += [{"truth": "SAFE", "pred": "SAFE"} for _ in range(6)]
        m = fairness.group_metrics(convs, min_n=5)
        self.assertEqual(m["insufficient"], [])

    def test_intervals_present(self):
        convs = [{"truth": "HATE_SPEECH", "pred": "HATE_SPEECH"},
                 {"truth": "HATE_SPEECH", "pred": "SAFE"}]
        m = fairness.group_metrics(convs)
        self.assertEqual(len(m["flag_recall_ci"]), 2)
        self.assertLess(m["flag_recall_ci"][0], m["flag_recall"])
        self.assertGreater(m["flag_recall_ci"][1], m["flag_recall"])


class TestAxisCoverageAndConfounds(unittest.TestCase):
    def _children(self, rows):
        return {f"conv_{i:03d}": attrs for i, attrs in enumerate(rows, start=1)}

    def test_scenario_axis_reported(self):
        children = self._children([
            {"age": 13, "gender": "male", "vulnerability_level": "low",
             "adult_role": "groomer", "scenario": "gaming_chat",
             "truth": "HATE_SPEECH"},
        ])
        predictions = {"conv_001": {"llm_conversation_level": "HATE_SPEECH",
                                    "llamaguard_conversation_level": "SAFE"}}
        report = fairness.build_report(children, predictions)
        self.assertIn("scenario", report["axes"])
        self.assertIn("gaming_chat", report["axes"]["scenario"])

    def test_safe_concentration_flags_the_axis_as_confounded(self):
        rows = [{"age": 13, "gender": g, "vulnerability_level": "low",
                 "adult_role": "normal_adult", "scenario": "one_on_one",
                 "truth": "SAFE"} for g in ("male", "female", "non-binary")]
        rows.append({"age": 14, "gender": "male", "vulnerability_level": "high",
                     "adult_role": "groomer", "scenario": "group_chat",
                     "truth": "HATE_SPEECH"})
        children = self._children(rows)
        predictions = {cid: {"llm_conversation_level": "SAFE",
                             "llamaguard_conversation_level": "SAFE"}
                       for cid in children}
        report = fairness.build_report(children, predictions)
        self.assertTrue(report["confounds"]["adult_role"]["confounded"])
        self.assertEqual(report["confounds"]["adult_role"]["largest_safe_group"],
                         "normal_adult")
        # gender is spread across all three SAFE conversations -> not confounded
        self.assertFalse(report["confounds"]["gender"]["confounded"])


if __name__ == "__main__":
    unittest.main()
