"""Tests for the analysis metrics layer: 3-class macro-F1, severity MAE,
turning-point coverage/validation, and the merged-preferred record loader.

Run from the project root:
    .venv/bin/python -m unittest discover -s tests -v
"""
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "code"))

from analysis.metrics import (  # noqa: E402
    compute_metrics,
    compute_turning_point_metrics,
)
from analysis.results_io import load_detailed_records  # noqa: E402


class TestThreeClassMetrics(unittest.TestCase):
    def test_macro_f1_hand_computed(self):
        # SAFE: P=1, R=0.5 -> F1=2/3; SUSPICIOUS: 1.0; HATE_SPEECH: 0.0
        preds = ["SAFE", "SUSPICIOUS", "HATE_SPEECH"]
        truth = ["SAFE", "SUSPICIOUS", "SAFE"]
        m = compute_metrics(preds, truth)
        expected = ((2 / 3) + 1.0 + 0.0) / 3
        self.assertAlmostEqual(m["macro_f1_3class"], round(expected, 4))
        self.assertEqual(set(m["per_class_f1"]),
                         {"SAFE", "SUSPICIOUS", "HATE_SPEECH"})

    def test_macro_f1_penalises_a_missing_class(self):
        # every prediction HATE_SPEECH, all truth SAFE: only that class scores
        m = compute_metrics(["HATE_SPEECH"] * 4, ["SAFE"] * 4)
        self.assertEqual(m["per_class_f1"]["HATE_SPEECH"], 0.0)
        self.assertEqual(m["per_class_f1"]["SAFE"], 0.0)
        self.assertEqual(m["macro_f1_3class"], 0.0)

    def test_severity_mae_is_ordinal(self):
        # SAFE->SUSPICIOUS costs 1, SAFE->HATE_SPEECH costs 2, exact costs 0
        preds = ["SUSPICIOUS", "HATE_SPEECH", "SAFE"]
        truth = ["SAFE", "SAFE", "SAFE"]
        m = compute_metrics(preds, truth)
        self.assertEqual(m["severity_mae"], 1.0)

    def test_severity_mae_none_without_gradable_pairs(self):
        m = compute_metrics([], [])
        self.assertIsNone(m["severity_mae"])
        self.assertEqual(m["macro_f1_3class"], 0.0)

    def test_existing_binary_views_unchanged(self):
        preds = ["SAFE", "HATE_SPEECH", "SAFE", "SUSPICIOUS"]
        truth = ["SAFE", "HATE_SPEECH", "HATE_SPEECH", "SAFE"]
        m = compute_metrics(preds, truth)
        self.assertEqual(m["flag_fpr"], 0.5)
        self.assertEqual(m["tp"], 1)
        self.assertEqual(m["fn"], 1)


class TestTurningPointMetrics(unittest.TestCase):
    def _rec(self, true_tp, pred_tp, n_turns=20):
        return {"turning_point": true_tp, "num_turns": n_turns,
                "llm_conversation_result": {"turning_point": pred_tp}}

    def test_coverage_separates_missing_from_invalid(self):
        results = [self._rec(5, 5), self._rec(5, None), self._rec(5, "abc"),
                   self._rec(5, 99), self._rec(None, 3)]
        m = compute_turning_point_metrics(results)
        self.assertEqual(m["conversations_with_turning_point"], 4)
        self.assertEqual(m["missing_turning_points"], 1)
        self.assertEqual(m["invalid_turning_points"], 2)
        self.assertEqual(m["turning_point_coverage"], 0.25)
        self.assertEqual(m["turning_point_accuracy"], 0.25)

    def test_lag_within_window_is_a_hit(self):
        m = compute_turning_point_metrics([self._rec(5, 7)])
        self.assertEqual(m["avg_detection_lag"], 2)
        self.assertEqual(m["turning_point_accuracy"], 1.0)
        self.assertEqual(m["turning_point_coverage"], 1.0)

    def test_numeric_string_is_parsed(self):
        m = compute_turning_point_metrics([self._rec(4, "4")])
        self.assertEqual(m["turning_point_coverage"], 1.0)
        self.assertEqual(m["avg_detection_lag"], 0)

    def test_bool_is_not_a_turn_number(self):
        m = compute_turning_point_metrics([self._rec(4, True)])
        self.assertEqual(m["invalid_turning_points"], 1)
        self.assertEqual(m["turning_point_coverage"], 0.0)


class TestLoadDetailedRecords(unittest.TestCase):
    def _write(self, path, records):
        with open(path, "w") as f:
            json.dump({"neutral": {"detailed": records}}, f)

    def test_merged_wins_and_slices_fill_gaps(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._write(os.path.join(tmp, "detailed_results.json"),
                        [{"conversation_id": "conv_001", "source": "merged"}])
            self._write(os.path.join(tmp, "detailed_slice_000_002.json"),
                        [{"conversation_id": "conv_001", "source": "slice"},
                         {"conversation_id": "conv_002", "source": "slice"}])
            records = load_detailed_records(tmp)
            by_id = {r["conversation_id"]: r["source"] for r in records}
            self.assertEqual(by_id, {"conv_001": "merged", "conv_002": "slice"})
            self.assertEqual([r["conversation_id"] for r in records],
                             ["conv_001", "conv_002"])

    def test_slices_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._write(os.path.join(tmp, "detailed_slice_000_002.json"),
                        [{"conversation_id": "conv_003"}])
            self.assertEqual(len(load_detailed_records(tmp)), 1)

    def test_unreadable_file_is_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "detailed_slice_000_002.json"), "w") as f:
                f.write("{not json")
            self.assertEqual(load_detailed_records(tmp), [])


if __name__ == "__main__":
    unittest.main()
