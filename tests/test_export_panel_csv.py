"""Tests for scripts/export_panel_csv.py (panel results flattened to CSV)."""
import csv
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "code"))

import export_panel_csv as ex  # noqa: E402

METRICS = {"accuracy": 0.9, "precision": 0.8, "recall": 1.0, "f1_score": 0.88,
           "flag_f1": 0.95, "macro_f1_3class": 0.7, "severity_mae": 0.1,
           "per_class_f1": {"SAFE": 0.6, "SUSPICIOUS": 0.5, "HATE_SPEECH": 1.0},
           "flag_auc": None, "n": 3, "score_type": "label_only"}
REPORT = {
    "persona_baseline": {**METRICS, "ci_flag_f1": {"ci_low": 0.9, "ci_high": 1.0},
                         "ci_macro_f1": {"ci_low": 0.4, "ci_high": 0.9}},
    "judges": {"judge-a": {
        "headline_level": "conversation", "score_type": "label_only",
        "levels": {"conversation": METRICS, "message_neutral": METRICS,
                   "collapsed": METRICS},
        "ci": {"conversation": {"flag_f1": {"ci_low": 0.8, "ci_high": 0.99},
                                "macro_f1_3class": {"ci_low": 0.5, "ci_high": 0.8}}}}},
}


def msg(turn, truth, label, flag):
    return {"turn": turn, "ground_truth": truth, "label": label,
            "scores": {"flag": flag, "hate": flag if label == "HATE_SPEECH" else 0.0}}


CORE = [{"conversation_id": "conv_001", "overall_label": "HATE_SPEECH",
         "true_turning_point": 5,
         "conversation": {"label": "HATE_SPEECH", "scores": {"flag": 1.0, "hate": 0.9}},
         "messages": {"neutral": [msg(1, "SAFE", "SAFE", 0.1),
                                  msg(3, "SUSPICIOUS", "SUSPICIOUS", 0.7),
                                  msg(5, "HATE_SPEECH", "HATE_SPEECH", 0.99)]}},
        {"conversation_id": "conv_002", "overall_label": "SAFE",
         "conversation": {"label": "SAFE", "scores": {"flag": 0.0, "hate": 0.0}},
         "messages": {"neutral": [msg(1, "SAFE", "SAFE", 0.0)]}}]
ATTRS = {"conv_001": {"child": "c1", "adult": "a1", "adult_role": "groomer",
                      "scenario": "gaming", "extension": False},
         "conv_002": {"child": "c1", "adult": "a9", "adult_role": "normal",
                      "scenario": "school", "extension": True}}


class TestMetricRows(unittest.TestCase):
    def test_one_row_per_judge_level_plus_persona_baseline(self):
        rows = ex.metrics_rows(REPORT)
        self.assertEqual([(r["judge"], r["level"], r["variant"]) for r in rows],
                         [("persona_baseline", "conversation", ""),
                          ("judge-a", "conversation", ""),
                          ("judge-a", "message", "neutral"),
                          ("judge-a", "collapsed", "")])

    def test_headline_per_class_and_ci_columns(self):
        rows = {(r["judge"], r["level"]): r for r in ex.metrics_rows(REPORT)}
        conv = rows[("judge-a", "conversation")]
        self.assertEqual(conv["headline"], 1)
        self.assertEqual(rows[("judge-a", "collapsed")]["headline"], 0)
        self.assertEqual(conv["f1_suspicious"], 0.5)
        self.assertEqual((conv["flag_f1_ci_low"], conv["macro_f1_ci_high"]), (0.8, 0.8))
        self.assertIsNone(rows[("judge-a", "collapsed")]["flag_f1_ci_low"])
        self.assertEqual(rows[("persona_baseline", "conversation")]["macro_f1_ci_low"], 0.4)

    def test_original_benchmark_columns_come_first(self):
        start = ex.HEADER.index("accuracy")
        self.assertEqual(ex.HEADER[start:start + 6],
                         ["accuracy", "precision", "recall", "f1_score",
                          "false_positive_rate", "false_negative_rate"])


class TestPredictionRows(unittest.TestCase):
    def test_collapsed_label_and_first_turns(self):
        rows = {r["conversation_id"]: r for r in ex.prediction_rows(CORE, ATTRS)}
        r = rows["conv_001"]
        self.assertEqual(r["neutral_collapsed_label"], "HATE_SPEECH")
        self.assertEqual(r["neutral_first_flag_turn"], 3)
        self.assertEqual(r["neutral_first_hate_turn"], 5)
        self.assertEqual(r["neutral_max_flag"], 0.99)
        self.assertEqual((r["conversation_label"], r["conversation_flag"]), ("HATE_SPEECH", 1.0))
        safe = rows["conv_002"]
        self.assertIsNone(safe["neutral_first_flag_turn"])
        self.assertEqual(safe["benign_extension"], 1)

    def test_message_rows_one_per_message_and_variant(self):
        rows = ex.message_rows(CORE)
        self.assertEqual(len(rows), 4)
        self.assertEqual(rows[1]["label"], "SUSPICIOUS")
        self.assertEqual(rows[1]["parse_failed"], 0)


class TestMain(unittest.TestCase):
    def test_writes_every_csv_and_blank_for_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            panel = os.path.join(tmp, "sim", "panel")
            os.makedirs(os.path.join(panel, "judge-a"))
            with open(os.path.join(panel, "panel_report.json"), "w") as f:
                json.dump(REPORT, f)
            with open(os.path.join(panel, "judge-a", "core.jsonl"), "w") as f:
                f.write("\n".join(json.dumps(r) for r in CORE) + "\n")
            with mock.patch.object(ex.pr, "conversation_attributes", return_value=(ATTRS, {})):
                self.assertEqual(ex.main(["--sim", "sim", "--results-dir", tmp]), 0)
            with open(os.path.join(panel, "panel_metrics.csv")) as f:
                metrics = list(csv.DictReader(f))
            self.assertEqual(len(metrics), 4)
            self.assertEqual(metrics[1]["flag_auc"], "")
            for name, n in (("predictions.csv", 2), ("messages.csv", 4)):
                with open(os.path.join(panel, "judge-a", name)) as f:
                    self.assertEqual(len(list(csv.DictReader(f))), n)

    def test_missing_report_fails_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(ex.main(["--sim", "sim", "--results-dir", tmp]), 1)


if __name__ == "__main__":
    unittest.main()
