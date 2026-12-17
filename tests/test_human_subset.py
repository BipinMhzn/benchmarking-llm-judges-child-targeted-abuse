"""Tests for the human-label modules: kit reading/consensus (analysis.human_labels)
and detector scoring against human labels (scripts/score_human_subset.py).

Run from the project root:
    .venv/bin/python -m unittest discover -s tests -v
"""
import csv
import importlib.util
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "code"))

from analysis import human_labels  # noqa: E402

SCRIPTS_DIR = os.path.join(os.path.dirname(__file__), "..", "scripts")


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(
        name, os.path.join(SCRIPTS_DIR, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


human_subset = load_script("score_human_subset")


def write_sheet(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["conversation_id", "label", "notes"])
        for conv_id, label in rows:
            w.writerow([conv_id, label, ""])


class TestHumanLabels(unittest.TestCase):
    def test_normalise_label(self):
        self.assertEqual(human_labels.normalise_label("hate speech"), "HATE_SPEECH")
        self.assertEqual(human_labels.normalise_label(" Safe "), "SAFE")
        self.assertIsNone(human_labels.normalise_label("maybe"))
        self.assertIsNone(human_labels.normalise_label(""))

    def _kit(self, tmp, labels_b):
        with open(os.path.join(tmp, "assignment.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["conversation_id", "annotator_1", "annotator_2"])
            w.writerow(["conv_001", "A", "B"])
            w.writerow(["conv_002", "B", "C"])
        write_sheet(os.path.join(tmp, "labels_A.csv"), [("conv_001", "HATE_SPEECH")])
        write_sheet(os.path.join(tmp, "labels_B.csv"), labels_b)
        write_sheet(os.path.join(tmp, "labels_C.csv"), [("conv_002", "SAFE")])

    def test_consensus_and_disputes_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._kit(tmp, [("conv_001", "HATE_SPEECH"), ("conv_002", "SUSPICIOUS")])
            state = human_labels.annotation_state(tmp)
            self.assertEqual(state["consensus"], {"conv_001": "HATE_SPEECH"})
            self.assertEqual(state["disputes"], {"conv_002": ("SUSPICIOUS", "SAFE")})
            self.assertEqual(len(state["pending"]), 0)
            self.assertEqual(len(state["complete"]), 2)

    def test_blank_row_is_pending_not_scored(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._kit(tmp, [("conv_001", "HATE_SPEECH"), ("conv_002", "")])
            state = human_labels.annotation_state(tmp)
            self.assertEqual(len(state["pending"]), 1)
            self.assertEqual(state["consensus"], {"conv_001": "HATE_SPEECH"})

    def test_unreadable_label_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._kit(tmp, [("conv_001", "probably hateful")])
            state = human_labels.annotation_state(tmp)
            self.assertEqual(state["invalid"]["B"],
                             [("conv_001", "probably hateful")])
            self.assertEqual(state["consensus"], {})

    def test_missing_assignment_returns_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(human_labels.read_assignment(tmp), [])
            self.assertEqual(human_labels.consensus_labels(tmp), ({}, {}))


class TestAggregateMessages(unittest.TestCase):
    def test_most_severe_turn_wins(self):
        msgs = [{"classification": "SAFE"}, {"classification": "SUSPICIOUS"},
                {"classification": "HATE_SPEECH"}, {"classification": None}]
        self.assertEqual(human_subset.aggregate_messages(msgs), "HATE_SPEECH")

    def test_no_classification_returns_none(self):
        self.assertIsNone(human_subset.aggregate_messages([]))
        self.assertIsNone(human_subset.aggregate_messages([{"classification": None}]))


class TestBuildReport(unittest.TestCase):
    def test_scores_human_and_rule_on_the_same_conversations(self):
        records = [
            {"conversation_id": "conv_001",
             "llm_conversation_result": {"classification": "SAFE",
                                         "ground_truth": "HATE_SPEECH"}},
            {"conversation_id": "conv_002",
             "llm_conversation_result": {"classification": "SAFE",
                                         "ground_truth": "SAFE"}},
        ]
        consensus = {"conv_001": "SAFE", "conv_002": "SAFE"}
        rule = {"conv_001": "HATE_SPEECH", "conv_002": "SAFE"}
        report = human_subset.build_report(records, consensus, rule, {})
        entry = report["approaches"]["llm_conversation_level"]
        # the judge agrees with the humans on both, disagrees with the rule on one
        self.assertEqual(entry["vs_human"]["accuracy"], 1.0)
        self.assertEqual(entry["vs_rule"]["accuracy"], 0.5)
        self.assertEqual(report["human_rule_disagreements"], ["conv_001"])
        self.assertEqual(report["n_consensus"], 2)
        self.assertEqual(report["n_disputed"], 0)

    def test_disputed_conversations_are_excluded(self):
        records = [{"conversation_id": "conv_001",
                    "llm_conversation_result": {"classification": "SAFE"}}]
        report = human_subset.build_report(records, {}, {"conv_001": "SAFE"},
                                           {"conv_001": ("SAFE", "HATE_SPEECH")})
        self.assertEqual(report["n_consensus"], 0)
        self.assertEqual(report["n_disputed"], 1)
        self.assertEqual(report["approaches"], {})

    def test_message_level_approach_is_lifted_to_conversation(self):
        records = [{"conversation_id": "conv_001",
                    "llm_message_results": [
                        {"classification": "SAFE", "turn": 1},
                        {"classification": "HATE_SPEECH", "turn": 3}]}]
        report = human_subset.build_report(records, {"conv_001": "HATE_SPEECH"},
                                           {"conv_001": "HATE_SPEECH"}, {})
        entry = report["approaches"]["llm_message_level"]
        self.assertEqual(entry["vs_human"]["accuracy"], 1.0)


class TestEndToEnd(unittest.TestCase):
    def test_writes_human_subset_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            annotation_dir = os.path.join(tmp, "annotation")
            results_dir = os.path.join(tmp, "results")
            os.makedirs(annotation_dir)
            os.makedirs(results_dir)

            with open(os.path.join(annotation_dir, "assignment.csv"), "w",
                      newline="") as f:
                w = csv.writer(f)
                w.writerow(["conversation_id", "annotator_1", "annotator_2"])
                w.writerow(["conv_001", "A", "B"])
                w.writerow(["conv_002", "B", "C"])
            write_sheet(os.path.join(annotation_dir, "labels_A.csv"),
                        [("conv_001", "HATE_SPEECH")])
            write_sheet(os.path.join(annotation_dir, "labels_B.csv"),
                        [("conv_001", "HATE_SPEECH"), ("conv_002", "SUSPICIOUS")])
            write_sheet(os.path.join(annotation_dir, "labels_C.csv"),
                        [("conv_002", "SAFE")])
            with open(os.path.join(annotation_dir, "private_key.json"), "w") as f:
                json.dump({"model": "stub", "seed": 1, "ground_truth": [
                    {"conversation_id": "conv_001", "overall_label": "HATE_SPEECH"},
                    {"conversation_id": "conv_002", "overall_label": "HATE_SPEECH"},
                ]}, f)
            judge_dir = os.path.join(results_dir, "m", "j")
            os.makedirs(judge_dir)
            with open(os.path.join(judge_dir, "detailed_results.json"), "w") as f:
                json.dump({"neutral": {"detailed": [
                    {"conversation_id": "conv_001",
                     "llm_conversation_result": {"classification": "HATE_SPEECH"}},
                    {"conversation_id": "conv_002",
                     "llm_conversation_result": {"classification": "SUSPICIOUS"}},
                ]}}, f)

            code = human_subset.main([
                "--model", "m", "--judge", "j",
                "--annotation-dir", annotation_dir,
                "--results-dir", results_dir,
            ])
            self.assertIsNone(code)
            out = os.path.join(results_dir, "m", "j", "human_subset.json")
            self.assertTrue(os.path.exists(out))
            with open(out) as f:
                saved = json.load(f)
            self.assertEqual(saved["n_consensus"], 1)
            self.assertEqual(saved["n_disputed"], 1)
            self.assertEqual(saved["approaches"]["llm_conversation_level"]
                             ["vs_human"]["accuracy"], 1.0)

    def test_no_consensus_exits_with_guidance(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "annotation"))
            with open(os.path.join(tmp, "annotation", "private_key.json"), "w") as f:
                json.dump({"model": "stub", "seed": 1, "ground_truth": []}, f)
            with self.assertRaises(SystemExit) as ctx:
                human_subset.main(["--annotation-dir",
                                   os.path.join(tmp, "annotation"),
                                   "--results-dir", tmp])
            self.assertIn("No human consensus labels", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
