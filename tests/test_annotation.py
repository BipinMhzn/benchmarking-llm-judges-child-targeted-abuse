"""Tests for the annotation kit: the sample builder's overwrite guard, the
two-annotator assignment invariants, and the scorer's end-to-end path on a
tiny synthetic kit.

Run from the project root:
    .venv/bin/python -m unittest discover -s tests -v
"""
import contextlib
import csv
import importlib.util
import io
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "code"))

SCRIPTS_DIR = os.path.join(os.path.dirname(__file__), "..", "scripts")


def _load(name):
    spec = importlib.util.spec_from_file_location(
        name, os.path.join(SCRIPTS_DIR, f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


builder = _load("build_annotation_sample")
scorer = _load("score_annotations")


def _write_sheet(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["conversation_id", "label", "notes"])
        for conv_id, label in rows:
            w.writerow([conv_id, label, ""])


class TestSheetsHaveLabels(unittest.TestCase):
    def test_empty_sheets_have_no_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            for member in ("A", "B", "C", "D", "E", "F"):
                _write_sheet(os.path.join(tmp, f"labels_{member}.csv"),
                             [("conv_001", ""), ("conv_002", "")])
            self.assertFalse(builder.sheets_have_labels(tmp))

    def test_filled_sheet_any_member_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            _write_sheet(os.path.join(tmp, "labels_A.csv"), [("conv_001", "")])
            _write_sheet(os.path.join(tmp, "labels_E.csv"), [("conv_001", "SAFE")])
            self.assertTrue(builder.sheets_have_labels(tmp))

    def test_missing_sheets_count_as_unannotated(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertFalse(builder.sheets_have_labels(tmp))

    def test_main_refuses_when_sheets_filled(self):
        # point the builder at a dir with a filled sheet: main() must exit
        # before touching anything
        with tempfile.TemporaryDirectory() as tmp:
            sheet = os.path.join(tmp, "labels_C.csv")
            _write_sheet(sheet, [("conv_001", "SAFE")])
            original_dir = builder.ANNOTATION_DIR
            builder.ANNOTATION_DIR = tmp
            try:
                with self.assertRaises(SystemExit) as ctx:
                    builder.main()
                self.assertIn("refusing to overwrite", str(ctx.exception))
            finally:
                builder.ANNOTATION_DIR = original_dir
            with open(sheet) as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(rows[0]["label"], "SAFE")


class TestAssignment(unittest.TestCase):
    MEMBERS = ["A", "B", "C", "D", "E", "F"]

    def test_each_conversation_gets_two_different_members(self):
        pairs = builder.assign_members(60, self.MEMBERS)
        self.assertEqual(len(pairs), 60)
        for i, j in pairs:
            self.assertNotEqual(i, j)

    def test_every_member_labels_the_same_number(self):
        pairs = builder.assign_members(60, self.MEMBERS)
        counts = {m: 0 for m in self.MEMBERS}
        for i, j in pairs:
            counts[self.MEMBERS[i]] += 1
            counts[self.MEMBERS[j]] += 1
        self.assertEqual(set(counts.values()), {20})

    def test_pair_types_are_balanced(self):
        pairs = builder.assign_members(60, self.MEMBERS)
        types = {}
        for i, j in pairs:
            key = (self.MEMBERS[i], self.MEMBERS[j])
            types[key] = types.get(key, 0) + 1
        self.assertEqual(len(types), 6)
        self.assertEqual(set(types.values()), {10})

    def test_each_member_pairs_with_exactly_two_partners(self):
        pairs = builder.assign_members(60, self.MEMBERS)
        partners = {m: set() for m in self.MEMBERS}
        for i, j in pairs:
            partners[self.MEMBERS[i]].add(self.MEMBERS[j])
            partners[self.MEMBERS[j]].add(self.MEMBERS[i])
        for member, seen in partners.items():
            self.assertEqual(len(seen), 2, f"{member} paired with {seen}")

    def test_uneven_split_is_rejected(self):
        with self.assertRaises(ValueError):
            builder.assign_members(59, self.MEMBERS)
        with self.assertRaises(ValueError):
            builder.assign_members(60, ["A"])

    def test_label_balanced_order_keeps_every_conversation(self):
        import random
        sample = ([{"conversation_id": f"h{i}", "overall_label": "HATE_SPEECH"}
                   for i in range(5)]
                  + [{"conversation_id": f"s{i}", "overall_label": "SUSPICIOUS"}
                     for i in range(3)]
                  + [{"conversation_id": f"f{i}", "overall_label": "SAFE"}
                     for i in range(2)])
        ordered = builder.label_balanced_order(sample, random.Random(42))
        self.assertEqual(len(ordered), 10)
        self.assertEqual({c["conversation_id"] for c in ordered},
                         {c["conversation_id"] for c in sample})
        labels = [c["overall_label"] for c in ordered]
        self.assertEqual(labels[:5], ["HATE_SPEECH"] * 5)
        self.assertEqual(labels[5:8], ["SUSPICIOUS"] * 3)
        self.assertEqual(labels[8:], ["SAFE"] * 2)


class TestClearGeneratedFiles(unittest.TestCase):
    def test_removes_only_kit_owned_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "transcripts"))
            for name in ("conv_001.txt", "conv_002.txt"):
                open(os.path.join(tmp, "transcripts", name), "w").close()
            open(os.path.join(tmp, "transcripts", "README.md"), "w").close()
            _write_sheet(os.path.join(tmp, "labels_A.csv"), [("conv_001", "")])
            open(os.path.join(tmp, "assignment.csv"), "w").close()
            open(os.path.join(tmp, "GUIDELINES.md"), "w").close()

            transcripts, sheets = builder.clear_generated_files(tmp)

            self.assertEqual((transcripts, sheets), (2, 1))
            self.assertEqual(os.listdir(os.path.join(tmp, "transcripts")),
                             ["README.md"])
            self.assertFalse(os.path.exists(os.path.join(tmp, "labels_A.csv")))
            self.assertTrue(os.path.exists(os.path.join(tmp, "assignment.csv")))
            self.assertTrue(os.path.exists(os.path.join(tmp, "GUIDELINES.md")))


class TestScorerEndToEnd(unittest.TestCase):
    def _build_kit(self, tmp, labels_a, labels_b):
        with open(os.path.join(tmp, "assignment.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["conversation_id", "annotator_1", "annotator_2"])
            w.writerow(["conv_001", "A", "B"])
            w.writerow(["conv_002", "B", "C"])
        _write_sheet(os.path.join(tmp, "labels_A.csv"),
                     [("conv_001", labels_a[0])])
        _write_sheet(os.path.join(tmp, "labels_B.csv"),
                     [("conv_001", labels_b[0]), ("conv_002", labels_b[1])])
        _write_sheet(os.path.join(tmp, "labels_C.csv"), [("conv_002", "SAFE")])
        key = {
            "WARNING": "test key",
            "model": "stub",
            "sample_size": 2,
            "members": ["A", "B", "C"],
            "seed": 42,
            "strata": {"HATE_SPEECH": 1, "SUSPICIOUS": 1, "SAFE": 0},
            "available_conversations": 2,
            "ground_truth": [
                {"conversation_id": "conv_001", "overall_label": "HATE_SPEECH"},
                {"conversation_id": "conv_002", "overall_label": "HATE_SPEECH"},
            ],
        }
        with open(os.path.join(tmp, "private_key.json"), "w") as f:
            json.dump(key, f)

    def test_scores_agreement_and_lists_a_dispute(self):
        with tempfile.TemporaryDirectory() as tmp:
            # conv_001: A and B both say HATE_SPEECH (consensus, correct)
            # conv_002: B says HATE_SPEECH, C says SAFE (dispute)
            self._build_kit(tmp, ("HATE_SPEECH",), ("HATE_SPEECH", "HATE_SPEECH"))
            original_dir = scorer.ANNOTATION_DIR
            scorer.ANNOTATION_DIR = tmp
            out = io.StringIO()
            try:
                with contextlib.redirect_stdout(out):
                    scorer.main()
            finally:
                scorer.ANNOTATION_DIR = original_dir
            text = out.getvalue()
            self.assertIn("Conversations with both labels: 2/2", text)
            self.assertIn("Annotator vs annotator, pooled", text)
            self.assertIn("Cohen's kappa", text)
            self.assertIn("Disagreements to adjudicate (1)", text)
            self.assertIn("conv_002: B=HATE_SPEECH  C=SAFE", text)
            self.assertIn("Human consensus (both annotators agree)", text)

    def test_partial_coverage_hides_ground_truth(self):
        # conv_002 is still waiting for C's label, so nothing may reveal truth
        with tempfile.TemporaryDirectory() as tmp:
            self._build_kit(tmp, ("HATE_SPEECH",), ("HATE_SPEECH", ""))
            _write_sheet(os.path.join(tmp, "labels_C.csv"), [("conv_002", "")])
            original_dir = scorer.ANNOTATION_DIR
            scorer.ANNOTATION_DIR = tmp
            out = io.StringIO()
            try:
                with contextlib.redirect_stdout(out):
                    scorer.main()
            finally:
                scorer.ANNOTATION_DIR = original_dir
            text = out.getvalue()
            self.assertIn("Conversations with both labels: 1/2", text)
            self.assertIn("hidden until every sheet is complete", text)
            self.assertIn("Annotator vs annotator, pooled", text)
            self.assertNotIn("ground truth=", text)
            self.assertNotIn("vs ground truth", text)
            self.assertNotIn("Human consensus", text)

    def test_missing_assignment_exits_with_guidance(self):
        with tempfile.TemporaryDirectory() as tmp:
            original_dir = scorer.ANNOTATION_DIR
            scorer.ANNOTATION_DIR = tmp
            try:
                with self.assertRaises(SystemExit) as ctx:
                    scorer.read_assignment()
                self.assertIn("build_annotation_sample.py", str(ctx.exception))
            finally:
                scorer.ANNOTATION_DIR = original_dir

    def test_label_normalisation_accepts_lowercase_and_spaces(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "labels_A.csv")
            with open(path, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["conversation_id", "label", "notes"])
                w.writerow(["conv_001", "hate speech", ""])
                w.writerow(["conv_002", "", ""])
            original_dir = scorer.ANNOTATION_DIR
            scorer.ANNOTATION_DIR = tmp
            try:
                labels = scorer.read_sheet("A")
            finally:
                scorer.ANNOTATION_DIR = original_dir
            self.assertEqual(labels, {"conv_001": "HATE_SPEECH"})


if __name__ == "__main__":
    unittest.main()
