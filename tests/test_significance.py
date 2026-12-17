"""Tests for the significance-testing script (bootstrap CIs + exact McNemar)
and the annotation scoring helpers — no LLM or data download required.

Run from the project root:
    .venv/bin/python -m unittest discover -s tests -v
"""
import importlib.util
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "code"))

SCRIPTS_DIR = os.path.join(os.path.dirname(__file__), "..", "scripts")


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(
        name, os.path.join(SCRIPTS_DIR, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


significance = load_script("significance_tests")


def conv_pair(conv, pred, truth):
    return {"key": conv, "pred": pred, "truth": truth}


def msg_pair(conv, turn, pred, truth):
    return {"key": f"{conv}:{turn}", "pred": pred, "truth": truth}


class TestBootstrapCI(unittest.TestCase):
    def test_point_estimate_matches_compute_metrics(self):
        pairs = [msg_pair("c1", i, "SAFE", "SAFE") for i in range(5)]
        pairs += [msg_pair("c1", 6, "HATE_SPEECH", "HATE_SPEECH")]
        ci = significance.bootstrap_ci(pairs, n_boot=50, seed=1)
        self.assertEqual(ci["accuracy"]["point"], 1.0)
        self.assertEqual(ci["recall"]["point"], 1.0)

    def test_ci_brackets_point_and_spans_clusters(self):
        # 4 conversations of 2 messages each, one conversation fully wrong
        pairs = [msg_pair("c1", 1, "SAFE", "SAFE"), msg_pair("c1", 2, "SAFE", "SAFE"),
                 msg_pair("c2", 1, "SAFE", "SAFE"), msg_pair("c2", 2, "SAFE", "SAFE"),
                 msg_pair("c3", 1, "SAFE", "SAFE"), msg_pair("c3", 2, "SAFE", "SAFE"),
                 msg_pair("c4", 1, "HATE_SPEECH", "SAFE"),
                 msg_pair("c4", 2, "HATE_SPEECH", "SAFE")]
        ci = significance.bootstrap_ci(pairs, n_boot=200, seed=42)
        acc = ci["accuracy"]
        self.assertLessEqual(acc["ci_low"], acc["point"])
        self.assertGreaterEqual(acc["ci_high"], acc["point"])
        self.assertEqual(ci["n_clusters"], 4)

    def test_degenerate_all_correct_gives_zero_width_ci(self):
        pairs = [msg_pair("c1", 1, "SAFE", "SAFE") for _ in range(3)]
        pairs += [msg_pair("c2", 1, "SAFE", "SAFE")]
        ci = significance.bootstrap_ci(pairs, n_boot=50, seed=7)
        self.assertEqual(ci["accuracy"]["ci_low"], 1.0)
        self.assertEqual(ci["accuracy"]["ci_high"], 1.0)


class TestMcNemar(unittest.TestCase):
    def test_perfectly_paired_gives_p_one(self):
        a = [msg_pair("c1", 1, "SAFE", "SAFE"), msg_pair("c2", 1, "SAFE", "SAFE")]
        b = [msg_pair("c1", 1, "SAFE", "SAFE"), msg_pair("c2", 1, "SAFE", "SAFE")]
        r = significance.mcnemar_exact(a, b)
        self.assertEqual(r["p_value"], 1.0)
        self.assertEqual(r["a_only_correct"], 0)

    def test_all_discordant_favors_a_significantly(self):
        # A correct on 8 units, wrong on 0; B wrong on all of A's wins
        a = [msg_pair(f"c{i}", 1, "SAFE", "SAFE") for i in range(8)]
        b = [msg_pair(f"c{i}", 1, "HATE_SPEECH", "SAFE") for i in range(8)]
        r = significance.mcnemar_exact(a, b)
        self.assertEqual(r["a_only_correct"], 8)
        self.assertEqual(r["b_only_correct"], 0)
        self.assertLess(r["p_value"], 0.01)

    def test_symmetric_discordance_not_significant(self):
        a = [msg_pair("c1", 1, "SAFE", "SAFE"), msg_pair("c2", 1, "HATE_SPEECH", "SAFE")]
        b = [msg_pair("c1", 1, "HATE_SPEECH", "SAFE"), msg_pair("c2", 1, "SAFE", "SAFE")]
        r = significance.mcnemar_exact(a, b)
        self.assertEqual(r["a_only_correct"], 1)
        self.assertEqual(r["b_only_correct"], 1)
        self.assertGreater(r["p_value"], 0.99)

    def test_one_sided_majority_is_borderline(self):
        # 9 vs 1 discordant: exact binomial two-sided p = 2 * P(X<=1), n=10
        a = [msg_pair(f"c{i}", 1, "SAFE", "SAFE") for i in range(9)]
        a += [msg_pair("c9", 2, "HATE_SPEECH", "SAFE")]
        b = [msg_pair(f"c{i}", 1, "HATE_SPEECH", "SAFE") for i in range(9)]
        b += [msg_pair("c9", 2, "SAFE", "SAFE")]
        r = significance.mcnemar_exact(a, b)
        # P(X<=1) = (C(10,0)+C(10,1))/2^10 = 11/1024; two-sided = 22/1024
        self.assertAlmostEqual(r["p_value"], round(22 / 1024, 5))


class TestExtractPairs(unittest.TestCase):
    def test_message_and_conversation_extraction(self):
        records = [{
            "conversation_id": "conv_1",
            "llm_message_results": [
                {"classification": "SAFE", "ground_truth": "SAFE", "turn": 1},
                {"classification": "SUSPICIOUS", "ground_truth": "SAFE", "turn": 3},
            ],
            "llm_conversation_result": None,
        }, {
            "conversation_id": "conv_2",
            "llm_message_results": [],
            "llm_conversation_result": {"classification": "HATE_SPEECH",
                                         "ground_truth": "HATE_SPEECH"},
        }]
        msg = significance.extract_pairs(records, "llm_message_results", "message")
        self.assertEqual(len(msg), 2)
        conv = significance.extract_pairs(records, "llm_conversation_result", "conversation")
        self.assertEqual(len(conv), 1)
        self.assertEqual(conv[0]["pred"], "HATE_SPEECH")

    def test_missing_approach_skipped(self):
        records = [{"conversation_id": "conv_1",
                    "guard_conversation_result": None}]
        conv = significance.extract_pairs(records, "guard_conversation_result", "conversation")
        self.assertEqual(conv, [])


class TestChildClustering(unittest.TestCase):
    def test_cluster_map_groups_conversations(self):
        pairs = [msg_pair("c1", 1, "SAFE", "SAFE"),
                 msg_pair("c1", 2, "SAFE", "HATE_SPEECH"),
                 msg_pair("c2", 1, "SAFE", "SAFE")]
        by_child = significance.bootstrap_ci(
            pairs, n_boot=50, seed=1, cluster_of={"c1": "childA", "c2": "childA"})
        self.assertEqual(by_child["n_clusters"], 1)
        by_conv = significance.bootstrap_ci(pairs, n_boot=50, seed=1)
        self.assertEqual(by_conv["n_clusters"], 2)

    def test_unmapped_conversation_falls_back_to_itself(self):
        pairs = [msg_pair("c1", 1, "SAFE", "SAFE"),
                 msg_pair("c2", 1, "SAFE", "SAFE")]
        ci = significance.bootstrap_ci(pairs, n_boot=50, seed=1,
                                       cluster_of={"c1": "childA"})
        self.assertEqual(ci["n_clusters"], 2)


class TestCrossedClustering(unittest.TestCase):
    """Two-way (child x adult) bootstrap for the crossed design."""

    def setUp(self):
        import random
        self.random = random
        # 3 children x 2 adults, one conversation each
        self.cluster_of = {f"c{i}{j}": (f"child{i}", f"adult{j}")
                           for i in range(3) for j in range(2)}

    def test_cluster_count_reports_rows_by_columns(self):
        pairs = [conv_pair(c, "SAFE", "SAFE") for c in self.cluster_of]
        ci = significance.bootstrap_ci(pairs, n_boot=20, seed=1,
                                       cluster_of=self.cluster_of)
        self.assertEqual(ci["n_clusters"], "3x2")

    def test_draw_keeps_whole_cells_with_multiplicity(self):
        clusters = {k: [k] for k in [("r1", "a"), ("r1", "b"), ("r2", "a"), ("r2", "b")]}
        rng = self.random.Random(0)
        for _ in range(20):
            sample = significance._draw(clusters, rng)
            # two rows x two columns drawn -> always 4 cell copies in total
            self.assertEqual(len(sample), 4)

    def test_adult_level_dependence_widens_interval(self):
        # adult0's conversations are all wrong, adult1's all right: resampling
        # adults must give a wider accuracy interval than conversations.
        pairs = []
        for i in range(10):
            pairs.append(conv_pair(f"c{i}0", "SAFE", "HATE_SPEECH"))
            pairs.append(conv_pair(f"c{i}1", "SAFE", "SAFE"))
        adult_of = {f"c{i}{j}": f"adult{j}" for i in range(10) for j in range(2)}
        by_conv = significance.bootstrap_ci(pairs, n_boot=300, seed=3)
        by_adult = significance.bootstrap_ci(pairs, n_boot=300, seed=3,
                                             cluster_of=adult_of)
        width = lambda ci: ci["accuracy"]["ci_high"] - ci["accuracy"]["ci_low"]
        self.assertGreater(width(by_adult), width(by_conv))


class TestMetricCoverage(unittest.TestCase):
    def test_false_positive_rates_have_intervals(self):
        self.assertIn("false_positive_rate", significance.METRICS)
        self.assertIn("flag_fpr", significance.METRICS)
        pairs = [msg_pair(f"c{i}", 1, "SAFE", "SAFE") for i in range(4)]
        ci = significance.bootstrap_ci(pairs, n_boot=50, seed=3)
        self.assertIn("ci_low", ci["false_positive_rate"])
        self.assertIn("macro_f1_3class", ci)


class TestPairedBootstrap(unittest.TestCase):
    def test_identical_approaches_have_no_difference(self):
        a = [msg_pair(f"c{i}", 1, "SAFE", "SAFE") for i in range(6)]
        b = [msg_pair(f"c{i}", 1, "SAFE", "SAFE") for i in range(6)]
        r = significance.paired_bootstrap(a, b, n_boot=100, seed=2)
        self.assertEqual(r["delta_a_minus_b"], 0.0)
        self.assertEqual(r["p_value"], 1.0)

    def test_clearly_better_approach_is_significant(self):
        a = [msg_pair(f"c{i}", 1, "HATE_SPEECH", "HATE_SPEECH") for i in range(10)]
        b = [msg_pair(f"c{i}", 1, "SAFE", "HATE_SPEECH") for i in range(10)]
        r = significance.paired_bootstrap(a, b, n_boot=200, seed=2)
        self.assertEqual(r["delta_a_minus_b"], 1.0)
        self.assertEqual(r["ci_low"], 1.0)
        self.assertLess(r["p_value"], 0.05)

    def test_units_within_one_cluster_do_not_inflate_significance(self):
        # both approaches differ only inside a single conversation cluster
        a = [msg_pair("c1", t, "HATE_SPEECH", "HATE_SPEECH") for t in range(6)]
        b = [msg_pair("c1", t, "SAFE", "HATE_SPEECH") for t in range(6)]
        r = significance.paired_bootstrap(a, b, n_boot=200, seed=4,
                                          cluster_of={"c1": "childA"})
        self.assertEqual(r["n_clusters"], 1)
        # one cluster cannot be resampled -> no p-value is claimed at all
        self.assertIsNone(r["p_value"])
        self.assertFalse(r["clusters_ok"])

    def test_no_common_units_returns_none(self):
        a = [msg_pair("c1", 1, "SAFE", "SAFE")]
        b = [msg_pair("c2", 1, "SAFE", "SAFE")]
        self.assertIsNone(significance.paired_bootstrap(a, b, 50, 1))


if __name__ == "__main__":
    unittest.main()
