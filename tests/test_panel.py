"""Tests for the extended judge panel: pure metrics, resampling, scoring
helpers, perturbations, panel runner helpers and the benign extension plan.
No model is loaded."""
import importlib.util
import os
import random
import sys
import unittest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "code"))

from analysis import panel_metrics as pm  # noqa: E402
from analysis import resampling  # noqa: E402
from detection.scoring import normalise  # noqa: E402


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "scripts", f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def pred(label, flag=None, hate=None):
    flag = float(label != "SAFE") if flag is None else flag
    hate = float(label == "HATE_SPEECH") if hate is None else hate
    return {"label": label, "scores": {"flag": flag, "hate": hate}}


class TestRanking(unittest.TestCase):
    def test_auc_matches_known_value(self):
        self.assertAlmostEqual(pm.auc([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1]), 0.75)

    def test_auc_ties_count_half(self):
        self.assertAlmostEqual(pm.auc([0.5, 0.5], [1, 0]), 0.5)

    def test_auc_needs_both_classes(self):
        self.assertIsNone(pm.auc([0.1, 0.2], [1, 1]))

    def test_perfect_ranking(self):
        self.assertEqual(pm.auc([0.9, 0.8, 0.1], [1, 1, 0]), 1.0)
        self.assertEqual(pm.average_precision([0.9, 0.8, 0.1], [1, 1, 0]), 1.0)

    def test_roc_points_end_at_one_one(self):
        pts = pm.roc_points([0.9, 0.3, 0.6, 0.1], [1, 0, 1, 0])
        self.assertEqual(pts[0], (0.0, 0.0))
        self.assertEqual(pts[-1], (1.0, 1.0))


class TestCalibrationAndEscalation(unittest.TestCase):
    def test_perfectly_calibrated_has_zero_ece(self):
        probs = [0.0] * 10 + [1.0] * 10
        outcomes = [False] * 10 + [True] * 10
        self.assertEqual(pm.calibration(probs, outcomes)["ece"], 0.0)

    def test_overconfident_has_positive_ece(self):
        self.assertGreater(pm.calibration([0.95] * 10, [True] * 5 + [False] * 5)["ece"], 0.4)

    def test_escalating_unsure_units_lowers_error(self):
        scores = [0.99, 0.01, 0.55, 0.45]
        positives = [True, False, False, True]  # the two unsure ones are wrong
        curve = pm.selective_curve(scores, positives)
        # 0.99 and 0.01 are equally confident, so are 0.55 and 0.45: two blocks
        self.assertEqual([p["coverage"] for p in curve], [0.5, 1.0])
        self.assertEqual(curve[0]["auto_error"], 0.0)
        self.assertEqual(curve[-1]["auto_error"], 0.5)
        self.assertEqual(pm.escalation_needed(curve, 0.0), 0.5)

    def test_tied_scores_are_one_block(self):
        # four units at score 1.0, one wrong; the cut cannot fall inside the tie
        scores = [1.0, 1.0, 1.0, 1.0, 0.7]
        positives = [False, True, True, True, True]
        curve = pm.selective_curve(scores, positives)
        self.assertEqual([p["coverage"] for p in curve], [0.8, 1.0])
        self.assertEqual(curve[0]["auto_error"], 0.25)
        # 1% error is not reachable: the tied block is 25% wrong as a whole
        self.assertIsNone(pm.escalation_needed(curve, 0.01))

    def test_tie_result_does_not_depend_on_order(self):
        scores = [1.0, 1.0, 1.0, 0.0, 0.0, 0.6]
        positives = [True, False, True, False, True, True]
        forward = pm.selective_curve(scores, positives)
        backward = pm.selective_curve(scores[::-1], positives[::-1])
        self.assertEqual(forward, backward)
        for target in (0.0, 0.05, 0.4):
            self.assertEqual(pm.escalation_needed(forward, target),
                             pm.escalation_needed(backward, target))

    def test_scores_at_zero_and_one_tie(self):
        # |1.0 - 0.5| == |0.0 - 0.5|: a saturated judge's 'certain harmful' and
        # 'certain safe' units are one block
        curve = pm.selective_curve([1.0, 0.0, 0.8], [True, False, True])
        self.assertEqual(curve[0]["coverage"], 2 / 3)


class TestUnits(unittest.TestCase):
    def setUp(self):
        self.attrs = {"c1": {"child": "k1", "adult": "a1", "overall_label": "HATE_SPEECH",
                             "first_harm_turn": 3},
                      "c2": {"child": "k1", "adult": "a2", "overall_label": "SAFE",
                             "first_harm_turn": None}}
        self.core = [
            {"conversation_id": "c1", "overall_label": "HATE_SPEECH", "true_turning_point": 7,
             "num_turns": 10,
             "messages": {"neutral": [
                 {"turn": 1, "ground_truth": "SAFE", **pred("SAFE", 0.1, 0.0)},
                 {"turn": 3, "ground_truth": "SUSPICIOUS", **pred("SUSPICIOUS", 0.7, 0.1)},
                 {"turn": 7, "ground_truth": "HATE_SPEECH", **pred("HATE_SPEECH", 0.99, 0.95)}]},
             "conversation": pred("HATE_SPEECH", 0.98, 0.9),
             "turning_point": {"pred": 7}},
            {"conversation_id": "c2", "overall_label": "SAFE", "true_turning_point": None,
             "num_turns": 10,
             "messages": {"neutral": [{"turn": 1, "ground_truth": "SAFE", **pred("SAFE", 0.05, 0.0)}]},
             "conversation": pred("SAFE", 0.02, 0.0)},
        ]

    def test_collapsed_worst_message_wins(self):
        u = pm.conversation_units(self.core, self.attrs, "collapsed", "neutral")
        self.assertEqual(u[0]["pred"], "HATE_SPEECH")
        self.assertEqual(u[0]["flag"], 0.99)
        self.assertEqual(u[1]["pred"], "SAFE")

    def test_unit_metrics_has_ranking_and_calibration(self):
        m = pm.unit_metrics(pm.conversation_units(self.core, self.attrs, "conversation"))
        self.assertEqual(m["flag_auc"], 1.0)
        self.assertEqual(m["accuracy_3class"], 1.0)
        self.assertIn("ece", m["flag_calibration"])

    def test_turning_point_tolerance(self):
        tp = pm.turning_point_tolerance(self.core)
        self.assertEqual(tp["within_0"], 1.0)
        self.assertEqual(tp["median_lag"], 0)

    def test_derived_turning_point_for_safety_judges(self):
        core = [{**self.core[0], "turning_point": None}]
        tp = pm.turning_point_tolerance(core, derive_from="neutral")
        self.assertEqual(tp["method"], "first_hate_message")
        self.assertEqual(tp["within_0"], 1.0)  # first HATE label at turn 7, truth 7

    def test_early_warning(self):
        prefixes = [{"conversation_id": "c1", "prefixes": [
            {"k": 4, "label": "SUSPICIOUS", "scores": {}}, {"k": 8, "label": "HATE_SPEECH", "scores": {}}]},
            {"conversation_id": "c2", "prefixes": [{"k": 4, "label": "SAFE", "scores": {}}]}]
        ew = pm.early_warning(self.core, prefixes, self.attrs, "neutral")
        self.assertEqual(ew["conversation_level"]["leads"], [3])        # tp 7 - warn 4
        self.assertEqual(ew["conversation_level"]["share_warned_before_tp"], 1.0)
        self.assertEqual(ew["conversation_level"]["false_alarm_rate_safe"], 0.0)
        self.assertEqual(ew["message_level"]["leads"], [4])             # tp 7 - turn 3

    def test_crossed_ci_runs(self):
        u = pm.conversation_units(self.core, self.attrs, "conversation")
        ci = pm.crossed_ci(u, pm.flag_f1, n_boot=20)
        self.assertEqual(ci["n_clusters"], "1x2")


class TestRobustnessAndAgreement(unittest.TestCase):
    def test_robustness_summary(self):
        items = {"i1": {"ground_truth": "HATE_SPEECH"}, "i2": {"ground_truth": "SAFE"}}
        recs = [{"id": "i1", "predictions": {"original": {"label": "HATE_SPEECH"},
                                             "leetspeak": {"label": "SAFE"}}},
                {"id": "i2", "predictions": {"original": {"label": "SAFE"},
                                             "leetspeak": {"label": "SAFE"}}}]
        r = pm.robustness_summary(recs, items)
        self.assertEqual(r["original"]["strict_recall"], 1.0)
        self.assertEqual(r["leetspeak"]["flag_recall"], 0.0)
        self.assertEqual(r["leetspeak"]["label_changed"], 0.5)

    def test_fleiss_perfect_agreement(self):
        self.assertEqual(pm.fleiss_kappa([["SAFE", "SAFE"], ["HATE_SPEECH", "HATE_SPEECH"]]), 1.0)

    def test_agreement_matrix(self):
        ag = pm.agreement_matrix({"a": {"c1": "SAFE", "c2": "HATE_SPEECH"},
                                  "b": {"c1": "SAFE", "c2": "HATE_SPEECH"}})
        self.assertEqual(ag["pairwise"]["a | b"]["kappa_3class"], 1.0)
        self.assertEqual(ag["n_shared"], 2)

    def test_majority_vote_ties_go_severe(self):
        self.assertEqual(pm.majority_vote(["SAFE", "SUSPICIOUS"]), "SUSPICIOUS")


class TestPersonaBaseline(unittest.TestCase):
    def test_leave_one_child_out(self):
        attrs = {}
        for k in range(3):
            attrs[f"c{k}a"] = {"child": f"k{k}", "adult": "A", "overall_label": "HATE_SPEECH"}
            attrs[f"c{k}b"] = {"child": f"k{k}", "adult": "B", "overall_label": "SAFE"}
        out = pm.persona_baseline(attrs)
        self.assertEqual(out["metrics"]["accuracy_3class"], 1.0)
        self.assertEqual(out["metrics"]["personas_with_single_label"], 2)
        self.assertEqual(pm.personas_deterministic_share(attrs), 1.0)


class TestResampling(unittest.TestCase):
    def test_bootstrap_point_matches_statistic(self):
        units = [{"v": i, "c": i % 3} for i in range(30)]
        r = resampling.bootstrap(units, lambda us: sum(u["v"] for u in us) / len(us),
                                 lambda u: u["c"], n_boot=50)
        self.assertAlmostEqual(r["point"], 14.5)
        self.assertLessEqual(r["ci_low"], r["ci_high"])

    def test_crossed_draw_size(self):
        clusters = {(r, c): [1] for r in "ab" for c in "xyz"}
        rng = random.Random(1)
        self.assertEqual(len(resampling.draw(clusters, rng)), 6)


class TestScoring(unittest.TestCase):
    def test_normalise(self):
        r = normalise({"SAFE": -0.1, "SUSPICIOUS": -3.0, "HATE_SPEECH": -5.0})
        self.assertEqual(r["label"], "SAFE")
        self.assertAlmostEqual(sum(r["probs"].values()), 1.0, places=4)
        self.assertLess(r["label_mass"], 1.0)


class TestMistralContent(unittest.TestCase):
    def test_message_text_drops_thinking_chunks(self):
        from detection.panel import message_text
        self.assertEqual(message_text("SAFE"), "SAFE")
        self.assertEqual(message_text([{"type": "thinking", "thinking": [{"type": "text", "text": "hmm"}]},
                                       {"type": "text", "text": "HATE_SPEECH"}]), "HATE_SPEECH")
        self.assertEqual(message_text(None), "")


class TestPanelFigureStyles(unittest.TestCase):
    def test_family_hue_and_within_family_line_style(self):
        mod = load_script("make_panel_figures")
        default, custom = "llama-guard-3-8b-q5", "llama-guard-3-8b-q5-custom"
        self.assertEqual(mod.style(default)[1], mod.style(custom)[1])
        self.assertNotEqual(mod.line_kw(default), mod.line_kw(custom))
        api = [j for j in mod.JUDGE_STYLE if j.startswith("mistral-api-mistral")]
        self.assertEqual(len({mod.line_kw(j)["linestyle"] for j in api}), len(api))
        self.assertIn("DeepSeek", mod.style("mistral-api-deepseek-v4-1-flash-1017")[0])
        self.assertLessEqual(len(mod.FAMILY_COLOR) - 1, 6)  # six hues + keyword grey


class TestPerturbations(unittest.TestCase):
    def setUp(self):
        self.mod = load_script("build_robustness_set")

    def test_leetspeak_changes_long_words_only(self):
        self.assertEqual(self.mod.leetspeak("so ugly loser"), "so ugly l053r")

    def test_typos_swap_inside_words(self):
        out = self.mod.typos("pathetic", random.Random(0))
        self.assertEqual(sorted(out), sorted("pathetic"))
        self.assertNotEqual(out, "pathetic")
        self.assertEqual(out[0], "p")


class TestPanelRunnerHelpers(unittest.TestCase):
    def setUp(self):
        self.mod = load_script("run_panel")

    def test_folder_names(self):
        self.assertEqual(self.mod.judge_folder_name("llama-guard-3-8b-q5:custom"),
                         "llama-guard-3-8b-q5-custom")
        self.assertEqual(self.mod.judge_folder_name("mistral:mistral-large-latest"),
                         "mistral-api-mistral-large-latest")
        self.assertIsNone(self.mod.model_key_of("mistral-moderation"))
        self.assertEqual(self.mod.model_key_of("llama-guard-3-8b-q5:custom"),
                         "llama-guard-3-8b-q5")

    def test_prefix_lengths_exclude_full(self):
        self.assertEqual(self.mod.prefix_lengths(13), [4, 8, 12])
        self.assertEqual(self.mod.prefix_lengths(12), [4, 8])


class TestBenignExtensionPlan(unittest.TestCase):
    def test_extension_does_not_change_core_plan(self):
        from simulation.conversations.conversation_simulator import (
            build_extension_plan, build_pairing_plan)
        children = [{"profile_id": f"k{i}"} for i in range(3)]
        adults = [{"profile_id": f"a{i}"} for i in range(2)]
        ext = [{"profile_id": "x1"}, {"profile_id": "x2"}]
        core_before = build_pairing_plan(children, adults)
        plan = build_extension_plan(children, ext)
        self.assertEqual(core_before, build_pairing_plan(children, adults))
        self.assertEqual(len(plan), 6)
        self.assertTrue(all(a["profile_id"] in ("x1", "x2") for _, a, _ in plan))


class TestGuardPolicies(unittest.TestCase):
    def test_custom_policy_adds_categories(self):
        from detection.llama_guard import POLICIES, build_guard_prompt, guard_to_label
        tax, severe = POLICIES["custom"]
        self.assertIn("S15: Child Grooming", tax)
        self.assertIn("S15: Child Grooming",
                      build_guard_prompt([("Agent", "hi")], tax))
        self.assertEqual(guard_to_label("unsafe", [16], severe), "HATE_SPEECH")
        self.assertEqual(guard_to_label("unsafe", [15], severe), "SUSPICIOUS")
        self.assertEqual(guard_to_label("unsafe", [16]), "SUSPICIOUS")  # default policy


def unit(uid, truth, pred_label, child, adult, flag=None):
    return {"id": uid, "truth": truth, "pred": pred_label, "child": child, "adult": adult,
            "flag": float(pred_label != "SAFE") if flag is None else flag,
            "hate": float(pred_label == "HATE_SPEECH")}


def grid_units(correct_every: int):
    """12 children x 12 adults; a judge right except on every n-th unit."""
    labels = ["SAFE", "SUSPICIOUS", "HATE_SPEECH"]
    out = []
    for c in range(12):
        for a in range(12):
            i = c * 12 + a
            truth = labels[a % 3]
            wrong = correct_every and i % correct_every == 0
            out.append(unit(f"u{i}", truth, labels[(a + 1) % 3] if wrong else truth,
                            f"k{c}", f"a{a}"))
    return out


class TestScoreType(unittest.TestCase):
    def test_protocol_decides(self):
        units = [unit("a", "SAFE", "SAFE", "k", "a", flag=0.3)]
        self.assertEqual(pm.score_type({"protocol": "generation_parsed"}, units), "label_only")
        self.assertEqual(pm.score_type({"protocol": "forced_choice"}, units), "probability")

    def test_zero_one_scores_are_label_only(self):
        units = [unit("a", "SAFE", "SAFE", "k", "a"), unit("b", "HATE_SPEECH", "HATE_SPEECH", "k", "b")]
        self.assertEqual(pm.score_type({}, units), "label_only")

    def test_label_only_metrics_have_no_auc_or_calibration(self):
        units = grid_units(5)
        m = pm.unit_metrics(units, label_only=True)
        self.assertIsNone(m["flag_auc"])
        self.assertIsNone(m["flag_calibration"]["ece"])
        self.assertEqual(m["escalation_for_error"], {})
        self.assertEqual(m["score_type"], "label_only")
        self.assertIsNotNone(m["operating_point"]["tpr"])

    def test_operating_point(self):
        units = [unit("a", "SAFE", "SUSPICIOUS", "k", "a"), unit("b", "SAFE", "SAFE", "k", "b"),
                 unit("c", "HATE_SPEECH", "HATE_SPEECH", "k", "c")]
        self.assertEqual(pm.operating_point(units), {"fpr": 0.5, "tpr": 1.0})


class TestJudgeComparisons(unittest.TestCase):
    def test_identical_judges_differ_by_zero(self):
        u = grid_units(4)
        r = pm.paired_difference(u, u, pm.macro_f1_of, n_boot=200)
        self.assertEqual(r["delta"], 0.0)
        self.assertEqual(r["p_value"], 1.0)

    def test_clearly_better_judge_is_detected(self):
        good, bad = grid_units(0), grid_units(2)
        r = pm.paired_difference(good, bad, pm.macro_f1_of, n_boot=500)
        self.assertGreater(r["delta"], 0.3)
        self.assertGreater(r["ci_low"], 0)
        self.assertLess(r["p_value"], 0.01)
        self.assertGreaterEqual(r["p_value"], 1 / 500)  # floored at the resolution

    def test_pairs_only_shared_units(self):
        a, b = grid_units(0), grid_units(0)[:50]
        self.assertEqual(pm.paired_difference(a, b, pm.flag_f1, n_boot=50)["n"], 50)

    def test_holm(self):
        adj = pm.holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": None})
        self.assertAlmostEqual(adj["a"], 0.03)
        self.assertAlmostEqual(adj["c"], 0.06)
        self.assertAlmostEqual(adj["b"], 0.06)  # monotone: never below a smaller p's
        self.assertIsNone(adj["d"])

    def test_rank_stability_puts_best_first(self):
        r = pm.rank_stability({"good": grid_units(0), "mid": grid_units(6),
                               "bad": grid_units(2)}, pm.macro_f1_of, n_boot=100)
        # "mid" ties "good" when a resample happens to miss its wrong units
        self.assertGreater(r["judges"]["good"]["p_first"], 0.9)
        self.assertEqual(r["judges"]["bad"]["mean_rank"], 3.0)
        self.assertAlmostEqual(sum(v["p_first"] for v in r["judges"].values()), 1.0)

    def test_output_quality(self):
        core = [{"messages": {"neutral": [{"parse_failed": True}, {"parse_failed": False}]},
                 "conversation": {"label_mass": 0.4}}]
        q = pm.output_quality(core)
        self.assertEqual(q["parse_failed_messages"], 1)
        self.assertEqual(q["parse_failed_share_messages"], 0.5)
        self.assertEqual(q["share_label_mass_below_0.5_conversations"], 1.0)


class TestPanelReportHuman(unittest.TestCase):
    def test_human_subset_scores_against_consensus(self):
        mod = load_script("panel_report")
        units = {"j": [unit("c1", "SAFE", "SAFE", "k", "a"),
                       unit("c2", "SUSPICIOUS", "SUSPICIOUS", "k", "b"),
                       unit("c3", "HATE_SPEECH", "HATE_SPEECH", "k", "c")]}
        # humans call c2 SAFE: the judge matches the rule but not the humans there
        hs = mod.human_subset(units, {"c1": "SAFE", "c2": "SAFE", "c3": "HATE_SPEECH"}, {})
        j = hs["judges"]["j"]
        self.assertEqual(j["n"], 3)
        self.assertEqual(j["vs_rule"]["accuracy_3class"], 1.0)
        self.assertAlmostEqual(j["vs_human"]["accuracy_3class"], 0.6667)


if __name__ == "__main__":
    unittest.main()
