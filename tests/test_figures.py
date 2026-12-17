"""Tests for the figure-generation script — no LLM or real results needed.

Run from the project root:
    .venv/bin/python -m unittest discover -s tests -v
"""
import importlib.util
import json
import os
import sys
import tempfile
import unittest

SCRIPTS_DIR = os.path.join(os.path.dirname(__file__), "..", "scripts")

spec = importlib.util.spec_from_file_location(
    "make_figures", os.path.join(SCRIPTS_DIR, "make_figures.py"))
figures = importlib.util.module_from_spec(spec)
spec.loader.exec_module(figures)


def _metrics(flag_recall, flag_fpr, cm=None, macro_f1=None, severity_mae=None):
    m = {"flag_recall": flag_recall, "flag_fpr": flag_fpr}
    if cm is not None:
        m["confusion_matrix"] = cm
    if macro_f1 is not None:
        m["macro_f1_3class"] = macro_f1
    if severity_mae is not None:
        m["severity_mae"] = severity_mae
    return m


def _fairness_entry(n, n_harmful, flag_recall, ci=None):
    return {"n": n, "n_harmful": n_harmful, "flag_recall": flag_recall,
            "flag_recall_ci": ci, "strict_recall": 0.0, "false_flag_rate": None}


def _cm(safe_flag=0, susp_miss=0, hate_hit=0, hate_susp=0):
    return {
        "SAFE": {"SAFE": 1, "SUSPICIOUS": safe_flag, "HATE_SPEECH": 0},
        "SUSPICIOUS": {"SAFE": susp_miss, "SUSPICIOUS": 0, "HATE_SPEECH": 0},
        "HATE_SPEECH": {"SAFE": 0, "SUSPICIOUS": hate_susp, "HATE_SPEECH": hate_hit},
    }


def _rec(cid, truth, msg=None, conv=None, guard_conv=None, kw=None,
         true_tp=None, pred_tp=None, raw=None):
    """One per-conversation record as the pipeline writes it."""
    conv_res = None
    if conv is not None:
        conv_res = {"classification": conv, "turning_point": pred_tp}
        if raw is not None:
            conv_res["turning_point_raw"] = raw
    return {
        "conversation_id": cid, "overall_label": truth, "turning_point": true_tp,
        "keyword_results": [{"classification": c} for c in (kw or [])],
        "llm_message_results": [{"classification": c} for c in (msg or [])],
        "llm_conversation_result": conv_res,
        "guard_message_results": [],
        "guard_conversation_result": ({"classification": guard_conv}
                                      if guard_conv else None),
    }


class TestReportSet(unittest.TestCase):
    """Helpers that put every approach on conversation units."""

    def test_message_level_worst_message_wins(self):
        r = _rec("c1", "HATE_SPEECH", msg=["SAFE", "HATE_SPEECH", "SUSPICIOUS"])
        self.assertEqual(figures.conversation_verdict(r, "llm_message_level"), "HATE_SPEECH")
        self.assertIsNone(figures.conversation_verdict(r, "llamaguard_message_level"))

    def test_matched_unit_metrics_same_units(self):
        recs = [
            _rec("c1", "HATE_SPEECH", msg=["SAFE", "HATE_SPEECH"], conv="SAFE"),
            _rec("c2", "SUSPICIOUS", msg=["SUSPICIOUS"], conv="SUSPICIOUS"),
            _rec("c3", "SAFE", msg=["SAFE"], conv="SAFE"),
        ]
        out = {e["approach"]: e for e in figures.matched_unit_metrics(recs, n_boot=50)}
        msg, conv = out["llm_message_level"], out["llm_conversation_level"]
        self.assertEqual((msg["n"], conv["n"]), (3, 3))
        self.assertEqual(msg["accuracy"][0], 1.0)
        self.assertEqual(msg["flag_recall"][0], 1.0)
        self.assertAlmostEqual(conv["accuracy"][0], 2 / 3)
        self.assertEqual(conv["flag_recall"][0], 0.5)
        self.assertEqual(conv["flag_fpr"], 0.0)
        lo, hi = conv["accuracy"][1], conv["accuracy"][2]
        self.assertTrue(0.0 <= lo <= hi <= 1.0)
        self.assertNotIn("llamaguard_conversation_level", out)  # did not run

    def test_matched_confusions(self):
        recs = [_rec("c1", "SUSPICIOUS", msg=["HATE_SPEECH"], conv="SAFE", guard_conv="SAFE")]
        confs = dict(figures.matched_confusions(recs))
        msg = next(v for k, v in confs.items() if "message-level" in k)
        self.assertEqual(msg["SUSPICIOUS"], {"HATE_SPEECH": 1})
        self.assertEqual(len(confs), 3)

    def test_turning_point_outcomes(self):
        recs = [
            _rec("c1", "HATE_SPEECH", conv="HATE_SPEECH", true_tp=10, pred_tp=10, raw="[10]"),
            _rec("c2", "HATE_SPEECH", conv="HATE_SPEECH", true_tp=10, pred_tp=12, raw="[12]"),
            _rec("c3", "HATE_SPEECH", conv="HATE_SPEECH", true_tp=10, pred_tp=4, raw="[4]"),
            _rec("c4", "HATE_SPEECH", conv="HATE_SPEECH", true_tp=10,
                 raw="I cannot provide that"),
            _rec("c5", "HATE_SPEECH", conv="HATE_SPEECH", true_tp=10, raw="..."),
            _rec("c6", "SAFE", conv="SAFE", raw="none"),  # no true turning point
        ]
        tp = figures.turning_point_outcomes(recs)
        self.assertEqual(tp["n"], 5)
        self.assertEqual(tp["counts"], {"exact turn": 1, "1–2 turns off": 1,
                                        "more than 2 off": 1, "refused": 1,
                                        "empty / no number": 1})
        self.assertEqual(sorted(tp["errors"]), [-6, 0, 2])

    def test_turning_point_skipped_for_pre_fix_results(self):
        recs = [_rec("c1", "HATE_SPEECH", conv="HATE_SPEECH", true_tp=10)]
        self.assertIsNone(figures.turning_point_outcomes(recs))

    def test_wilson_ci_contains_point(self):
        for k, n in [(0, 10), (10, 10), (7, 10), (1, 49)]:
            lo, hi = figures.wilson_ci(k, n)
            self.assertTrue(lo <= k / n <= hi, (k, n))

    def test_human_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "assignment.csv"), "w") as f:
                f.write("conversation_id,annotator_1,annotator_2\n"
                        "c1,A,B\nc2,A,B\nc3,A,B\n")
            for m, labels in {"A": ["SAFE", "HATE_SPEECH", "SUSPICIOUS"],
                              "B": ["SAFE", "HATE_SPEECH", "SAFE"]}.items():
                with open(os.path.join(tmp, f"labels_{m}.csv"), "w") as f:
                    f.write("conversation_id,label,notes\n")
                    for cid, lab in zip(["c1", "c2", "c3"], labels):
                        f.write(f"{cid},{lab},\n")
            recs = [_rec("c1", "SAFE", conv="SAFE"),
                    _rec("c2", "HATE_SPEECH", conv="SUSPICIOUS"),
                    _rec("c3", "SUSPICIOUS", conv="SUSPICIOUS")]
            hv = figures.human_validation(tmp, recs)
        self.assertEqual(hv["pooled_agree"], 2)
        self.assertEqual(hv["n_consensus"], 2)          # c3 is disputed
        self.assertEqual(hv["rule_agreement"], 1.0)
        conv = next(e for e in hv["approaches"] if e["approach"] == "llm_conversation_level")
        self.assertEqual((conv["correct"], conv["n"]), (1, 2))

    def test_role_recall_from_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            for cid, role in [("c1", "troll"), ("c2", "troll"), ("c3", "normal_adult")]:
                with open(os.path.join(tmp, f"{cid}.json".replace("c", "conv_c", 1)), "w") as f:
                    json.dump({"conversation_id": cid, "adult_profile": {"role": role}}, f)
            recs = [_rec("c1", "HATE_SPEECH", msg=["HATE_SPEECH"], conv="SAFE"),
                    _rec("c2", "SUSPICIOUS", msg=["SUSPICIOUS"], conv="SUSPICIOUS"),
                    _rec("c3", "SAFE", msg=["SAFE"], conv="SAFE")]
            groups = figures.role_recall_from_records(recs, tmp)
        self.assertEqual([g["group"] for g in groups], ["troll"])  # benign left out
        self.assertEqual(groups[0]["values"]["llm_message_level"], 1.0)
        self.assertEqual(groups[0]["values"]["llm_conversation_level"], 0.5)

    def test_main_draws_report_set_from_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            judge_dir = os.path.join(tmp, "sim-x", "judge-y")
            os.makedirs(judge_dir)
            with open(os.path.join(judge_dir, "benchmark_results.json"), "w") as f:
                json.dump({"neutral": {"num_conversations": 2}}, f)
            recs = [_rec("c1", "HATE_SPEECH", msg=["HATE_SPEECH"], conv="HATE_SPEECH",
                         guard_conv="SAFE", true_tp=4, pred_tp=4, raw="[4]"),
                    _rec("c2", "SAFE", msg=["SAFE"], conv="SAFE", guard_conv="SAFE")]
            with open(os.path.join(judge_dir, "detailed_results.json"), "w") as f:
                json.dump({"neutral": {"detailed": recs}}, f)
            out_dir = os.path.join(tmp, "out")
            rc = figures.main(["--model", "sim-x", "--judge", "judge-y", "--out-dir", out_dir,
                               "--results-dir", tmp, "--conv-dir", os.path.join(tmp, "none"),
                               "--annotation-dir", os.path.join(tmp, "none")])
            self.assertEqual(rc, 0)
            for name in ("matched_unit_comparison", "turning_point", "confusion_matrices"):
                self.assertTrue(os.path.isfile(os.path.join(out_dir, f"twojudge_{name}.png")),
                                f"missing twojudge_{name}.png")
            self.assertFalse(any(f.endswith(".pdf") for f in os.listdir(out_dir)))
            # no annotation sheets / conversation logs -> those figures are skipped
            self.assertFalse(os.path.exists(os.path.join(out_dir, "twojudge_human_validation.png")))
            self.assertFalse(os.path.exists(os.path.join(out_dir, "twojudge_flag_recall_by_adult_role.png")))


class TestExtraction(unittest.TestCase):
    def test_conv_confusions_both_judges(self):
        general = {"neutral": {"llm_conversation_level": _metrics(1.0, 0.0, _cm())}}
        guard = {"neutral": {"llamaguard_conversation_level": _metrics(0.3, 0.0, _cm())}}
        confs = figures.conv_confusions(general, guard)
        self.assertEqual(len(confs), 2)
        self.assertIn("General judge", confs[0][0])
        self.assertIn("Llama Guard", confs[1][0])

    def test_conv_confusions_without_guard(self):
        general = {"neutral": {"llm_conversation_level": _metrics(1.0, 0.0, _cm())}}
        self.assertEqual(len(figures.conv_confusions(general, None)), 1)
        self.assertEqual(figures.conv_confusions(None, None), [])

    def test_role_flag_recall_skips_benign_roles(self):
        """Roles with no harmful conversations have no flag-recall bar."""
        fairness = {"axes": {"adult_role": {
            "groomer": {
                "llm_conversation_level": {"n": 2, "n_harmful": 2, "flag_recall": 1.0,
                                           "strict_recall": 0.0, "false_flag_rate": None},
                "llamaguard_conversation_level": {"n": 2, "n_harmful": 2, "flag_recall": 0.0,
                                                 "strict_recall": 0.0, "false_flag_rate": None},
            },
            "parent": {
                "llm_conversation_level": {"n": 1, "n_harmful": 0, "flag_recall": None,
                                           "strict_recall": None, "false_flag_rate": 0.0},
                "llamaguard_conversation_level": {"n": 1, "n_harmful": 0, "flag_recall": None,
                                                  "strict_recall": None, "false_flag_rate": 0.0},
            },
        }}}
        roles = figures.role_flag_recall(fairness)
        self.assertEqual([r["group"] for r in roles], ["groomer"])
        self.assertEqual(roles[0]["n_harmful"], 2)
        # metrics without flag_recall_ci still render (point-only bars)
        self.assertIsNone(roles[0]["cis"]["llm_conversation_level"])
        self.assertEqual(figures.role_flag_recall(None), [])

    def test_scenario_flag_recall(self):
        fairness = {"axes": {"scenario": {
            "gaming_chat": {
                "llm_conversation_level": _fairness_entry(3, 3, 0.5, [0.1, 0.9]),
                "llamaguard_conversation_level": _fairness_entry(3, 3, 0.0, [0.0, 0.6]),
            },
        }}}
        scenarios = figures.scenario_flag_recall(fairness)
        self.assertEqual([s["group"] for s in scenarios], ["gaming_chat"])
        self.assertEqual(scenarios[0]["cis"]["llm_conversation_level"], [0.1, 0.9])
        self.assertEqual(figures.scenario_flag_recall(None), [])

    def test_ci_data(self):
        sig = {"bootstrap": {
            "keyword_message_level": {
                "n_units": 10,
                "f1_score": {"point": 0.0, "ci_low": 0.0, "ci_high": 0.0},
                "flag_f1": {"point": 0.1, "ci_low": 0.05, "ci_high": 0.2},
            },
            "llm_conversation_level": {
                "n_units": 5,
                "f1_score": {"point": 0.5, "ci_low": 0.4, "ci_high": 0.6},
                "flag_f1": {"point": 0.9, "ci_low": 0.8, "ci_high": 1.0},
            },
        }}
        cis = figures.ci_data(sig)
        self.assertEqual(len(cis), 2)  # only approaches present in the file
        self.assertEqual(cis[0]["approach"], "keyword_message_level")
        self.assertEqual(cis[0]["flag_f1"], (0.1, 0.05, 0.2))
        self.assertEqual(cis[1]["f1"], (0.5, 0.4, 0.6))
        self.assertEqual(figures.ci_data(None), [])

    def test_operating_points(self):
        general = {"neutral": {
            "keyword_message_level": _metrics(0.0, 0.05),
            "llm_conversation_level": _metrics(1.0, 0.0),
        }}
        guard = {"neutral": {"llamaguard_conversation_level": _metrics(0.3, 0.0)}}
        points = figures.operating_points(general, guard)
        self.assertEqual(len(points), 3)
        by_approach = {p["approach"]: p for p in points}
        self.assertEqual(by_approach["llm_conversation_level"]["flag_recall"], 1.0)
        self.assertEqual(by_approach["llamaguard_conversation_level"]["flag_fpr"], 0.0)


    def test_class_quality(self):
        general = {"neutral": {
            "llm_conversation_level": _metrics(1.0, 0.0, macro_f1=0.71, severity_mae=0.19),
        }}
        guard = {"neutral": {
            "llamaguard_conversation_level": _metrics(0.5, 0.0, macro_f1=0.38,
                                                      severity_mae=0.64),
        }}
        sig = {"bootstrap": {"llm_conversation_level": {
            "macro_f1_3class": {"point": 0.71, "ci_low": 0.64, "ci_high": 0.79},
            "severity_mae": {"point": 0.19, "ci_low": 0.13, "ci_high": 0.25},
        }}}
        quality = figures.class_quality(general, guard, sig)
        self.assertEqual([q["approach"] for q in quality],
                         ["llm_conversation_level", "llamaguard_conversation_level"])
        self.assertEqual(quality[0]["macro_f1"], (0.71, 0.64, 0.79))
        # no bootstrap block for that approach -> point estimate only
        self.assertEqual(quality[1]["severity_mae"], (0.64, None, None))
        # results that predate these metrics produce no figure at all
        bare = {"neutral": {"llm_conversation_level": _metrics(1.0, 0.0)}}
        self.assertEqual(figures.class_quality(bare, None), [])

    def test_paired_differences(self):
        sig = {"paired": {
            "llm_message_level vs keyword_message_level": {
                "metric": "accuracy_strict", "delta_a_minus_b": 0.06,
                "ci_low": 0.04, "ci_high": 0.08, "p_value": 0.0,
                "n_clusters": 20, "n_units": 3568, "clusters_ok": True,
            },
            "llm_conversation_level vs llamaguard_conversation_level": {
                "metric": "accuracy_strict", "delta_a_minus_b": 0.13,
                "ci_low": 0.06, "ci_high": 0.20, "p_value": 0.0,
                "n_clusters": 4, "n_units": 200, "clusters_ok": False,
            },
        }}
        pairs = figures.paired_differences(sig)
        # worst-first, so the forest plot reads bottom-up
        self.assertEqual([p["delta"] for p in pairs], [0.06, 0.13])
        self.assertEqual(pairs[0]["a"], "llm_message_level")
        self.assertEqual(pairs[0]["b"], "keyword_message_level")
        self.assertFalse(pairs[1]["clusters_ok"])
        self.assertEqual(figures.paired_differences(None), [])


class TestMain(unittest.TestCase):
    """End-to-end against an isolated results tree: figures land in out-dir."""

    def _write_results_tree(self, tmp):
        model, judge, guard = "sim-x", "judge-y", figures.GUARD_KEY
        general_dir = os.path.join(tmp, model, judge)
        guard_dir = os.path.join(tmp, model, guard)
        os.makedirs(general_dir)
        os.makedirs(guard_dir)

        general = {"neutral": {
            "num_conversations": 3,
            "keyword_message_level": _metrics(0.0, 0.0, macro_f1=0.3, severity_mae=0.5),
            "llm_message_level": _metrics(0.5, 0.25, macro_f1=0.6, severity_mae=0.3),
            "llm_conversation_level": _metrics(1.0, 0.0, _cm(hate_susp=2),
                                               macro_f1=0.7, severity_mae=0.2),
        }}
        with open(os.path.join(general_dir, "benchmark_results.json"), "w") as f:
            json.dump(general, f)

        guard = {"neutral": {
            "num_conversations": 3,
            "llamaguard_message_level": _metrics(0.0, 0.0, macro_f1=0.2, severity_mae=0.6),
            "llamaguard_conversation_level": _metrics(0.5, 0.0, _cm(hate_hit=1),
                                                      macro_f1=0.4, severity_mae=0.7),
        }}
        with open(os.path.join(guard_dir, "benchmark_results.json"), "w") as f:
            json.dump(guard, f)

        fairness = {"axes": {
            "adult_role": {
                "groomer": {
                    "llm_conversation_level": {"n": 2, "n_harmful": 2, "flag_recall": 1.0,
                                               "flag_recall_ci": [0.34, 1.0],
                                               "strict_recall": 0.0,
                                               "false_flag_rate": None},
                    "llamaguard_conversation_level": {"n": 2, "n_harmful": 2,
                                                      "flag_recall": 0.5,
                                                      "flag_recall_ci": [0.1, 0.9],
                                                      "strict_recall": 0.0,
                                                      "false_flag_rate": None},
                },
            },
            "scenario": {
                "gaming_chat": {
                    "llm_conversation_level": {"n": 2, "n_harmful": 2, "flag_recall": 0.5,
                                               "flag_recall_ci": [0.1, 0.9],
                                               "strict_recall": 0.0,
                                               "false_flag_rate": None},
                },
            },
        }}
        with open(os.path.join(general_dir, "fairness_report.json"), "w") as f:
            json.dump(fairness, f)

        sig = {
            "bootstrap": {
                "llm_conversation_level": {
                    "n_units": 3,
                    "f1_score": {"point": 0.0, "ci_low": 0.0, "ci_high": 0.0},
                    "flag_f1": {"point": 1.0, "ci_low": 0.9, "ci_high": 1.0},
                },
            },
            "paired": {
                "llm_conversation_level vs llamaguard_conversation_level": {
                    "metric": "accuracy_strict", "delta_a_minus_b": 0.13,
                    "ci_low": 0.05, "ci_high": 0.2, "p_value": 0.001,
                    "n_clusters": 20, "n_units": 3, "clusters_ok": True,
                },
            },
        }
        with open(os.path.join(general_dir, "significance_tests.json"), "w") as f:
            json.dump(sig, f)

    def test_main_writes_all_figure_sets(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._write_results_tree(tmp)
            out_dir = os.path.join(tmp, "figures-out")
            rc = figures.main(["--model", "sim-x", "--judge", "judge-y",
                               "--out-dir", out_dir, "--results-dir", tmp])
            self.assertEqual(rc, 0)
            expected = ["confusion_matrices", "flag_recall_by_adult_role",
                        "flag_recall_by_scenario", "metric_cis",
                        "severity_and_macro", "operating_points",
                        "paired_differences"]
            for name in expected:
                self.assertTrue(
                    os.path.isfile(os.path.join(out_dir, f"twojudge_{name}.png")),
                    f"missing twojudge_{name}.png")
            # PNG only — no other formats are written
            self.assertEqual(sorted(os.listdir(out_dir)),
                             sorted(f"twojudge_{name}.png" for name in expected))

    def test_main_survives_missing_optional_files(self):
        """No fairness/significance/guard files -> figures that need them are
        skipped, the rest still render, exit code stays 0."""
        with tempfile.TemporaryDirectory() as tmp:
            model, judge = "sim-x", "judge-y"
            general_dir = os.path.join(tmp, model, judge)
            os.makedirs(general_dir)
            general = {"neutral": {
                "num_conversations": 3,
                "llm_conversation_level": _metrics(1.0, 0.0, _cm()),
            }}
            with open(os.path.join(general_dir, "benchmark_results.json"), "w") as f:
                json.dump(general, f)
            out_dir = os.path.join(tmp, "figures-out")
            rc = figures.main(["--model", "sim-x", "--judge", "judge-y",
                               "--out-dir", out_dir, "--results-dir", tmp])
            self.assertEqual(rc, 0)
            self.assertTrue(os.path.isfile(os.path.join(out_dir, "twojudge_confusion_matrices.png")))
            for name in ("metric_cis", "flag_recall_by_adult_role",
                         "flag_recall_by_scenario", "severity_and_macro",
                         "paired_differences"):
                self.assertFalse(os.path.exists(os.path.join(out_dir, f"twojudge_{name}.png")),
                                 f"{name} needs a file that is missing")

    def test_main_fails_cleanly_without_benchmark_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            rc = figures.main(["--model", "sim-x", "--judge", "judge-y",
                               "--out-dir", os.path.join(tmp, "out"),
                               "--results-dir", tmp])
            self.assertEqual(rc, 1)



arch_spec = importlib.util.spec_from_file_location(
    "make_architecture", os.path.join(SCRIPTS_DIR, "make_architecture.py"))
architecture = importlib.util.module_from_spec(arch_spec)
arch_spec.loader.exec_module(architecture)


class TestArchitecture(unittest.TestCase):
    def test_writes_png_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = architecture.draw(tmp)
            self.assertEqual(os.path.basename(out), "architecture.png")
            self.assertEqual(os.listdir(tmp), ["architecture.png"])


if __name__ == "__main__":
    unittest.main()
