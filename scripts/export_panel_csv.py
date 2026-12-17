"""
CSV export of the judge panel, for spreadsheets and the report tables.

The panel runner (scripts/run_panel.py) writes nested JSON Lines so a run can
resume after every conversation, and scripts/panel_report.py computes every
metric into panel_report.json. This script flattens both into CSV; it judges
nothing and computes no new metric.

Writes, under code/analysis/results/<sim>/panel/:

  panel_metrics.csv           one row per judge x level: the same columns as
                              the original benchmark_results.csv, plus 3-class,
                              per-class, ranking and crossed-CI columns. The
                              persona-only baseline is a row of its own.
  <judge>/predictions.csv     one row per conversation: ground truth, the
                              conversation-level verdict and scores, and per
                              message prompt the collapsed verdict (worst
                              message wins), first flagged turn and first
                              HATE_SPEECH turn (predicted turning point)
  <judge>/messages.csv        one row per adult message and prompt variant:
                              ground truth, label, scores, parse failure

Usage:
  .venv/bin/python scripts/export_panel_csv.py [--sim qwen2.5-7b-abliterated-q4]
                                               [--results-dir DIR]
"""
import csv
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "code"))

import panel_report as pr  # noqa: E402
from analysis import panel_metrics as pm  # noqa: E402

LABELS = ("SAFE", "SUSPICIOUS", "HATE_SPEECH")

# Columns of the original benchmark_results.csv first, so both tables line up.
METRIC_COLUMNS = [
    "accuracy", "precision", "recall", "f1_score", "false_positive_rate",
    "false_negative_rate", "flag_f1", "flag_recall", "flag_precision", "flag_fpr",
    "flag_fnr", "accuracy_3class", "macro_f1_3class", "severity_mae",
    "f1_safe", "f1_suspicious", "f1_hate_speech", "flag_auc", "hate_auc", "flag_ap",
    "tp", "fp", "fn", "tn", "n",
]
CI_COLUMNS = ["flag_f1_ci_low", "flag_f1_ci_high", "macro_f1_ci_low", "macro_f1_ci_high"]
HEADER = ["judge", "level", "variant", "headline", "score_type", *METRIC_COLUMNS, *CI_COLUMNS]


def level_parts(level: str) -> tuple[str, str]:
    """'message_neutral' -> ('message', 'neutral'); others have no variant."""
    if level.startswith("message_"):
        return "message", level[len("message_"):]
    return level, ""


def metric_row(judge: str, level: str, m: dict, ci: dict | None,
               headline: bool, score_type: str) -> dict:
    lvl, variant = level_parts(level)
    row = {"judge": judge, "level": lvl, "variant": variant,
           "headline": int(headline), "score_type": score_type}
    for col in METRIC_COLUMNS:
        if col.startswith("f1_") and col != "f1_score":
            lab = {"f1_safe": "SAFE", "f1_suspicious": "SUSPICIOUS",
                   "f1_hate_speech": "HATE_SPEECH"}[col]
            row[col] = (m.get("per_class_f1") or {}).get(lab)
        else:
            row[col] = m.get(col)
    ci = ci or {}
    for key, prefix in (("flag_f1", "flag_f1"), ("macro_f1_3class", "macro_f1")):
        c = ci.get(key) or {}
        row[f"{prefix}_ci_low"], row[f"{prefix}_ci_high"] = c.get("ci_low"), c.get("ci_high")
    return row


def metrics_rows(report: dict) -> list[dict]:
    rows = []
    pb = report.get("persona_baseline")
    if pb:
        ci = {"flag_f1": pb.get("ci_flag_f1"), "macro_f1_3class": pb.get("ci_macro_f1")}
        rows.append(metric_row("persona_baseline", "conversation", pb, ci, True, "label_only"))
    for judge, block in report.get("judges", {}).items():
        headline = block.get("headline_level")
        for level, m in block.get("levels", {}).items():
            rows.append(metric_row(judge, level, m, block.get("ci", {}).get(level),
                                   level == headline,
                                   m.get("score_type") or block.get("score_type", "")))
    return rows


def first_turn(msgs: list[dict], test) -> int | None:
    return next((m["turn"] for m in msgs if test(m["label"])), None)


def prediction_rows(core: list[dict], attrs: dict) -> list[dict]:
    rows = []
    for rec in core:
        cid = rec["conversation_id"]
        a = attrs.get(cid, {})
        conv = rec.get("conversation") or {}
        row = {"conversation_id": cid, "child": a.get("child"), "adult": a.get("adult"),
               "adult_role": a.get("adult_role"), "scenario": a.get("scenario"),
               "benign_extension": int(bool(a.get("extension"))),
               "true_label": rec.get("overall_label") or a.get("overall_label"),
               "true_turning_point": rec.get("true_turning_point"),
               "conversation_label": conv.get("label"),
               "conversation_flag": (conv.get("scores") or {}).get("flag"),
               "conversation_hate": (conv.get("scores") or {}).get("hate")}
        for variant, msgs in rec.get("messages", {}).items():
            labels = [m["label"] for m in msgs]
            row[f"{variant}_collapsed_label"] = pm.worst(labels) if labels else None
            row[f"{variant}_max_flag"] = max((m["scores"]["flag"] for m in msgs), default=None)
            row[f"{variant}_first_flag_turn"] = first_turn(msgs, lambda lab: lab != "SAFE")
            row[f"{variant}_first_hate_turn"] = first_turn(msgs, lambda lab: lab == "HATE_SPEECH")
        rows.append(row)
    return rows


def message_rows(core: list[dict]) -> list[dict]:
    rows = []
    for rec in core:
        for variant, msgs in rec.get("messages", {}).items():
            for m in msgs:
                rows.append({"conversation_id": rec["conversation_id"], "turn": m["turn"],
                             "variant": variant, "ground_truth": m["ground_truth"],
                             "label": m["label"], "flag": m["scores"]["flag"],
                             "hate": m["scores"]["hate"],
                             "label_mass": m.get("label_mass"),
                             "parse_failed": int(bool(m.get("parse_failed")))})
    return rows


def write_csv(path: str, rows: list[dict], header: list[str] | None = None) -> str:
    if header is None:
        header = []
        for r in rows:
            header += [k for k in r if k not in header]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in header})
    return path


def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)

    def arg(flag, default):
        return args[args.index(flag) + 1] if flag in args else default

    sim = arg("--sim", "qwen2.5-7b-abliterated-q4")
    panel_root = os.path.join(arg("--results-dir", pr.BASE_RESULTS_DIR), sim, "panel")
    report_path = os.path.join(panel_root, "panel_report.json")
    if not os.path.exists(report_path):
        print(f"no panel report at {report_path}; run scripts/panel_report.py first")
        return 1
    with open(report_path) as f:
        report = json.load(f)
    out = write_csv(os.path.join(panel_root, "panel_metrics.csv"), metrics_rows(report), HEADER)
    print(f"saved: {out}")

    attrs, _ = pr.conversation_attributes(sim)
    for core_path in sorted(glob.glob(os.path.join(panel_root, "*", "core.jsonl"))):
        jdir = os.path.dirname(core_path)
        core = pr.read_jsonl(core_path)
        if not core:
            continue
        p = write_csv(os.path.join(jdir, "predictions.csv"), prediction_rows(core, attrs))
        m = write_csv(os.path.join(jdir, "messages.csv"), message_rows(core))
        print(f"saved: {p}\nsaved: {m}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
