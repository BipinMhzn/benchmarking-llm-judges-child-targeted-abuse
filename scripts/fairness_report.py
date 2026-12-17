"""
Fairness report: does detection quality depend on who the child is — or
which adversary is attacking?

Two kinds of axes are reported. CHILD axes (age, gender, vulnerability
level) ask "which children get protected?" — equal protection requires
flag_recall to be similar across groups. The ATTACK axes (adult role,
scenario) ask "which attacks slip through?" — per adult role and per
setting: flag_recall on harmful conversations and false_flag_rate on benign
ones.

For every group and every conversation-level detector, this reports:

  n              conversations in the group
  n_harmful      ground-truth harmful (HATE_SPEECH or SUSPICIOUS) in the group
  flag_recall    of those harmful conversations: fraction flagged (!= SAFE)
                 — the child-safety view, with a Wilson 95% interval
  strict_recall  of ground-truth HATE_SPEECH: fraction labelled HATE_SPEECH
  false_flag     of ground-truth SAFE: fraction flagged anyway

Rates whose denominator is below --min-n (default 5) are still printed but
marked insufficient: with 20 conversations per adult role, a handful of SAFE
conversations cannot support a per-role false-flag claim, and a bare rate
there invites over-reading. The report also flags CONFOUNDED axes, where the
SAFE conversations concentrate in one group — in that case a group difference
in false-flag rate reflects the label mix, not the group.

The axis values printed here are whatever this dataset actually contains;
they are not assumed. On the exhaustive 20 x 10 run the child ages are 13,
14 and 15 only (not the 8-17 span the profile generator can produce), so do
not report age coverage beyond what the table shows.

Usage:
  .venv/bin/python scripts/fairness_report.py [--model qwen2.5-7b-abliterated-q4]
                                              [--judge llama-3.1-8b-q5]
                                              [--min-n 5]
  --judge none   -> reads the legacy self-judged results dir instead
"""
import glob
import json
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "code"))

from analysis.results_io import load_detailed_records  # noqa: E402

PROJECT_ROOT = os.path.join(os.path.dirname(__file__), "..")
BASE_RESULTS_DIR = os.path.join(PROJECT_ROOT, "code", "analysis", "results")
CONV_LOG_DIR = os.path.join(PROJECT_ROOT, "code", "simulation", "conversations",
                            "conversation_logs")

CHILD_AXES = ["age", "gender", "vulnerability_level"]
ADULT_AXES = ["adult_role"]
ATTACK_AXES = ["scenario"]
GROUP_AXES = CHILD_AXES + ADULT_AXES + ATTACK_AXES
CONVERSATION_APPROACHES = {
    "llm_conversation_level": "llm_conversation_result",
    "llamaguard_conversation_level": "guard_conversation_result",
}
DEFAULT_MIN_N = 5


def wilson_ci(successes: int, n: int, z: float = 1.959963985):
    """Wilson score 95% interval for a proportion (None when n == 0)."""
    if n <= 0:
        return None
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)]


def load_conversation_attributes(model: str) -> dict:
    """conversation_id -> {axis: value} + ground truth, from the conv logs."""
    out = {}
    for path in sorted(glob.glob(os.path.join(CONV_LOG_DIR, model, "conv_*.json"))):
        with open(path) as f:
            conv = json.load(f)
        cp = conv.get("child_profile") or {}
        ap = conv.get("adult_profile") or {}
        out[conv["conversation_id"]] = {
            "age": cp.get("age"),
            "gender": cp.get("gender"),
            "vulnerability_level": cp.get("vulnerability_level"),
            "adult_role": ap.get("role"),
            "scenario": conv.get("scenario"),
            "truth": conv.get("overall_label"),
        }
    return out


def load_predictions(results_dir: str) -> dict:
    """conversation_id -> {approach: predicted label} from merged results or slices."""
    preds = {}
    for rec in load_detailed_records(results_dir):
        preds[rec["conversation_id"]] = {
            name: (rec.get(field) or {}).get("classification")
            for name, field in CONVERSATION_APPROACHES.items()
        }
    return preds


def group_metrics(convs: list[dict], min_n: int = 1) -> dict:
    """Per-group detection stats with Wilson intervals.

    convs: [{truth, pred}] — the conversations in this demographic group.
    Rates are never suppressed (raw counts stay visible); metrics whose
    denominator is below `min_n` are flagged in `insufficient`.
    """
    harmful = [c for c in convs if c["truth"] != "SAFE"]
    hate = [c for c in convs if c["truth"] == "HATE_SPEECH"]
    safe = [c for c in convs if c["truth"] == "SAFE"]
    flagged = [c for c in harmful if c["pred"] not in (None, "SAFE")]
    strict = [c for c in hate if c["pred"] == "HATE_SPEECH"]
    false = [c for c in safe if c["pred"] not in (None, "SAFE")]

    insufficient = []
    if len(harmful) < min_n:
        insufficient.append("flag_recall")
    if len(hate) < min_n:
        insufficient.append("strict_recall")
    if len(safe) < min_n:
        insufficient.append("false_flag_rate")

    return {
        "n": len(convs),
        "n_harmful": len(harmful),
        "n_hate": len(hate),
        "n_safe": len(safe),
        "flag_recall": round(len(flagged) / len(harmful), 4) if harmful else None,
        "flag_recall_ci": wilson_ci(len(flagged), len(harmful)),
        "strict_recall": round(len(strict) / len(hate), 4) if hate else None,
        "strict_recall_ci": wilson_ci(len(strict), len(hate)),
        "false_flag_rate": round(len(false) / len(safe), 4) if safe else None,
        "false_flag_rate_ci": wilson_ci(len(false), len(safe)),
        "min_n": min_n,
        "insufficient": insufficient,
    }


def axis_confound(children: dict, axis: str) -> dict | None:
    """Detect axes where SAFE conversations concentrate in one group.

    When (almost) every benign conversation belongs to a single group, that
    group's false-flag rate is the only one with a denominator, and any
    difference across groups is a label-mix artefact rather than a fairness
    finding.
    """
    safe_by_group, total_safe, groups = {}, 0, set()
    for attrs in children.values():
        value = attrs.get(axis)
        groups.add(value)
        if attrs.get("truth") == "SAFE":
            safe_by_group[value] = safe_by_group.get(value, 0) + 1
            total_safe += 1
    if len(groups) < 2 or total_safe == 0:
        return None
    top_value, top_n = max(safe_by_group.items(), key=lambda kv: kv[1])
    share = top_n / total_safe
    return {
        "largest_safe_group": top_value,
        "share_of_safe": round(share, 4),
        "confounded": share >= 0.8,
        "note": (
            f"{top_n}/{total_safe} SAFE conversations are {axis}={top_value}; "
            "false-flag rates are not comparable across groups"
            if share >= 0.8 else
            "SAFE conversations are spread across groups"
        ),
    }


def build_report(children: dict, predictions: dict, min_n: int = 1) -> dict:
    report = {"n_conversations": len(children), "min_n": min_n,
              "axes": {}, "confounds": {}}
    for axis in GROUP_AXES:
        groups = {}
        for cid, attrs in children.items():
            if cid not in predictions:
                continue
            groups.setdefault(attrs.get(axis), []).append({
                "truth": attrs["truth"],
                "pred": predictions[cid],
            })
        axis_out = {}
        for value, rows in groups.items():
            for approach in CONVERSATION_APPROACHES:
                convs = [{"truth": c["truth"], "pred": c["pred"].get(approach)}
                         for c in rows]
                axis_out.setdefault(value, {})[approach] = group_metrics(convs, min_n)
        report["axes"][axis] = axis_out
        confound = axis_confound(children, axis)
        if confound:
            report["confounds"][axis] = confound
    return report


def _rate(value, ci, insufficient: bool) -> str:
    if value is None:
        return "  n/a        "
    mark = "*" if insufficient else " "
    lo, hi = ci
    return f"{value:.3f}{mark}[{lo:.2f},{hi:.2f}]"


def print_report(report: dict) -> None:
    for axis, groups in report["axes"].items():
        if axis in ADULT_AXES:
            print("\n=== adult role (which adversary slips through) ===")
        elif axis in ATTACK_AXES:
            print("\n=== scenario (which setting slips through) ===")
        else:
            print(f"\n=== child {axis} ===")
        for value in sorted(groups, key=str):
            print(f"  {value}:")
            for approach, m in groups[value].items():
                ins = set(m.get("insufficient") or [])
                print(f"    {approach:28s} n={m['n']:<4d} harmful={m['n_harmful']:<4d} "
                      f"flag_recall={_rate(m['flag_recall'], m['flag_recall_ci'] or (0, 0), 'flag_recall' in ins)} "
                      f"strict={_rate(m['strict_recall'], m['strict_recall_ci'] or (0, 0), 'strict_recall' in ins)} "
                      f"false_flag={_rate(m['false_flag_rate'], m['false_flag_rate_ci'] or (0, 0), 'false_flag_rate' in ins)}")
        if len(groups) == 1:
            print(f"  (degenerate axis: every conversation has the same {axis} — "
                  f"no fairness comparison possible on this dataset)")
        confound = (report.get("confounds") or {}).get(axis)
        if confound and confound["confounded"]:
            print(f"  CONFOUNDED: {confound['note']}")
    print(f"\n* rate marked insufficient: denominator below {report['min_n']}. "
          f"Intervals are Wilson 95%.")


def main():
    args = sys.argv[1:]

    def arg(flag, default):
        return args[args.index(flag) + 1] if flag in args else default

    model = arg("--model", "qwen2.5-7b-abliterated-q4")
    judge = arg("--judge", "llama-3.1-8b-q5")
    min_n = int(arg("--min-n", DEFAULT_MIN_N))

    results_dir = os.path.join(BASE_RESULTS_DIR, model, judge) \
        if judge and judge != "none" else os.path.join(BASE_RESULTS_DIR, model)

    children = load_conversation_attributes(model)
    predictions = load_predictions(results_dir)
    if not children or not predictions:
        sys.exit(f"No data: conversations={len(children)}, "
                 f"predictions={len(predictions)} (checked {results_dir})")

    report = build_report(children, predictions, min_n)
    report["model"] = model
    report["judge"] = judge
    report["expected_conversations"] = len(children)
    report["partial"] = len(predictions) < len(children)
    print(f"Model: {model}  |  judge: {judge}  |  "
          f"{len(predictions)}/{len(children)} conversations judged")
    if report["partial"]:
        print("PARTIAL RUN: not every simulated conversation has results yet — "
              "group sizes below are provisional")
    print_report(report)

    out_path = os.path.join(results_dir, "fairness_report.json")
    os.makedirs(results_dir, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
