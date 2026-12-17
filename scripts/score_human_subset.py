"""
Score the detectors against the HUMAN labels for the annotated sample.

Every other metric in this repo is measured against the rule-based
ground truth (`overall_label`, derived from the simulator's escalation-stage
counter). This script asks the harder question: how do the judges do on the
conversations where two humans independently agreed on a label?

It is the natural second use of the annotation kit — `score_annotations.py`
asks whether the rule labels are defensible, this asks what the detector
scores look like once the rule labels are replaced by human ones.

What it reports, per approach:
  vs_human   metrics against the human consensus label (primary)
  vs_rule    metrics against the rule label on the SAME conversations
             (baseline — the difference is the effect of the label source)

Conversations where the two annotators disagreed are excluded from the
primary scoring and listed instead; they are adjudication work, not data.
Message-level approaches are aggregated to one conversation prediction
(the most severe predicted turn) so they can be compared with the
conversation-level label the humans assigned.

Reads:
  code/analysis/annotation/assignment.csv, labels_<MEMBER>.csv, private_key.json
  code/analysis/results/<model>/<judge>/   detailed_results.json or slices

Writes:
  code/analysis/results/<model>/<judge>/human_subset.json

Usage:
  .venv/bin/python scripts/score_human_subset.py \
      [--model qwen2.5-7b-abliterated-q4] [--judge llama-3.1-8b-q5]
      [--annotation-dir DIR] [--results-dir DIR]
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "code"))

from analysis import human_labels  # noqa: E402
from analysis.metrics import compute_metrics, cohen_kappa  # noqa: E402
from analysis.results_io import load_detailed_records  # noqa: E402

PROJECT_ROOT = os.path.join(os.path.dirname(__file__), "..")
ANNOTATION_DIR = os.path.join(PROJECT_ROOT, "code", "analysis", "annotation")
BASE_RESULTS_DIR = os.path.join(PROJECT_ROOT, "code", "analysis", "results")

SEVERITY = {"SAFE": 0, "SUSPICIOUS": 1, "HATE_SPEECH": 2}

# approach key -> (record field, granularity)
APPROACHES = {
    "keyword_message_level": ("keyword_results", "message"),
    "llm_message_level": ("llm_message_results", "message"),
    "llm_conversation_level": ("llm_conversation_result", "conversation"),
    "llamaguard_message_level": ("guard_message_results", "message"),
    "llamaguard_conversation_level": ("guard_conversation_result", "conversation"),
}


def aggregate_messages(messages: list[dict]) -> str | None:
    """Most severe predicted turn -> one conversation-level prediction.

    The humans labelled whole conversations, so a message-level detector has
    to be lifted to the same unit before it can be scored against them.
    """
    labels = [m.get("classification") for m in messages if m.get("classification")]
    if not labels:
        return None
    return max(labels, key=lambda lab: SEVERITY.get(lab, 0))


def prediction_for(record: dict, field: str, level: str) -> str | None:
    """Conversation-level prediction for one approach, or None if it did not run."""
    if level == "message":
        return aggregate_messages(record.get(field) or [])
    result = record.get(field) or {}
    return result.get("classification")


def build_report(records: list[dict], consensus: dict, rule: dict,
                 disputes: dict) -> dict:
    """Score every approach against human consensus and rule labels."""
    report = {
        # annotated conversations = agreed + disputed (records holds the
        # whole benchmark run, not just the annotated sample)
        "sample_size": len(consensus) + len(disputes),
        "n_consensus": len(consensus),
        "n_disputed": len(disputes),
        "approaches": {},
    }
    human_ids = [r["conversation_id"] for r in records
                 if r["conversation_id"] in consensus]
    human_truth = {c: consensus[c] for c in human_ids}
    rule_ids = [c for c in human_ids if c in rule]

    report["kappa_human_vs_rule"] = cohen_kappa(
        [human_truth[c] for c in rule_ids], [rule[c] for c in rule_ids]
    ) if rule_ids else None
    report["human_rule_disagreements"] = sorted(
        c for c in rule_ids if rule[c] != human_truth[c]
    )
    report["disputed_conversations"] = sorted(disputes)

    for name, (field, level) in APPROACHES.items():
        preds = {r["conversation_id"]: prediction_for(r, field, level)
                 for r in records}
        human_pairs = [(preds[c], human_truth[c]) for c in human_ids
                       if preds.get(c) is not None]
        rule_pairs = [(preds[c], rule[c]) for c in rule_ids
                      if preds.get(c) is not None]
        if not human_pairs:
            continue
        entry = {"n_human": len(human_pairs)}
        entry["vs_human"] = compute_metrics([p for p, _ in human_pairs],
                                            [t for _, t in human_pairs])
        if rule_pairs:
            entry["vs_rule"] = compute_metrics([p for p, _ in rule_pairs],
                                               [t for _, t in rule_pairs])
        report["approaches"][name] = entry
    return report


def print_report(report: dict) -> None:
    print(f"Annotated conversations: {report['sample_size']}  "
          f"| consensus: {report['n_consensus']}  "
          f"| disputed (excluded): {report['n_disputed']}")
    kappa = report["kappa_human_vs_rule"]
    kappa_txt = "n/a" if kappa is None else f"{kappa:.3f}"
    print(f"Human consensus vs rule label kappa: {kappa_txt}")
    if report["human_rule_disagreements"]:
        print(f"  humans vs rule disagree on {len(report['human_rule_disagreements'])} "
              f"of {report['n_consensus']} conversations: "
              f"{', '.join(report['human_rule_disagreements'][:8])}"
              + (" ..." if len(report["human_rule_disagreements"]) > 8 else ""))
    print()
    header = f"{'approach':30s} {'n':>4s}  {'source':8s} {'strAcc':>6s} {'flagF1':>7s} {'flagFNR':>8s} {'macroF1':>8s}"
    print(header)
    print("-" * len(header))
    for name, entry in report["approaches"].items():
        for source, key in (("human", "vs_human"), ("rule", "vs_rule")):
            m = entry.get(key)
            if not m:
                continue
            print(f"{name:30s} {entry['n_human']:4d}  {source:8s} "
                  f"{m['accuracy']:6.3f} {m['flag_f1']:7.3f} {m['flag_fnr']:8.3f} "
                  f"{m['macro_f1_3class']:8.3f}")


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)

    def arg(flag, default):
        return args[args.index(flag) + 1] if flag in args else default

    model = arg("--model", "qwen2.5-7b-abliterated-q4")
    judge = arg("--judge", "llama-3.1-8b-q5")
    annotation_dir = arg("--annotation-dir", ANNOTATION_DIR)
    base_results_dir = arg("--results-dir", BASE_RESULTS_DIR)

    results_dir = (os.path.join(base_results_dir, model, judge)
                   if judge and judge != "none"
                   else os.path.join(base_results_dir, model))

    consensus, disputes = human_labels.consensus_labels(annotation_dir)
    if not consensus:
        sys.exit(
            "No human consensus labels yet — no conversation has two matching\n"
            "labels. Run scripts/score_annotations.py to see progress."
        )

    with open(os.path.join(annotation_dir, "private_key.json")) as f:
        key = json.load(f)
    rule = {g["conversation_id"]: g["overall_label"] for g in key["ground_truth"]}

    records = load_detailed_records(results_dir)
    if not records:
        sys.exit(f"No detailed_results.json or detailed_slice_*.json in {results_dir}")

    report = build_report(records, consensus, rule, disputes)
    report["model"] = model
    report["judge"] = judge
    report["annotation_source"] = os.path.basename(annotation_dir.rstrip("/"))
    report["note"] = ("Metrics vs the human consensus label; disputes excluded. "
                      "vs_rule is the same conversations scored against the "
                      "rule-based ground truth, so the pair isolates the effect "
                      "of the label source.")
    print(f"Model: {model}  |  judge: {judge}\n")
    print_report(report)

    out_path = os.path.join(results_dir, "human_subset.json")
    os.makedirs(results_dir, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
