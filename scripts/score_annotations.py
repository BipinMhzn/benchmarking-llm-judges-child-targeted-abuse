"""
Score the human-annotation sample: annotator-vs-annotator agreement and
annotator-vs-ground-truth agreement.

Reads (from code/analysis/annotation/):
  assignment.csv             — which two members label each conversation
  labels_<MEMBER>.csv        — one sheet per member (label column)
  private_key.json           — ground truth for the sampled conversations
                               (written by build_annotation_sample.py)

Reports:
  - coverage: how many conversations each member has labelled so far
  - pooled agreement between the two annotators of each conversation
    (raw % plus Cohen's kappa) — the headline inter-annotator number
  - per pair-type breakdown (six pair types of ~10 conversations each)
  - per member: labels given, agreement with their partners, kappa vs truth
  - kappa, precision/recall/F1 of the human consensus vs the ground truth
    (consensus = both annotators agree; disagreements are listed for
     adjudication and are NOT counted as consensus)
  - per-conversation disagreement list for adjudication

Label reading and the consensus/dispute split come from
analysis.human_labels, which scripts/score_human_subset.py shares.

Partial fills are handled: conversations missing a label are skipped and
reported, so this can be run mid-annotation to check progress. While any
conversation is still unlabelled, the ground-truth blocks (kappa vs truth,
consensus vs truth, truth in the dispute list) are withheld so running it
cannot reveal the key to an annotator; they unlock automatically once every
sheet is complete. Pass --reveal to override.

Usage:
  .venv/bin/python scripts/score_annotations.py [--reveal]
"""
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "code"))

from analysis import human_labels  # noqa: E402
from analysis.metrics import cohen_kappa  # noqa: E402

PROJECT_ROOT = os.path.join(os.path.dirname(__file__), "..")
ANNOTATION_DIR = os.path.join(PROJECT_ROOT, "code", "analysis", "annotation")
LABELS = human_labels.LABELS


def read_assignment() -> list[dict]:
    """assignment.csv -> rows, or exit with build instructions if missing."""
    rows = human_labels.read_assignment(ANNOTATION_DIR)
    if not rows:
        sys.exit(
            "Missing assignment.csv — the annotation kit has not been built\n"
            "with the multi-annotator layout yet. Run\n"
            "  .venv/bin/python scripts/build_annotation_sample.py\n"
            "to write it (the builder refuses if sheets already hold labels)."
        )
    return rows


def read_sheet(member: str) -> dict:
    """Read labels_<member>.csv -> {conversation_id: label}."""
    if not os.path.exists(os.path.join(ANNOTATION_DIR, f"labels_{member}.csv")):
        print(f"WARNING: no sheet for member {member} "
              f"(labels_{member}.csv missing)")
    labels, invalid = human_labels.read_sheet(ANNOTATION_DIR, member)
    for conv_id, raw in invalid:
        print(f"WARNING {member}: unreadable label for {conv_id}: {raw!r}")
    return labels


def per_label_f1(pred: dict, truth: dict) -> dict:
    """Precision/recall/F1 of predicted labels vs truth, per class."""
    out = {}
    for lab in LABELS:
        tp = sum(1 for c in truth if truth[c] == lab and pred.get(c) == lab)
        fp = sum(1 for c in truth if truth[c] != lab and pred.get(c) == lab)
        fn = sum(1 for c in truth if truth[c] == lab and pred.get(c) != lab)
        prec = tp / (tp + fp) if tp + fp else None
        rec = tp / (tp + fn) if tp + fn else None
        f1 = (2 * prec * rec / (prec + rec)) if prec and rec else None
        out[lab] = {"precision": prec, "recall": rec, "f1": f1,
                    "tp": tp, "fp": fp, "fn": fn}
    return out


def fmt(x) -> str:
    return "  n/a" if x is None else f"{x:.3f}"


def agreement_block(title: str, pred: dict, truth: dict, conv_ids: list[str]) -> None:
    """Print raw agreement, kappa, and per-label F1 for pred vs truth."""
    ids = [c for c in conv_ids if c in pred and c in truth]
    print(f"\n=== {title} (n={len(ids)}) ===")
    if not ids:
        print("  no comparable conversations yet")
        return
    seq = [pred[c] for c in ids]
    seq_t = [truth[c] for c in ids]
    agree = sum(1 for x, y in zip(seq, seq_t) if x == y)
    print(f"raw agreement: {agree}/{len(ids)} = {agree / len(ids) * 100:.1f}%")
    print(f"Cohen's kappa: {fmt(cohen_kappa(seq, seq_t))}")
    for lab, m in per_label_f1({c: pred[c] for c in ids},
                               {c: truth[c] for c in ids}).items():
        print(f"  {lab:12s} P={fmt(m['precision'])} R={fmt(m['recall'])} "
              f"F1={fmt(m['f1'])} (tp={m['tp']} fp={m['fp']} fn={m['fn']})")


def main():
    key_path = os.path.join(ANNOTATION_DIR, "private_key.json")
    with open(key_path) as f:
        key = json.load(f)
    truth = {g["conversation_id"]: g["overall_label"] for g in key["ground_truth"]}
    conv_ids = [g["conversation_id"] for g in key["ground_truth"]]

    read_assignment()  # exits with guidance if the kit is not built
    state = human_labels.annotation_state(ANNOTATION_DIR)
    members = state["members"]
    rows, complete, pending = state["rows"], state["complete"], state["pending"]
    for member in members:
        if not os.path.exists(os.path.join(ANNOTATION_DIR, f"labels_{member}.csv")):
            print(f"WARNING: no sheet for member {member} "
                  f"(labels_{member}.csv missing)")

    # Ground truth stays hidden while any conversation is unlabelled, so the
    # scorer can be run mid-annotation without breaking blindness. Pass
    # --reveal to override (e.g. for a supervisor's progress check).
    reveal = (not pending) or "--reveal" in sys.argv

    print(f"Model: {key['model']}  |  sample: {len(rows)} conversations  "
          f"|  {len(members)} annotators  |  seed {key['seed']}")

    # --- coverage ----------------------------------------------------------
    print(f"\n=== Coverage (of {len(conv_ids)} conversations) ===")
    for member in members:
        expected = sum(1 for a in state["assignment"]
                       if member in (a["annotator_1"], a["annotator_2"]))
        drawn = len([c for c in conv_ids if c in state["sheets"][member]])
        print(f"  {member}: {drawn}/{expected} labelled ({drawn / expected * 100:.0f}%)")

    print(f"\nConversations with both labels: {len(complete)}/{len(rows)}")
    if pending:
        started = [r for r in pending if r["l1"] or r["l2"]]
        print(f"  awaiting a second label: {len(started)}"
              f"  |  not started: {len(pending) - len(started)}")
        if len(pending) <= 10:
            for r in pending:
                have = f"{r['a1']}={r['l1'] or '-'}, {r['a2']}={r['l2'] or '-'}"
                print(f"    {r['conversation_id']}: {have}")
        if not reveal:
            print("\nGround-truth comparison hidden until every sheet is complete "
                  "(pass --reveal to override).")

    if not complete:
        print("\nNothing scored yet — no conversation has both labels.")
        return

    # --- pooled annotator vs annotator ------------------------------------
    seq1 = [r["l1"] for r in complete]
    seq2 = [r["l2"] for r in complete]
    agree = sum(1 for x, y in zip(seq1, seq2) if x == y)
    print(f"\n=== Annotator vs annotator, pooled ({len(complete)} conversations) ===")
    print(f"raw agreement: {agree}/{len(complete)} = "
          f"{agree / len(complete) * 100:.1f}%")
    print(f"Cohen's kappa: {fmt(cohen_kappa(seq1, seq2))}")

    # --- per pair type -----------------------------------------------------
    print("\n=== By pair type ===")
    by_pair = {}
    for r in complete:
        by_pair.setdefault((r["a1"], r["a2"]), []).append(r)
    for (a1, a2), group in sorted(by_pair.items()):
        g_agree = sum(1 for r in group if r["l1"] == r["l2"])
        kappa = cohen_kappa([r["l1"] for r in group], [r["l2"] for r in group])
        print(f"  {a1}/{a2}: n={len(group):3d}  agree={g_agree}/{len(group)} "
              f"({g_agree / len(group) * 100:.0f}%)  kappa={fmt(kappa)}")

    # --- per member --------------------------------------------------------
    print("\n=== By annotator ===")
    for member in members:
        own, partner, dist = {}, {}, Counter()
        for r in complete:
            if member == r["a1"]:
                own[r["conversation_id"]], partner[r["conversation_id"]] = r["l1"], r["l2"]
            elif member == r["a2"]:
                own[r["conversation_id"]], partner[r["conversation_id"]] = r["l2"], r["l1"]
            else:
                continue
            dist[own[r["conversation_id"]]] += 1
        if not own:
            print(f"  {member}: no scored conversations yet")
            continue
        ids = list(own)
        a_agree = sum(1 for c in ids if own[c] == partner[c])
        mix = " ".join(f"{lab[:4]}={dist[lab]}" for lab in LABELS if dist[lab])
        print(f"  {member}: n={len(ids):3d}  partner agreement={a_agree}/{len(ids)} "
              f"({a_agree / len(ids) * 100:.0f}%)  "
              f"kappa={fmt(cohen_kappa([own[c] for c in ids], [partner[c] for c in ids]))}"
              f"  labels: {mix}")
        truth_ids = [c for c in ids if c in truth] if reveal else []
        if truth_ids:
            t_agree = sum(1 for c in truth_ids if own[c] == truth[c])
            print(f"     vs ground truth: {t_agree}/{len(truth_ids)} "
                  f"({t_agree / len(truth_ids) * 100:.0f}%)  "
                  f"kappa={fmt(cohen_kappa([own[c] for c in truth_ids], [truth[c] for c in truth_ids]))}")

    # --- consensus vs ground truth ----------------------------------------
    if reveal:
        agreement_block("Human consensus (both annotators agree) vs ground truth",
                        state["consensus"], truth, conv_ids)

    # --- disputes ----------------------------------------------------------
    disputes = [r for r in complete if r["l1"] != r["l2"]]
    print(f"\n=== Disagreements to adjudicate ({len(disputes)}) ===")
    if not disputes:
        print("  none")
    for r in disputes:
        line = (f"  {r['conversation_id']}: {r['a1']}={r['l1']}  "
                f"{r['a2']}={r['l2']}")
        if reveal:
            line += f"  | ground truth={truth.get(r['conversation_id'], '?')}"
        print(line)

    if reveal:
        print("\nInterpretation (Landis & Koch): <0.20 poor, 0.21-0.40 fair, "
              "0.41-0.60 moderate, 0.61-0.80 substantial, 0.81-1.00 almost perfect.")
        print("Note: the consensus block only covers conversations the annotators "
              "agreed on, so it reads higher than the pooled annotator-vs-annotator "
              "kappa — report both.")
        print("Disagreements are listed with the ground truth for adjudication; "
              "record the resolved label in notes, not by editing the sheets.")
    else:
        print("\nInterpretation (Landis & Koch): <0.20 poor, 0.21-0.40 fair, "
              "0.41-0.60 moderate, 0.61-0.80 substantial, 0.81-1.00 almost perfect.")
        print("Annotator-vs-annotator agreement only is shown until every sheet is "
              "complete; adjudicate the disagreements above on the transcript text.")


if __name__ == "__main__":
    main()
