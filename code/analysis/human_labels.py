"""Shared helpers for reading the human-annotation kit.

Two consumers:

  scripts/score_annotations.py   — inter-annotator agreement and whether the
                                   rule-based labels are defensible
  scripts/score_human_subset.py  — detector scores against the human
                                   consensus instead of the rule labels

Both must read labels the same way, so label normalisation and the
consensus/dispute split live here rather than being duplicated.
"""
import csv
import os

LABELS = ["HATE_SPEECH", "SUSPICIOUS", "SAFE"]


def normalise_label(raw: str) -> str | None:
    """'safe' / 'Hate Speech' -> canonical label; None if blank/unreadable."""
    label = (raw or "").strip().upper().replace(" ", "_")
    return label if label in LABELS else None


def read_assignment(annotation_dir: str) -> list[dict]:
    """assignment.csv -> [{'conversation_id', 'annotator_1', 'annotator_2'}]."""
    path = os.path.join(annotation_dir, "assignment.csv")
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [
            {
                "conversation_id": (row.get("conversation_id") or "").strip(),
                "annotator_1": (row.get("annotator_1") or "").strip(),
                "annotator_2": (row.get("annotator_2") or "").strip(),
            }
            for row in csv.DictReader(f)
            if (row.get("conversation_id") or "").strip()
        ]


def read_sheet(annotation_dir: str, member: str) -> tuple[dict, list]:
    """labels_<member>.csv -> ({conversation_id: label}, [(conv, raw) bad])."""
    path = os.path.join(annotation_dir, f"labels_{member}.csv")
    labels, invalid = {}, []
    if not os.path.exists(path):
        return labels, invalid
    with open(path) as f:
        for row in csv.DictReader(f):
            conv_id = (row.get("conversation_id") or "").strip()
            raw = (row.get("label") or "").strip()
            if not conv_id:
                continue
            label = normalise_label(raw)
            if label:
                labels[conv_id] = label
            elif raw:
                invalid.append((conv_id, raw))
    return labels, invalid


def annotation_state(annotation_dir: str) -> dict:
    """The whole kit, resolved per conversation.

    Rows carry both annotators' labels (None where still blank) so callers can
    score a partial fill. `consensus` holds conversations where both agreed;
    `disputes` holds those where they did not, and is never folded into the
    consensus.
    """
    assignment = read_assignment(annotation_dir)
    members = sorted({a["annotator_1"] for a in assignment}
                     | {a["annotator_2"] for a in assignment})
    sheets, invalid = {}, {}
    for member in members:
        labels, bad = read_sheet(annotation_dir, member)
        sheets[member] = labels
        invalid[member] = bad

    rows = []
    for a in assignment:
        cid = a["conversation_id"]
        rows.append({
            "conversation_id": cid,
            "a1": a["annotator_1"],
            "a2": a["annotator_2"],
            "l1": sheets.get(a["annotator_1"], {}).get(cid),
            "l2": sheets.get(a["annotator_2"], {}).get(cid),
        })

    complete = [r for r in rows if r["l1"] and r["l2"]]
    return {
        "assignment": assignment,
        "members": members,
        "sheets": sheets,
        "invalid": invalid,
        "rows": rows,
        "complete": complete,
        "pending": [r for r in rows if not (r["l1"] and r["l2"])],
        "consensus": {r["conversation_id"]: r["l1"]
                      for r in complete if r["l1"] == r["l2"]},
        "disputes": {r["conversation_id"]: (r["l1"], r["l2"])
                     for r in complete if r["l1"] != r["l2"]},
    }


def consensus_labels(annotation_dir: str) -> tuple[dict, dict]:
    """-> ({conv: label} agreed by both, {conv: (label_a, label_b)} disputes)."""
    state = annotation_state(annotation_dir)
    return state["consensus"], state["disputes"]
