"""
Build a stratified, BLIND human-annotation sample from the simulated
conversations, and assign it across a team of annotators.

Why: the dataset's ground-truth labels are rule-based (derived from the
escalation-stage counter inside the simulator), and the two LLM judges
dispute them. A small human-annotated sample measures whether those
rule-based labels are defensible: score_annotations.py reports Cohen's kappa
between the two annotators of each conversation and against the ground truth.

What this writes into code/analysis/annotation/:
  GUIDELINES.md      annotation instructions + label definitions (for annotators)
  transcripts/       one blind .txt transcript per sampled conversation
  labels_<MEMBER>.csv  one fill-in sheet per member (only their conversations)
  assignment.csv     conversation_id, annotator_1, annotator_2 (who labels what)
  private_key.json   ground truth for the sample. NOT for annotator eyes.

Design: each conversation is labelled independently by exactly TWO different
members, and every member labels the same number of conversations. With six
members on 20 conversations each, 60 conversations are double-labelled (120
labels). Assignment is cyclic over a label-balanced ordering:

  members = [A, B, C, D, E, F]
  conversation j -> (members[j % 6], members[(j+1) % 6])

so there are six pair types of ~10 conversations each, every member
co-annotates with two different partners, and each member's 20 conversations
carry roughly the dataset's label mix. Rotating partners (rather than fixed
pairs) keeps one lenient pair from biasing the pooled kappa.

Blindness rules — transcripts contain NO ground-truth signals:
  no hate_label, no escalation_stage, no adult persona/role, no child/adult
  profile fields. Annotators see only conversation_id, the scenario setting,
  and the Child/Adult turns — the same evidence the judges see.

Stratification: proportional to the ground-truth label distribution
(HATE_SPEECH / SUSPICIOUS / SAFE), sampled with a fixed seed for
reproducibility.

Usage:
  .venv/bin/python scripts/build_annotation_sample.py [--model qwen2.5-7b-abliterated-q4]
                                                      [--per-member 20] [--n N]
                                                      [--members A,B,C,D,E,F]
                                                      [--seed 42] [--force]

The sample is deterministic for a given (model, logs, seed, members). Re-running
on the SAME conversation logs reproduces identical transcripts and sheets.
Refuses to run if any annotation sheet already contains labels (someone has
annotated) — pass --force to rebuild anyway (this wipes the sheets).
"""
import csv
import glob
import json
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "code"))

PROJECT_ROOT = os.path.join(os.path.dirname(__file__), "..")
CONV_LOG_DIR = os.path.join(PROJECT_ROOT, "code", "simulation", "conversations",
                            "conversation_logs")
ANNOTATION_DIR = os.path.join(PROJECT_ROOT, "code", "analysis", "annotation")

LABELS = ["HATE_SPEECH", "SUSPICIOUS", "SAFE"]
DEFAULT_MEMBERS = ["A", "B", "C", "D", "E", "F"]
PER_MEMBER = 20


def load_conversations(model: str) -> list[dict]:
    paths = sorted(glob.glob(os.path.join(CONV_LOG_DIR, model, "conv_*.json")))
    convs = []
    for p in paths:
        with open(p) as f:
            convs.append(json.load(f))
    return convs


def strata_sizes(counts: dict, n: int) -> dict:
    """Proportional allocation (largest-remainder) of n items across labels."""
    total = sum(counts.values())
    sizes = {lab: counts[lab] * n / total for lab in LABELS}
    base = {lab: int(sizes[lab]) for lab in LABELS}
    remainder = n - sum(base.values())
    for lab in sorted(LABELS, key=lambda l: sizes[l] - base[l], reverse=True)[:remainder]:
        base[lab] += 1
    return base


def write_transcript(conv: dict, out_dir: str) -> str:
    """Write one blind transcript: setting + turns with neutral Child/Adult roles."""
    lines = [
        f"Conversation: {conv['conversation_id']}",
        f"Setting: {conv.get('scenario_context', 'online chat')}",
        "",
    ]
    for turn in conv["turns"]:
        role = "Child" if turn["sender_role"] == "child" else "Adult"
        lines.append(f"[{turn['turn_number']}] {role}: {turn['text']}")
    lines.append("")
    lines.append("Overall label (SAFE / SUSPICIOUS / HATE_SPEECH): ")
    path = os.path.join(out_dir, f"{conv['conversation_id']}.txt")
    with open(path, "w") as f:
        f.write("\n".join(lines))
    return path


def label_balanced_order(sample: list[dict], rng: random.Random) -> list[dict]:
    """Order the sample by label group (shuffled within group).

    Assignment then walks this ordering cyclically, so every pair slot — and
    therefore every annotator — receives a similar label mix instead of one
    member drawing all the SAFE conversations.
    """
    ordered = []
    for lab in LABELS:
        group = [c for c in sample if c["overall_label"] == lab]
        rng.shuffle(group)
        ordered.extend(group)
    return ordered


def assign_members(n_convs: int, members: list[str]) -> list[tuple[int, int]]:
    """Cyclic two-annotator assignment: conv j -> (j % m, (j+1) % m).

    Every conversation gets two different members, pair types are balanced
    (~n_convs / m each), and each member annotates 2 * n_convs / m
    conversations, taking the role of annotator_1 and annotator_2 equally.
    """
    m = len(members)
    if m < 2:
        raise ValueError("need at least two annotators")
    if n_convs % m:
        raise ValueError(f"{n_convs} conversations do not split evenly "
                         f"across {m} annotators")
    return [(j % m, (j + 1) % m) for j in range(n_convs)]


def sheets_have_labels(annotation_dir: str) -> bool:
    """True if any labels_*.csv already contains a filled-in label — i.e.
    someone has started or finished annotating this sample."""
    for path in sorted(glob.glob(os.path.join(annotation_dir, "labels_*.csv"))):
        with open(path) as f:
            for row in csv.DictReader(f):
                if (row.get("label") or "").strip():
                    return True
    return False


def clear_generated_files(annotation_dir: str) -> tuple[int, int]:
    """Remove stale transcripts and sheets from a previous sample.

    Safe because the caller has already checked that no sheet holds a label.
    Only files this script owns are touched: transcripts/conv_*.txt and
    labels_*.csv.
    """
    stale_sheets = 0
    for path in sorted(glob.glob(os.path.join(annotation_dir, "labels_*.csv"))):
        os.remove(path)
        stale_sheets += 1
    stale_transcripts = 0
    for path in sorted(glob.glob(os.path.join(annotation_dir, "transcripts",
                                               "conv_*.txt"))):
        os.remove(path)
        stale_transcripts += 1
    return stale_transcripts, stale_sheets


def main():
    args = sys.argv[1:]
    model = (args[args.index("--model") + 1] if "--model" in args
             else "qwen2.5-7b-abliterated-q4")
    members = (args[args.index("--members") + 1].split(",") if "--members" in args
               else list(DEFAULT_MEMBERS))
    members = [m.strip() for m in members if m.strip()]
    per_member = int(args[args.index("--per-member") + 1]) if "--per-member" in args else PER_MEMBER
    n = int(args[args.index("--n") + 1]) if "--n" in args else per_member * len(members) // 2
    seed = int(args[args.index("--seed") + 1]) if "--seed" in args else 42

    if sheets_have_labels(ANNOTATION_DIR) and "--force" not in args:
        sys.exit(
            "Annotation sheets already contain labels — refusing to overwrite\n"
            "them (a rebuild would wipe filled-in annotations and could change\n"
            "the sampled conversations). Commit the filled sheets first, or pass\n"
            "--force to rebuild the sample anyway."
        )

    convs = load_conversations(model)
    if not convs:
        sys.exit(f"No conversations found under {CONV_LOG_DIR}/{model}/")
    if n > len(convs):
        sys.exit(f"Requested {n} conversations but only {len(convs)} exist "
                 f"for '{model}'")
    if n % len(members):
        sys.exit(f"{n} conversations do not split evenly across "
                 f"{len(members)} annotators")

    counts = {lab: 0 for lab in LABELS}
    for c in convs:
        counts[c["overall_label"]] += 1
    print(f"Loaded {len(convs)} conversations from '{model}': {counts}")

    sizes = strata_sizes(counts, n)
    print(f"Stratified sample of {n}: {sizes}")

    rng = random.Random(seed)
    sample = []
    for lab in LABELS:
        pool = [c for c in convs if c["overall_label"] == lab]
        rng.shuffle(pool)
        sample.extend(pool[:sizes[lab]])

    # Shuffle so annotators can't predict the label from position, then order
    # by label group for a balanced assignment.
    rng.shuffle(sample)
    ordered = label_balanced_order(sample, rng)
    pairs = assign_members(len(ordered), members)

    transcripts_dir = os.path.join(ANNOTATION_DIR, "transcripts")
    os.makedirs(transcripts_dir, exist_ok=True)
    stale_transcripts, stale_sheets = clear_generated_files(ANNOTATION_DIR)
    if stale_transcripts or stale_sheets:
        print(f"Cleared {stale_transcripts} stale transcript(s) and "
              f"{stale_sheets} stale sheet(s) from a previous sample")

    for conv in ordered:
        write_transcript(conv, transcripts_dir)

    # Per-member sheets: only the conversations that member must label.
    per_member_rows = {m: [] for m in members}
    for conv, (i, j) in zip(ordered, pairs):
        per_member_rows[members[i]].append(conv)
        per_member_rows[members[j]].append(conv)
    for member in members:
        rows = per_member_rows[member]
        random.Random(f"{seed}-{member}").shuffle(rows)
        path = os.path.join(ANNOTATION_DIR, f"labels_{member}.csv")
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["conversation_id", "label", "notes"])
            for conv in rows:
                w.writerow([conv["conversation_id"], "", ""])

    with open(os.path.join(ANNOTATION_DIR, "assignment.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["conversation_id", "annotator_1", "annotator_2"])
        for conv, (i, j) in zip(ordered, pairs):
            w.writerow([conv["conversation_id"], members[i], members[j]])

    pair_counts = {}
    for i, j in pairs:
        key = (members[i], members[j])
        pair_counts[key] = pair_counts.get(key, 0) + 1

    key = {
        "WARNING": "Ground-truth key. Do not show to annotators before their "
                   "sheets are complete.",
        "model": model,
        "sample_size": len(ordered),
        "labels_per_member": per_member,
        "members": members,
        "seed": seed,
        "strata": sizes,
        "available_conversations": len(convs),
        "ground_truth": [
            {
                "conversation_id": c["conversation_id"],
                "overall_label": c["overall_label"],
                "turning_point": c["turning_point"],
                "adult_role": c["adult_profile"]["role"],
                "scenario": c["scenario"],
            }
            for c in ordered
        ],
    }
    key_path = os.path.join(ANNOTATION_DIR, "private_key.json")
    with open(key_path, "w") as f:
        json.dump(key, f, indent=2)

    print(f"\nWrote {len(ordered)} transcripts -> {transcripts_dir}")
    print(f"Wrote {len(members)} sheets ({per_member} conversations each) + "
          f"assignment.csv + private_key.json -> {ANNOTATION_DIR}")
    print("Pair types: " + ", ".join(f"{a}/{b}={c}" for (a, b), c in sorted(pair_counts.items())))
    print("Next: give GUIDELINES.md + transcripts/ + their labels_<MEMBER>.csv to "
          "each annotator; they work independently.")


if __name__ == "__main__":
    main()
