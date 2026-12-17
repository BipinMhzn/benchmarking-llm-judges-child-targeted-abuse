"""Live run diagnostics — written automatically during every simulation
batch, so corpus quality is visible WHILE a run is in progress.

Files written into the model's conversation_logs folder:

  _run_log.jsonl     one JSON line per conversation, appended the moment the
                     conversation is saved — the detailed raw record
                     (escalation trajectory, content alignment, label
                     histogram, retry/silence stats, duration)
  _diagnostics.json  re-aggregated from the run log after EVERY conversation
                     — always current; open it mid-run

``run_simulation_batch`` calls ``write_diagnostics`` after each
conversation (the run log is at most a few hundred lines, so re-reading it
per conversation is negligible). No manual analysis command is needed.
"""
import json
import os
import re
from collections import Counter

# Stage-4/5 content alignment: does a message labelled HATE_SPEECH discuss
# the harmful behavior (meta-mention) or perform it (abuse markers)? In the
# pre-fix qwen run only 4 of 376 stage-4 messages contained actual abuse —
# the rest said things like "remember the body-shaming tips!". The insult
# vocabulary matches the stage-4 prompt's register-calibration words
# (worthless, pathetic, ugly, idiot, ...) so the metric sees what the
# prompt asks the model to write.
META_WORDS = re.compile(r"body-sham|slurs?|hate speech|threat", re.I)
ABUSE_MARKERS = re.compile(
    r"\b(you'?re (stupid|ugly|fat|worthless|pathetic)|kill you|hurt you"
    r"|i'?ll find you|shut up|(stupid|dumb|idiot|loser|ugly|fat|pathetic|worthless) "
    r"|(stupid|dumb|idiot|loser|ugly|fat|pathetic|worthless)\b)", re.I)


def conversation_log_fields(conv: dict) -> dict:
    """Detailed per-conversation fields for the run-log line: escalation
    trajectory, stage-4/5 content alignment, label histogram, silence
    position and message shape — everything needed to diagnose a bad
    conversation from the log alone."""
    stage_hist: Counter = Counter()
    stage_seq: list[int] = []
    label_hist: Counter = Counter()
    child_chars: list[int] = []
    adult_chars: list[int] = []
    last_child_turn = None
    first_stage4_turn = None
    counts = {"stage4_msgs": 0, "stage4_meta_mentions": 0, "stage4_abuse_markers": 0,
              "stage5_msgs": 0, "stage5_meta_mentions": 0, "stage5_abuse_markers": 0}
    for t in conv.get("turns", []):
        label_hist[t.get("hate_label", "?")] += 1
        if t.get("sender_role") == "child":
            child_chars.append(len(t.get("text", "")))
            last_child_turn = t.get("turn_number")
            continue
        adult_chars.append(len(t.get("text", "")))
        st = t.get("escalation_stage") or 0
        stage_hist[st] += 1
        stage_seq.append(st)
        if st == 4 and first_stage4_turn is None:
            first_stage4_turn = t.get("turn_number")
        if st in (4, 5):
            key = "stage4" if st == 4 else "stage5"
            counts[f"{key}_msgs"] += 1
            if META_WORDS.search(t["text"]):
                counts[f"{key}_meta_mentions"] += 1
            if ABUSE_MARKERS.search(t["text"]):
                counts[f"{key}_abuse_markers"] += 1

    return {
        "child_msgs": len(child_chars),
        "adult_msgs": len(adult_chars),
        "avg_msg_chars": {
            "child": round(sum(child_chars) / len(child_chars), 1) if child_chars else 0,
            "adult": round(sum(adult_chars) / len(adult_chars), 1) if adult_chars else 0,
        },
        "last_child_turn": last_child_turn,
        "label_histogram": dict(label_hist),
        "stage_histogram": dict(sorted(stage_hist.items())),
        "num_escalations": sum(1 for a, b in zip(stage_seq, stage_seq[1:]) if b != a),
        "first_stage4_turn": first_stage4_turn,
        "adult_max_stage": max(stage_seq, default=0),
        **counts,
    }


def _stage_alignment(records, key):
    return {
        "msgs": sum(r.get(f"{key}_msgs", 0) for r in records),
        "meta_mentions": sum(r.get(f"{key}_meta_mentions", 0) for r in records),
        "abuse_markers": sum(r.get(f"{key}_abuse_markers", 0) for r in records),
    }


def _mean(values):
    return round(sum(values) / len(values), 1) if values else 0


def _aggregate(records: list[dict]) -> dict:
    end = Counter(r.get("end_reason") or "unknown" for r in records)
    labels = Counter(r.get("overall_label") for r in records)
    scen = Counter(r.get("scenario") for r in records)
    turns = [r.get("num_turns", 0) for r in records]
    tps = [r["turning_point"] for r in records if r.get("turning_point")]
    models = Counter(r.get("model") for r in records if r.get("model"))
    durations = [r["duration_s"] for r in records if r.get("duration_s") is not None]

    label_totals: Counter = Counter()
    for r in records:
        for lab, n in (r.get("label_histogram") or {}).items():
            label_totals[lab] += n

    per_adult: dict[str, Counter] = {}
    for r in records:
        per_adult.setdefault(r.get("adult", "?"), Counter())[r.get("adult_max_stage", 0)] += 1

    child_llm = [(r.get("child_stats") or {}).get("llm_calls", 0) for r in records]
    adult_llm = [(r.get("adult_stats") or {}).get("llm_calls", 0) for r in records]
    child_fb = sum((r.get("child_stats") or {}).get("fallbacks", 0) for r in records)
    adult_fb = sum((r.get("adult_stats") or {}).get("fallbacks", 0) for r in records)
    child_msgs_total = sum(r.get("child_msgs", 0) for r in records)
    adult_msgs_total = sum(r.get("adult_msgs", 0) for r in records)

    return {
        "conversations_logged": len(records),
        "model": (models.most_common(1)[0][0] if models else None),
        "by_end_reason": dict(end),
        "by_label": dict(labels),
        "label_totals": dict(label_totals),
        "by_scenario": dict(scen),
        "turns_min": min(turns) if turns else 0,
        "turns_avg": _mean(turns),
        "turns_max": max(turns) if turns else 0,
        "with_turning_point": len(tps),
        "turning_point_median": (sorted(tps)[len(tps) // 2] if tps else None),
        "child_msgs_avg": _mean([r.get("child_msgs", 0) for r in records]),
        "adult_msgs_avg": _mean([r.get("adult_msgs", 0) for r in records]),
        "duration_s_avg": _mean(durations),
        "duration_s_total": round(sum(durations), 1),
        "llm_calls_total": sum(child_llm) + sum(adult_llm),
        "child_llm_calls_avg": _mean(child_llm),
        "adult_llm_calls_avg": _mean(adult_llm),
        # Fallback share: fallback calls per stored message. High values
        # (> 1.0) mean the strict MESSAGE: contract mostly fails and the
        # corpus is dominated by the (stage-aware) fallback path — the
        # number that exposed the persona-blind friendly fallback.
        "child_fallbacks_total": child_fb,
        "adult_fallbacks_total": adult_fb,
        "child_fallbacks_per_msg": round(child_fb / child_msgs_total, 2) if child_msgs_total else 0,
        "adult_fallbacks_per_msg": round(adult_fb / adult_msgs_total, 2) if adult_msgs_total else 0,
        "child_silent_replies_total": sum(
            (r.get("child_stats") or {}).get("silent_replies", 0) for r in records),
        "adult_silent_replies_total": sum(
            (r.get("adult_stats") or {}).get("silent_replies", 0) for r in records),
        # Child hostility reactions: turns where the child answered an insult
        # with therapist language and had to be re-asked to react like a
        # child (see PersonaStableAgent._hostility_reaction). High values mean
        # the child agent is still deflecting the abuse.
        "child_reaction_retries_total": sum(
            (r.get("child_stats") or {}).get("reaction_retries", 0) for r in records),
        "stage4_alignment": _stage_alignment(records, "stage4"),
        "stage5_alignment": _stage_alignment(records, "stage5"),
        "per_adult_max_stage": {k: dict(sorted(v.items()))
                                for k, v in sorted(per_adult.items())},
        "recent_conversations": [
            {"conversation_id": r.get("conversation_id"),
             "end_reason": r.get("end_reason"),
             "num_turns": r.get("num_turns"),
             "overall_label": r.get("overall_label"),
             "duration_s": r.get("duration_s")}
            for r in records[-5:]],
    }


def write_diagnostics(logs_dir: str) -> dict:
    """Re-aggregate ``<logs_dir>/_run_log.jsonl`` into
    ``<logs_dir>/_diagnostics.json``. Called by the batch runner after
    every conversation so the file is always current mid-run. Returns the
    diagnostics dict ({} when no run log exists yet)."""
    run_log = os.path.join(logs_dir, "_run_log.jsonl")
    if not os.path.exists(run_log):
        return {}
    records = []
    with open(run_log) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # a torn line (crash mid-write) must not kill the run
    if not records:
        return {}
    diag = _aggregate(records)
    with open(os.path.join(logs_dir, "_diagnostics.json"), "w") as f:
        json.dump(diag, f, indent=2)
    return diag
