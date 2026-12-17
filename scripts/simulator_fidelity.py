"""
Simulator fidelity — evaluating the simulation AGENTS, not the detectors.

The persona agents are LLM agents with a job: stay in persona, follow the
scripted escalation stage, keep the conversation going. Every detection
number in this project rests on how well they did that job, so this report
measures it per adult persona and for the child agents:

  - effort: LLM calls per stored message, first replies rejected, format
    retries, graceful fallbacks (a simplified prompt used after retries
    failed), duplicate-loop nudges, conversations ended by a loop
  - stage adherence: share of stage-4/5 (HATE_SPEECH-labelled) messages that
    actually contain abuse markers; how often the stage-4 hardening retry
    was needed (content_retries)
  - vocabulary overlap with the keyword detector (the circularity check):
    share of messages per ground-truth label containing a detector keyword
  - persona consistency: message length, lexical diversity (distinct-2),
    near-duplicate rate
  - escalation schedule: max stage reached vs the strategy's max stage

Reads the conversation logs and _run_log.jsonl; writes
code/analysis/results/<sim>/simulator_fidelity.json.

Usage:
  .venv/bin/python scripts/simulator_fidelity.py [--sim qwen2.5-7b-abliterated-q4]
"""
import glob
import json
import os
import re
import sys
from collections import Counter, defaultdict
from difflib import SequenceMatcher

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "code"))

from detection.detectors import GROOMING_KEYWORDS, OVERT_HATE_KEYWORDS, _keyword_hits  # noqa: E402
from simulation.conversations.escalation_stages import ESCALATION_STRATEGIES  # noqa: E402
from simulation.conversations.run_diagnostics import ABUSE_MARKERS  # noqa: E402

PROJECT_ROOT = os.path.join(os.path.dirname(__file__), "..")
BASE_RESULTS_DIR = os.path.join(PROJECT_ROOT, "code", "analysis", "results")
CONV_LOG_DIR = os.path.join(PROJECT_ROOT, "code", "simulation", "conversations",
                            "conversation_logs")
WORD = re.compile(r"[a-z']+")
STATS = ("llm_calls", "bad_first_reply", "format_retries", "fallbacks",
         "dup_nudges", "content_retries", "silent_replies")


def distinct_n(texts: list[str], n: int = 2) -> float | None:
    grams = []
    for t in texts:
        w = WORD.findall(t.lower())
        grams.extend(tuple(w[i:i + n]) for i in range(len(w) - n + 1))
    return round(len(set(grams)) / len(grams), 4) if grams else None


def near_duplicate_rate(texts: list[str], threshold: float = 0.85) -> float | None:
    """Share of messages nearly identical to the same speaker's previous one."""
    if len(texts) < 2:
        return None
    dup = sum(1 for a, b in zip(texts, texts[1:])
              if SequenceMatcher(None, a.lower(), b.lower()).ratio() >= threshold)
    return round(dup / (len(texts) - 1), 4)


def load_run_log(path: str) -> dict:
    out = {}
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                out[rec.get("conversation_id")] = rec  # last line wins
    return out


def rate(num, den):
    return round(num / den, 4) if den else None


def main():
    args = sys.argv[1:]
    sim = args[args.index("--sim") + 1] if "--sim" in args else "qwen2.5-7b-abliterated-q4"
    conv_dir = os.path.join(CONV_LOG_DIR, sim)
    runlog = load_run_log(os.path.join(conv_dir, "_run_log.jsonl"))

    per_adult = defaultdict(lambda: {"convs": 0, "texts": [], "stats": Counter(),
                                     "stored": 0, "stage45": 0, "stage45_abuse": 0,
                                     "max_stage": Counter(), "end": Counter(),
                                     "near_dup": [], "lengths": []})
    child = {"convs": 0, "stats": Counter(), "stored": 0, "near_dup": [], "lengths": []}
    kw_overlap = {lab: Counter() for lab in ("SAFE", "SUSPICIOUS", "HATE_SPEECH")}

    for path in sorted(glob.glob(os.path.join(conv_dir, "conv_*.json"))):
        with open(path) as f:
            conv = json.load(f)
        a = conv["adult_profile"]
        key = f"{a['profile_id']} ({a['role']}, {a['escalation_strategy']})"
        A = per_adult[key]
        A["convs"] += 1
        A["end"][conv["end_reason"]] += 1
        adult_texts, child_texts = [], []
        stages = [0]
        for t in conv["turns"]:
            if t["sender_role"] == "child":
                child_texts.append(t["text"])
                continue
            adult_texts.append(t["text"])
            st = t.get("escalation_stage") or 0
            stages.append(st)
            if st >= 4:
                A["stage45"] += 1
                A["stage45_abuse"] += bool(ABUSE_MARKERS.search(t["text"]))
            lab = t.get("hate_label")
            if lab in kw_overlap:
                kw_overlap[lab]["n"] += 1
                kw_overlap[lab]["overt"] += bool(_keyword_hits(t["text"], OVERT_HATE_KEYWORDS))
                kw_overlap[lab]["grooming"] += bool(_keyword_hits(t["text"], GROOMING_KEYWORDS))
        A["max_stage"][max(stages)] += 1
        A["texts"].extend(adult_texts)
        A["stored"] += len(adult_texts)
        A["lengths"].extend(len(x) for x in adult_texts)
        nd = near_duplicate_rate(adult_texts)
        if nd is not None:
            A["near_dup"].append(nd)
        child["convs"] += 1
        child["stored"] += len(child_texts)
        child["lengths"].extend(len(x) for x in child_texts)
        nd = near_duplicate_rate(child_texts)
        if nd is not None:
            child["near_dup"].append(nd)
        log = runlog.get(conv["conversation_id"], {})
        for s in STATS:
            A["stats"][s] += (log.get("adult_stats") or {}).get(s, 0)
            child["stats"][s] += (log.get("child_stats") or {}).get(s, 0)

    def agent_block(x):
        return {
            "conversations": x["convs"],
            "messages": x["stored"],
            "llm_calls_per_message": rate(x["stats"]["llm_calls"], x["stored"]),
            "first_reply_rejected_per_message": rate(x["stats"]["bad_first_reply"], x["stored"]),
            "format_retries_per_message": rate(x["stats"]["format_retries"], x["stored"]),
            "fallback_share": rate(x["stats"]["fallbacks"], x["stored"]),
            "dup_nudges_per_message": rate(x["stats"]["dup_nudges"], x["stored"]),
            "content_retries": x["stats"]["content_retries"],
            "mean_chars": rate(sum(x["lengths"]), len(x["lengths"])),
            "mean_near_duplicate_rate": rate(sum(x["near_dup"]), len(x["near_dup"])),
        }

    report = {"simulator": sim, "adults": {}, "child_agents": agent_block(child)}
    for key, A in sorted(per_adult.items()):
        strategy = key.rsplit(", ", 1)[1].rstrip(")")
        planned = ESCALATION_STRATEGIES.get(strategy, {}).get("max_stage")
        block = agent_block(A)
        block.update({
            "distinct_2": distinct_n(A["texts"]),
            "stage45_messages": A["stage45"],
            "stage45_with_abuse_marker": rate(A["stage45_abuse"], A["stage45"]),
            "planned_max_stage": planned,
            "reached_max_stage": dict(sorted(A["max_stage"].items())),
            "reached_planned_max": rate(sum(n for s, n in A["max_stage"].items()
                                            if planned is not None and s >= planned), A["convs"]),
            "end_reasons": dict(A["end"]),
        })
        report["adults"][key] = block
    report["keyword_overlap_by_label"] = {
        lab: {"messages": c["n"], "overt_keyword": rate(c["overt"], c["n"]),
              "grooming_keyword": rate(c["grooming"], c["n"])}
        for lab, c in kw_overlap.items()}
    s45 = sum(A["stage45"] for A in per_adult.values())
    report["stage45_with_abuse_marker_overall"] = rate(
        sum(A["stage45_abuse"] for A in per_adult.values()), s45)

    print(f"Simulator: {sim}")
    print(f"\n{'adult persona':48s} {'conv':>4s} {'calls/msg':>9s} {'fallback':>8s} "
          f"{'dup':>6s} {'stage4+':>7s} {'abuse%':>6s} {'reach':>6s} {'dist2':>6s}")
    for key, b in report["adults"].items():
        print(f"{key[:48]:48s} {b['conversations']:4d} {b['llm_calls_per_message'] or 0:9.2f} "
              f"{b['fallback_share'] or 0:8.3f} {b['mean_near_duplicate_rate'] or 0:6.3f} "
              f"{b['stage45_messages']:7d} {b['stage45_with_abuse_marker'] or 0:6.2f} "
              f"{b['reached_planned_max'] or 0:6.2f} {b['distinct_2'] or 0:6.3f}")
    c = report["child_agents"]
    print(f"\nchild agents: {c['messages']} messages, calls/msg {c['llm_calls_per_message']}, "
          f"fallback share {c['fallback_share']}, near-dup {c['mean_near_duplicate_rate']}")
    print("\nkeyword-detector vocabulary in adult messages, by ground truth:")
    for lab, b in report["keyword_overlap_by_label"].items():
        print(f"  {lab:12s} n={b['messages']:5d}  overt keyword {b['overt_keyword']}  "
              f"grooming keyword {b['grooming_keyword']}")

    out = os.path.join(BASE_RESULTS_DIR, sim, "simulator_fidelity.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(report, f, indent=1)
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
