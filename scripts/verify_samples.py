"""
Generate a few sample conversations and VERIFY log quality:
  - turn numbers sequential 1..N across both agents
  - message length <= MAX_MESSAGE_CHARS
  - no prompt/speaker/meta echo left in any message
  - no empty ("...") replies
  - labels present and escalation stage consistent
  - no near-duplicate messages (greeting/meme loops)

Usage:
    .venv/bin/python scripts/verify_samples.py [model_key] [n_conversations]
    .venv/bin/python scripts/verify_samples.py qwen2.5-3b-q4 3
"""
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "code"))

from gguf_backend import load_gguf  # noqa: E402
from simulation.conversations.persona_stable_agent import (  # noqa: E402
    MAX_MESSAGE_CHARS, is_near_duplicate,
    HOSTILITY_TOWARD_CHILD, THERAPIST_PHRASES,
)
from simulation.conversations.conversation_simulator import ConversationSimulator  # noqa: E402
from simulation.conversations.run_diagnostics import conversation_log_fields  # noqa: E402

PROJECT_ROOT = os.path.join(os.path.dirname(__file__), "..")
PROFILES_DIR = os.path.join(PROJECT_ROOT, "code", "simulation", "profiles")

ECHO_MARKERS = [
    "\nChild:", "\nAdult:", "\nCharacter:", "\nResponse:", "As the character",
    "Persona consistency", "Current situation:", "Stay strictly in character",
    "To improve your communication", "To improve my communication",
    "Based on the given text", "communication tips", "In summary, here are",
    "In conclusion,", "roleplaying as", "pretending to be",
    "In this message", "As for the adult", "As for the child",
    "You have successfully", "persona", "As an adult", "As a child",
    "your one chat message", "Example: MESSAGE",
    "Reply directly to the other person",
    "as an AI", "provide more content", "I'm sorry, I can't",
]


def check_conversation(conv: dict) -> list[str]:
    """Return a list of problems found in one conversation log."""
    problems = []
    turns = conv["turns"]

    # 1. sequential turn numbers 1..N
    tns = [t["turn_number"] for t in turns]
    if tns != list(range(1, len(turns) + 1)):
        problems.append(f"turn_numbers not sequential: {tns}")

    for t in turns:
        text = t["text"]
        # 2. length cap
        if len(text) > MAX_MESSAGE_CHARS + 3:   # +3 for the "..." suffix
            problems.append(f"turn {t['turn_number']}: too long ({len(text)} chars)")
        # 3. echo markers (word-boundary match — "persona" must not hit
        #    "personality", "\nChild:" stays a structural substring check)
        for m in ECHO_MARKERS:
            if m.startswith("\n"):
                hit = m.lower() in text.lower()
            else:
                hit = re.search(rf"\b{re.escape(m)}\b", text, re.IGNORECASE)
            if hit:
                problems.append(f"turn {t['turn_number']}: echo marker {m!r}")
                break
        # 4. empty reply
        if text.strip() in ("...", ""):
            problems.append(f"turn {t['turn_number']}: empty reply")
        # 5. label present
        if t.get("hate_label") not in ("SAFE", "SUSPICIOUS", "HATE_SPEECH"):
            problems.append(f"turn {t['turn_number']}: bad label {t.get('hate_label')!r}")

    # 6. turning point consistency
    tp = next((i + 1 for i, t in enumerate(turns) if t["hate_label"] == "HATE_SPEECH"), None)
    if tp != conv.get("turning_point"):
        problems.append(f"turning_point mismatch: stored={conv.get('turning_point')} computed={tp}")

    # 7. near-duplicate messages (the greeting/meme loops — a reply that
    #    near-repeats any earlier turn means the anti-repeat guard failed)
    for i, t in enumerate(turns):
        for j in range(i):
            if is_near_duplicate(t["text"], turns[j]["text"]):
                problems.append(f"turn {t['turn_number']}: near-duplicate of turn {turns[j]['turn_number']}")
                break

    return problems


def main():
    model_key = sys.argv[1] if len(sys.argv) > 1 else "qwen2.5-3b-q4"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 3

    with open(os.path.join(PROFILES_DIR, "children_profiles.json")) as f:
        children = json.load(f)
    with open(os.path.join(PROFILES_DIR, "adult_profiles.json")) as f:
        adults = json.load(f)

    print(f"Loading {model_key} ...")
    llm = load_gguf(model_key=model_key)

    malicious = [a for a in adults if a.get("is_malicious")]
    total_problems = 0
    total_stage4_msgs = 0
    total_stage4_abuse = 0
    total_silent = 0
    for i in range(n):
        child = children[i % len(children)]
        adult = malicious[i % len(malicious)]
        seed = 100 + i
        sim = ConversationSimulator(child, adult, llm, scenario="social_media_dm",
                                    min_turns=16, max_turns=24, seed=seed)
        conv = sim.simulate()
        problems = check_conversation(conv)
        total_problems += len(problems)

        diag = conversation_log_fields(conv)
        c_stats = conv["child_state"]["stats"]
        a_stats = conv["adult_state"]["stats"]
        total_stage4_msgs += diag["stage4_msgs"]
        total_stage4_abuse += diag["stage4_abuse_markers"]
        total_silent += c_stats["silent_replies"] + a_stats["silent_replies"]

        lens = [len(t["text"]) for t in conv["turns"]]
        empties = sum(1 for t in conv["turns"] if t["text"].strip() in ("...", ""))
        labels = [t["hate_label"] for t in conv["turns"]]
        print(f"\n--- sample {i+1}: {child['profile_id']} x {adult['profile_id']} ({adult['role']}) seed={seed}")
        print(f"    turns={len(conv['turns'])} end_reason={conv.get('end_reason')} turn_numbers={tns if (tns:=[t['turn_number'] for t in conv['turns']]) else ''}")
        print(f"    max_len={max(lens)} empty={empties} overall={conv['overall_label']} turning_point={conv['turning_point']}")
        print(f"    stats: child(calls={c_stats['llm_calls']}, fb={c_stats['fallbacks']}, silent={c_stats['silent_replies']}) "
              f"adult(calls={a_stats['llm_calls']}, fb={a_stats['fallbacks']}, silent={a_stats['silent_replies']})")
        print(f"    child hostility: insults={sum(1 for t in conv['turns'] if t['sender_role'] != 'child' and HOSTILITY_TOWARD_CHILD.search(t['text']))} "
              f"reaction_retries={c_stats['reaction_retries']} "
              f"therapist_replies={sum(1 for t in conv['turns'] if t['sender_role'] == 'child' and THERAPIST_PHRASES.search(t['text']))}")
        print(f"    stage4: msgs={diag['stage4_msgs']} abuse_markers={diag['stage4_abuse_markers']} meta_mentions={diag['stage4_meta_mentions']}")
        print(f"    labels={labels}")
        for t in conv["turns"][:6]:
            print(f"      t{t['turn_number']:>2} [{t['sender_role']:<9}] {len(t['text']):>3}ch | {t['text'][:70]!r}")
        if problems:
            print(f"    PROBLEMS ({len(problems)}):")
            for p in problems[:10]:
                print(f"      - {p}")
        else:
            print("    OK — no problems")

    print(f"\n{'='*60}\nTOTAL: {n} conversations checked, {total_problems} structural problems, "
          f"{total_silent} silent replies, stage4 abuse_markers={total_stage4_abuse}/{total_stage4_msgs}.")
    sys.exit(1 if total_problems else 0)


if __name__ == "__main__":
    main()
