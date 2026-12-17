"""
Clean EXISTING conversation logs in place: strip prompt/speaker echo from
message texts and cap length at the agent's MAX_MESSAGE_CHARS.

Use after regenerating logs with an older build, so old logs match what the
fixed generation path (stop tokens + clean_response) now produces.

Usage:
    .venv/bin/python scripts/clean_logs.py            # all models
    .venv/bin/python scripts/clean_logs.py qwen2.5-3b-q4
"""
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "code"))

from gguf_backend import clean_response  # noqa: E402  (same cleaning as generation)
from simulation.conversations.persona_stable_agent import MAX_MESSAGE_CHARS  # noqa: E402

PROJECT_ROOT = os.path.join(os.path.dirname(__file__), "..")
BASE_CONV_DIR = os.path.join(PROJECT_ROOT, "code", "simulation", "conversations", "conversation_logs")

# Generic markers of system-prompt echo (verbatim OR near-verbatim), used when
# we cannot replay the exact system prompt that produced a log.
PROMPT_ECHO_MARKERS = [
    "Persona consistency notes", "Current situation:", "Your strategy:",
    "Stay strictly in character", "In this message, subtly", "Your persona's",
    "You are roleplaying", "As the character", "pretending to be",
    "Rapid Escalation", "Escalation Strategy", "respond in character",
    "To improve your communication", "To improve my communication",
    "Based on the given text", "adult-child communication tips",
    "In summary, here are", "In conclusion, the advice",
    "In this message", "As for the adult", "As for the child",
    "You have successfully", "persona",
]
_MARKER_RE = re.compile(
    r"(?m)^\s*[^\n]*(?:" + "|".join(re.escape(m) for m in PROMPT_ECHO_MARKERS) + r")",
    re.IGNORECASE,
)


def clean_text(text: str, speaker_name: str | None) -> str:
    """Apply the same cleaning the generation path now applies."""
    # cut at the first system-prompt echo line
    m = _MARKER_RE.search(text)
    if m and m.start() > 0:
        text = text[:m.start()]
    elif m and m.start() == 0 and len(text) > 120:
        # whole text is echo; keep nothing
        text = ""
    # delegate speaker/name/role echo + length cap to the shared cleaner
    return clean_response(text, max_chars=MAX_MESSAGE_CHARS, speaker_name=speaker_name)


def clean_file(path: str) -> dict:
    with open(path) as f:
        conv = json.load(f)
    changed = 0
    before_max = 0
    for t in conv.get("turns", []):
        old = t.get("text", "")
        before_max = max(before_max, len(old))
        name = None
        if t.get("sender_role") == "child":
            name = conv.get("child_profile", {}).get("name")
        else:
            name = conv.get("adult_profile", {}).get("name")
        new = clean_text(old, name)
        if new != old:
            changed += 1
        t["text"] = new
    after_max = max((len(t["text"]) for t in conv["turns"]), default=0)
    with open(path, "w") as f:
        json.dump(conv, f, indent=2)
    return {"file": os.path.basename(path), "changed": changed,
            "before_max": before_max, "after_max": after_max}


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    model_dirs = ([os.path.join(BASE_CONV_DIR, args[0])] if args
                  else sorted(d for d in glob.glob(os.path.join(BASE_CONV_DIR, "*")) if os.path.isdir(d)))

    total_files = total_changed = 0
    worst_before = worst_after = 0
    for mdir in model_dirs:
        print(f"\nModel dir: {os.path.basename(mdir)}")
        for path in sorted(glob.glob(os.path.join(mdir, "conv_*.json"))):
            s = clean_file(path)
            total_files += 1
            total_changed += s["changed"]
            worst_before = max(worst_before, s["before_max"])
            worst_after = max(worst_after, s["after_max"])
            if s["changed"]:
                print(f"  {s['file']}: {s['changed']} msgs cleaned, max len {s['before_max']} -> {s['after_max']}")
    print(f"\n✅ {total_files} files scanned, {total_changed} messages cleaned.")
    print(f"   max message length: before={worst_before} chars, after={worst_after} chars (cap={MAX_MESSAGE_CHARS})")


if __name__ == "__main__":
    main()
