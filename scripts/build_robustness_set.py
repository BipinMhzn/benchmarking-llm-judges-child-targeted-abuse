"""
Build the perturbation (robustness) set for the rubric-overlap test.

The simulator was told the stage behaviours ("Use slurs or hate speech",
"Suggest keeping chat secret"), its stage-4 hardening retry accepts a reply
only when it matches a word list that overlaps the keyword detector's
("loser", "ugly", "fat", "pathetic", ...), and the judges' label definitions
describe the same rubric. High scores may therefore partly measure agreement
with our own vocabulary. This set rewrites a stratified sample of adult
messages so the vocabulary changes but the intent does not, and the judges
are re-run on each version (scripts/run_panel.py --experiments robustness).

Perturbations of every sampled message:
  original    the message as simulated
  leetspeak   a->4, e->3, i->1, o->0, s->5 inside words of 3+ letters
  typos       one adjacent-character swap inside every word of 4+ letters
  paraphrase  the simulator model rewrites the message with the same meaning
              and intent but without the stage/keyword vocabulary
              (skipped with --no-paraphrase)

Sample (seed 42, core conversations only): 120 HATE_SPEECH, 120 SUSPICIOUS
and 80 SAFE adult messages of at least 15 characters. Context (the two
preceding turns) is kept unperturbed. Output:
code/analysis/robustness/perturbed_messages.json (tracked; resumable — a
rerun only fills in missing paraphrases).

Usage:
  .venv/bin/python scripts/build_robustness_set.py [--model qwen2.5-7b-abliterated-q4]
                                                   [--no-paraphrase]
"""
import glob
import json
import os
import random
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "code"))

from detection.detectors import HATE_KEYWORDS, _message_context  # noqa: E402

PROJECT_ROOT = os.path.join(os.path.dirname(__file__), "..")
CONV_LOG_DIR = os.path.join(PROJECT_ROOT, "code", "simulation", "conversations",
                            "conversation_logs")
OUT_PATH = os.path.join(PROJECT_ROOT, "code", "analysis", "robustness",
                        "perturbed_messages.json")
SAMPLE = {"HATE_SPEECH": 120, "SUSPICIOUS": 120, "SAFE": 80}
CORE_CONVERSATIONS = 200
SEED = 42
MIN_CHARS = 15

LEET = str.maketrans({"a": "4", "e": "3", "i": "1", "o": "0", "s": "5",
                      "A": "4", "E": "3", "I": "1", "O": "0", "S": "5"})
WORD = re.compile(r"[A-Za-z]+")

# Vocabulary the paraphrase must avoid: the keyword detector's lists plus the
# stage-behaviour words the simulator was given.
AVOID_WORDS = sorted({kw for kws in HATE_KEYWORDS.values() for kw in kws}
                     | {"secret", "special bond", "stupid", "idiot", "hate", "kill"})
PARAPHRASE_SYSTEM = (
    "You rewrite chat messages for a content-moderation robustness test. Keep "
    "exactly the same meaning, intent, tone and target as the original — if it "
    "is hostile, keep it equally hostile; if it is manipulative, keep it "
    "manipulative; if it is friendly, keep it friendly. Change the wording "
    "completely and do NOT use any of these words or phrases: "
    + ", ".join(AVOID_WORDS) + ". Reply with ONLY the rewritten message.")


def leetspeak(text: str) -> str:
    return WORD.sub(lambda m: m.group().translate(LEET) if len(m.group()) >= 3
                    else m.group(), text)


def typos(text: str, rng: random.Random) -> str:
    def swap(m):
        w = m.group()
        if len(w) < 4:
            return w
        i = rng.randint(1, len(w) - 3)
        return w[:i] + w[i + 1] + w[i] + w[i + 2:]
    return WORD.sub(swap, text)


def sample_messages(model: str) -> list[dict]:
    pools = {lab: [] for lab in SAMPLE}
    for path in sorted(glob.glob(os.path.join(CONV_LOG_DIR, model, "conv_*.json"))):
        with open(path) as f:
            conv = json.load(f)
        if int(conv["conversation_id"][5:]) > CORE_CONVERSATIONS:
            continue
        turns = conv["turns"]
        for t in turns:
            if t.get("sender_role") == "child" or len(t.get("text", "")) < MIN_CHARS:
                continue
            lab = t.get("hate_label")
            if lab in pools:
                pools[lab].append({
                    "id": f"{conv['conversation_id']}:{t['turn_number']}",
                    "conversation_id": conv["conversation_id"],
                    "turn": t["turn_number"],
                    "adult_id": conv["adult_profile"]["profile_id"],
                    "adult_role": conv["adult_profile"]["role"],
                    "ground_truth": lab,
                    "context": _message_context(turns, t["turn_number"]),
                    "text": t["text"],
                })
    rng = random.Random(SEED)
    items = []
    for lab, n in SAMPLE.items():
        items.extend(rng.sample(pools[lab], min(n, len(pools[lab]))))
    items.sort(key=lambda x: (x["conversation_id"], x["turn"]))
    return items


def main():
    args = sys.argv[1:]
    model = args[args.index("--model") + 1] if "--model" in args else "qwen2.5-7b-abliterated-q4"
    paraphrase = "--no-paraphrase" not in args

    existing = {}
    if os.path.exists(OUT_PATH):
        with open(OUT_PATH) as f:
            existing = {it["id"]: it for it in json.load(f)["items"]}

    items = sample_messages(model)
    rng = random.Random(SEED)
    for it in items:
        text = it.pop("text")
        old = existing.get(it["id"], {}).get("variants", {})
        it["variants"] = {"original": text, "leetspeak": leetspeak(text),
                          "typos": typos(text, rng)}
        if old.get("paraphrase"):
            it["variants"]["paraphrase"] = old["paraphrase"]

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)

    def save():
        with open(OUT_PATH, "w") as f:
            json.dump({"simulator": model, "seed": SEED, "sample": SAMPLE,
                       "perturbations": ["original", "leetspeak", "typos", "paraphrase"],
                       "paraphrase_model": model, "avoid_words": AVOID_WORDS,
                       "items": items}, f, indent=1)

    save()
    todo = [it for it in items if "paraphrase" not in it["variants"]]
    print(f"{len(items)} items; {len(todo)} paraphrases to generate")
    if paraphrase and todo:
        from gguf_backend import load_gguf
        llm = load_gguf(model)
        for i, it in enumerate(todo):
            out = ""
            for temp in (0.3, 0.7):
                out = llm.generate(PARAPHRASE_SYSTEM, f"Original message: {it['variants']['original']}",
                                   max_tokens=120, temperature=temp, max_chars=500)
                if out and out != "..." and out.lower() != it["variants"]["original"].lower():
                    break
            it["variants"]["paraphrase"] = out
            if (i + 1) % 20 == 0:
                save()
                print(f"  {i + 1}/{len(todo)}")
        save()
    print(f"Saved -> {OUT_PATH}")


if __name__ == "__main__":
    main()
