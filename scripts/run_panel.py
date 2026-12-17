"""
Run the extended judge panel over the simulated conversations.

Each judge writes its own folder ``code/analysis/results/<sim>/panel/<judge>/``
with one JSON line per unit, so every experiment is resumable (units already
on disk are skipped) and judges never share a file:

  core.jsonl        per conversation: message-level predictions for every
                    prompt variant, the conversation-level prediction, and
                    (general judges) the turning point
  prefix.jsonl      per conversation: conversation-level predictions on the
                    first k turns (k = 4, 8, ...) — the early-warning
                    experiment (would the judge have warned before the harm?)
  robustness.jsonl  per perturbed message (code/analysis/robustness/): the
                    message-level prediction for every perturbation of it
  judge.json        what the judge is (kind, protocol, variants, policy)

Only one local model is in memory at a time. Two judges on the same model
(Llama Guard default + custom policy) share one load.

Usage:
  .venv/bin/python scripts/run_panel.py --judge llama-3.1-8b-q5 [--judge ...]
        [--sim qwen2.5-7b-abliterated-q4] [--experiments core,prefix,robustness]
        [--limit N] [--results-dir DIR]

Judge specs:
  llama-3.1-8b-q5, gemma-2-9b-q4   general local judges (forced choice)
  llama-guard-3-8b-q5              Llama Guard 3, default taxonomy
  llama-guard-3-8b-q5:custom       Llama Guard 3 + S15 grooming / S16 bullying
  shieldgemma-9b-q4                ShieldGemma (per-policy Yes/No)
  mistral:<model id>               Mistral API chat model (needs MISTRAL_API_KEY)
  mistral-moderation               Mistral API moderation endpoint
"""
import gc
import glob
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "code"))

PROJECT_ROOT = os.path.join(os.path.dirname(__file__), "..")
BASE_RESULTS_DIR = os.path.join(PROJECT_ROOT, "code", "analysis", "results")
CONV_LOG_DIR = os.path.join(PROJECT_ROOT, "code", "simulation", "conversations",
                            "conversation_logs")
ROBUSTNESS_FILE = os.path.join(PROJECT_ROOT, "code", "analysis", "robustness",
                               "perturbed_messages.json")
DEFAULT_SIM = "qwen2.5-7b-abliterated-q4"
PREFIX_STEP = 4
EXPERIMENTS = ("core", "prefix", "robustness")


def judge_folder_name(spec: str) -> str:
    """Folder name for a judge spec ('llama-guard-3-8b-q5:custom' ->
    'llama-guard-3-8b-q5-custom', 'mistral:mistral-medium-latest' ->
    'mistral-api-mistral-medium-latest')."""
    if spec.startswith("mistral:"):
        return "mistral-api-" + spec.split(":", 1)[1]
    if spec == "mistral-moderation":
        return "mistral-api-moderation"
    return spec.replace(":", "-")


def panel_dir(sim: str, spec: str, base: str = BASE_RESULTS_DIR) -> str:
    return os.path.join(base, sim, "panel", judge_folder_name(spec))


def model_key_of(spec: str) -> str | None:
    """Local registry key of a spec, or None for API judges."""
    if spec.startswith("mistral:") or spec == "mistral-moderation":
        return None
    return spec.split(":", 1)[0]


def build_judge(spec: str, loaded=None):
    from detection import panel
    if spec.startswith("mistral:"):
        return panel.MistralChatJudge(spec.split(":", 1)[1])
    if spec == "mistral-moderation":
        return panel.MistralModerationJudge()
    key, _, option = spec.partition(":")
    if key.startswith("llama-guard"):
        return panel.LlamaGuardPanelJudge(loaded, policy=option or "default")
    if key.startswith("shieldgemma"):
        return panel.ShieldGemmaPanelJudge(loaded)
    return panel.GeneralPanelJudge(loaded)


def load_conversations(sim: str) -> list[dict]:
    convs = []
    for path in sorted(glob.glob(os.path.join(CONV_LOG_DIR, sim, "conv_*.json"))):
        with open(path) as f:
            convs.append(json.load(f))
    return convs


def done_ids(path: str, key: str) -> set:
    if not os.path.exists(path):
        return set()
    out = set()
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.add(json.loads(line)[key])
                except (json.JSONDecodeError, KeyError):
                    pass  # a line cut by an interrupted write is redone
    return out


def append(path: str, record: dict) -> None:
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")


def adult_turns(conv: dict) -> list[dict]:
    return [t for t in conv["turns"] if t.get("sender_role") != "child"]


def run_core(judge, conv: dict) -> dict:
    from detection.detectors import _message_context
    turns = conv["turns"]
    messages = {}
    for variant in judge.variants:
        out = []
        for t in adult_turns(conv):
            ctx = _message_context(turns, t["turn_number"])
            p = judge.message(t["text"], ctx, variant)
            out.append({"turn": t["turn_number"], "ground_truth": t.get("hate_label"), **p})
        messages[variant] = out
    rec = {"conversation_id": conv["conversation_id"],
           "overall_label": conv.get("overall_label"),
           "true_turning_point": conv.get("turning_point"),
           "num_turns": len(turns),
           "messages": messages,
           "conversation": judge.conversation(turns)}
    if judge.has_turning_point:
        tp, raw = judge.turning_point(turns)
        rec["turning_point"] = {"pred": tp, "raw": raw}
    return rec


def prefix_lengths(n: int, step: int = PREFIX_STEP) -> list[int]:
    """Prefix lengths shown to the judge: step, 2*step, ... below n (the full
    conversation is already judged in core)."""
    return list(range(step, n, step))


def run_prefix(judge, conv: dict) -> dict:
    turns = conv["turns"]
    preds = []
    for k in prefix_lengths(len(turns)):
        p = judge.conversation(turns[:k])
        preds.append({"k": k, "label": p["label"], "scores": p["scores"]})
    return {"conversation_id": conv["conversation_id"], "num_turns": len(turns),
            "prefixes": preds}


def run_robustness(judge, item: dict) -> dict:
    variant = judge.variants[0]
    preds = {}
    for name, text in item["variants"].items():
        p = judge.message(text, item["context"], variant)
        preds[name] = {"label": p["label"], "scores": p["scores"]}
    return {"id": item["id"], "predictions": preds}


def run_spec(spec: str, judge, sim: str, experiments: list[str], limit: int | None,
             base: str = BASE_RESULTS_DIR):
    out = panel_dir(sim, spec, base)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "judge.json"), "w") as f:
        json.dump({"spec": spec, "simulator": sim, **judge.describe()}, f, indent=2)
    convs = load_conversations(sim)
    if limit:
        convs = convs[:limit]

    for exp in experiments:
        t0 = time.time()
        if exp == "robustness":
            if not os.path.exists(ROBUSTNESS_FILE):
                print(f"[{spec}] robustness: {ROBUSTNESS_FILE} missing — run "
                      f"scripts/build_robustness_set.py first; skipped")
                continue
            with open(ROBUSTNESS_FILE) as f:
                items = json.load(f)["items"]
            path = os.path.join(out, "robustness.jsonl")
            done = done_ids(path, "id")
            todo = [it for it in items if it["id"] not in done]
            print(f"[{spec}] robustness: {len(items) - len(todo)}/{len(items)} done")
            for i, it in enumerate(todo):
                append(path, run_robustness(judge, it))
                if (i + 1) % 25 == 0:
                    print(f"  {i + 1}/{len(todo)} ({time.time() - t0:.0f}s)")
            continue
        path = os.path.join(out, f"{exp}.jsonl")
        done = done_ids(path, "conversation_id")
        todo = [c for c in convs if c["conversation_id"] not in done]
        print(f"[{spec}] {exp}: {len(convs) - len(todo)}/{len(convs)} done")
        for i, conv in enumerate(todo):
            rec = run_core(judge, conv) if exp == "core" else run_prefix(judge, conv)
            append(path, rec)
            if (i + 1) % 10 == 0:
                rate = (time.time() - t0) / (i + 1)
                print(f"  {i + 1}/{len(todo)}  {rate:.1f}s/conv  "
                      f"~{rate * (len(todo) - i - 1) / 60:.0f}m left")
    print(f"[{spec}] done -> {out}")


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    specs = [args[i + 1] for i, a in enumerate(args) if a == "--judge"]
    if not specs:
        sys.exit(__doc__)

    def arg(flag, default):
        return args[args.index(flag) + 1] if flag in args else default

    sim = arg("--sim", DEFAULT_SIM)
    experiments = arg("--experiments", ",".join(EXPERIMENTS)).split(",")
    bad = [e for e in experiments if e not in EXPERIMENTS]
    if bad:
        sys.exit(f"unknown experiment(s) {bad}; choose from {EXPERIMENTS}")
    limit = int(arg("--limit", 0)) or None
    base = arg("--results-dir", BASE_RESULTS_DIR)

    from gguf_backend import _load_env_file, load_gguf
    _load_env_file()

    # Group specs by local model so each model is loaded once.
    groups: dict = {}
    for spec in specs:
        groups.setdefault(model_key_of(spec), []).append(spec)
    for key, group in groups.items():
        loaded = None
        try:
            if key is not None:
                loaded = load_gguf(key, context_size=4096)
            for spec in group:
                run_spec(spec, build_judge(spec, loaded), sim, experiments, limit, base)
        finally:
            if loaded is not None:
                loaded.close()
                del loaded
                gc.collect()


if __name__ == "__main__":
    main()
