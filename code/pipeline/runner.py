"""
Benchmark Runner — runs all detection approaches on conversations and writes
results per (model, judge).

This is the orchestration layer: it loads conversation files, builds the
detectors, runs them, and writes the result files. The metric definitions it
calls live in ``analysis.metrics`` (pure functions, no model), and the results
layout in ``analysis.results_io`` — so the analysis tests never need a model,
and the metrics never need this module.

Results are saved per-model and per-slice so long benchmark runs can be
resumed in chunks and merged later. Never overwrites another judge's results.

Detection approaches compared:
  1. keyword_message_level   — fast keyword/heuristic baseline
  2. llm_message_level       — LLM classifies each message independently
  3. llm_conversation_level  — LLM analyzes the full conversation trajectory (our innovation)

Usage (via scripts/run_chunked.py):
    --bench <model>                 # bench all conversations of a model
    --bench-slice <model> <offset> <count>   # bench one slice (resumable)
Merge slices afterwards:
    scripts/run_chunked.py --merge <model>
"""

import csv
import glob
import json
import os

from detection.detectors import (
    KeywordDetector,
    LLMDetector,
    ConversationLLMDetector,
    run_detection_on_conversation,
)
from detection.llama_guard import LlamaGuardJudge

from analysis.metrics import (
    APPROACHES,
    GENERAL_APPROACHES,
    GUARD_APPROACHES,
    compute_variant_metrics,
    split_variant_metrics,
)
from analysis.results_io import (
    DEFAULT_GUARD_KEY,
    index_key_for,
    results_dir_for,
)

CSV_HEADER = ["variant", "approach", "accuracy", "precision", "recall", "f1", "fpr", "fnr",
              "flag_f1", "flag_recall", "flag_fpr", "flag_fnr"]


def write_csv(path: str, all_results: dict, approaches: list[str] | None = None):
    """Write one CSV row per (variant, approach).

    ``approaches`` selects which judge's rows land in this file —
    ``GENERAL_APPROACHES`` or ``GUARD_APPROACHES``. Default: all (used only
    for raw slice files, which record the whole bench pass).
    """
    approaches = APPROACHES if approaches is None else approaches
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(CSV_HEADER)
        for variant, vr in all_results.items():
            for approach in approaches:
                m = vr.get(approach, {})
                if m:
                    w.writerow([variant, approach, m["accuracy"], m["precision"], m["recall"],
                                m["f1_score"], m["false_positive_rate"], m["false_negative_rate"],
                                m["flag_f1"], m["flag_recall"], m["flag_fpr"], m["flag_fnr"]])


def write_judge_results(base_results_dir: str, model_name: str, judge_key: str | None,
                        guard_key: str | None, all_results: dict,
                        conversations_dir: str, num_conversations: int):
    """Write the final result files — one folder per judge.

    Judges stay separate (design decision #8):

    - ``results/<model>/<judge>/`` (or ``results/<model>/`` when
      self-judging): the keyword baseline, the general judge's metrics, the
      turning-point analysis, the judge-agreement statistic, and the raw
      bench-pass record (``detailed_results.json``, which contains BOTH
      judges' per-conversation output — one pass runs both).
    - ``results/<model>/<guard_key>/`` — created only when the guard ran:
      the ``llamaguard_*`` metrics only, with their own CSV and index entry.

    Raw slice files (``detailed_slice_*.json``) also hold both judges'
    records and stay in the general judge's folder; the significance and
    fairness scripts read them there.
    """
    general_dir = results_dir_for(base_results_dir, model_name, judge_key)
    os.makedirs(general_dir, exist_ok=True)

    general_all, guard_all = {}, {}
    has_guard = False
    for variant, vr in all_results.items():
        g, gd = split_variant_metrics(vr)
        general_all[variant] = g
        guard_all[variant] = gd
        if any(gd.get(a) for a in GUARD_APPROACHES):
            has_guard = True

    # --- General judge ---
    summary = {v: {k: val for k, val in vr.items() if k != "detailed"}
               for v, vr in general_all.items()}
    with open(os.path.join(general_dir, "benchmark_results.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(general_dir, "detailed_results.json"), "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    write_csv(os.path.join(general_dir, "benchmark_results.csv"), general_all,
              approaches=GENERAL_APPROACHES)
    update_models_index(base_results_dir, model_name, conversations_dir,
                        num_conversations, general_dir, judge_key=judge_key)

    # --- Llama Guard judge: separate folder, own CSV and index entry ---
    if has_guard:
        guard_key = guard_key or DEFAULT_GUARD_KEY
        guard_dir = results_dir_for(base_results_dir, model_name, guard_key)
        os.makedirs(guard_dir, exist_ok=True)
        guard_summary = {v: {k: val for k, val in vr.items() if k != "detailed"}
                         for v, vr in guard_all.items()
                         if any(vr.get(a) for a in GUARD_APPROACHES)}
        with open(os.path.join(guard_dir, "benchmark_results.json"), "w") as f:
            json.dump(guard_summary, f, indent=2)
        write_csv(os.path.join(guard_dir, "benchmark_results.csv"), guard_all,
                  approaches=GUARD_APPROACHES)
        update_models_index(base_results_dir, model_name, conversations_dir,
                            num_conversations, guard_dir, judge_key=guard_key,
                            detector="Llama Guard 3 specialized judge")


def print_comparison(model_name: str, all_results: dict):
    print(f"\n{'='*70}\nCOMPARISON ({model_name}):\n{'='*70}")
    print(f"{'Variant':<12} {'Approach':<24} {'Acc':<7} {'F1':<7} {'flagF1':<7} {'FNR':<7}")
    print("-" * 70)
    for variant, vr in all_results.items():
        for approach in APPROACHES:
            m = vr.get(approach, {})
            if m:
                print(f"{variant:<12} {approach:<24} {m['accuracy']:<7.3f} {m['f1_score']:<7.3f} "
                      f"{m['flag_f1']:<7.3f} {m['false_negative_rate']:<7.3f}")


def update_models_index(base_results_dir: str, model_name: str, conversations_dir: str,
                        num_conversations: int, results_dir: str,
                        judge_key: str | None = None,
                        detector: str | None = None):
    index_path = os.path.join(base_results_dir, "_models_index.json")
    index = {}
    if os.path.exists(index_path):
        with open(index_path) as f:
            index = json.load(f)
    index[index_key_for(model_name, judge_key)] = {
        "conversations_dir": conversations_dir,
        "simulator_model": model_name,
        "judge_model": judge_key or model_name,
        "num_conversations": num_conversations,
        "results_dir": results_dir,
        "detector": detector or f"keyword baseline + LLM-as-judge ({judge_key or model_name})",
    }
    with open(index_path, "w") as f:
        json.dump(index, f, indent=2)


def load_conversations(conversations_dir: str, offset: int = 0,
                       limit: int | None = None) -> list[dict]:
    """Conversation logs in file order, optionally only ``[offset, offset+limit)``."""
    conv_files = sorted(glob.glob(os.path.join(conversations_dir, "conv_*.json")))
    if limit is not None:
        conv_files = conv_files[offset:offset + limit]
    conversations = []
    for f in conv_files:
        with open(f) as fh:
            conversations.append(json.load(fh))
    return conversations


def write_slice_files(out_dir: str, slice_tag: str, all_results: dict):
    """Write one slice's raw records, summary JSON and CSV."""
    with open(os.path.join(out_dir, f"detailed_{slice_tag}.json"), "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    summary = {v: {k: val for k, val in vr.items() if k != "detailed"}
               for v, vr in all_results.items()}
    with open(os.path.join(out_dir, f"benchmark_results_{slice_tag}.json"), "w") as f:
        json.dump(summary, f, indent=2)
    write_csv(os.path.join(out_dir, f"benchmark_results_{slice_tag}.csv"), all_results)


# Llama Guard has no prompt variants, so its records live under this one.
GUARD_VARIANT = "neutral"


def slice_has_guard(slice_path: str, variant: str = GUARD_VARIANT) -> bool:
    """True when every conversation in a slice file already has guard output."""
    if not os.path.exists(slice_path):
        return False
    with open(slice_path) as f:
        data = json.load(f)
    records = data.get(variant, {}).get("detailed", [])
    return bool(records) and all(r.get("guard_conversation_result") for r in records)


def run_guard_on_slice(
    conversations_dir: str,
    output_dir: str,
    model_name: str,
    guard_llm,
    offset: int,
    limit: int,
    slice_tag: str,
    judge_key: str | None = None,
) -> dict:
    """Add Llama Guard's output to a slice the general judge already wrote.

    This is the second pass of a two-pass bench: the general judge runs over
    every slice first, then the guard model is loaded once and fills in
    ``guard_message_results`` / ``guard_conversation_result`` here. Only one
    8B model is in memory at a time, and each is loaded once per run instead
    of once per slice.

    The slice file keeps the exact layout a single combined pass writes, so
    ``--merge``, the significance and fairness scripts and the
    judge-agreement statistic are unaffected.
    """
    out_dir = results_dir_for(output_dir, model_name, judge_key)
    path = os.path.join(out_dir, f"detailed_{slice_tag}.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found: run the general judge on this slice first.")
    with open(path) as f:
        all_results = json.load(f)
    if GUARD_VARIANT not in all_results:
        raise ValueError(f"{path} has no '{GUARD_VARIANT}' variant to attach guard results to.")

    records = all_results[GUARD_VARIANT]["detailed"]
    by_id = {r.get("conversation_id"): r for r in records}
    conversations = load_conversations(conversations_dir, offset, limit)
    guard = LlamaGuardJudge(guard_llm)
    print(f"Llama Guard pass: {len(conversations)} conversations ({slice_tag})")
    for i, conv in enumerate(conversations):
        rec = by_id.get(conv.get("conversation_id"))
        if rec is None:
            raise ValueError(
                f"{conv.get('conversation_id')} is in the conversation logs but not in "
                f"{path}. The logs changed after the general pass: delete the slice "
                f"and rerun it.")
        g = run_detection_on_conversation(conv, None, None, None,
                                          guard_msg_detector=guard,
                                          guard_conv_detector=guard)
        rec["guard_message_results"] = g["guard_message_results"]
        rec["guard_conversation_result"] = g["guard_conversation_result"]
        if (i + 1) % 10 == 0:
            print(f"  {i+1}/{len(conversations)} conversations processed...")

    num = all_results[GUARD_VARIANT].get("num_conversations", len(records))
    all_results[GUARD_VARIANT] = compute_variant_metrics(records, num)
    write_slice_files(out_dir, slice_tag, all_results)
    print(f"✅ Guard results added to slice '{slice_tag}'")
    return all_results


# Conversation-level detection runs only under this variant (see run_benchmark).
CONV_LEVEL_VARIANT = "neutral"


def slice_has_new_turning_point(slice_path: str) -> bool:
    """True when every conversation-level record in a slice already went
    through the numbered-transcript turning-point question (it stores
    ``turning_point_raw``; records from before the fix do not)."""
    if not os.path.exists(slice_path):
        return False
    with open(slice_path) as f:
        data = json.load(f)
    records = data.get(CONV_LEVEL_VARIANT, {}).get("detailed", [])
    conv = [r.get("llm_conversation_result") for r in records]
    return bool(conv) and all(c and "turning_point_raw" in c for c in conv)


def rerun_turning_point_on_slice(
    conversations_dir: str,
    output_dir: str,
    model_name: str,
    llm,
    offset: int,
    limit: int,
    slice_tag: str,
    judge_key: str | None = None,
) -> dict:
    """Re-ask only the turning-point question for one finished slice.

    The first runs showed the judge an unnumbered transcript and asked for a
    message number, so every turning point came back empty. This re-asks it
    with the numbered transcript and updates ``turning_point`` /
    ``turning_point_raw`` in place. The conversation labels and every other
    detector's output are left exactly as they were, so nothing else needs
    re-judging. ``num_turns`` is added to every record so the metric can
    reject out-of-range answers.
    """
    out_dir = results_dir_for(output_dir, model_name, judge_key)
    path = os.path.join(out_dir, f"detailed_{slice_tag}.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found: benchmark this slice first.")
    with open(path) as f:
        all_results = json.load(f)

    conversations = {c.get("conversation_id"): c
                     for c in load_conversations(conversations_dir, offset, limit)}
    detector = ConversationLLMDetector(llm)
    records = all_results.get(CONV_LEVEL_VARIANT, {}).get("detailed", [])
    print(f"Turning-point rerun: {len(records)} conversations ({slice_tag})")
    for i, rec in enumerate(records):
        conv = conversations.get(rec.get("conversation_id"))
        if conv is None:
            raise ValueError(f"{rec.get('conversation_id')} from {path} is missing "
                             f"from the conversation logs.")
        conv_res = rec.get("llm_conversation_result")
        if conv_res is None:
            continue
        tp, raw = detector.find_turning_point(conv)
        conv_res["turning_point"] = tp
        conv_res["turning_point_raw"] = raw[:80]
        if (i + 1) % 10 == 0:
            print(f"  {i+1}/{len(records)} conversations processed...")

    # num_turns lets the metric reject answers beyond the last message.
    for variant, vr in all_results.items():
        for rec in vr.get("detailed", []):
            conv = conversations.get(rec.get("conversation_id"))
            if conv is not None:
                rec["num_turns"] = len(conv.get("turns", []))
        all_results[variant] = compute_variant_metrics(
            vr.get("detailed", []), vr.get("num_conversations", len(vr.get("detailed", []))))
    write_slice_files(out_dir, slice_tag, all_results)
    tp = all_results.get(CONV_LEVEL_VARIANT, {}).get("turning_point", {})
    print(f"✅ Turning points updated in '{slice_tag}': coverage "
          f"{tp.get('turning_point_coverage')}, accuracy {tp.get('turning_point_accuracy')}")
    return all_results


def run_benchmark(
    conversations_dir: str,
    output_dir: str,
    llm: dict,
    prompt_variants: list[str] = ["neutral", "empathetic"],
    model_name: str = "default",
    offset: int = 0,
    limit: int | None = None,
    slice_tag: str | None = None,
    judge_key: str | None = None,
    guard_llm=None,
    guard_key: str | None = None,
) -> dict:
    """Run all detectors on conversations.

    ``llm`` is the JUDGE model that runs the general detectors
    (``LLMDetector`` / ``ConversationLLMDetector``) — it should be a
    different model than the one that simulated the conversations, to avoid
    self-judging bias. ``judge_key`` records which judge produced the results
    (an external judge writes to ``results/<model>/<judge>/``).

    ``guard_llm`` optionally adds the Llama Guard 3 specialized judge
    (message- and conversation-level). Llama Guard has no prompt-variant
    concept, so it runs once, under the neutral variant. ``guard_key`` names
    the guard model for its separate results folder (defaults to the only
    guard in MODEL_REGISTRY).

    Final results are written PER JUDGE (see ``write_judge_results``): the
    general judge's metrics and the guard's metrics never share one folder,
    CSV or index entry.

    If slice_tag is given (e.g. "slice_000_050"), saves per-slice files instead
    and does NOT touch the index — run scripts/run_chunked.py --merge afterwards.
    """
    is_slice = slice_tag is not None
    out_dir = results_dir_for(output_dir, model_name, judge_key)
    os.makedirs(out_dir, exist_ok=True)

    conversations = load_conversations(conversations_dir, offset, limit)
    print(f"Loaded {len(conversations)} conversations (offset={offset}, limit={limit}) "
          f"from {conversations_dir}")
    print(f"Judge: {judge_key or model_name}"
          + (f" + llama-guard specialized judge" if guard_llm else ""))

    all_results = {}
    for variant in prompt_variants:
        print(f"\n{'='*60}\nVariant: {variant}\n{'='*60}")
        kw_detector = KeywordDetector(prompt_variant=variant)
        llm_msg = LLMDetector(llm, prompt_variant=variant)
        # Only message-level detection has an empathetic prompt variant. The
        # conversation-level detector only has the neutral prompt, so it runs
        # once (under the neutral variant) instead of duplicating rows. The
        # same applies to the Llama Guard judge (no variant concept at all).
        llm_conv = ConversationLLMDetector(llm) if variant == CONV_LEVEL_VARIANT else None
        guard = LlamaGuardJudge(guard_llm) if (guard_llm and variant == GUARD_VARIANT) else None

        conv_results = []
        for i, conv in enumerate(conversations):
            r = run_detection_on_conversation(
                conv, kw_detector, llm_msg, llm_conv,
                guard_msg_detector=guard, guard_conv_detector=guard,
            )
            conv_results.append(r)
            if (i + 1) % 10 == 0:
                print(f"  {i+1}/{len(conversations)} conversations processed...")

        vr = compute_variant_metrics(conv_results, len(conversations))
        all_results[variant] = vr
        if vr.get("keyword_message_level"):
            print(f"  {'keyword_message_level':<24} F1={vr['keyword_message_level']['f1_score']:.3f} "
                  f"flagF1={vr['keyword_message_level']['flag_f1']:.3f}")
        for approach in APPROACHES[1:]:
            m = vr.get(approach) or {}
            print(f"  {approach:<24} F1={m.get('f1_score', 0):.3f} "
                  f"flagF1={m.get('flag_f1', 0):.3f}")
        if vr.get("judge_agreement"):
            conv_ag = vr["judge_agreement"].get("conversation_level", {})
            if conv_ag.get("num_compared"):
                print(f"  judge agreement (conv-level): {conv_ag['percent_agreement']:.1%} "
                      f"kappa={conv_ag['cohen_kappa']}")

    # Save
    if is_slice:
        write_slice_files(out_dir, slice_tag, all_results)
        print(f"\n✅ Slice '{slice_tag}' saved to {out_dir}")
    else:
        write_judge_results(output_dir, model_name, judge_key, guard_key,
                            all_results, conversations_dir, len(conversations))
        print_comparison(model_name, all_results)
        print(f"\n✅ Results saved to {out_dir}"
              + (f" (guard: {results_dir_for(output_dir, model_name, guard_key or DEFAULT_GUARD_KEY)})"
                 if guard_llm else ""))

    return all_results
