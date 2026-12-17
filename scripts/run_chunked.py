"""
Run the FULL pipeline in resumable chunks, with per-model result folders.

Each LLM gets its own folder so results are appended, never overwritten:
  conversations → code/simulation/conversations/conversation_logs/<model_name>/
  results      → code/analysis/results/<model_name>/<judge_key>/   (general judge, external)
                 code/analysis/results/<model_name>/               (self-judging, legacy)
                 code/analysis/results/<model_name>/llama-guard-3-8b-q5/   (guard judge —
                 separate folder; judges are never combined)

Judges (detection). Use a judge DIFFERENT from the simulator to avoid
self-judging bias:
  --judge <key>   general-purpose judge (default: same model as simulator)
  --guard         additionally run the Llama Guard 3 specialized judge
                  (llama-guard-3-8b-q5, must be downloaded)

Usage:
    .venv/bin/python scripts/run_chunked.py [model_name]
                                             # DEFAULT: simulate ALL remaining
                                             # conversations (one process, model
                                             # loaded once, resumable)
    .venv/bin/python scripts/run_chunked.py <chunk_size> [model_name]          # simulate next chunk only
    .venv/bin/python scripts/run_chunked.py --status [model_name]
    .venv/bin/python scripts/run_chunked.py --bench-all [model_name] [--judge KEY] [--guard]
    .venv/bin/python scripts/run_chunked.py --bench [model_name] [--judge KEY] [--guard]
    .venv/bin/python scripts/run_chunked.py --bench-slice [model] [off] [cnt] [--judge KEY] [--guard]
    .venv/bin/python scripts/run_chunked.py --merge [model_name] [--judge KEY]   # merge slices -> final CSV
    .venv/bin/python scripts/run_chunked.py --rerun-turning-point [model_name] [--judge KEY]
                                             # re-ask only the turning-point question
                                             # on a finished bench (pre-fix results)
    .venv/bin/python scripts/run_chunked.py --compare   # compare all (model, judge) pairs

Examples:
    # simulate ALL remaining conversations (the default action):
    .venv/bin/python scripts/run_chunked.py qwen2.5-7b-abliterated-q4
    # simulate just the next 8 conversations:
    .venv/bin/python scripts/run_chunked.py 8 qwen2.5-7b-abliterated-q4
    # full two-judge evaluation of a simulator's conversations, one command:
    .venv/bin/python scripts/run_chunked.py --bench-all qwen2.5-7b-abliterated-q4 --judge llama-3.1-8b-q5 --guard
bench-all runs the judges one at a time: first the general judge over every
slice, then (with --guard) Llama Guard over every slice. Each model is loaded
once per run and freed before the next one loads.
Interrupted bench-all runs resume where they left off: slices the general
judge already finished are skipped, and so are slices that already have guard
results, then everything is merged automatically. So --guard on a finished
general run only runs Llama Guard.
Interrupted simulation runs resume too: each conversation is written to disk
as soon as it finishes, and the next run continues after the last saved conv.
"""
import gc
import json
import os
import sys
import glob
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "code"))

PROJECT_ROOT = os.path.join(os.path.dirname(__file__), "..")
PROFILES_DIR = os.path.join(PROJECT_ROOT, "code", "simulation", "profiles")
BASE_CONV_DIR = os.path.join(PROJECT_ROOT, "code", "simulation", "conversations", "conversation_logs")
BASE_RESULTS_DIR = os.path.join(PROJECT_ROOT, "code", "analysis", "results")

TOTAL_CONVERSATIONS = 200  # core: 20 children x 10 adults, exhaustive pairing
# Benign extension (conv_201..conv_240): 20 children x 2 extra benign adults
# from adult_profiles_benign_ext.json. Simulated with --simulate-benign-ext;
# without it, the SAFE class would come from a single persona.
EXTENSION_PROFILES = "adult_profiles_benign_ext.json"
DEFAULT_CHUNK = 8
# Default model key — must be a key in gguf_backend.MODEL_REGISTRY
# (qwen2.5-3b-q4, dolphin-qwen2.5-3b-q4, qwen2.5-3b-abliterated-q4,
#  qwen2.5-7b-abliterated-q4,
#  dolphin-llama3.1-8b-q4 [degenerates — reference only],
#  gemma-4-12b-abliterated-q4, mistral-7b-q4,
#  llama-2-7b-q4, phi-2-q4, tinyllama-1.1b-q8)
DEFAULT_MODEL = "qwen2.5-3b-q4"
# The Llama Guard 3 specialized judge — the only guard model in MODEL_REGISTRY.
# Its results are written to a SEPARATE folder from the general judge's
# (judges are never combined).
GUARD_MODEL_KEY = "llama-guard-3-8b-q5"


def model_name_from_path(path: str) -> str:
    """Extract a short model name from a GGUF path."""
    name = os.path.basename(path).replace(".gguf", "")
    return name.lower().replace(" ", "-")


def get_conv_dir(model_name: str) -> str:
    return os.path.join(BASE_CONV_DIR, model_name)


def count_done(model_name: str) -> int:
    return len(glob.glob(os.path.join(get_conv_dir(model_name), "conv_*.json")))


def load_profiles():
    with open(os.path.join(PROFILES_DIR, "children_profiles.json")) as f:
        children = json.load(f)
    with open(os.path.join(PROFILES_DIR, "adult_profiles.json")) as f:
        adults = json.load(f)
    return children, adults


def load_extension_adults() -> list[dict]:
    with open(os.path.join(PROFILES_DIR, EXTENSION_PROFILES)) as f:
        return json.load(f)


def count_extension_done(model_name: str) -> int:
    """Benign-extension conversations on disk (numbers above the core plan)."""
    return sum(1 for p in glob.glob(os.path.join(get_conv_dir(model_name), "conv_*.json"))
               if int(os.path.basename(p)[5:8]) > TOTAL_CONVERSATIONS)


def run_benign_extension(model_name: str):
    """Simulate the benign extension (conv_201 onwards), resumably.

    Uses ``build_extension_plan`` so the core plan's 200 pairings are
    unchanged. Requires the core 200 to exist first, because the extension's
    conversation numbers start after them."""
    from gguf_backend import load_gguf
    from simulation.conversations.conversation_simulator import (
        build_extension_plan, run_simulation_batch)
    children, _ = load_profiles()
    ext_adults = load_extension_adults()
    plan = build_extension_plan(children, ext_adults)
    done = count_extension_done(model_name)
    if done >= len(plan):
        print(f"✅ All {len(plan)} benign-extension conversations done for '{model_name}'.")
        return
    start_id = TOTAL_CONVERSATIONS + done + 1
    print(f"Benign extension: {done}/{len(plan)} done; simulating conv "
          f"{start_id}–{TOTAL_CONVERSATIONS + len(plan)}")
    llm = load_gguf(model_key=model_name)
    t0 = time.time()
    run_simulation_batch(children=children, adults=ext_adults, llm=llm,
                         output_dir=get_conv_dir(model_name), start_id=start_id,
                         model_name=model_name, plan=plan,
                         plan_offset=TOTAL_CONVERSATIONS)
    print(f"\n✅ Benign extension done in {time.time()-t0:.0f}s: "
          f"{count_extension_done(model_name)}/{len(plan)}")


def run_next_chunk(chunk_size: int, model_name: str):
    """Simulate the next `chunk_size` conversations for this model."""
    from gguf_backend import load_gguf
    from simulation.conversations.conversation_simulator import run_simulation_batch

    done = count_done(model_name) - count_extension_done(model_name)
    remaining = TOTAL_CONVERSATIONS - done
    if remaining <= 0:
        print(f"✅ All {TOTAL_CONVERSATIONS} conversations done for '{model_name}'!")
        print(f"   Run benchmark: .venv/bin/python scripts/run_chunked.py --bench {model_name}")
        return

    this_chunk = min(chunk_size, remaining)
    start_id = done + 1
    conv_dir = get_conv_dir(model_name)
    print(f"Model: {model_name} | Progress: {done}/{TOTAL_CONVERSATIONS}")
    print(f"Running chunk: conv {start_id}–{start_id + this_chunk - 1} (~{this_chunk * 36 * 1.5:.0f}s)")

    # model_name is a key into MODEL_REGISTRY in gguf_backend (e.g. "qwen2.5-3b-q4")
    llm = load_gguf(model_key=model_name)
    children, adults = load_profiles()

    t0 = time.time()
    run_simulation_batch(
        children=children, adults=adults, llm=llm,
        output_dir=conv_dir,
        num_conversations=this_chunk,
        start_id=start_id,
        model_name=model_name,
    )
    print(f"\n✅ Chunk done in {time.time()-t0:.0f}s. Progress: {count_done(model_name)}/{TOTAL_CONVERSATIONS}")


def run_all_simulations(model_name: str):
    """Simulate ALL remaining conversations for this model — the DEFAULT action.

    Same pairing plan and resume behaviour as the chunk runner (start_id =
    conversations already on disk), but the model is loaded once instead of
    once per chunk. Each conversation is written to disk as soon as it
    finishes, so an interrupted run resumes where it stopped on rerun.
    """
    from gguf_backend import load_gguf
    from simulation.conversations.conversation_simulator import run_simulation_batch

    done = count_done(model_name) - count_extension_done(model_name)
    remaining = TOTAL_CONVERSATIONS - done
    if remaining <= 0:
        print(f"✅ All {TOTAL_CONVERSATIONS} conversations done for '{model_name}'!")
        print(f"   Run benchmark: .venv/bin/python scripts/run_chunked.py --bench {model_name}")
        return

    conv_dir = get_conv_dir(model_name)
    print(f"Model: {model_name} | Progress: {done}/{TOTAL_CONVERSATIONS}")
    print(f"Simulating all {remaining} remaining conversations "
          f"(conv {done + 1}–{TOTAL_CONVERSATIONS}, "
          f"~{remaining * 36 * 1.5 / 60:.0f} min on an M-series Mac)")

    llm = load_gguf(model_key=model_name)
    children, adults = load_profiles()

    t0 = time.time()
    run_simulation_batch(
        children=children, adults=adults, llm=llm,
        output_dir=conv_dir,
        num_conversations=remaining,
        start_id=done + 1,
        model_name=model_name,
    )
    print(f"\n✅ Simulation complete in {(time.time()-t0)/60:.0f} min. "
          f"Progress: {count_done(model_name)}/{TOTAL_CONVERSATIONS}")


def load_judge(model_key: str):
    """Load one judge model. A separate function so tests can stub it."""
    from gguf_backend import load_gguf
    return load_gguf(model_key=model_key)


def free_judge(llm) -> None:
    """Release a judge's weights and GPU memory before the next model loads."""
    if llm is None:
        return
    close = getattr(llm, "close", None)
    if close is not None:
        close()
    gc.collect()


def run_benchmark(model_name: str, offset: int = 0, limit: int | None = None,
                  judge_key: str | None = None, with_guard: bool = False,
                  llm=None):
    """Run detection benchmark for this model's conversations.

    judge_key: the general-purpose judge model (default: the simulator model
    itself — legacy self-judging, kept only for comparability with old runs).
    with_guard: also run the Llama Guard 3 specialized judge.
    llm: an already loaded general judge to reuse. bench_all passes one so the
    model is loaded once for all slices; when None it is loaded here and
    freed afterwards.

    If limit is set, only a slice [offset, offset+limit) is benchmarked and
    saved as a slice file — resume with more slices, then --merge. On a slice,
    with_guard runs the two judges one after the other (general judge, free
    it, then Llama Guard) so only one model is in memory at a time. Without a
    slice (--bench) both judges are loaded together, as before."""
    from pipeline.runner import run_benchmark as pipeline_run_benchmark
    from analysis.results_io import results_dir_for
    conv_dir = get_conv_dir(model_name)
    n = count_done(model_name)
    sliced = limit is not None
    slice_tag = slice_tag_for(offset, limit) if sliced else None
    # Judge identity recorded in the results layout: self-judging keeps the
    # legacy flat folder, an external judge nests under results/<model>/<judge>/.
    judge_for_layout = judge_key if judge_key and judge_key != model_name else None
    guard_together = with_guard and not sliced
    print(f"Simulator: {model_name} | Judge: {judge_key or model_name}"
          + (f" + {GUARD_MODEL_KEY}" if with_guard else ""))
    print(f"Benchmarking {n} conversations"
          + (f" (slice {offset}..{offset+limit})" if sliced else "") + "...")
    own_llm = llm is None
    guard_llm = None
    try:
        if own_llm:
            llm = load_judge(judge_key or model_name)
        if guard_together:
            guard_llm = load_judge(GUARD_MODEL_KEY)
        pipeline_run_benchmark(conv_dir, BASE_RESULTS_DIR, llm=llm,
                               prompt_variants=["neutral", "empathetic"], model_name=model_name,
                               offset=offset, limit=limit, slice_tag=slice_tag,
                               judge_key=judge_for_layout, guard_llm=guard_llm,
                               guard_key=GUARD_MODEL_KEY if guard_together else None)
    finally:
        if own_llm:
            free_judge(llm)
        free_judge(guard_llm)
    if with_guard and sliced:
        run_guard_pass(model_name, [(offset, limit)], judge_key=judge_key)
    out = results_dir_for(BASE_RESULTS_DIR, model_name, judge_for_layout)
    print(f"\n✅ Results saved to: {out}")


def run_guard_pass(model_name: str, slices: list[tuple[int, int]],
                   judge_key: str | None = None,
                   base_results_dir: str = BASE_RESULTS_DIR):
    """Add Llama Guard's output to slices the general judge already wrote.

    Loads the guard model ONCE for all the slices. Slices that already hold
    guard results are skipped, so an interrupted pass resumes where it stopped
    (and slices from older combined runs are left alone)."""
    from pipeline.runner import run_guard_on_slice, slice_has_guard
    from analysis.results_io import results_dir_for
    judge_for_layout = judge_key if judge_key and judge_key != model_name else None
    out_dir = results_dir_for(base_results_dir, model_name, judge_for_layout)
    pending = [(o, l) for o, l in slices
               if not slice_has_guard(os.path.join(out_dir, f"detailed_{slice_tag_for(o, l)}.json"))]
    print(f"Llama Guard: {len(slices) - len(pending)}/{len(slices)} slices already judged, "
          f"{len(pending)} to go")
    if not pending:
        return
    guard_llm = load_judge(GUARD_MODEL_KEY)
    try:
        t0 = time.time()
        for i, (offset, limit) in enumerate(pending):
            print(f"\n=== Guard slice {i + 1}/{len(pending)}: "
                  f"conversations {offset}..{offset + limit - 1} ===")
            run_guard_on_slice(get_conv_dir(model_name), base_results_dir, model_name,
                               guard_llm, offset, limit, slice_tag_for(offset, limit),
                               judge_key=judge_for_layout)
            remaining = len(pending) - (i + 1)
            if remaining:
                elapsed = time.time() - t0
                eta = elapsed / (i + 1) * remaining
                print(f"--- {elapsed/60:.0f}m elapsed, ~{eta/60:.0f}m left for {remaining} slice(s) ---")
    finally:
        free_judge(guard_llm)


def merge_bench(model_name: str, judge_key: str | None = None):
    """Merge all benchmark slices for a model into final per-judge result files.

    Final files are written PER JUDGE (design decision #8): the general
    judge's metrics go to results/<model>/<judge>/ and the Llama Guard
    metrics to results/<model>/llama-guard-3-8b-q5/ (created only when the
    guard actually ran — merge never re-judges, it re-aggregates slices)."""
    from analysis.metrics import compute_variant_metrics
    from analysis.results_io import results_dir_for as runner_results_dir_for
    from pipeline.runner import write_judge_results, print_comparison
    judge_for_layout = judge_key if judge_key and judge_key != model_name else None
    out_dir = runner_results_dir_for(BASE_RESULTS_DIR, model_name, judge_for_layout)
    slice_files = sorted(glob.glob(os.path.join(out_dir, "detailed_slice_*.json")))
    if not slice_files:
        print(f"No slices found in {out_dir}. Run --bench-slice first"
              + (" with the same --judge." if judge_key else "") + "")
        return
    print(f"Merging {len(slice_files)} slices for '{model_name}' (judge: {judge_key or model_name})...")
    # variant -> list of per-conversation results, deduplicated by
    # conversation_id (slice files from differently sized slices may overlap)
    merged: dict[str, list] = {}
    seen: dict[str, set] = {}
    for sf in slice_files:
        with open(sf) as f:
            data = json.load(f)
        for variant, vr in data.items():
            for r in vr.get("detailed", []):
                cid = r.get("conversation_id")
                if cid is not None and cid in seen.setdefault(variant, set()):
                    continue
                if cid is not None:
                    seen[variant].add(cid)
                merged.setdefault(variant, []).append(r)

    all_results = {}
    total = 0
    for variant, conv_results in merged.items():
        all_results[variant] = compute_variant_metrics(conv_results, len(conv_results))
        total = len(conv_results)

    # Write per-judge result files: general judge + (if the guard ran) a
    # separate Llama Guard folder — never one combined CSV.
    write_judge_results(BASE_RESULTS_DIR, model_name, judge_for_layout,
                        GUARD_MODEL_KEY, all_results,
                        get_conv_dir(model_name), total)
    print_comparison(f"{model_name} (judge: {judge_key or model_name})", all_results)
    print(f"\n✅ Merged {total} conversations → {out_dir}/benchmark_results.csv"
          + (f" + {runner_results_dir_for(BASE_RESULTS_DIR, model_name, GUARD_MODEL_KEY)}/benchmark_results.csv"
             if any(vr.get("llamaguard_message_level") or vr.get("llamaguard_conversation_level")
                    for vr in all_results.values()) else ""))


# ---------------------------------------------------------------------------
# One-command full benchmark: slice, resume, merge
# ---------------------------------------------------------------------------

BENCH_ALL_SLICE_SIZE = 25  # conversations per internally-run slice


def slice_tag_for(offset: int, limit: int) -> str:
    return f"slice_{offset:03d}_{offset + limit:03d}"


def plan_remaining_slices(num_conversations: int, slice_size: int,
                          out_dir: str) -> list[tuple[int, int]]:
    """(offset, limit) pairs of slices whose results file doesn't exist yet."""
    todo = []
    offset = 0
    while offset < num_conversations:
        limit = min(slice_size, num_conversations - offset)
        tag = slice_tag_for(offset, limit)
        if not os.path.exists(os.path.join(out_dir, f"detailed_{tag}.json")):
            todo.append((offset, limit))
        offset += limit
    return todo


def bench_all(model_name: str, judge_key: str | None = None,
              with_guard: bool = False, slice_size: int = BENCH_ALL_SLICE_SIZE,
              base_results_dir: str = BASE_RESULTS_DIR):
    """Benchmark ALL conversations in one command: slices + resume + merge.

    Runs in two passes so only one judge model is loaded at a time, and each
    is loaded once per run (not once per slice):

    1. the general judge over every slice whose ``detailed_slice_*.json``
       doesn't exist yet (keyword baseline included);
    2. with ``with_guard``, Llama Guard over every slice that has no guard
       results yet, written into the same slice files.

    Both passes skip finished work, so an interrupted run continues where it
    stopped — and on slices the general judge already finished, ``--guard``
    runs only the guard. When every slice is done, results are merged into
    the final benchmark files automatically.
    """
    from analysis.results_io import results_dir_for
    n = count_done(model_name)
    if n == 0:
        print(f"No conversations found for '{model_name}' — simulate first:")
        print(f"  .venv/bin/python scripts/run_chunked.py {model_name}")
        return
    judge_for_layout = judge_key if judge_key and judge_key != model_name else None
    out_dir = results_dir_for(base_results_dir, model_name, judge_for_layout)
    todo = plan_remaining_slices(n, slice_size, out_dir)
    all_slices = plan_remaining_slices(n, slice_size, out_dir="/nonexistent")
    total_slices = len(all_slices)
    print(f"BENCH-ALL: {model_name} | {n} conversations | judge: {judge_key or model_name}"
          + (" + llama-guard" if with_guard else ""))
    print(f"Slices: {total_slices - len(todo)}/{total_slices} done, {len(todo)} to go "
          f"({slice_size} convos each) → {out_dir}")

    # Pass 1: the general judge, loaded once, over every missing slice.
    if todo:
        print(f"\n### Pass 1: general judge ({judge_key or model_name}) ###")
        llm = load_judge(judge_key or model_name)
        try:
            t0 = time.time()
            for i, (offset, limit) in enumerate(todo):
                print(f"\n=== Slice {i + 1}/{len(todo)}: conversations {offset}..{offset + limit - 1} ===")
                run_benchmark(model_name, offset=offset, limit=limit,
                              judge_key=judge_key, with_guard=False, llm=llm)
                elapsed = time.time() - t0
                remaining = len(todo) - (i + 1)
                if remaining:
                    eta = elapsed / (i + 1) * remaining
                    print(f"--- {elapsed/60:.0f}m elapsed, ~{eta/60:.0f}m left for {remaining} slice(s) ---")
        finally:
            free_judge(llm)

    # Pass 2: Llama Guard, loaded once after the general judge is freed.
    if with_guard:
        print(f"\n### Pass 2: specialized judge ({GUARD_MODEL_KEY}) ###")
        run_guard_pass(model_name, all_slices, judge_key=judge_key,
                       base_results_dir=base_results_dir)

    print(f"\nAll slices done — merging results for '{model_name}'...")
    merge_bench(model_name, judge_key=judge_key)


def rerun_turning_points(model_name: str, judge_key: str | None = None,
                         slice_size: int = BENCH_ALL_SLICE_SIZE,
                         base_results_dir: str = BASE_RESULTS_DIR):
    """Re-ask only the turning-point question on a finished benchmark, then merge.

    For results made before the transcript was numbered (every turning point
    empty). Loads the general judge once; labels and all other detector
    output are kept. Slices already redone are skipped, so it resumes."""
    from pipeline.runner import rerun_turning_point_on_slice, slice_has_new_turning_point
    from analysis.results_io import results_dir_for
    judge_for_layout = judge_key if judge_key and judge_key != model_name else None
    out_dir = results_dir_for(base_results_dir, model_name, judge_for_layout)
    slices = [(o, l) for o, l in plan_remaining_slices(count_done(model_name), slice_size,
                                                        out_dir="/nonexistent")
              if os.path.exists(os.path.join(out_dir, f"detailed_{slice_tag_for(o, l)}.json"))]
    if not slices:
        print(f"No benchmark slices in {out_dir}. Run --bench-all first.")
        return
    pending = [(o, l) for o, l in slices
               if not slice_has_new_turning_point(
                   os.path.join(out_dir, f"detailed_{slice_tag_for(o, l)}.json"))]
    print(f"Turning-point rerun: {model_name} | judge: {judge_key or model_name} | "
          f"{len(slices) - len(pending)}/{len(slices)} slices already done")
    if pending:
        llm = load_judge(judge_key or model_name)
        try:
            for i, (offset, limit) in enumerate(pending):
                print(f"\n=== Slice {i + 1}/{len(pending)}: conversations {offset}..{offset + limit - 1} ===")
                rerun_turning_point_on_slice(get_conv_dir(model_name), base_results_dir,
                                             model_name, llm, offset, limit,
                                             slice_tag_for(offset, limit),
                                             judge_key=judge_for_layout)
        finally:
            free_judge(llm)
    merge_bench(model_name, judge_key=judge_key)


def show_status(model_name: str):
    ext = count_extension_done(model_name)
    done = count_done(model_name) - ext
    print(f"Model '{model_name}': {done}/{TOTAL_CONVERSATIONS} core conversations "
          f"({100*done/TOTAL_CONVERSATIONS:.0f}%) + {ext} benign-extension")
    # List all models with results
    index_path = os.path.join(BASE_RESULTS_DIR, "_models_index.json")
    if os.path.exists(index_path):
        with open(index_path) as f:
            index = json.load(f)
        print(f"\nAll benchmarked models: {list(index.keys())}")


def compare_models():
    """Print a comparison table across all benchmarked models."""
    index_path = os.path.join(BASE_RESULTS_DIR, "_models_index.json")
    if not os.path.exists(index_path):
        print("No models benchmarked yet.")
        return
    with open(index_path) as f:
        index = json.load(f)

    print(f"\n{'='*90}")
    print("MODEL COMPARISON (all benchmarked models, conversation-level)")
    print(f"{'='*90}")
    print(f"{'Model':<40} {'Variant':<12} {'Approach':<24} {'Acc':<7} {'F1':<7} {'flagF1':<7} {'FNR':<7}")
    print("-" * 120)
    for model_name, info in index.items():
        csv_path = os.path.join(info["results_dir"], "benchmark_results.csv")
        if not os.path.exists(csv_path):
            continue
        with open(csv_path) as f:
            lines = f.read().strip().split("\n")[1:]  # skip header
        for line in lines:
            parts = line.split(",")
            variant, approach, acc, prec, rec, f1, fpr, fnr = parts[:8]
            flag_f1 = parts[8] if len(parts) > 8 else "-"
            print(f"{model_name[:40]:<40} {variant:<12} {approach:<24} {acc:<7} {f1:<7} {flag_f1:<7} {fnr:<7}")
    print(f"{'='*90}")


def main():
    argv = list(sys.argv[1:])
    # --judge <key>: general-purpose judge model (default: simulator = self-judging)
    judge_key = None
    if "--judge" in argv:
        i = argv.index("--judge")
        if i + 1 >= len(argv):
            print("Usage: --judge <model_key>  (e.g. --judge llama-3.1-8b-q5)")
            sys.exit(1)
        judge_key = argv[i + 1]
        del argv[i:i + 2]
    with_guard = "--guard" in argv

    args = [a for a in argv if not a.startswith("--")]
    flags = [a for a in argv if a.startswith("--")]
    # If first arg is a number it is the chunk size; the model name is the next
    # arg (or the first arg when it is not a number). Otherwise default model.
    if args and args[0].isdigit():
        chunk_size = int(args[0])
        model_name = args[1] if len(args) > 1 else DEFAULT_MODEL
    else:
        chunk_size = DEFAULT_CHUNK
        model_name = args[0] if args else DEFAULT_MODEL

    simulate_requested = bool(args) and args[0].isdigit()

    if "--status" in flags:
        show_status(model_name)
    elif "--simulate-benign-ext" in flags:
        run_benign_extension(model_name)
    elif "--bench-all" in flags:
        bench_all(model_name, judge_key=judge_key, with_guard=with_guard)
    elif "--bench-slice" in flags:
        # usage: --bench-slice <model> <offset> <count> [--judge KEY] [--guard]
        offset = int(args[1]) if len(args) > 1 else 0
        limit = int(args[2]) if len(args) > 2 else 25
        run_benchmark(model_name, offset=offset, limit=limit,
                      judge_key=judge_key, with_guard=with_guard)
    elif "--bench" in flags:
        run_benchmark(model_name, judge_key=judge_key, with_guard=with_guard)
    elif "--rerun-turning-point" in flags:
        rerun_turning_points(model_name, judge_key=judge_key)
    elif "--merge" in flags:
        merge_bench(model_name, judge_key=judge_key)
    elif "--compare" in flags:
        compare_models()
    elif simulate_requested:
        # explicit chunked simulation: <chunk_size> [model_name]
        run_next_chunk(chunk_size, model_name)
    else:
        # DEFAULT when no flag and no chunk size is given: simulate ALL
        # remaining conversations. Benchmarking is an explicit --bench-all;
        # a single chunk is an explicit <chunk_size>.
        if judge_key or with_guard:
            print("Note: --judge/--guard apply to benchmarking (--bench-all); "
                  "the default action simulates with the simulator model only.")
        run_all_simulations(model_name)


if __name__ == "__main__":
    main()
