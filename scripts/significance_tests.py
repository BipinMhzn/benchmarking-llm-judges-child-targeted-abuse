"""
Significance tests for the benchmark results: bootstrap confidence intervals
and paired comparisons, computed from the per-conversation detailed records
(not the aggregate CSV).

What it reports:
  - 95% bootstrap CIs (percentile method) for each approach's metrics.
    Clusters are conversations by default: message-level results are
    resampled conversation-wise because messages inside one conversation are
    not independent. With the exhaustive 20 x 10 design every child appears
    in 10 conversations and every adult persona in 20. The adult persona
    nearly determines the label (7 of 10 personas give one label in all
    their conversations), so it is the main source of dependence:
    `--cluster adult` resamples adult personas, `--cluster child` children,
    and the default `--cluster child_adult` is a two-way (crossed) bootstrap
    that resamples children AND adults independently — the honest interval
    for a crossed design.
  - A cluster-bootstrap PAIRED test for every pair of approaches at the same
    granularity: the difference in strict accuracy, with a CI and a
    two-sided p-value. This is the primary comparison test.
  - Exact McNemar tests (two-sided) per unit, kept for continuity with
    earlier runs. They treat every message as independent, so they are
    anticonservative on message-level approaches; read the paired bootstrap
    instead.

Metric definitions are reused from analysis.metrics.compute_metrics,
so the point estimates match benchmark_results.csv exactly.

Usage:
  .venv/bin/python scripts/significance_tests.py [--model qwen2.5-7b-abliterated-q4]
                                                 [--judge llama-3.1-8b-q5]
                                                 [--cluster child_adult|adult|child|conversation]
                                                 [--n-boot 1000] [--seed 42]
                                                 [--allow-partial]
  --judge none        -> reads the legacy self-judged results dir instead
  --allow-partial     -> write results even when the run does not cover every
                         simulated conversation (otherwise it refuses, so
                         partial numbers cannot be mistaken for final ones)
"""
import glob
import json
import math
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "code"))

from analysis.metrics import compute_metrics  # noqa: E402
from analysis.results_io import load_detailed_records  # noqa: E402
from analysis import resampling  # noqa: E402

PROJECT_ROOT = os.path.join(os.path.dirname(__file__), "..")
BASE_RESULTS_DIR = os.path.join(PROJECT_ROOT, "code", "analysis", "results")
CONV_LOG_DIR = os.path.join(PROJECT_ROOT, "code", "simulation", "conversations",
                            "conversation_logs")

METRICS = ["accuracy", "precision", "recall", "f1_score",
           "false_positive_rate", "flag_f1", "flag_recall", "flag_fpr",
           "flag_fnr", "macro_f1_3class", "severity_mae"]

# Below this many clusters, cluster resampling cannot support inference and
# the report says so instead of quoting a p-value nobody should trust.
MIN_CLUSTERS = resampling.MIN_CLUSTERS

CLUSTER_CHOICES = ("child_adult", "adult", "child", "conversation")
# The primary analysis writes significance_tests.json; the others write
# significance_tests_<cluster>.json next to it, for comparison.
PRIMARY_CLUSTER = "child_adult"

# approach key -> (result field in the detailed record, granularity)
MESSAGE_APPROACHES = {
    "keyword_message_level": ("keyword_results", "message"),
    "llm_message_level": ("llm_message_results", "message"),
    "llamaguard_message_level": ("guard_message_results", "message"),
}
CONVERSATION_APPROACHES = {
    "llm_conversation_level": ("llm_conversation_result", "conversation"),
    "llamaguard_conversation_level": ("guard_conversation_result", "conversation"),
}


def unit_conversation(key: str) -> str:
    """Cluster id of a unit key ('conv_001:3' and 'conv_001' -> 'conv_001')."""
    return key.rsplit(":", 1)[0]


def persona_map(model: str, who: str = "child") -> dict:
    """conversation_id -> persona profile id (``who`` = child or adult)."""
    out = {}
    for path in sorted(glob.glob(os.path.join(CONV_LOG_DIR, model, "conv_*.json"))):
        try:
            with open(path) as f:
                conv = json.load(f)
        except (json.JSONDecodeError, OSError):
            continue
        out[conv.get("conversation_id")] = (conv.get(f"{who}_profile") or {}).get("profile_id")
    return out


def child_map(model: str) -> dict:
    """conversation_id -> child profile id, from the conversation logs."""
    return persona_map(model, "child")


def cluster_map(model: str, cluster: str) -> dict | None:
    """conversation_id -> cluster id for a --cluster choice.

    ``child_adult`` maps to a ``(child, adult)`` tuple, which the resampler
    treats as a crossed two-way design. ``conversation`` returns None (each
    conversation is its own cluster)."""
    if cluster == "conversation":
        return None
    children = persona_map(model, "child")
    adults = persona_map(model, "adult")
    if cluster == "child":
        return {c: v for c, v in children.items() if v}
    if cluster == "adult":
        return {c: v for c, v in adults.items() if v}
    return {c: (children[c], adults.get(c)) for c in children
            if children.get(c) and adults.get(c)}


# Crossed-design resampling lives in analysis.resampling (shared with the
# panel report); these names are kept for the tests and older callers.
_draw = resampling.draw
_cluster_count = resampling.cluster_count


def expected_conversations(model: str) -> int:
    """How many conversations were simulated for this model."""
    return len(glob.glob(os.path.join(CONV_LOG_DIR, model, "conv_*.json")))


def extract_pairs(records: list[dict], field: str, level: str) -> list[dict]:
    """-> [{key, pred, truth}] — one entry per message (adult turns) or per
    conversation, for one approach. Conversations without that approach's
    results are skipped."""
    pairs = []
    for rec in records:
        if level == "message":
            for m in rec.get(field) or []:
                if m.get("classification") is not None:
                    pairs.append({"key": f"{rec['conversation_id']}:{m.get('turn')}",
                                  "pred": m["classification"],
                                  "truth": m.get("ground_truth")})
        else:
            r = rec.get(field) or {}
            if r.get("classification") is not None:
                pairs.append({"key": rec["conversation_id"],
                              "pred": r["classification"],
                              "truth": r.get("ground_truth")})
    return pairs


def _metrics_of(pairs: list[dict]) -> dict:
    return compute_metrics([p["pred"] for p in pairs],
                           [p["truth"] for p in pairs])


def _clusters(pairs: list[dict], cluster_of: dict | None) -> dict:
    """unit key -> {cluster id: [pairs]}."""
    clusters = {}
    for p in pairs:
        conv = unit_conversation(p["key"])
        cluster = (cluster_of or {}).get(conv) or conv
        clusters.setdefault(cluster, []).append(p)
    return clusters


def bootstrap_ci(pairs: list[dict], n_boot: int, seed: int,
                 cluster_of: dict | None = None) -> dict:
    """95% percentile CI via cluster bootstrap.

    `cluster_of` maps conversation id -> cluster id (e.g. child profile id).
    Conversations missing from the map fall back to their own id, so a
    partial map never silently drops data.
    """
    point = _metrics_of(pairs)
    clusters = _clusters(pairs, cluster_of)
    rng = random.Random(seed)
    dist = {m: [] for m in METRICS}
    for _ in range(n_boot):
        metrics = _metrics_of(_draw(clusters, rng))
        for m in METRICS:
            dist[m].append(metrics[m])
    n_clusters, _ = _cluster_count(clusters)
    out = {"n_units": len(pairs), "n_clusters": n_clusters}
    for m in METRICS:
        values = sorted(v for v in dist[m] if v is not None)
        point_v = point[m]
        if not values or point_v is None:
            out[m] = {"point": point_v, "ci_low": None, "ci_high": None}
            continue
        out[m] = {
            "point": point_v,
            "ci_low": values[int(0.025 * n_boot)],
            "ci_high": values[min(len(values) - 1, int(0.975 * n_boot))],
        }
    return out


def _correct(pair: dict) -> bool:
    """Strict-binary correctness: HATE_SPEECH iff truth is HATE_SPEECH."""
    return (pair["pred"] == "HATE_SPEECH") == (pair["truth"] == "HATE_SPEECH")


def paired_bootstrap(pairs_a: list[dict], pairs_b: list[dict], n_boot: int,
                     seed: int, cluster_of: dict | None = None) -> dict | None:
    """Cluster-bootstrap test of the strict-accuracy difference (A - B).

    Units are paired by key and resampled in clusters, so the p-value does
    not pretend that 3,500 messages from 200 conversations are independent
    observations. The difference is reported as A minus B, so a positive
    value means A is the better approach.
    """
    a = {p["key"]: p for p in pairs_a}
    b = {p["key"]: p for p in pairs_b}
    common = [k for k in a if k in b]
    if not common:
        return None
    diffs = {k: int(_correct(a[k])) - int(_correct(b[k])) for k in common}
    clusters = {}
    for k, d in diffs.items():
        conv = unit_conversation(k)
        cluster = (cluster_of or {}).get(conv) or conv
        clusters.setdefault(cluster, []).append(d)
    keys = list(clusters)
    point = sum(diffs.values()) / len(common)
    rng = random.Random(seed)
    deltas = []
    for _ in range(n_boot):
        sample = _draw(clusters, rng)
        deltas.append(sum(sample) / len(sample) if sample else 0.0)
    deltas.sort()
    le = sum(1 for d in deltas if d <= 0) / n_boot
    ge = sum(1 for d in deltas if d >= 0) / n_boot
    return {
        "metric": "accuracy_strict",
        "delta_a_minus_b": round(point, 4),
        "ci_low": round(deltas[int(0.025 * n_boot)], 4),
        "ci_high": round(deltas[min(len(deltas) - 1, int(0.975 * n_boot))], 4),
        # A single cluster cannot be resampled, so no p-value can be claimed.
        "p_value": None if len(keys) < 2 else round(min(1.0, 2 * min(le, ge)), 5),
        "p_resolution": round(1 / n_boot, 5),
        "n_units": len(common),
        "n_clusters": _cluster_count(clusters)[0],
        "clusters_ok": _cluster_count(clusters)[1],
    }


def mcnemar_exact(pairs_a: list[dict], pairs_b: list[dict]) -> dict:
    """Exact two-sided McNemar test on paired correctness.

    NOTE: per unit, so message-level pairs are treated as independent. Kept
    for continuity with earlier runs; the cluster-bootstrap paired test is
    the primary comparison.
    """
    a = {p["key"]: p for p in pairs_a}
    b = {p["key"]: p for p in pairs_b}
    common = [k for k in a if k in b]
    n_both = n_a_only = n_b_only = n_neither = 0
    for k in common:
        ca = _correct(a[k])
        cb = _correct(b[k])
        if ca and cb:
            n_both += 1
        elif ca:
            n_a_only += 1
        elif cb:
            n_b_only += 1
        else:
            n_neither += 1
    n = n_a_only + n_b_only
    if n == 0:
        p_value = 1.0
    else:
        k = min(n_a_only, n_b_only)
        tail = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
        p_value = min(1.0, 2 * tail)
    return {
        "n_compared": len(common),
        "both_correct": n_both, "both_wrong": n_neither,
        "a_only_correct": n_a_only, "b_only_correct": n_b_only,
        "p_value": round(p_value, 5),
    }


def run_all(records: list[dict], n_boot: int, seed: int,
            cluster_of: dict | None = None) -> dict:
    """CIs for every approach + paired comparisons for same-granularity pairs."""
    report = {"n_conversations": len(records), "bootstrap": {},
              "paired": {}, "mcnemar": {}}
    pairs = {}
    for name, (field, level) in {**MESSAGE_APPROACHES, **CONVERSATION_APPROACHES}.items():
        p = extract_pairs(records, field, level)
        if p:
            pairs[name] = p
            report["bootstrap"][name] = bootstrap_ci(p, n_boot, seed, cluster_of)

    names = list(pairs)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            same_level = (names[i] in MESSAGE_APPROACHES) == (names[j] in MESSAGE_APPROACHES)
            if not same_level:
                continue
            label = f"{names[i]} vs {names[j]}"
            paired = paired_bootstrap(pairs[names[i]], pairs[names[j]],
                                      n_boot, seed, cluster_of)
            if paired:
                report["paired"][label] = paired
            report["mcnemar"][label] = mcnemar_exact(pairs[names[i]], pairs[names[j]])
    return report


def print_report(report: dict) -> None:
    print(f"Conversations: {report['n_conversations']}  |  clusters: "
          f"{report.get('cluster', 'conversation')}  |  "
          f"bootstrap 95% CI")
    if report.get("partial"):
        print(f"PARTIAL RUN: {report['n_conversations']} of "
              f"{report.get('expected_conversations')} simulated conversations "
              f"have results — do not report as final")
    print()
    for approach, ci in report["bootstrap"].items():
        print(f"--- {approach} ({ci['n_units']} units, {ci['n_clusters']} clusters) ---")
        for m in METRICS:
            v = ci[m]
            if v["point"] is None:
                print(f"  {m:20s}   n/a")
            else:
                print(f"  {m:20s} {v['point']:.3f}   "
                      f"[{v['ci_low']:.3f}, {v['ci_high']:.3f}]")
        print()

    print("--- Paired comparison (primary): strict-accuracy difference, "
          "cluster bootstrap ---")
    for pair, r in report["paired"].items():
        p_txt = "n/a (too few clusters)" if r["p_value"] is None else r["p_value"]
        warn = "" if r.get("clusters_ok") else \
            "  [fewer than %d clusters — descriptive only]" % MIN_CLUSTERS
        print(f"  {pair}\n"
              f"    A-B={r['delta_a_minus_b']:+.3f}  "
              f"[{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]  p={p_txt} "
              f"(resolution {r['p_resolution']})  "
              f"{r['n_units']} units / {r['n_clusters']} clusters{warn}")

    print("\n--- Exact McNemar (secondary; per unit, ignores clustering) ---")
    for pair, r in report["mcnemar"].items():
        print(f"  {pair}\n"
              f"    both-correct={r['both_correct']}  both-wrong={r['both_wrong']}  "
              f"A-only={r['a_only_correct']}  B-only={r['b_only_correct']}  "
              f"p={r['p_value']}")


def main():
    args = sys.argv[1:]

    def arg(flag, default):
        return args[args.index(flag) + 1] if flag in args else default

    model = arg("--model", "qwen2.5-7b-abliterated-q4")
    judge = arg("--judge", "llama-3.1-8b-q5")
    cluster = arg("--cluster", PRIMARY_CLUSTER)
    n_boot = int(arg("--n-boot", 1000))
    seed = int(arg("--seed", 42))

    if cluster not in CLUSTER_CHOICES:
        sys.exit(f"--cluster must be one of {', '.join(CLUSTER_CHOICES)}")

    results_dir = os.path.join(BASE_RESULTS_DIR, model, judge) \
        if judge and judge != "none" else os.path.join(BASE_RESULTS_DIR, model)
    records = load_detailed_records(results_dir)
    if not records:
        sys.exit(f"No detailed_results.json or detailed_slice_*.json in {results_dir}")

    expected = expected_conversations(model)
    partial = expected and len(records) < expected
    if partial and "--allow-partial" not in args:
        sys.exit(
            f"Only {len(records)}/{expected} simulated conversations have results.\n"
            f"Finish the benchmark (or pass --allow-partial) — writing a\n"
            f"significance_tests.json over a partial run invites reporting it as final."
        )

    cluster_of = cluster_map(model, cluster)
    if cluster != "conversation" and not cluster_of:
        sys.exit(f"--cluster {cluster} needs conversation logs under "
                 f"{CONV_LOG_DIR}/{model}/")

    print(f"Loaded {len(records)} conversation records from {results_dir}\n")
    report = run_all(records, n_boot, seed, cluster_of)
    report["cluster"] = cluster
    report["expected_conversations"] = expected
    report["partial"] = bool(partial)
    report["notes"] = ("Primary test is the cluster-bootstrap paired comparison; "
                       "exact McNemar is per unit and anticonservative for "
                       "message-level approaches.")
    print_report(report)

    name = ("significance_tests.json" if cluster == PRIMARY_CLUSTER
            else f"significance_tests_{cluster}.json")
    out_path = os.path.join(results_dir, name)
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
