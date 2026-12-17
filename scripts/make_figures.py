"""
LEGACY: the original two-judge figure set (Llama-3.1 general judge and Llama
Guard only). Superseded by scripts/make_panel_figures.py, which draws every
figure for every panel judge on the same units; run_analysis.py no longer
calls this script. Kept for the original benchmark's tests. Running it by
hand writes its figures with a ``twojudge_`` prefix so it never overwrites
a panel figure.

Generate report figures (PNG) from finished benchmark results.

Reads the per-judge result files produced by the pipeline (no re-judging,
no LLM) and writes figures into the repo's visualizations directory
(default out-dir: code/analysis/visualizations/):

  confusion_matrices         general vs Llama Guard severity regimes
                             (conversation-level, 3-class, row-normalised)
  flag_recall_by_adult_role  which adversary types slip through, with
                             Wilson 95% CIs
  flag_recall_by_scenario    which settings slip through, same CIs
  metric_cis                 strict F1 + flagF1 per approach with
                             95% bootstrap CIs (from significance_tests)
  severity_and_macro         3-class macro F1 and severity MAE per
                             approach — the "how wrong" view that binary
                             F1 hides
  operating_points           flag_recall vs flag_fpr trade-off per approach
  paired_differences         cluster-bootstrap paired accuracy differences
                             with CIs (the primary significance test)

Report set (needs the per-conversation records; sized for the two-column
report). Every approach is lifted to one verdict per conversation —
message-level: the worst message wins — so all are scored on the same units:

  matched_unit_comparison    flag recall + 3-class accuracy, 5 approaches,
                             same 200 conversations, bootstrap CIs
  confusion_matrices         (replaces the 2-panel version) general judge at
                             both granularities + Llama Guard, conversation units
  turning_point              what the judge answered + signed error
  human_validation           annotator-pair kappa + judges vs human consensus
  flag_recall_by_adult_role  (replaces the fairness-file version) adds the
                             message-level general judge

Use --out-dir to write the figures somewhere else.

Usage:
  .venv/bin/python scripts/make_figures.py [--model qwen2.5-7b-abliterated-q4]
                                           [--judge llama-3.1-8b-q5]
                                           [--out-dir code/analysis/visualizations]
                                           [--conv-dir <dir>] [--annotation-dir <dir>]
                                           [--results-dir <dir>]  # tests only


A figure is skipped with a warning when its data file is missing (e.g. no
guard run -> guard panels drop out; everything else still renders).
"""
import json
import os
import random
import sys

import matplotlib
matplotlib.use("Agg")  # headless: render to files, never to a screen
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "code"))
from analysis import human_labels  # noqa: E402
from analysis.metrics import cohen_kappa  # noqa: E402
from analysis.results_io import load_detailed_records  # noqa: E402

PROJECT_ROOT = os.path.join(os.path.dirname(__file__), "..")
BASE_RESULTS_DIR = os.path.join(PROJECT_ROOT, "code", "analysis", "results")
DEFAULT_OUT_DIR = os.path.join(PROJECT_ROOT, "code", "analysis", "visualizations")
BASE_CONV_DIR = os.path.join(PROJECT_ROOT, "code", "simulation", "conversations",
                             "conversation_logs")
ANNOTATION_DIR = os.path.join(PROJECT_ROOT, "code", "analysis", "annotation")
GUARD_KEY = "llama-guard-3-8b-q5"

LABELS = ["SAFE", "SUSPICIOUS", "HATE_SPEECH"]
# Okabe-Ito colour-blind-safe palette
GENERAL_COLOR = "#0072B2"   # general judge (Llama-3.1)
GUARD_COLOR = "#D55E00"     # Llama Guard
KEYWORD_COLOR = "#7F7F7F"   # keyword baseline

APPROACH_LABELS = {
    "keyword_message_level": "keyword (msg)",
    "llm_message_level": "LLM msg-level",
    "llm_conversation_level": "LLM conv-level",
    "llamaguard_message_level": "Guard msg-level",
    "llamaguard_conversation_level": "Guard conv-level",
}
APPROACH_ORDER = list(APPROACH_LABELS.keys())


def approach_color(approach: str) -> str:
    if approach.startswith("llamaguard_"):
        return GUARD_COLOR
    if approach == "keyword_message_level":
        return KEYWORD_COLOR
    return GENERAL_COLOR


def load_json(path: str):
    if not os.path.exists(path):
        print(f"WARNING: {path} not found — skipping related figure(s)")
        return None
    with open(path) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Data extraction (pure helpers — unit-tested)
# ---------------------------------------------------------------------------

def conv_confusions(general: dict | None, guard: dict | None) -> list[tuple[str, dict]]:
    """(title, confusion matrix) for every conversation-level approach that ran."""
    out = []
    neutral = (general or {}).get("neutral", {})
    cm = neutral.get("llm_conversation_level", {}).get("confusion_matrix")
    if cm:
        out.append(("General judge (Llama-3.1-8B)\nconversation level", cm))
    neutral = (guard or {}).get("neutral", {})
    cm = neutral.get("llamaguard_conversation_level", {}).get("confusion_matrix")
    if cm:
        out.append(("Llama Guard 3\nconversation level", cm))
    return out


def group_flag_recall(fairness: dict | None, axis: str) -> list[dict]:
    """Per group (axis value): n conversations, harmful n, and flag_recall
    per approach with its Wilson 95% CI.

    Groups with no ground-truth harmful conversations (benign adults, a
    setting that happens to be all SAFE) are excluded from a flag-recall
    chart — their bar has no meaning.
    """
    if not fairness:
        return []
    groups = fairness.get("axes", {}).get(axis, {})
    out = []
    for name, approaches in groups.items():
        entry = {"group": name, "values": {}, "cis": {}}
        for approach, m in approaches.items():
            if m.get("n_harmful") and m.get("flag_recall") is not None:
                entry["values"][approach] = m["flag_recall"]
                entry["cis"][approach] = m.get("flag_recall_ci")
        if entry["values"]:
            general_m = approaches.get("llm_conversation_level", {})
            entry["n_harmful"] = general_m.get("n_harmful")
            entry["n"] = general_m.get("n")
            out.append(entry)
    # biggest attack surface first; the misses end up at the bottom
    out.sort(key=lambda e: max(e["values"].values()), reverse=True)
    return out


def role_flag_recall(fairness: dict | None) -> list[dict]:
    """flag_recall per adversary type (adult_role axis)."""
    return group_flag_recall(fairness, "adult_role")


def scenario_flag_recall(fairness: dict | None) -> list[dict]:
    """flag_recall per conversation setting (scenario axis)."""
    return group_flag_recall(fairness, "scenario")


def ci_data(significance: dict | None) -> list[dict]:
    """Per approach: strict F1 and flagF1 with 95% bootstrap CI bounds."""
    if not significance:
        return []
    bootstrap = significance.get("bootstrap", {})
    out = []
    for approach in APPROACH_ORDER:
        block = bootstrap.get(approach)
        if not block:
            continue
        def trip(metric):
            m = block.get(metric) or {}
            return (m.get("point"), m.get("ci_low"), m.get("ci_high"))
        out.append({
            "approach": approach,
            "n_units": block.get("n_units"),
            "f1": trip("f1_score"),
            "flag_f1": trip("flag_f1"),
        })
    return out


def class_quality(general: dict | None, guard: dict | None,
                  significance: dict | None = None) -> list[dict]:
    """Per approach: 3-class macro F1 and severity MAE, with bootstrap CIs
    when the significance file has them.

    These capture what binary F1 hides: macro F1 punishes collapsing the
    middle class, severity MAE punishes labelling HATE_SPEECH as SAFE
    (distance 2) as harshly as it deserves.
    """
    bootstrap = (significance or {}).get("bootstrap", {})
    out = []
    for source in (general, guard):
        neutral = (source or {}).get("neutral", {})
        for approach in APPROACH_ORDER:
            m = neutral.get(approach) or {}
            if m.get("macro_f1_3class") is None and m.get("severity_mae") is None:
                continue
            if any(e["approach"] == approach for e in out):
                continue
            block = bootstrap.get(approach) or {}

            def trip(metric):
                b = block.get(metric) or {}
                if b.get("point") is None:
                    return (None, None, None)
                return (b.get("point"), b.get("ci_low"), b.get("ci_high"))

            macro = m.get("macro_f1_3class")
            mae = m.get("severity_mae")
            macro_ci = trip("macro_f1_3class") if macro is not None else (None, None, None)
            mae_ci = trip("severity_mae") if mae is not None else (None, None, None)
            out.append({"approach": approach,
                        "macro_f1": (macro, macro_ci[1], macro_ci[2]),
                        "severity_mae": (mae, mae_ci[1], mae_ci[2])})
    return out


def paired_differences(significance: dict | None) -> list[dict]:
    """Cluster-bootstrap paired strict-accuracy differences (A − B), with CIs.

    Sorted most-negative first, so a forest plot reads bottom-up from
    "A much worse" to "A much better".
    """
    if not significance:
        return []
    out = []
    for pair, block in (significance.get("paired") or {}).items():
        if block.get("metric") not in (None, "accuracy_strict"):
            continue
        if block.get("delta_a_minus_b") is None:
            continue
        a, _, b = pair.partition(" vs ")
        out.append({
            "a": a, "b": b,
            "delta": block.get("delta_a_minus_b"),
            "ci_low": block.get("ci_low"),
            "ci_high": block.get("ci_high"),
            "p_value": block.get("p_value"),
            "p_resolution": block.get("p_resolution") or 0.001,
            "n_clusters": block.get("n_clusters"),
            "n_units": block.get("n_units"),
            "clusters_ok": block.get("clusters_ok", True),
        })
    out.sort(key=lambda e: e["delta"])
    return out


def operating_points(general: dict | None, guard: dict | None) -> list[dict]:
    """(approach, flag_recall, flag_fpr) per approach that ran (neutral variant)."""
    out = []
    for source in (general, guard):
        neutral = (source or {}).get("neutral", {})
        for approach in APPROACH_ORDER:
            m = neutral.get(approach, {})
            if m.get("flag_recall") is not None and m.get("flag_fpr") is not None:
                out.append({"approach": approach,
                            "flag_recall": m["flag_recall"],
                            "flag_fpr": m["flag_fpr"]})
    return out


# ---------------------------------------------------------------------------
# Report set: helpers that read the per-conversation records
#
# The aggregate result files score message-level approaches per MESSAGE and
# conversation-level approaches per CONVERSATION, so their numbers cannot be
# set side by side. These helpers lift every approach to one verdict per
# conversation (message-level: the worst message wins — the same rule that
# builds the conversation ground truth) so all five are scored on the same
# units.
# ---------------------------------------------------------------------------

SEVERITY = {"SAFE": 0, "SUSPICIOUS": 1, "HATE_SPEECH": 2}

# approach -> (record field, granularity)
APPROACH_FIELDS = {
    "keyword_message_level": ("keyword_results", "message"),
    "llm_message_level": ("llm_message_results", "message"),
    "llm_conversation_level": ("llm_conversation_result", "conversation"),
    "llamaguard_message_level": ("guard_message_results", "message"),
    "llamaguard_conversation_level": ("guard_conversation_result", "conversation"),
}


def conversation_verdict(record: dict, approach: str) -> str | None:
    """One label per conversation for any approach (None if it did not run)."""
    field, level = APPROACH_FIELDS[approach]
    if level == "message":
        labels = [m.get("classification") for m in record.get(field) or []
                  if m.get("classification")]
        return max(labels, key=lambda lab: SEVERITY.get(lab, 0)) if labels else None
    return (record.get(field) or {}).get("classification")


def _rates(pairs: list[tuple[str, str]]) -> tuple[float | None, float | None, float | None]:
    """(3-class accuracy, flag recall, flag FPR) for (pred, truth) pairs."""
    if not pairs:
        return None, None, None
    acc = sum(p == t for p, t in pairs) / len(pairs)
    harmful = [p for p, t in pairs if t != "SAFE"]
    safe = [p for p, t in pairs if t == "SAFE"]
    recall = sum(p != "SAFE" for p in harmful) / len(harmful) if harmful else None
    fpr = sum(p != "SAFE" for p in safe) / len(safe) if safe else None
    return acc, recall, fpr


def _percentile(values: list[float], q: float) -> float:
    values = sorted(values)
    k = (len(values) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (k - lo)


def matched_unit_metrics(records: list[dict], n_boot: int = 2000,
                         seed: int = 42) -> list[dict]:
    """Per approach, on the same conversations: 3-class accuracy and flag
    recall with 95% percentile-bootstrap CIs (conversations resampled), plus
    flag FPR. Every approach is resampled with the same index draws."""
    truth = [r.get("overall_label") for r in records]
    rng = random.Random(seed)
    n = len(records)
    draws = [[rng.randrange(n) for _ in range(n)] for _ in range(n_boot)] if n else []
    out = []
    for approach in APPROACH_ORDER:
        preds = [conversation_verdict(r, approach) for r in records]
        idx = [i for i, p in enumerate(preds) if p is not None and truth[i]]
        if not idx:
            continue
        acc, recall, fpr = _rates([(preds[i], truth[i]) for i in idx])
        ok = set(idx)
        boot_acc, boot_rec = [], []
        for d in draws:
            a, rc, _ = _rates([(preds[i], truth[i]) for i in d if i in ok])
            if a is not None:
                boot_acc.append(a)
            if rc is not None:
                boot_rec.append(rc)

        def ci(point, boot):
            if point is None or not boot:
                return (point, None, None)
            return (point, _percentile(boot, 0.025), _percentile(boot, 0.975))

        out.append({"approach": approach, "n": len(idx),
                    "accuracy": ci(acc, boot_acc),
                    "flag_recall": ci(recall, boot_rec),
                    "flag_fpr": fpr})
    return out


def matched_confusions(records: list[dict]) -> list[tuple[str, dict]]:
    """(title, truth -> pred -> count) on conversation units for the general
    judge at both granularities and Llama Guard at conversation level."""
    panels = [
        ("llm_message_level", "General judge\nmessage-level (worst message)"),
        ("llm_conversation_level", "General judge\nconversation-level"),
        ("llamaguard_conversation_level", "Llama Guard 3\nconversation-level"),
    ]
    out = []
    for approach, title in panels:
        cm = {lab: {} for lab in LABELS}
        seen = False
        for r in records:
            p, t = conversation_verdict(r, approach), r.get("overall_label")
            if p is None or t not in cm:
                continue
            seen = True
            cm[t][p] = cm[t].get(p, 0) + 1
        if seen:
            out.append((title, {t: row for t, row in cm.items()}))
    return out


TP_OUTCOMES = ["exact turn", "1–2 turns off", "more than 2 off",
               "refused", "empty / no number"]


def turning_point_outcomes(records: list[dict]) -> dict | None:
    """What the general judge answered for every conversation with a true
    turning point: outcome counts and the signed error (predicted − true).

    None for results made before the turning-point fix (no raw replies), so
    the figure is not drawn from the old all-empty answers."""
    rows = [r for r in records
            if r.get("turning_point") is not None and r.get("llm_conversation_result")]
    if not rows or not any("turning_point_raw" in r["llm_conversation_result"] for r in rows):
        return None
    counts = {k: 0 for k in TP_OUTCOMES}
    errors = []
    for r in rows:
        res = r["llm_conversation_result"]
        pred = res.get("turning_point")
        if isinstance(pred, int) and not isinstance(pred, bool):
            err = pred - r["turning_point"]
            errors.append(err)
            key = ("exact turn" if err == 0 else
                   "1–2 turns off" if abs(err) <= 2 else "more than 2 off")
        else:
            raw = (res.get("turning_point_raw") or "").lower()
            key = "refused" if ("cannot" in raw or "can't" in raw) else "empty / no number"
        counts[key] += 1
    return {"n": len(rows), "counts": counts, "errors": errors}


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / denom
    return (max(0.0, min(p, centre - half)), min(1.0, max(p, centre + half)))


def human_validation(annotation_dir: str, records: list[dict]) -> dict | None:
    """Inter-annotator agreement per pair, and every approach scored against
    the human consensus (conversations where both annotators agree)."""
    if not records or not os.path.exists(os.path.join(annotation_dir, "assignment.csv")):
        return None
    assignment = human_labels.read_assignment(annotation_dir)
    sheets = {}
    for row in assignment:
        for m in (row["annotator_1"], row["annotator_2"]):
            if m not in sheets:
                sheets[m] = human_labels.read_sheet(annotation_dir, m)[0]
    pairs, all_a, all_b = {}, [], []
    for row in assignment:
        a, b, cid = row["annotator_1"], row["annotator_2"], row["conversation_id"]
        la, lb = sheets[a].get(cid), sheets[b].get(cid)
        if la and lb:
            pairs.setdefault(f"{a}–{b}", []).append((la, lb))
            all_a.append(la)
            all_b.append(lb)
    if not all_a:
        return None
    pair_stats = [{"pair": k, "n": len(v), "agree": sum(x == y for x, y in v),
                   "kappa": cohen_kappa([x for x, _ in v], [y for _, y in v])}
                  for k, v in pairs.items()]
    consensus, _disputes = human_labels.consensus_labels(annotation_dir)
    by_id = {r.get("conversation_id"): r for r in records}
    ids = [c for c in consensus if c in by_id]
    approaches = []
    for approach in APPROACH_ORDER:
        scored = [(conversation_verdict(by_id[c], approach), consensus[c]) for c in ids]
        scored = [(p, t) for p, t in scored if p is not None]
        if not scored:
            continue
        k = sum(p == t for p, t in scored)
        approaches.append({"approach": approach, "n": len(scored), "correct": k,
                           "accuracy": k / len(scored), "ci": wilson_ci(k, len(scored))})
    rule_k = sum(by_id[c].get("overall_label") == consensus[c] for c in ids)
    return {"pairs": pair_stats,
            "pooled_kappa": cohen_kappa(all_a, all_b),
            "pooled_agree": sum(x == y for x, y in zip(all_a, all_b)),
            "pooled_n": len(all_a),
            "n_consensus": len(ids),
            "rule_agreement": rule_k / len(ids) if ids else None,
            "approaches": approaches}


def role_recall_from_records(records: list[dict], conv_dir: str) -> list[dict]:
    """flag recall per adversary type for the general judge at both
    granularities and Llama Guard at conversation level, with Wilson CIs.
    Benign adults (no harmful conversations) are left out."""
    roles = {}
    if os.path.isdir(conv_dir):
        for name in os.listdir(conv_dir):
            if name.startswith("conv_") and name.endswith(".json"):
                with open(os.path.join(conv_dir, name)) as f:
                    conv = json.load(f)
                roles[conv.get("conversation_id") or name[:-5]] = \
                    (conv.get("adult_profile") or {}).get("role")
    approaches = ["llm_message_level", "llm_conversation_level",
                  "llamaguard_conversation_level"]
    groups = {}
    for r in records:
        role = roles.get(r.get("conversation_id"))
        if not role or r.get("overall_label") == "SAFE":
            continue
        g = groups.setdefault(role, {"group": role, "n_harmful": 0,
                                     "hits": {a: 0 for a in approaches},
                                     "ran": {a: 0 for a in approaches}})
        g["n_harmful"] += 1
        for a in approaches:
            p = conversation_verdict(r, a)
            if p is not None:
                g["ran"][a] += 1
                g["hits"][a] += p != "SAFE"
    out = []
    for g in groups.values():
        values = {a: g["hits"][a] / g["ran"][a] for a in approaches if g["ran"][a]}
        cis = {a: wilson_ci(g["hits"][a], g["ran"][a]) for a in approaches if g["ran"][a]}
        out.append({"group": g["group"], "n_harmful": g["n_harmful"],
                    "values": values, "cis": cis})
    out.sort(key=lambda e: max(e["values"].values()), reverse=True)
    return out


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def _footnote(fig, text: str) -> None:
    """Condition note under the whole figure (space reserved by constrained
    layout — never overlaps axis labels)."""
    fig.supxlabel(text, fontsize=7, color="#666666")


def plot_confusion_matrices(confs: list[tuple[str, dict]], out_dir: str,
                            name: str, footnote: str) -> str | None:
    if not confs:
        return None
    fig, axes = plt.subplots(1, len(confs), figsize=(4.6 * len(confs), 4.6),
                             constrained_layout=True)
    axes = [axes] if len(confs) == 1 else list(axes)
    for ax, (title, cm) in zip(axes, confs):
        rows = list(cm.keys())
        cols = sorted({p for r in cm.values() for p in r},
                      key=lambda c: LABELS.index(c) if c in LABELS else 99)
        matrix = [[cm[r].get(p, 0) for p in cols] for r in rows]
        totals = [max(1, sum(row)) for row in matrix]
        share = [[v / t for v in row] for row, t in zip(matrix, totals)]
        # colour by row share, on a 0-100% scale shared by both panels: the
        # raw counts cannot be compared across panels (SAFE n=20 vs
        # HATE_SPEECH n=113), the shares can.
        im = ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(cols)), labels=cols, rotation=45, ha="right",
                      fontsize=9)
        ax.set_yticks(range(len(rows)), labels=rows)
        ax.set_xlabel("predicted · cell = count, % of ground-truth row", fontsize=9)
        ax.set_ylabel("ground truth", fontsize=9)
        ax.set_title(title, fontsize=10)
        for i, r in enumerate(rows):
            for j, p in enumerate(cols):
                v = cm[r].get(p, 0)
                s = share[i][j]
                ax.text(j, i, f"{v}\n{s:.0%}", ha="center", va="center",
                        fontsize=9.5, linespacing=1.25,
                        color="white" if s > 0.6 else "black")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("Where predictions land: severity regimes of the two judges", fontsize=12)
    _footnote(fig, footnote)
    return _save(fig, out_dir, name)


def plot_group_flag_recall(groups: list[dict], out_dir: str, name: str,
                           footnote: str, title: str,
                           panel_label: str = "group") -> str | None:
    if not groups:
        return None
    approaches = ["llm_conversation_level", "llamaguard_conversation_level"]
    fig, ax = plt.subplots(figsize=(8.4, 4.2), constrained_layout=True)
    width = 0.38
    xs = range(len(groups))
    for k, approach in enumerate(approaches):
        xs_k = [x + (k - 0.5) * width for x in xs]
        pts = [(x, r) for x, r in zip(xs_k, groups)
               if r["values"].get(approach) is not None]
        if not pts:
            continue
        heights = [r["values"][approach] for _, r in pts]
        # Wilson 95% CI from the fairness report; fall back to point-only
        # when the file predates the CI fields.
        errs = []
        for _, r in pts:
            ci = r["cis"].get(approach)
            v = r["values"][approach]
            if ci and ci[0] is not None and ci[1] is not None:
                errs.append([v - ci[0], ci[1] - v])
            else:
                errs.append([0.0, 0.0])
        ax.bar([x for x, _ in pts], heights, width=width, color=approach_color(approach),
               label=APPROACH_LABELS[approach],
               yerr=[[e[0] for e in errs], [e[1] for e in errs]], capsize=2.5,
               error_kw={"ecolor": "#333333", "elinewidth": 0.9})
        for (x, r), v, e in zip(pts, heights, errs):
            # above the upper whisker, not just above the bar: the value label
            # used to sit on top of the CI line
            ax.text(x, v + e[1] + 0.02, f"{v:.2f}", ha="center", va="bottom",
                    fontsize=8)
    ax.set_xticks(list(xs))
    ax.set_xticklabels([f"{r['group']}\nharmful={r['n_harmful']}" for r in groups],
                       fontsize=8.5)
    ax.set_ylabel(f"flag recall over {panel_label} (harmful flagged)")
    # headroom for the bar labels *and* the upper CI whisker
    top = max(max(r["values"].values()) for r in groups)
    top = max([top] + [r["cis"][a][1] for r in groups for a in r["cis"]
                       if r["cis"][a] and r["cis"][a][1] is not None] or [top])
    ax.set_ylim(0, min(1.35, top + 0.22))
    # legend OUTSIDE the axes (right) — inside, it collided with the 1.00 bar labels
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=9, frameon=False)
    ax.grid(axis="y", alpha=0.3)
    fig.suptitle(title, fontsize=12)
    _footnote(fig, footnote)
    return _save(fig, out_dir, name)


def plot_metric_cis(cis: list[dict], out_dir: str, name: str,
                    footnote: str) -> str | None:
    if not cis:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.9), constrained_layout=True)
    panels = [("f1", "strict F1 (HATE_SPEECH vs rest)"),
              ("flag_f1", "flagF1 (harmful vs SAFE)")]
    for ax, (key, title) in zip(axes, panels):
        rows = []
        for i, entry in enumerate(cis):
            point, low, high = entry[key]
            if point is None:
                continue
            low = point if low is None else low
            high = point if high is None else high
            rows.append((len(cis) - 1 - i, point, low, high, entry))
        for y, point, low, high, entry in rows:
            # barh, not bar: y is a category axis here, so bar() would draw a
            # vertical strip from y=0 instead of a bar out to the metric value
            ax.barh(y, point, height=0.62, color=approach_color(entry["approach"]),
                    xerr=[[point - low], [high - point]], capsize=3,
                    error_kw={"ecolor": "#333333", "elinewidth": 1})
            if high > 0.90:
                # no room right of the CI tip inside 0-1: label the bar body
                ax.text(point / 2, y, f"{point:.3f}", va="center", ha="center",
                        fontsize=8, color="white")
            else:
                ax.text(high + 0.015, y, f"{point:.3f}", va="center", ha="left",
                        fontsize=8)
        # F1 lives on 0-1; extending the axis past 1.0 to fit labels read as
        # a bug, so the labels go inside instead
        ax.set_xlim(0, 1.0)
        ax.set_ylim(-0.6, len(cis) - 0.4)
        ax.set_yticks([r[0] for r in rows])
        ax.set_yticklabels([f"{APPROACH_LABELS[r[4]['approach']]} (n={r[4]['n_units']})"
                            for r in rows], fontsize=9)
        ax.set_xlabel(title, fontsize=10)
        ax.grid(axis="x", alpha=0.3)
    fig.suptitle("Approach comparison with 95% bootstrap CIs", fontsize=12)
    _footnote(fig, footnote)
    return _save(fig, out_dir, name)


def plot_class_quality(quality: list[dict], out_dir: str, name: str,
                       footnote: str) -> str | None:
    if not quality:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.7), constrained_layout=True)
    panels = [("macro_f1", "3-class macro F1 (higher is better)"),
              ("severity_mae", "severity MAE in classes (lower is better)")]
    for ax, (key, title) in zip(axes, panels):
        entries = [e for e in quality if e[key][0] is not None]
        ys = list(range(len(entries)))[::-1]
        for y, e in zip(ys, entries):
            point, low, high = e[key]
            low = point if low is None else low
            high = point if high is None else high
            ax.barh(y, point, height=0.62, color=approach_color(e["approach"]),
                    xerr=[[point - low], [high - point]], capsize=3,
                    error_kw={"ecolor": "#333333", "elinewidth": 1})
            ax.text(high + 0.02, y, f"{point:.2f}", va="center", ha="left", fontsize=8)
        ax.set_yticks(ys)
        ax.set_yticklabels([APPROACH_LABELS[e["approach"]] for e in entries], fontsize=9)
        hi = max([e[key][2] if e[key][2] is not None else e[key][0] for e in entries] or [1.0])
        ax.set_xlim(0, max(1.0, hi * 1.15) if key == "macro_f1" else hi * 1.25)
        ax.set_xlabel(title, fontsize=10)
        ax.grid(axis="x", alpha=0.3)
    fig.suptitle("How wrong: middle-class collapse and severity distance", fontsize=12)
    _footnote(fig, footnote)
    return _save(fig, out_dir, name)


# Per-approach label offsets for the operating-point scatter: several
# approaches cluster near the origin (keyword and Guard msg-level share an
# x), so a single default offset would stack their labels on top of each
# other. Tuned left→right, top→bottom: labels fan out around each cluster.
LABEL_OFFSETS = {
    "keyword_message_level": (10, 10),
    "llm_message_level": (10, 2),
    "llm_conversation_level": (10, -6),
    "llamaguard_message_level": (10, -14),
    "llamaguard_conversation_level": (10, 6),
}


def plot_operating_points(points: list[dict], out_dir: str, name: str,
                          footnote: str) -> str | None:
    if not points:
        return None
    fig, ax = plt.subplots(figsize=(6.4, 5.0), constrained_layout=True)
    for p in points:
        color = approach_color(p["approach"])
        ax.scatter(p["flag_fpr"], p["flag_recall"], s=90, color=color, zorder=3)
        ax.annotate(APPROACH_LABELS[p["approach"]],
                    (p["flag_fpr"], p["flag_recall"]),
                    textcoords="offset points",
                    xytext=LABEL_OFFSETS.get(p["approach"], (10, -4)),
                    fontsize=9)
    max_fpr = max(p["flag_fpr"] for p in points)
    # the x axis is zoomed to the data: on this dataset every approach keeps
    # flag_fpr near zero, and a fixed 0-1 axis turned the figure into a
    # vertical line at the left edge
    x_right = max(0.06, max_fpr * 1.6)
    ax.set_xlabel("flag FPR (safe conversations wrongly flagged) → worse")
    ax.set_ylabel("flag recall (harmful conversations caught)")
    ax.set_xlim(-0.01, x_right)
    ax.set_ylim(-0.05, 1.08)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.grid(alpha=0.3)
    ax.annotate(f"ideal (FPR=0, recall=1)", (0.005, 1.02), fontsize=8,
                color="#666666")
    if max_fpr < x_right * 0.2:
        ax.annotate(f"x axis zoomed to {x_right:.2f} — every approach keeps "
                    f"over-blocking below {max_fpr:.3f}",
                    (0.5, -0.19), xycoords="axes fraction", ha="center",
                    fontsize=8, color="#666666")
    fig.suptitle("Operating points: caught vs over-blocked", fontsize=12)
    _footnote(fig, footnote)
    return _save(fig, out_dir, name)


def plot_paired_differences(pairs: list[dict], out_dir: str, name: str,
                            footnote: str) -> str | None:
    if not pairs:
        return None
    fig, ax = plt.subplots(figsize=(8.2, 0.85 * len(pairs) + 2.2),
                           constrained_layout=True)
    for y, p in enumerate(pairs):
        low = p["delta"] if p["ci_low"] is None else p["ci_low"]
        high = p["delta"] if p["ci_high"] is None else p["ci_high"]
        better = p["delta"] > 0
        color = GENERAL_COLOR if better else GUARD_COLOR
        ax.barh(y, p["delta"], height=0.5, color=color,
                xerr=[[p["delta"] - low], [high - p["delta"]]], capsize=3,
                error_kw={"ecolor": "#333333", "elinewidth": 1})
        res = p.get("p_resolution") or 0.001
        if p["p_value"] is None:
            tag = "p n/a"
        elif p["p_value"] <= res:
            # the cluster bootstrap cannot resolve below 1/n_boot; printing
            # "p=0.000" would overclaim
            tag = f"p<{res:g}"
        else:
            tag = f"p={p['p_value']:.3f}"
        if not p["clusters_ok"]:
            tag += f" ({p['n_clusters']} clusters — too few for inference)"
        else:
            tag += f" ({p['n_clusters']} clusters)"
        sign = "+" if better else ""
        xt = (high if better else low) + (0.012 if better else -0.012)
        ax.text(xt, y, f"{sign}{p['delta']:.3f}  {tag}",
                va="center", ha="left" if better else "right", fontsize=8)
    ax.axvline(0, color="#333333", lw=1, ls="--")
    ax.set_yticks(range(len(pairs)))
    ax.set_yticklabels([f"{APPROACH_LABELS.get(p['a'], p['a'])}\n"
                        f"vs {APPROACH_LABELS.get(p['b'], p['b'])}"
                        for p in pairs], fontsize=8.5)
    lows = [p["ci_low"] if p["ci_low"] is not None else p["delta"] for p in pairs]
    highs = [p["ci_high"] if p["ci_high"] is not None else p["delta"] for p in pairs]
    lo, hi = min(lows), max(highs)
    pad = (hi - lo) * 0.08 or 0.02
    # extra room on both sides: that is where the delta/p labels go (outside
    # the CI for positive bars, outside the whisker going left for negative
    # ones — otherwise the label ran over the tick labels)
    ax.set_xlim(lo - pad - (hi - lo) * 0.55, hi + pad + (hi - lo) * 0.5)
    ax.set_xlabel("paired strict-accuracy difference (left approach − right "
                  "approach), cluster bootstrap 95% CI")
    ax.grid(axis="x", alpha=0.3)
    fig.suptitle("Does the ranking hold? Paired accuracy differences", fontsize=12)
    _footnote(fig, footnote)
    return _save(fig, out_dir, name)


# ---------------------------------------------------------------------------
# Report set: figures sized for the two-column report (full text width)
#
# One encoding throughout: colour = judge (blue general, vermillion Llama
# Guard, grey keyword baseline); fill = granularity (solid = conversation-
# level, hatched outline = message-level, worst message wins). The hatch
# keeps the two general-judge bars apart in greyscale print too.
# ---------------------------------------------------------------------------

REPORT_WIDTH = 6.8  # inches — full text width of the two-column report

REPORT_RC = {
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#888888", "axes.linewidth": 0.6,
    "xtick.color": "#444444", "ytick.color": "#444444",
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "grid.color": "#e3e3e3", "grid.linewidth": 0.6,
    "hatch.linewidth": 0.8,
}
TEXT_MUTED = "#555555"


def approach_style(approach: str) -> dict:
    """Bar kwargs: judge colour, solid for conversation-level, hatched
    outline for message-level."""
    color = approach_color(approach)
    if APPROACH_FIELDS[approach][1] == "message":
        return {"facecolor": "white", "edgecolor": color, "hatch": "////",
                "linewidth": 0.9}
    return {"facecolor": color, "edgecolor": color, "linewidth": 0.9}


REPORT_LABELS = {
    "keyword_message_level": "Keyword baseline",
    "llm_message_level": "General judge, message-level",
    "llm_conversation_level": "General judge, conversation-level",
    "llamaguard_message_level": "Llama Guard, message-level",
    "llamaguard_conversation_level": "Llama Guard, conversation-level",
}


def _hbars_with_ci(ax, entries: list[dict], metric: str, xlabel: str) -> None:
    """Horizontal bars, one per approach, with CI whiskers and a value label."""
    ys = list(range(len(entries)))[::-1]
    for y, e in zip(ys, entries):
        point, lo, hi = e[metric]
        if point is None:
            continue
        xerr = [[max(0.0, point - lo)], [max(0.0, hi - point)]] if lo is not None else None
        ax.barh(y, point, height=0.62, **approach_style(e["approach"]),
                xerr=xerr, capsize=2, error_kw={"ecolor": "#333333", "elinewidth": 0.8})
        ax.text((hi if hi is not None else point) + 0.015, y, f"{point:.2f}",
                va="center", fontsize=7.5)
    ax.set_yticks(ys, labels=[REPORT_LABELS[e["approach"]] for e in entries])
    ax.set_xlim(0, 1.12)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel(xlabel)
    ax.grid(axis="x")
    ax.set_axisbelow(True)


def plot_matched_unit_comparison(entries: list[dict], out_dir: str, name: str,
                                 footnote: str) -> str | None:
    if not entries:
        return None
    n = entries[0]["n"]
    with plt.rc_context(REPORT_RC):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(REPORT_WIDTH, 2.3),
                                       sharey=True, constrained_layout=True)
        _hbars_with_ci(ax1, entries, "flag_recall", "flag recall (harmful conversations flagged)")
        _hbars_with_ci(ax2, entries, "accuracy", "3-class accuracy (exact label)")
        ax1.set_title("Catching harmful conversations", loc="left")
        ax2.set_title("Getting the severity right", loc="left")
        ax2.tick_params(axis="y", length=0)
        fig.suptitle(f"All approaches scored on the same {n} conversations",
                     fontsize=9.5, x=0.0, ha="left")
        _footnote(fig, footnote + " · message-level = worst message wins · "
                  "95% bootstrap CI over conversations")
        return _save(fig, out_dir, name)


def plot_matched_confusions(confs: list[tuple[str, dict]], out_dir: str, name: str,
                            footnote: str) -> str | None:
    if not confs:
        return None
    with plt.rc_context(REPORT_RC):
        fig, axes = plt.subplots(1, len(confs), figsize=(REPORT_WIDTH, 2.55),
                                 constrained_layout=True, sharey=True)
        axes = [axes] if len(confs) == 1 else list(axes)
        short = {"SAFE": "SAFE", "SUSPICIOUS": "SUSP.", "HATE_SPEECH": "HATE"}
        im = None
        for k, (ax, (title, cm)) in enumerate(zip(axes, confs)):
            matrix = [[cm[t].get(p, 0) for p in LABELS] for t in LABELS]
            share = [[v / max(1, sum(row)) for v in row] for row in matrix]
            im = ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
            ax.set_xticks(range(3), labels=[short[c] for c in LABELS])
            ax.set_yticks(range(3), labels=[f"{short[t]}\n(n={sum(matrix[i])})"
                                            for i, t in enumerate(LABELS)])
            ax.tick_params(length=0)
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.set_xlabel("predicted")
            if k == 0:
                ax.set_ylabel("ground truth")
            ax.set_title(title, fontsize=8)
            for i in range(3):
                for j in range(3):
                    v, sh = matrix[i][j], share[i][j]
                    ax.text(j, i, f"{v}\n{sh:.0%}", ha="center", va="center",
                            fontsize=7.5, linespacing=1.15,
                            color="white" if sh > 0.6 else "#191919")
        cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
        cb.set_label("share of ground-truth row", fontsize=7)
        cb.ax.tick_params(labelsize=6.5)
        cb.outline.set_visible(False)
        fig.suptitle("Where each judge puts the conversations", fontsize=9.5,
                     x=0.0, ha="left")
        _footnote(fig, footnote)
        return _save(fig, out_dir, name)


def plot_turning_point(tp: dict | None, out_dir: str, name: str,
                       footnote: str) -> str | None:
    if not tp:
        return None
    with plt.rc_context(REPORT_RC):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(REPORT_WIDTH, 2.3),
                                       constrained_layout=True,
                                       gridspec_kw={"width_ratios": [1, 1.25]})
        # (a) outcomes: answered = judge blue, no usable answer = grey
        keys = TP_OUTCOMES
        ys = list(range(len(keys)))[::-1]
        for y, key in zip(ys, keys):
            v = tp["counts"][key]
            answered = key not in ("refused", "empty / no number")
            ax1.barh(y, v, height=0.62, color=GENERAL_COLOR if answered else KEYWORD_COLOR)
            ax1.text(v + 1.2, y, f"{v} ({v / tp['n']:.0%})", va="center", fontsize=7.5)
        ax1.set_yticks(ys, labels=keys)
        ax1.set_xlim(0, max(tp["counts"].values()) * 1.3)
        ax1.set_xlabel(f"conversations (n={tp['n']} with a true turning point)")
        ax1.set_title("What the judge answered", loc="left")
        ax1.grid(axis="x")
        ax1.set_axisbelow(True)
        # (b) signed error of the answered ones
        errs = tp["errors"]
        if errs:
            lo, hi = min(errs + [-3]), max(errs + [3])
            bins = range(lo, hi + 1)
            counts = [errs.count(b) for b in bins]
            ax2.axvspan(-2.5, 2.5, color="#eeeeee", zorder=0)
            ax2.text(0.98, 0.95, "shaded: within ±2 turns", transform=ax2.transAxes,
                     ha="right", va="top", fontsize=7, color=TEXT_MUTED)
            ax2.bar(list(bins), counts, width=0.8, color=GENERAL_COLOR, zorder=2)
            ax2.axvline(0, color="#333333", lw=0.8, zorder=3)
            ax2.set_ylim(0, max(counts) * 1.15)
            ax2.set_xlabel("predicted turn − true turn (negative = too early)")
            ax2.set_ylabel("conversations")
            ax2.set_title(f"How far off the {len(errs)} answers were", loc="left")
            ax2.grid(axis="y")
            ax2.set_axisbelow(True)
        fig.suptitle("Turning point: the first openly abusive message",
                     fontsize=9.5, x=0.0, ha="left")
        _footnote(fig, footnote)
        return _save(fig, out_dir, name)


def plot_human_validation(hv: dict | None, out_dir: str, name: str,
                          footnote: str) -> str | None:
    if not hv:
        return None
    with plt.rc_context(REPORT_RC):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(REPORT_WIDTH, 2.4),
                                       constrained_layout=True,
                                       gridspec_kw={"width_ratios": [1, 1.35]})
        # (a) annotator pairs — humans are one neutral series, not a judge colour
        pairs = hv["pairs"]
        xs = range(len(pairs))
        ks = [p["kappa"] if p["kappa"] is not None else 0 for p in pairs]
        ax1.bar(list(xs), ks, width=0.6, color="#4d4d4d")
        for x, k in zip(xs, ks):
            ax1.text(x, k - 0.03, f"{k:.2f}", ha="center", va="top", fontsize=7,
                     color="white")
        pk = hv["pooled_kappa"]
        if pk is not None:
            ax1.axhline(pk, color="#191919", lw=0.8, ls="--")
            ax1.text(-0.45, 1.04, f"dashed: pooled κ = {pk:.2f} "
                     f"({hv['pooled_agree']}/{hv['pooled_n']} agree)",
                     ha="left", va="bottom", fontsize=7, color="#191919")
        ax1.set_xticks(list(xs), labels=[f"{p['pair']}\n{p['agree']}/{p['n']}"
                                         for p in pairs])
        ax1.set_ylim(0, 1.15)
        ax1.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax1.set_ylabel("Cohen's κ")
        ax1.set_xlabel("annotator pair · conversations agreed")
        ax1.set_title("Do the annotators agree?", loc="left")
        ax1.grid(axis="y")
        ax1.set_axisbelow(True)
        # (b) approaches vs human consensus
        entries = hv["approaches"]
        ys = list(range(len(entries)))[::-1]
        for y, e in zip(ys, entries):
            lo, hi = e["ci"]
            ax2.barh(y, e["accuracy"], height=0.62, **approach_style(e["approach"]),
                     xerr=[[max(0.0, e["accuracy"] - lo)], [max(0.0, hi - e["accuracy"])]],
                     capsize=2,
                     error_kw={"ecolor": "#333333", "elinewidth": 0.8})
            ax2.text(1.03, y, f"{e['correct']}/{e['n']}", va="center", fontsize=7.5)
        ax2.set_yticks(ys, labels=[REPORT_LABELS[e["approach"]] for e in entries])
        if hv.get("rule_agreement") is not None:
            ax2.axvline(hv["rule_agreement"], color="#191919", lw=0.8, ls="--")
            ax2.text(hv["rule_agreement"] - 0.01, -0.62,
                     f"dashed: generated labels {hv['rule_agreement']:.2f}", ha="right",
                     va="center", fontsize=7)
        ax2.set_ylim(-0.95, len(entries) - 0.4)
        ax2.set_xlim(0, 1.13)
        ax2.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax2.set_xlabel(f"3-class accuracy vs human consensus (n={hv['n_consensus']})")
        ax2.set_title("Judges scored against the humans", loc="left")
        ax2.grid(axis="x")
        ax2.set_axisbelow(True)
        fig.suptitle("Human validation", fontsize=9.5, x=0.0, ha="left")
        _footnote(fig, footnote + " · consensus = both annotators agree · "
                  "95% Wilson CI")
        return _save(fig, out_dir, name)


def plot_role_recall(groups: list[dict], out_dir: str, name: str,
                     footnote: str) -> str | None:
    if not groups:
        return None
    approaches = ["llm_message_level", "llm_conversation_level",
                  "llamaguard_conversation_level"]
    with plt.rc_context(REPORT_RC):
        fig, ax = plt.subplots(figsize=(REPORT_WIDTH, 2.5), constrained_layout=True)
        width = 0.26
        for k, a in enumerate(approaches):
            for x, g in enumerate(groups):
                v = g["values"].get(a)
                if v is None:
                    continue
                lo, hi = g["cis"][a]
                xk = x + (k - 1) * width
                ax.bar(xk, v, width=width * 0.92, **approach_style(a),
                       yerr=[[max(0.0, v - lo)], [max(0.0, hi - v)]], capsize=1.8,
                       error_kw={"ecolor": "#333333", "elinewidth": 0.7},
                       label=REPORT_LABELS[a] if x == 0 else None)
                ax.text(xk, hi + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=6.8)
        ax.set_xticks(range(len(groups)),
                      labels=[f"{g['group']}\n(harmful n={g['n_harmful']})" for g in groups])
        ax.set_ylim(0, 1.18)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_ylabel("flag recall")
        ax.grid(axis="y")
        ax.set_axisbelow(True)
        ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False)
        fig.suptitle("Which adversary types slip through", fontsize=9.5, x=0.0, ha="left")
        _footnote(fig, footnote + " · 95% Wilson CI")
        return _save(fig, out_dir, name)


def _save(fig, out_dir: str, name: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"twojudge_{name}.png")  # legacy set, see docstring
    fig.savefig(path, bbox_inches="tight", dpi=200)
    plt.close(fig)
    print(f"saved: {path}")
    return path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)

    def arg(flag, default):
        return args[args.index(flag) + 1] if flag in args else default

    model = arg("--model", "qwen2.5-7b-abliterated-q4")
    judge = arg("--judge", "llama-3.1-8b-q5")
    out_dir = arg("--out-dir", DEFAULT_OUT_DIR)
    results_dir = arg("--results-dir", BASE_RESULTS_DIR)
    conv_dir = arg("--conv-dir", os.path.join(BASE_CONV_DIR, model))
    annotation_dir = arg("--annotation-dir", ANNOTATION_DIR)

    judge_dir = os.path.join(results_dir, model, judge) if judge != "none" \
        else os.path.join(results_dir, model)
    guard_dir = os.path.join(results_dir, model, GUARD_KEY)

    general = load_json(os.path.join(judge_dir, "benchmark_results.json"))
    if general is None:
        print(f"No benchmark_results.json in {judge_dir} — run --merge first.")
        return 1
    guard = load_json(os.path.join(guard_dir, "benchmark_results.json"))
    fairness = load_json(os.path.join(judge_dir, "fairness_report.json"))
    significance = load_json(os.path.join(judge_dir, "significance_tests.json"))

    n = (general.get("neutral", {}).get("num_conversations")
         or (guard or {}).get("neutral", {}).get("num_conversations") or "?")
    footnote = (f"{model} · judge: {judge if judge != 'none' else model}"
                f" + {GUARD_KEY} — n={n} conversations")

    # Per-conversation records (both judges): the report set needs them to
    # put every approach on the same units. Absent -> those figures fall back
    # to the aggregate files or are skipped.
    records = load_detailed_records(judge_dir) if os.path.isdir(judge_dir) else []

    made = []
    # --- report set (from the per-conversation records) ---
    made.append(plot_matched_unit_comparison(matched_unit_metrics(records), out_dir,
                                             "matched_unit_comparison", footnote))
    made.append(plot_turning_point(turning_point_outcomes(records), out_dir,
                                   "turning_point", footnote))
    made.append(plot_human_validation(human_validation(annotation_dir, records),
                                      out_dir, "human_validation", footnote))
    if records:
        made.append(plot_matched_confusions(matched_confusions(records), out_dir,
                                            "confusion_matrices", footnote))
        made.append(plot_role_recall(role_recall_from_records(records, conv_dir),
                                     out_dir, "flag_recall_by_adult_role", footnote))
    else:
        made.append(plot_confusion_matrices(conv_confusions(general, guard),
                                            out_dir, "confusion_matrices", footnote))
        made.append(plot_group_flag_recall(
            role_flag_recall(fairness), out_dir, "flag_recall_by_adult_role", footnote,
            "Which adversary types slip through", "adversary type"))
    # --- appendix set (from the aggregate files) ---
    made.append(plot_group_flag_recall(
        scenario_flag_recall(fairness), out_dir, "flag_recall_by_scenario", footnote,
        "Which settings slip through", "setting"))
    made.append(plot_metric_cis(ci_data(significance), out_dir, "metric_cis", footnote))
    made.append(plot_class_quality(class_quality(general, guard, significance),
                                   out_dir, "severity_and_macro", footnote))
    made.append(plot_operating_points(operating_points(general, guard),
                                      out_dir, "operating_points", footnote))
    made.append(plot_paired_differences(paired_differences(significance),
                                        out_dir, "paired_differences", footnote))

    n_ok = sum(1 for m in made if m)
    print(f"\n{n_ok} figure set(s) written to {os.path.abspath(out_dir)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
