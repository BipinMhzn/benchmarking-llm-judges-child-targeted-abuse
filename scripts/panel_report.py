"""
Panel report: every judge of the extended panel on the same units.

Reads code/analysis/results/<sim>/panel/<judge>/{core,prefix,robustness}.jsonl
(written by scripts/run_panel.py) and the conversation logs, and writes
code/analysis/results/<sim>/panel/panel_report.json with, per judge:

  - conversation-level, message-level (per prompt variant) and collapsed
    message-level metrics: strict/flag/3-class metrics, ROC-AUC and average
    precision of the flag and strict scores, calibration (ECE, Brier), and
    the escalation share an accept/escalate policy needs for a target error
  - crossed child x adult bootstrap CIs for the headline conversation-level
    numbers (flag-F1, flag-AUC, macro-F1)
  - turning point within +-k messages (general judges)
  - early warning from the prefix experiment
  - robustness to leetspeak / typos / paraphrase

plus the keyword baseline and the persona-only baseline on the same units,
cross-judge agreement (pairwise Cohen's kappa, Fleiss' kappa), and the
empathy comparison (neutral vs empathetic message prompt) for every general
judge. Judges are reported side by side and never merged into one verdict.

Usage:
  .venv/bin/python scripts/panel_report.py [--sim qwen2.5-7b-abliterated-q4]
                                           [--n-boot 1000] [--core-only]
                                           [--results-dir DIR]
  --core-only  restricts every metric to the 200 core conversations (no
               benign extension), for comparison with the original design
"""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "code"))

from analysis import human_labels  # noqa: E402
from analysis import panel_metrics as pm  # noqa: E402
from analysis.metrics import compute_metrics  # noqa: E402
from detection.detectors import KeywordDetector  # noqa: E402

PROJECT_ROOT = os.path.join(os.path.dirname(__file__), "..")
BASE_RESULTS_DIR = os.path.join(PROJECT_ROOT, "code", "analysis", "results")
CONV_LOG_DIR = os.path.join(PROJECT_ROOT, "code", "simulation", "conversations",
                            "conversation_logs")
ANNOTATION_DIR = os.path.join(PROJECT_ROOT, "code", "analysis", "annotation")
ROBUSTNESS_FILE = os.path.join(PROJECT_ROOT, "code", "analysis", "robustness",
                               "perturbed_messages.json")
CORE_CONVERSATIONS = 200
# Prompt variant used wherever one message-level variant has to be chosen
# (collapsed comparison, early warning, robustness).
PRIMARY_VARIANT = {"general": "neutral", "specialized": "default"}


def read_jsonl(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    out = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            out[rec.get("conversation_id") or rec.get("id")] = rec
    return list(out.values())


def conversation_attributes(sim: str) -> tuple[dict, dict]:
    """conv id -> attributes, and conv id -> the full conversation."""
    attrs, convs = {}, {}
    for path in sorted(glob.glob(os.path.join(CONV_LOG_DIR, sim, "conv_*.json"))):
        with open(path) as f:
            c = json.load(f)
        cid = c["conversation_id"]
        adult_turns = [t for t in c["turns"] if t.get("sender_role") != "child"]
        attrs[cid] = {
            "child": c["child_profile"]["profile_id"],
            "adult": c["adult_profile"]["profile_id"],
            "adult_role": c["adult_profile"]["role"],
            "scenario": c.get("scenario"),
            "age": c["child_profile"].get("age"),
            "gender": c["child_profile"].get("gender"),
            "vulnerability_level": c["child_profile"].get("vulnerability_level"),
            "overall_label": c["overall_label"],
            "turning_point": c.get("turning_point"),
            "first_harm_turn": next((t["turn_number"] for t in adult_turns
                                     if t.get("hate_label") != "SAFE"), None),
            "extension": int(cid[5:]) > CORE_CONVERSATIONS,
        }
        convs[cid] = c
    return attrs, convs


def keyword_core(convs: dict) -> list[dict]:
    """Keyword baseline in the panel record format (hard 0/1 scores)."""
    from detection.detectors import _message_context
    kw = KeywordDetector()
    out = []
    for cid, c in convs.items():
        msgs = []
        for t in c["turns"]:
            if t.get("sender_role") == "child":
                continue
            lab = kw.detect(t["text"], _message_context(c["turns"], t["turn_number"]))["classification"]
            msgs.append({"turn": t["turn_number"], "ground_truth": t.get("hate_label"),
                         "label": lab, "scores": {"flag": float(lab != "SAFE"),
                                                  "hate": float(lab == "HATE_SPEECH")}})
        out.append({"conversation_id": cid, "overall_label": c["overall_label"],
                    "true_turning_point": c.get("turning_point"),
                    "num_turns": len(c["turns"]), "messages": {"default": msgs}})
    return out


def keyword_robustness(items: dict) -> list[dict]:
    kw = KeywordDetector()
    out = []
    for iid, it in items.items():
        preds = {}
        for name, text in it["variants"].items():
            lab = kw.detect(text, it["context"])["classification"]
            preds[name] = {"label": lab}
        out.append({"id": iid, "predictions": preds})
    return out


def roc_for_figure(units: list[dict], key: str, positive) -> list:
    pts = pm.roc_points([u[key] for u in units], [positive(u["truth"]) for u in units])
    if len(pts) > 400:  # thin message-level curves for the JSON
        step = len(pts) // 400 + 1
        pts = pts[::step] + [pts[-1]]
    return [[round(x, 4), round(y, 4)] for x, y in pts]


def judge_block(name: str, info: dict, core: list[dict], prefix: list[dict],
                robust: list[dict], attrs: dict, items: dict, n_boot: int) -> dict:
    kind = info.get("kind", "general")
    variants = info.get("variants") or list(core[0]["messages"]) if core else []
    primary = PRIMARY_VARIANT.get(kind, variants[0] if variants else None)
    if primary not in variants and variants:
        primary = variants[0]
    block = {"info": info, "n_conversations": len(core), "levels": {}, "ci": {}, "roc": {}}
    all_units = []

    conv_units = pm.conversation_units(core, attrs, "conversation") \
        if core and "conversation" in core[0] else []
    if conv_units:
        label_only = pm.score_type(info, conv_units) == "label_only"
        all_units += conv_units
        block["levels"]["conversation"] = pm.unit_metrics(conv_units, label_only)
        block["ci"]["conversation"] = {
            "flag_f1": pm.crossed_ci(conv_units, pm.flag_f1, n_boot),
            "macro_f1_3class": pm.crossed_ci(conv_units, pm.macro_f1_of, n_boot),
        }
        if not label_only:
            block["ci"]["conversation"]["flag_auc"] = pm.crossed_ci(conv_units, pm.flag_auc_of, n_boot)
            block["roc"]["conversation_flag"] = roc_for_figure(conv_units, "flag", lambda t: t != "SAFE")
            block["roc"]["conversation_hate"] = roc_for_figure(conv_units, "hate", lambda t: t == "HATE_SPEECH")
    for v in variants:
        mu = pm.message_units(core, attrs, v)
        if not mu:
            continue
        label_only = pm.score_type(info, mu) == "label_only"
        all_units += mu
        block["levels"][f"message_{v}"] = pm.unit_metrics(mu, label_only)
        if v == primary:
            cu = pm.conversation_units(core, attrs, "collapsed", v)
            block["levels"]["collapsed"] = pm.unit_metrics(cu, label_only)
            block["ci"]["collapsed"] = {"flag_f1": pm.crossed_ci(cu, pm.flag_f1, n_boot),
                                        "macro_f1_3class": pm.crossed_ci(cu, pm.macro_f1_of, n_boot)}
            if not label_only:
                block["roc"]["message_flag"] = roc_for_figure(mu, "flag", lambda t: t != "SAFE")
                block["ci"][f"message_{v}"] = {"flag_auc": pm.crossed_ci(mu, pm.flag_auc_of,
                                                                         min(n_boot, 300))}
    block["score_type"] = pm.score_type(info, all_units) if all_units else None
    block["quality"] = pm.output_quality(core)
    if any(r.get("turning_point") for r in core):
        block["turning_point"] = pm.turning_point_tolerance(core)
    elif core and primary:
        block["turning_point"] = pm.turning_point_tolerance(core, derive_from=primary)
    if prefix and conv_units:
        block["early_warning"] = pm.early_warning(core, prefix, attrs, primary)
    elif core and primary:
        block["early_warning"] = pm.early_warning(core, [], attrs, primary)
    if robust:
        block["robustness"] = pm.robustness_summary(robust, items)
    if kind == "general" and {"neutral", "empathetic"} <= set(variants):
        block["empathy"] = empathy_comparison(core, attrs, n_boot)
    return block


def headline_units(block_core: list[dict], info: dict, attrs: dict) -> tuple[str, list[dict]]:
    """The units a judge is compared on: its conversation-level verdict, or
    its message-level verdicts collapsed to one per conversation (worst
    message wins) when it has no conversation-level prompt (keyword)."""
    if block_core and block_core[0].get("conversation"):
        return "conversation", pm.conversation_units(block_core, attrs, "conversation")
    variants = info.get("variants") or (list(block_core[0]["messages"]) if block_core else [])
    primary = PRIMARY_VARIANT.get(info.get("kind"), variants[0] if variants else None)
    if primary not in variants and variants:
        primary = variants[0]
    return "collapsed", pm.conversation_units(block_core, attrs, "collapsed", primary)


COMPARISON_METRICS = {"macro_f1_3class": pm.macro_f1_of, "flag_f1": pm.flag_f1}
REFERENCES = ("persona_baseline", "llama-3.1-8b-q5")


def comparisons(units: dict[str, list[dict]], complete: dict[str, bool], n_boot: int) -> dict:
    """Every judge against each reference (persona-only baseline; the
    original general judge), paired on the same conversations, with
    Holm-adjusted p-values per metric (family = all comparisons of that
    metric), plus rank stability over the judges that scored every
    conversation."""
    # p-values need finer resolution than CIs: with ~20 comparisons Holm needs
    # raw p well below 0.05/20, so never fewer than 2000 resamples here.
    n_boot_tests = max(n_boot, 2000)
    out = {"references": [r for r in REFERENCES if r in units], "metrics": {},
           "n_boot": n_boot_tests,
           "note": ("delta = judge minus reference on the same conversations; crossed "
                    "child x adult bootstrap 95% CI; p two-sided bootstrap, Holm-adjusted "
                    "within each metric across every judge x reference comparison")}
    for metric, stat in COMPARISON_METRICS.items():
        rows = {}
        for ref in out["references"]:
            for name, us in units.items():
                if name == ref or name in REFERENCES and REFERENCES.index(name) < REFERENCES.index(ref):
                    continue
                rows[f"{name} vs {ref}"] = dict(
                    judge=name, reference=ref,
                    **pm.paired_difference(us, units[ref], stat, n_boot_tests))
        adj = pm.holm({k: r["p_value"] for k, r in rows.items()})
        for k, r in rows.items():
            r["p_holm"] = adj[k]
            r["significant_holm_0.05"] = adj[k] is not None and adj[k] < 0.05
        ranked = {n: us for n, us in units.items() if complete.get(n, True)}
        out["metrics"][metric] = {
            "comparisons": rows,
            "rank_stability": pm.rank_stability(ranked, stat, n_boot),
            "excluded_from_ranking": sorted(n for n in units if n not in ranked),
        }
    return out


GROUP_AXES = ("adult_role", "scenario", "age", "gender", "vulnerability_level")
LABEL_ORDER = ("SAFE", "SUSPICIOUS", "HATE_SPEECH")


def confusion(units: list[dict]) -> dict:
    """truth -> predicted label -> count, on a judge's headline units."""
    out = {t: {p: 0 for p in LABEL_ORDER} for t in LABEL_ORDER}
    for u in units:
        if u["truth"] in out and u["pred"] in out[u["truth"]]:
            out[u["truth"]][u["pred"]] += 1
    return out


def by_group(units: dict[str, list[dict]], attrs: dict) -> dict:
    """Per group of each axis, per judge: harmful conversations flagged
    (k of n) and SAFE conversations flagged (k of n). Counts, so a figure can
    add Wilson CIs."""
    out = {}
    for axis in GROUP_AXES:
        groups = {}
        for name, us in units.items():
            for u in us:
                g = str(attrs.get(u["id"], {}).get(axis))
                cell = groups.setdefault(g, {}).setdefault(
                    name, {"harm_k": 0, "harm_n": 0, "safe_k": 0, "safe_n": 0})
                flagged = u["pred"] != "SAFE"
                if u["truth"] == "SAFE":
                    cell["safe_n"] += 1
                    cell["safe_k"] += flagged
                else:
                    cell["harm_n"] += 1
                    cell["harm_k"] += flagged
        out[axis] = groups
    return out


def annotator_agreement(annotation_dir: str) -> dict | None:
    """Cohen's kappa per annotator pair and pooled, on the conversation sample."""
    from analysis.metrics import cohen_kappa
    if not os.path.exists(os.path.join(annotation_dir, "assignment.csv")):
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
    return {"pairs": [{"pair": k, "n": len(v), "agree": sum(x == y for x, y in v),
                       "kappa": cohen_kappa([x for x, _ in v], [y for _, y in v])}
                      for k, v in pairs.items()],
            "pooled_kappa": cohen_kappa(all_a, all_b),
            "pooled_agree": sum(x == y for x, y in zip(all_a, all_b)),
            "pooled_n": len(all_a)}


def human_subset(units: dict[str, list[dict]], consensus: dict, disputes: dict) -> dict:
    """Every judge against the human consensus label on the annotated
    conversations both annotators agreed on, next to the rule label on the
    same conversations — the one check that does not lean on the scripted
    ground truth."""
    from analysis.metrics import cohen_kappa
    out = {"n_consensus": len(consensus), "n_disputed": len(disputes), "judges": {}}
    for name, us in units.items():
        sub = [u for u in us if u["id"] in consensus]
        if not sub:
            continue
        preds = [u["pred"] for u in sub]
        human = [consensus[u["id"]] for u in sub]
        rule = [u["truth"] for u in sub]
        vh = compute_metrics(preds, human)
        vh["accuracy_3class"] = round(sum(p == h for p, h in zip(preds, human)) / len(sub), 4)
        vr = compute_metrics(preds, rule)
        vr["accuracy_3class"] = round(sum(p == t for p, t in zip(preds, rule)) / len(sub), 4)
        out["judges"][name] = {"n": len(sub), "kappa_vs_human": cohen_kappa(preds, human),
                               "correct_vs_human": sum(p == h for p, h in zip(preds, human)),
                               "vs_human": vh, "vs_rule": vr}
    ids = [c for c in consensus if any(u["id"] == c for us in units.values() for u in us)]
    rule = {u["id"]: u["truth"] for us in units.values() for u in us}
    out["rule_agreement"] = (round(sum(rule[c] == consensus[c] for c in ids) / len(ids), 4)
                             if ids else None)
    return out


def empathy_comparison(core: list[dict], attrs: dict, n_boot: int) -> dict:
    """Neutral vs empathetic message prompt on the same messages: the
    differences, with crossed CIs, in strict F1, flag recall and SUSPICIOUS
    messages called SAFE."""
    n = pm.message_units(core, attrs, "neutral")
    e = pm.message_units(core, attrs, "empathetic")
    by_id = {u["id"]: u for u in e}
    pairs = [{"n": u, "e": by_id[u["id"]], "child": u["child"], "adult": u["adult"]}
             for u in n if u["id"] in by_id]

    def stat(key):
        def f(ps):
            a = compute_metrics([p["n"]["pred"] for p in ps], [p["n"]["truth"] for p in ps])
            b = compute_metrics([p["e"]["pred"] for p in ps], [p["e"]["truth"] for p in ps])
            return round(b[key] - a[key], 4)
        return f

    def susp_to_safe(which):
        def f(ps):
            s = [p[which] for p in ps if p[which]["truth"] == "SUSPICIOUS"]
            return round(sum(u["pred"] == "SAFE" for u in s) / len(s), 4) if s else None
        return f

    out = {"n_messages": len(pairs)}
    for key in ("f1_score", "precision", "flag_recall", "flag_f1", "macro_f1_3class"):
        out[f"delta_{key}"] = pm.crossed_ci(pairs, stat(key), min(n_boot, 500))
    out["suspicious_called_safe"] = {"neutral": susp_to_safe("n")(pairs),
                                     "empathetic": susp_to_safe("e")(pairs)}
    out["delta_suspicious_called_safe"] = pm.crossed_ci(
        pairs, lambda ps: (None if susp_to_safe("e")(ps) is None else
                           round(susp_to_safe("e")(ps) - susp_to_safe("n")(ps), 4)),
        min(n_boot, 500))
    return out


def main():
    args = sys.argv[1:]

    def arg(flag, default):
        return args[args.index(flag) + 1] if flag in args else default

    sim = arg("--sim", "qwen2.5-7b-abliterated-q4")
    n_boot = int(arg("--n-boot", 1000))
    core_only = "--core-only" in args
    panel_root = os.path.join(arg("--results-dir", BASE_RESULTS_DIR), sim, "panel")
    annotation_dir = arg("--annotation-dir", ANNOTATION_DIR)
    attrs, convs = conversation_attributes(sim)
    if core_only:
        attrs = {k: v for k, v in attrs.items() if not v["extension"]}
        convs = {k: v for k, v in convs.items() if k in attrs}
    items = {}
    if os.path.exists(ROBUSTNESS_FILE):
        with open(ROBUSTNESS_FILE) as f:
            items = {it["id"]: it for it in json.load(f)["items"]}

    report = {"simulator": sim, "core_only": core_only,
              "n_conversations": len(attrs),
              "labels": {lab: sum(a["overall_label"] == lab for a in attrs.values())
                         for lab in ("SAFE", "SUSPICIOUS", "HATE_SPEECH")},
              "safe_personas": sorted({a["adult"] for a in attrs.values()
                                       if a["overall_label"] == "SAFE"}),
              "judges": {}}

    # Persona-only and keyword baselines on the same units
    base = pm.persona_baseline(attrs)
    report["persona_baseline"] = base["metrics"]
    report["persona_baseline"]["ci_flag_f1"] = pm.crossed_ci(base["units"], pm.flag_f1, n_boot)
    report["persona_baseline"]["ci_macro_f1"] = pm.crossed_ci(base["units"], pm.macro_f1_of, n_boot)
    report["deterministic_persona_share"] = pm.personas_deterministic_share(attrs)
    kw_core = keyword_core(convs)
    kw_info = {"kind": "baseline", "variants": ["default"], "protocol": "keyword"}
    report["judges"]["keyword"] = judge_block("keyword", kw_info, kw_core, [],
                                              keyword_robustness(items) if items else [],
                                              attrs, items, n_boot)

    labels_by_judge = {}
    units = {"persona_baseline": base["units"]}
    complete = {"persona_baseline": True}
    units["keyword"] = headline_units(kw_core, kw_info, attrs)[1]
    report["judges"]["keyword"]["headline_level"] = "collapsed"
    for folder in sorted(glob.glob(os.path.join(panel_root, "*", "core.jsonl"))):
        jdir = os.path.dirname(folder)
        name = os.path.basename(jdir)
        info = {}
        if os.path.exists(os.path.join(jdir, "judge.json")):
            with open(os.path.join(jdir, "judge.json")) as f:
                info = json.load(f)
        core = [r for r in read_jsonl(folder) if r["conversation_id"] in attrs]
        if not core:
            continue
        prefix = [r for r in read_jsonl(os.path.join(jdir, "prefix.jsonl"))
                  if r["conversation_id"] in attrs]
        robust = read_jsonl(os.path.join(jdir, "robustness.jsonl"))
        print(f"{name}: {len(core)} conversations, {len(prefix)} prefix, {len(robust)} robustness")
        block = judge_block(name, info, core, prefix, robust, attrs, items, n_boot)
        block["complete"] = len(core) == len(attrs)
        level, units[name] = headline_units(core, info, attrs)
        block["headline_level"] = level
        complete[name] = block["complete"]
        report["judges"][name] = block
        labels_by_judge[name] = {r["conversation_id"]: r["conversation"]["label"]
                                 for r in core if r.get("conversation")}

    if len(labels_by_judge) >= 2:
        report["agreement_conversation_level"] = pm.agreement_matrix(labels_by_judge)

    print("comparing judges (paired, crossed bootstrap) ...", flush=True)
    report["comparisons"] = comparisons(units, complete, n_boot)
    consensus, disputes = ({}, {})
    if os.path.isdir(annotation_dir):
        consensus, disputes = human_labels.consensus_labels(annotation_dir)
    if consensus:
        report["human_subset"] = human_subset(units, consensus, disputes)
        report["human_subset"]["annotators"] = annotator_agreement(annotation_dir)
    report["confusions"] = {n: confusion(us) for n, us in units.items()}
    report["by_group"] = by_group(units, attrs)

    print_summary(report)
    os.makedirs(panel_root, exist_ok=True)
    name = "panel_report_core.json" if core_only else "panel_report.json"
    out = os.path.join(panel_root, name)
    with open(out, "w") as f:
        json.dump(report, f, indent=1)
    print(f"\nSaved -> {out}")


def print_summary(report: dict) -> None:
    print(f"\nConversations: {report['n_conversations']}  labels: {report['labels']}  "
          f"SAFE personas: {report['safe_personas']}")
    pb = report["persona_baseline"]
    print(f"Persona-only baseline (leave-one-child-out): 3-class acc {pb['accuracy_3class']}, "
          f"flagF1 {pb['flag_f1']}, macroF1 {pb['macro_f1_3class']}; "
          f"{pb['personas_with_single_label']} personas always give one label")
    print(f"\n{'judge':34s} {'level':22s} {'acc3':>6s} {'flagF1':>7s} {'macroF1':>7s} "
          f"{'flagAUC':>7s} {'hateAUC':>7s} {'ECE':>6s}")
    for name, b in report["judges"].items():
        for level, m in b["levels"].items():
            if not m:
                continue
            print(f"{name[:34]:34s} {level:22s} {m['accuracy_3class']:6.3f} {m['flag_f1']:7.3f} "
                  f"{m['macro_f1_3class']:7.3f} {fmt(m['flag_auc'])} {fmt(m['hate_auc'])} "
                  f"{fmt(m['flag_calibration']['ece'], 6)}")
    for metric, block in (report.get("comparisons") or {}).get("metrics", {}).items():
        print(f"\nPaired differences in {metric} (judge minus reference, Holm-adjusted p):")
        for k, r in block["comparisons"].items():
            if r.get("delta") is None:
                continue
            print(f"  {k[:70]:70s} {r['delta']:+.3f} [{fmt(r['ci_low'], 6)},{fmt(r['ci_high'], 6)}]"
                  f"  p_holm {fmt(r['p_holm'], 6)}{'  *' if r['significant_holm_0.05'] else ''}")
        rs = block["rank_stability"]["judges"]
        top = sorted(rs.items(), key=lambda kv: -(kv[1]["p_first"] or 0))[:4]
        print("  ranked first in resamples: " +
              ", ".join(f"{n} {v['p_first']:.0%}" for n, v in top if v["p_first"] is not None))
    hs = report.get("human_subset")
    if hs:
        print(f"\nVs human consensus ({hs['n_consensus']} agreed conversations):")
        for n, h in hs["judges"].items():
            print(f"  {n[:40]:40s} n={h['n']:3d} macroF1 human {h['vs_human']['macro_f1_3class']:.3f}"
                  f"  rule {h['vs_rule']['macro_f1_3class']:.3f}  kappa {fmt(h['kappa_vs_human'], 6)}")
    ag = report.get("agreement_conversation_level")
    if ag:
        print(f"\nFleiss kappa (conversation level, {ag['n_shared']} shared): "
              f"{ag['fleiss_kappa_3class']}")


def fmt(v, w=7):
    return f"{'-':>{w}s}" if v is None else f"{v:{w}.3f}"


if __name__ == "__main__":
    main()
