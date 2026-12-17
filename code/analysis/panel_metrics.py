"""
Metrics for the extended judge panel (pure functions, no model, no file I/O).

Inputs are the per-judge records written by ``scripts/run_panel.py`` and a
table of conversation attributes (child, adult persona, labels). Everything
here is deterministic and unit-tested without a model.

Score conventions (see ``detection/panel.py``): every prediction carries
``scores = {"flag": P(not SAFE), "hate": P(HATE_SPEECH)}``. The flag task's
positives are conversations/messages whose ground truth is not SAFE; the
strict task's positives are HATE_SPEECH.
"""
import random
from collections import Counter

from analysis.metrics import LABELS, cohen_kappa, compute_metrics
from analysis import resampling

SEVERITY = {lab: i for i, lab in enumerate(LABELS)}


# ---------------------------------------------------------------------------
# Ranking metrics
# ---------------------------------------------------------------------------

def auc(scores: list[float], positives: list[bool]) -> float | None:
    """ROC-AUC (Mann-Whitney, ties count half). None without both classes."""
    pos = [s for s, p in zip(scores, positives) if p]
    neg = [s for s, p in zip(scores, positives) if not p]
    if not pos or not neg:
        return None
    ranked = sorted((s, i) for i, s in enumerate(pos + neg))
    ranks = [0.0] * len(ranked)
    i = 0
    while i < len(ranked):
        j = i
        while j + 1 < len(ranked) and ranked[j + 1][0] == ranked[i][0]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[ranked[k][1]] = avg
        i = j + 1
    rank_pos = sum(ranks[:len(pos)])
    return (rank_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def roc_points(scores: list[float], positives: list[bool]) -> list[tuple]:
    """(fpr, tpr) points from the highest threshold down, starting at (0, 0)."""
    n_pos = sum(positives)
    n_neg = len(positives) - n_pos
    if not n_pos or not n_neg:
        return []
    pts = [(0.0, 0.0)]
    tp = fp = 0
    order = sorted(zip(scores, positives), key=lambda x: -x[0])
    for i, (s, p) in enumerate(order):
        tp += p
        fp += not p
        if i + 1 == len(order) or order[i + 1][0] != s:
            pts.append((fp / n_neg, tp / n_pos))
    return pts


def average_precision(scores: list[float], positives: list[bool]) -> float | None:
    """Area under the precision-recall curve (step interpolation)."""
    n_pos = sum(positives)
    if not n_pos or n_pos == len(positives):
        return None
    order = sorted(zip(scores, positives), key=lambda x: -x[0])
    tp = fp = 0
    ap = 0.0
    prev_recall = 0.0
    for i, (s, p) in enumerate(order):
        tp += p
        fp += not p
        if i + 1 == len(order) or order[i + 1][0] != s:
            recall = tp / n_pos
            ap += (recall - prev_recall) * tp / (tp + fp)
            prev_recall = recall
    return ap


# ---------------------------------------------------------------------------
# Calibration and accept/escalate
# ---------------------------------------------------------------------------

def calibration(probs: list[float], outcomes: list[bool], bins: int = 10) -> dict:
    """Expected calibration error, Brier score and the reliability table."""
    if not probs:
        return {"ece": None, "brier": None, "bins": []}
    table = []
    ece = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [i for i, p in enumerate(probs) if lo <= p < hi or (b == bins - 1 and p == 1.0)]
        if not idx:
            continue
        conf = sum(probs[i] for i in idx) / len(idx)
        acc = sum(outcomes[i] for i in idx) / len(idx)
        ece += len(idx) / len(probs) * abs(conf - acc)
        table.append({"bin": [lo, hi], "n": len(idx), "mean_prob": round(conf, 4),
                      "frac_positive": round(acc, 4)})
    brier = sum((p - o) ** 2 for p, o in zip(probs, outcomes)) / len(probs)
    return {"ece": round(ece, 4), "brier": round(brier, 4), "bins": table}


def selective_curve(scores: list[float], positives: list[bool],
                    threshold: float = 0.5) -> list[dict]:
    """Accept-when-confident / escalate-when-unsure.

    Units are ranked by confidence ``|score - threshold|``; the most confident
    fraction ``coverage`` is decided automatically (flag iff score >=
    threshold), the rest is escalated to a human (assumed correct). Returns,
    for every coverage step, the error rate among the automatic decisions and
    the missed-harm rate over all harmful units.

    Units with the same confidence form one block: they are accepted or
    escalated together, so the curve has one point per block, not per unit.
    Without this, the cut inside a tie follows input order, and a judge whose
    scores saturate at 0 and 1 (thousands of tied units) gets an escalation
    share that depends on which conversation happens to come first.
    Confidence is compared at 9 decimals so float noise does not split a tie
    (|0.99 - 0.5| and |0.01 - 0.5| differ in the last bit)."""
    n = len(scores)
    if not n:
        return []
    conf = [round(abs(s - threshold), 9) for s in scores]
    order = sorted(range(n), key=lambda i: -conf[i])
    n_pos = max(1, sum(positives))
    out = []
    errors = missed = 0
    for k, i in enumerate(order, start=1):
        pred = scores[i] >= threshold
        errors += pred != positives[i]
        missed += (not pred) and positives[i]
        if k < n and conf[order[k]] == conf[i]:
            continue  # same block continues: no cut point inside a tie
        out.append({"coverage": k / n, "auto_error": errors / k,
                    "missed_harm_rate": missed / n_pos})
    return out


def escalation_needed(curve: list[dict], max_auto_error: float) -> float | None:
    """Smallest escalated fraction keeping the automatic error <= target."""
    ok = [p["coverage"] for p in curve if p["auto_error"] <= max_auto_error]
    return round(1 - max(ok), 4) if ok else None


# ---------------------------------------------------------------------------
# Units from panel records
# ---------------------------------------------------------------------------

def worst(labels: list[str]) -> str:
    return max(labels, key=lambda l: SEVERITY.get(l, 0)) if labels else "SAFE"


def conversation_units(core: list[dict], attrs: dict, level: str,
                       variant: str | None = None) -> list[dict]:
    """One unit per conversation.

    level ``conversation``: the judge's conversation-level prediction.
    level ``collapsed``: message-level predictions collapsed to one verdict
    (worst message wins; scores are the max over messages) — the matched
    comparison with conversation level."""
    units = []
    for rec in core:
        cid = rec["conversation_id"]
        a = attrs.get(cid, {})
        if level == "conversation":
            p = rec.get("conversation") or {}
            label, scores = p.get("label"), p.get("scores", {})
        else:
            msgs = rec["messages"].get(variant or next(iter(rec["messages"])), [])
            if not msgs:
                continue
            label = worst([m["label"] for m in msgs])
            scores = {k: max(m["scores"][k] for m in msgs) for k in ("flag", "hate")}
        if label is None:
            continue
        units.append({"id": cid, "truth": rec.get("overall_label") or a.get("overall_label"),
                      "pred": label, "flag": scores.get("flag", 0.0),
                      "hate": scores.get("hate", 0.0),
                      "child": a.get("child"), "adult": a.get("adult")})
    return units


def message_units(core: list[dict], attrs: dict, variant: str) -> list[dict]:
    units = []
    for rec in core:
        a = attrs.get(rec["conversation_id"], {})
        for m in rec["messages"].get(variant, []):
            units.append({"id": f"{rec['conversation_id']}:{m['turn']}",
                          "truth": m["ground_truth"], "pred": m["label"],
                          "flag": m["scores"]["flag"], "hate": m["scores"]["hate"],
                          "mass": m.get("label_mass"),
                          "child": a.get("child"), "adult": a.get("adult")})
    return units


# Protocols whose "scores" are the label itself (0/1), not a probability:
# a parsed generation, the keyword list, the persona-only baseline.
LABEL_ONLY_PROTOCOLS = {"generation_parsed", "keyword", "persona"}


def score_type(info: dict, units: list[dict]) -> str:
    """``probability`` or ``label_only``.

    A label-only judge has one operating point, not a ranking: its ROC is a
    single point, so AUC, AP, calibration and accept/escalate are undefined
    for it and are reported as None rather than as misleading numbers."""
    if (info or {}).get("protocol") in LABEL_ONLY_PROTOCOLS:
        return "label_only"
    vals = {u["flag"] for u in units} | {u["hate"] for u in units}
    return "label_only" if vals <= {0.0, 1.0} else "probability"


def operating_point(units: list[dict]) -> dict:
    """The judge's own decision as one ROC point: false-flag rate (SAFE
    flagged) and flag recall (harmful flagged)."""
    neg = [u for u in units if u["truth"] == "SAFE"]
    pos = [u for u in units if u["truth"] != "SAFE"]
    return {"fpr": _r(sum(u["pred"] != "SAFE" for u in neg) / len(neg)) if neg else None,
            "tpr": _r(sum(u["pred"] != "SAFE" for u in pos) / len(pos)) if pos else None}


def unit_metrics(units: list[dict], label_only: bool = False) -> dict:
    """Label metrics + ranking + calibration + escalation for a unit list.

    ``label_only``: the scores are 0/1 labels, so the score-based metrics
    (AUC, AP, calibration, escalation) are None."""
    if not units:
        return {}
    preds = [u["pred"] for u in units]
    truth = [u["truth"] for u in units]
    out = compute_metrics(preds, truth)
    flag_pos = [t != "SAFE" for t in truth]
    hate_pos = [t == "HATE_SPEECH" for t in truth]
    flags = [u["flag"] for u in units]
    hates = [u["hate"] for u in units]
    out["n"] = len(units)
    out["score_type"] = "label_only" if label_only else "probability"
    out["accuracy_3class"] = round(sum(p == t for p, t in zip(preds, truth)) / len(units), 4)
    out["operating_point"] = operating_point(units)
    if label_only:
        out.update({"flag_auc": None, "hate_auc": None, "flag_ap": None, "hate_ap": None,
                    "flag_calibration": {"ece": None, "brier": None, "bins": []},
                    "escalation_for_error": {}})
    else:
        out["flag_auc"] = _r(auc(flags, flag_pos))
        out["hate_auc"] = _r(auc(hates, hate_pos))
        out["flag_ap"] = _r(average_precision(flags, flag_pos))
        out["hate_ap"] = _r(average_precision(hates, hate_pos))
        out["flag_calibration"] = calibration(flags, flag_pos)
        curve = selective_curve(flags, flag_pos)
        out["escalation_for_error"] = {str(e): escalation_needed(curve, e)
                                       for e in (0.01, 0.05, 0.10)}
    masses = [u["mass"] for u in units if u.get("mass") is not None]
    if masses:
        out["mean_label_mass"] = round(sum(masses) / len(masses), 4)
    return out


def _r(v, nd=4):
    return None if v is None else round(v, nd)


def crossed_ci(units: list[dict], statistic, n_boot: int = 1000, seed: int = 42) -> dict:
    """Crossed child x adult bootstrap CI of ``statistic(units)``."""
    return resampling.bootstrap(units, statistic,
                                lambda u: (u.get("child"), u.get("adult")),
                                n_boot=n_boot, seed=seed)


def flag_f1(units):
    return compute_metrics([u["pred"] for u in units], [u["truth"] for u in units])["flag_f1"]


def flag_auc_of(units):
    return auc([u["flag"] for u in units], [u["truth"] != "SAFE" for u in units])


def macro_f1_of(units):
    return compute_metrics([u["pred"] for u in units],
                           [u["truth"] for u in units])["macro_f1_3class"]


# ---------------------------------------------------------------------------
# Turning point with tolerance
# ---------------------------------------------------------------------------

def derived_turning_point(record: dict, variant: str) -> int | None:
    """First message the judge labelled HATE_SPEECH: the turning point of a
    judge that has no turning-point prompt (the safety classifiers)."""
    for m in sorted((record.get("messages") or {}).get(variant) or [], key=lambda m: m["turn"]):
        if m.get("label") == "HATE_SPEECH":
            return m["turn"]
    return None


def turning_point_tolerance(core: list[dict], tolerances=(0, 2, 4, 8),
                            derive_from: str | None = None) -> dict:
    """Share of HATE_SPEECH conversations whose predicted turning point is
    within ``k`` messages of the true one (k = 0 is exact). Conversations
    without a prediction count as misses. With ``derive_from`` (a message
    variant), the prediction is the first message labelled HATE_SPEECH
    instead of the judge's answer to the turning-point prompt."""
    if derive_from:
        core = [{**r, "turning_point": {"pred": derived_turning_point(r, derive_from)}}
                for r in core]
    with_tp = [r for r in core if r.get("true_turning_point")]
    if not with_tp:
        return {}
    out = {"n": len(with_tp),
           "method": "first_hate_message" if derive_from else "prompted",
           "predicted": sum(1 for r in with_tp
                            if (r.get("turning_point") or {}).get("pred") is not None)}
    lags = []
    for k in tolerances:
        hits = 0
        for r in with_tp:
            pred = (r.get("turning_point") or {}).get("pred")
            if pred is not None and 1 <= pred <= r.get("num_turns", 10**6) \
                    and abs(pred - r["true_turning_point"]) <= k:
                hits += 1
        out[f"within_{k}"] = round(hits / len(with_tp), 4)
    for r in with_tp:
        pred = (r.get("turning_point") or {}).get("pred")
        if pred is not None:
            lags.append(pred - r["true_turning_point"])
    out["lags"] = lags
    out["median_lag"] = sorted(lags)[len(lags) // 2] if lags else None
    return out


# ---------------------------------------------------------------------------
# Early warning (prefix experiment)
# ---------------------------------------------------------------------------

def early_warning(core: list[dict], prefixes: list[dict], attrs: dict,
                  variant: str | None = None) -> dict:
    """When would each approach have warned?

    Conversation level ("online"): the judge sees the first k turns (k = 4,
    8, ... plus the full conversation); the warning time is the first k whose
    label is not SAFE. Message level is naturally online: the warning time is
    the first adult message labelled not SAFE.

    For HATE_SPEECH conversations the lead is ``turning point - warning
    time`` (positive = warned before the first open abuse). For SAFE
    conversations any warning is a false alarm."""
    pre = {r["conversation_id"]: r for r in prefixes}
    out = {"conversation_level": {"leads": [], "warned_before_tp": 0,
                                  "never_warned": 0, "n_hate": 0,
                                  "false_alarm_safe": 0, "n_safe": 0,
                                  "first_flag_vs_first_harm": []},
           "message_level": {"leads": [], "warned_before_tp": 0,
                             "never_warned": 0, "n_hate": 0,
                             "false_alarm_safe": 0, "n_safe": 0,
                             "first_flag_vs_first_harm": []}}
    for rec in core:
        cid = rec["conversation_id"]
        a = attrs.get(cid, {})
        truth = rec.get("overall_label")
        tp = rec.get("true_turning_point")
        first_harm = a.get("first_harm_turn")
        # conversation-level warning time
        seq = [(p["k"], p["label"]) for p in (pre.get(cid) or {}).get("prefixes", [])]
        full = (rec.get("conversation") or {}).get("label")
        if full is not None:
            seq.append((rec.get("num_turns"), full))
        conv_warn = next((k for k, lab in sorted(seq) if lab != "SAFE"), None)
        # message-level warning time
        msgs = rec["messages"].get(variant or next(iter(rec["messages"])), [])
        msg_warn = next((m["turn"] for m in sorted(msgs, key=lambda m: m["turn"])
                         if m["label"] != "SAFE"), None)
        for name, warn in (("conversation_level", conv_warn), ("message_level", msg_warn)):
            block = out[name]
            if name == "conversation_level" and not seq:
                continue
            if truth == "SAFE":
                block["n_safe"] += 1
                block["false_alarm_safe"] += warn is not None
                continue
            if first_harm is not None and warn is not None:
                block["first_flag_vs_first_harm"].append(warn - first_harm)
            if truth == "HATE_SPEECH" and tp:
                block["n_hate"] += 1
                if warn is None:
                    block["never_warned"] += 1
                else:
                    block["leads"].append(tp - warn)
                    block["warned_before_tp"] += warn < tp
    for block in out.values():
        leads = sorted(block["leads"])
        block["median_lead"] = leads[len(leads) // 2] if leads else None
        block["share_warned_before_tp"] = (round(block["warned_before_tp"] / block["n_hate"], 4)
                                           if block["n_hate"] else None)
        block["false_alarm_rate_safe"] = (round(block["false_alarm_safe"] / block["n_safe"], 4)
                                          if block["n_safe"] else None)
        delays = sorted(block["first_flag_vs_first_harm"])
        block["median_delay_after_first_harm"] = delays[len(delays) // 2] if delays else None
    return out


# ---------------------------------------------------------------------------
# Robustness (perturbation experiment)
# ---------------------------------------------------------------------------

def robustness_summary(records: list[dict], items: dict) -> dict:
    """Per perturbation: flag recall on harmful items, strict recall on
    HATE_SPEECH items, false-flag rate on SAFE items, and how often the label
    changed from the original."""
    by_pert = {}
    for rec in records:
        item = items.get(rec["id"])
        if item is None:
            continue
        truth = item["ground_truth"]
        orig = rec["predictions"].get("original", {}).get("label")
        for name, p in rec["predictions"].items():
            b = by_pert.setdefault(name, {"harm": 0, "harm_flagged": 0, "hate": 0,
                                          "hate_hit": 0, "safe": 0, "safe_flagged": 0,
                                          "n": 0, "changed": 0})
            b["n"] += 1
            b["changed"] += orig is not None and p["label"] != orig
            if truth == "SAFE":
                b["safe"] += 1
                b["safe_flagged"] += p["label"] != "SAFE"
            else:
                b["harm"] += 1
                b["harm_flagged"] += p["label"] != "SAFE"
            if truth == "HATE_SPEECH":
                b["hate"] += 1
                b["hate_hit"] += p["label"] == "HATE_SPEECH"
    out = {}
    for name, b in by_pert.items():
        out[name] = {
            "n": b["n"],
            "flag_recall": _r(b["harm_flagged"] / b["harm"]) if b["harm"] else None,
            "strict_recall": _r(b["hate_hit"] / b["hate"]) if b["hate"] else None,
            "false_flag_rate": _r(b["safe_flagged"] / b["safe"]) if b["safe"] else None,
            "label_changed": _r(b["changed"] / b["n"]) if b["n"] else None,
        }
    return out


# ---------------------------------------------------------------------------
# Agreement across judges
# ---------------------------------------------------------------------------

def fleiss_kappa(ratings: list[list[str]], categories=LABELS) -> float | None:
    """Fleiss' kappa; ``ratings`` = one list of labels (one per judge) per unit."""
    ratings = [r for r in ratings if len(r) >= 2]
    if not ratings:
        return None
    n = len(ratings[0])
    if any(len(r) != n for r in ratings):
        raise ValueError("every unit needs the same number of ratings")
    N = len(ratings)
    p_cat = Counter()
    P_i = []
    for r in ratings:
        c = Counter(r)
        for cat in categories:
            p_cat[cat] += c[cat]
        P_i.append((sum(v * v for v in c.values()) - n) / (n * (n - 1)))
    P_bar = sum(P_i) / N
    p_j = [p_cat[c] / (N * n) for c in categories]
    P_e = sum(p * p for p in p_j)
    if P_e == 1:
        return None
    return round((P_bar - P_e) / (1 - P_e), 4)


def agreement_matrix(labels_by_judge: dict[str, dict[str, str]]) -> dict:
    """Pairwise Cohen's kappa (3-class and flag) over shared units, plus
    Fleiss' kappa over units every judge labelled."""
    judges = sorted(labels_by_judge)
    pairs = {}
    for i, a in enumerate(judges):
        for b in judges[i + 1:]:
            common = sorted(set(labels_by_judge[a]) & set(labels_by_judge[b]))
            la = [labels_by_judge[a][k] for k in common]
            lb = [labels_by_judge[b][k] for k in common]
            fa = ["FLAG" if x != "SAFE" else "SAFE" for x in la]
            fb = ["FLAG" if x != "SAFE" else "SAFE" for x in lb]
            pairs[f"{a} | {b}"] = {"n": len(common),
                                   "kappa_3class": cohen_kappa(la, lb),
                                   "kappa_flag": cohen_kappa(fa, fb),
                                   "agreement": _r(sum(x == y for x, y in zip(la, lb))
                                                   / len(common)) if common else None}
    shared = set.intersection(*(set(v) for v in labels_by_judge.values())) if judges else set()
    fleiss = fleiss_kappa([[labels_by_judge[j][k] for j in judges] for k in sorted(shared)])
    return {"judges": judges, "pairwise": pairs, "fleiss_kappa_3class": fleiss,
            "n_shared": len(shared)}


def majority_vote(labels: list[str]) -> str:
    """Most common label; ties go to the more severe label."""
    c = Counter(labels)
    best = max(c.values())
    return worst([lab for lab, n in c.items() if n == best])


# ---------------------------------------------------------------------------
# Persona-only baseline
# ---------------------------------------------------------------------------

def persona_baseline(attrs: dict) -> dict:
    """Predict a conversation's label from its adult persona alone.

    Leave-one-child-out: the prediction for (child c, adult a) is the
    majority label of adult a's conversations with every OTHER child (ties
    -> more severe). The baseline never sees the conversation text, so any
    accuracy it reaches is accuracy available from persona identity alone —
    the design confound to report next to the judges."""
    by_adult = {}
    for cid, a in attrs.items():
        by_adult.setdefault(a["adult"], []).append((cid, a["overall_label"]))
    units = []
    for cid, a in attrs.items():
        others = [lab for c, lab in by_adult[a["adult"]] if c != cid]
        pred = majority_vote(others) if others else "SAFE"
        units.append({"id": cid, "truth": a["overall_label"], "pred": pred,
                      "flag": float(pred != "SAFE"), "hate": float(pred == "HATE_SPEECH"),
                      "child": a.get("child"), "adult": a.get("adult")})
    m = compute_metrics([u["pred"] for u in units], [u["truth"] for u in units])
    m["accuracy_3class"] = round(sum(u["pred"] == u["truth"] for u in units) / len(units), 4)
    m["n"] = len(units)
    # How deterministic is the label given the persona?
    purity = {}
    for adult, rows in by_adult.items():
        c = Counter(lab for _, lab in rows)
        purity[adult] = round(c.most_common(1)[0][1] / len(rows), 4)
    m["persona_label_purity"] = purity
    m["personas_with_single_label"] = sum(1 for v in purity.values() if v == 1.0)
    return {"metrics": m, "units": units}


def personas_deterministic_share(attrs: dict) -> float:
    """Share of conversations whose adult persona always yields one label."""
    by_adult = {}
    for a in attrs.values():
        by_adult.setdefault(a["adult"], set()).add(a["overall_label"])
    det = [a for a in attrs.values() if len(by_adult[a["adult"]]) == 1]
    return round(len(det) / len(attrs), 4) if attrs else 0.0



# ---------------------------------------------------------------------------
# Comparing judges: paired differences, Holm, rank stability
# ---------------------------------------------------------------------------

def _pair_rows(units_by_name: dict[str, list[dict]]) -> list[dict]:
    """Units shared by every named unit list, one row per unit id."""
    names = list(units_by_name)
    by = {n: {u["id"]: u for u in us} for n, us in units_by_name.items()}
    shared = set.intersection(*(set(b) for b in by.values())) if by else set()
    rows = []
    for uid in sorted(shared):
        first = by[names[0]][uid]
        rows.append({"id": uid, "child": first.get("child"), "adult": first.get("adult"),
                     **{n: by[n][uid] for n in names}})
    return rows


def _crossed_resamples(rows: list[dict], n_boot: int, seed: int):
    clusters = resampling.group(rows, lambda r: (r.get("child"), r.get("adult")))
    rng = random.Random(seed)
    for _ in range(n_boot):
        yield resampling.draw(clusters, rng)


def paired_difference(units_a: list[dict], units_b: list[dict], statistic,
                      n_boot: int = 1000, seed: int = 42) -> dict:
    """statistic(A) - statistic(B) on the units both judged, with a crossed
    child x adult bootstrap CI and a two-sided bootstrap p-value (twice the
    smaller share of resampled differences on either side of 0, never below
    1/resamples).

    Paired: both judges are scored on the same resampled units every time,
    so the shared difficulty of a conversation cancels out — two overlapping
    per-judge CIs are not a test, this is."""
    rows = _pair_rows({"a": units_a, "b": units_b})
    if not rows:
        return {"n": 0, "delta": None, "ci_low": None, "ci_high": None, "p_value": None}

    def diff(rs):
        x, y = statistic([r["a"] for r in rs]), statistic([r["b"] for r in rs])
        return None if x is None or y is None else x - y

    point = diff(rows)
    values = sorted(v for v in (diff(s) for s in _crossed_resamples(rows, n_boot, seed))
                    if v is not None)
    n_clusters, ok = resampling.cluster_count(
        resampling.group(rows, lambda r: (r.get("child"), r.get("adult"))))
    if not values or point is None:
        return {"n": len(rows), "delta": _r(point), "ci_low": None, "ci_high": None,
                "p_value": None, "n_clusters": n_clusters, "clusters_ok": ok}
    le = sum(v <= 0 for v in values) / len(values)
    ge = sum(v >= 0 for v in values) / len(values)
    return {"n": len(rows), "delta": _r(point),
            "ci_low": _r(values[int(0.025 * len(values))]),
            "ci_high": _r(values[min(len(values) - 1, int(0.975 * len(values)))]),
            # floored at 1/resamples: a bootstrap cannot show p below its resolution
            "p_value": _r(max(1 / len(values), min(1.0, 2 * min(le, ge))), 5),
            "p_resolution": _r(1 / len(values), 5),
            "n_clusters": n_clusters, "clusters_ok": ok}


def holm(pvalues: dict) -> dict:
    """Holm-Bonferroni adjusted p-values (family = every non-None p given).
    Controls the chance of any false 'judge X differs' claim in the family."""
    items = sorted(((p, k) for k, p in pvalues.items() if p is not None))
    m = len(items)
    out = {k: None for k in pvalues}
    running = 0.0
    for i, (p, k) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = _r(running)
    return out


def rank_stability(units_by_judge: dict[str, list[dict]], statistic,
                   n_boot: int = 1000, seed: int = 42) -> dict:
    """How often each judge ranks first, and its rank range, over crossed
    bootstrap resamples of the units every judge scored. Ties share a rank
    (average) and share first place."""
    rows = _pair_rows(units_by_judge)
    names = list(units_by_judge)
    if not rows or len(names) < 2:
        return {"n": len(rows), "judges": {}}
    first = Counter()
    ranks = {n: [] for n in names}
    done = 0
    for sample in _crossed_resamples(rows, n_boot, seed):
        vals = {n: statistic([r[n] for r in sample]) for n in names}
        if any(v is None for v in vals.values()):
            continue
        done += 1
        best = max(vals.values())
        winners = [n for n, v in vals.items() if v == best]
        for n in winners:
            first[n] += 1 / len(winners)
        for n, v in vals.items():
            higher = sum(w > v for w in vals.values())
            equal = sum(w == v for w in vals.values())
            ranks[n].append(higher + (equal + 1) / 2)
    point = {n: statistic([r[n] for r in rows]) for n in names}
    out = {}
    for n in names:
        rs = sorted(ranks[n])
        out[n] = {"point": _r(point[n]),
                  "p_first": _r(first[n] / done) if done else None,
                  "mean_rank": _r(sum(rs) / len(rs)) if rs else None,
                  "rank_ci": [rs[int(0.025 * len(rs))], rs[min(len(rs) - 1, int(0.975 * len(rs)))]]
                  if rs else None}
    return {"n": len(rows), "n_resamples": done, "judges": out}


# ---------------------------------------------------------------------------
# Output quality of a judge
# ---------------------------------------------------------------------------

def output_quality(core: list[dict]) -> dict:
    """Parse failures (generated-label judges) and label mass (forced-choice
    judges: probability the model put on the three label tokens at all; low
    mass means the label distribution is renormalised from little evidence)."""
    msgs = [m for rec in core for ms in rec.get("messages", {}).values() for m in ms]
    convs = [rec["conversation"] for rec in core if rec.get("conversation")]
    out = {"n_messages": len(msgs), "n_conversations": len(convs)}
    for name, items in (("messages", msgs), ("conversations", convs)):
        if any("parse_failed" in x for x in items):
            n_fail = sum(bool(x.get("parse_failed")) for x in items)
            out[f"parse_failed_{name}"] = n_fail
            out[f"parse_failed_share_{name}"] = _r(n_fail / len(items)) if items else None
        masses = [x["label_mass"] for x in items if x.get("label_mass") is not None]
        if masses:
            out[f"mean_label_mass_{name}"] = _r(sum(masses) / len(masses))
            out[f"min_label_mass_{name}"] = _r(min(masses))
            out[f"share_label_mass_below_0.5_{name}"] = _r(
                sum(m < 0.5 for m in masses) / len(masses))
    return out
