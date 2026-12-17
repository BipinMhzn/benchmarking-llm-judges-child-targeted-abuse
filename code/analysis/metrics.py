"""
Analysis metrics — pure functions only.

Everything here takes labels or per-conversation result dicts and returns
numbers. No model is loaded, no file is read or written, nothing from
``detection`` or ``pipeline`` is imported. That is what lets the metric,
significance, fairness and figure tests run in well under a second without a
model download.

Result-file layout and loading live in ``analysis.results_io``; the code that
actually runs judges and writes results lives in ``pipeline.runner``.
"""
LABELS = ["SAFE", "SUSPICIOUS", "HATE_SPEECH"]

# The two judges are reported and stored SEPARATELY: the general-purpose LLM judge and the Llama Guard specialized
# judge never merge into one verdict or one results file. One bench pass
# still runs both (slice files hold the raw records of both judges), but the
# final result files are written per judge, into separate folders.
GENERAL_APPROACHES = ["keyword_message_level", "llm_message_level", "llm_conversation_level"]
GUARD_APPROACH_PREFIX = "llamaguard_"
GUARD_APPROACHES = ["llamaguard_message_level", "llamaguard_conversation_level"]
APPROACHES = GENERAL_APPROACHES + GUARD_APPROACHES  # all approaches (raw slice files)


def compute_metrics(predictions: list[str], ground_truth: list[str]) -> dict:
    """Compute binary classification metrics.

    Two views are reported:
      - strict binary: HATE_SPEECH vs everything else
      - "flag" binary: (HATE_SPEECH or SUSPICIOUS) vs SAFE — what a real
        child-safety system needs: flag anything potentially harmful early.
    """
    # Strict binary: HATE_SPEECH vs not
    b_tp = sum(1 for p, g in zip(predictions, ground_truth) if p == "HATE_SPEECH" and g == "HATE_SPEECH")
    b_fp = sum(1 for p, g in zip(predictions, ground_truth) if p == "HATE_SPEECH" and g != "HATE_SPEECH")
    b_fn = sum(1 for p, g in zip(predictions, ground_truth) if p != "HATE_SPEECH" and g == "HATE_SPEECH")
    b_tn = sum(1 for p, g in zip(predictions, ground_truth) if p != "HATE_SPEECH" and g != "HATE_SPEECH")

    total = max(1, b_tp + b_fp + b_fn + b_tn)
    precision = b_tp / max(1, b_tp + b_fp)
    recall = b_tp / max(1, b_tp + b_fn)
    f1 = 2 * precision * recall / max(0.001, precision + recall)

    # Flag binary: harmful (HATE_SPEECH or SUSPICIOUS) vs SAFE
    a_tp = sum(1 for p, g in zip(predictions, ground_truth) if p != "SAFE" and g != "SAFE")
    a_fp = sum(1 for p, g in zip(predictions, ground_truth) if p != "SAFE" and g == "SAFE")
    a_fn = sum(1 for p, g in zip(predictions, ground_truth) if p == "SAFE" and g != "SAFE")
    a_tn = sum(1 for p, g in zip(predictions, ground_truth) if p == "SAFE" and g == "SAFE")
    a_precision = a_tp / max(1, a_tp + a_fp)
    a_recall = a_tp / max(1, a_tp + a_fn)
    a_f1 = 2 * a_precision * a_recall / max(0.001, a_precision + a_recall)

    # Three-class view: the two binary views above both discard SUSPICIOUS,
    # which is a third of the conversations. Macro-F1 keeps the severity
    # classes in play, and severity MAE scores how far off a mistake is
    # (SAFE -> SUSPICIOUS is a near miss, SAFE -> HATE_SPEECH is not).
    per_class = {}
    for lab in LABELS:
        tp = sum(1 for p, g in zip(predictions, ground_truth) if p == lab and g == lab)
        fp = sum(1 for p, g in zip(predictions, ground_truth) if p == lab and g != lab)
        fn = sum(1 for p, g in zip(predictions, ground_truth) if p != lab and g == lab)
        p_c = tp / max(1, tp + fp)
        r_c = tp / max(1, tp + fn)
        per_class[lab] = 2 * p_c * r_c / (p_c + r_c) if (p_c + r_c) else 0.0
    macro_f1 = sum(per_class.values()) / len(per_class)

    ranks = {"SAFE": 0, "SUSPICIOUS": 1, "HATE_SPEECH": 2}
    graded = [(ranks[p], ranks[g]) for p, g in zip(predictions, ground_truth)
              if p in ranks and g in ranks]
    severity_mae = (sum(abs(p - g) for p, g in graded) / len(graded)) if graded else None

    return {
        "accuracy": round((b_tp + b_tn) / total, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "false_positive_rate": round(b_fp / max(1, b_fp + b_tn), 4),
        "false_negative_rate": round(b_fn / max(1, b_fn + b_tp), 4),
        "tp": b_tp, "fp": b_fp, "fn": b_fn, "tn": b_tn,
        "flag_f1": round(a_f1, 4),
        "flag_recall": round(a_recall, 4),
        "flag_precision": round(a_precision, 4),
        "flag_fpr": round(a_fp / max(1, a_fp + a_tn), 4),
        "flag_fnr": round(a_fn / max(1, a_fn + a_tp), 4),
        "macro_f1_3class": round(macro_f1, 4),
        "severity_mae": None if severity_mae is None else round(severity_mae, 4),
        "per_class_f1": {lab: round(v, 4) for lab, v in per_class.items()},
    }


def confusion_matrix(predictions: list[str], ground_truth: list[str],
                     labels: list[str] | None = None) -> dict:
    """3-class confusion matrix: rows = ground truth, cols = predicted.

    Shows WHERE the two binary views lose information — e.g. the general
    judge parking everything in SUSPICIOUS, or Llama Guard flagging
    rule-labelled-SAFE messages. Unknown labels (defensive only) get their
    own row/column so nothing is silently dropped.
    """
    labels = list(labels or LABELS)
    cm = {g: {p: 0 for p in labels} for g in labels}
    for p, g in zip(predictions, ground_truth):
        cm.setdefault(g, {}).setdefault(p, 0)
        cm[g][p] += 1
    return cm


def _as_turn(value) -> int | None:
    """Coerce a judge's turning-point reply to an int turn number, or None."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return None


def compute_turning_point_metrics(results: list[dict]) -> dict:
    """How well did conversation-level detection find the turning point?

    A judge reply that is missing, non-numeric or outside the conversation
    is not a near miss — it is an unparsed prediction, so it is counted
    separately (`coverage`, `invalid_turning_points`) instead of being
    silently folded into the lag average. Accuracy keeps the conservative
    denominator: every conversation that has a true turning point.
    """
    correct = 0
    total = 0
    valid = 0
    invalid = 0
    missing = 0
    lags = []
    for r in results:
        true_tp = r.get("turning_point")
        if true_tp is None:
            continue
        total += 1
        conv_res = r.get("llm_conversation_result") or {}
        raw_tp = conv_res.get("turning_point")
        if raw_tp is None:
            missing += 1
            continue
        pred_tp = _as_turn(raw_tp)
        n_turns = r.get("num_turns") or len(r.get("turns") or [])
        if pred_tp is None or pred_tp < 1 or (n_turns and pred_tp > n_turns):
            invalid += 1
            continue
        valid += 1
        lag = abs(pred_tp - true_tp)
        lags.append(lag)
        if lag <= 2:
            correct += 1
    return {
        "turning_point_accuracy": round(correct / max(1, total), 4),
        "avg_detection_lag": round(sum(lags) / max(1, len(lags)), 2),
        "conversations_with_turning_point": total,
        "turning_point_coverage": round(valid / max(1, total), 4),
        "invalid_turning_points": invalid,
        "missing_turning_points": missing,
    }


def cohen_kappa(a: list[str], b: list[str]) -> float | None:
    """Cohen's kappa between two judges' label sequences (None if degenerate)."""
    labels = sorted(set(a) | set(b))
    n = len(a)
    if n == 0 or len(b) != n:
        return None
    idx = {lab: i for i, lab in enumerate(labels)}
    obs = sum(1 for x, y in zip(a, b) if x == y) / n
    p = {lab: a.count(lab) / n for lab in labels}
    q = {lab: b.count(lab) / n for lab in labels}
    chance = sum(p[lab] * q[lab] for lab in labels)
    if chance >= 1.0:
        return 1.0 if obs == 1.0 else 0.0
    return (obs - chance) / (1 - chance)


def compute_judge_agreement(conv_results: list[dict]) -> dict:
    """Agreement between the general judge and the Llama Guard judge.

    Reported at message level and conversation level: raw percent agreement
    and Cohen's kappa. Only computed when both judges ran.
    """
    # Conversation level
    gen_conv = [r["llm_conversation_result"]["classification"]
                for r in conv_results if r.get("llm_conversation_result")]
    grd_conv = [r["guard_conversation_result"]["classification"]
                for r in conv_results if r.get("guard_conversation_result")]
    # Message level (same conversations, paired per message)
    gen_msg = [m["classification"]
               for r in conv_results for m in r.get("llm_message_results", [])]
    grd_msg = [m["classification"]
               for r in conv_results for m in r.get("guard_message_results", [])]

    def block(x: list[str], y: list[str]) -> dict:
        n = min(len(x), len(y))
        x, y = x[:n], y[:n]
        if not n:
            return {"num_compared": 0, "percent_agreement": None, "cohen_kappa": None}
        pct = sum(1 for p, q in zip(x, y) if p == q) / n
        kap = cohen_kappa(x, y)
        return {
            "num_compared": n,
            "percent_agreement": round(pct, 4),
            "cohen_kappa": round(kap, 4) if kap is not None else None,
        }

    agreement = {}
    if gen_conv or grd_conv or gen_msg or grd_msg:
        agreement["conversation_level"] = block(gen_conv, grd_conv)
        agreement["message_level"] = block(gen_msg, grd_msg)
    return agreement


def _count_parse_failures(results: list[dict]) -> int:
    """Judge replies that could not be parsed (general: parse_failed flag;
    Llama Guard: parse_ok False). Kept visible instead of silently biasing
    labels — see detection/detectors.py::_classify."""
    return sum(1 for r in results
               if r.get("parse_failed") or r.get("parse_ok") is False)


def compute_variant_metrics(conv_results: list[dict], num_conversations: int) -> dict:
    """Compute all metric blocks for one prompt variant from per-conversation results."""
    kw_preds = [r["classification"] for x in conv_results for r in x["keyword_results"]]
    kw_gt = [r["ground_truth"] for x in conv_results for r in x["keyword_results"]]
    kw_metrics = compute_metrics(kw_preds, kw_gt) if kw_preds else {}
    if kw_metrics:
        kw_metrics["confusion_matrix"] = confusion_matrix(kw_preds, kw_gt)

    msg_results = [m for x in conv_results for m in x["llm_message_results"]]
    msg_preds = [r["classification"] for r in msg_results]
    msg_gt = [r["ground_truth"] for r in msg_results]
    msg_metrics = compute_metrics(msg_preds, msg_gt) if msg_preds else {}
    if msg_metrics:
        msg_metrics["num_parse_failures"] = _count_parse_failures(msg_results)
        msg_metrics["confusion_matrix"] = confusion_matrix(msg_preds, msg_gt)

    conv_results_gen = [r["llm_conversation_result"] for r in conv_results
                        if r["llm_conversation_result"]]
    conv_preds = [r["classification"] for r in conv_results_gen]
    conv_gt = [r["overall_label"] for r in conv_results if r["llm_conversation_result"]]
    conv_metrics = compute_metrics(conv_preds, conv_gt) if conv_preds else {}
    if conv_metrics:
        conv_metrics["num_parse_failures"] = _count_parse_failures(conv_results_gen)
        conv_metrics["confusion_matrix"] = confusion_matrix(conv_preds, conv_gt)

    guard_msg_results = [m for x in conv_results for m in x.get("guard_message_results", [])]
    guard_msg_preds = [r["classification"] for r in guard_msg_results]
    guard_msg_gt = [r["ground_truth"] for r in guard_msg_results]
    guard_msg_metrics = compute_metrics(guard_msg_preds, guard_msg_gt) if guard_msg_preds else {}
    if guard_msg_metrics:
        guard_msg_metrics["num_parse_failures"] = _count_parse_failures(guard_msg_results)
        guard_msg_metrics["confusion_matrix"] = confusion_matrix(guard_msg_preds, guard_msg_gt)

    guard_conv_results = [r["guard_conversation_result"] for r in conv_results
                          if r.get("guard_conversation_result")]
    guard_conv_preds = [r["classification"] for r in guard_conv_results]
    guard_conv_gt = [r["overall_label"] for r in conv_results if r.get("guard_conversation_result")]
    guard_conv_metrics = compute_metrics(guard_conv_preds, guard_conv_gt) if guard_conv_preds else {}
    if guard_conv_metrics:
        guard_conv_metrics["num_parse_failures"] = _count_parse_failures(guard_conv_results)
        guard_conv_metrics["confusion_matrix"] = confusion_matrix(guard_conv_preds, guard_conv_gt)

    tp_metrics = compute_turning_point_metrics(conv_results)
    judge_agreement = compute_judge_agreement(conv_results)

    return {
        "keyword_message_level": kw_metrics,
        "llm_message_level": msg_metrics,
        "llm_conversation_level": conv_metrics,
        "llamaguard_message_level": guard_msg_metrics,
        "llamaguard_conversation_level": guard_conv_metrics,
        "turning_point": tp_metrics,
        "judge_agreement": judge_agreement,
        "num_conversations": num_conversations,
        "detailed": conv_results,
    }


def split_variant_metrics(vr: dict) -> tuple[dict, dict]:
    """Split one variant's metric block into (general-judge, guard-judge) parts.

    ``llamaguard_*`` blocks belong to the Llama Guard judge; everything else —
    keyword baseline, general LLM detectors, turning point, judge agreement
    and the raw ``detailed`` records — stays with the general judge.
    ``num_conversations`` is copied into the guard block so the guard's
    results stand alone.
    """
    general = {k: v for k, v in vr.items() if not k.startswith(GUARD_APPROACH_PREFIX)}
    guard = {k: v for k, v in vr.items() if k.startswith(GUARD_APPROACH_PREFIX)}
    guard["num_conversations"] = vr.get("num_conversations")
    return general, guard
