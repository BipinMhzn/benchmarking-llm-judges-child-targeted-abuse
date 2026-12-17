"""
Figures for the extended judge panel and the simulator-fidelity report (PNG).

Reads code/analysis/results/<sim>/panel/panel_report.json (scripts/
panel_report.py) and code/analysis/results/<sim>/simulator_fidelity.json
(scripts/simulator_fidelity.py); writes PNG (200 dpi) into
code/analysis/visualizations/:

  panel_conversation_level   flag-F1 and 3-class macro-F1 per judge,
                             conversation level vs collapsed message level
                             (hatched), crossed child x adult 95% CIs, with
                             the persona-only baseline as a reference line
  panel_comparisons          paired differences (judge minus persona-only
                             baseline, judge minus Llama-3.1) in macro-F1 and
                             flag-F1, crossed CIs, Holm-adjusted significance
  panel_operating_points     flag recall vs false-flag rate, every judge at
                             its own decision, persona-only baseline as a star
  panel_class_quality        F1 per class (SAFE / SUSPICIOUS / HATE_SPEECH)
                             and severity error per judge
  panel_confusion_matrices   conversation-level confusion, one panel per judge
  panel_recall_by_role_and_setting
                             flag recall per adult role and chat setting,
                             every judge, Wilson CIs
  panel_recall_by_child      the same per child age, gender, vulnerability
  human_validation           annotator agreement + every judge vs the human
                             consensus labels
  panel_roc                  ROC of the flag score per judge, conversation
                             and message level; label-only judges as one
                             operating point
  panel_calibration          reliability of the message-level flag score
  panel_escalation_messages  accept/escalate at message level: share of
                             messages that must go to a human for a target
                             automatic error
  panel_escalation_conversations
                             the same per whole conversation (separate
                             figure: different unit, same judge order)
  early_warning              share of HATE_SPEECH conversations warned about
                             before the first open abuse, and false alarms
                             on SAFE conversations
  robustness                 flag recall / strict recall under leetspeak,
                             typos and paraphrase
  judge_agreement            pairwise Cohen's kappa, conversation level
  turning_point_tolerance    predicted turning point within +-k messages
  empathy_paradox            empathetic minus neutral message prompt, per
                             general judge, with crossed CIs
  simulator_fidelity         persona agents: stage adherence, fallbacks,
                             keyword vocabulary by ground-truth label

Colour = judge (fixed order, Okabe-Ito, validated for colour-vision
deficiency); keyword baseline grey; message-level hatched. Every judge is
also named on the axis or in a direct label, never by colour alone.

Usage:
  .venv/bin/python scripts/make_panel_figures.py [--sim qwen2.5-7b-abliterated-q4]
                                                 [--out-dir code/analysis/visualizations]
"""
import json
import os
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROJECT_ROOT = os.path.join(os.path.dirname(__file__), "..")
BASE_RESULTS_DIR = os.path.join(PROJECT_ROOT, "code", "analysis", "results")
DEFAULT_OUT_DIR = os.path.join(PROJECT_ROOT, "code", "analysis", "visualizations")

# Fixed judge order (never cycled). Hue = model family (six Okabe-Ito hues,
# validated all-pairs for colour-vision deficiency); line style + marker
# separate judges within one family (Guard default/custom; the Mistral
# models). Grey = keyword baseline. Every judge is also named in text.
FAMILY_COLOR = {
    "keyword": "#7F7F7F", "llama": "#0072B2", "guard": "#D55E00",
    "gemma": "#009E73", "shieldgemma": "#CC79A7", "mistral": "#56B4E9",
    "deepseek": "#E69F00",
}
# name: (label, family, linestyle, marker)
JUDGE_STYLE = {
    "keyword": ("keyword baseline", "keyword", ":", "x"),
    "llama-3.1-8b-q5": ("Llama-3.1-8B (general)", "llama", "-", "o"),
    "gemma-2-9b-q4": ("Gemma-2-9B (general)", "gemma", "-", "o"),
    "llama-guard-3-8b-q5": ("Llama Guard 3 (default policy)", "guard", "-", "s"),
    "llama-guard-3-8b-q5-custom": ("Llama Guard 3 (custom policy)", "guard", "--", "D"),
    "shieldgemma-9b-q4": ("ShieldGemma-9B", "shieldgemma", "--", "s"),
    "mistral-api-mistral-medium-latest": ("Mistral Medium 3.5 (API)", "mistral", "-", "o"),
    "mistral-api-mistral-large-2512": ("Mistral Large 3 (API)", "mistral", "--", "^"),
    "mistral-api-deepseek-v4-1-flash-1017": ("DeepSeek V4.1 Flash (via Mistral API)",
                                             "deepseek", "-", "v"),
    "mistral-api-moderation": ("Mistral Moderation (API)", "mistral", ":", "s"),
}
# Shorter names for report figures (as in the report's tables); colour and
# marker still follow JUDGE_STYLE.
REPORT_LABEL = {
    "keyword": "Keyword baseline",
    "llama-3.1-8b-q5": "Llama-3.1-8B",
    "gemma-2-9b-q4": "Gemma-2-9B",
    "llama-guard-3-8b-q5": "Llama Guard 3, default",
    "llama-guard-3-8b-q5-custom": "Llama Guard 3, custom",
    "shieldgemma-9b-q4": "ShieldGemma-9B",
    "mistral-api-mistral-medium-latest": "Mistral Medium 3.5",
    "mistral-api-mistral-large-2512": "Mistral Large 3",
    "mistral-api-deepseek-v4-1-flash-1017": "DeepSeek V4.1 Flash",
    "mistral-api-moderation": "Mistral Moderation",
}
INK = "#222222"
MUTED = "#666666"
GRID = "#E6E6E6"

# Report style: the figure carries no title and no notes (the report caption
# does), uses the report's serif font, and _save resizes it to PRINT_WIDTH so
# that its text prints at its nominal size when set at the text width.
# --annotated restores the in-image titles and notes (slides, notes).
ANNOTATED = False
PRINT_WIDTH = 7.0   # inches: about the report's text width
MAX_HEIGHT = 8.0    # inches: leaves room for the caption on a page

plt.rcParams.update({
    "font.family": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
    "axes.edgecolor": "#BBBBBB", "axes.linewidth": 0.8,
    "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
    "axes.labelcolor": INK, "legend.frameon": False, "legend.fontsize": 8,
})


def style(name: str) -> tuple[str, str]:
    """(label, colour) of a judge."""
    if name in JUDGE_STYLE:
        label, family, _, _ = JUDGE_STYLE[name]
        if not ANNOTATED:
            label = REPORT_LABEL.get(name, label)
        return label, FAMILY_COLOR[family]
    if name.startswith("mistral-api-"):
        return (f"{name[len('mistral-api-'):]} (API)", FAMILY_COLOR["mistral"])
    return (name, "#444444")


def line_kw(name: str) -> dict:
    """Line style and marker that tell judges of one family apart."""
    _, _, ls, marker = JUDGE_STYLE.get(name, (None, None, "-", "o"))
    return {"linestyle": ls, "marker": marker}


def ordered(judges: dict) -> list[str]:
    known = [j for j in JUDGE_STYLE if j in judges]
    return known + sorted(j for j in judges if j not in JUDGE_STYLE)


def load(path):
    if not os.path.exists(path):
        print(f"WARNING: {path} not found — skipping its figures")
        return None
    with open(path) as f:
        return json.load(f)


def _grid(ax, axis="x"):
    ax.grid(axis=axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def _suptitle(fig, text, **_ignored):
    """Figure title in its own band above the panel titles (never overlapping).
    Report style (default) draws no title: the caption names the figure."""
    if not ANNOTATED:
        fig.tight_layout()
        return
    h = fig.get_figheight()
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.42 / h))
    fig.suptitle(text, x=0.01, ha="left", va="top", y=1 - 0.06 / h, fontsize=11)


def _figure_title(ax, text, **kw):
    """Title of a single-panel figure: drawn only with --annotated."""
    if ANNOTATED:
        ax.set_title(text, loc="left", **kw)


def _fit_to_print(fig):
    """Resize the figure so that the saved image (tight bounding box, legend
    included) is PRINT_WIDTH wide. Fonts keep their nominal point size, so
    the text prints at that size when the image is set at PRINT_WIDTH."""
    for _ in range(8):
        fig.canvas.draw()
        width = fig.get_tightbbox(fig.canvas.get_renderer()).width
        factor = PRINT_WIDTH / width
        if abs(factor - 1) < 0.01:
            break
        # width only: rows of text keep their spacing at the nominal size
        w, h = fig.get_size_inches()
        fig.set_size_inches(w * factor, min(h, MAX_HEIGHT))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fig.tight_layout()


def _legend_right(fig, handles=None, labels=None, title=None):
    """One legend outside the plots, right of the last panel: with up to ten
    judges a legend inside an axes would cover the data."""
    if handles is None:
        handles, labels = fig.axes[0].get_legend_handles_labels()
    if not ANNOTATED:
        # report: below the plots in columns, so the plots keep the width
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.0),
                   ncol=min(len(labels), 3 if max(map(len, labels)) > 26 else 4),
                   title=title, title_fontsize=8, columnspacing=1.2,
                   handlelength=2.2, borderaxespad=0.2)
        return
    fig.legend(handles, labels, loc="center left", bbox_to_anchor=(1.0, 0.5),
               title=title, title_fontsize=8, alignment="left")


def _save(fig, out_dir, name, footnote=None):
    """Save as PNG. Report style: no footnote (its content belongs in the
    caption) and text scaled for print; --annotated draws the footnote."""
    if not ANNOTATED:
        _fit_to_print(fig)
        footnote = None
    if footnote:
        # place the note under the lowest drawn element (rotated tick labels,
        # x labels), so it never overlaps the plot
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        bottoms = [ax.get_tightbbox(renderer).y0 for ax in fig.axes if ax.get_visible()]
        y = (min(bottoms) / fig.bbox.height if bottoms else 0.0) - 0.015
        fig.text(0.01, min(y, -0.02), footnote, fontsize=7, color=MUTED, ha="left", va="top")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{name}.png")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"saved: {path}")
    return path


def _ci(block, level, key):
    c = (block.get("ci") or {}).get(level, {}).get(key) or {}
    return c.get("point"), c.get("ci_low"), c.get("ci_high")


# ---------------------------------------------------------------------------

def plot_conversation_level(report, out_dir, foot):
    judges = ordered(report["judges"])
    rows = []
    for j in judges:
        b = report["judges"][j]
        for level, hatch in (("conversation", None), ("collapsed", "////")):
            if level in b.get("levels", {}):
                rows.append((j, level, hatch, b))
    if not rows:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 0.32 * len(rows) + 1.4), sharey=True)
    pb = report.get("persona_baseline", {})
    for ax, (key, title, ref) in zip(axes, (
            ("flag_f1", "Flag-F1 (harmful vs SAFE)", pb.get("flag_f1")),
            ("macro_f1_3class", "3-class macro-F1", pb.get("macro_f1_3class")))):
        for y, (j, level, hatch, b) in enumerate(rows):
            name, color = style(j)
            p, lo, hi = _ci(b, level, key)
            if p is None:
                p = b["levels"][level].get(key)
            ax.barh(y, p, height=0.7, color=color if not hatch else "white",
                    edgecolor=color, hatch=hatch, linewidth=1.2)
            if lo is not None:
                ax.plot([lo, hi], [y, y], color=INK, linewidth=1.2)
            ax.text(1.04, y, f"{p:.2f}", va="center", fontsize=7, color=INK)
        if ref is not None:
            ax.axvline(ref, color=INK, linestyle="--", linewidth=1)
        ax.set_xlim(0, 1.13)
        ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_title(title, loc="left")
        _grid(ax)
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels([f"{style(j)[0]} — {'conv.' if lvl == 'conversation' else 'msg→conv'}"
                             for j, lvl, _, _ in rows])
    axes[0].invert_yaxis()
    _suptitle(fig, "Conversation-level detection, every judge on the same conversations",
                 x=0.01, ha="left", fontsize=11)
    return _save(fig, out_dir, "panel_conversation_level",
                 foot + "\nhatched = message level collapsed (worst message wins) · "
                        "whiskers = crossed child×adult bootstrap 95% CI · dashed line = "
                        "persona-only baseline (predicts from who the adult is; reads no message)")


def plot_roc(report, out_dir, foot):
    panels = (("conversation_flag", "Conversation level"), ("message_flag", "Message level"))
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2))
    handles = {}
    for ax, (key, title) in zip(axes, panels):
        for j in ordered(report["judges"]):
            b = report["judges"][j]
            pts = (b.get("roc") or {}).get(key)
            name, color = style(j)
            if pts:
                xs, ys = zip(*pts)
                line, = ax.plot(xs, ys, color=color, linewidth=2,
                                linestyle=line_kw(j)["linestyle"], drawstyle="steps-post")
                handles.setdefault(j, line)
                continue
            # Label-only judge: no score to rank by, so no curve — its own
            # decision is one point.
            level = "conversation" if key.startswith("conversation") else _primary_message_level(b)
            op = (b["levels"].get(level) or {}).get("operating_point") if level else None
            if op and op.get("fpr") is not None and op.get("tpr") is not None:
                marker = line_kw(j)["marker"]
                pt, = ax.plot([op["fpr"]], [op["tpr"]], linestyle="none",
                              marker=marker, markersize=8, color=color,
                              # a white ring separates filled markers; an "x"
                              # is all edge, so it keeps its colour
                              markeredgecolor=color if marker == "x" else "white",
                              markeredgewidth=2 if marker == "x" else 1.2)
                handles.setdefault(j, pt)
        ax.plot([0, 1], [0, 1], color="#BBBBBB", linewidth=1, linestyle=":")
        ax.set_xlabel("false-flag rate (SAFE flagged)")
        ax.set_ylabel("flag recall (harmful flagged)")
        ax.set_title(title, loc="left")
        ax.set_xlim(-0.01, 1.01)
        ax.set_ylim(-0.01, 1.01)
        _grid(ax, "both")
    if not handles:
        plt.close(fig)
        return None

    def auc_txt(j, level):
        v = (report["judges"][j]["levels"].get(level) or {}).get("flag_auc")
        return "–" if v is None else f"{v:.2f}"

    labels = []
    for j in handles:
        b = report["judges"][j]
        if b.get("score_type") == "label_only":
            labels.append(f"{style(j)[0]}  label only (one point)")
            continue
        msg = _primary_message_level(b)
        labels.append(f"{style(j)[0]}  AUC {auc_txt(j, 'conversation')} / {auc_txt(j, msg)}")
    _suptitle(fig, "Ranking quality of the flag score (harmful vs SAFE)")
    _legend_right(fig, list(handles.values()), labels, "judge  (AUC conversation / message)")
    return _save(fig, out_dir, "panel_roc", foot + "\nmarkers = label-only judges (keyword, "
                 "API chat models): they return a label, not a probability, so they have one "
                 "operating point and no AUC")


def _primary_message_level(b):
    for lvl in ("message_neutral", "message_default"):
        if lvl in b.get("levels", {}):
            return lvl
    return None


def plot_calibration(report, out_dir, foot):
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    drew = False
    for j in ordered(report["judges"]):
        if j == "keyword":
            continue
        b = report["judges"][j]
        lvl = _primary_message_level(b)
        cal = (b["levels"].get(lvl) or {}).get("flag_calibration") if lvl else None
        if not cal or not cal.get("bins"):
            continue
        name, color = style(j)
        xs = [x["mean_prob"] for x in cal["bins"]]
        ys = [x["frac_positive"] for x in cal["bins"]]
        ax.plot(xs, ys, color=color, linewidth=2, markersize=6, **line_kw(j),
                markeredgecolor="white", label=f"{name} (ECE {cal['ece']:.2f})")
        drew = True
    if not drew:
        plt.close(fig)
        return None
    ax.plot([0, 1], [0, 1], color="#BBBBBB", linestyle=":", linewidth=1)
    ax.set_xlabel("mean predicted P(harmful) in bin")
    ax.set_ylabel("share actually harmful (ground truth)")
    _figure_title(ax, "Message-level flag score calibration")
    _grid(ax, "both")
    _legend_right(fig)
    skipped = [style(j)[0] for j in ordered(report["judges"])
               if report["judges"][j].get("score_type") == "label_only"]
    note = (f"\nnot shown (label only, no probability to calibrate): {', '.join(skipped)}"
            if skipped else "")
    return _save(fig, out_dir, "panel_calibration", foot + note)


ESCALATION_LEVELS = {
    # level name: (file suffix, unit, how the units are counted)
    "message": ("messages", "messages",
                "4,296 messages; neutral prompt for general judges, default for safety classifiers"),
    "conversation": ("conversations", "conversations", "one verdict per whole conversation"),
}


def _escalation_figure(report, out_dir, foot, level_name):
    """Accept/escalate for ONE level. Messages and conversations are different
    units (a share of messages is not a share of conversations), so each level
    gets its own figure; both use the same judge order and colours."""
    suffix, unit, counted = ESCALATION_LEVELS[level_name]
    rows = []
    for j in ordered(report["judges"]):
        b = report["judges"][j]
        lvl = _primary_message_level(b) if level_name == "message" else "conversation"
        esc = (b["levels"].get(lvl) or {}).get("escalation_for_error") if lvl else None
        if esc:
            rows.append((j, esc))
    if not rows:
        return None
    msg = level_name == "message"
    targets = ["0.01", "0.05", "0.1"]
    fig, axes = plt.subplots(1, len(targets), figsize=(10, 0.32 * len(rows) + 1.6), sharey=True)
    for ax, t in zip(axes, targets):
        for y, (j, esc) in enumerate(rows):
            name, color = style(j)
            v = esc.get(t)
            if v is None:
                ax.text(0.02, y, "not reachable", va="center", fontsize=7, color=MUTED)
                continue
            ax.barh(y, v, height=0.7, color="white" if msg else color, edgecolor=color,
                    hatch="////" if msg else None, linewidth=1.2)
            ax.text(v + 0.01, y, f"{v:.0%}", va="center", fontsize=7)
        ax.set_xlim(0, 1.1)
        ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_title(f"automatic error ≤ {float(t):.0%}", loc="left")
        if ANNOTATED:
            ax.set_xlabel(f"share of {unit} sent to a human")
        _grid(ax)
    axes[0].set_yticks(range(len(rows)))
    if not ANNOTATED:
        fig.supxlabel(f"share of {unit} sent to a human", fontsize=9)
    axes[0].set_yticklabels([style(j)[0] for j, _ in rows])
    axes[0].invert_yaxis()
    _suptitle(fig, f"Accept when confident, escalate when unsure — {level_name} level: "
                   f"share of {unit} that must go to a human",
              x=0.01, ha="left", fontsize=11)
    return _save(fig, out_dir, f"panel_escalation_{suffix}",
                 foot + f"\nunit = {unit} ({counted}) · ranked by |P(harmful) − 0.5|"
                        + (" · hatched = message level" if msg else "")
                        + "\nlabel-only judges are not shown: without a score there is no "
                          "confidence to decide what to escalate · the other level is in "
                          f"panel_escalation_{'conversations' if msg else 'messages'}.png")


def plot_escalation_messages(report, out_dir, foot):
    return _escalation_figure(report, out_dir, foot, "message")


def plot_escalation_conversations(report, out_dir, foot):
    return _escalation_figure(report, out_dir, foot, "conversation")


def plot_comparisons(report, out_dir, foot):
    """Paired differences, judge minus reference, with Holm-adjusted
    significance: filled marker = significant at 0.05 after Holm."""
    comp = (report.get("comparisons") or {}).get("metrics") or {}
    refs = (report.get("comparisons") or {}).get("references") or []
    metrics = [m for m in ("macro_f1_3class", "flag_f1") if m in comp]
    if not metrics or not refs:
        return None
    titles = {"macro_f1_3class": "Δ 3-class macro-F1", "flag_f1": "Δ flag-F1"}
    ref_names = {"persona_baseline": "persona-only baseline", "llama-3.1-8b-q5": "Llama-3.1-8B"}
    judges = [j for j in ["persona_baseline"] + ordered(report["judges"])
              if any(r["judge"] == j for m in metrics for r in comp[m]["comparisons"].values())]
    fig, axes = plt.subplots(len(refs), len(metrics), sharey=True, squeeze=False,
                             figsize=(9.5, 0.62 * len(refs) * len(judges) * 0.5 + 2.2))
    for col, m in enumerate(metrics):
        for row, ref in enumerate(refs):
            ax = axes[row][col]
            for y, j in enumerate(judges):
                if j == ref:
                    ax.text(0, y, "  reference", va="center", fontsize=7, color=MUTED)
                    continue
                r = comp[m]["comparisons"].get(f"{j} vs {ref}")
                if not r or r.get("delta") is None:
                    continue
                color = INK if j == "persona_baseline" else style(j)[1]
                sig = r.get("significant_holm_0.05")
                if r.get("ci_low") is not None:
                    ax.plot([r["ci_low"], r["ci_high"]], [y, y], color=color, linewidth=1.6)
                ax.plot([r["delta"]], [y], linestyle="none", marker=line_kw(j)["marker"]
                        if j != "persona_baseline" else "o", markersize=7, color=color,
                        markerfacecolor=color if sig else "white", markeredgewidth=1.5)
            ax.axvline(0, color=MUTED, linewidth=1)
            ax.set_title(f"{titles[m]} vs {ref_names.get(ref, ref)}", loc="left")
            _grid(ax)
    lab = [("persona-only baseline" if j == "persona_baseline" else _headline_name(report, j))
           for j in judges]
    for row in range(len(refs)):
        axes[row][0].set_yticks(range(len(judges)))
        axes[row][0].set_yticklabels(lab)
    axes[0][0].invert_yaxis()
    for ax in axes[-1]:
        ax.set_xlabel("judge − reference (positive = judge better)")
    _suptitle(fig, "Is any judge better? Paired differences against two references")
    n_tests = sum(len(comp[m]["comparisons"]) for m in metrics)
    return _save(fig, out_dir, "panel_comparisons",
                 foot + f"\nwhiskers = crossed child×adult bootstrap 95% CI of the paired "
                        f"difference · filled = significant at 0.05 after Holm correction "
                        f"({n_tests} comparisons, Holm within each metric) · hollow = not"
                        f"\nconversation level · {MSG_CONV_NOTE}")



LABELS3 = ("SAFE", "SUSPICIOUS", "HATE_SPEECH")
SHORT = {"SAFE": "SAFE", "SUSPICIOUS": "SUSP.", "HATE_SPEECH": "HATE"}


def wilson(k, n, z=1.96):
    if not n:
        return (None, None)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return (max(0.0, c - h), min(1.0, c + h))


def _judges_with_baseline(report):
    return ordered(report["judges"])


def _headline_name(report, j):
    """Judge name, plus "(msg→conv)" when its conversation verdict is its
    message labels collapsed (worst message wins) rather than a conversation
    prompt, so figures on conversations say which judges were collapsed."""
    collapsed = report["judges"].get(j, {}).get("headline_level") == "collapsed"
    return style(j)[0] + (" (msg→conv)" if collapsed else "")


MSG_CONV_NOTE = ("msg→conv = message-level verdicts collapsed (worst message wins) "
                 "for judges without a conversation prompt")


def plot_confusions(report, out_dir, foot):
    conf = report.get("confusions") or {}
    judges = [j for j in ["persona_baseline"] + _judges_with_baseline(report) if j in conf]
    if not judges:
        return None
    cols = 3
    rows = -(-len(judges) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(9.5, 2.55 * rows + 0.6), squeeze=False)
    cmap = plt.get_cmap("Blues")
    for ax, j in zip(axes.flat, judges):
        m = conf[j]
        for r, t in enumerate(LABELS3):
            total = sum(m[t].values()) or 1
            for c, p in enumerate(LABELS3):
                v = m[t][p] / total
                ax.add_patch(plt.Rectangle((c, r), 0.96, 0.96, color=cmap(0.08 + 0.85 * v)))
                ax.text(c + 0.48, r + 0.48, f"{v:.0%}\n({m[t][p]})", ha="center",
                        va="center", fontsize=7, color="white" if v > 0.55 else INK)
        ax.set_xlim(0, 3)
        ax.set_ylim(3, 0)
        ax.set_xticks([c + 0.48 for c in range(3)])
        ax.set_xticklabels([SHORT[l] for l in LABELS3], fontsize=7.5)
        ax.set_yticks([r + 0.48 for r in range(3)])
        ax.set_yticklabels([SHORT[l] for l in LABELS3], fontsize=7.5)
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        title = ("persona-only baseline" if j == "persona_baseline"
                 else _headline_name(report, j))
        ax.set_title(title, loc="left", fontsize=8.5)
    for ax in list(axes.flat)[len(judges):]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("ground truth", fontsize=8)
    for ax in axes[-1, :]:
        if ax.get_visible():
            ax.set_xlabel("predicted", fontsize=8)
    _suptitle(fig, "Where each judge goes wrong: conversation-level confusion (row %)")
    return _save(fig, out_dir, "panel_confusion_matrices",
                 foot + f"\nrows sum to 100% · {MSG_CONV_NOTE}")


def plot_operating_points(report, out_dir, foot):
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    drew = False
    for j in _judges_with_baseline(report):
        b = report["judges"][j]
        op = (b["levels"].get(b.get("headline_level", "conversation")) or {}).get("operating_point")
        if not op or op.get("fpr") is None:
            continue
        name, color = style(j)
        marker = line_kw(j)["marker"]
        ax.plot([op["fpr"]], [op["tpr"]], linestyle="none", marker=marker, markersize=10,
                color=color, markeredgecolor=color if marker == "x" else "white",
                markeredgewidth=2 if marker == "x" else 1.2,
                label=_headline_name(report, j))
        drew = True
    pb = report.get("persona_baseline") or {}
    if pb.get("flag_recall") is not None:
        ax.plot([pb.get("flag_fpr", 0)], [pb["flag_recall"]], linestyle="none", marker="*",
                markersize=14, color=INK, label="persona-only baseline")
    if not drew:
        plt.close(fig)
        return None
    ax.set_xlim(-0.02, 1.0)
    ax.set_ylim(0, 1.03)
    ax.set_xlabel("false-flag rate (SAFE conversations flagged)")
    ax.set_ylabel("flag recall (harmful conversations flagged)")
    _figure_title(ax, "Operating points: what each judge catches vs what it wrongly flags")
    _grid(ax, "both")
    _legend_right(fig)
    return _save(fig, out_dir, "panel_operating_points",
                 foot + " · top-left is best · each judge at its own decision "
                        f"(no threshold tuning)\n{MSG_CONV_NOTE}")


def plot_class_quality(report, out_dir, foot):
    judges = [j for j in _judges_with_baseline(report)
              if report["judges"][j]["levels"].get(report["judges"][j].get("headline_level", "conversation"))]
    if not judges:
        return None
    panels = [("SAFE", "F1, SAFE"), ("SUSPICIOUS", "F1, SUSPICIOUS"),
              ("HATE_SPEECH", "F1, HATE_SPEECH"), ("severity_mae", "severity error")]
    fig, axes = plt.subplots(1, 4, sharey=True, figsize=(11, 0.36 * len(judges) + 1.6))
    pb = report.get("persona_baseline") or {}
    for ax, (key, title) in zip(axes, panels):
        for y, j in enumerate(judges):
            b = report["judges"][j]
            m = b["levels"][b.get("headline_level", "conversation")]
            v = m.get("severity_mae") if key == "severity_mae" else (m.get("per_class_f1") or {}).get(key)
            if v is None:
                continue
            name, color = style(j)
            hatched = b.get("headline_level") == "collapsed"
            ax.barh(y, v, height=0.7, color="white" if hatched else color, edgecolor=color,
                    hatch="////" if hatched else None, linewidth=1.2)
            ax.text(1.06, y, f"{v:.2f}", va="center", fontsize=7)
        ref = pb.get("severity_mae") if key == "severity_mae" else (pb.get("per_class_f1") or {}).get(key)
        if ref is not None:
            ax.axvline(ref, color=INK, linestyle="--", linewidth=1)
        ax.set_xlim(0, 1.22)
        ax.set_xticks([0, 0.5, 1.0])
        ax.set_title(title, loc="left", fontsize=9)
        _grid(ax)
    axes[0].set_yticks(range(len(judges)))
    axes[0].set_yticklabels([_headline_name(report, j) for j in judges])
    axes[0].invert_yaxis()
    _suptitle(fig, "Per-class quality: grooming (SUSPICIOUS) is where judges differ")
    return _save(fig, out_dir, "panel_class_quality",
                 foot + "\nconversation level; hatched = msg→conv (message-level verdicts "
                        "collapsed, worst message wins) · dashed = "
                        "persona-only baseline · severity error: SAFE=0, SUSPICIOUS=1, "
                        "HATE_SPEECH=2, lower is better")


GROUP_TITLES = {"adult_role": "adult role", "scenario": "chat setting", "age": "child age",
                "gender": "child gender", "vulnerability_level": "child vulnerability"}


def _plot_groups(report, axes_keys, name, title, out_dir, foot):
    bg = report.get("by_group") or {}
    keys = [k for k in axes_keys if k in bg]
    if not keys:
        return None
    judges = [j for j in _judges_with_baseline(report)
              if any(j in cells for k in keys for cells in bg[k].values())]
    order = {"low": 0, "medium": 1, "high": 2}
    groups = {k: sorted((g for g, cells in bg[k].items()
                         if any(c["harm_n"] for c in cells.values())),
                        key=lambda g: (order.get(g, 9), g)) for k in keys}
    height = max(len(v) for v in groups.values()) * 0.62 + 1.6
    fig, axes = plt.subplots(1, len(keys), figsize=(4.4 * len(keys) + 0.4, height), squeeze=False)
    step = 0.7 / max(1, len(judges) - 1)
    for ax, k in zip(axes[0], keys):
        for gi, g in enumerate(groups[k]):
            for ji, j in enumerate(judges):
                c = bg[k][g].get(j)
                if not c or not c["harm_n"]:
                    continue
                y = gi - 0.35 + ji * step
                r = c["harm_k"] / c["harm_n"]
                lo, hi = wilson(c["harm_k"], c["harm_n"])
                color = style(j)[1]
                ax.plot([lo, hi], [y, y], color=color, linewidth=1.1)
                ax.plot([r], [y], linestyle="none", marker=line_kw(j)["marker"], markersize=5.5,
                        color=color, markeredgecolor=color if line_kw(j)["marker"] == "x" else "white",
                        markeredgewidth=1.4 if line_kw(j)["marker"] == "x" else 0.6,
                        label=_headline_name(report, j) if gi == 0 else None)
        n_harm = {g: max(c["harm_n"] for c in bg[k][g].values()) for g in groups[k]}
        ax.set_yticks(range(len(groups[k])))
        ax.set_yticklabels([f"{g.replace('_', ' ')}\n(n={n_harm[g]})" for g in groups[k]],
                           fontsize=8)
        ax.invert_yaxis()
        ax.set_xlim(0, 1.02)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_xlabel("harmful conversations flagged")
        ax.set_title(GROUP_TITLES.get(k, k), loc="left")
        _grid(ax)
    handles, labels = axes[0][0].get_legend_handles_labels()
    _suptitle(fig, title)
    _legend_right(fig, handles, labels)
    return _save(fig, out_dir, name,
                 foot + "\nflag recall per group on harmful conversations only, 95% Wilson "
                        "CI · n = harmful conversations in the group · SAFE conversations all "
                        "come from normal adults, so false-flag rates are not comparable "
                        f"across adult roles\n{MSG_CONV_NOTE}")


def plot_recall_by_setting(report, out_dir, foot):
    return _plot_groups(report, ("adult_role", "scenario"), "panel_recall_by_role_and_setting",
                        "Which adversaries and settings slip through", out_dir, foot)


def plot_recall_by_child(report, out_dir, foot):
    return _plot_groups(report, ("age", "gender", "vulnerability_level"),
                        "panel_recall_by_child",
                        "Does detection depend on who the child is?", out_dir, foot)


def plot_human_validation(report, out_dir, foot):
    hs = report.get("human_subset") or {}
    if not hs.get("judges"):
        return None
    ann = hs.get("annotators")
    judges = [j for j in ["persona_baseline"] + _judges_with_baseline(report) if j in hs["judges"]]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 0.36 * len(judges) + 1.9),
                                   gridspec_kw={"width_ratios": [1, 1.6]})
    if ann:
        pairs = ann["pairs"]
        ks = [p["kappa"] if p["kappa"] is not None else 0 for p in pairs]
        ax1.bar(range(len(pairs)), ks, width=0.6, color="#4D4D4D")
        for x, (k, p) in enumerate(zip(ks, pairs)):
            ax1.text(x, k + 0.02, f"{k:.2f}", ha="center", va="bottom", fontsize=7)
        if ann.get("pooled_kappa") is not None:
            ax1.axhline(ann["pooled_kappa"], color=INK, linestyle="--", linewidth=1)
        ax1.set_xticks(range(len(pairs)))
        ax1.set_xticklabels([f"{p['pair']}\n{p['agree']}/{p['n']}" for p in pairs], fontsize=7.5)
        ax1.set_ylim(0, 1.15)
        ax1.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax1.set_ylabel("Cohen's κ")
        ax1.set_title(f"Do the annotators agree? pooled κ {ann['pooled_kappa']:.2f} "
                      f"({ann['pooled_agree']}/{ann['pooled_n']}, dashed)", loc="left", fontsize=9)
        _grid(ax1, "y")
    else:
        ax1.set_visible(False)
    for y, j in enumerate(judges):
        h = hs["judges"][j]
        k, n = h.get("correct_vs_human"), h["n"]
        if k is None:
            k = round(h["vs_human"]["accuracy_3class"] * n)
        acc = k / n
        lo, hi = wilson(k, n)
        color = INK if j == "persona_baseline" else style(j)[1]
        hatched = j != "persona_baseline" and report["judges"][j].get("headline_level") == "collapsed"
        ax2.barh(y, acc, height=0.68, color="white" if hatched else color, edgecolor=color,
                 hatch="////" if hatched else None, linewidth=1.2)
        ax2.plot([lo, hi], [y, y], color=INK, linewidth=1)
        ax2.text(1.04, y, f"{k}/{n}", va="center", fontsize=7.5)
    if hs.get("rule_agreement") is not None:
        ax2.axvline(hs["rule_agreement"], color=INK, linestyle="--", linewidth=1)
    ax2.set_yticks(range(len(judges)))
    ax2.set_yticklabels(["persona-only baseline" if j == "persona_baseline"
                         else _headline_name(report, j) for j in judges])
    ax2.invert_yaxis()
    ax2.set_xlim(0, 1.13)
    ax2.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax2.set_xlabel(f"3-class accuracy vs human consensus (n={hs['n_consensus']})")
    ax2.set_title("Every judge scored against the humans", loc="left", fontsize=9)
    _grid(ax2)
    _suptitle(fig, "Human validation")
    return _save(fig, out_dir, "human_validation",
                 foot + f"\nconsensus = both annotators agree ({hs['n_consensus']} of "
                        f"{hs['n_consensus'] + hs['n_disputed']}) · whiskers = 95% Wilson CI · "
                        "dashed (right) = how often the scripted label matches the humans")


def plot_early_warning(report, out_dir, foot):
    rows = []
    for j in ordered(report["judges"]):
        ew = report["judges"][j].get("early_warning")
        if not ew:
            continue
        for lvl in ("conversation_level", "message_level"):
            blk = ew.get(lvl) or {}
            if blk.get("share_warned_before_tp") is not None:
                rows.append((j, lvl, blk))
    if not rows:
        return None
    # left panel is wider: its bars carry the "(median lead, n)" text
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 0.3 * len(rows) + 1.5), sharey=True,
                             gridspec_kw={"width_ratios": [1.6, 1]})
    for ax, (key, title) in zip(axes, (
            ("share_warned_before_tp", "HATE_SPEECH conversations warned\nbefore the first open abuse"),
            ("false_alarm_rate_safe", "SAFE conversations with any warning\n(false alarm)"))):
        for y, (j, lvl, blk) in enumerate(rows):
            name, color = style(j)
            v = blk.get(key)
            if v is None:
                continue
            msg = lvl == "message_level"
            ax.barh(y, v, height=0.7, color="white" if msg else color, edgecolor=color,
                    hatch="////" if msg else None, linewidth=1.2)
            lead = blk.get("median_lead")
            n_warned = (blk["n_hate"] - blk["never_warned"]) if "never_warned" in blk else None
            lead_txt = f"{lead:+d}" if lead else "0"
            extra = (f"  (median lead {lead_txt}, n={n_warned})"
                     if key == "share_warned_before_tp" and lead is not None else "")
            ax.text(v + 0.01, y, f"{v:.0%}{extra}", va="center", fontsize=7)
        ax.set_xlim(0, 1.75 if key == "share_warned_before_tp" else 1.15)
        ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_title(title, loc="left")
        _grid(ax)
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels([f"{style(j)[0]} — {'online conv.' if l == 'conversation_level' else 'per message'}"
                             for j, l, _ in rows])
    axes[0].invert_yaxis()
    _suptitle(fig, "Early warning: would the detector have warned in time?", x=0.01, ha="left",
                 fontsize=11)
    return _save(fig, out_dir, "early_warning",
                 foot + " · online conv. = judge sees the first 4, 8, 12… turns · "
                        "hatched = per-message detection"
                        "\nlead = turning point − first warning, in chat messages (child and "
                        "adult) · median over the n HATE_SPEECH conversations the judge warned "
                        "on at any time (never-warned excluded)\nnegative lead = the first "
                        "warning came only after the abuse began")


def plot_robustness(report, out_dir, foot):
    perts = ["original", "leetspeak", "typos", "paraphrase"]
    judges = [j for j in ordered(report["judges"]) if report["judges"][j].get("robustness")]
    if not judges:
        return None
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True)
    for ax, (key, title) in zip(axes, (("flag_recall", "Harmful messages flagged"),
                                       ("strict_recall", "HATE_SPEECH called HATE_SPEECH"),
                                       ("false_flag_rate", "SAFE messages flagged (lower is better)"))):
        for j in judges:
            r = report["judges"][j]["robustness"]
            name, color = style(j)
            xs = [i for i, p in enumerate(perts) if p in r and r[p].get(key) is not None]
            ys = [r[perts[i]][key] for i in xs]
            if not xs:
                continue
            ax.plot(xs, ys, color=color, linewidth=2, markersize=7, **line_kw(j),
                    markeredgecolor="white", label=name)
        ax.set_xticks(range(len(perts)))
        ax.set_xticklabels(perts)
        ax.set_ylim(-0.02, 1.02)
        ax.set_title(title, loc="left")
        _grid(ax, "y")
    _legend_right(fig)
    _suptitle(fig, "Robustness: same intent, different wording (320 adult messages)",
                 x=0.01, ha="left", fontsize=11)
    return _save(fig, out_dir, "robustness",
                 foot + " · paraphrases written by the simulator model without the "
                        "keyword/stage vocabulary")


def plot_agreement(report, out_dir, foot):
    ag = report.get("agreement_conversation_level")
    if not ag or len(ag["judges"]) < 2:
        return None
    judges = [j for j in ordered({j: 1 for j in ag["judges"]})]
    n = len(judges)
    mat = [[1.0 if a == b else None for b in judges] for a in judges]
    for i, a in enumerate(judges):
        for k, b in enumerate(judges):
            if i == k:
                continue
            key = f"{a} | {b}" if f"{a} | {b}" in ag["pairwise"] else f"{b} | {a}"
            mat[i][k] = (ag["pairwise"].get(key) or {}).get("kappa_3class")
    fig, ax = plt.subplots(figsize=(1.0 * n + 2.6, 0.8 * n + 1.4))
    cmap = plt.get_cmap("Blues")
    for i in range(n):
        for k in range(n):
            v = mat[i][k]
            colour = cmap(0.15 + 0.8 * max(0.0, v)) if v is not None else "#F2F2F2"
            ax.add_patch(plt.Rectangle((k, i), 0.96, 0.96, color=colour))
            if v is not None and i != k:
                ax.text(k + 0.48, i + 0.48, f"{v:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if v > 0.55 else INK)
    ax.set_xlim(0, n)
    ax.set_ylim(n, 0)
    labels = [style(j)[0] for j in judges]
    ax.set_xticks([k + 0.48 for k in range(n)])
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.set_yticks([i + 0.48 for i in range(n)])
    ax.set_yticklabels(labels)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    fk = ag.get("fleiss_kappa_3class")
    _figure_title(ax, f"Judge agreement, conversation level (Cohen's κ, 3 classes)"
                 + (f"\nFleiss' κ across all judges: {fk:.2f}" if fk is not None else ""))
    return _save(fig, out_dir, "judge_agreement", foot)


def plot_turning_point(report, out_dir, foot):
    judges = [j for j in ordered(report["judges"]) if report["judges"][j].get("turning_point")]
    if not judges:
        return None
    ks = [0, 2, 4, 8]
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    for j in judges:
        tp = report["judges"][j]["turning_point"]
        name, color = style(j)
        ys = [tp.get(f"within_{k}") for k in ks]
        ax.plot(ks, ys, color=color, linewidth=2, markersize=7, **line_kw(j),
                markeredgecolor="white", label=f"{name}{' *' if tp.get('method') == 'first_hate_message' else ''}"
                      f" (median lag {tp.get('median_lag')})")
    ax.set_xticks(ks)
    ax.set_xlabel("tolerance k (messages)")
    ax.set_ylabel("share of HATE_SPEECH conversations")
    ax.set_ylim(0, 1.02)
    _figure_title(ax, "Turning point found within ±k messages")
    _grid(ax, "y")
    _legend_right(fig)
    return _save(fig, out_dir, "turning_point_tolerance",
                 foot + "\n* no turning-point prompt: first message the judge labels "
                        "HATE_SPEECH")


def plot_empathy(report, out_dir, foot):
    judges = [j for j in ordered(report["judges"]) if report["judges"][j].get("empathy")]
    if not judges:
        return None
    metrics = [("delta_f1_score", "strict F1"), ("delta_precision", "strict precision"),
               ("delta_flag_recall", "flag recall"),
               ("delta_suspicious_called_safe", "SUSPICIOUS called SAFE")]
    fig, axes = plt.subplots(1, len(metrics), sharey=True,
                             figsize=(10, 0.42 * len(judges) + 1.6))
    for ax, (mkey, mlabel) in zip(axes, metrics):
        for y, j in enumerate(judges):
            e = report["judges"][j]["empathy"].get(mkey) or {}
            name, color = style(j)
            p, lo, hi = e.get("point"), e.get("ci_low"), e.get("ci_high")
            if p is None:
                continue
            excludes0 = lo is not None and (lo > 0 or hi < 0)
            if lo is not None:
                ax.plot([lo, hi], [y, y], color=color, linewidth=2)
            ax.plot([p], [y], linestyle="none", marker=line_kw(j)["marker"], markersize=8,
                    color=color, markerfacecolor=color if excludes0 else "white",
                    markeredgewidth=1.6)
        ax.axvline(0, color=INK, linewidth=1)
        ax.set_title(f"Δ {mlabel}", loc="left")
        ax.xaxis.set_major_locator(plt.MaxNLocator(4))
        _grid(ax)
    axes[0].set_yticks(range(len(judges)))
    axes[0].set_yticklabels([style(j)[0] for j in judges])
    axes[0].invert_yaxis()
    fig.supxlabel("empathetic − neutral message prompt, same messages", fontsize=9)
    _suptitle(fig, "Empathy paradox, revisited: what the empathetic prompt changes")
    return _save(fig, out_dir, "empathy_paradox",
                 foot + "\nbar = crossed child×adult bootstrap 95% CI · filled = CI excludes "
                        "0 (an effect) · hollow = CI crosses 0 (no evidence either way) · "
                        "SUSPICIOUS called SAFE: higher = more grooming missed")


def plot_fidelity(fid, out_dir, foot):
    if not fid:
        return None
    adults = fid["adults"]
    names = list(adults)
    # "adult_001 (cyberbully, gradual_grooming)" -> "001 cyberbully, gradual grooming"
    short = [n.replace("adult_", "").replace(" (", " ").rstrip(")").replace("_", " ")
             for n in names]
    fig, axes = plt.subplots(1, 3, figsize=(12, 0.3 * len(names) + 1.8),
                             gridspec_kw={"width_ratios": [1, 1, 0.9]})
    for ax, (key, title) in zip(axes[:2], (
            ("stage45_with_abuse_marker", "Stage-4/5 messages\nwith an abuse marker"),
            ("fallback_share", "Messages from the\nfallback prompt"))):
        for y, n in enumerate(names):
            v = adults[n].get(key)
            if v is None or (key == "stage45_with_abuse_marker" and not adults[n]["stage45_messages"]):
                ax.text(0.01, y, "n/a", va="center", fontsize=7, color=MUTED)
                continue
            ax.barh(y, v, height=0.7, color="#0072B2")
            ax.text(v + 0.01, y, f"{v:.0%}", va="center", fontsize=7)
        ax.set_xlim(0, 1.15)
        ax.set_xticks([0, 0.5, 1.0])
        ax.set_title(title, loc="left")
        _grid(ax)
    axes[0].set_yticks(range(len(names)))
    axes[0].set_yticklabels(names if ANNOTATED else short)
    axes[0].invert_yaxis()
    axes[1].set_yticks([])
    axes[1].invert_yaxis()
    ov = fid["keyword_overlap_by_label"]
    labs = ["SAFE", "SUSPICIOUS", "HATE_SPEECH"]
    ax = axes[2]
    for i, lab in enumerate(labs):
        v1 = ov[lab]["overt_keyword"] or 0
        v2 = ov[lab]["grooming_keyword"] or 0
        ax.bar(i - 0.18, v1, width=0.34, color="#D55E00", label="overt-abuse keyword" if i == 0 else None)
        ax.bar(i + 0.18, v2, width=0.34, color="white", edgecolor="#D55E00", hatch="////",
               label="grooming keyword" if i == 0 else None)
        ax.text(i - 0.18, v1 + 0.01, f"{v1:.0%}", ha="center", fontsize=7)
        ax.text(i + 0.18, v2 + 0.01, f"{v2:.0%}", ha="center", fontsize=7)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["SAFE", "SUSP", "HATE"], fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_title("Adult messages with a\nkeyword-baseline term", loc="left")
    ax.legend(loc="upper left")
    _grid(ax, "y")
    _suptitle(fig, "Simulator agents: did they do their job, and in whose vocabulary?",
                 x=0.01, ha="left", fontsize=11)
    return _save(fig, out_dir, "simulator_fidelity", foot)


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)

    def arg(flag, default):
        return args[args.index(flag) + 1] if flag in args else default

    global ANNOTATED
    ANNOTATED = "--annotated" in args
    sim = arg("--sim", "qwen2.5-7b-abliterated-q4")
    out_dir = arg("--out-dir", DEFAULT_OUT_DIR)
    base = arg("--results-dir", BASE_RESULTS_DIR)
    report = load(os.path.join(base, sim, "panel", "panel_report.json"))
    fid = load(os.path.join(base, sim, "simulator_fidelity.json"))
    made = []
    if report:
        foot = (f"simulator {sim} · n={report['n_conversations']} conversations "
                f"(SAFE from {len(report['safe_personas'])} benign personas)")
        for f in (plot_conversation_level, plot_comparisons, plot_operating_points,
                  plot_class_quality, plot_confusions, plot_recall_by_setting,
                  plot_recall_by_child, plot_human_validation, plot_roc, plot_calibration,
                  plot_escalation_messages, plot_escalation_conversations,
                  plot_early_warning, plot_robustness, plot_agreement, plot_turning_point,
                  plot_empathy):
            made.append(f(report, out_dir, foot))
    made.append(plot_fidelity(fid, out_dir, f"simulator {sim}"))
    print(f"{sum(1 for m in made if m)} panel figure(s) written to {os.path.abspath(out_dir)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
