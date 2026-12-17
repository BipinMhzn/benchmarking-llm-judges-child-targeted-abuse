"""
Draw the system architecture diagram (PNG) for the report and slides.

No data is read: the diagram describes the pipeline as it is built —
generation, detection, evaluation. Update the labels here when the
pipeline changes.

Style follows a plain report figure: white rectangles with black outlines,
grey fill only for data (corpus, labels), one serif font, one left-to-right
flow, short labels. Details belong in the figure caption, not in the boxes.
The figure is drawn at the report's text width (7 in), so font sizes here
are the printed sizes.

Usage:
    .venv/bin/python scripts/make_architecture.py [--out-dir DIR]

Writes architecture.png into code/analysis/visualizations/ (PNG only).
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

DEFAULT_OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "code",
                               "analysis", "visualizations")

WIDTH, HEIGHT = 7.0, 2.92       # inches; drawing units are inches
INK = "black"
DATA_FILL = "#e6e6e6"           # data and labels; processes stay white
FRAME = "#8c8c8c"
ARROW_LW = 1.1                 # arrows stay visible when the page is printed
TITLE_PT, TEXT_PT, NOTE_PT = 8.5, 7.5, 7


def box(ax, x, y, w, h, title, lines=(), data=False, align="center"):
    """Rectangle with a bold title line and optional plain lines below it."""
    ax.add_patch(Rectangle((x, y), w, h, fc=DATA_FILL if data else "white",
                           ec=INK, lw=0.8, zorder=2))
    text = [title, *lines]
    step = 0.135
    top = y + h / 2 + step * (len(text) - 1) / 2
    for k, line in enumerate(text):
        if align == "left" and k > 0:
            ax.text(x + 0.09, top - k * step, line, ha="left", va="center",
                    fontsize=TEXT_PT, zorder=3)
        else:
            ax.text(x + w / 2, top - k * step, line, ha="center", va="center",
                    fontsize=TITLE_PT if k == 0 else TEXT_PT,
                    fontweight="bold" if k == 0 else "normal", zorder=3)


def arrow(ax, pts, label=None, label_at=None, ls="-"):
    """Orthogonal poly-line through pts, arrow head on the last point."""
    xs, ys = zip(*pts)
    if len(pts) > 2:
        ax.plot(xs[:-1], ys[:-1], color=INK, lw=ARROW_LW, ls=ls, zorder=1,
                solid_joinstyle="miter")
    ax.annotate("", xy=pts[-1], xytext=pts[-2], zorder=4,
                arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.25",
                                color=INK, lw=ARROW_LW, ls=ls, shrinkA=0,
                                shrinkB=0, mutation_scale=12))
    if label:
        lx, ly = label_at
        ax.text(lx, ly, label, ha="center", va="bottom", fontsize=NOTE_PT,
                style="italic", zorder=3)


def frame(ax, x, y, w, h, title):
    """Dashed group frame with its name inside the top-left corner."""
    ax.add_patch(Rectangle((x, y), w, h, fc="none", ec=FRAME, lw=0.7,
                           ls=(0, (3, 2)), zorder=0))
    ax.text(x + 0.07, y + h - 0.06, title, ha="left", va="top",
            fontsize=TITLE_PT, fontweight="bold")


def draw(out_dir: str = DEFAULT_OUT_DIR) -> str:
    plt.rcParams["font.family"] = ["Times New Roman", "Times", "STIXGeneral",
                                   "DejaVu Serif"]
    fig = plt.figure(figsize=(WIDTH, HEIGHT))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, WIDTH)
    ax.set_ylim(0, HEIGHT)
    ax.axis("off")

    mid = 1.42                  # y of the main flow line

    # ---------------- Generation ----------------
    frame(ax, 0.05, 0.05, 3.5, 2.57, "Generation")
    iw, ih, ix = 1.04, 0.5, 0.11
    inputs = [("Profiles", ["20 children, 12 adults"]),
              ("Escalation script", ["stages 0–5 → 3 labels"]),
              ("Scenarios", ["5 chat settings"])]
    for k, (t, lines) in enumerate(inputs):
        y = 1.82 - k * 0.62
        box(ax, ix, y, iw, ih, t, lines)
        arrow(ax, [(ix + iw, y + ih / 2), (1.23, y + ih / 2), (1.23, mid),
                   (1.33, mid)] if k != 1 else [(ix + iw, mid), (1.33, mid)])

    box(ax, 1.33, mid - 0.4, 0.83, 0.8, "Simulator",
        ["child agent and", "adult agent", "(Qwen2.5-7B)"])
    arrow(ax, [(2.16, mid), (2.3, mid)])

    box(ax, 2.3, mid - 0.4, 1.15, 0.8, "Corpus",
        ["240 conversations", "12 adults × 20 children", "label per message"],
        data=True)
    box(ax, 2.3, 0.15, 1.15, 0.55, "Human labels",
        ["60 conversations,", "two annotators each"], data=True)
    arrow(ax, [(2.875, mid - 0.4), (2.875, 0.7)])

    # ---------------- Detection ----------------
    frame(ax, 3.68, 0.05, 1.4, 2.57, "Detection")
    dx, dw, dh = 3.88, 1.17, 0.42
    detectors = [("Keyword baseline", ["word and phrase lists"]),
                 ("General LLM judges", ["5 models, 3 labels"]),
                 ("Safety classifiers", ["4 configurations"])]
    for k, (t, lines) in enumerate(detectors):
        box(ax, dx, 1.88 - k * 0.5, dw, dh, t, lines)
    ax.text(dx + dw / 2, 0.66, "inputs: messages, transcripts,\nprefixes, reworded messages",
            ha="center", va="center", fontsize=NOTE_PT, style="italic",
            linespacing=1.3)
    spine = dx - 0.14
    centres = [1.88 - k * 0.5 + dh / 2 for k in range(3)]
    ax.plot([spine, spine], [centres[-1], centres[0]], color=INK, lw=ARROW_LW,
            zorder=1)
    arrow(ax, [(3.45, mid), (spine, mid)])
    for yc in centres:
        arrow(ax, [(spine, yc), (dx, yc)])

    # ---------------- Evaluation ----------------
    frame(ax, 5.5, 0.05, 1.45, 2.57, "Evaluation")
    ex, ew = 5.57, 1.32
    box(ax, ex, 0.55, ew, 1.62, "Compare with labels",
        ["F1, ROC-AUC, calibration", "paired bootstrap tests",
         "agreement with humans", "recall by subgroup",
         "turning point, early warning", "robustness to rewording"],
        align="left")
    arrow(ax, [(dx + dw, mid), (ex, mid)], "predictions",
          ((dx + dw + ex) / 2, mid + 0.03))
    # scripted labels: corpus top -> evaluation top
    arrow(ax, [(2.875, mid + 0.4), (2.875, 2.74), (ex + ew / 2, 2.74),
               (ex + ew / 2, 2.17)], "scripted labels", (4.35, 2.76))
    # human labels: annotation box -> evaluation bottom
    arrow(ax, [(3.45, 0.3), (ex + ew / 2, 0.3), (ex + ew / 2, 0.55)],
          "human labels", (4.35, 0.32))

    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "architecture.png")
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)
    return out


def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    out_dir = args[args.index("--out-dir") + 1] if "--out-dir" in args else DEFAULT_OUT_DIR
    print(f"saved: {draw(out_dir)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
