"""
Run every analysis step from the finished results, in order. No model is
loaded: everything reads the tracked result files and the conversation logs,
so this reruns from a clone.

  1. score_annotations       human conversation labels (kappa, consensus)
  2. score_human_subset      judges vs human consensus on the 60 conversations
  3. significance_tests      crossed child x adult (primary), then adult,
                             child and conversation clustering
  4. fairness_report         per-group recall, min group size 5
  5. simulator_fidelity      simulator agents as agents
  6. panel_report            judge panel, all conversations and core only:
                             per-judge metrics, paired judge-vs-reference tests
                             (Holm), rank stability, every judge vs the human
                             consensus labels, parse failures / label mass
  7. export_panel_csv        the panel as CSV: panel_metrics.csv (one row per
                             judge x level) and, per judge, predictions.csv
                             (per conversation) and messages.csv (per message)
  8. make_panel_figures      every figure: all judges on the same units,
                             empathy, fidelity (make_figures.py, the original
                             two-judge set, is no longer part of the run)
  9. findings_summary        findings_summary.md
 10. analysis_manifest       what the run was computed from (commit, package
                             versions, bootstrap settings, judge files and
                             run dates) -> results/<sim>/analysis_manifest.json

A step that fails is reported and the rest still run; the exit code is the
number of failed steps.

Usage:
  .venv/bin/python scripts/run_analysis.py [--sim qwen2.5-7b-abliterated-q4]
                                           [--n-boot 1000]
"""
import os
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PY = sys.executable


def main():
    args = sys.argv[1:]
    sim = args[args.index("--sim") + 1] if "--sim" in args else "qwen2.5-7b-abliterated-q4"
    n_boot = args[args.index("--n-boot") + 1] if "--n-boot" in args else "1000"
    panel_dir = os.path.join(ROOT, "code", "analysis", "results", sim, "panel")

    steps = [
        ["score_annotations.py"],
        ["score_human_subset.py", "--model", sim],
    ]
    for cluster in ("child_adult", "adult", "child", "conversation"):
        steps.append(["significance_tests.py", "--model", sim, "--cluster", cluster,
                      "--n-boot", n_boot])
    steps += [
        ["fairness_report.py", "--model", sim, "--min-n", "5"],
        ["simulator_fidelity.py", "--sim", sim],
    ]
    if os.path.isdir(panel_dir):
        steps += [["panel_report.py", "--sim", sim, "--n-boot", n_boot],
                  ["panel_report.py", "--sim", sim, "--n-boot", n_boot, "--core-only"],
                  ["export_panel_csv.py", "--sim", sim]]
    steps += [
        ["make_panel_figures.py", "--sim", sim],
        ["findings_summary.py", "--model", sim],
        ["analysis_manifest.py", "--sim", sim, "--n-boot", n_boot],
    ]

    failed = []
    for i, step in enumerate(steps, start=1):
        print(f"\n=== [{i}/{len(steps)}] {' '.join(step)}", flush=True)
        r = subprocess.run([PY, "-u", os.path.join(ROOT, "scripts", step[0]), *step[1:]],
                           cwd=ROOT)
        if r.returncode != 0:
            failed.append(" ".join(step))
            print(f"!!! step failed (exit {r.returncode})", flush=True)
    print("\n=== analysis done" + (f"; FAILED: {failed}" if failed else ", all steps OK"))
    return len(failed)


if __name__ == "__main__":
    sys.exit(main())
