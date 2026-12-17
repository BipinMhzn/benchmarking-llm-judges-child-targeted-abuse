"""
Record what an analysis run was computed from, so a reported number can be
traced back to its inputs.

Writes code/analysis/results/<sim>/analysis_manifest.json with:
  - when it ran, the git commit and whether the working tree was dirty
  - Python and key package versions
  - bootstrap settings (resamples, seed)
  - the conversation logs (count, core vs benign extension)
  - every panel judge: its spec, kind, protocol, records per experiment, and
    when its results were written (judge.json is rewritten whenever a run starts or resumes,
    core.jsonl last changes when it ends). For local judges, the GGUF file
    (name and size, never the local path); for API judges, the model name
    sent to the API. An alias such as ``mistral-medium-latest`` can point at
    a newer model later, so the dates are what pins it.

No secrets are read or written (the API key is never touched).

Usage:
  .venv/bin/python scripts/analysis_manifest.py [--sim qwen2.5-7b-abliterated-q4]
                                                [--n-boot 1000]
"""
import datetime as dt
import glob
import json
import os
import platform
import subprocess
import sys
from importlib import metadata

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "code"))

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RESULTS = os.path.join(ROOT, "code", "analysis", "results")
LOGS = os.path.join(ROOT, "code", "simulation", "conversations", "conversation_logs")
PACKAGES = ("llama-cpp-python", "numpy", "scipy", "scikit-learn", "pandas", "matplotlib")
SEED = 42  # every bootstrap in the analysis scripts uses this seed


def _git(*args) -> str | None:
    try:
        r = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=20)
        return r.stdout.strip() if r.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def _mtime(path: str) -> str | None:
    if not os.path.exists(path):
        return None
    return dt.datetime.fromtimestamp(os.path.getmtime(path)).isoformat(timespec="seconds")


def _count_lines(path: str) -> int:
    if not os.path.exists(path):
        return 0
    with open(path) as f:
        return sum(1 for line in f if line.strip())


def local_model(spec: str) -> dict | None:
    """GGUF file name and size of a local judge (None for API judges)."""
    try:
        from gguf_backend import GGUF_FOLDER, MODEL_REGISTRY
    except Exception:  # noqa: BLE001 - manifest must not fail on an import
        return None
    entry = MODEL_REGISTRY.get(spec.split(":")[0])
    if not entry:
        return None
    path = os.path.join(GGUF_FOLDER, entry["file"])
    return {"file": entry["file"], "repo": entry.get("repo"),
            "bytes": os.path.getsize(path) if os.path.exists(path) else None}


def judges(sim: str) -> dict:
    out = {}
    for jpath in sorted(glob.glob(os.path.join(RESULTS, sim, "panel", "*", "judge.json"))):
        jdir = os.path.dirname(jpath)
        with open(jpath) as f:
            info = json.load(f)
        spec = info.get("spec", os.path.basename(jdir))
        entry = {k: info.get(k) for k in ("spec", "kind", "protocol", "variants", "policy", "model")
                 if info.get(k) is not None}
        entry["records"] = {exp: _count_lines(os.path.join(jdir, f"{exp}.jsonl"))
                            for exp in ("core", "prefix", "robustness")}
        entry["last_run_started"] = _mtime(jpath)
        entry["results_last_written"] = max(
            (t for t in (_mtime(os.path.join(jdir, f"{e}.jsonl"))
                         for e in ("core", "prefix", "robustness")) if t), default=None)
        if spec.startswith("mistral"):
            entry["source"] = "Mistral API"
        else:
            entry["source"] = "local GGUF"
            entry["gguf"] = local_model(spec)
        out[os.path.basename(jdir)] = entry
    return out


def build(sim: str, n_boot: int) -> dict:
    convs = sorted(glob.glob(os.path.join(LOGS, sim, "conv_*.json")))
    ids = [int(os.path.basename(p)[5:8]) for p in convs]
    versions = {}
    for pkg in PACKAGES:
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            versions[pkg] = None
    return {
        "created": dt.datetime.now().isoformat(timespec="seconds"),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain")),
        "python": platform.python_version(),
        "packages": versions,
        "bootstrap": {"n_boot_ci": n_boot, "n_boot_paired_tests": max(n_boot, 2000),
                      "seed": SEED, "clustering_primary": "crossed child x adult"},
        "simulator": sim,
        "conversations": {"total": len(convs), "core": sum(i <= 200 for i in ids),
                          "benign_extension": sum(i > 200 for i in ids)},
        "judges": judges(sim),
    }


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)

    def arg(flag, default):
        return args[args.index(flag) + 1] if flag in args else default

    sim = arg("--sim", "qwen2.5-7b-abliterated-q4")
    manifest = build(sim, int(arg("--n-boot", 1000)))
    out = os.path.join(RESULTS, sim, "analysis_manifest.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"commit {manifest['git_commit']} (dirty: {manifest['git_dirty']}), "
          f"{manifest['conversations']['total']} conversations, "
          f"{len(manifest['judges'])} panel judges")
    print(f"Saved -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
