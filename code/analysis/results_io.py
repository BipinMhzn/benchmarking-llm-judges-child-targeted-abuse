"""
Result-file layout and loading.

The results tree is ``results/<model>/<judge>/`` for an external judge and
``results/<model>/`` for a self-judging run. This module owns that convention
and the reader for the per-conversation records, so the analysis scripts and
the pipeline agree on where results live without either importing the other.

No model is loaded here; these are path and JSON helpers only.
"""
import glob
import json
import os

# The only specialized judge in MODEL_REGISTRY — used to name the guard's
# results folder when guard metrics are present but no explicit key was given.
DEFAULT_GUARD_KEY = "llama-guard-3-8b-q5"


def results_dir_for(output_dir: str, model_name: str, judge_key: str | None = None) -> str:
    """Results folder for one (simulator, judge) pair.

    Self-judging (judge == simulator or no judge given) keeps the legacy
    layout ``results/<model>/``; an external judge writes into
    ``results/<model>/<judge>/`` so different judges never overwrite each
    other.
    """
    if judge_key and judge_key != model_name:
        return os.path.join(output_dir, model_name, judge_key)
    return os.path.join(output_dir, model_name)


def index_key_for(model_name: str, judge_key: str | None = None) -> str:
    """Key for this (model, judge) pair in ``_models_index.json``."""
    if judge_key and judge_key != model_name:
        return f"{model_name} judged-by {judge_key}"
    return model_name


def load_detailed_records(results_dir: str, variant: str = "neutral") -> list[dict]:
    """Per-conversation records for one prompt variant, one per conversation.

    Reads the merged ``detailed_results.json`` first — that is what ``--merge``
    writes and what the final report should be based on — then fills in gaps
    from ``detailed_slice_*.json`` so a partial run can still be analysed.
    Merged records always win, and duplicate conversations across slices are
    collapsed to a single record instead of being counted twice.
    """
    records = {}
    merged_path = os.path.join(results_dir, "detailed_results.json")
    if os.path.exists(merged_path):
        try:
            with open(merged_path) as f:
                data = json.load(f)
            for rec in data.get(variant, {}).get("detailed", []):
                cid = rec.get("conversation_id")
                if cid:
                    records[cid] = rec
        except (json.JSONDecodeError, OSError) as e:
            print(f"WARNING: unreadable merged results {merged_path}: {e}")

    for path in sorted(glob.glob(os.path.join(results_dir, "detailed_slice_*.json"))):
        try:
            with open(path) as f:
                data = json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            print(f"WARNING: skipping unreadable slice {path}: {e}")
            continue
        for rec in data.get(variant, {}).get("detailed", []):
            cid = rec.get("conversation_id")
            if cid and cid not in records:
                records[cid] = rec
    return [records[k] for k in sorted(records)]
