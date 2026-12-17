"""Pipeline package — orchestration that touches models and the filesystem.

``pipeline.runner`` runs the detectors over conversations, computes the metric
blocks for each prompt variant, and writes results per (model, judge). It is
the only place that imports ``detection``; metrics themselves live in
``analysis.metrics`` and the results layout in ``analysis.results_io``.
"""
from .runner import run_benchmark  # noqa: F401

__all__ = ["run_benchmark"]
