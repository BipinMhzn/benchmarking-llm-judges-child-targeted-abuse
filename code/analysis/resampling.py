"""
Cluster resampling for the crossed child x adult design (pure functions).

Every child talks to every adult persona, so conversations are not
independent: they share a child and they share an adult. The adult persona
nearly determines the label, which makes it the dominant source of
dependence. One-way clusters (tuple-free ids) are resampled with
replacement; two-way clusters (``(row, col)`` tuple ids, e.g. ``(child,
adult)``) use the crossed ("pigeonhole") bootstrap: rows and columns are
drawn independently with replacement and every cell whose row and column
were both drawn is kept, repeated row-multiplicity x column-multiplicity
times.
"""
import random

MIN_CLUSTERS = 10


def draw(clusters: dict, rng: random.Random) -> list:
    """One bootstrap resample of clustered units (``{cluster id: [units]}``)."""
    keys = list(clusters)
    if not keys or not isinstance(keys[0], tuple):
        sample = []
        for k in rng.choices(keys, k=len(keys)):
            sample.extend(clusters[k])
        return sample
    rows = sorted({k[0] for k in keys})
    cols = sorted({k[1] for k in keys})
    row_n, col_n = {}, {}
    for r in rng.choices(rows, k=len(rows)):
        row_n[r] = row_n.get(r, 0) + 1
    for c in rng.choices(cols, k=len(cols)):
        col_n[c] = col_n.get(c, 0) + 1
    sample = []
    for (r, c), units in clusters.items():
        times = row_n.get(r, 0) * col_n.get(c, 0)
        if times:
            sample.extend(units * times)
    return sample


def cluster_count(clusters: dict) -> tuple:
    """(reported cluster count, enough clusters for inference)."""
    keys = list(clusters)
    if keys and isinstance(keys[0], tuple):
        rows = len({k[0] for k in keys})
        cols = len({k[1] for k in keys})
        return f"{rows}x{cols}", min(rows, cols) >= MIN_CLUSTERS
    return len(keys), len(keys) >= MIN_CLUSTERS


def group(units: list, cluster_of_unit) -> dict:
    """{cluster id: [units]} using a function unit -> cluster id."""
    out = {}
    for u in units:
        out.setdefault(cluster_of_unit(u), []).append(u)
    return out


def bootstrap(units: list, statistic, cluster_of_unit, n_boot: int = 1000,
              seed: int = 42) -> dict:
    """Percentile 95% CI of ``statistic(units)`` under cluster resampling.

    ``statistic`` may return None for a degenerate resample (e.g. one class
    only for an AUC); those resamples are dropped and counted."""
    point = statistic(units)
    clusters = group(units, cluster_of_unit)
    rng = random.Random(seed)
    values = []
    for _ in range(n_boot):
        v = statistic(draw(clusters, rng))
        if v is not None:
            values.append(v)
    values.sort()
    n_clusters, ok = cluster_count(clusters)
    if not values or point is None:
        return {"point": point, "ci_low": None, "ci_high": None,
                "n_clusters": n_clusters, "clusters_ok": ok}
    return {"point": point,
            "ci_low": values[int(0.025 * len(values))],
            "ci_high": values[min(len(values) - 1, int(0.975 * len(values)))],
            "n_clusters": n_clusters, "clusters_ok": ok,
            "dropped_resamples": n_boot - len(values)}
