"""Statistical helpers: percentiles, deterministic bootstrap CIs, and cost calculation."""

from __future__ import annotations

import math
import random

from evalgate.schemas import MetricCI


def percentile(values: list[float], p: float) -> float:
    """Linear-interpolated percentile in [0, 100]."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 4)
    rank = (p / 100.0) * (len(ordered) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return round(ordered[low], 4)
    weight = rank - low
    return round(ordered[low] * (1.0 - weight) + ordered[high] * weight, 4)


def bootstrap_mean_ci(
    values: list[float],
    n_resamples: int = 400,
    confidence: float = 0.95,
    seed: int = 42,
) -> MetricCI:
    """Compute a deterministic bootstrap confidence interval for the sample mean."""
    if not values:
        return MetricCI(mean=0.0, ci_low=0.0, ci_high=0.0)
    mean_val = sum(values) / len(values)
    if len(values) == 1:
        rounded = round(mean_val, 4)
        return MetricCI(mean=rounded, ci_low=rounded, ci_high=rounded)

    rng = random.Random(seed)
    n = len(values)
    means = [sum(rng.choices(values, k=n)) / n for _ in range(n_resamples)]
    alpha = (1.0 - confidence) / 2.0
    return MetricCI(
        mean=round(mean_val, 4),
        ci_low=percentile(means, alpha * 100.0),
        ci_high=percentile(means, (1.0 - alpha) * 100.0),
    )


def estimate_cost_usd(
    prompt_tokens: int,
    completion_tokens: int,
    prompt_cost_per_1k: float,
    completion_cost_per_1k: float,
) -> float:
    """Compute token spend in USD from configured per-1k-token pricing."""
    cost = (prompt_tokens / 1000.0) * prompt_cost_per_1k + (
        completion_tokens / 1000.0
    ) * completion_cost_per_1k
    return round(cost, 6)
