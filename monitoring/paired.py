"""Uncertainty of a week's metrics, and paired comparison of two models on the same jobs.

Jobs of one user are not independent: one user submits 29.5% of the jobs, and a user's jobs
fail or succeed together. Resampling single jobs would therefore give intervals that are far
too narrow. Here whole users are resampled (a cluster bootstrap): draw as many users as there
are, with replacement, take all jobs of the drawn users, compute the measure, repeat.

For two models the same resampled jobs are scored by both and the *difference* is kept. The
interval of the difference is much narrower than the two separate intervals, because what makes
a week easy or hard hits both models alike. A candidate counts as worse only if the whole
interval of the difference is on the bad side of zero by more than a margin, the smallest
difference that would matter in practice. Without the margin the comparison is too sharp: the
same model retrained on other hardware differs by 0.00001 in AUC, consistently in every
resample, which is "significant" and irrelevant.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

RESAMPLES = 300
LEVEL = 0.95
SEED = 1


def auc(y: np.ndarray, p: np.ndarray) -> float:
    return float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float("nan")


def brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def cost_per_1000(y: np.ndarray, p: np.ndarray, threshold: float, fn_cost: float) -> float:
    flagged = p >= threshold
    return float(1000.0 * (np.sum(flagged & (y == 0)) + fn_cost * np.sum(~flagged & (y == 1))) / len(y))


def user_resamples(groups: np.ndarray, resamples: int = RESAMPLES, seed: int = SEED):
    """Yield row indices of bootstrap samples that draw whole groups (users) with replacement."""
    order = np.argsort(groups, kind="stable")
    _, starts = np.unique(np.asarray(groups)[order], return_index=True)
    blocks = np.split(order, starts[1:])
    rng = np.random.default_rng(seed)
    for _ in range(resamples):
        yield np.concatenate([blocks[i] for i in rng.integers(0, len(blocks), len(blocks))])


def interval(values: list[float], level: float = LEVEL) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    tail = (1 - level) / 2
    return float(np.quantile(values, tail)), float(np.quantile(values, 1 - tail))


def metric_interval(metric, y: np.ndarray, p: np.ndarray, groups: np.ndarray,
                    resamples: int = RESAMPLES, seed: int = SEED) -> dict:
    """Value of metric(y, p) with the interval from resampling users."""
    low, high = interval([metric(y[i], p[i]) for i in user_resamples(groups, resamples, seed)])
    return {"value": metric(y, p), "low": low, "high": high, "users": int(len(np.unique(groups))),
            "resamples": resamples}


def paired_difference(metric_new, metric_old, y: np.ndarray, p_new: np.ndarray, p_old: np.ndarray,
                      groups: np.ndarray, higher_is_better: bool, margin: float = 0.0,
                      resamples: int = RESAMPLES, seed: int = SEED) -> dict:
    """new minus old on the same jobs, with the interval of the difference.

    verdict: "worse" if the whole interval is worse than zero by more than `margin`, "better" if
    it is better by more than `margin`, otherwise "no relevant difference".
    """
    differences = [metric_new(y[i], p_new[i]) - metric_old(y[i], p_old[i])
                   for i in user_resamples(groups, resamples, seed)]
    low, high = interval(differences)
    new, old = metric_new(y, p_new), metric_old(y, p_old)
    good_low, good_high = (low, high) if higher_is_better else (-high, -low)   # as "improvement"
    verdict = "worse" if good_high < -margin else "better" if good_low > margin else "no relevant difference"
    return {"old": old, "new": new, "difference": new - old, "low": low, "high": high, "margin": margin,
            "higher_is_better": higher_is_better, "verdict": verdict,
            "users": int(len(np.unique(groups))), "resamples": resamples}
