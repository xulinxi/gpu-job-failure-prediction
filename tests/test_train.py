"""Tests for train.cross_validate, train.expected_cost and train.choose_threshold. No trace data needed.

Not covered here: train.main(), that is the final fit on weeks 0-5, the hold-out on weeks 6-7 and the call
that takes the threshold from the out-of-fold predictions.
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

import features as F
import train


def test_expected_cost_counts_false_alarms_and_missed_failures():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.105, 0.6, 0.405, 0.9])
    # threshold 0.5 flags jobs 2 and 4: one false alarm, one missed failure
    assert train.expected_cost(y, p, 0.5, fn_cost=5.0) == (1 + 5 * 1) / 4 * 1000
    assert train.expected_cost(y, p, 0.5, fn_cost=1.0) == (1 + 1) / 4 * 1000
    assert train.expected_cost(y, p, 0.02, fn_cost=5.0) == 2 / 4 * 1000      # everything flagged
    assert train.expected_cost(y, p, 0.95, fn_cost=5.0) == 5 * 2 / 4 * 1000  # nothing flagged


def test_threshold_follows_the_cost_of_a_missed_failure():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.105, 0.6, 0.405, 0.9])
    # catch both failures, accept one false alarm: every threshold in (0.105, 0.405] costs the same, the lowest is taken
    assert train.choose_threshold(y, p, fn_cost=5.0) == 0.11
    # no false alarm, accept one missed failure: thresholds in (0.6, 0.9]; 0.6 itself still flags the job with p = 0.6
    assert train.choose_threshold(y, p, fn_cost=0.2) == 0.61
    assert train.THRESHOLD_GRID[0] == 0.02 and train.THRESHOLD_GRID[-1] == 0.98 and len(train.THRESHOLD_GRID) == 97
    assert train.FN_COST == 5.0


def test_cross_validation_is_an_expanding_window_and_keeps_rows_labels_and_predictions_together(monkeypatch):
    folds = []

    class Recorder:
        def fit(self, X, y):
            assert list(y) == list(X["label"])                    # every training row comes with its own label
            self.train_weeks = set(X["week"])
            return self

        def predict_proba(self, X):
            folds.append((self.train_weeks, set(X["week"])))
            return np.column_stack([1 - X["score"], X["score"]])

    monkeypatch.setattr(train, "make_model", Recorder)
    rng = np.random.default_rng(0)
    week = np.repeat(np.arange(8), 40)
    X = pd.DataFrame({"week": week, "score": rng.random(len(week))})
    y = (rng.random(len(week)) < X["score"]).astype(int).to_numpy()
    X["label"] = y

    scores, oof_y, oof_p = train.cross_validate(X, y, week)

    weeks = list(F.CV_VALIDATION_WEEKS)
    assert [validation for _, validation in folds] == [{k} for k in weeks]
    assert [train_weeks for train_weeks, _ in folds] == [set(range(k)) for k in weeks]     # all earlier weeks
    assert not any(train_weeks & set(F.TEST_WEEKS) for train_weeks, _ in folds)
    in_cv = np.isin(week, weeks)
    assert list(oof_y) == list(y[in_cv]) and list(oof_p) == list(X.loc[in_cv, "score"])   # same rows, same order
    assert list(scores["validation_week"]) == weeks and list(scores["jobs"]) == [40] * len(weeks)
    for column, metric in (("auc", roc_auc_score), ("ap", average_precision_score)):
        expected = [metric(y[week == k], X.loc[week == k, "score"]) for k in weeks]
        assert list(scores[column]) == pytest.approx(expected), column
    assert min(F.TEST_WEEKS) > max(F.CV_VALIDATION_WEEKS)
