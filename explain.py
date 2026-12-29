"""Explain one prediction of the saved logistic regression, feature by feature.

The model is linear in its transformed inputs, so its answer can be split exactly:

    log-odds of failure = base + sum of one contribution per feature

* A numeric feature is log-transformed where training did so and then standardised, so its
  transformed value is 0 for a job that is average on the training weeks. Its contribution is
  coefficient x transformed value: how far this job's value moves the log-odds away from an
  average job. This is what SHAP's linear explainer gives for a numeric feature when the
  features are treated as independent.
* A categorical feature (roles, gpu_type_spec, workload) contributes the coefficient of its
  category. A category that was rare in training, or that the model has never seen, is scored
  as the shared "infrequent" category where the encoder has one, and contributes 0 otherwise.
  The reference point of these three features is "no category at all", not "average job", so
  their numbers are an exact split of the model's own sum but not SHAP values.
* base is the model's intercept: the log-odds for a job with average numeric features before
  any category is added.

Nothing here is fitted or approximated, and no extra package is needed: the values come from
the coefficients stored in model/model.bin. The contributions describe the model, not the
world: a large contribution means the model leans on that feature, not that the feature causes
failures.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

# What each feature means, for people who read an explanation.
FEATURE_LABELS = {
    "n_tasks": "Number of task roles in the job",
    "n_inst": "Total number of instances",
    "cpu_req": "Total CPU requested",
    "mem_req": "Total memory requested",
    "gpu_req": "Total GPU requested",
    "max_plan_cpu": "Largest CPU request of one instance",
    "max_plan_mem": "Largest memory request of one instance",
    "max_plan_gpu": "Largest GPU request of one instance",
    "uses_gpu": "Job asks for a GPU",
    "frac_gpu": "Job asks for a shared (fractional) GPU",
    "user_sub_1h": "User: jobs submitted in the last hour",
    "user_sub_1d": "User: jobs submitted in the last day",
    "user_sub_7d": "User: jobs submitted in the last 7 days",
    "user_known_1d": "User: jobs with a known outcome, last day",
    "user_fail_rate_1d": "User: failure rate, last day",
    "user_known_7d": "User: jobs with a known outcome, last 7 days",
    "user_fail_rate_7d": "User: failure rate, last 7 days",
    "user_last_failed": "User: most recent known job failed",
    "user_hours_since_known": "User: hours since the last known outcome",
    "group_sub_7d": "Job group: jobs submitted in the last 7 days",
    "group_known_7d": "Job group: jobs with a known outcome, last 7 days",
    "group_fail_rate_7d": "Job group: failure rate, last 7 days",
    "group_last_failed": "Job group: most recent known job failed",
    "group_hours_since_known": "Job group: hours since the last known outcome",
    "roles": "Combination of task roles",
    "gpu_type_spec": "GPU model asked for",
    "workload": "Workload tag",
}


def contributions(pipeline: Pipeline, X: pd.DataFrame) -> tuple[float, list[dict]]:
    """Split the log-odds of the single row ``X`` into the intercept and one part per feature.

    Returns (base, parts). Each part has the feature name, its label, the value the job has and
    its contribution in log-odds; parts are sorted by the size of the contribution, largest
    first. base + the sum of all contributions equals the log-odds the pipeline predicts.
    """
    if len(X) != 1:
        raise ValueError("contributions() explains exactly one job")
    preprocessor, model = pipeline.steps[0][1], pipeline.steps[-1][1]
    transformed = np.asarray(preprocessor.transform(X), dtype=float)[0]
    weighted = transformed * model.coef_[0]

    parts = []
    for name, _, columns in preprocessor.transformers_:
        if name == "remainder":
            continue
        block = weighted[preprocessor.output_indices_[name]]
        if name == "cat":  # one-hot columns: add the columns of each feature back together
            encoder = preprocessor.named_transformers_["cat"]
            widths = [len(names) for names in _encoded_names(encoder, columns)]
            edges = np.cumsum([0, *widths])
            values = [float(block[start:stop].sum()) for start, stop in zip(edges[:-1], edges[1:])]
        else:  # numeric: one transformed column per feature
            values = [float(v) for v in block]
        for column, value in zip(columns, values):
            raw = X.iloc[0][column]
            parts.append({
                "feature": column,
                "label": FEATURE_LABELS.get(column, column),
                "value": raw if isinstance(raw, str) else round(float(raw), 6),
                "contribution": round(value, 6),
            })
    parts.sort(key=lambda part: abs(part["contribution"]), reverse=True)
    return float(model.intercept_[0]), parts


def _encoded_names(encoder, columns: list[str]) -> list[list[str]]:
    """The one-hot output columns of each categorical feature, in output order."""
    names = list(encoder.get_feature_names_out(columns))
    grouped, position = [], 0
    for index, _ in enumerate(columns):
        infrequent = encoder.infrequent_categories_[index]
        kept = len(encoder.categories_[index]) - (len(infrequent) if infrequent is not None else 0)
        width = kept + (1 if infrequent is not None else 0)
        grouped.append(names[position:position + width])
        position += width
    if position != len(names):
        raise RuntimeError("the one-hot columns do not add up to the encoder's output")
    return grouped
