"""Statistical part of the release gate: is the candidate worse than the deployed model on the same jobs?

    uv run python monitoring/paired_gate.py --candidate candidate/model.bin --output candidate/paired_gate.json

Both models score the jobs of the normal test week. For ROC AUC, Brier score and cost per
1,000 jobs (each model at its own threshold) the difference candidate minus deployed is
computed with an interval from resampling users (monitoring/paired.py). The candidate is
blocked only if, for one of the three measures, the whole interval is worse than zero by more
than a small margin (AUC 0.002, Brier 0.001, cost 2 per 1,000 jobs).

Why not a fixed tolerance: the AUC of this one week has a 95% interval of roughly +-0.04 when
users are resampled, so a tolerance of 0.01 on two separately computed numbers is inside the
noise. The difference on the same jobs is a far sharper instrument.

What stays imperfect: the trace has eight weeks, so the week the gate looks at is also a week
the README reports as test result. A production system would judge on the newest labelled
week, which no reported number depends on; monitoring/replay.py does exactly that.

Exit code 1 when the candidate is blocked. Needs the raw trace.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from functools import partial
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import features as F  # noqa: E402
from monitoring import paired as P  # noqa: E402

GATE_WEEK = 7          # the normal test week
# Smallest differences that would matter; anything inside is "no relevant difference".
MARGIN = {"auc": 0.002, "brier": 0.001, "cost_per_1000": 2.0}


def compare_models(new: dict, old: dict, X, y: np.ndarray, users: np.ndarray, resamples: int = P.RESAMPLES) -> dict:
    """new and old are model files as train.py writes them (pipeline, threshold, metadata)."""
    p_new, p_old = (m["pipeline"].predict_proba(X)[:, 1] for m in (new, old))
    cost = lambda m: partial(P.cost_per_1000, threshold=m["threshold"], fn_cost=m["metadata"]["fn_cost"])  # noqa: E731
    measures = {
        "auc": P.paired_difference(P.auc, P.auc, y, p_new, p_old, users, True, MARGIN["auc"], resamples),
        "brier": P.paired_difference(P.brier, P.brier, y, p_new, p_old, users, False, MARGIN["brier"], resamples),
        "cost_per_1000": P.paired_difference(cost(new), cost(old), y, p_new, p_old, users, False, MARGIN["cost_per_1000"], resamples),
    }
    worse = sorted(name for name, m in measures.items() if m["verdict"] == "worse")
    return {"week": GATE_WEEK, "jobs": int(len(y)), "measures": measures, "worse_on": worse, "passed": not worse}


def to_markdown(result: dict) -> str:
    lines = [f"## Paired comparison on week {result['week']} ({result['jobs']:,} jobs, users resampled)", "",
             "| Measure | Deployed | Candidate | Difference | 95% interval of the difference | Verdict |", "|---|---|---|---|---|---|"]
    for name, m in result["measures"].items():
        digits = 1 if name == "cost_per_1000" else 4
        lines.append(f"| {name} | {m['old']:.{digits}f} | {m['new']:.{digits}f} | {m['difference']:+.{digits}f} | "
                     f"{m['low']:+.{digits}f} to {m['high']:+.{digits}f} | {m['verdict']} |")
    lines += ["", "Paired gate: " + ("**passed**" if result["passed"] else "**BLOCKED** (worse on " + ", ".join(result["worse_on"]) + ")")]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--candidate", required=True, help="model file of the newly trained model")
    parser.add_argument("--baseline", default=str(ROOT / "model" / "model.bin"), help="model file of the deployed model")
    parser.add_argument("--data-dir", default=str(ROOT / "data" / "raw"))
    parser.add_argument("--output", help="write the result to this JSON file")
    args = parser.parse_args()

    models = []
    for path in (args.candidate, args.baseline):
        with open(path, "rb") as f_in:
            models.append(pickle.load(f_in))
    jobs = F.build_job_table(F.load_raw(args.data_dir))
    rows = F.modelling_rows(F.add_calendar(F.add_history_features(jobs, jobs)))
    rows = rows[rows["week"] == GATE_WEEK]
    result = compare_models(models[0], models[1], F.make_feature_frame(rows), rows["failed"].to_numpy().astype(int),
                            rows["user"].to_numpy())
    print(to_markdown(result))
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
