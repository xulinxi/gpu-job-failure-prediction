"""Check a running service against the model in this checkout: does it answer what the model predicts?

Usage: python deploy/live_parity.py <base-url> [number of cases, default 10]

tests/fixtures/api_cases.json holds requests with the probability the saved model gives for
them (train.py writes it together with the model). This script sends the first cases to the
service and compares. It is the last check of a deployment: a service that runs another model,
or the right model with different feature code, fails here. Standard library only.
"""

from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

TOLERANCE = 1e-6


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    url = sys.argv[1].rstrip("/") + "/predict"
    count = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    cases = json.loads((Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "api_cases.json").read_text())
    wrong = 0
    for number, case in enumerate(cases["parity"][:count], start=1):
        request = urllib.request.Request(url, data=json.dumps(case["request"]).encode(),
                                         headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(request, timeout=30) as response:
            got = json.load(response)["failure_probability"]
        ok = abs(got - case["expected_probability"]) <= TOLERANCE
        wrong += not ok
        print(f"case {number:2d}: expected {case['expected_probability']:.6f}, service {got:.6f}  {'ok' if ok else 'DIFFERENT'}")
    if wrong:
        print(f"{wrong} of {count} answers differ from the model in this checkout", file=sys.stderr)
        return 1
    print(f"the service answers like the model in this checkout ({count} cases)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
