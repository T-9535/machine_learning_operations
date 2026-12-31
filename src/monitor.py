"""Stage 6: monitoring. Checks whether live data has drifted away from training data.

PSI (Population Stability Index): below 0.1 = stable, 0.1 to 0.25 = watch,
above 0.25 = drift, so retrain.

Usage: python -m src.monitor             (uses requests logged by the web app)
       python -m src.monitor --simulate  (demo: makes up drifted data)
"""
import sys

import numpy as np
import pandas as pd

from src.config import FEATURES, LOG_FILE, REPORTS_DIR

MIN_REQUESTS = 30  # fewer students than this says nothing about drift


def psi(expected, actual, bins=10):
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:  # yes/no feature
        edges = np.array([expected.min(), (expected.min() + expected.max()) / 2, expected.max()])
    edges = edges.astype(float)
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.clip(np.histogram(expected, edges)[0] / len(expected), 1e-4, None)
    a = np.clip(np.histogram(actual, edges)[0] / len(actual), 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))


def check(reference, current):
    return {f: round(psi(reference[f], current[f]), 3) for f in FEATURES}


def main():
    reference = pd.read_csv(REPORTS_DIR / "reference_features.csv")
    if "--simulate" in sys.argv:
        current = reference.sample(1000, replace=True, random_state=1).copy()
        current["cgpa"] -= 1.0
        current["skill_match"] *= 0.5
    elif LOG_FILE.exists():
        current = pd.read_csv(LOG_FILE)
        count = current["request_id"].nunique()
        if count < MIN_REQUESTS:
            print(f"Only {count} requests logged; need {MIN_REQUESTS} to check drift. "
                  "Use --simulate for a demo.")
            return
    else:
        print("No requests logged yet. Use the web app first, or add --simulate.")
        return
    result = check(reference, current)
    for feature, value in result.items():
        status = "DRIFT" if value > 0.25 else "watch" if value > 0.1 else "ok"
        print(f"{feature:18s} PSI = {value:7.3f}  {status}")
    if max(result.values()) > 0.25:
        print("\nDrift found: collect new labelled data and run: python pipeline.py")


if __name__ == "__main__":
    main()
