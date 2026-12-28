"""Assess the approved base model on calibration-development data only.

Uses ten approximately equal-size groups sorted by base predicted probability.
No calibration adjustment is fitted and no development-evaluation or test
records are loaded by this script.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

SPLITS = Path("readmission_splits")
CANDIDATE = Path("scaling_experiment.json")
OUTPUT = Path("calibration_assessment.json")
FEATURES = [
    "age_midpoint", "number_inpatient", "number_emergency",
    "time_in_hospital", "num_medications", "number_diagnoses",
]


def load_partition(name):
    """Validate approved feature/label format; fail on unexpected missing data."""
    if name not in {"training", "calibration_fit", "development_evaluation"}:
        raise ValueError("Locked test set cannot be loaded by this helper.")
    path = SPLITS / f"{name}.csv"
    manifest = json.loads((SPLITS / "split_manifest.json").read_text())
    assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest["partitions"][name]["sha256"]
    d = pd.read_csv(path, usecols=["age", *FEATURES[1:], "readmitted"])
    assert len(d) == manifest["partitions"][name]["rows"]
    assert not (d.isna() | d.eq("?")).any().any(), "Unexpected missing values; stop and review"
    assert set(d["readmitted"]) <= {"<30", ">30", "NO"}
    allowed_age = {f"[{a}-{a+10})": a+5 for a in range(0, 100, 10)}
    assert set(d["age"]) <= allowed_age.keys()
    d["age_midpoint"] = d["age"].map(allowed_age)
    x = d[FEATURES].to_numpy(dtype=float)
    assert np.isfinite(x).all()
    y = d.readmitted.eq("<30").to_numpy(dtype=float)
    return np.column_stack((np.ones(len(x)), x)), y


def sigmoid(z):
    return np.exp(-np.logaddexp(0, -z))


def score(logits, y):
    return float((-np.logaddexp(0, (1-2*y)*logits)).sum()/np.log(10))


def evaluate(logits, y, group_order=None):
    """Equal-count groups; for candidate comparisons, supply the same ordering."""
    p = sigmoid(logits)
    if group_order is None:
        group_order = np.argsort(p, kind="stable")
    groups = []
    for i, idx in enumerate(np.array_split(group_order, 10), 1):
        pred = p[idx]
        obs = y[idx]
        expected = pred.sum()
        observed = obs.sum()
        groups.append({
            "group": i,
            "patients": len(idx),
            "minimum_predicted": float(pred.min()),
            "maximum_predicted": float(pred.max()),
            "mean_predicted": float(pred.mean()),
            "observed_rate": float(obs.mean()),
            "observed_count": int(observed),
            "expected_count": float(expected),
            "observed_minus_predicted": float(obs.mean()-pred.mean()),
        })
    score_value = score(logits, y)
    return {
        "patients": len(y),
        "observed_count": int(y.sum()),
        "observed_rate": float(y.mean()),
        "mean_predicted": float(p.mean()),
        "score": score_value,
        "mean_score": score_value/len(y),
        "weighted_mean_absolute_group_gap": sum(
            r["patients"]*abs(r["observed_minus_predicted"]) for r in groups
        )/len(y),
        "groups": groups,
    }


def main():
    r = json.loads(CANDIDATE.read_text())
    theta = np.array(r["standardized_parameters_converted_to_original_units"])
    X, y = load_partition("calibration_fit")
    logits = X @ theta
    p0 = r["training_base_probability"]
    baseline_logit = np.log(p0/(1-p0))
    baseline_score = score(np.full(len(y), baseline_logit), y)
    result = {
        "partition": "calibration_fit",
        "grouping": "ten approximately equal-sized groups sorted by base predicted risk, stable tie ordering",
        "model": evaluate(logits, y),
        "baseline_probability": p0,
        "baseline_score": baseline_score,
    }
    result["score_improvement_over_baseline"] = result["model"]["score"] - baseline_score
    OUTPUT.write_text(json.dumps(result, indent=2)+"\n")
    print("Calibration development only.")
    print("Baseline score:", baseline_score)
    print("Logistic score:", result["model"]["score"])
    print("Improvement:", result["score_improvement_over_baseline"])
    print("Actual and average predicted:", result["model"]["observed_rate"], result["model"]["mean_predicted"])
    print("Mean absolute group gap:", result["model"]["weighted_mean_absolute_group_gap"])
    for g in result["model"]["groups"]:
        print(g["group"], g["patients"], g["observed_count"], round(100*g["mean_predicted"],2), round(100*g["observed_rate"],2))


if __name__ == "__main__":
    main()
