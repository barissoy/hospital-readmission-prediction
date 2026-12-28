"""Compare full-batch gradient ascent with and without feature standardization.

Only the training partition is used; no calibration, development evaluation, or
test data are loaded. Both representations have the same seven-parameter model.
"""
import os
# Keep the small matrix-vector operations reproducibly single-threaded.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

TRAINING = Path("readmission_splits/training.csv")
MANIFEST = Path("readmission_splits/split_manifest.json")
OUTPUT = Path("scaling_experiment.json")
FEATURES = [
    "age_midpoint", "number_inpatient", "number_emergency",
    "time_in_hospital", "num_medications", "number_diagnoses",
]
LN10 = np.log(10.0)
MAX_ITERATIONS = 10_000
TOLERANCE = 1e-6


def sigmoid(z):
    # Stable for extreme logits; clipping here only prevents exp overflow.
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))


def score(X, y, theta):
    """Sum of log10 probabilities assigned to actual outcomes."""
    logits = X @ theta
    return float((-np.logaddexp(0, (1 - 2*y)*logits)).sum() / LN10)


def gradient(X, y, theta):
    """Gradient of mean log10 likelihood, to make step size independent of n."""
    return X.T @ (y - sigmoid(X @ theta)) / (len(y)*LN10)


def fit(X, y, mean, std, raw):
    """Same algorithm; fixed learning rates chosen using each matrix's curvature."""
    # Hessian magnitude bound: (X^T X)/(4 n ln(10)).
    # 1/L is a conservative, stable step for the maximization objective.
    L = float(np.linalg.eigvalsh(X.T @ X / (4*len(y)*LN10))[-1])
    rate = 1/L
    theta = np.zeros(X.shape[1])
    history = []
    converged = False
    start = time.perf_counter()
    for t in range(MAX_ITERATIONS+1):
        g = gradient(X, y, theta)
        # Express the stopping criterion in the same coordinate system:
        # a raw-coordinate gradient can be converted to the standardized one.
        gs = np.r_[g[0], (g[1:] - mean*g[0])/std] if raw else g
        norm = float(np.max(np.abs(gs)))
        converged = norm <= TOLERANCE
        if t in (0, 1, 2, 5, 10, 20, 50, 100, 200, 500) or t % 1000 == 0 or converged:
            history.append({"iteration": t, "score": score(X, y, theta),
                            "max_abs_standardized_gradient": norm})
        if converged or t == MAX_ITERATIONS:
            break
        theta += rate*g

    elapsed = time.perf_counter() - start
    assert np.all(np.isfinite(theta))
    assert all(b["score"] >= a["score"] - 1e-8
               for a, b in zip(history, history[1:])), "Score decreased"
    return {"parameters": theta.tolist(), "learning_rate": rate,
            "iterations": t, "converged": bool(converged),
            "final_score": score(X, y, theta),
            "gradient_norm": norm, "elapsed_seconds": elapsed, "history": history}


def main():
    manifest = json.loads(MANIFEST.read_text())
    assert hashlib.sha256(TRAINING.read_bytes()).hexdigest() == manifest["partitions"]["training"]["sha256"]
    cols = ["age", *FEATURES[1:], "readmitted"]
    d = pd.read_csv(TRAINING, usecols=cols)
    assert not (d.isna() | d.eq("?")).any().any()
    assert set(d.readmitted) <= {"<30", ">30", "NO"}
    d["age_midpoint"] = d.age.str.extract(r"\[(\d+)-")[0].astype(int)+5
    x = d[FEATURES].to_numpy(dtype=float)
    y = d.readmitted.eq("<30").to_numpy(dtype=float)
    mean, std = x.mean(axis=0), x.std(axis=0)
    assert np.all(std > 0)
    Xraw = np.column_stack((np.ones(len(x)), x))
    Xstd = np.column_stack((np.ones(len(x)), (x-mean)/std))

    # Verify analytic gradients independently with central finite differences
    # of the mean score, at a nonzero arbitrary vector, using the training data.
    for X in (Xraw, Xstd):
        theta = np.linspace(-0.02, 0.02, X.shape[1])
        numeric = []
        for j in range(len(theta)):
            delta = np.zeros_like(theta)
            delta[j] = 1e-6
            numeric.append((score(X, y, theta+delta)-score(X, y, theta-delta))
                           /(2e-6*len(y)))
        np.testing.assert_allclose(gradient(X, y, theta), numeric, rtol=1e-5, atol=1e-8)

    print("Training standardized version...", flush=True)
    standardized = fit(Xstd, y, mean, std, raw=False)
    print("Training raw-feature version...", flush=True)
    raw = fit(Xraw, y, mean, std, raw=True)
    # Convert the converged standardized parameters to original units.
    # This is exactly the same prediction function, not a separately trained run.
    b = np.array(standardized["parameters"])
    raw_equivalent = np.r_[b[0]-np.dot(b[1:]/std, mean), b[1:]/std]
    max_diff = float(np.max(np.abs(sigmoid(Xstd@b)-sigmoid(Xraw@raw_equivalent))))
    assert max_diff < 1e-12

    p = float(y.mean())
    baseline = float((y*np.log10(p)+(1-y)*np.log10(1-p)).sum())
    r = {"partition": "training", "training_count": len(d),
         "feature_order": ["bias", *FEATURES], "initial_weights": [0.0]*7,
         "objective": "sum log10 likelihood (updates use mean log10 likelihood)",
         "learning_rate_rule": "1/L, L = maximum eigenvalue of X.T @ X / (4*n*ln(10))",
         "stopping_rule": "max absolute gradient in standardized coordinates <= 1e-6",
         "max_iterations": MAX_ITERATIONS,
         "standardization": {"means": mean.tolist(), "population_std": std.tolist()},
         "training_base_probability": p,
         "training_constant_baseline_score": baseline,
         "standardized": standardized, "raw": raw,
         "standardized_parameters_converted_to_original_units": raw_equivalent.tolist(),
         "raw_equivalent_max_prediction_difference": max_diff}
    OUTPUT.write_text(json.dumps(r, indent=2)+"\n")
    for k in ("standardized", "raw"):
        a = r[k]
        print(k, {key:a[key] for key in ("learning_rate","iterations","converged","final_score","gradient_norm","elapsed_seconds")})
    print("Initial score", standardized["history"][0]["score"], "baseline score", baseline)
    print("Equivalent raw model max probability difference", max_diff)


if __name__ == "__main__":
    main()
