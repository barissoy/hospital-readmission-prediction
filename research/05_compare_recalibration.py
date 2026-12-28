"""Fit a two-parameter recalibration on calibration-fit data and compare on development evaluation.

The locked test set is never loaded. The base logistic model stays unchanged.
"""
import json
import runpy
from pathlib import Path

import numpy as np

utils = runpy.run_path("04_assess_calibration.py")
load_partition = utils["load_partition"]
sigmoid = utils["sigmoid"]
score = utils["score"]
evaluate = utils["evaluate"]

# Set the comparison criteria before inspecting the development outcomes.
SELECTION_RULE = (
    "Recommend the adjusted model only if independent development log10 likelihood "
    "is higher AND weighted mean absolute ten-group calibration gap is lower. "
    "Otherwise prefer the unchanged model; student makes the final decision."
)


def fit_adjustment(z, y):
    """MLE for sigmoid(a + b*z), initialized at identity a=0, b=1."""
    # Center and scale the base logits only to make gradient ascent more efficient.
    mean, std = float(z.mean()), float(z.std())
    assert std > 0
    X = np.column_stack((np.ones(len(z)), (z-mean)/std))
    w = np.array([mean, std])  # produces exactly the original logits
    np.testing.assert_allclose(X@w, z, rtol=1e-12, atol=1e-12)
    ln10 = np.log(10)
    L = np.linalg.eigvalsh(X.T @ X / (4*len(y)*ln10))[-1]
    rate = 1/float(L)
    history = [{"iteration": 0, "score": score(z, y)}]
    for t in range(1, 10001):
        gradient = X.T @ (y-sigmoid(X@w))/(len(y)*ln10)
        if np.max(np.abs(gradient)) <= 1e-8:
            t -= 1
            break
        w += rate * gradient
        if t in (1, 2, 5, 10, 20, 50, 100) or t % 100 == 0:
            history.append({"iteration": t, "score": score(X@w, y)})
    else:
        raise RuntimeError("Calibration fit did not converge")
    a, b = w[0] - w[1]*mean/std, w[1]/std
    assert np.isfinite(a) and np.isfinite(b) and b > 0
    np.testing.assert_allclose(X@w, a+b*z, rtol=1e-12, atol=1e-12)
    final_score = score(a+b*z, y)
    if history[-1]["iteration"] != t:
        history.append({"iteration": t, "score": final_score})
    assert all(q["score"] >= p["score"]-1e-9 for p,q in zip(history,history[1:]))
    return {"initial_a":0.0, "initial_b":1.0, "a":float(a), "b":float(b),
            "iterations":t, "learning_rate":rate, "history":history}


def compare(X, y, theta, p0, adjustment):
    z = X@theta
    order = np.argsort(z, kind="stable")
    a, b = adjustment["a"], adjustment["b"]
    baseline_z = np.log(p0/(1-p0))
    base = evaluate(z, y, group_order=order)
    adjusted = evaluate(a+b*z, y, group_order=order)
    for old, new in zip(base["groups"], adjusted["groups"]):
        assert old["patients"]==new["patients"] and old["observed_count"]==new["observed_count"]
    base_score = score(np.full(len(y), baseline_z), y)
    return {
        "patients":len(y),
        "constant_baseline_probability":p0,
        "constant_baseline_score":base_score,
        "base_model":base,
        "adjusted_model":adjusted,
        "base_improvement_over_baseline":base["score"]-base_score,
        "adjusted_improvement_over_baseline":adjusted["score"]-base_score,
        "adjustment_score_change":adjusted["score"]-base["score"],
        "adjustment_group_gap_reduction":
            base["weighted_mean_absolute_group_gap"]-adjusted["weighted_mean_absolute_group_gap"],
    }


def main():
    r = json.loads(Path("scaling_experiment.json").read_text())
    theta = np.array(r["standardized_parameters_converted_to_original_units"])
    p0 = float(r["training_base_probability"])

    Xc, yc = load_partition("calibration_fit")
    adjustment = fit_adjustment(Xc@theta, yc)
    cal = compare(Xc, yc, theta, p0, adjustment)

    # Fit is complete. Independent development evaluation is loaded only now.
    Xd, yd = load_partition("development_evaluation")
    dev = compare(Xd, yd, theta, p0, adjustment)

    # Identity model and adjustment remain candidates, not a final test selection.
    qualifies = dev["adjustment_score_change"] > 0 and dev["adjustment_group_gap_reduction"] > 0
    result = {
        "selection_rule": SELECTION_RULE,
        "calibration_parameters": adjustment,
        "calibration_fit":cal,
        "development_evaluation":dev,
        "recommendation": "adjusted" if qualifies else "base",
    }
    Path("recalibration_comparison.json").write_text(json.dumps(result, indent=2)+"\n")
    print("Adjustment:", {k:adjustment[k] for k in ["a","b","iterations","learning_rate"]})
    for label, section in [("Calibration fit",cal),("Independent development evaluation",dev)]:
        print(label)
        print("  baseline score",section["constant_baseline_score"])
        for name in ("base_model","adjusted_model"):
            m=section[name]
            print(" ",name,"score",m["score"],"gap",m["weighted_mean_absolute_group_gap"],
                  "actual",m["observed_rate"],"predicted",m["mean_predicted"])
        print("  change in score", section["adjustment_score_change"])
        print("  change in gap",section["adjustment_group_gap_reduction"])
    print("Recommend:",result["recommendation"])


if __name__ == "__main__":
    main()
