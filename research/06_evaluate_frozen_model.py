"""Evaluate the frozen model with the prespecified overall and subgroup metrics.

Default mode is a development-data dry run. --open-locked-test consumes the
one-time evaluation authorization, validates the locked bytes, then releases
only aggregate results. Never train or change a model in this script.
"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import runpy

import numpy as np
import pandas as pd

ROOT = Path("readmission_splits")
FROZEN = Path("frozen_model.json")
MANIFEST = ROOT / "split_manifest.json"
MARKER = ROOT / "test_opened.json"
UTILITY = Path("04_assess_calibration.py")
FUNCTIONS = runpy.run_path(str(UTILITY))
evaluate = FUNCTIONS["evaluate"]
sigmoid = FUNCTIONS["sigmoid"]
score = FUNCTIONS["score"]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def validate_and_evaluate(blob, manifest_partition, model):
    assert digest(blob) == manifest_partition["sha256"], "Partition hash mismatch"
    fields = ["age", "number_inpatient", "number_emergency", "time_in_hospital",
              "num_medications", "number_diagnoses", "gender", "readmitted"]
    data = pd.read_csv(io.BytesIO(blob), usecols=fields)
    assert len(data) == manifest_partition["rows"]
    required = [c for c in fields if c != "gender"]
    assert not (data[required].isna() | data[required].eq("?")).any().any(), "Missing data: stop, do not impute"
    assert set(data.readmitted) <= {"<30", ">30", "NO"}
    age_map = {f"[{a}-{a+10})": a+5 for a in range(0, 100, 10)}
    assert set(data.age) <= age_map.keys(), "Unexpected age category"
    data["age_midpoint"] = data.age.map(age_map)
    X = data[model["feature_order"][1:]].to_numpy(dtype=float)
    assert np.isfinite(X).all(), "Unexpected nonfinite features"
    X = np.column_stack((np.ones(len(data)), X))
    y = data.readmitted.eq("<30").to_numpy(dtype=float)
    z = X @ np.array(model["coefficients"])
    p = sigmoid(z)
    overall = evaluate(z, y)
    baseline_logit = np.log(model["baseline_probability"]/(1-model["baseline_probability"]))
    base_score = score(np.full(len(y), baseline_logit), y)

    def subgroup(label, mask):
        n = int(mask.sum())
        entry = {"group": label, "patients": n}
        # Report counts for small categories but suppress unstable rate estimates.
        if n < model["evaluation_plan"]["subgroup_minimum_n"]:
            return {**entry, "rates_reported":False}
        return {**entry, "rates_reported":True,
                "observed_count": int(y[mask].sum()),
                "observed_rate": float(y[mask].mean()),
                "mean_predicted": float(p[mask].mean()),
                "observed_minus_predicted":float(y[mask].mean()-p[mask].mean())}

    age = data.age_midpoint.to_numpy()
    age_groups = [subgroup(f"{lo}–{hi-1}", (age>=lo)&(age<hi))
                  for lo,hi in model["evaluation_plan"]["age_bands"]]
    g = data.gender.fillna("Unknown/other").to_numpy()
    gender_groups = [subgroup("Female",g=="Female"), subgroup("Male",g=="Male"),
                     subgroup("Unknown/other",~np.isin(g,["Female","Male"]))]
    assert sum(a["patients"] for a in age_groups) == len(y)
    assert sum(a["patients"] for a in gender_groups) == len(y)
    assert sum(a["patients"] for a in overall["groups"]) == len(y)
    assert sum(a["observed_count"] for a in overall["groups"]) == int(y.sum())

    return {"model_id":model["model_id"],"model":overall,
            "baseline_probability":model["baseline_probability"],
            "baseline_score":base_score,
            "score_improvement_over_baseline":overall["score"]-base_score,
            "relative_log_loss_reduction":(overall["score"]-base_score)/abs(base_score),
            "subgroups":{"age":age_groups,"recorded_gender":gender_groups}}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--open-locked-test", action="store_true",
                        help="Run only with explicit final authorization; opens the test once.")
    args=parser.parse_args()
    frozen_bytes=FROZEN.read_bytes()
    model=json.loads(frozen_bytes)
    manifest_bytes=MANIFEST.read_bytes()
    assert digest(manifest_bytes)==model["split_manifest_sha256"], "Manifest changed"
    assert digest(Path(__file__).read_bytes())==model["evaluation_script_sha256"], "Evaluation script changed"
    assert digest(UTILITY.read_bytes())==model["evaluation_utility_sha256"], "Evaluation helper changed"
    manifest=json.loads(manifest_bytes)
    partition="locked_test" if args.open_locked_test else "development_evaluation"
    part=manifest["partitions"][partition]
    path=ROOT / part["path"]
    if args.open_locked_test:
        output=Path("locked_test_results.json")
        if output.exists() or MARKER.exists():
            raise RuntimeError("Locked test evaluation already started; do not reopen.")
        # Record use before accessing test bytes; an unexpected failure must be
        # reported and reviewed, rather than silently reopening/retrying.
        with MARKER.open("x") as f:
            json.dump({"status":"started","frozen_model_sha256":digest(frozen_bytes),
                       "test_file_sha256":part["sha256"]}, f, indent=2)
        try:
            os.chmod(path,0o400)
            try:
                blob=path.read_bytes()
            finally:
                os.chmod(path,0o000)
            result=validate_and_evaluate(blob,part,model)
        except Exception:
            # Marker persists; no second attempt is silently made.
            raise
    else:
        output=Path("subgroup_development.json")
        result=validate_and_evaluate(path.read_bytes(),part,model)
    result["partition"]=partition
    result["frozen_model_sha256"]=digest(frozen_bytes)
    output.write_text(json.dumps(result,indent=2)+"\n")
    if args.open_locked_test:
        MARKER.write_text(json.dumps({
            "status":"completed","frozen_model_sha256":digest(frozen_bytes),
            "test_file_sha256":part["sha256"], "results_sha256":digest(output.read_bytes())
        },indent=2)+"\n")
    print(partition, "patients",result["model"]["patients"], "score",result["model"]["score"])
    print("Baseline score",result["baseline_score"],"improvement",result["score_improvement_over_baseline"])
    for dimension, groups in result["subgroups"].items():
        print(dimension, groups)
    print("Wrote aggregate results to",output)


if __name__=="__main__":
    main()
