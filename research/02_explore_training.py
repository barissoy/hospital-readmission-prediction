"""Produce aggregate exploratory results using the training partition only."""
import json
from pathlib import Path

import pandas as pd

TRAINING = Path("readmission_splits/training.csv")
OUTPUT = Path("training_exploration.json")
FEATURES = [
    "age", "number_inpatient", "number_emergency",
    "time_in_hospital", "num_medications", "number_diagnoses",
]


def main():
    data = pd.read_csv(TRAINING, usecols=FEATURES + ["readmitted"])
    missing = (data.isna() | data.eq("?")).sum()
    assert not missing.any(), "Unexpected missing training values"
    assert set(data.readmitted) <= {"<30", ">30", "NO"}
    data["early"] = data.readmitted.eq("<30").astype(int)
    # Age intervals are ten years wide; encode with midpoint.
    data["age_midpoint"] = data["age"].str.extract(r"\[(\d+)-")[0].astype(int) + 5
    data["inpatient_group"] = pd.cut(
        data.number_inpatient, [-1, 0, 1, 2, float("inf")],
        labels=["0", "1", "2", "3+"]
    )
    summaries = {}
    for feature in ["age_midpoint", *FEATURES[1:]]:
        x = data[feature]
        summaries[feature] = {
            "minimum": float(x.min()),
            "maximum": float(x.max()),
            "mean": float(x.mean()),
            "population_std": float(x.std(ddof=0)),
        }

    def rates(group):
        counts = data.groupby(group, observed=True).early.agg(["size", "sum", "mean"])
        return [{"group": str(g), "patients": int(r["size"]),
                 "readmissions": int(r["sum"]), "observed_rate": float(r["mean"])}
                for g, r in counts.iterrows()]

    results = {
        "partition": "training",
        "patients": len(data),
        "outcomes": {str(k): int(v) for k, v in data.readmitted.value_counts().items()},
        "early_readmission_rate": float(data.early.mean()),
        "missing": {str(k): int(v) for k, v in missing.items()},
        "numeric_feature_summaries": summaries,
        "age_readmission_rates": rates("age_midpoint"),
        "previous_inpatient_readmission_rates": rates("inpatient_group"),
    }
    OUTPUT.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote training-only aggregate statistics to {OUTPUT}.")


if __name__ == "__main__":
    main()
