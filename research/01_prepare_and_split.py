"""Create one reproducible patient-level split without inspecting outcome values.

Run only after agreeing on the seed and eligibility rules.
Example: python 01_prepare_and_split.py upload/diabetic_data.csv --seed 42
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

EXCLUDED_DISCHARGE_CODES = {11, 13, 14, 19, 20, 21}
FEATURES = [
    "age", "number_inpatient", "number_emergency",
    "time_in_hospital", "num_medications", "number_diagnoses",
]


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, default=Path("readmission_splits"))
    args = parser.parse_args()

    # Refuse to overwrite an existing split. Never search for a favorable seed.
    if args.output.exists():
        raise FileExistsError(f"{args.output} already exists; do not resplit.")

    # Source order is a reproducible proxy, not a confirmed date order.
    # Read the file to copy records into their partitions; do not inspect outcomes.
    raw = pd.read_csv(args.source, low_memory=False)
    required = {"patient_nbr", "encounter_id", "discharge_disposition_id",
                "readmitted", *FEATURES}
    if not required.issubset(raw.columns):
        raise ValueError(f"Missing columns: {required - set(raw.columns)}")
    assert raw[["patient_nbr", "encounter_id", "discharge_disposition_id"]].notna().all().all()
    assert raw["encounter_id"].is_unique

    first = raw.drop_duplicates(subset="patient_nbr", keep="first")
    # For this input, the first source record is also the minimum encounter ID.
    minimum = raw.groupby("patient_nbr")["encounter_id"].min()
    assert first.set_index("patient_nbr")["encounter_id"].eq(minimum).all()

    eligible = first.loc[~first["discharge_disposition_id"].isin(
        EXCLUDED_DISCHARGE_CODES)].reset_index(drop=True)
    assert eligible["patient_nbr"].is_unique

    n = len(eligible)
    n_holdout = round(n * 0.10)
    order = np.random.default_rng(args.seed).permutation(n)
    # All partition assignments depend only on the seed and eligible row order.
    partitions = {
        "locked_test": order[:n_holdout],
        "calibration_fit": order[n_holdout:2*n_holdout],
        "development_evaluation": order[2*n_holdout:3*n_holdout],
        "training": order[3*n_holdout:],
    }
    assert len(np.unique(np.concatenate(list(partitions.values())))) == n

    args.output.mkdir(parents=True, exist_ok=False)
    locked_dir = args.output / "locked"
    locked_dir.mkdir()
    manifest = {
        "source_sha256": sha256(args.source),
        "seed": args.seed,
        "random_generator": "numpy.default_rng (PCG64)",
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "selection_rule": "first source-row encounter per patient, then exclusions",
        "excluded_discharge_codes": sorted(EXCLUDED_DISCHARGE_CODES),
        "raw_encounters": len(raw),
        "unique_patients": len(first),
        "eligible_patients": n,
        "excluded_patients": len(first) - n,
        "partitions": {},
    }
    for name, indices in partitions.items():
        folder = locked_dir if name == "locked_test" else args.output
        path = folder / f"{name}.csv"
        eligible.iloc[indices].to_csv(path, index=False)
        # Record only count, filename and file hash, not outcomes.
        manifest["partitions"][name] = {
            "rows": len(indices),
            "path": str(path.relative_to(args.output)),
            "sha256": sha256(path),
        }

    (args.output / "split_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({name: len(idx) for name, idx in partitions.items()}, indent=2))
    print("Locked test set written. Do not load until the model and evaluation plan are frozen.")


if __name__ == "__main__":
    main()
