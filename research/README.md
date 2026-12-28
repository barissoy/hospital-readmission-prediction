# Original Python research archive

These six scripts are preserved exactly as they appeared in the original research package.

| Script | Role |
|---|---|
| 01_prepare_and_split.py | Eligibility and seeded partition creation |
| 02_explore_training.py | Training-only descriptive analysis |
| 03_compare_feature_scaling.py | Maximum likelihood and full-batch gradient ascent |
| 04_assess_calibration.py | Calibration development assessment |
| 05_compare_recalibration.py | Independent comparison of original and adjusted models |
| 06_evaluate_frozen_model.py | Frozen evaluation, subgroup comparison and historical one-time test safeguard |

The `results/` directory contains the original aggregate research artifacts, a frozen parameter file and the one-time evaluation audit. The original locked test evaluation completed December 17, 2026. **Do not rerun the historical test evaluation or overwrite the archived outputs.** Review `results/locked_test_results.json` instead.

Files are intentionally organized separately from the original scripts' working-directory output paths. The scripts were written to execute from one working directory, not from this public archive. The raw CSVs and locked patient-level partition are not distributed.

## Optional independent educational replication

If you choose to study the implementation, download the source CSV from UCI (see the root README), make a separate local practice working directory outside the repository, copy the six Python scripts into it, activate your research virtual environment and install the root `requirements.txt`. A practice copy is not the historical evaluation.

In that practice directory, these commands demonstrate preparation, fitting and development-only evaluation:

```bash
python 01_prepare_and_split.py /path/to/diabetic_data.csv --seed 42
python 02_explore_training.py
python 03_compare_feature_scaling.py
python 04_assess_calibration.py
python 05_compare_recalibration.py
```

Do not invoke `06_evaluate_frozen_model.py --open-locked-test`. Its source and saved outputs are provided for transparency, not for opening the historical test again. The original study selected and froze its final model before the one-time test; the frozen model and audit are included rather than regenerated.

For publication, only the app's standalone front end is built. It never runs these Python scripts.
