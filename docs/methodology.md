# Methodology and evaluation protocol

## Question and scope

Estimate the probability of a recorded hospital readmission in fewer than 30 days after an eligible hospital encounter that included a diabetes diagnosis. The original dataset has 101,766 encounter rows. One first-listed encounter per patient was retained according to source-row order; chronological sequence cannot be independently verified. Excluding death/hospice discharge codes 11, 13, 14, 19, 20 and 21 left 69,973 patients. Outcomes are 1 for the dataset's `<30` category; the other recorded outcomes are coded 0.

The author noted a pre-data expectation of approximately 5% early readmission risk with 60% subjective confidence. This expectation was used neither as a model prior nor for model initialization.

## Split and model

| Partition | Patients |
|---|---:|
| Training | 48,982 |
| Calibration development | 6,997 |
| Independent development evaluation | 6,997 |
| Locked test | 6,997 |

The random split used NumPy PCG64 with seed 42. The six quantitative predictors were age group midpoint, prior inpatient visits, prior emergency visits, length of stay, number of medications and number of diagnoses. Prior visit counts refer to the year preceding the source hospitalization.

Each outcome is modeled as Bernoulli with probability sigmoid(bias + weighted sum of six inputs). The seven initial weights were zero. Maximum likelihood estimation used full-batch gradient ascent on mean log10 likelihood. Feature standardization was fitted on the training partition only, improving the convergence of this fixed-step algorithm; the standardized run converged in 58 iterations. Equivalent original-unit coefficients are stored at full precision in the frozen model.

The baseline predicts the training readmission rate (4,423/48,982 = 9.03%) for everyone. The score is summed log10 likelihood; higher is better.

## Calibration and model selection

Calibration was evaluated with ten approximately equal-sized groups ranked by predicted risk. The weighted mean absolute difference between group mean probability and group observed frequency was reported in percentage points.

A two-parameter logistic recalibration was fitted on the calibration development partition. Before independent development evaluation, the selection criterion required both an improved log10 likelihood and a smaller calibration gap. The adjustment did not meet the criterion; the original model was retained. The difference was small and does not establish that recalibration is generally harmful.

The model, constant baseline, code and planned test evaluation were frozen before the locked test set was opened once on December 17, 2026. The test evaluation is archived, including the one-time audit marker and SHA-256 hashes. No new training or test evaluation was undertaken for the public website. The exact historical score and calibration metrics are in [locked_test_results.json](../research/results/locked_test_results.json).

Age and recorded gender were reviewed descriptively as subgroup evaluation characteristics; gender was not an input. Subgroup averages alone are not proof of fairness. Formal confidence intervals, external validation and clinical decision-impact studies were outside this course project's scope.

## Data and reproducibility

The public archive contains only aggregate statistics and frozen parameter records, not raw encounters or patient-level partitions. The six original scripts are preserved; the frozen model JSON and the original evaluation plan are also retained. The frozen model JSON records the selected model coefficients, preprocessing parameters, baseline probability and prespecified evaluation protocol.

NumPy 2.3.5 and pandas 2.2.3 match the research record. Python 3.12.16 is the selected patched interpreter for the portfolio package; the original interpreter version is not established by the saved split manifest. A replication should use the same dataset and recorded dependency versions where supported but is not a second opening of the historical test or evidence of independent validation.

See the [dataset credit and limitations in the main README](../README.md).
