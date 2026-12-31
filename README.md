# How Predictable Is 30-Day Readmission in Diabetes?

**Stanford Probability for AI - Final Project | Baris Soy | December 2026**

Python · NumPy · pandas · JavaScript · React

A probabilistic machine learning study using historical healthcare data from 69,973 eligible patients to estimate recorded early hospital readmission risk at discharge.

- **Interactive application:** [Explore the project on GitHub Pages](https://barissoy.github.io/hospital-readmission-prediction/).
- **Video demo:** [Watch the 60-second presentation](https://www.youtube.com/watch?v=9r87guF6ejs).
- **Research article:** [The Improvement I Didn't Keep](https://medium.com/@barissoy/the-improvement-i-didnt-keep-1dd9b386c87a).
- **Course certificate:** [Stanford PAI certificate](https://pai.stanford.edu/pai1/certificate/lo97wo).
- **Final project:** [Stanford PAI project showcase](https://pai.stanford.edu/pai1/showcase/lo97wo).

![Observed early readmissions per 100 patients in the lowest predicted-risk tenth, overall test set and highest predicted-risk tenth](assets/Readmission_Thumbnail_Editorial.png)

## Table of Contents

- [Project Overview](#project-overview)
- [Key Findings](#key-findings)
- [Visual Results](#visual-results)
- [Data Source](#data-source)
- [Methodology](#methodology)
- [Model Evaluation & Calibration](#model-evaluation--calibration)
- [Limitations](#limitations)
- [Tools & Technologies](#tools--technologies)
- [Repository Structure](#repository-structure)
- [Run Locally](#run-locally)
- [Part of a Learning Journey](#part-of-a-learning-journey)
- [AI Assistance](#ai-assistance)
- [Links](#links)
- [Author](#author)
- [License](#license)

## Project Overview

**Research question:** What is the probability of a recorded hospital readmission in fewer than 30 days after discharge, using information available at discharge, for patients whose hospitalization included a diabetes diagnosis?

Estimating this risk is an important healthcare problem: better estimates could help hospitals investigate how to prioritize follow-up care. This educational study focuses on predicting probabilities, not assigning a binary risk category or making clinical decisions.

Before examining the data, my initial expectation was that the recorded early readmission rate would be around 5%, with 60% subjective confidence. The observed training rate was 9.03%. This initial expectation was separate from the model's parameter initialization.

## Key Findings

| Locked test set (6,997 patients) | Result |
|---|---:|
| Observed early readmission rate | 8.72% |
| Mean predicted probability | 9.05% |
| Lowest predicted-risk tenth: observed rate | 5.14% |
| Highest predicted-risk tenth: observed rate | 16.60% |
| Constant baseline log10 likelihood | −899.55 |
| Frozen logistic regression log10 likelihood | −879.91 |
| Improvement over baseline | +19.63 |
| Relative reduction in negative log likelihood | 2.18% |
| Weighted mean absolute calibration gap (ten groups) | 0.79 percentage points |

The model identified groups with different observed readmission frequencies: approximately five in 100 patients in the lowest predicted-risk tenth had a recorded early readmission, compared with seventeen in 100 in the highest.

The model modestly improved the likelihood score over the constant training-rate baseline. These are descriptive findings from a historical held-out sample, not evidence of clinical utility.

## Visual Results

### Research overview

![Study population, binary prediction target and disjoint 70/10/10/10 patient partitions](assets/screenshots/research-overview.webp)

From 101,766 hospital encounters, I retained one first-listed encounter per patient and excluded encounters ending in death or hospice disposition, leaving 69,973 eligible patients.

### Model optimization

![Zoomed gradient ascent training history comparing standardized features, original units and the constant baseline](assets/screenshots/model-optimization.webp)

Standardization improved optimization efficiency under the chosen step-size rule. The standardized training score passed the baseline between checkpoints 5 and 10. The comparison does not imply a different theoretical optimum for the unscaled representation.

### Interactive model explorer

![Six hypothetical feature inputs, estimated readmission probability of 7.99 percent and its location on the sigmoid curve](assets/screenshots/model-explorer.webp)

The React application calculates predictions from the frozen model coefficients and illustrates how the sigmoid transforms the weighted sum into a probability. The hypothetical inputs are for educational demonstration only.

### Locked-test calibration

![Calibration chart for the 6,997 locked-test patients showing ten risk groups and a weighted mean absolute group gap of 0.79 percentage points](assets/screenshots/test-calibration.webp)

The calibration chart compares mean predicted probabilities against observed frequencies in ten approximately equal-size risk groups. The top group had a mean estimate of 16.22% and observed rate of 16.60%. The final evaluation uses previously published aggregate results, with no new opening of the locked test set.

## Data Source

The study uses the **Diabetes 130-US Hospitals for Years 1999–2008** dataset from the UCI Machine Learning Repository.

- Original records: 101,766 hospital encounters.
- Distinct patients: 71,518.
- Eligible patients: 69,973, following exclusions for death/hospice dispositions.
- Unit of analysis: one retained encounter per patient, selected by first source-row order before exclusions; chronology cannot be independently confirmed.
- Prediction target: the recorded `<30` readmission category (1); other recorded categories, `NO` and `>30` (0).

**Dataset Citation:** Clore, J., Cios, K., DeShazo, J., & Strack, B. (2014). *Diabetes 130-US Hospitals for Years 1999–2008*. UCI Machine Learning Repository. [DOI: 10.24432/C5230J](https://doi.org/10.24432/C5230J). [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Original Study:** Strack, B., DeShazo, J. P., Gennings, C., Olmo, J. L., Ventura, S., Cios, K. J., & Clore, J. N. (2014). *Impact of HbA1c Measurement on Hospital Readmission Rates: Analysis of 70,000 Clinical Database Patient Records*. BioMed Research International, 2014, 781670. [DOI: 10.1155/2014/781670](https://doi.org/10.1155/2014/781670).

Download the source data directly from [UCI](https://archive.ics.uci.edu/dataset/296/diabetes-130-us-hospitals-for-years-1999-2008). This repository distributes derived aggregate statistics and fitted parameters, not patient-level records.

## Methodology

### Data preparation and partitioning

The cleaned study population was randomly allocated to four disjoint partitions with seed 42, before model development.

| Partition | Allocation | Patients |
|---|---:|---:|
| Training | 70% | 48,982 |
| Calibration fit | 10% | 6,997 |
| Independent development evaluation | 10% | 6,997 |
| Locked test | 10% | 6,997 |

### Probability model

Each patient's recorded early readmission outcome is modeled as a Bernoulli random variable. Binary logistic regression estimates its probability using a sigmoid applied to a weighted sum of six features and a bias term.

The six features are:

- Age group midpoint
- Prior inpatient visits
- Prior emergency visits
- Length of hospital stay
- Number of medications
- Number of diagnoses

Prior visit counts refer to the year before the recorded hospitalization.

The model was implemented from first principles using NumPy, rather than fitted with a prebuilt scikit-learn estimator. The seven weights were initialized to zero and fitted by maximum likelihood estimation using full-batch gradient ascent on mean log10 likelihood. Feature standardization was fitted on training data only.

See the [full methodology and evaluation protocol](docs/methodology.md) for mathematical and implementation details.

## Model Evaluation & Calibration

- **Baseline:** a constant probability of 9.03%, the observed early readmission rate in the training partition.
- **Score:** summed log10 likelihood; higher is better.
- **Calibration:** compare predicted and observed frequencies across ten approximately equal-size risk groups.
- **Recalibration:** fit a two-parameter logistic adjustment on the calibration-fit partition and assess it on the independent development evaluation partition. The adjustment did not meet both predefined improvement criteria, so the original model was retained.
- **Locked test:** freeze the model and evaluation plan, then open the locked test set once on December 17, 2026. The published results show a modest improvement over the baseline.
- **Subgroup evaluation:** inspect descriptive calibration results by age and recorded gender; gender was not an input to the model.

The test decision was made before opening the test set. The historical evaluation record remains unchanged. See [archived test results](research/results/locked_test_results.json) and the [one-time test audit](research/results/test_opened.json).

## Limitations

- The source dataset reflects historical healthcare practice (1999–2008) and may not capture admissions outside its recording scope.
- Encounter chronology is not independently verified.
- A randomly held-out test set is not an external or prospective clinical validation.
- Observed associations are not causal; descriptive subgroup calibration does not establish fairness.
- Formal uncertainty intervals were not estimated.
- The six-feature model captures only part of the variation in observed readmission risk. Its performance improvement is modest.
- The application is an educational demonstration, not an individual medical risk assessment or clinically validated decision-support tool.

## Tools & Technologies

| Technology | Application |
|---|---|
| Python | Research pipeline and statistical modeling |
| NumPy | Numerical computation, maximum likelihood and gradient ascent |
| pandas | Data preparation and exploratory analysis |
| JavaScript & React | Interactive research presentation and model explorer |
| JSON | Frozen parameters and aggregate research results |
| Vite | Local application development and static production build |
| Git & GitHub | Version control and source hosting |
| GitHub Actions & GitHub Pages | Configured automated frontend build and public hosting |

## Repository Structure

| Path | Purpose |
|---|---|
| `research/` | Six original Python research scripts and instructions |
| `research/results/` | Original aggregate results, frozen model and evaluation audit |
| `app/` | Standalone React/Vite application |
| `app/src/` | Unchanged Stanford submission component and five JSON files, plus the React entry point |
| `docs/` | Methodology, AI assistance and deployment instructions |
| `assets/` | Final project thumbnail and application screenshots |
| `.github/workflows/deploy.yml` | GitHub Pages build and deployment workflow |

## Run Locally

### Research environment

The research package uses Python 3.12, NumPy 2.3.5 and pandas 2.2.3.
Python 3.12.16 is specified in `.python-version` for reproducibility
of the public package.

From the repository root, create a virtual environment:

```bash
python -m venv .venv
```

Activate the environment on macOS or Linux:

```bash
source .venv/bin/activate
```

Or on Windows (PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the research dependencies:

```bash
python -m pip install -r requirements.txt
```

Python version managers such as pyenv may optionally be used
to select the interpreter.

To reproduce the development-stage analysis without modifying the
historical research archive, follow [research/README.md](research/README.md).
Do not overwrite the archived results or reopen the historical locked test set.

### React application

Node.js 24 is recommended and is used by the automated deployment workflow.
The application also supports Node.js 26.

```bash
cd app
npm ci
npm run dev
```

To build and preview the production site:

```bash
npm run build
npm run preview
```

The browser calculates predictions from frozen coefficients and local aggregate JSON. It does not retrain a model, contact an API or receive patient records.

See [deployment instructions](docs/deployment.md) for GitHub Pages.

## Part of a Learning Journey

This project represents a milestone in my progression from software engineering and data analytics toward machine learning and artificial intelligence.

Building on my academic background in Economics, I have continued to develop my technical and mathematical foundation through:

- Stanford Code in Place (CS106A)
- Harvard CS50P
- Google Data Analytics
- Harvard FC1x Probability and statistics
- Stanford Probability for AI (CS109)

This project brings those areas together through probability theory, statistical inference, machine learning and interactive software development. It was accepted as my final project for Stanford Probability for AI and counted toward my [course certificate](https://pai.stanford.edu/pai1/certificate/lo97wo).

## AI Assistance

AI was used as a learning aid, research and implementation assistant, and presentation reviewer. I directed the research, made or approved the main research and evaluation decisions, interpreted the results, edited and tested the application, and recorded the narration.

- ChatGPT assisted with concept explanations, Python analysis, the React app, thumbnail and public repository documentation.
- Claude audited the application and helped refine its design, code, presentation and video script.
- Hermes trimmed and captioned my recorded video.

See [AI assistance and student decisions](docs/ai-assistance.md) for the original submission disclosure and further details.

## Links

- [Interactive application](https://barissoy.github.io/hospital-readmission-prediction/)
- [60-second video demo](https://www.youtube.com/watch?v=9r87guF6ejs)
- [Research article - The Improvement I Didn't Keep](https://medium.com/@barissoy/the-improvement-i-didnt-keep-1dd9b386c87a)
- [Stanford certificate](https://pai.stanford.edu/pai1/certificate/lo97wo)
- [Stanford project showcase](https://pai.stanford.edu/pai1/showcase/lo97wo)
- [UCI source dataset](https://archive.ics.uci.edu/dataset/296/diabetes-130-us-hospitals-for-years-1999-2008)
- [Original academic study](https://doi.org/10.1155/2014/781670)
- [GitHub profile and other portfolio projects](https://github.com/barissoy)

## Author

**Baris Soy**

Data Science, Software & Systems Engineering | Bachelor’s degree in Economics

Completed for Stanford Probability for AI in December 2026.

## License

Original project code and associated documentation are released under the [MIT License](LICENSE). Third-party material remains subject to its own applicable license.

The source dataset is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); the original data attribution is retained above. No raw patient-level records are included in this repository.

This is an educational and portfolio research project, not a clinically validated application.
