# Freight Rate Prediction Challenge

A machine learning regression project for freight rate prediction using route, distance, equipment, weight, and temporal features.

## Project Overview

The objective was to develop and evaluate regression models using historical freight data, generate predictions for 12,000 validation loads, and produce a December 2025 predicted-rate chart.

The project includes exploratory data analysis, data preprocessing, feature engineering, chronological validation, model comparison, and final prediction generation.

## Dataset

The labeled development dataset contained 4,309 records, of which 4,308 had valid target values.

| Dataset | Records | Purpose |
|---|---:|---|
| Training data | 4,309 raw rows | Model development |
| Validation data | 12,000 | Final predictions |
| December inputs | 31 | December prediction chart |

*Note: The original assessment datasets are not included in this public repository.*

## Exploratory Data Analysis

Key findings:

- Mean posted rate: $2,244.65.
- Median posted rate: $1,909.33.
- Distance had a strong positive correlation with posted rate (0.898).
- Quote signal had a negative correlation (-0.608).
- Reefer loads had the highest average posted rate among the three equipment categories.
- The development data covered January 1–28, 2025.

EDA visualizations are available under `outputs/eda/`.

## Data Preprocessing and Feature Engineering

- Excluded observations with missing target values.
- Converted negative weight values to missing values.
- Applied median imputation to numerical features.
- Applied most-frequent imputation and one-hot encoding to categorical features.
- Engineered month, day, day-of-week, and log-distance features.
- Used a consistent feature schema across training, validation, and December prediction inputs.

`quote_signal`, `market_index`, and geographic coordinates were excluded from the final model because they were unavailable in the December input schema.

## Model Development and Evaluation

A chronological holdout strategy was used:

| Partition | Date range | Records |
|---|---|---:|
| Training | Jan 1–21, 2025 | 3,331 |
| Holdout validation | Jan 22–28, 2025 | 977 |

Five regression models were evaluated.

| Model | MAE ($) | RMSE ($) | R² |
|---|---:|---:|---:|
| Median Baseline | 1,075.42 | 1,489.75 | -0.0343 |
| Ridge Regression | 158.78 | 679.11 | 0.7851 |
| Random Forest | 142.22 | 686.87 | 0.7801 |
| **Extra Trees** | **135.46** | **680.20** | **0.7844** |
| HistGradientBoosting | 163.43 | 692.81 | 0.7763 |

**Selected model: Extra Trees Regressor**

Extra Trees achieved the lowest holdout MAE and was selected for final prediction generation.

These metrics represent internal January holdout evaluation, not the official Spotter validation score.

## Final Predictions and Scorer Verification

The selected model was retrained using all 4,308 labeled observations.

Generated outputs:

- `validation_predictions.csv` — 12,000 final predictions.
- `data/december_chart_inputs.csv` — 31 December predictions.
- `scorer_results/candidate_december.png` — required December prediction chart.

The supplied assessment scorer successfully validated all 12,000 final predictions and all 31 December predictions.

Official final validation metrics are calculated by Spotter after submission.

## Project Structure

```text
freight-rate-prediction/
│
├── src/
│   ├── eda.py
│   ├── features.py
│   ├── preprocessing.py
│   ├── train.py
│   └── create_report.py
│
├── outputs/
│   ├── eda/
│   │   ├── daily_record_counts.png
│   │   ├── rate_vs_distance.png
│   │   └── target_distribution.png
│   ├── model_comparison.csv
│   └── training_metadata.json
│
├── reports/
│   └── Freight_Rate_Prediction_Assessment_Report.docx
│
├── scorer_results/
│   └── candidate_december.png
│
├── validation_predictions.csv
├── score.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Execution

### 1. Install dependencies

```bash
python3 -m pip install -r requirements.txt
```

### 2. Place the supplied assessment datasets

Place the required CSV files in the `data/` directory:

- `train_test.csv`
- `validation.csv`
- `validation_predictions_template.csv`
- `december_chart_inputs.csv`

### 3. Run exploratory data analysis

```bash
python3 src/eda.py
```

### 4. Train and generate predictions

```bash
python3 src/train.py
```

### 5. Run the official assessment scorer

```bash
python3 score.py \
  --predictions validation_predictions.csv \
  --december-predictions data/december_chart_inputs.csv
```

The scorer validates the prediction files and generates the December chart under `scorer_results/`.

## Submission Deliverables

- Source code and dependencies.
- `validation_predictions.csv`.
- Assessment report in DOCX format.
- December prediction chart.
- Loom walkthrough recording.

## Technologies Used

Python, Pandas, NumPy, Scikit-learn, Matplotlib, and Joblib.