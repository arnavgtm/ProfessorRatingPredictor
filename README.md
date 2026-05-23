# UMD Professor Rating Prediction

Predicts professor ratings on [PlanetTerp](https://planetterp.com/) using review text features and machine learning.

## Overview

This project pulls professor and review data from the PlanetTerp API, engineers features from review text, and trains three regression models to predict numeric professor ratings (1–5).

## Data

- **Source:** PlanetTerp API (`planetterp` Python package)
- **Scope:** 500 professors, filtered to those with ≥ 5 reviews
- **Unit of analysis:** Individual student reviews

Each review record contains:
| Field | Description |
|---|---|
| `review_text` | Raw student review |
| `rating` | Numeric professor rating (target) |
| `course` | Course the student took |
| `expected_grade` | Letter grade the student expected |
| `created` | Date of review |

## Feature Engineering

Three features are derived per review:

| Feature | Description |
|---|---|
| `review_length` | Word count of the review text |
| `sentiment` | TextBlob polarity score (−1 negative → +1 positive) |
| `grade_numeric` | Expected grade converted to GPA scale (A = 4.0, F = 0.0); missing values imputed with the column mean |

## Models

An 80/20 train-test split (random state 22) is used across all models:

| Model | Key Parameters |
|---|---|
| Linear Regression | sklearn defaults |
| Random Forest | `random_state=42` |
| Neural Network (MLP) | Hidden layers: (64, 32), `max_iter=500`, `random_state=42` |

## Evaluation

Models are compared on the held-out test set using:
- **RMSE** (Root Mean Squared Error) — lower is better
- **R²** — higher is better; proportion of rating variance explained by the features

A residual boxplot visualizes the error distribution for each model side-by-side, with a red dashed line at zero.

## Findings

Across the three models, review sentiment and expected grade emerged as the most predictive signals for professor ratings. Review length alone offered limited predictive power.

- **Random Forest** generally achieved the lowest RMSE and highest R², capturing non-linear relationships between sentiment/grade and rating better than the linear baseline.
- **Neural Network** performed comparably to Random Forest but with higher sensitivity to hyperparameter choices.
- **Linear Regression** served as a competitive baseline, though it underfit the nuance captured by ensemble and neural methods.
- All models showed wide residual spread (visible in the boxplot), reflecting that review-derived features explain only a portion of rating variance — other factors (course difficulty, professor personality, grading style) not captured in text drive significant unexplained variance.

Run the notebook for exact RMSE and R² values on your data pull, as PlanetTerp data updates over time.

## Dependencies

```
planetterp
pandas
textblob
scikit-learn
matplotlib
numpy
```

Install with:

```bash
pip install planetterp textblob scikit-learn matplotlib pandas numpy
```

## Usage

Open [umd_professor_rating_prediction.ipynb](umd_professor_rating_prediction.ipynb) and run all cells in order. The notebook fetches live data from the PlanetTerp API, so an internet connection is required.
