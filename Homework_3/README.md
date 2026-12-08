# Homework 3 — Survival Analysis

## Project Overview

This project applies parametric Accelerated Failure Time
(AFT) survival models to a telecommunications customer
dataset to analyze customer churn, estimate Customer
Lifetime Value (CLV), and propose an annual retention budget.

## Dataset

The dataset contains 1,000 customers and 15 original variables.

- Churned customers: 274
- Active customers: 726
- Missing values: 0
- Duplicate rows: 0

## Models

Five parametric survival models were compared:

- Exponential
- Weibull
- Log-Normal
- Log-Logistic
- Generalized Gamma

The Log-Normal model was selected using AIC, BIC,
concordance, model complexity and interpretability.

Backward feature selection was performed using
likelihood-ratio tests at a 5% significance level.

## Key Results

| Metric | Result |
|---|---:|
| Final model | Log-Normal AFT |
| Final predictors | 8 |
| Final AIC | 2944.20 |
| Final BIC | 2993.28 |
| Concordance index | 0.7810 |
| Average remaining CLV | $1,166.30 |
| Total remaining CLV | $846,735.76 |
| Expected annual churns | 71.01 |
| At-risk customers | 157 |
| Proposed annual retention budget | $3,925 |
| Expected prevented churns | 8.89 |

## Project Files

| File | Description |
|---|---|
| telco.csv | Original dataset |
| prepare_data.py | Data preprocessing |
| fit_models.py | AFT model estimation and comparison |
| plot_survival.py | Survival curve visualization |
| final_model.py | Feature selection and final model |
| calculate_clv.py | Customer Lifetime Value calculation |
| segment_analysis.py | Customer segmentation |
| retention_budget.py | Annual retention budget analysis |
| report.md | Final report |
| requirements.txt | Python dependencies |

Generated CSV files contain detailed analytical results.

## Installation

Python 3.12 was used for this project.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Reproducing the Analysis

Run the following commands from the Homework_3 directory:

```bash
python prepare_data.py
python fit_models.py
python plot_survival.py
python final_model.py
python calculate_clv.py
python segment_analysis.py
python retention_budget.py
```

## Visualizations

### Survival Model Comparison

![Survival Curves](survival_curves.png)

### Customer Lifetime Value by Segment

![CLV Segments](clv_segments.png)

### Customer Lifetime Value Distribution

![CLV Distribution](clv_distribution.png)

### Customer Retention Priorities

![Retention Priorities](retention_priorities.png)

## Business Assumptions

- Tenure is measured in months.
- Monthly profit per customer: $30.
- Annual discount rate: 10%.
- CLV forecast horizon: 60 months.
- Churn risk threshold: 15%.
- Retention cost per targeted customer: $25.
- Assumed relative churn reduction: 25%.

Financial assumptions are illustrative because actual
customer profitability and retention campaign costs
are not available in the dataset.

Model comparison is based on in-sample performance.
Long-term survival predictions involve extrapolation.

## Final Report

The findings, coefficient interpretations and business
recommendations are available in [report.md](report.md).

## Complete Analysis Notebook

[Open the Jupyter Notebook](Homework_3.ipynb)
