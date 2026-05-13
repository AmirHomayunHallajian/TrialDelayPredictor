# TrialDelayPredictor: Predicting Clinical Trial Site Delays from Operations Data

## Overview
This project predicts site-level clinical trial operational risks using **fully synthetic data** for portfolio demonstration.

## Problem
Clinical studies often experience delays from slow activation, weak recruitment, and query resolution bottlenecks.

## Solution
Generate synthetic operations data, engineer risk features, train and compare models, explain drivers, and export dashboard-ready outputs.

## Prediction Tasks
- activation_delay_risk
- recruitment_underperformance_risk
- query_delay_risk
- intervention_needed

## Quickstart
```bash
make install
make all
make test
```

## Outputs
- `data/outputs/site_risk_scores.csv`
- `data/outputs/study_risk_summary.csv`
- `data/outputs/country_risk_summary.csv`
- `data/outputs/intervention_priority_list.csv`

## Limitations
Synthetic dataset only. Not for real clinical, medical, regulatory, or operational decision-making.

## Model Card
See `docs/model_card.md`.
