# Omnichannel Campaign & Fatigue Orchestrator

ITAI 2372 – AI Applications | Final Project | Unnati Shakya

## Project overview
An AI routing engine that decides **which channel (email, push notification, social) and how often** to contact each customer, to raise engagement and prevent unsubscribes. It combines a supervised churn-risk model, guardrail rules (channel suppression and a cooling-off cap) and a contextual multi-armed bandit (Linear Thompson Sampling), and outputs a segment-level channel-mix dashboard plus a CRM-ready CSV of recommendations.

Dataset: [E-Commerce Customer Behavior Dataset 2026](https://www.kaggle.com/datasets/datascikhan/e-commerce-customer-behavior-dataset-2026) (100,000 customers, 50 columns).

## Features
- Churn-risk prediction (Linear Regression baseline, Random Forest, mutual-information feature selection)
- Per-customer, per-channel **Channel Fatigue Risk Score** (0-100)
- Guardrails: suppress channels a customer essentially never responds to (e.g. email for low-open Mobile users); rest over-contacted customers
- Contextual Thompson Sampling bandit choosing Email / Push / Social / Hold each day
- 28-day fatigue simulation comparing five policies over five random seeds
- Segment channel-mix table, dashboard (`figures/dashboard.png`), `outputs/channel_recommendations.csv`, and `recommend_for_customer(customer_id)`

## Results (simulation, 10,000 held-out customers, 28 days, mean of 5 seeds)
| | Email daily (status quo) | Orchestrator |
|---|---|---|
| Unsubscribes | 7,292 | 1,903 (74% fewer) |
| Engagements | 25,788 | 52,438 (+103%) |
| Touches sent | 175,419 | 135,325 (23% fewer) |

**Important:** the dataset has no send or unsubscribe history, so fatigue and unsubscribe dynamics are *assumed* (documented in the notebook). The comparison between policies is meaningful; the absolute lift is not a real-world estimate. The churn model is weak (test R2 = 0.15).

## Setup instructions
1. Clone the repo and create an environment:
   ```bash
   git clone https://github.com/unnatishakya/omnichannel-fatigue-orchestrator
   cd omnichannel-fatigue-orchestrator
   python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```
2. Get the data: put `ecommerce_customer_behavior_2026.csv` in a `data/` folder (download from Kaggle), or run in Google Colab where the notebook downloads it with `kagglehub`.
3. Run `Shakya_Unnati_FinalProject_ITAI2372.ipynb` top to bottom (`jupyter notebook`). Figures are written to `figures/` and recommendations to `outputs/`.

## Technologies used
Python 3, pandas, NumPy, scikit-learn, matplotlib, seaborn, kagglehub, Jupyter / Google Colab, Git and GitHub.

## Repository layout
```
.
|-- Shakya_Unnati_FinalProject_ITAI2372.ipynb
|-- README.md
|-- requirements.txt
|-- data/        # dataset CSV (not required if using Colab)
|-- figures/     # architecture diagram, EDA, learning curves, dashboard
`-- outputs/     # channel_recommendations.csv
```
