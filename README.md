# Clinical Explainability Dashboard

A clinician-facing decision support system that combines risk prediction,
SHAP-based explanations, and bias-free counterfactual scenarios to support
transparent and equitable clinical decision making.

## Motivation
When a model flags a patient as high risk, clinicians need to understand
why — and what could change the outcome. Standard explainability tools
just say "feature X contributed Y." That's not actionable. This dashboard
shows clinicians exactly what clinical changes could reduce a patient's
risk — while ensuring protected attributes like age and sex can never
appear as explanations, preventing bias from leaking into recommendations.

## Approach
1. **Risk Model** — logistic regression trained on Heart Failure Clinical Records
2. **SHAP Explanations** — feature-level contribution scores for each prediction
3. **Counterfactual Generation** — minimal actionable changes that would flip prediction
4. **Fairness Constraint** — age and sex locked, cannot appear in counterfactuals
5. **Clinician Dashboard** — Flask web interface showing risk, explanations, and scenarios

## Features
- 🏥 Patient list sorted by predicted mortality risk
- 🔍 SHAP explanation panel showing which features drive each prediction
- 💡 Counterfactual panel showing actionable changes to reduce risk
- 🔒 Bias-free guarantee — protected attributes locked out of explanations
- 📋 Full patient feature breakdown

## Dataset
Heart Failure Clinical Records (UCI ML Repository) — 299 patients, 12 features

## Tech Stack
- Python · Flask
- scikit-learn
- SHAP
- Jinja2 · HTML/CSS

## How to Run
```bash
git clone https://github.com/caglacinar22/clinical-explainability.git
cd clinical-explainability
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cd src
python3 app.py
```
Then open `http://127.0.0.1:5000` in your browser.

## Project Structure
```
├── data/
│   ├── raw/               # heart failure dataset
│   └── processed/         # model-ready splits
├── notebooks/
│   └── 01_model_and_explainability.ipynb
├── src/
│   └── app.py             # Flask dashboard
├── templates/
│   ├── index.html         # patient list view
│   └── patient.html       # patient detail view
└── results/
    └── figures/
```

## Author
Cagla CINAR — BSc Computer Engineering, Politecnico di Torino