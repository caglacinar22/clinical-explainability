from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import pickle
import shap
import os


app = Flask(__name__, template_folder='../templates')

# Load model and data
with open('../results/model.pkl', 'rb') as f:
    model = pickle.load(f)
with open('../results/scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

X_test = pd.read_csv('../data/processed/X_test.csv')
y_prob = pd.read_csv('../data/processed/y_prob.csv').squeeze()
y_test = pd.read_csv('../data/processed/y_test.csv').squeeze()

explainer = shap.LinearExplainer(model, X_test)
PROTECTED = ['sex', 'age']


def generate_counterfactual(patient, n_steps=100):
    best_cf = None
    best_risk = model.predict_proba(patient.values.reshape(1, -1))[0][1]
    actionable_cols = [c for c in patient.index if c not in PROTECTED]
    for _ in range(n_steps):
        cf = patient.copy()
        n_changes = np.random.randint(1, 4)
        cols = np.random.choice(actionable_cols, n_changes, replace=False)
        for col in cols:
            cf[col] = cf[col] + np.random.uniform(-1.5, 1.5)
        risk = model.predict_proba(cf.values.reshape(1, -1))[0][1]
        if risk < best_risk:
            best_risk = risk
            best_cf = cf.copy()
    return best_cf, best_risk


@app.route('/')
def index():
    patients = []
    for i in range(len(X_test)):
        patients.append({
            'id': i,
            'risk': round(float(y_prob.iloc[i]), 3),
            'actual': int(y_test.iloc[i])
        })
    patients = sorted(patients, key=lambda x: x['risk'], reverse=True)
    return render_template('index.html', patients=patients[:20])


@app.route('/patient/<int:patient_id>')
def patient_detail(patient_id):
    patient = X_test.iloc[patient_id]
    risk = float(y_prob.iloc[patient_id])
    
    shap_values = explainer.shap_values(patient.values.reshape(1, -1))[0]
    shap_data = sorted(
        [{'feature': f, 'shap': round(float(s), 4)} 
         for f, s in zip(X_test.columns, shap_values)],
        key=lambda x: abs(x['shap']), reverse=True
    )[:8]
    
    cf, cf_risk = generate_counterfactual(patient)
    diff = cf - patient
    changed = diff[diff.abs() > 0.01]
    actionable = [
        {'feature': c, 'delta': round(float(d), 3),
         'direction': 'decrease' if d < 0 else 'increase'}
        for c, d in changed.items() if c not in PROTECTED
    ]
    
    return render_template('patient.html',
        patient_id=patient_id,
        risk=round(risk, 3),
        features=patient.to_dict(),
        shap_data=shap_data,
        counterfactual=actionable,
        cf_risk=round(cf_risk, 3)
    )


if __name__ == '__main__':
    app.run(debug=True)