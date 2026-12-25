# FraudShield AI

An educational, end-to-end transaction risk classification project. It trains four classifiers, selects one using validation average precision, and serves predictions and held-out evaluation metrics through a FastAPI API and responsive dashboard.

**Important:** All training and evaluation transactions are simulated. This is not a payment gateway, a production anti-fraud system, or a validated financial decision tool. It does not connect to Stripe, PayPal or any payment network.

## Quick start (Windows: PowerShell)

Install Python 3.12, extract the project, and open a terminal in `FraudShield-AI`.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m uvicorn fraudshield.api:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000** for the dashboard and **http://127.0.0.1:8000/docs** for interactive API documentation. The bundled model and metrics are already trained. No API key or database is needed.

Linux/macOS equivalent:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m uvicorn fraudshield.api:app --port 8000
```

## What the application does

- Scores nine transaction-level signals with a model-generated probability estimate.
- Flags a transaction for suggested review when its score reaches the selected threshold.
- Provides two prefilled scenarios and validates user input in the backend.
- Compares four ML algorithms using held-out precision, recall, F1, ROC-AUC and average precision (PR-AUC).
- Visualizes the selected model's confusion matrix.
- Shows how replacing a single feature with a training reference value changes the score. These are not SHAP values, additive attributions or causal claims.
- Keeps a session-only history on the client; it does not store payments on the server.

## Architecture

```
Synthetic generator -> 60/20/20 stratified split
                    -> Train 4 classifiers
                    -> Validation-based model + threshold selection
                    -> Evaluate on untouched test data
                    -> model.joblib + metrics.json
                    -> FastAPI -> HTML/CSS/JavaScript dashboard
```

Stack: Python, NumPy, Pandas, Scikit-learn, FastAPI, Pydantic, HTML/CSS/JavaScript, Joblib. Docker and a Render blueprint are included as deployment starting points.

## Reproduce training

Run from the project root:

```powershell
.venv\Scripts\python.exe -m fraudshield.train --rows 24000 --seed 42
```

On Linux/macOS replace the Python executable with `.venv/bin/python`.

The generator uses a seeded simulation with noisy nonlinear fraud labels. Features include amount (USD), account age, recent payments, failed attempts, distance, time of day, new device, international transaction and card presence. Learn the generator first: it encodes assumptions, not observed customer behavior.

The training set contains 14,400 rows; validation and test sets each contain 4,800. The class prevalence is 5.125%. Standard scaling is fitted only inside relevant training pipelines. The four models are Logistic Regression, Random Forest, Histogram Gradient Boosting and an MLP neural network. The MLP reached its iteration cap; the comparison is exploratory. No synthetic oversampling is applied.

PR-AUC is used because fraud labels are rare. An uninformative ranking has average precision near the positive prevalence. Thresholds maximize validation F1. The test split is never used to choose the classifier or decision threshold.

The bundled model is Gradient Boosting:
- Test ROC-AUC: 0.7390
- Test PR-AUC (average precision): 0.1881, versus prevalence 0.05125
- Precision: 0.2560
- Recall: 0.2602
- F1: 0.2581
- Threshold: 0.12969
- Confusion matrix: TN 4,368, FP 186, FN 182, TP 64

These values expose major false-negative and false-positive limitations. Do not treat the score as calibrated risk for real-world decisions. The test set's logistic regression has higher average precision than the chosen classifier, but the gradient boosting model was selected on the validation set beforehand. Choosing by test results would compromise the test.

## API

`GET /api/health`: readiness and selected model

`GET /api/metrics`: split counts, per-model scores, confusion matrices, dataset details

`POST /api/predict`: accepts JSON such as:

```json
{
  "amount": 48.50,
  "account_age_days": 900,
  "transactions_24h": 2,
  "failed_attempts_24h": 0,
  "distance_km": 5,
  "hour": 14,
  "new_device": false,
  "international": false,
  "is_card_present": true
}
```

The response includes `risk_score`, `threshold`, `flagged`, `decision`, `model` and five feature-replacement effects. Invalid inputs return HTTP 422; unknown fields are rejected.

## Tests

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Eight tests cover reproducible data, API health, dashboard resources, selection and metrics, valid and invalid predictions, deterministic scoring, and scenario behavior. JavaScript syntax is checked with `node --check static/app.js`.

Optional browser acceptance test (install Playwright separately, then its Chromium browser; start the app in another terminal):

```powershell
.venv\Scripts\python.exe -m pip install playwright
.venv\Scripts\python.exe -m playwright install chromium
.venv\Scripts\python.exe tests/browser_smoke.py
```

Browser smoke test is included, but could not be run in the build environment because no usable Chromium executable was installed. Docker image and external hosting were not verified.

Joblib artifacts must only be loaded from sources you trust; Python pickle-based formats can execute code.

## Publish to GitHub

Create an empty public repository named `FraudShield-AI` (without a README if using these commands), then run in this folder:

```bash
git init
git add .
git commit -m "Build transaction risk classification and evaluation dashboard"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/FraudShield-AI.git
git push -u origin main
```

The included workflow runs unit tests and JS syntax checks on push. To attempt a hosted demo, use the included Dockerfile or Render blueprint and verify the health URL and both dashboard presets. Hosting and free-tier availability depend on the provider; deployment is not included in the ZIP.

## Interview demonstration (five minutes)

1. Explain the class imbalance and the synthetic-data limitation.
2. Show the transaction inputs and run both scenarios.
3. Explain risk score versus the validation-picked threshold; changing the threshold changes recall and precision.
4. Discuss stratification, scaling without leakage, the test confusion matrix and why accuracy alone is insufficient.
5. Explain the selected classifier's limitations and the next steps: publicly licensed real data with temporal splitting, cost-sensitive threshold selection, probability calibration, stronger model validation and research into PyTorch, XGBoost and SHAP.

Only include this project as your experience after reviewing, running and understanding it. Do not claim experience with PyTorch, XGBoost, or SHAP from this version; they are not implemented.
