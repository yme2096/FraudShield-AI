from pathlib import Path
from contextlib import asynccontextmanager
import json
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ConfigDict
from fraudshield.data import FEATURES
from fraudshield.train import ARTIFACTS

ROOT=Path(__file__).resolve().parent.parent

class Transaction(BaseModel):
    model_config=ConfigDict(extra="forbid",allow_inf_nan=False)
    amount: float=Field(gt=0,le=12000)
    account_age_days: int=Field(ge=0,le=3650)
    transactions_24h: int=Field(ge=0,le=40)
    failed_attempts_24h: int=Field(ge=0,le=10)
    distance_km: float=Field(ge=0,le=10000)
    hour: int=Field(ge=0,le=23)
    new_device: bool
    international: bool
    is_card_present: bool

@asynccontextmanager
async def lifespan(app):
    try:
        app.state.model=joblib.load(ARTIFACTS/"model.joblib")
        app.state.metrics=json.loads((ARTIFACTS/"metrics.json").read_text())
    except FileNotFoundError as e:
        raise RuntimeError("Train first: python -m fraudshield.train") from e
    yield

app=FastAPI(title="FraudShield AI",version="1.0.0",lifespan=lifespan,
    description="Educational risk scoring trained exclusively on synthetic transactions.")

@app.get("/api/health")
def health():
    return {"status":"ok","model":app.state.metrics["selected_model"]}

@app.get("/api/metrics")
def metrics():
    return app.state.metrics

@app.post("/api/predict")
def predict(transaction:Transaction):
    values=transaction.model_dump()
    values={k:int(v) if isinstance(v,bool) else v for k,v in values.items()}
    frame=pd.DataFrame([values],columns=FEATURES)
    model=app.state.model
    meta=app.state.metrics
    threshold=meta["selected_metrics"]["threshold"]
    # One-feature replacement effects, not additive or causal attributions.
    alternatives=[]
    for field in FEATURES:
        alternatives.append(dict(values,**{field:meta["baseline"][field]}))
    probabilities=model.predict_proba(pd.concat([frame,pd.DataFrame(alternatives,columns=FEATURES)],ignore_index=True))[:,1]
    probability=float(probabilities[0])
    explanation=sorted([{"feature":field,"delta":float(probability-probabilities[i+1]),"baseline":meta["baseline"][field]} for i,field in enumerate(FEATURES)],key=lambda x:abs(x["delta"]),reverse=True)[:5]
    return {"risk_score":probability,"threshold":threshold,"flagged":probability>=threshold,
            "decision":"Review suggested" if probability>=threshold else "Not flagged",
            "model":meta["selected_model"],"explanations":explanation,
            "disclaimer":"Synthetic-data demonstration only; not a real fraud determination."}

app.mount("/",StaticFiles(directory=ROOT/"static",html=True),name="dashboard")
