"""Train competing classifiers and evaluate untouched held-out data."""
import argparse, json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn import __version__ as sklearn_version
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_score,
    recall_score, f1_score, confusion_matrix, precision_recall_curve, brier_score_loss)
from fraudshield.data import generate, FEATURES, LABEL

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = ROOT / "artifacts"

def scores(y, p, threshold):
    pred = p >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0,1]).ravel()
    return dict(pr_auc=float(average_precision_score(y,p)), roc_auc=float(roc_auc_score(y,p)),
                precision=float(precision_score(y,pred,zero_division=0)),
                recall=float(recall_score(y,pred,zero_division=0)), f1=float(f1_score(y,pred,zero_division=0)),
                brier=float(brier_score_loss(y,p)), threshold=float(threshold),
                confusion_matrix={"tn":int(tn),"fp":int(fp),"fn":int(fn),"tp":int(tp)})

def best_threshold(y,p):
    precision, recall, thresholds = precision_recall_curve(y,p)
    f1 = 2*precision[:-1]*recall[:-1]/np.maximum(precision[:-1]+recall[:-1],1e-12)
    return float(thresholds[np.argmax(f1)])

def train(rows=24000, seed=42, output=ARTIFACTS):
    df = generate(rows,seed)
    X,y = df[FEATURES],df[LABEL]
    # 60/20/20 stratified split; validation is for model selection & threshold.
    X_train,X_tmp,y_train,y_tmp=train_test_split(X,y,test_size=.4,stratify=y,random_state=seed)
    X_val,X_test,y_val,y_test=train_test_split(X_tmp,y_tmp,test_size=.5,stratify=y_tmp,random_state=seed)
    models = {
        "Logistic regression": make_pipeline(StandardScaler(),LogisticRegression(max_iter=800,random_state=seed)),
        "Random forest": RandomForestClassifier(n_estimators=100,max_depth=12,min_samples_leaf=12,random_state=seed,n_jobs=2),
        "Gradient boosting": HistGradientBoostingClassifier(max_iter=140,max_leaf_nodes=15,l2_regularization=2,random_state=seed),
        "Neural network": make_pipeline(StandardScaler(),MLPClassifier(hidden_layer_sizes=(32,16),early_stopping=False,max_iter=160,random_state=seed))
    }
    comparisons=[]
    for name,model in models.items():
        model.fit(X_train,y_train)
        vp=model.predict_proba(X_val)[:,1]
        threshold=best_threshold(y_val,vp)
        test=scores(y_test,model.predict_proba(X_test)[:,1],threshold)
        comparisons.append({"name":name,"validation_pr_auc":float(average_precision_score(y_val,vp)),"test":test})
    winner=max(comparisons,key=lambda m:m["validation_pr_auc"])
    model=models[winner["name"]]
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    baseline={f:float(X_train[f].mode().iloc[0] if f in ["new_device","international","is_card_present","hour"] else X_train[f].median()) for f in FEATURES}
    metadata={"dataset":"Synthetic transactions (educational simulation)","seed":seed,"rows":len(df),
              "positive_rate":float(y.mean()),"split":{"train":len(X_train),"validation":len(X_val),"test":len(X_test)},
              "test_positive_rate":float(y_test.mean()),"selected_model":winner["name"],
              "selection":"Highest validation average precision (PR-AUC); threshold maximizes validation F1.",
              "selected_metrics":winner["test"],"models":comparisons,"baseline":baseline,"sklearn_version":sklearn_version,
              "features":FEATURES}
    joblib.dump(model,output/"model.joblib",compress=3)
    (output/"metrics.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    print(json.dumps({"selected":winner["name"],"metrics":winner["test"],"fraud_rate":metadata["positive_rate"]},indent=2))
    return metadata

if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--rows",type=int,default=24000); p.add_argument("--seed",type=int,default=42)
    args=p.parse_args()
    if args.rows<1000: p.error("Use at least 1000 rows.")
    train(args.rows,args.seed)
