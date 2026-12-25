import unittest
from fastapi.testclient import TestClient
from fraudshield.api import app
from fraudshield.data import generate,FEATURES
from fraudshield.train import ARTIFACTS
import pandas as pd

ROUTINE={"amount":48.5,"account_age_days":900,"transactions_24h":2,"failed_attempts_24h":0,"distance_km":5,"hour":14,"new_device":False,"international":False,"is_card_present":True}
ELEVATED={"amount":1800,"account_age_days":12,"transactions_24h":18,"failed_attempts_24h":5,"distance_km":2200,"hour":2,"new_device":True,"international":True,"is_card_present":False}

class FraudShieldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.context=TestClient(app)
        cls.client=cls.context.__enter__()
    @classmethod
    def tearDownClass(cls): cls.context.__exit__(None,None,None)
    def test_health(self):
        self.assertEqual(self.client.get("/api/health").json()["status"],"ok")
    def test_dashboard_assets(self):
        for path in ("/","/styles.css","/app.js","/docs"):
            self.assertEqual(self.client.get(path).status_code,200,path)
        self.assertIn("Transaction overview",self.client.get("/").text)
    def test_metrics(self):
        m=self.client.get("/api/metrics").json()
        self.assertEqual(m["rows"],sum(m["split"].values()))
        self.assertEqual(len(m["models"]),4)
        self.assertEqual(m["selected_model"],max(m["models"],key=lambda x:x["validation_pr_auc"])["name"])
        for model in m["models"]:
            self.assertEqual(sum(model["test"]["confusion_matrix"].values()),m["split"]["test"])
    def test_score_and_explanations(self):
        p=self.client.post("/api/predict",json=ROUTINE).json()
        self.assertGreaterEqual(p["risk_score"],0)
        self.assertLessEqual(p["risk_score"],1)
        self.assertEqual(p["flagged"],p["risk_score"]>=p["threshold"])
        self.assertEqual(len(p["explanations"]),5)
        self.assertTrue(all(x["feature"] in FEATURES for x in p["explanations"]))
    def test_presets(self):
        routine=self.client.post("/api/predict",json=ROUTINE).json()
        elevated=self.client.post("/api/predict",json=ELEVATED).json()
        self.assertGreater(elevated["risk_score"],routine["risk_score"])
        self.assertFalse(routine["flagged"])
        self.assertTrue(elevated["flagged"])
    def test_invalid_requests(self):
        for invalid in [{"amount":-1},{"hour":24},{"transactions_24h":41},{"unknown":1},{"account_age_days":-1}]:
            self.assertEqual(self.client.post("/api/predict",json=dict(ROUTINE,**invalid)).status_code,422)
        self.assertEqual(self.client.post("/api/predict",json={}).status_code,422)
    def test_dataset_reproducibility(self):
        d=generate(1000,42)
        pd.testing.assert_frame_equal(d,generate(1000,42))
        self.assertEqual(set(d.is_fraud.unique()),{0,1})
        self.assertEqual(len(d),1000)
    def test_repeat_prediction(self):
        a=self.client.post("/api/predict",json=ROUTINE).json()
        b=self.client.post("/api/predict",json=ROUTINE).json()
        self.assertEqual(a,b)

if __name__=="__main__": unittest.main()
