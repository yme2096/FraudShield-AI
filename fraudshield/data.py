"""Reproducible synthetic transactions; no real payment or personal data."""
import numpy as np
import pandas as pd

FEATURES = ["amount", "account_age_days", "transactions_24h", "failed_attempts_24h",
            "distance_km", "hour", "new_device", "international", "is_card_present"]
LABEL = "is_fraud"

def generate(n=24000, seed=42):
    rng = np.random.default_rng(seed)
    amount = np.clip(rng.lognormal(4.1, 1.1, n), 1, 12000)
    age = np.minimum(rng.exponential(650, n).astype(int), 3650)
    velocity = np.clip(rng.negative_binomial(2, .48, n), 0, 40)
    failures = np.clip(rng.poisson(.35, n), 0, 10)
    distance = np.clip(rng.lognormal(2.6, 1.4, n), 0, 10000)
    hour = rng.integers(0, 24, n)
    device = rng.binomial(1, .16, n)
    international = rng.binomial(1, .10, n)
    present = rng.binomial(1, .53, n)
    # A noisy, nonlinear simulation, not a rule learned from real fraud.
    logit = (-4.9 + .65*np.log1p(amount/100) + .065*velocity
             + .75*failures + .95*(age<45) + .95*device
             + .9*international + .42*(1-present) + .55*((hour<5)|(hour>22))
             + .65*(distance>200) + 1.5*(device*international)
             + 1.1*((amount>400)&(failures>1)) + rng.normal(0,.45,n))
    probability = 1/(1+np.exp(-logit))
    y = rng.binomial(1, probability)
    return pd.DataFrame(dict(zip(FEATURES, [amount.round(2),age,velocity,failures,
        distance.round(2),hour,device,international,present]))).assign(is_fraud=y)
