import numpy as np
from rlcp_regression import GaussianRLCP, SmoothedRLCP

rng = np.random.default_rng(607)

def sample(n):
    x = rng.uniform(-2, 2, n)
    return x, x + np.where(x < 0, 0.3, 1.5) * rng.normal(size=n)

x_train, y_train = sample(500)
model = np.polynomial.Polynomial.fit(x_train, y_train, 1)
x_cal, y_cal = sample(1000)
x, y = sample(4000)
pred_cal = model(x_cal)
pred_test = model(x)
scores_cal = np.abs(y_cal - pred_cal)
scores_test = np.abs(y - pred_test)

local = GaussianRLCP(x_cal, y_cal, pred_cal, bandwidth=0.25)
lo, hi = local.predict_interval(x, pred_test, seed=607).T

smoothed = SmoothedRLCP(x_cal, scores_cal, bandwidth=0.25)
cutoff, closed = smoothed.thresholds(x, seed=607)
covered = (scores_test < cutoff) | (closed & (scores_test == cutoff))

print("Method    Region  Coverage  Mean width")
for name, hits, widths in [
    ("RLCP", (lo <= y) & (y <= hi), hi - lo),
    ("Smoothed", covered, 2 * np.maximum(cutoff, 0)),
]:
    for region, mask in [("low", x < 0), ("high", x >= 0), ("all", np.ones(len(x), bool))]:
        print(f"{name:8}  {region:5}  {hits[mask].mean():8.3f}  {widths[mask].mean():10.3f}")
