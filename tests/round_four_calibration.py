"""Numerical smoke tests for research/analyze_layers.py."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research"))
from analyze_layers import eval_map, fit_orthogonal_svd, fit_ridge_svd, fit_semantic_router

rng = np.random.default_rng(42)
X = rng.normal(size=(120, 40)) + 2.0
W_true = rng.normal(size=(40, 48)) * 0.5
Y = X @ W_true + rng.normal(scale=0.1, size=(120, 48)) + 5.0

fit_r = fit_ridge_svd(X[:90], Y[:90], lam_mult=0.05)
m_r = eval_map(fit_r, X[90:], Y[90:])
assert m_r["ctr_cos"] > 0.95 and m_r["rel_mse"] < 0.15, m_r
assert m_r["full_cos"] > 0.98, m_r

fit_o = fit_orthogonal_svd(X[:90], Y[:90])
m_o = eval_map(fit_o, X[90:], Y[90:])
assert m_o["ctr_cos"] > 0.75 and m_r["rel_mse"] < m_o["rel_mse"], (m_r, m_o)

# Synthetic separable semantic router test
Z = rng.normal(size=(300, 32))
labels = (Z[:, 0] - 0.5 * Z[:, 1] > 0).astype(float)
(acc, loss, l2), _, _, _ = fit_semantic_router(Z[:240], labels[:240], Z[240:], labels[240:])
assert acc >= 0.90 and np.isfinite(loss), (acc, loss, l2)
print("round_four_calibration.py OK:", m_r, "router_acc:", acc)
