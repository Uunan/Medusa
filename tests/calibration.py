"""Numerical smoke tests for the offline calibration script."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"research"))
from calibrate import factor, predict
rng=np.random.default_rng(23)
x=rng.normal(size=(18,25))
y=x@rng.normal(size=(25,32))
for method in ("ridge","orthogonal","cca"):
    fit=factor(x,y,method)
    result=predict(fit,x)
    assert result.shape==y.shape
    assert np.isfinite(result).all()
    assert np.linalg.norm(result-(y-y.mean(0)))<np.linalg.norm(y-y.mean(0))
    assert np.max(abs(predict(fit,x.mean(0))))<1e-8
