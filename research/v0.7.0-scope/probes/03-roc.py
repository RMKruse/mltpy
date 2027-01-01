"""Probe 03-roc: ROC from mltpy's public predict(), against 03-roc.R and tram::ROC.

Run: PYTHONPATH=src .venv/bin/python 03-roc.py <refdir>
"""

import csv
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.special import expit, logit

from mltpy import Colr, OneHotBasis, OptimizerConfig

warnings.simplefilter("ignore")
ref_dir = Path(sys.argv[1])
raw = np.genfromtxt(ref_dir / "data.csv", delimiter=",", names=True)
sup = tuple(float(v) for v in (ref_dir / "support.txt").read_text().split())
ref = np.genfromtxt(ref_dir / "roc.csv", delimiter=",", names=True)
cfg = OptimizerConfig(random_state=0)
m = Colr(sup, optimizer_config=cfg, interacting=OneHotBasis(2)).fit(raw["y"], X=raw["trt"])
B = np.ones(9)
ref_q = m.predict(1 - ref["p"], X_new=np.zeros(9), what="quantile")
roc = 1 - m.predict(ref_q, X_new=B, what="distribution")
print("interacting: max |mltpy - R| =", np.abs(roc - ref["roc"]).max(), "\n ", roc.round(5))

X = np.column_stack([raw["trt"], raw["x"]])
s = Colr(sup, optimizer_config=cfg).fit(raw["y"], X=X)
with open(ref_dir / "reference.csv") as fh:
    r = [float(v["value"]) for v in csv.DictReader(fh) if (v["model"], v["what"]) == ("colr", "ROC")]
b = -s.theta_[7]  # h(reference) - h(newdata)
print("shift: max |mltpy - R| =", np.abs(1 - expit(logit(1 - ref["p"]) - b) - r).max())
