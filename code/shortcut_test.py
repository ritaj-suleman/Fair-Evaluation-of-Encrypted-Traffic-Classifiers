"""E13 shortcut test: can a model predict the class from information that is NOT traffic behaviour?

Usage: python shortcut_test.py <flows.npz> <out_dir> [n_seeds=3]

Random Forest and Gradient Boosting are trained on ONLY one of these:
  capture position   capture-file index and start-time rank of the capture (file names are sorted, so neighbours are the same application)
  time in capture    time of the first packet of the sample, counted from the start of its capture file
  ports/protocol     the two ports and the protocol number
and tested with L1 (random split) and L2 (split by file). Majority = always the biggest class. Output: results_shortcut.csv
"""
import os

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

import fair_eval as F

y, fid = F.y, F.fid
N_SEEDS = min(3, F.N_SEEDS)
t_in_capture = (F.D["t_first"] - F.D["t_file0"]).reshape(-1, 1)
file_start = {int(f): F.D["t_file0"][fid == f].min() for f in np.unique(fid)}
rank = {f: r for r, f in enumerate(sorted(file_start, key=file_start.get))}          # start-time rank of each capture
FEATS = {"capture position (file index, start rank)": np.c_[fid, [rank[int(f)] for f in fid]].astype(np.float32),
         "time in capture": t_in_capture.astype(np.float32),
         "ports/protocol": F.ports}

rows = []
for seed in range(N_SEEDS):
    for level in ["L1", "L2"]:
        tr, te = F.split(level, seed)
        p = DummyClassifier(strategy="most_frequent").fit(F.ports[tr], y[tr]).predict(F.ports[te])
        m = F.metrics(y[te], p)
        rows.append(dict(shortcut="majority class", model="Majority", level=level, seed=seed, acc=m["acc"], macro_f1=m["macro_f1"]))
        for sname, X in FEATS.items():
            for mname, make in [("RandomForest", lambda: RandomForestClassifier(200, n_jobs=-1, random_state=seed)),
                                ("GradBoost", lambda: HistGradientBoostingClassifier(max_iter=150, random_state=seed))]:
                m = F.metrics(y[te], make().fit(X[tr], y[tr]).predict(X[te]))
                rows.append(dict(shortcut=sname, model=mname, level=level, seed=seed, acc=m["acc"], macro_f1=m["macro_f1"]))
                print(f"E13 {sname:42s} {mname:12s} {level} s{seed} f1={m['macro_f1']:.3f}", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(F.OUT, "results_shortcut.csv"), index=False)
print("done")
