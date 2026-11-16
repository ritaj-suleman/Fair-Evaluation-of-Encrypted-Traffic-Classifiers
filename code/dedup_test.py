"""E10 duplicate test: L1 (random split) with and without exact-duplicate removal.

Usage: python dedup_test.py <flows.npz (duplicates removed)> <flows_nodedup.npz> <out_dir> [n_seeds=10]

Both files are made by preprocess.py (variant "main" and "nodedup"). We run Gradient Boosting and
KNN (L1 / Manhattan distance) on feature Set A with the same 70/30 stratified random split.
A duplicate = two samples with identical packet sizes and identical payload bytes.
Output: results_dedup.csv
"""
import hashlib
import os
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

OUT = sys.argv[3]
N_SEEDS = int(sys.argv[4]) if len(sys.argv) > 4 else 10
os.makedirs(OUT, exist_ok=True)


def load(path):
    D = np.load(path, allow_pickle=True)
    cats = sorted(set(D["cat"].tolist()))
    y = np.array([cats.index(c) for c in D["cat"]])
    X = np.hstack([D["size"], D["iat"], D["dir"], D["stats"]]).astype(np.float32)   # same as Set A in fair_eval.py
    keys = [hashlib.md5(s.tobytes() + p.tobytes()).digest() for s, p in zip(D["size"], D["pay"])]
    n_unique = len(set(keys))
    n_repeated = len(keys) - n_unique                # samples that repeat an earlier sample
    return X, y, n_repeated, n_unique


rows = []
for tag, path in [("duplicates removed", sys.argv[1]), ("duplicates kept", sys.argv[2])]:
    X, y, n_rep, n_uni = load(path)
    print(f"{tag}: N = {len(y)}, repeated samples = {n_rep}", flush=True)
    for seed in range(N_SEEDS):
        tr, te = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=seed)
        sc = StandardScaler().fit(X[tr])
        models = {
            "GradBoost": (HistGradientBoostingClassifier(max_iter=150, random_state=seed), False),
            "KNN (L1 distance)": (KNeighborsClassifier(5, p=1, n_jobs=-1), True),
        }
        for name, (m, scale) in models.items():
            a, b = (sc.transform(X[tr]), sc.transform(X[te])) if scale else (X[tr], X[te])
            p = m.fit(a, y[tr]).predict(b)
            rows.append(dict(data=tag, model=name, seed=seed, n=len(y), n_repeated=n_rep, n_unique=n_uni,
                             acc=accuracy_score(y[te], p), macro_f1=f1_score(y[te], p, average="macro", zero_division=0)))
            print(f"E10 {tag:20s} {name:18s} s{seed} f1={rows[-1]['macro_f1']:.3f}", flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(OUT, "results_dedup.csv"), index=False)
print("done")
