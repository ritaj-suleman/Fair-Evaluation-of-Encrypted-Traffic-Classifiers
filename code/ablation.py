"""E4 shortcut/component ablation and E6 robustness tests.

Usage: python ablation.py <flows.npz> <out_dir> [n_seeds]
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

import fair_eval as F

y, OUT = F.y, F.OUT
N_SEEDS = min(3, F.N_SEEDS)
ABL_CAP = 30000


def hgb(seed):
    return HistGradientBoostingClassifier(max_iter=100, random_state=seed)


def variants():
    allc = np.arange(F.ALL.shape[1])
    v = {"Full (all inputs)": allc}
    for g, cols in F.GROUPS.items():
        v[f"- {g}"] = np.setdiff1d(allc, cols)
    for g in ["ports/protocol", "payload bytes", "sizes", "timing", "direction"]:
        v[f"only {g}"] = np.array(F.GROUPS[g])
    return v


def ablation():
    rows = []
    for seed in range(N_SEEDS):
        for level in ["L1", "L2", "L3a", "L3b"]:
            tr, te = F.split(level, seed)
            tr = F.cap_train(tr, seed, ABL_CAP)
            for name, cols in variants().items():
                m = hgb(seed).fit(F.ALL[tr][:, cols], y[tr])
                p = m.predict(F.ALL[te][:, cols])
                r = F.metrics(y[te], p)
                rows.append(dict(level=level, variant=name, seed=seed, acc=r["acc"], macro_f1=r["macro_f1"]))
                print(f"E4 {level} {name:28s} s{seed} f1={r['macro_f1']:.3f}", flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(OUT, "results_ablation.csv"), index=False)


def perturbed(jitter, pad, rng):
    """Rebuild Set A / Set C from perturbed packet sizes and gaps."""
    sz, it = F.size.copy(), F.iat.copy()
    valid = sz > 0
    if jitter:
        it = it * np.exp(rng.normal(0, jitter, it.shape)).astype(np.float32)
    if pad:
        sz = np.where(valid, np.minimum(sz + rng.uniform(0, pad, sz.shape), 1500), 0).astype(np.float32)
    n = valid.sum(1)
    mean = sz.sum(1) / np.maximum(n, 1)
    std = np.sqrt((((sz - mean[:, None]) * valid) ** 2).sum(1) / np.maximum(n, 1))
    st = F.stats.copy()
    st[:, 1], st[:, 2], st[:, 5] = mean, std, it.sum(1)
    A = np.hstack([sz, it, F.dirn, st]).astype(np.float32)
    C = np.stack([sz / 1500.0, F.dirn, np.log1p(it * 1000) / 5.0], 1).astype(np.float32)
    return A, C


def robustness():
    rows = []
    settings = [("none", 0, 0)] + [("timing jitter", j, 0) for j in (0.25, 0.5, 1.0)] + \
               [("size padding", 0, p) for p in (32, 128, 512)]
    for seed in range(N_SEEDS):
        tr, te = F.split("L2", seed)
        trc = F.cap_train(tr, seed)
        rf = RandomForestClassifier(200, n_jobs=-1, random_state=seed).fit(F.SET_A[tr], y[tr])
        gb = HistGradientBoostingClassifier(max_iter=150, random_state=seed).fit(F.SET_A[tr], y[tr])
        net = F.fit_net(F.DFCNN(len(F.CATS)), F.SET_C[trc], y[trc], seed)
        for kind, j, pd_ in settings:
            rng = np.random.RandomState(1000 + seed)
            A, C = perturbed(j, pd_, rng)
            lvl = j or pd_
            for name, p in [("RandomForest", rf.predict(A[te])), ("GradBoost", gb.predict(A[te])),
                            ("DF-CNN", F.predict_net(net, C[te]))]:
                r = F.metrics(y[te], p)
                rows.append(dict(perturbation=kind, strength=lvl, model=name, seed=seed, macro_f1=r["macro_f1"], acc=r["acc"]))
        print("E6 seed", seed, flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(OUT, "results_robustness.csv"), index=False)


if __name__ == "__main__":
    which = sys.argv[4] if len(sys.argv) > 4 else "both"
    if which in ("both", "ablation"):
        ablation()
    if which in ("both", "robust"):
        robustness()
    print("done")
