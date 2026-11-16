"""E15 how many packets are needed? Gradient Boosting and DF-CNN that see only the first K packets of each sample.

Usage: python packet_curve.py <flows.npz> <out_dir> [n_seeds=3]

K = 5, 10, 20. K = 40 is not possible: preprocess.py keeps only the first 20 packets of every flow or window.
Same L2 split (by file) as everywhere. Packets after K are set to 0, like the empty slots of short flows.
Gradient Boosting gets the sizes, gaps and directions of the first K packets; the DF-CNN gets the same as a 3 x 20 sequence.
Output: results_packets.csv
"""
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

import fair_eval as F

y = F.y
N_SEEDS = min(3, F.N_SEEDS)
rows = []
for seed in range(N_SEEDS):
    tr, te = F.split("L2", seed)
    trc = F.cap_train(tr, seed)
    for K in (5, 10, 20):
        A = np.hstack([F.size[:, :K], F.iat[:, :K], F.dirn[:, :K]]).astype(np.float32)
        C = F.SET_C.copy(); C[:, :, K:] = 0                                  # hide packets after the first K
        gb = HistGradientBoostingClassifier(max_iter=150, random_state=seed).fit(A[tr], y[tr])
        net = F.fit_net(F.DFCNN(len(F.CATS)), C[trc], y[trc], seed)
        for name, p in [("GradBoost", gb.predict(A[te])), ("DF-CNN", F.predict_net(net, C[te]))]:
            r = F.metrics(y[te], p)
            rows.append(dict(packets=K, model=name, seed=seed, macro_f1=r["macro_f1"], acc=r["acc"]))
            print(f"E15 K={K:2d} {name:10s} s{seed} f1={r['macro_f1']:.3f}", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(F.OUT, "results_packets.csv"), index=False)
print("done")
