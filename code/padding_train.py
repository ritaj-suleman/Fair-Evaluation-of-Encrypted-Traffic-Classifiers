"""E14 padding training: does training on padded flows make the models robust to padding?

Usage: python padding_train.py <flows.npz> <out_dir> [n_seeds=3]

Same L2 split, models and padding function as the robustness test (ablation.py). Gradient Boosting, Random Forest and the
DF-CNN are trained on flows whose packet sizes got random padding of up to 128 bytes, then tested on clean flows and on flows
padded with up to 32, 128 and 512 bytes. The clean-trained numbers are in results_robustness.csv. Output: results_padtrain.csv
"""
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

import ablation as A
import fair_eval as F

y = F.y
N_SEEDS = min(3, F.N_SEEDS)
TRAIN_PAD = 128
rows = []
for seed in range(N_SEEDS):
    tr, te = F.split("L2", seed)
    trc = F.cap_train(tr, seed)
    A_tr, C_tr = A.perturbed(0, TRAIN_PAD, np.random.RandomState(2000 + seed))       # padded copy used for training
    rf = RandomForestClassifier(200, n_jobs=-1, random_state=seed).fit(A_tr[tr], y[tr])
    gb = HistGradientBoostingClassifier(max_iter=150, random_state=seed).fit(A_tr[tr], y[tr])
    net = F.fit_net(F.DFCNN(len(F.CATS)), C_tr[trc], y[trc], seed)
    for pad in (0, 32, 128, 512):
        A_te, C_te = (F.SET_A, F.SET_C) if pad == 0 else A.perturbed(0, pad, np.random.RandomState(1000 + seed))
        for name, p in [("RandomForest", rf.predict(A_te[te])), ("GradBoost", gb.predict(A_te[te])), ("DF-CNN", F.predict_net(net, C_te[te]))]:
            r = F.metrics(y[te], p)
            rows.append(dict(train_pad=TRAIN_PAD, test_pad=pad, model=name, seed=seed, macro_f1=r["macro_f1"], acc=r["acc"]))
    print("E14 seed", seed, flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(F.OUT, "results_padtrain.csv"), index=False)
print("done")
